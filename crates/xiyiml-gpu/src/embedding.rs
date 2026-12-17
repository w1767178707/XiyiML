use super::*;
use xiyiml::{
    DType,
    nn::{Embedding, EmbeddingBag, EmbeddingBagMode},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TokenInfo {
    max: usize,
    integer: bool,
}

impl TokenInfo {
    pub(crate) fn accepts(self, other: Self) -> bool {
        self.integer == other.integer && other.max <= self.max
    }
    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            integer: self.integer && other.integer,
            max: self.max.max(other.max),
        }
    }
}

impl Gpu {
    /// Validate token IDs once and upload one exactly represented F32 word per ID.
    pub fn tokens(&self, input: &Tensor) -> Result<GpuTensor> {
        let shape = input.shape();
        self.bytes(&shape)?;
        if input.requires_grad() {
            return Err(invalid("embedding indices cannot require gradients"));
        }
        let mut max = 0;
        let words = input
            .data()
            .into_iter()
            .map(|n| {
                if !(0.0..=16_777_216.).contains(&n) || n.fract() != 0. {
                    return Err(invalid("expected integer token IDs in 0..=16777216"));
                }
                max = max.max(n as usize);
                Ok((n as f32).to_bits())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(GpuTensor {
            gpu: self.clone(),
            shape,
            buffer: self.init(&words, Usage::STORAGE | Usage::COPY_SRC).into(),
            tokens: Some(TokenInfo {
                max,
                integer: input.dtype() == DType::I64,
            }),
        })
    }
}

/// Device embedding table or fixed-width bag reduction with dense weight gradients.
#[derive(Clone, Debug)]
pub struct GpuEmbedding {
    pub(crate) weight: GpuTensor,
    mode: u32,
    pad: u32,
    scale: bool,
    limit: Option<(f32, f32)>,
}

fn grid(n: usize) -> [u32; 2] {
    let groups = (n as u32).div_ceil(128);
    [groups.min(65535), groups.div_ceil(65535)]
}

impl GpuEmbedding {
    pub fn from_cpu(gpu: &Gpu, layer: &Embedding) -> Result<Self> {
        let options = layer.options();
        Self::new(
            gpu,
            &layer.weight,
            0,
            options.padding_idx,
            options.scale_grad_by_freq,
            layer.norm_limit(),
        )
    }

    pub fn from_bag(gpu: &Gpu, layer: &EmbeddingBag) -> Result<Self> {
        let options = layer.options();
        let mode = match options.mode {
            EmbeddingBagMode::Sum => 1,
            EmbeddingBagMode::Mean => 2,
            EmbeddingBagMode::Max => 3,
        };
        Self::new(
            gpu,
            &layer.weight,
            mode,
            options.padding_idx,
            options.scale_grad_by_freq,
            layer.norm_limit(),
        )
    }

    fn new(
        gpu: &Gpu,
        weight: &Tensor,
        mode: u32,
        padding: Option<isize>,
        scale: bool,
        limit: Option<(f64, f64)>,
    ) -> Result<Self> {
        let weight = gpu.upload(weight)?;
        let [rows, _] = weight.matrix()?;
        if padding.is_some_and(|id| id < 0 || id as usize >= rows) {
            return Err(invalid("invalid embedding padding index"));
        }
        let limit = limit.map(|(n, p)| (n as f32, p as f32));
        if limit.is_some_and(|(n, p)| !n.is_finite() || !p.is_finite() || n <= 0. || p <= 0.) {
            return Err(invalid("embedding norm settings outside F32 range"));
        }
        Ok(Self {
            weight,
            mode,
            pad: padding.map_or(u32::MAX, |id| id as u32),
            scale,
            limit,
        })
    }

    pub fn weight(&self) -> &GpuTensor {
        &self.weight
    }

    fn config(&self, ids: &GpuTensor) -> Result<(Vec<usize>, [u32; 12])> {
        self.weight.gpu.check(ids)?;
        let [rows, width] = self.weight.matrix()?;
        let info = ids
            .tokens
            .ok_or_else(|| invalid("upload embedding IDs with Gpu::tokens"))?;
        if info.max >= rows {
            return Err(invalid("token ID outside embedding table"));
        }
        let mut shape = ids.shape.clone();
        let bag = if self.mode == 0 {
            1
        } else {
            if !info.integer || shape.len() != 2 {
                return Err(invalid(
                    "fixed embedding bags require [batch, length] I64 IDs",
                ));
            }
            shape.pop().unwrap()
        };
        shape.push(width);
        self.weight.gpu.bytes(&shape)?;
        let (limit, p) = self.limit.unwrap_or((0., 2.));
        Ok((
            shape,
            [
                ids.numel() as u32,
                width as u32,
                rows as u32,
                bag as u32,
                self.mode,
                self.pad,
                self.scale as u32,
                0,
                limit.to_bits(),
                p.to_bits(),
                0,
                0,
            ],
        ))
    }

    pub fn forward(&self, ids: &GpuTensor) -> Result<GpuTensor> {
        let (shape, params) = self.config(ids)?;
        let gpu = &self.weight.gpu;
        let output = gpu.allocate(&shape)?;
        let ops = &gpu.0.embedding;
        gpu.record(|enc| {
            if self.limit.is_some() {
                let links = gpu.allocate(&[2 * self.weight.shape[0] + ids.numel()])?;
                gpu.dispatch(enc, &ops[1], &params, &[&ids.buffer, &links.buffer], [1, 1])?;
                gpu.dispatch(
                    enc,
                    &ops[2],
                    &params,
                    &[&ids.buffer, &links.buffer, &self.weight.buffer],
                    grid(ids.numel()),
                )?;
            }
            gpu.dispatch(
                enc,
                &ops[0],
                &params,
                &[&ids.buffer, &self.weight.buffer, &output.buffer],
                grid(output.numel()),
            )
        })?;
        Ok(output)
    }

    /// Sum repeated IDs in input order. Padding does not contribute to the gradient.
    pub fn weight_grad(&self, ids: &GpuTensor, dy: &GpuTensor) -> Result<GpuTensor> {
        let (shape, params) = self.config(ids)?;
        let gpu = &self.weight.gpu;
        gpu.check(dy)?;
        if dy.shape != shape {
            return Err(invalid("invalid upstream embedding gradient shape"));
        }
        let grad = gpu.allocate(self.weight.shape())?;
        let extra = match self.mode {
            2 => shape[0],
            3 => dy.numel(),
            _ => 0,
        };
        let links = gpu.allocate(&[2 * self.weight.shape[0] + ids.numel() + extra])?;
        let ops = &gpu.0.embedding;
        gpu.record(|enc| {
            gpu.dispatch(enc, &ops[1], &params, &[&ids.buffer, &links.buffer], [1, 1])?;
            if extra > 0 {
                gpu.dispatch(
                    enc,
                    &ops[3],
                    &params,
                    &[&ids.buffer, &links.buffer, &self.weight.buffer],
                    grid(extra),
                )?;
            }
            gpu.dispatch(
                enc,
                &ops[4],
                &params,
                &[&links.buffer, &dy.buffer, &grad.buffer],
                grid(grad.numel()),
            )
        })?;
        Ok(grad)
    }
}
