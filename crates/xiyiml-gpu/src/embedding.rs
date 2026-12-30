use super::*;
use crate::cable::CableTensor;
mod double;

pub(super) const ENTRIES: [&str; 6] = [
    "lookup",
    "build_index",
    "clip",
    "summary",
    "gradient",
    "sample_gradient",
];
pub(super) const F32_SOURCE: &str = concat!(
    "alias Real=f32; fn embedding_inf()->Real{return bitcast<f32>(0x7f800000u);}",
    "fn embedding_pow(x:Real,q:Real)->Real{return pow(x,q);}",
    include_str!("embedding.wgsl")
);
use xiyiml::{
    DType,
    nn::{Embedding, EmbeddingBag, EmbeddingBagMode},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TokenInfo {
    pub(crate) max: usize,
    pub(crate) integer: bool,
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

/// Single-precision device table.
pub type GpuEmbedding = EmbeddingTable<GpuTensor>;
/// Double-precision device table. Supply IDs prepared by [Gpu::tokens_f64].
pub type GpuEmbedding64 = EmbeddingTable<GpuCableTensor64>;

/// Device embedding table or fixed/variable-width bag reduction with dense weight gradients.
#[derive(Clone, Debug)]
pub struct EmbeddingTable<T> {
    pub(crate) weight: T,
    mode: u32,
    pad: u32,
    scale: bool,
    limit: Option<(f64, f64)>,
    include_last_offset: bool,
}

impl<T: CableTensor> EmbeddingTable<T> {
    pub fn from_cpu(gpu: &Gpu, layer: &Embedding) -> Result<Self> {
        let options = layer.options();
        Self::new(
            gpu,
            &layer.weight,
            0,
            options.padding_idx,
            options.scale_grad_by_freq,
            layer.norm_limit(),
            false,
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
            options.include_last_offset,
        )
    }

    fn new(
        gpu: &Gpu,
        weight: &Tensor,
        mode: u32,
        padding: Option<isize>,
        scale: bool,
        limit: Option<(f64, f64)>,
        include_last_offset: bool,
    ) -> Result<Self> {
        let weight = T::upload(gpu, weight)?;
        let &[rows, _] = weight.shape() else {
            return Err(invalid("embedding needs a weight matrix"));
        };
        if padding.is_some_and(|id| id < 0 || id as usize >= rows) {
            return Err(invalid("invalid embedding padding index"));
        }
        if !T::DOUBLE
            && limit.is_some_and(|(n, p)| {
                n.is_nan()
                    || n == f64::NEG_INFINITY
                    || p.is_nan()
                    || [n, p].iter().any(|&v| {
                        v.is_finite() && (!(v as f32).is_finite() || (v != 0. && v as f32 == 0.))
                    })
            })
        {
            return Err(invalid("embedding norm settings outside F32 range"));
        }
        let limit = limit.filter(|(n, _)| n.is_finite());
        Ok(Self {
            weight,
            mode,
            pad: padding.map_or(u32::MAX, |id| id as u32),
            scale,
            limit,
            include_last_offset,
        })
    }

    pub fn weight(&self) -> &T {
        &self.weight
    }

    fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 6]> {
        if T::DOUBLE {
            double::kernels(gpu)
        } else {
            Ok(&gpu.0.embedding)
        }
    }

    fn config(
        &self,
        ids: &T,
        offsets: Option<&BagOffsets>,
        samples: Option<&T>,
    ) -> Result<(Vec<usize>, [u32; 16])> {
        let gpu = self.weight.gpu();
        if !Arc::ptr_eq(&gpu.0, &ids.gpu().0) {
            return Err(invalid("embedding IDs belong to a different GPU"));
        }
        let (rows, width) = (self.weight.shape()[0], self.weight.shape()[1]);
        let (max, integer) = ids
            .token_info()
            .ok_or_else(|| invalid("upload IDs with tokens or tokens_f64"))?;
        if max >= rows {
            return Err(invalid("token ID outside embedding table"));
        }
        let mut shape = ids.shape().to_vec();
        if let Some(w) = samples {
            w.check(gpu)?;
            if self.mode != 1
                || w.token_info().is_some()
                || w.shape() != ids.shape()
                || w.buffer() == self.weight.buffer()
            {
                return Err(invalid(
                    "per-sample weights require sum bags and a separate floating tensor matching the IDs",
                ));
            }
        }
        let bag = match (self.mode, offsets) {
            (0, None) => 1,
            (0, Some(_)) => return Err(invalid("plain embedding cannot accept bag offsets")),
            (_, Some(o))
                if integer && shape == [o.count] && self.include_last_offset == o.include_last =>
            {
                gpu.check(&o.data)?;
                shape[0] = o.bags;
                0
            }
            (_, None) if integer && shape.len() == 2 => shape.pop().unwrap(),
            _ => {
                return Err(invalid(
                    "expected 2D I64 IDs or 1D I64 IDs with matching bag offsets",
                ));
            }
        };
        shape.push(width);
        gpu.bytes(&shape)?;
        let (limit, p) = self.limit.unwrap_or((0., 2.));
        let mut params = [0u32; 16];
        params[..8].copy_from_slice(&[
            ids.numel() as u32,
            width as u32,
            rows as u32,
            bag as u32,
            self.mode,
            self.pad,
            self.scale as u32,
            samples.is_some() as u32,
        ]);
        let bags = offsets.map_or(0, |o| o.bags as u32);
        if T::DOUBLE {
            params[8..12].copy_from_slice(bytemuck::cast_slice(&[limit, p]));
            params[12] = bags;
        } else {
            params[8..11].copy_from_slice(&[(limit as f32).to_bits(), (p as f32).to_bits(), bags]);
        }
        Ok((shape, params))
    }

    pub fn forward(&self, ids: &T) -> Result<T> {
        self.forward_bags(ids, None, None)
    }

    /// Reduce a packed vector using cached offsets or a fixed-width matrix by row.
    pub fn forward_bags(
        &self,
        ids: &T,
        offsets: Option<&BagOffsets>,
        samples: Option<&T>,
    ) -> Result<T> {
        let (shape, params) = self.config(ids, offsets, samples)?;
        let bounds = offsets.map_or(ids.buffer(), |o| &o.data.buffer);
        let factors = samples.unwrap_or(ids).buffer();
        let gpu = self.weight.gpu();
        let output = T::allocate(gpu, &shape)?;
        let ops = Self::kernels(gpu)?;
        gpu.record(|enc| {
            if self.limit.is_some() {
                let links = gpu.allocate(&[2 * self.weight.shape()[0] + ids.numel()])?;
                gpu.dispatch(
                    enc,
                    &ops[1],
                    &params,
                    &[ids.buffer(), &links.buffer],
                    [1, 1],
                )?;
                gpu.dispatch(
                    enc,
                    &ops[2],
                    &params,
                    &[ids.buffer(), &links.buffer, self.weight.buffer()],
                    grid_128(ids.numel()),
                )?;
            }
            gpu.dispatch(
                enc,
                &ops[0],
                &params,
                &[
                    ids.buffer(),
                    self.weight.buffer(),
                    output.buffer(),
                    bounds,
                    factors,
                ],
                grid_128(output.numel()),
            )
        })?;
        Ok(output)
    }

    /// Sum repeated IDs in input order. Padding does not contribute to the gradient.
    pub fn weight_grad(&self, ids: &T, dy: &T) -> Result<T> {
        Ok(self.bag_grad(ids, None, None, dy)?.0)
    }

    /// VJP for the table and, when supplied, the per-sample weights.
    pub fn bag_grad(
        &self,
        ids: &T,
        offsets: Option<&BagOffsets>,
        samples: Option<&T>,
        dy: &T,
    ) -> Result<(T, Option<T>)> {
        let (shape, params) = self.config(ids, offsets, samples)?;
        let bounds = offsets.map_or(ids.buffer(), |o| &o.data.buffer);
        let factors = samples.unwrap_or(ids).buffer();
        let gpu = self.weight.gpu();
        dy.check(gpu)?;
        if dy.shape() != shape {
            return Err(invalid("invalid upstream embedding gradient shape"));
        }
        let grad = T::allocate(gpu, self.weight.shape())?;
        let ds = samples.map(|w| T::allocate(gpu, w.shape())).transpose()?;
        let extra = match self.mode {
            2 => shape[0],
            3 => dy.numel(),
            _ => 0,
        };
        let links = gpu.allocate(&[2 * self.weight.shape()[0] + ids.numel() + extra])?;
        let ops = Self::kernels(gpu)?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &ops[1],
                &params,
                &[ids.buffer(), &links.buffer],
                [1, 1],
            )?;
            if extra > 0 {
                gpu.dispatch(
                    enc,
                    &ops[3],
                    &params,
                    &[ids.buffer(), &links.buffer, self.weight.buffer(), bounds],
                    grid_128(extra),
                )?;
            }
            gpu.dispatch(
                enc,
                &ops[4],
                &params,
                &[&links.buffer, dy.buffer(), grad.buffer(), bounds, factors],
                grid_128(grad.numel()),
            )?;
            if let Some(ds) = &ds {
                gpu.dispatch(
                    enc,
                    &ops[5],
                    &params,
                    &[
                        ids.buffer(),
                        self.weight.buffer(),
                        ds.buffer(),
                        bounds,
                        dy.buffer(),
                    ],
                    grid_128(ids.numel()),
                )?;
            }
            Ok(())
        })?;
        Ok((grad, ds))
    }
}

/// Reusable packed-bag boundaries. Equal adjacent offsets represent empty bags.
#[derive(Clone, Debug)]
pub struct BagOffsets {
    data: GpuTensor,
    count: usize,
    bags: usize,
    include_last: bool,
}

impl<T: CableTensor> EmbeddingTable<T> {
    /// Prepare offsets once on the host. The packed IDs and weights stay on device.
    pub fn bag_offsets(&self, offsets: &[usize], count: usize) -> Result<BagOffsets> {
        if self.mode == 0
            || count == 0
            || count > u32::MAX as usize
            || offsets.first() != Some(&0)
            || offsets.windows(2).any(|pair| pair[0] > pair[1])
            || offsets
                .last()
                .is_some_and(|&end| end > count || (self.include_last_offset && end != count))
        {
            return Err(invalid(
                "bag offsets must start at zero, be ordered and match the packed ID count",
            ));
        }
        let mut words: Vec<_> = offsets.iter().map(|&v| v as u32).collect();
        if !self.include_last_offset {
            words.push(count as u32);
        }
        let gpu = self.weight.gpu();
        gpu.bytes(&[words.len()])?;
        let data = GpuTensor {
            gpu: gpu.clone(),
            buffer: gpu.init(&words, Usage::STORAGE).into(),
            shape: vec![words.len()],
            tokens: None,
        };
        Ok(BagOffsets {
            data,
            count,
            bags: words.len() - 1,
            include_last: self.include_last_offset,
        })
    }
}
