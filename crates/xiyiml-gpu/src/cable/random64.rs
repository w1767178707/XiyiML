//! Use the same per-module SplitMix streams and draw counts as the CPU.
use super::*;
use crate::accelerate::dropout::{Distribution, Dropout};
use xiyiml::nn::{Module, RRelu};
type V = GpuCableTensor64;

#[derive(Debug, Clone)]
pub(super) enum Random<'a> {
    Drop(Dropout<'a>),
    Relu(&'a RRelu, Buffer),
}
impl<'a> Random<'a> {
    pub(super) fn lower(gpu: &Gpu, any: &'a dyn std::any::Any) -> Result<Option<Self>> {
        if let Some(d) = Dropout::lower(gpu, any)? {
            return Ok(Some(Self::Drop(d)));
        }
        if let Some(l) = any.downcast_ref::<RRelu>() {
            return Ok(Some(Self::Relu(l, gpu.rng_stream(l)?)));
        }
        Ok(None)
    }
    pub(super) fn sync(&self, gpu: &Gpu) -> Result<()> {
        match self {
            Self::Drop(d) => d.sync_rng(gpu),
            Self::Relu(l, s) => gpu.sync_rng_stream(*l, s),
        }
    }
    pub(super) fn stream(&self) -> &Buffer {
        match self {
            Self::Drop(d) => &d.stream,
            Self::Relu(_, s) => s,
        }
    }
    pub(super) fn sample(&self, x: &V) -> Result<(V, Option<V>)> {
        match self {
            Self::Relu(layer, stream) => {
                let (lo, hi) = layer.bounds();
                draw(x, stream, None, Some((lo, hi, layer.is_training())))
            }
            Self::Drop(layer) => draw(x, self.stream(), Some(layer), None),
        }
    }
}

impl V {
    pub(crate) fn recurrent_dropout(
        &self,
        p: f64,
        batch: Option<usize>,
        stream: &Buffer,
    ) -> Result<(Self, Self)> {
        let dist = Distribution::recurrent(p, self.numel(), self.shape()[1], batch);
        let (out, slope) = apply(self, stream, Some(dist), None)?;
        Ok((out, slope.expect("dense dropout returns a mask")))
    }
    pub(crate) fn sample_rrelu64(&self, lo: f64, hi: f64, stream: &Buffer) -> Result<Self> {
        Ok(draw(self, stream, None, Some((lo, hi, true)))?.0)
    }
}

fn draw(
    x: &V,
    stream: &Buffer,
    dropout: Option<&Dropout<'_>>,
    bounds: Option<(f64, f64, bool)>,
) -> Result<(V, Option<V>)> {
    let dist = if let Some(d) = dropout {
        let Some(dist) = d.distribution(x.shape(), x.numel())? else {
            return Ok((x.clone(), None));
        };
        Some(dist)
    } else {
        None
    };
    apply(x, stream, dist, bounds)
}
fn apply(
    x: &V,
    stream: &Buffer,
    dist: Option<Distribution>,
    bounds: Option<(f64, f64, bool)>,
) -> Result<(V, Option<V>)> {
    let gpu = x.gpu();
    if dist.as_ref().is_some_and(|d| d.scale == 0.) {
        let zero = V::allocate(gpu, x.shape())?;
        return Ok((x.scaled(0.)?, Some(zero)));
    }
    let kernels = gpu.cached_program(
        &gpu.0.random64,
        [
            "count_slopes",
            "reserve_slopes",
            "apply_slopes",
            "dropout64",
        ],
        &[],
        concat!(
            "enable wgpu_f64;\n",
            include_str!("../splitmix.wgsl"),
            "\n",
            include_str!("random64.wgsl"),
            "\n",
            include_str!("../accelerate/rrelu_scan.wgsl")
        ),
    )?;
    let y = V::allocate(gpu, x.shape())?;
    let slopes = V::allocate(gpu, x.shape())?;
    let n = x.numel() as u32;
    let groups = n.div_ceil(256);
    let grid = [groups.min(65535), groups.div_ceil(65535)];
    gpu.record(|enc| {
        if let Some(d) = dist {
            let mut p = [0; 12];
            p[..6].copy_from_slice(&d.params);
            p[6..].copy_from_slice(bytemuck::cast_slice(&[d.scale, d.alpha, d.bias]));
            let seed = gpu.allocate(&[2])?;
            gpu.dispatch(enc, &gpu.0.dropout[0], &p, &[&seed.buffer, stream], [1, 1])?;
            gpu.dispatch(
                enc,
                &kernels[3],
                &p,
                &[&seed.buffer, slopes.buffer(), x.buffer(), y.buffer()],
                grid,
            )?;
        } else if let Some((lo, hi, draw)) = bounds {
            let offsets = gpu.allocate(&[if draw { groups as usize + 2 } else { 2 }])?;
            let mut p = [n, if draw { groups } else { 0 }, 0, 0, 0, 0, 0, 0];
            p[2..6].copy_from_slice(bytemuck::cast_slice(&[
                if draw { lo } else { lo * 0.5 + hi * 0.5 },
                hi - lo,
            ]));
            if draw {
                gpu.dispatch(
                    enc,
                    &kernels[0],
                    &p,
                    &[&offsets.buffer, slopes.buffer(), x.buffer()],
                    grid,
                )?;
                gpu.dispatch(enc, &kernels[1], &p, &[&offsets.buffer, stream], [1, 1])?;
            }
            gpu.dispatch(
                enc,
                &kernels[2],
                &p,
                &[&offsets.buffer, slopes.buffer(), x.buffer(), y.buffer()],
                grid,
            )?;
        }
        Ok((y, Some(slopes)))
    })
}
