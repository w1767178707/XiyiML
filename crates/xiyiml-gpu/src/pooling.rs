use super::*;
use std::any::Any;
use xiyiml::nn;
mod fractional;
use fractional::Fractional;
pub use fractional::GpuFractionalPool;
pub(super) use fractional::{
    HostStream, Samples as FractionalSamples, Spec as FractionalSpec, pool_indices, upload_samples,
};

const MAXIMUM: u32 = 1;
const INCLUDE_PAD: u32 = 2;
const ADAPTIVE: u32 = 4;
const LP: u32 = 8;
const SAVE: u32 = 16;

#[derive(Debug, Clone)]
pub(super) struct PoolOp<'a> {
    fractional: Option<Box<Fractional<'a>>>,
    rank: usize,
    ceil: bool,
    words: [u32; 24],
}

fn dimensions(values: &[usize], fill: u32) -> Result<[u32; 3]> {
    let mut v = [fill; 3];
    for (x, &n) in v.iter_mut().rev().zip(values.iter().rev()) {
        *x = n
            .try_into()
            .map_err(|_| invalid("pooling exceeds GPU indexing range"))?;
    }
    Ok(v)
}

impl<'a> PoolOp<'a> {
    pub(super) fn checkpoint_stream(&self) -> Option<(&Buffer, String)> {
        self.fractional
            .as_deref()
            .map(Fractional::checkpoint_stream)
    }

    pub(super) fn sync_rng(&self, gpu: &Gpu) -> Result<()> {
        if let Some(layer) = &self.fractional {
            layer.sync_rng(gpu)?;
        }
        Ok(())
    }

    pub(super) fn fractional_stream(&self) -> Option<&Buffer> {
        self.fractional.as_deref().map(Fractional::stream)
    }
    pub(super) fn packed_fractional(&self) -> Option<(FractionalSpec, Buffer, HostStream)> {
        self.fractional.as_ref().map(|v| v.packed())
    }
    pub(super) fn is_fractional(&self) -> bool {
        self.fractional.is_some()
    }

    pub(super) fn lower(gpu: &Gpu, any: &'a dyn Any) -> Result<Option<Self>> {
        if let Some(layer) = Fractional::lower(gpu, any)? {
            return Ok(Some(Self {
                fractional: Some(Box::new(layer)),
                rank: 0,
                ceil: false,
                words: [0; 24],
            }));
        }
        macro_rules! register {
            ($make:ident, $($name:ident),*) => {$(
                if let Some(layer) = any.downcast_ref::<nn::$name>() {
                    return Self::$make(layer).map(Some);
                }
            )*};
        }
        register!(standard, PoolNd, MaxPool1d, MaxPool3d, AvgPool1d, AvgPool3d);
        register!(
            adaptive,
            AdaptivePoolNd,
            AdaptiveAvgPool1d,
            AdaptiveAvgPool3d,
            AdaptiveMaxPool1d,
            AdaptiveMaxPool3d
        );
        register!(lp, LpPoolNd, LpPool1d, LpPool2d, LpPool3d);
        macro_rules! axes {
            ($($rank:literal),*) => {$(
                if let Some(layer) = any.downcast_ref::<nn::AdaptivePoolAxes<$rank>>() {
                    let size = layer.output_size().map(|n| n.unwrap_or(0));
                    return Self::adaptive_size(&size, layer.is_max()).map(Some);
                }
            )*};
        }
        axes!(1, 2, 3);
        Ok(None)
    }

    // Deterministic pools retain only their checked geometry. Fractional
    // pooling also borrows a host RNG and cannot be detached this way.
    pub(super) fn geometry(&self) -> Result<PoolOp<'static>> {
        if self.is_fractional() {
            return Err(invalid("compact fractional pooling requires an RNG stream"));
        }
        Ok(PoolOp {
            fractional: None,
            rank: self.rank,
            ceil: self.ceil,
            words: self.words,
        })
    }

    pub(super) fn needs_cache(&self) -> bool {
        self.words[3] & (MAXIMUM | LP) != 0
    }

    pub(super) fn standard(layer: &nn::PoolNd) -> Result<Self> {
        let c = layer.config();
        Self::window(
            c,
            if layer.is_max() {
                MAXIMUM
            } else if c.count_include_pad {
                INCLUDE_PAD
            } else {
                0
            },
        )
    }

    pub(super) fn lp_geometry(layer: &nn::LpPoolNd) -> Result<Self> {
        Self::window(layer.config(), LP)
    }

    fn lp(layer: &nn::LpPoolNd) -> Result<Self> {
        let p = layer.p() as f32;
        if !p.is_normal() || !p.recip().is_normal() {
            return Err(invalid("Lp pooling exponent outside GPU F32 range"));
        }
        let mut op = Self::lp_geometry(layer)?;
        op.words[11] = p.to_bits();
        Ok(op)
    }

    fn window(c: &nn::PoolConfig, flags: u32) -> Result<Self> {
        let mut words = [0; 24];
        words[3] = flags;
        words[7] = c
            .divisor_override
            .unwrap_or(0)
            .try_into()
            .map_err(|_| invalid("pool divisor exceeds GPU range"))?;
        words[8..11].copy_from_slice(&dimensions(&c.kernel_size, 1)?);
        words[12..15].copy_from_slice(&dimensions(&c.stride, 1)?);
        words[16..19].copy_from_slice(&dimensions(&c.padding, 0)?);
        words[20..23].copy_from_slice(&dimensions(&c.dilation, 1)?);
        for axis in 0..3 {
            if words[8 + axis] == 1 {
                words[20 + axis] = 1;
            }
        }
        if words[8..11]
            .iter()
            .try_fold(1u32, |n, &v| n.checked_mul(v))
            .is_none()
        {
            return Err(invalid("pooling kernel exceeds GPU indexing range"));
        }
        Ok(Self {
            fractional: None,
            rank: c.kernel_size.len(),
            ceil: c.ceil_mode,
            words,
        })
    }

    pub(super) fn adaptive(layer: &nn::AdaptivePoolNd) -> Result<Self> {
        Self::adaptive_size(layer.output_size(), layer.is_max())
    }

    pub(super) fn adaptive_size(size: &[usize], maximum: bool) -> Result<Self> {
        let mut words = [0; 24];
        words[3] = ADAPTIVE | u32::from(maximum);
        words[4..7].copy_from_slice(&dimensions(size, 1)?);
        words[20..23].fill(1);
        Ok(Self {
            fractional: None,
            rank: size.len(),
            ceil: false,
            words,
        })
    }

    pub(super) fn index_layout(&self, shape: &[usize]) -> Result<([u32; 24], Vec<usize>, bool)> {
        let (mut p, output, partition) = self.layout(shape)?;
        p[3] |= SAVE;
        let disjoint = partition
            || (p[3] & ADAPTIVE == 0 && (0..3).all(|i| (p[8 + i] - 1) * p[20 + i] < p[12 + i]));
        Ok((p, output, disjoint))
    }

    pub(super) fn layout(&self, shape: &[usize]) -> Result<([u32; 24], Vec<usize>, bool)> {
        if let Some(layer) = self.fractional.as_deref() {
            let (p, shape) = layer.layout(shape)?;
            return Ok((p, shape, false));
        }
        if shape.len() != self.rank + 1 && shape.len() != self.rank + 2 {
            return Err(Error::InvalidShape("pooling spatial rank mismatch".into()));
        }
        let (prefix, spatial) = shape.split_at(shape.len() - self.rank);
        let mut p = self.words;
        p[..3].copy_from_slice(&dimensions(spatial, 1)?);
        p[15] = prefix.iter().product::<usize>() as u32;
        let mut partition = true;
        for i in 0..3 {
            let n = p[i];
            if p[3] & ADAPTIVE != 0 {
                if p[4 + i] == 0 {
                    p[4 + i] = n;
                }
                if n.checked_mul(p[4 + i]).is_none() {
                    return Err(invalid("adaptive pooling grid exceeds GPU range"));
                }
                partition &= n.is_multiple_of(p[4 + i]);
                continue;
            }
            let (k, s, b, d) = (p[8 + i], p[12 + i], p[16 + i], p[20 + i]);
            let extent = (k - 1)
                .checked_mul(d)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| invalid("oversized pooling dilation"))?;
            let padded = n
                .checked_add(2 * b)
                .ok_or_else(|| invalid("oversized pooling padding"))?;
            let numerator = i64::from(padded) - i64::from(extent)
                + if self.ceil { i64::from(s) - 1 } else { 0 };
            let mut out = numerator.div_euclid(i64::from(s)) + 1;
            if self.ceil && (out - 1) * i64::from(s) >= i64::from(n + b) {
                out -= 1;
            }
            if out <= 0 || (out - 1) * i64::from(s) + i64::from(extent) > i64::from(u32::MAX) {
                return Err(Error::InvalidShape(
                    "invalid or oversized pooling window".into(),
                ));
            }
            p[4 + i] = out as u32;
            if d > n
                && b > 0
                && (0..p[4 + i].min(b.div_ceil(s))).any(|j| {
                    let left = b - j * s;
                    (d - left % d) % d >= n
                })
            {
                return Err(Error::InvalidShape(
                    "pooling window contains no valid input".into(),
                ));
            }
            partition &= k == s && b == 0 && d == 1 && n.is_multiple_of(k);
        }
        let mut shape = prefix.to_vec();
        shape.extend(p[7 - self.rank..7].iter().map(|&v| v as usize));
        Ok((p, shape, partition))
    }

    pub(super) fn jvp(&self, x: &GpuTensor, dx: &GpuTensor) -> Result<GpuTensor> {
        if let Some(layer) = &self.fractional {
            return layer.jvp(dx);
        }
        if self.words[3] & LP != 0 {
            let (params, shape, _) = self.layout(x.shape())?;
            let out = x.gpu.allocate(&shape)?;
            x.gpu.record(|enc| {
                x.gpu.dispatch(
                    enc,
                    &x.gpu.0.pooling[7],
                    &params,
                    &[&out.buffer, &x.buffer, &dx.buffer],
                    grid_128(out.numel()),
                )
            })?;
            return Ok(out);
        }
        if self.words[3] & MAXIMUM == 0 {
            return self.run(&x.gpu, dx, None);
        }
        let (params, shape, _) = self.layout(x.shape())?;
        let uniform = x.gpu.uniform(&params);
        max_jvp(&uniform, &x.buffer, dx, &x.gpu.0.dummy, &shape)
    }

    /// Most pools have a piecewise constant Jacobian. Only Lp contributes
    /// a smooth curvature term to the directional derivative of the adjoint.
    pub(super) fn reverse_tangent(
        &self,
        x: &GpuTensor,
        dx: &GpuTensor,
        tangent: &GpuTensor,
        grad: &GpuTensor,
        dgrad: &GpuTensor,
    ) -> Result<GpuTensor> {
        if self.words[3] & LP == 0 {
            return self.run(&x.gpu, x, Some(dgrad));
        }
        let (mut params, shape, _) = self.layout(x.shape())?;
        params[3] |= SAVE;
        let gpu = &x.gpu;
        let sums = gpu.allocate(&shape)?;
        let out = gpu.allocate(x.shape())?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.pooling[0],
                &params,
                &[&sums.buffer, &x.buffer],
                grid_128(sums.numel()),
            )?;
            gpu.dispatch(
                enc,
                &gpu.0.pooling[8],
                &params,
                &[
                    &out.buffer,
                    &x.buffer,
                    &grad.buffer,
                    &sums.buffer,
                    &dx.buffer,
                    &tangent.buffer,
                    &dgrad.buffer,
                ],
                grid_128(out.numel()),
            )
        })?;
        Ok(out)
    }

    pub(super) fn run(
        &self,
        gpu: &Gpu,
        x: &GpuTensor,
        dy: Option<&GpuTensor>,
    ) -> Result<GpuTensor> {
        gpu.check(x)?;
        if x.tokens.is_some() || dy.is_some_and(|grad| grad.tokens.is_some()) {
            return Err(invalid("pooling requires F32 values and gradients"));
        }
        if let Some(layer) = &self.fractional {
            return layer.run(x, dy);
        }
        let (mut words, shape, partition) = self.layout(x.shape())?;
        if dy.is_none() && words[3] == ADAPTIVE && words[4..7] == [1; 3] {
            let width = x.numel() / words[15] as usize;
            if width >= 128 {
                return x
                    .reshape(&[words[15] as usize, width])?
                    .mean_dim(1, false)?
                    .reshape(&shape);
            }
        }
        if let Some(dy) = dy {
            gpu.check(dy)?;
            if dy.shape() != shape {
                return Err(Error::InvalidShape(
                    "pool gradient must match output".into(),
                ));
            }
            if self.needs_cache() {
                words[3] |= SAVE;
            }
        }
        let out = gpu.allocate(if dy.is_some() { x.shape() } else { &shape })?;
        let uniform = gpu.uniform(&words);
        let dispatch = |which: usize, bufs: &[&Buffer], grid: &GpuTensor| {
            let groups = (grid.numel() as u32).div_ceil(128);
            gpu.bind(
                &gpu.0.pooling[which],
                &uniform,
                bufs,
                [groups.min(65535), groups.div_ceil(65535)],
            )
        };
        gpu.record(|enc| {
            if let Some(dy) = dy {
                if partition && words[3] & MAXIMUM != 0 {
                    dispatch(2, &[&out.buffer, &x.buffer, &dy.buffer], dy)?.encode(enc);
                } else {
                    let aux;
                    let saved = if words[3] & SAVE != 0 {
                        aux = gpu.allocate(&shape)?;
                        dispatch(0, &[&aux.buffer, &x.buffer], &aux)?.encode(enc);
                        &aux.buffer
                    } else {
                        &gpu.0.dummy
                    };
                    dispatch(1, &[&out.buffer, &x.buffer, &dy.buffer, saved], &out)?.encode(enc);
                }
            } else {
                dispatch(0, &[&out.buffer, &x.buffer], &out)?.encode(enc);
            }
            Ok(out)
        })
    }
}

fn max_jvp(
    uniform: &Buffer,
    primal: &Buffer,
    dx: &GpuTensor,
    indices: &Buffer,
    shape: &[usize],
) -> Result<GpuTensor> {
    let gpu = &dx.gpu;
    let dy = gpu.allocate(shape)?;
    gpu.record(|enc| {
        gpu.bind(
            &gpu.0.pooling[6],
            uniform,
            &[&dy.buffer, primal, &dx.buffer, indices],
            grid_128(dy.numel()),
        )?
        .encode(enc);
        Ok(dy)
    })
}

macro_rules! pool_api {
    ($forward:ident,$backward:ident,$ty:ident,$make:ident) => {
        pub fn $forward(&self, x: &GpuTensor, layer: &nn::$ty) -> Result<GpuTensor> {
            PoolOp::$make(layer)?.run(self, x, None)
        }
        pub fn $backward(
            &self,
            x: &GpuTensor,
            layer: &nn::$ty,
            dy: &GpuTensor,
        ) -> Result<GpuTensor> {
            PoolOp::$make(layer)?.run(self, x, Some(dy))
        }
    };
}

impl Gpu {
    pool_api!(pool_nd, pool_nd_backward, PoolNd, standard);
    pool_api!(
        adaptive_pool_nd,
        adaptive_pool_nd_backward,
        AdaptivePoolNd,
        adaptive
    );
    pool_api!(lp_pool_nd, lp_pool_nd_backward, LpPoolNd, lp);
}
