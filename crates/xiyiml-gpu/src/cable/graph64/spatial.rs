//! Spatial graph primitives. Layout and shape validation are shared with F32.
//! The forward, transpose, JVP and curvature products stay in device F64.
use super::*;
use crate::accelerate::rearrange::{Rearrange as R, channel_layout, pixel_layout, unflatten_shape};
use crate::patches::Patches;
use crate::vision_ops::{GpuMaxUnpool, affine_layout};

mod direct;
mod grid;
pub(super) use grid::Grid;
mod pool;
mod resize;

#[derive(Debug, Clone)]
pub(super) enum Layer<'a> {
    Pool(pool::Pool<'a>),
    Unpool(GpuMaxUnpool, &'a nn::MaxUnpoolPlan),
    Rearrange(R),
    Pad(Vec<isize>, nn::PaddingMode),
    Affine(Vec<usize>, bool),
}

fn resize(size: impl Into<Vec<usize>>, mode: nn::InterpolationMode, align: bool, aa: bool) -> R {
    let mut options = nn::InterpolationOptions::sized(mode, size);
    options.align_corners = align.then_some(true);
    options.antialias = aa;
    R::Resize(options)
}

impl<'a> Layer<'a> {
    pub(super) fn lower(gpu: &Gpu, any: &'a dyn Any) -> Result<Option<Self>> {
        if let Some(m) = pool::Pool::lower(gpu, any)? {
            return Ok(Some(Self::Pool(m)));
        }
        let layer = if let Some(plan) = any.downcast_ref::<nn::MaxUnpoolPlan>() {
            return Ok(Some(Self::Unpool(GpuMaxUnpool::new(gpu, plan)?, plan)));
        } else if let Some(m) = any.downcast_ref::<nn::Upsample>() {
            resize(m.output_size.clone(), m.mode, m.align_corners, false)
        } else if let Some(m) = any.downcast_ref::<nn::UpsamplingNearest2d>() {
            resize(m.output_size, nn::InterpolationMode::Nearest, false, false)
        } else if let Some(m) = any.downcast_ref::<nn::UpsamplingBilinear2d>() {
            resize(m.output_size, nn::InterpolationMode::Bilinear, true, false)
        } else if let Some(m) = R::layer(any) {
            m
        } else {
            return Ok(None);
        };
        Ok(Some(Self::Rearrange(layer)))
    }

    pub(super) fn function(f: &F) -> Result<Self> {
        Ok(match f {
            F::Pad(widths, mode) => Self::Pad(widths.clone(), *mode),
            F::Interpolate(m) => Self::Rearrange(resize(
                m.output_size.clone(),
                m.mode,
                m.align_corners,
                false,
            )),
            F::InterpolateAntialias(size, mode, align) => {
                Self::Rearrange(resize(*size, *mode, *align, true))
            }
            F::AffineGrid(size, align) => Self::Affine(size.clone(), *align),
            _ => return Err(invalid("invalid spatial operation")),
        })
    }

    pub(super) fn checkpoint_config(&self) -> String {
        match self {
            Self::Pool(m) if m.op.is_fractional() => m.op.checkpoint_stream().unwrap().1,
            Self::Unpool(_, plan) => format!(
                "unpool/{:?}/{:?}/{:?}",
                plan.input_shape(),
                plan.output_shape(),
                plan.destinations()
            ),
            // All other spatial configurations contain only geometry and options.
            _ => format!("{self:?}"),
        }
    }

    pub(super) fn sync_rng(&self, gpu: &Gpu) -> Result<()> {
        if let Self::Pool(m) = self {
            m.op.sync_rng(gpu)?;
        }
        Ok(())
    }
    pub(super) fn stream(&self) -> Option<&Buffer> {
        if let Self::Pool(m) = self {
            m.op.fractional_stream()
        } else {
            None
        }
    }

    pub(super) fn forward(&self, x: &V, history: &mut Saved) -> Result<V> {
        if x.token_info().is_some() {
            return Err(invalid("spatial operations require a floating-point input"));
        }
        match self {
            Self::Pool(m) => m.forward(x, history),
            _ => self.transform(x, x, false, false),
        }
    }
    pub(super) fn reverse(&self, x: &V, g: &V, history: &Saved) -> Result<V> {
        match self {
            Self::Pool(m) => m.reverse(x, g, history, None),
            _ => self.transform(x, g, true, false),
        }
    }
    pub(super) fn jvp(&self, x: &V, dx: &V, history: &Saved) -> Result<V> {
        match self {
            Self::Pool(m) => m.jvp(x, dx, history),
            _ => self.transform(x, dx, false, true),
        }
    }
    pub(super) fn curvature(
        &self,
        x: &V,
        dx: &V,
        g: &V,
        dy: &V,
        history: &Saved,
    ) -> Result<Option<V>> {
        match self {
            Self::Pool(m) if m.nonlinear() => m.reverse(x, g, history, Some((dx, dy))).map(Some),
            _ => Ok(None),
        }
    }
    fn transform(&self, x: &V, v: &V, reverse: bool, jvp: bool) -> Result<V> {
        let m = match self {
            Self::Pool(_) => unreachable!(),
            Self::Unpool(plan, _) => return unpool(v, plan, reverse),
            Self::Affine(size, align) => return affine(v, size, *align, reverse),
            Self::Pad(widths, mode) => return pad(x, v, widths, *mode, reverse, jvp),
            Self::Rearrange(m) => m,
        };
        match m {
            R::Resize(options) => resize::apply(x, v, options, reverse),
            R::Unpool(plan) => unpool(v, plan, reverse),
            R::Pixel(r) | R::Unpixel(r) => {
                let (shape, split, axes) =
                    pixel_layout(v.shape(), *r, matches!(m, R::Unpixel(_)) ^ reverse)?;
                if *r == 1 {
                    return Ok(v.clone());
                }
                v.reshape(&split)?.permute64(&axes)?.reshape(&shape)
            }
            R::Channel(groups) => {
                let mut split = channel_layout(v.shape(), *groups)?;
                if split[1] == 1 || split[2] == 1 {
                    return Ok(v.clone());
                }
                if reverse {
                    split.swap(1, 2);
                }
                v.reshape(&split)?.swap(1, 2)?.reshape(v.shape())
            }
            R::Unflatten(d, sizes) => {
                if reverse {
                    return v.reshape(x.shape());
                }
                let shape = unflatten_shape(v.shape(), *d, sizes)?;
                v.reshape(&map::inferred_shape(v.numel(), &shape)?)
            }
            R::Unfold(m) => patches(v, Patches::from_image(x.shape(), m)?, reverse),
            R::Fold(m) => patches(v, Patches::from_columns(x.shape(), m)?, !reverse),
            R::Pad(widths, mode) => {
                let rank = widths.len() / 2 + 1;
                if ![rank, rank + 1].contains(&x.shape().len()) {
                    return Err(invalid("expected channel-first input with optional batch"));
                }
                pad(x, v, widths, *mode, reverse, jvp)
            }
        }
    }
}

fn pad(
    x: &V,
    v: &V,
    widths: &[isize],
    mode: nn::PaddingMode,
    reverse: bool,
    jvp: bool,
) -> Result<V> {
    let mode = if jvp && matches!(mode, nn::PaddingMode::Constant(_)) {
        nn::PaddingMode::Constant(0.)
    } else {
        mode
    };
    conv64::Conv::pad64(v, x.shape(), reverse, widths, mode)
}

fn patches(v: &V, plan: Patches, fold: bool) -> Result<V> {
    let gpu = v.gpu();
    let out_shape = if fold {
        &plan.image[..]
    } else {
        &plan.columns[..]
    };
    let expected = if fold {
        &plan.columns[..]
    } else {
        &plan.image[..]
    };
    if v.shape() != expected {
        return Err(invalid("Fold/Unfold input shape mismatch"));
    }
    if plan.is_identity() {
        return v.reshape(out_shape);
    }
    let dst = V::allocate(gpu, out_shape)?;
    let args = plan.params(dst.numel());
    let kernels = gpu.cached_program(
        &gpu.0.patches64,
        ["unfold", "fold"],
        &[],
        concat!(
            "enable wgpu_f64;\nalias PatchReal=f64;\n",
            include_str!("../../patches.wgsl")
        ),
    )?;
    gpu.record(|e| {
        gpu.dispatch(
            e,
            &kernels[fold as usize],
            &args,
            &[v.buffer(), dst.buffer()],
            grid_128(dst.numel()),
        )
    })?;
    Ok(dst)
}

fn unpool(v: &V, plan: &GpuMaxUnpool, reverse: bool) -> Result<V> {
    let gpu = v.gpu();
    let (src, dst) = if reverse {
        (&plan.output, &plan.input)
    } else {
        (&plan.input, &plan.output)
    };
    if v.shape() != src {
        return Err(invalid("max-unpool input shape mismatch"));
    }
    let y = V::allocate(gpu, dst)?;
    let kernels = gpu.cached_program(
        &gpu.0.unpool64,
        ["unpool", "unpool_vjp"],
        &[],
        concat!(
            "enable wgpu_f64;\nalias SpatialReal=f64;\n",
            include_str!("../../vision_ops/unpool.wgsl")
        ),
    )?;
    let n = plan.input.iter().product::<usize>();
    gpu.record(|e| {
        if !reverse {
            e.clear_buffer(y.buffer());
        }
        gpu.dispatch(
            e,
            &kernels[reverse as usize],
            &[n as u32, 0, 0, 0],
            &[v.buffer(), &plan.indices, y.buffer()],
            grid_128(n),
        )
    })?;
    Ok(y)
}

fn affine(v: &V, size: &[usize], align: bool, reverse: bool) -> Result<V> {
    let gpu = v.gpu();
    let (shape, cfg) = affine_layout(gpu, size, align)?;
    let d = cfg[3] as usize;
    let theta = [size[0], d, d + 1];
    let (input, dest) = if reverse {
        (&shape[..], &theta[..])
    } else {
        (&theta[..], &shape[..])
    };
    if v.shape() != input {
        return Err(invalid("affine_grid input shape mismatch"));
    }
    let y = V::allocate(gpu, dest)?;
    let grid = if reverse {
        let n = y.numel() as u32;
        [n.min(65535), n.div_ceil(65535)]
    } else {
        grid_128(y.numel() / d)
    };
    let kernels = gpu.cached_program(
        &gpu.0.affine64,
        ["affine_grid", "affine_vjp"],
        &[],
        concat!(
            "enable wgpu_f64;\nalias SpatialReal=f64;\n",
            include_str!("../../vision_ops/affine.wgsl")
        ),
    )?;
    gpu.record(|e| {
        gpu.dispatch(
            e,
            &kernels[reverse as usize],
            &cfg,
            &[v.buffer(), y.buffer()],
            grid,
        )
    })?;
    Ok(y)
}
