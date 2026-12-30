use super::*;
use crate::resample::{resize_axes, valid_resize};

pub(super) fn apply(x: &V, v: &V, options: &nn::InterpolationOptions, reverse: bool) -> Result<V> {
    let (size, factors) = options.resolve(x.shape())?;
    let align = options.align_corners.unwrap_or(false);
    let aa = options.antialias;
    let mode = options.mode;
    if !valid_resize(mode, align, aa, size.len()) {
        return Err(invalid(
            "incompatible interpolation mode, input or spatial rank",
        ));
    }
    let gpu = x.gpu();
    let mut shape = x.shape().to_vec();
    shape[2..].copy_from_slice(&size);
    gpu.check_cable_shape(&shape)?;
    if reverse && v.shape() != shape {
        return Err(invalid("interpolation gradient shape mismatch"));
    }
    if matches!(mode, nn::InterpolationMode::Area) {
        let avg = pool::Pool::average(size)?;
        return if reverse {
            avg.reverse(x, v, &Saved::None, None)
        } else {
            avg.forward(v, &mut Saved::None)
        };
    }
    let axes = resize_axes(
        x.shape(),
        &shape,
        mode,
        align,
        aa,
        factors.as_deref(),
        reverse,
    );
    let mut src = v.clone();
    for (axis, key) in axes {
        let mut dst = src.shape().to_vec();
        dst[axis] = if reverse {
            x.shape()[axis]
        } else {
            shape[axis]
        };
        let y = V::allocate(gpu, &dst)?;
        let table = gpu.filter(key.double(), mode)?;
        let kernels = gpu.cached_program(
            &gpu.0.resample64,
            ["resample"],
            &[],
            concat!("enable wgpu_f64;\n", include_str!("resize.wgsl")),
        )?;
        let params = [
            y.numel() as u32,
            src.shape()[axis] as u32,
            dst[axis] as u32,
            dst[axis + 1..].iter().product::<usize>() as u32,
        ];
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &kernels[0],
                &params,
                &[src.buffer(), &table, &table, y.buffer()],
                grid_128(y.numel()),
            )
        })?;
        src = y;
    }
    Ok(src)
}
