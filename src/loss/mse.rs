use crate::tensor::mean_values;
use crate::{DType, Error, Result, Tensor};
use std::ops::{Mul, Sub};

/// Call after shape and autocast dispatch. F64 storage can also read strided
/// views in logical order; the F32 fast path borrows two contiguous slices.
pub(super) fn fused(x: &Tensor, y: &Tensor) -> Option<Result<Tensor>> {
    match (x.dtype(), y.dtype()) {
        (DType::F64, DType::F64) => {
            Some(x.with_f64_data(|a| y.with_f64_data(|b| from_slices(x, y, a, b))))
        }
        (DType::F32, DType::F32) => x
            .with_contiguous_f32(|a| y.with_contiguous_f32(|b| from_slices(x, y, a, b)))
            .flatten(),
        _ => None,
    }
}

fn from_slices<T>(x: &Tensor, y: &Tensor, a: &[T], b: &[T]) -> Result<Tensor>
where
    T: Copy + Sub<Output = T> + Mul<Output = T> + Into<f64> + 'static,
{
    let _profile = crate::profiler::record_operation("loss::mse", &[x, y]);
    let n = a.len();
    let need_x = x.requires_grad();
    let need_y = y.requires_grad();
    let differences = a.iter().zip(b).map(|(&p, &t)| p - t);
    // Subtraction and squaring round in the input dtype before reduction.
    // Both operands are version checked by the tape. Recreate the residual
    // at the point of use instead of retaining another batch-sized vector.
    let mean = mean_values(differences.map(|v| (v * v).into()), n);
    // Finite inputs can legitimately overflow the squared error. Check the
    // original input contract only when the reduction signals an exception.
    if !mean.is_finite() && (!x.all_finite() || !y.all_finite()) {
        return Err(Error::InvalidArgument("loss inputs must be finite".into()));
    }
    if !(crate::is_grad_enabled() && (need_x || need_y)) {
        return Tensor::new_with_dtype(vec![mean], vec![], x.dtype());
    }
    let reciprocal = 1.0 / n as f64;
    // Tensor-valued functional VJPs round each intermediate cotangent to F32.
    // Ordinary backward retains F64 cotangents. A scalar reduction node keeps
    // that rounding boundary without allocating either original vector node.
    let separate_mean = x.dtype() == DType::F32;
    let (lhs, rhs) = (x.clone(), y.clone());
    let (prediction, target) = (x.clone(), y.clone());
    let reduced = Tensor::operation_with_optional_vjp(
        // The F32 scalar only carries the unnormalized cotangent. Keeping its
        // primal centered at the mean avoids an artificial overflowing sum.
        vec![mean],
        vec![],
        x.dtype(),
        vec![x.clone(), y.clone()],
        move |seed| {
            let scale = if separate_mean {
                seed[0]
            } else {
                seed[0] * reciprocal
            };
            let gradient = |sign: f64| {
                if separate_mean {
                    prediction.with_f32_data(|a| {
                        target.with_f32_data(|b| residual_vjp(a, b, scale, sign))
                    })
                } else {
                    prediction.with_f64_data(|a| {
                        target.with_f64_data(|b| residual_vjp(a, b, scale, sign))
                    })
                }
            };
            Ok(vec![
                need_x.then(|| gradient(1.0)),
                need_y.then(|| gradient(-1.0)),
            ])
        },
        move |seed| {
            let d = lhs.sub(&rhs)?;
            let scale = if separate_mean {
                seed.clone()
            } else {
                seed.scale(reciprocal)?
            };
            let gradient = scale.mul(&d)?.scale(2.0)?;
            let negative = if need_y { Some(gradient.neg()?) } else { None };
            Ok(vec![need_x.then_some(gradient), negative])
        },
    )?;
    if separate_mean {
        super::scale_seed(reduced, mean, reciprocal)
    } else {
        Ok(reduced)
    }
}

fn residual_vjp<T: Copy + Sub<Output = T> + Into<f64>>(
    a: &[T],
    b: &[T],
    scale: f64,
    sign: f64,
) -> Vec<f64> {
    Tensor::collect_gradient(
        a.iter()
            .zip(b)
            .map(|(&p, &t)| sign * (scale * (2.0 * (p - t).into()))),
    )
}
