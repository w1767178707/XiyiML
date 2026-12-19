//! Equal-shape F32 regression kernels. Broadcast and mixed dtype inputs use
//! the composed tensor operations in the parent module.
use super::{Reduction, reduce, scale_seed};
use crate::{DType, Error, Result, Tensor};

#[derive(Clone, Copy)]
pub(super) enum Penalty {
    Absolute,
    Huber(f64),
    SmoothL1(f64),
}

pub(super) fn huber_slope(d: &Tensor, delta: f64) -> Result<Tensor> {
    let interior = d.abs()?.lt(&Tensor::full(&[], delta, d.dtype())?)?;
    Tensor::where_cond(&interior, d, &d.detach().clamp(-delta, delta)?)
}

pub(super) fn fused(
    x: &Tensor,
    y: &Tensor,
    penalty: Penalty,
    reduction: Reduction,
) -> Option<Result<Tensor>> {
    let scalar = matches!(reduction, Reduction::Mean | Reduction::Sum);
    if x.dtype() != DType::F32
        || y.dtype() != DType::F32
        || x.shape_ref() != y.shape_ref()
        || (!scalar && matches!(penalty, Penalty::SmoothL1(_)))
    {
        return None;
    }
    let _profile = crate::profiler::record_operation(
        match penalty {
            Penalty::Absolute => "loss::mae",
            Penalty::Huber(_) => "loss::huber",
            Penalty::SmoothL1(_) => "loss::smooth_l1",
        },
        &[x, y],
    );
    Some(run(x, y, penalty, reduction, scalar))
}

fn run(
    x: &Tensor,
    y: &Tensor,
    penalty: Penalty,
    reduction: Reduction,
    scalar: bool,
) -> Result<Tensor> {
    let scale = match penalty {
        Penalty::SmoothL1(beta) if beta != 1. => Some(1. / beta),
        _ => None,
    };
    let shape = x.shape_ref();
    let mut result = x.with_f32_data(|a| {
        y.with_f32_data(|b| {
            let differences = a.iter().zip(b).map(|(&p, &t)| p - t);
            match penalty {
                Penalty::Absolute => forward(differences.map(f32::abs), reduction, shape),
                Penalty::Huber(1.) | Penalty::SmoothL1(1.) => forward(
                    differences.map(|d| {
                        let v = d.abs();
                        if v < 1. { (0.5 * v) * v } else { v - 0.5 }
                    }),
                    reduction,
                    shape,
                ),
                Penalty::Huber(delta) | Penalty::SmoothL1(delta) => {
                    let factor = scale.unwrap_or(1.);
                    forward(
                        differences.map(|d| {
                            let v = f64::from(d.abs());
                            let raw = if v < delta {
                                0.5 * v * v
                            } else {
                                delta * (v - 0.5 * delta)
                            };
                            // SmoothL1 scales the rounded Huber result.
                            (f64::from(raw as f32) * factor) as f32
                        }),
                        reduction,
                        shape,
                    )
                }
            }
        })
    })?;
    if !result.all_finite() && (!x.all_finite() || !y.all_finite()) {
        return Err(Error::InvalidArgument("loss inputs must be finite".into()));
    }
    let (need_x, need_y) = (x.requires_grad(), y.requires_grad());
    if crate::is_grad_enabled() && (need_x || need_y) {
        // Recompute the cheap residual directly from version-checked parents.
        // Scalar losses need neither a retained residual nor a full seed vector.
        let (lhs, rhs) = (x.clone(), y.clone());
        let (p, t) = (x.clone(), y.clone());
        result = result.with_optional_vjp(
            vec![x.clone(), y.clone()],
            move |g| {
                let mut grad = lhs
                    .with_f32_data(|a| rhs.with_f32_data(|b| backward(a, b, penalty, g, scalar)));
                if !need_x {
                    for v in &mut grad {
                        *v = -*v;
                    }
                    return Ok(vec![None, Some(grad)]);
                }
                let negative = need_y.then(|| grad.iter().map(|v| -v).collect());
                Ok(vec![Some(grad), negative])
            },
            move |g| {
                let d = p.sub(&t)?;
                let slope = match penalty {
                    Penalty::Absolute => d.detach().sign()?,
                    Penalty::Huber(delta) | Penalty::SmoothL1(delta) => huber_slope(&d, delta)?,
                };
                let grad = g.mul(&slope)?;
                let negative = need_y.then(|| grad.neg()).transpose()?;
                Ok(vec![need_x.then_some(grad), negative])
            },
        );
        if scalar {
            let value = result.item()?;
            if let Some(c) = scale {
                result = scale_seed(result, value, c)?;
            }
            if reduction == Reduction::Mean {
                result = scale_seed(result, value, 1. / x.numel() as f64)?;
            }
        }
    }
    if reduction == Reduction::BatchMean {
        reduce(result, reduction)
    } else {
        Ok(result)
    }
}

fn backward(a: &[f32], b: &[f32], penalty: Penalty, g: &[f64], scalar: bool) -> Vec<f64> {
    let diff = a.iter().zip(b).map(|(&x, &y)| x - y);
    match penalty {
        Penalty::Absolute => gradient(
            diff.map(|d| f64::from(d > 0.) - f64::from(d < 0.)),
            g,
            scalar,
        ),
        Penalty::Huber(1.) | Penalty::SmoothL1(1.) => {
            gradient(diff.map(|d| f64::from(d.clamp(-1., 1.))), g, scalar)
        }
        Penalty::Huber(delta) | Penalty::SmoothL1(delta) => {
            gradient(diff.map(|d| f64::from(d).clamp(-delta, delta)), g, scalar)
        }
    }
}

fn forward(
    values: impl ExactSizeIterator<Item = f32>,
    reduction: Reduction,
    shape: &[usize],
) -> Result<Tensor> {
    let n = values.len();
    if matches!(reduction, Reduction::Sum | Reduction::Mean) {
        let sum = values.map(f64::from).sum::<f64>();
        let value = if reduction == Reduction::Mean {
            sum / n as f64
        } else {
            sum
        };
        Tensor::from_f32_values(vec![value as f32], vec![])
    } else {
        Tensor::from_f32_values(values.collect(), shape.to_vec())
    }
}

fn gradient(slope: impl Iterator<Item = f64>, g: &[f64], scalar: bool) -> Vec<f64> {
    if scalar {
        slope.map(|v| v * g[0]).collect()
    } else {
        slope.zip(g).map(|(v, &seed)| v * seed).collect()
    }
}
