use super::{invalid, nonnegative};
use crate::{Result, Tensor};
use std::collections::HashSet;

fn unique(parameters: &[Tensor]) -> impl Iterator<Item = &Tensor> {
    let mut seen = HashSet::with_capacity(parameters.len());
    parameters.iter().filter(move |p| seen.insert(p.id()))
}

/// A summary of accumulated gradients. Shared parameter handles count once.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GradientStats {
    pub tensors_with_grad: usize,
    pub tensors_without_grad: usize,
    pub elements: usize,
    pub zeros: usize,
    pub nonfinite: usize,
    /// Largest absolute finite entry, or zero if there is none.
    pub max_abs_finite: f64,
}

/// Inspect gradient buffers without materializing copies or modifying their graphs.
pub fn gradient_stats(parameters: &[Tensor]) -> GradientStats {
    let mut stats = GradientStats::default();
    for p in unique(parameters) {
        if let Some(g) = p.grad_slice() {
            stats.tensors_with_grad += 1;
            stats.elements += g.len();
            for &v in g.iter() {
                if v.is_finite() {
                    stats.max_abs_finite = stats.max_abs_finite.max(v.abs());
                    stats.zeros += usize::from(v == 0.0);
                } else {
                    stats.nonfinite += 1;
                }
            }
        } else {
            stats.tensors_without_grad += 1;
        }
    }
    stats
}

/// An absent gradient passes the finite check. Stops at the first NaN or infinity.
pub fn gradients_are_finite(parameters: &[Tensor]) -> bool {
    parameters.iter().all(|p| {
        p.grad_slice()
            .is_none_or(|g| g.iter().all(|v| v.is_finite()))
    })
}

// Use fast kernels for common orders. Scale unusual orders and extreme Euclidean
// norms so intermediate overflow/underflow alone does not destroy the result.
fn norm(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if p == 0.0 {
        return values.iter().filter(|&&v| v != 0.0).count() as f64;
    }
    if p == 1.0 {
        return values.iter().map(|v| v.abs()).sum();
    }
    if p == 2.0 {
        let sum: f64 = values.iter().map(|v| v * v).sum();
        if sum.is_normal() || sum.is_nan() {
            return sum.sqrt();
        }
    }
    let mut scale = if p < 0.0 { f64::INFINITY } else { 0.0 };
    for &v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        scale = if p < 0.0 {
            scale.min(v.abs())
        } else {
            scale.max(v.abs())
        };
    }
    if p.is_infinite() || scale == 0.0 || scale.is_infinite() {
        return scale;
    }
    let sum: f64 = if p == 2.0 {
        values.iter().map(|v| (v / scale).powi(2)).sum()
    } else if p < 0.0 {
        values.iter().map(|v| (scale / v.abs()).powf(-p)).sum()
    } else {
        values.iter().map(|v| (v.abs() / scale).powf(p)).sum()
    };
    scale * sum.powf(1.0 / p)
}

fn check_order(order: f64) -> Result<()> {
    if order.is_nan() {
        Err(invalid("norm order cannot be NaN"))
    } else {
        Ok(())
    }
}
fn tensor_norm(values: &[f64], order: f64) -> Result<f64> {
    if values.is_empty() && (order < 0.0 || order.is_infinite()) {
        return Err(invalid("empty tensor has no norm for this order"));
    }
    Ok(norm(values, order))
}
fn total(norms: &[f64], order: f64, error_if_nonfinite: bool) -> Result<f64> {
    let value = norm(norms, order);
    if error_if_nonfinite && !value.is_finite() {
        return Err(invalid("total norm is nonfinite"));
    }
    Ok(value)
}

/// Norm of per-tensor norms, as in torch.nn.utils.get_total_norm. Reads the
/// logical **tensor values** in F64. Order zero counts tensors with a nonzero
/// norm. Repeated entries count separately. An empty input list has norm zero.
pub fn get_total_norm(tensors: &[Tensor], order: f64, error_if_nonfinite: bool) -> Result<f64> {
    check_order(order)?;
    let mut norms = Vec::with_capacity(tensors.len());
    for t in tensors {
        if !t.dtype().is_floating() {
            return Err(invalid("a floating tensor is required to compute a norm"));
        }
        norms.push(t.with_f64_data(|v| tensor_norm(v, order))?);
    }
    total(&norms, order, error_if_nonfinite)
}

/// Measure existing **gradient buffers**, skipping missing gradients and counting
/// tied parameter identities once. Gradient arithmetic uses F64 accumulators.
pub fn total_grad_norm(parameters: &[Tensor], order: f64, error_if_nonfinite: bool) -> Result<f64> {
    check_order(order)?;
    let mut norms = Vec::with_capacity(parameters.len());
    for p in unique(parameters) {
        if let Some(g) = p.grad_slice() {
            norms.push(tensor_norm(&g, order)?);
        }
    }
    total(&norms, order, error_if_nonfinite)
}

fn scale<'a>(parameters: impl Iterator<Item = &'a Tensor>, factor: f64) {
    if factor >= 1.0 {
        return;
    }
    for p in parameters {
        if let Some(mut g) = p.grad_slice_mut() {
            g.iter_mut().for_each(|v| *v *= factor);
        }
    }
}

/// Clip accumulated gradients using a previously measured global norm and
/// PyTorch's coefficient min(1, maximum / (total_norm + 1e-6)). A supplied
/// NaN propagates. A positive infinity supplies a zero coefficient.
pub fn clip_grads_with_norm(parameters: &[Tensor], maximum: f64, total_norm: f64) -> Result<()> {
    nonnegative(maximum, "gradient norm limit")?;
    if total_norm < 0.0 {
        return Err(invalid("total norm cannot be negative"));
    }
    scale(unique(parameters), maximum / (total_norm + 1e-6));
    Ok(())
}

/// Measure and clip global gradient norm in place, returning the norm before
/// clipping. With error_if_nonfinite, an invalid norm leaves every buffer intact.
pub fn clip_grad_norm(
    parameters: &[Tensor],
    maximum: f64,
    order: f64,
    error_if_nonfinite: bool,
) -> Result<f64> {
    nonnegative(maximum, "gradient norm limit")?;
    let value = total_grad_norm(parameters, order, error_if_nonfinite)?;
    clip_grads_with_norm(parameters, maximum, value)?;
    Ok(value)
}

pub(super) fn clamp<'a>(parameters: impl Iterator<Item = &'a Tensor>, maximum: f64) {
    for p in parameters {
        if let Some(mut g) = p.grad_slice_mut() {
            g.iter_mut().for_each(|v| *v = v.clamp(-maximum, maximum));
        }
    }
}
/// Clamp each existing gradient buffer in place, preserving NaN entries.
pub fn clip_grad_value(parameters: &[Tensor], maximum: f64) -> Result<()> {
    nonnegative(maximum, "gradient value limit")?;
    clamp(unique(parameters), maximum);
    Ok(())
}

pub(super) fn validate_optimizer_gradients(parameters: &[Tensor]) -> Result<()> {
    for p in parameters {
        if !p.is_leaf() || !p.requires_grad() || !p.all_finite() {
            return Err(invalid("parameter is not a finite trainable leaf"));
        }
        if p.grad_slice()
            .is_some_and(|g| g.len() != p.numel() || g.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid("invalid or nonfinite gradient"));
        }
    }
    Ok(())
}

pub(super) fn optimizer_clip_norm(parameters: &[Tensor], maximum: f64, p: f64) -> Result<f64> {
    nonnegative(maximum, "gradient norm limit")?;
    if p.is_nan() || p <= 0.0 {
        return Err(invalid("norm type must be positive"));
    }
    validate_optimizer_gradients(parameters)?;
    let norms: Vec<_> = parameters
        .iter()
        .filter_map(|t| t.grad_slice().map(|g| norm(&g, p)))
        .collect();
    let value = total(&norms, p, true)?;
    // Existing Optimizer uses the exact coefficient, including at the boundary.
    if value > maximum {
        scale(unique(parameters), maximum / value);
    }
    Ok(value)
}
