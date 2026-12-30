//! Differentiable losses. Classification losses consume logits, never probabilities.
use crate::{Error, Result, Tensor};
mod binary;
mod classification;
mod ctc;
mod extra;
mod linear;
mod mse;
mod regression;
pub use classification::{cross_entropy, cross_entropy_with_accuracy};
pub use ctc::{CtcOptions, ctc_loss, ctc_loss_tensor};
pub use extra::*;
pub use linear::{
    DistanceFunction, LinearCrossEntropyOptions, TripletDistanceOptions, linear_cross_entropy,
    triplet_margin_with_distance_loss,
};
use regression::Penalty;

/// `BatchMean` divides the sum by the first dimension (primarily for KL).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reduction {
    None,
    Sum,
    #[default]
    Mean,
    BatchMean,
}
pub(crate) fn reduce(value: Tensor, reduction: Reduction) -> Result<Tensor> {
    match reduction {
        Reduction::None => Ok(value),
        Reduction::Sum => value.sum(),
        Reduction::Mean => value.mean(),
        Reduction::BatchMean => {
            let batch = value.shape().first().copied().unwrap_or(1);
            if batch == 0 {
                value.sum()?.scale(f64::INFINITY)
            } else {
                value.scale(1.0 / batch as f64)?.sum()
            }
        }
    }
}

// The scalar carries the original F32 rounding boundary in a functional VJP.
// Ordinary backward still uses F64 seeds. Keep the already reduced primal
// value so a finite mean cannot overflow through an intermediate sum.
fn scale_seed(reduced: Tensor, value: f64, factor: f64) -> Result<Tensor> {
    Tensor::operation_with_graph(
        vec![value],
        vec![],
        vec![reduced],
        move |g| Ok(vec![vec![g[0] * factor]]),
        move |g| Ok(vec![g.scale(factor)?]),
    )
}

#[derive(Clone, Debug)]
pub struct CrossEntropyOptions {
    pub weight: Option<Vec<f64>>,
    pub ignore_index: Option<isize>,
    pub label_smoothing: f64,
    pub reduction: Reduction,
}
impl Default for CrossEntropyOptions {
    fn default() -> Self {
        Self {
            weight: None,
            ignore_index: Some(-100),
            label_smoothing: 0.0,
            reduction: Reduction::Mean,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BinaryCrossEntropyOptions {
    pub reduction: Reduction,
    /// Constant element weights, broadcast against the logits.
    pub weight: Option<Tensor>,
    /// Constant positive-label weights, broadcast against the logits.
    pub pos_weight: Option<Tensor>,
}

fn matching_shape(prediction: &Tensor, target: &Tensor) -> Result<()> {
    if prediction.shape_ref() != target.shape_ref() {
        return Err(Error::InvalidShape(format!(
            "loss requires equal shapes, got {:?} and {:?}",
            prediction.shape(),
            target.shape()
        )));
    }
    Ok(())
}
fn matching(prediction: &Tensor, target: &Tensor) -> Result<()> {
    matching_shape(prediction, target)?;
    if !prediction.all_finite() || !target.all_finite() {
        return Err(Error::InvalidArgument("loss inputs must be finite".into()));
    }
    Ok(())
}

/// Mean squared error over all elements, with gradients for both arguments.
pub fn mse(prediction: &Tensor, target: &Tensor) -> Result<Tensor> {
    if crate::amp::promote_precision(&[prediction, target]) {
        return crate::amp::disabled(|| {
            mse(
                &prediction.to_dtype(crate::DType::F32)?,
                &target.to_dtype(crate::DType::F32)?,
            )
        });
    }
    matching_shape(prediction, target)?;
    if let Some(result) = mse::fused(prediction, target) {
        return result;
    }
    finite(prediction)?;
    finite(target)?;
    prediction.sub(target)?.powf(2.0)?.mean()
}

/// Mean absolute error with zero subgradient at the origin.
pub fn mae(prediction: &Tensor, target: &Tensor) -> Result<Tensor> {
    matching_shape(prediction, target)?;
    mae_with_reduction(prediction, target, Reduction::Mean)
}

/// Stable binary cross entropy, averaged over all elements. Targets lie in `[0, 1]`.
pub fn binary_cross_entropy_with_logits(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    if crate::amp::promote_precision(&[logits, targets]) {
        return crate::amp::disabled(|| {
            binary_cross_entropy_with_logits(
                &logits.to_dtype(crate::DType::F32)?,
                &targets.to_dtype(crate::DType::F32)?,
            )
        });
    }
    binary::logits(logits, targets, None)
}

fn finite(tensor: &Tensor) -> Result<()> {
    if !tensor.all_finite() {
        return Err(Error::InvalidArgument("loss inputs must be finite".into()));
    }
    Ok(())
}
fn layout(logits: &Tensor) -> Result<(usize, usize, usize, Vec<usize>)> {
    finite(logits)?;
    let s = logits.shape();
    if s.is_empty() {
        return Err(Error::InvalidShape(
            "classification requires a class axis".into(),
        ));
    }
    if s[if s.len() == 1 { 0 } else { 1 }] == 0 {
        return Err(Error::InvalidShape(
            "classification class axis must be nonempty".into(),
        ));
    }
    if s.len() == 1 {
        return Ok((1, s[0], 1, vec![]));
    }
    let mut target_shape = vec![s[0]];
    target_shape.extend_from_slice(&s[2..]);
    Ok((s[0], s[1], s[2..].iter().product(), target_shape))
}
fn class_weights(classes: usize, options: &CrossEntropyOptions) -> Result<Vec<f64>> {
    if !options.label_smoothing.is_finite() || !(0.0..=1.0).contains(&options.label_smoothing) {
        return Err(Error::InvalidArgument(
            "label smoothing must lie in [0,1]".into(),
        ));
    }
    let weights = options.weight.clone().unwrap_or_else(|| vec![1.0; classes]);
    if weights.len() != classes || weights.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "class weights must be finite and match the class count".into(),
        ));
    }
    Ok(weights)
}
/// Generalized CE for `[C]`, `[N,C]` or `[N,C,d1,...]`; labels omit the class axis.
/// Ignoring every target gives a NaN mean and a zero gradient, as in PyTorch.
pub fn cross_entropy_with_options(
    logits: &Tensor,
    targets: &[isize],
    options: &CrossEntropyOptions,
) -> Result<Tensor> {
    if crate::amp::promote_precision(&[logits]) {
        return crate::amp::disabled(|| {
            cross_entropy_with_options(&logits.to_dtype(crate::DType::F32)?, targets, options)
        });
    }
    classification_indices(logits, targets, options, false)
}
pub fn nll_loss(
    log_probabilities: &Tensor,
    targets: &[isize],
    options: &CrossEntropyOptions,
) -> Result<Tensor> {
    if crate::amp::promote_precision(&[log_probabilities]) {
        return crate::amp::disabled(|| {
            nll_loss(
                &log_probabilities.to_dtype(crate::DType::F32)?,
                targets,
                options,
            )
        });
    }
    if options.label_smoothing != 0.0 {
        return Err(Error::InvalidArgument(
            "NLL does not perform label smoothing".into(),
        ));
    }
    classification_indices(log_probabilities, targets, options, true)
}
fn classification_indices(
    logits: &Tensor,
    targets: &[isize],
    options: &CrossEntropyOptions,
    nll: bool,
) -> Result<Tensor> {
    let (batch, classes, spatial, target_shape) = layout(logits)?;
    let positions = batch * spatial;
    if targets.len() != positions {
        return Err(Error::InvalidShape(
            "classification label count does not match spatial positions".into(),
        ));
    }
    let weights = class_weights(classes, options)?;
    let values = logits.data();
    let mut losses = vec![0.0; positions];
    let track = crate::is_grad_enabled() && logits.requires_grad();
    let mut dx = if track {
        vec![0.0; values.len()]
    } else {
        vec![]
    };
    let mut denominator = 0.0;
    let uniform = options.label_smoothing / classes as f64;
    let uniform_mass = if uniform == 0.0 {
        0.0
    } else {
        weights.iter().map(|w| uniform * w).sum::<f64>()
    };
    for (row, &target) in targets.iter().enumerate() {
        if Some(target) == options.ignore_index {
            continue;
        }
        if target < 0 || target as usize >= classes {
            return Err(Error::InvalidArgument("class label out of range".into()));
        }
        let target = target as usize;
        denominator += weights[target];
        let n = row / spatial;
        let position = row % spatial;
        let index = |c: usize| (n * classes + c) * spatial + position;
        if nll {
            losses[row] = -weights[target] * values[index(target)];
            if track {
                dx[index(target)] = -weights[target];
            }
            continue;
        }
        let maximum = (0..classes)
            .map(|c| values[index(c)])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0;
        for c in 0..classes {
            let i = index(c);
            let e = (values[i] - maximum).exp();
            total += e;
            if track {
                dx[i] = e;
            }
        }
        let logsum = total.ln();
        let mass = (1.0 - options.label_smoothing) * weights[target] + uniform_mass;
        if uniform == 0.0 {
            losses[row] = weights[target] * ((maximum - values[index(target)]) + logsum);
            if track {
                for c in 0..classes {
                    dx[index(c)] *= mass / total;
                }
                dx[index(target)] -= weights[target];
            }
            continue;
        }
        for (c, &weight) in weights.iter().enumerate() {
            let q = (1.0 - options.label_smoothing) * f64::from(c == target) + uniform;
            losses[row] -= q * weight * (values[index(c)] - maximum - logsum);
            if track {
                dx[index(c)] = dx[index(c)] * (mass / total) - q * weight;
            }
        }
    }
    let count = positions;
    let singular = denominator == 0. && options.reduction == Reduction::Mean;
    // In a singular mean, ignored positions and unselected NLL channels have
    // no incoming edge. Multiplying a dense zero mask by infinity loses this.
    if singular && track {
        for (row, &target) in targets.iter().enumerate() {
            if Some(target) == options.ignore_index {
                continue;
            }
            let target = target as usize;
            let factor = weights[target] / denominator;
            let index = |c: usize| ((row / spatial) * classes + c) * spatial + row % spatial;
            if nll {
                dx[index(target)] = -factor;
            } else {
                for c in 0..classes {
                    dx[index(c)] = if c == target || uniform != 0. {
                        f64::NAN
                    } else {
                        factor
                    };
                }
            }
        }
    }
    let graph_logits = logits.clone();
    let graph_labels = targets.to_vec();
    let graph_options = options.clone();
    let graph_dx = (nll || singular).then(|| dx.clone());
    let raw = Tensor::operation_with_graph(
        losses,
        target_shape,
        vec![logits.clone()],
        move |g| {
            let mut result = dx.clone();
            if result.is_empty() {
                return Ok(vec![result]);
            }
            for (n, row) in result.chunks_mut(classes * spatial).enumerate() {
                for channel in row.chunks_mut(spatial) {
                    for (p, value) in channel.iter_mut().enumerate() {
                        *value *= g[n * spatial + p];
                    }
                }
            }
            Ok(vec![result])
        },
        move |g| {
            let axis = usize::from(graph_logits.ndim() > 1);
            let dtype = graph_logits.dtype();
            let shape = graph_logits.shape();
            let derivative = if let Some(ref dx) = graph_dx {
                Tensor::new_with_dtype(dx.clone(), shape, dtype)?
            } else {
                let mut q = vec![0.; graph_logits.numel()];
                for (row, &target) in graph_labels.iter().enumerate() {
                    if Some(target) == graph_options.ignore_index {
                        continue;
                    }
                    for (c, &weight) in weights.iter().enumerate() {
                        let i = ((row / spatial) * classes + c) * spatial + row % spatial;
                        q[i] = weight
                            * (uniform
                                + f64::from(c == target as usize)
                                    * (1. - graph_options.label_smoothing));
                    }
                }
                let q = Tensor::new_with_dtype(q, shape, dtype)?;
                graph_logits
                    .softmax(axis)?
                    .mul(&q.sum_axis(axis, true)?)?
                    .sub(&q)?
            };
            Ok(vec![derivative.mul(&g.unsqueeze(axis as isize)?)?])
        },
    )?;
    match options.reduction {
        Reduction::Mean if singular => {
            let sum = raw.sum()?;
            // The native smoothed objective divides hard and uniform losses
            // independently. Cancelling signed weights make that observable.
            let value = if uniform != 0. && !nll {
                let mut hard = 0.;
                let mut smooth = 0.;
                for (row, &target) in targets.iter().enumerate() {
                    if Some(target) == options.ignore_index {
                        continue;
                    }
                    let index =
                        |c: usize| ((row / spatial) * classes + c) * spatial + row % spatial;
                    let max = (0..classes)
                        .map(|c| values[index(c)])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let total = (0..classes)
                        .map(|c| (values[index(c)] - max).exp())
                        .sum::<f64>()
                        .ln();
                    let nll = |c| (max - values[index(c)]) + total;
                    let target = target as usize;
                    let w = |c: usize| options.weight.as_ref().map_or(1., |v| v[c]);
                    hard += w(target) * nll(target);
                    smooth += (0..classes).map(|c| w(c) * nll(c)).sum::<f64>();
                }
                (1. - options.label_smoothing) * (hard / denominator)
                    + uniform * (smooth / denominator)
            } else {
                sum.item()? / denominator
            };
            scale_seed(sum, value, 1.)
        }
        Reduction::Mean => raw.scale(1.0 / denominator)?.sum(),
        Reduction::BatchMean => raw.scale(1.0 / batch as f64)?.sum(),
        Reduction::Sum => raw.sum(),
        Reduction::None => {
            debug_assert_eq!(raw.numel(), count);
            Ok(raw)
        }
    }
}
/// Cross entropy with probability targets of the same shape as logits.
/// Finite targets are used as supplied. Invalid probabilities may produce
/// misleading losses or gradients. The soft-target mean divides by the number of spatial positions, as in PyTorch.
pub fn cross_entropy_soft_targets(
    logits: &Tensor,
    targets: &Tensor,
    options: &CrossEntropyOptions,
) -> Result<Tensor> {
    if crate::amp::promote_precision(&[logits, targets]) {
        return crate::amp::disabled(|| {
            cross_entropy_soft_targets(
                &logits.to_dtype(crate::DType::F32)?,
                &targets.to_dtype(crate::DType::F32)?,
                options,
            )
        });
    }
    if !logits.dtype().is_floating()
        || !targets.dtype().is_floating()
        || options.ignore_index.is_some_and(|i| i >= 0)
    {
        return Err(Error::InvalidArgument(
            "soft targets require floating tensors and a negative ignore_index".into(),
        ));
    }
    matching(logits, targets)?;
    let (batch, classes, spatial, target_shape) = layout(logits)?;
    let weights = class_weights(classes, options)?;
    let x = logits.data();
    let y = targets.data();
    let mut losses = vec![0.0; batch * spatial];
    let mut dx = vec![0.0; x.len()];
    let mut dy = vec![0.0; x.len()];
    for (row, loss) in losses.iter_mut().enumerate() {
        let n = row / spatial;
        let p = row % spatial;
        let index = |c: usize| (n * classes + c) * spatial + p;
        let maximum = (0..classes)
            .map(|c| x[index(c)])
            .fold(f64::NEG_INFINITY, f64::max);
        let logsum = (0..classes)
            .map(|c| (x[index(c)] - maximum).exp())
            .sum::<f64>()
            .ln();
        let mass = (0..classes)
            .map(|c| {
                weights[c]
                    * ((1.0 - options.label_smoothing) * y[index(c)]
                        + options.label_smoothing / classes as f64)
            })
            .sum::<f64>();
        for (c, &w) in weights.iter().enumerate() {
            let i = index(c);
            let q =
                (1.0 - options.label_smoothing) * y[i] + options.label_smoothing / classes as f64;
            let logp = x[i] - maximum - logsum;
            *loss -= w * q * logp;
            dx[i] = logp.exp() * mass - w * q;
            dy[i] = -(1.0 - options.label_smoothing) * w * logp;
        }
    }
    let x = logits.clone();
    let t = targets.clone();
    let smooth = options.label_smoothing;
    let raw = Tensor::operation_with_graph(
        losses,
        target_shape,
        vec![logits.clone(), targets.clone()],
        move |g| {
            let scale = |v: &[f64]| {
                v.iter()
                    .enumerate()
                    .map(|(i, v)| v * g[(i / (classes * spatial)) * spatial + i % spatial])
                    .collect()
            };
            Ok(vec![scale(&dx), scale(&dy)])
        },
        move |g| {
            let axis = usize::from(x.ndim() > 1);
            let mut weight_shape = vec![1; x.ndim()];
            weight_shape[axis] = classes;
            let w = Tensor::new_with_dtype(weights.clone(), weight_shape, g.dtype())?;
            let q = t
                .scale(1. - smooth)?
                .add_scalar(smooth / classes as f64)?
                .mul(&w)?;
            let seed = g.unsqueeze(axis as isize)?;
            let gx = x
                .softmax(axis)?
                .mul(&q.sum_axis(axis, true)?)?
                .sub(&q)?
                .mul(&seed)?;
            let gt = x
                .log_softmax(axis)?
                .mul(&w)?
                .scale(smooth - 1.)?
                .mul(&seed)?;
            Ok(vec![gx, gt])
        },
    )?;
    reduce(raw, options.reduction)
}
fn broadcast_constant(tensor: Option<&Tensor>, shape: &[usize]) -> Result<Vec<f64>> {
    let count: usize = shape.iter().product();
    let Some(tensor) = tensor else {
        return Ok(vec![1.0; count]);
    };
    if tensor.requires_grad() {
        return Err(Error::InvalidArgument(
            "BCE weights must be constant".into(),
        ));
    }
    let input = tensor.shape();
    if input.len() > shape.len() {
        return Err(Error::InvalidShape("loss weight rank exceeds input".into()));
    }
    let shift = shape.len() - input.len();
    if input
        .iter()
        .enumerate()
        .any(|(i, &d)| d != 1 && d != shape[i + shift])
    {
        return Err(Error::InvalidShape(
            "loss weight cannot broadcast to input".into(),
        ));
    }
    let data = tensor.data();
    if data.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(Error::InvalidArgument(
            "loss weights must be nonnegative".into(),
        ));
    }
    if input == shape {
        return Ok(data);
    }
    if count == 0 {
        return Ok(vec![]);
    }
    if data.len() == 1 {
        return Ok(vec![data[0]; count]);
    }
    if input.as_slice() == &shape[shift..] {
        return Ok(data.repeat(count / data.len()));
    }
    Ok(tensor.expand(shape)?.data())
}
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}
fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
pub fn binary_cross_entropy_with_logits_options(
    logits: &Tensor,
    targets: &Tensor,
    options: &BinaryCrossEntropyOptions,
) -> Result<Tensor> {
    if crate::amp::promote_precision(&[logits, targets]) {
        return crate::amp::disabled(|| {
            binary_cross_entropy_with_logits_options(
                &logits.to_dtype(crate::DType::F32)?,
                &targets.to_dtype(crate::DType::F32)?,
                options,
            )
        });
    }
    binary::logits(logits, targets, Some(options))
}
fn elementwise(
    prediction: &Tensor,
    target: &Tensor,
    reduction: Reduction,
    f: impl Fn(f64, f64) -> (f64, f64, f64),
) -> Result<Tensor> {
    matching(prediction, target)?;
    let mut values = vec![];
    let mut dx = vec![];
    let mut dy = vec![];
    for (x, y) in prediction.data().into_iter().zip(target.data()) {
        let (v, a, b) = f(x, y);
        values.push(v);
        dx.push(a);
        dy.push(b);
    }
    let raw = Tensor::operation(
        values,
        prediction.shape(),
        vec![prediction.clone(), target.clone()],
        move |g| {
            Ok(vec![
                dx.iter().zip(g).map(|(d, g)| d * g).collect(),
                dy.iter().zip(g).map(|(d, g)| d * g).collect(),
            ])
        },
    )?;
    reduce(raw, reduction)
}
fn regression_difference(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    finite(x)?;
    finite(y)?;
    x.sub(y)
}
/// Squared error with broadcastable inputs and an explicit reduction.
pub fn mse_with_reduction(x: &Tensor, y: &Tensor, reduction: Reduction) -> Result<Tensor> {
    if crate::amp::promote_precision(&[x, y]) {
        return crate::amp::disabled(|| {
            mse_with_reduction(
                &x.to_dtype(crate::DType::F32)?,
                &y.to_dtype(crate::DType::F32)?,
                reduction,
            )
        });
    }
    if reduction == Reduction::Mean
        && x.shape_ref() == y.shape_ref()
        && let Some(result) = mse::fused(x, y)
    {
        return result;
    }
    reduce(regression_difference(x, y)?.square()?, reduction)
}
pub fn mae_with_reduction(x: &Tensor, y: &Tensor, reduction: Reduction) -> Result<Tensor> {
    if crate::amp::promote_precision(&[x, y]) {
        return crate::amp::disabled(|| {
            mae_with_reduction(
                &x.to_dtype(crate::DType::F32)?,
                &y.to_dtype(crate::DType::F32)?,
                reduction,
            )
        });
    }
    if let Some(value) = regression::fused(x, y, Penalty::Absolute, reduction) {
        return value;
    }
    reduce(regression_difference(x, y)?.abs()?, reduction)
}
pub fn huber_loss(x: &Tensor, y: &Tensor, delta: f64, reduction: Reduction) -> Result<Tensor> {
    if crate::amp::promote_precision(&[x, y]) {
        return crate::amp::disabled(|| {
            huber_loss(
                &x.to_dtype(crate::DType::F32)?,
                &y.to_dtype(crate::DType::F32)?,
                delta,
                reduction,
            )
        });
    }
    if !delta.is_finite() || delta <= 0.0 {
        return Err(Error::InvalidArgument(
            "Huber delta must be positive".into(),
        ));
    }
    if let Some(value) = regression::fused(x, y, Penalty::Huber(delta), reduction) {
        return value;
    }
    let d = regression_difference(x, y)?;
    let values = d.data();
    let raw = Tensor::operation_with_graph(
        values
            .iter()
            .map(|&v| {
                if v.abs() < delta {
                    0.5 * v * v
                } else {
                    delta * (v.abs() - 0.5 * delta)
                }
            })
            .collect(),
        d.shape(),
        vec![d.clone()],
        move |g| {
            Ok(vec![
                g.iter()
                    .zip(&values)
                    .map(|(&g, &v)| g * v.clamp(-delta, delta))
                    .collect(),
            ])
        },
        move |g| {
            let slope = regression::huber_slope(&d, delta)?;
            Ok(vec![g.mul(&slope)?])
        },
    )?;
    reduce(raw, reduction)
}
pub fn smooth_l1_loss(x: &Tensor, y: &Tensor, beta: f64, reduction: Reduction) -> Result<Tensor> {
    if !beta.is_finite() || beta < 0.0 {
        return Err(Error::InvalidArgument(
            "SmoothL1 beta must be nonnegative".into(),
        ));
    }
    if beta == 0.0 {
        return mae_with_reduction(x, y, reduction);
    }
    if let Some(value) = regression::fused(x, y, Penalty::SmoothL1(beta), reduction) {
        return value;
    }
    let raw = huber_loss(x, y, beta, Reduction::None)?.scale(1.0 / beta)?;
    reduce(raw, reduction)
}
pub fn kl_div(
    log_probabilities: &Tensor,
    targets: &Tensor,
    log_target: bool,
    reduction: Reduction,
) -> Result<Tensor> {
    if crate::amp::promote_precision(&[log_probabilities, targets]) {
        return crate::amp::disabled(|| {
            kl_div(
                &log_probabilities.to_dtype(crate::DType::F32)?,
                &targets.to_dtype(crate::DType::F32)?,
                log_target,
                reduction,
            )
        });
    }
    if !log_target && targets.data().iter().any(|v| *v < 0.0) {
        return Err(Error::InvalidArgument(
            "KL probability targets must be nonnegative".into(),
        ));
    }
    elementwise(log_probabilities, targets, reduction, |x, y| {
        if log_target {
            let p = y.exp();
            (p * (y - x), -p, p * (y - x + 1.0))
        } else if y == 0.0 {
            // xlogy(0, 0) is zero, but its derivative in the target is undefined.
            (0.0, 0.0, f64::NAN)
        } else {
            (y * (y.ln() - x), -y, y.ln() - x + 1.0)
        }
    })
}
pub fn poisson_nll_loss(
    input: &Tensor,
    targets: &Tensor,
    log_input: bool,
    full: bool,
    epsilon: f64,
    reduction: Reduction,
) -> Result<Tensor> {
    if crate::amp::promote_precision(&[input, targets]) {
        return crate::amp::disabled(|| {
            poisson_nll_loss(
                &input.to_dtype(crate::DType::F32)?,
                &targets.to_dtype(crate::DType::F32)?,
                log_input,
                full,
                epsilon,
                reduction,
            )
        });
    }
    if !epsilon.is_finite()
        || epsilon <= 0.0
        || targets.data().iter().any(|v| *v < 0.0)
        || (!log_input && input.data().iter().any(|v| *v < 0.0))
    {
        return Err(Error::InvalidArgument(
            "invalid Poisson rate, targets or epsilon".into(),
        ));
    }
    elementwise(input, targets, reduction, |x, y| {
        let (mut value, dx, mut dy) = if log_input {
            (x.exp() - y * x, x.exp() - y, -x)
        } else {
            (
                x - y * (x + epsilon).ln(),
                1.0 - y / (x + epsilon),
                -(x + epsilon).ln(),
            )
        };
        if full && y > 1.0 {
            value += y * y.ln() - y + 0.5 * (std::f64::consts::TAU * y).ln();
            dy += y.ln() + 0.5 / y;
        } else if full && y == 0.0 {
            // PyTorch's masked Stirling term retains the undefined log derivative at zero.
            dy = f64::NAN;
        }
        (value, dx, dy)
    })
}
pub fn margin_ranking_loss(
    first: &Tensor,
    second: &Tensor,
    targets: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> Result<Tensor> {
    if first.ndim() != second.ndim() || first.ndim() != targets.ndim() {
        return Err(Error::InvalidShape(
            "ranking arguments must have equal rank".into(),
        ));
    }
    finite(first)?;
    finite(second)?;
    // PyTorch uses the target directly as a multiplier. A zero target
    // contributes max(margin, 0) with zero gradient for either score.
    finite(targets)?;
    if !margin.is_finite() {
        return Err(Error::InvalidArgument(
            "ranking margin must be finite".into(),
        ));
    }
    reduce(
        first
            .sub(second)?
            .mul(targets)?
            .neg()?
            .add_scalar(margin)?
            .clamp(0.0, f64::INFINITY)?,
        reduction,
    )
}
pub fn cosine_embedding_loss(
    first: &Tensor,
    second: &Tensor,
    targets: &[f64],
    margin: f64,
    reduction: Reduction,
) -> Result<Tensor> {
    matching(first, second)?;
    let shape = first.shape();
    if shape.is_empty() || shape.len() > 2 || !margin.is_finite() || !(-1.0..=1.0).contains(&margin)
    {
        return Err(Error::InvalidArgument(
            "cosine loss requires vectors or matrices and margin in [-1,1]".into(),
        ));
    }
    let features = *shape.last().unwrap();
    if features == 0 {
        return Err(Error::InvalidShape(
            "cosine loss feature axis must be nonempty".into(),
        ));
    }
    let batch = first.numel() / features;
    if targets.len() != batch || targets.iter().any(|v| v.abs() != 1.0) {
        return Err(Error::InvalidArgument(
            "cosine labels must be one -1/+1 per vector".into(),
        ));
    }
    let x = first.data();
    let y = second.data();
    let mut values = vec![0.0; batch];
    let mut dx = vec![0.0; x.len()];
    let mut dy = vec![0.0; x.len()];
    for n in 0..batch {
        let range = n * features..(n + 1) * features;
        let a = &x[range.clone()];
        let b = &y[range.clone()];
        let nx = (a.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
        let ny = (b.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
        let cosine = a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>() / (nx * ny);
        let factor = if targets[n] > 0.0 {
            values[n] = 1.0 - cosine;
            -1.0
        } else {
            values[n] = (cosine - margin).max(0.0);
            if cosine >= margin { 1.0 } else { 0.0 }
        };
        for j in range {
            dx[j] = factor * (y[j] / (nx * ny) - cosine * x[j] / (nx * nx));
            dy[j] = factor * (x[j] / (nx * ny) - cosine * y[j] / (ny * ny));
        }
    }
    let output_shape = if shape.len() == 1 {
        vec![]
    } else {
        vec![batch]
    };
    let raw = Tensor::operation(
        values,
        output_shape,
        vec![first.clone(), second.clone()],
        move |g| {
            Ok(vec![
                dx.iter()
                    .enumerate()
                    .map(|(i, v)| v * g[i / features])
                    .collect(),
                dy.iter()
                    .enumerate()
                    .map(|(i, v)| v * g[i / features])
                    .collect(),
            ])
        },
    )?;
    reduce(raw, reduction)
}
