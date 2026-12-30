//! Additional CPU losses and their analytic first derivatives.
use super::{
    BinaryCrossEntropyOptions, Reduction, broadcast_constant, elementwise, logistic, matching,
    reduce, softplus,
};
use crate::{Error, Result, Tensor};
fn invalid(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}

/// Probability-space BCE. Log values clamp at -100 and denominator at 1e-12,
/// matching the finite-boundary convention of PyTorch BCELoss.
pub fn binary_cross_entropy(
    probabilities: &Tensor,
    targets: &Tensor,
    weight: Option<&Tensor>,
    reduction: Reduction,
) -> Result<Tensor> {
    if crate::amp::promote_precision(&[probabilities, targets]) {
        return crate::amp::disabled(|| {
            binary_cross_entropy(
                &probabilities.to_dtype(crate::DType::F32)?,
                &targets.to_dtype(crate::DType::F32)?,
                weight,
                reduction,
            )
        });
    }
    matching(probabilities, targets)?;
    if probabilities
        .data()
        .iter()
        .chain(targets.data().iter())
        .any(|v| !(0.0..=1.0).contains(v))
    {
        return Err(invalid("BCE probabilities and targets must lie in [0,1]"));
    }
    let weights = broadcast_constant(weight, &probabilities.shape())?;
    let raw = elementwise(probabilities, targets, Reduction::None, |x, y| {
        let logp = x.ln().max(-100.0);
        let logq = (-x).ln_1p().max(-100.0);
        (
            -y * logp - (1.0 - y) * logq,
            (x - y) / (x * (1.0 - x)).max(f64::from(1e-12_f32)),
            (-x).ln_1p() - x.ln(),
        )
    })?;
    let x = probabilities.clone();
    let y = targets.clone();
    let raw = raw.with_graph_backward(move |g| {
        let slope = bce_input_slope(&x, &y)?;
        let target_slope = x.neg()?.log1p()?.sub(&x.log()?)?;
        Ok(vec![g.mul(&slope)?, g.mul(&target_slope)?])
    });
    reduce(
        raw.mul(&Tensor::new_with_dtype(weights, raw.shape(), raw.dtype())?)?,
        reduction,
    )
}
// PyTorch's probability BCE uses a clamped first derivative and a
// separate double-backward rule near zero and one.
fn bce_input_slope(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    const EPS: f64 = 1e-12;
    let mut slope = Vec::with_capacity(x.numel());
    let mut dx = Vec::with_capacity(x.numel());
    let mut dy = Vec::with_capacity(x.numel());
    for (p, t) in x.data().into_iter().zip(y.data()) {
        let product = p * (1. - p);
        slope.push((p - t) / product.max(f64::from(1e-12_f32)));
        dx.push((p * p - 2. * p * t + t) / ((p + EPS) * (1. - p + EPS)).powi(2));
        dy.push(-1. / product.max(EPS));
    }
    let p = x.clone();
    let t = y.clone();
    Tensor::operation_with_graph(
        slope,
        x.shape(),
        vec![x.clone(), y.clone()],
        move |g| {
            let apply = |s: &[f64]| s.iter().zip(g).map(|(s, g)| s * g).collect();
            Ok(vec![apply(&dx), apply(&dy)])
        },
        move |g| {
            let q = p.neg()?.add_scalar(1.)?;
            let numerator = p.square()?.sub(&p.mul(&t)?.scale(2.)?)?.add(&t)?;
            let denom = p.add_scalar(EPS)?.mul(&q.add_scalar(EPS)?)?.square()?;
            let dx = g.mul(&numerator)?.div(&denom)?;
            let dy = g.neg()?.div(&p.mul(&q)?.clamp(EPS, 1.)?)?;
            Ok(vec![dx, dy])
        },
    )
}

pub fn hinge_embedding_loss(
    input: &Tensor,
    targets: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> Result<Tensor> {
    if !margin.is_finite() || targets.data().iter().any(|v| v.abs() != 1.0) {
        return Err(invalid("hinge labels must be -1/+1 and margin finite"));
    }
    elementwise(input, targets, reduction, |x, y| {
        if y > 0.0 {
            (x, 1.0, 0.0)
        } else {
            (
                (margin - x).max(0.0),
                if x < margin { -1.0 } else { 0.0 },
                0.0,
            )
        }
    })
}
pub fn soft_margin_loss(input: &Tensor, targets: &Tensor, reduction: Reduction) -> Result<Tensor> {
    if targets.data().iter().any(|v| v.abs() != 1.0) {
        return Err(invalid("soft-margin labels must be -1 or 1"));
    }
    elementwise(input, targets, reduction, |x, y| {
        let sigmoid = logistic(-x * y);
        (softplus(-x * y), -y * sigmoid, -x * sigmoid)
    })
}
pub fn multilabel_soft_margin_loss(
    input: &Tensor,
    targets: &Tensor,
    class_weight: Option<&Tensor>,
    reduction: Reduction,
) -> Result<Tensor> {
    if input.shape().is_empty() {
        return Err(invalid("multilabel loss needs a class axis"));
    }
    let raw = super::binary_cross_entropy_with_logits_options(
        input,
        targets,
        &BinaryCrossEntropyOptions {
            weight: class_weight.cloned(),
            reduction: Reduction::None,
            ..BinaryCrossEntropyOptions::default()
        },
    )?;
    reduce(raw.mean_axis(raw.ndim() - 1, false)?, reduction)
}
/// Gaussian negative log likelihood. A variance missing the last axis is interpreted
/// per sample. The stability clamp has an identity derivative, matching PyTorch.
pub fn gaussian_nll_loss(
    input: &Tensor,
    targets: &Tensor,
    variance: &Tensor,
    full: bool,
    epsilon: f64,
    reduction: Reduction,
) -> Result<Tensor> {
    super::finite(input)?;
    super::finite(targets)?;
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(invalid("Gaussian epsilon must be positive and finite"));
    }
    let v = variance.data();
    if v.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(invalid("Gaussian variance must be finite and nonnegative"));
    }
    let input_shape = input.shape();
    let mut var = Tensor::operation_with_graph(
        v.into_iter().map(|value| value.max(epsilon)).collect(),
        variance.shape(),
        vec![variance.clone()],
        |g| Ok(vec![g.to_vec()]),
        |g| Ok(vec![g.clone()]),
    )?;
    if input_shape
        .split_last()
        .is_some_and(|(_, prefix)| prefix == var.shape())
    {
        var = var.unsqueeze(-1)?;
    }
    let var = var.expand(&input_shape)?;
    let residual = input.sub(targets)?;
    let mut result = var.log()?.add(&residual.square()?.div(&var)?)?.scale(0.5)?;
    if full {
        result = result.add_scalar(0.5 * std::f64::consts::TAU.ln())?;
    }
    reduce(result, reduction)
}

#[derive(Clone, Debug)]
pub struct TripletMarginOptions {
    pub margin: f64,
    pub p: f64,
    pub epsilon: f64,
    pub swap: bool,
    pub reduction: Reduction,
}
impl Default for TripletMarginOptions {
    fn default() -> Self {
        Self {
            margin: 1.0,
            p: 2.0,
            epsilon: 1e-6,
            swap: false,
            reduction: Reduction::Mean,
        }
    }
}
fn triplet_norm(left: &[f64], right: &[f64], p: f64, eps: f64) -> f64 {
    let differences = || left.iter().zip(right).map(|(a, b)| (a - b + eps).abs());
    if p == 1.0 {
        return differences().sum();
    }
    let sum: f64 = if p == 2.0 {
        differences().map(|x| x * x).sum()
    } else {
        differences().map(|x| x.powf(p)).sum()
    };
    if sum.is_normal() {
        return if p == 2.0 {
            sum.sqrt()
        } else {
            sum.powf(1.0 / p)
        };
    }
    let scale = differences().fold(0.0, f64::max);
    if scale == 0.0 || scale.is_infinite() {
        return scale;
    }
    scale
        * differences()
            .map(|x| (x / scale).powf(p))
            .sum::<f64>()
            .powf(1.0 / p)
}
fn triplet_slope(diff: f64, norm: f64, p: f64) -> f64 {
    if norm == 0.0 || diff == 0.0 {
        0.0
    } else if p == 2.0 {
        diff / norm
    } else if p == 1.0 {
        diff.signum()
    } else {
        diff.signum() * (diff.abs() / norm).powf(p - 1.0)
    }
}
/// Triplet margin over the final feature axis with an optional swapped negative.
pub fn triplet_margin_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    options: &TripletMarginOptions,
) -> Result<Tensor> {
    matching(anchor, positive)?;
    matching(anchor, negative)?;
    let shape = anchor.shape();
    if !matches!(shape.len(), 1 | 2)
        || shape.last() == Some(&0)
        || !options.p.is_finite()
        || options.p < 1.0
        || !options.epsilon.is_finite()
        || options.epsilon < 0.0
        || !options.margin.is_finite()
        || options.margin <= 0.0
    {
        return Err(invalid(
            "invalid triplet shapes, norm order, margin or epsilon",
        ));
    }
    let width = shape[shape.len() - 1];
    let rows = anchor.numel() / width;
    let track = crate::is_grad_enabled()
        && [anchor, positive, negative]
            .iter()
            .any(|v| v.requires_grad());
    let mut values = Vec::with_capacity(rows);
    let mut derivatives = track.then(|| {
        [
            vec![0.; anchor.numel()],
            vec![0.; anchor.numel()],
            vec![0.; anchor.numel()],
        ]
    });
    let (p, eps) = (options.p, options.epsilon);
    anchor.with_f64_data(|a| {
        positive.with_f64_data(|b| {
            negative.with_f64_data(|c| {
                for (row, ((a, b), c)) in a
                    .chunks_exact(width)
                    .zip(b.chunks_exact(width))
                    .zip(c.chunks_exact(width))
                    .enumerate()
                {
                    let pos = triplet_norm(a, b, p, eps);
                    let neg = triplet_norm(a, c, p, eps);
                    let alt = if options.swap {
                        triplet_norm(b, c, p, eps)
                    } else {
                        f64::INFINITY
                    };
                    let hinge = (options.margin + pos) - neg.min(alt);
                    values.push(hinge.max(0.0));
                    if let Some([da, db, dc]) = &mut derivatives
                        && hinge >= 0.0
                    {
                        let share = if !options.swap || neg < alt {
                            1.0
                        } else if alt < neg {
                            0.0
                        } else {
                            0.5
                        };
                        for j in 0..width {
                            let i = row * width + j;
                            let left = triplet_slope(a[j] - b[j] + eps, pos, p);
                            let right = if share > 0.0 {
                                share * triplet_slope(a[j] - c[j] + eps, neg, p)
                            } else {
                                0.0
                            };
                            let swapped = if share < 1.0 {
                                (1.0 - share) * triplet_slope(b[j] - c[j] + eps, alt, p)
                            } else {
                                0.0
                            };
                            da[i] = left - right;
                            db[i] = -left - swapped;
                            dc[i] = right + swapped;
                        }
                    }
                }
            })
        })
    });
    let raw = Tensor::operation(
        values,
        shape[..shape.len() - 1].to_vec(),
        vec![anchor.clone(), positive.clone(), negative.clone()],
        move |g| {
            let derivatives = derivatives.as_ref().expect("tracked triplet");
            Ok(derivatives
                .iter()
                .map(|d| {
                    d.iter()
                        .enumerate()
                        .map(|(i, &v)| v * g[i / width])
                        .collect()
                })
                .collect())
        },
    )?;
    reduce(raw, options.reduction)
}
pub fn multi_margin_loss(
    input: &Tensor,
    targets: &[usize],
    p: u32,
    margin: f64,
    weight: Option<&[f64]>,
    reduction: Reduction,
) -> Result<Tensor> {
    super::finite(input)?;
    let s = input.shape();
    if s.is_empty() || s.len() > 2 || !(p == 1 || p == 2) || !margin.is_finite() {
        return Err(invalid(
            "multi-margin requires vectors/matrices, p=1/2 and finite margin",
        ));
    }
    let classes = *s.last().unwrap();
    if classes == 0 {
        return Err(invalid("multi-margin class axis must be nonempty"));
    }
    let batch = input.numel() / classes;
    if targets.len() != batch || targets.iter().any(|&t| t >= classes) {
        return Err(invalid("invalid multi-margin targets"));
    }
    if weight.is_some_and(|w| w.len() != classes || w.iter().any(|v| !v.is_finite())) {
        return Err(invalid("invalid class weights"));
    }
    let x = input.data();
    let mut values = vec![0.0; batch];
    let mut dx = vec![0.0; x.len()];
    for (row, &target) in targets.iter().enumerate() {
        let weight = weight.map_or(1.0, |w| w[target]);
        for c in 0..classes {
            if c == target {
                continue;
            }
            let z = margin - x[row * classes + target] + x[row * classes + c];
            if z > 0.0 {
                values[row] += weight * z.powi(p as i32) / classes as f64;
                let derivative = weight * p as f64 * z.powi(p as i32 - 1) / classes as f64;
                dx[row * classes + c] += derivative;
                dx[row * classes + target] -= derivative;
            }
        }
    }
    let shape = if s.len() == 1 { vec![] } else { vec![batch] };
    let raw = Tensor::operation(values, shape, vec![input.clone()], move |g| {
        Ok(vec![
            dx.iter()
                .enumerate()
                .map(|(i, v)| v * g[i / classes])
                .collect(),
        ])
    })?;
    reduce(raw, reduction)
}
/// Targets have the input shape, listing positive class indices then -1 padding.
pub fn multilabel_margin_loss(
    input: &Tensor,
    targets: &[isize],
    reduction: Reduction,
) -> Result<Tensor> {
    super::finite(input)?;
    let shape = input.shape();
    if shape.is_empty() || shape.len() > 2 || targets.len() != input.numel() {
        return Err(invalid(
            "multilabel-margin targets must match a vector or matrix",
        ));
    }
    let classes = *shape.last().unwrap();
    if classes == 0 {
        return Err(invalid("multilabel-margin class axis must be nonempty"));
    }
    let batch = input.numel() / classes;
    let x = input.data();
    let mut values = vec![0.0; batch];
    let mut dx = vec![0.0; x.len()];
    if targets.iter().any(|&t| t < -1 || t >= classes as isize) {
        return Err(invalid("multilabel class index out of range"));
    }
    let mut present = vec![false; if batch == 0 { 0 } else { classes }];
    for row in 0..batch {
        let targets = &targets[row * classes..(row + 1) * classes];
        let labels = &targets[..targets.iter().position(|&t| t < 0).unwrap_or(classes)];
        present.fill(false);
        for &t in labels {
            present[t as usize] = true;
        }
        for &positive in labels {
            let positive = positive as usize;
            for (negative, &included) in present.iter().enumerate() {
                if included {
                    continue;
                }
                let z = 1.0 - x[row * classes + positive] + x[row * classes + negative];
                if z > 0.0 {
                    values[row] += z / classes as f64;
                    dx[row * classes + positive] -= 1.0 / classes as f64;
                    dx[row * classes + negative] += 1.0 / classes as f64;
                }
            }
        }
    }
    let output_shape = if shape.len() == 1 {
        vec![]
    } else {
        vec![batch]
    };
    let raw = Tensor::operation(values, output_shape, vec![input.clone()], move |g| {
        Ok(vec![
            dx.iter()
                .enumerate()
                .map(|(i, v)| v * g[i / classes])
                .collect(),
        ])
    })?;
    reduce(raw, reduction)
}
