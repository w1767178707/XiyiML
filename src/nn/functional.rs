//! Differentiable normalization, distances and stochastic categorical relaxation.
pub use super::activations::{celu, hardshrink, softshrink, threshold};
pub use super::configured_conv::{conv1d_configured, conv2d_configured, conv3d_configured};
pub use super::fractional::{channel_shuffle, fractional_max_pool2d, fractional_max_pool3d};
pub use super::functional_layers::*;
pub use super::mamba3::{
    heavy_tail_activation, mamba3_angles, mamba3_coefficients, mamba3_rotary, mamba3_scan,
};
pub use super::parallel::{data_parallel, data_parallel_higher};
pub use crate::loss::{
    binary_cross_entropy, binary_cross_entropy_with_logits, cosine_embedding_loss, cross_entropy,
    ctc_loss, gaussian_nll_loss, hinge_embedding_loss, huber_loss, kl_div, linear_cross_entropy,
    mae_with_reduction as l1_loss, margin_ranking_loss, mse_with_reduction as mse_loss,
    multi_margin_loss, multilabel_margin_loss, multilabel_soft_margin_loss, nll_loss,
    poisson_nll_loss, smooth_l1_loss, soft_margin_loss, triplet_margin_loss,
    triplet_margin_with_distance_loss,
};
use crate::{Error, Result, Tensor, linalg, random::Rng};
mod convolution;
mod distance;
pub use convolution::*;
mod grouped;
mod inplace;
mod operators;
mod quantize;
mod rotary;
mod scaled;
mod stochastic;
pub use super::embedding_bag::{EmbeddingBagOptions, embedding_bag, embedding_bag_with_max_norm};
pub use super::extra::prelu;
pub use super::norm::{ChannelNormOptions, batch_norm, instance_norm};
pub use super::research_layers::bilinear;
pub use super::{
    InterpolationOptions, affine_grid, grid_sample, interpolate, interpolate_antialias,
    interpolate_with_options, pad, scaled_dot_product_attention,
};
pub use grouped::grouped_mm;
pub use inplace::{celu_, elu_, hardtanh_, leaky_relu_, relu_, rrelu_, selu_, threshold_};
pub use operators::*;
pub use quantize::{
    QuantizeOptions, QuantizedTensor, ScalingAlgorithm, quantize_tensor, quantize_tensor_dual,
};
pub use rotary::{RotaryLayout, rotary_embedding};
pub use scaled::{
    LowPrecisionFormat, Scale, ScaleValues, ScaledOperand, ScalingType, SwizzleType, scaled_addmm,
    scaled_addmm_, scaled_grouped_mm, scaled_mm,
};
pub(super) use stochastic::with_layer_rng;
pub use stochastic::{
    alpha_dropout, dropout, dropout1d, dropout2d, dropout3d, feature_alpha_dropout, rrelu,
};

/// Encode nonnegative I64 class indices as an I64 tensor with a final class axis.
/// `None` infers one plus the largest index; empty input requires an explicit size.
pub fn one_hot(input: &Tensor, num_classes: Option<usize>) -> Result<Tensor> {
    input.one_hot(num_classes)
}

fn positive_eps(eps: f64) -> Result<()> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Error::InvalidArgument(
            "epsilon must be finite and positive".into(),
        ));
    }
    Ok(())
}
fn clamp_min(input: &Tensor, eps: f64) -> Result<Tensor> {
    let values = input.data();
    let mask: Vec<_> = values.iter().map(|&x| f64::from(x >= eps)).collect();
    let graph_mask = Tensor::new_with_dtype(mask.clone(), input.shape(), input.dtype())?;
    Tensor::operation_with_dtype(
        values.iter().map(|&x| x.max(eps)).collect(),
        input.shape(),
        input.dtype(),
        vec![input.clone()],
        move |g| Ok(vec![g.iter().zip(&mask).map(|(a, b)| a * b).collect()]),
    )
    .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&graph_mask)?])))
}
/// Lp-normalize vectors along `dim`, clamping the denominator to positive eps.
pub fn normalize(input: &Tensor, p: f64, dim: isize, eps: f64) -> Result<Tensor> {
    positive_eps(eps)?;
    input.div(&clamp_min(&linalg::vector_norm(input, p, dim, true)?, eps)?)
}
pub fn cosine_similarity(x: &Tensor, y: &Tensor, dim: isize, eps: f64) -> Result<Tensor> {
    positive_eps(eps)?;
    if x.dtype() != y.dtype() || !x.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "cosine similarity requires matching floating dtypes".into(),
        ));
    }
    // Broadcasting occurs before normalization, including when ranks differ.
    let shape = x.mul(y)?.shape();
    let x = x.expand(&shape)?;
    let y = y.expand(&shape)?;
    // PyTorch clamps cloned norm values without recording the clamp. Retain
    // that backward convention even when a nonzero norm is smaller than eps.
    let denominator = |x: &Tensor| -> Result<Tensor> {
        let norm = linalg::vector_norm(x, 2.0, dim, true)?;
        norm.add(&clamp_min(&norm, eps)?.sub(&norm)?.detach())
    };
    x.div(&denominator(&x)?)?
        .mul(&y.div(&denominator(&y)?)?)?
        .sum_dim(dim, false)
}
pub fn pairwise_distance(
    x: &Tensor,
    y: &Tensor,
    p: f64,
    eps: f64,
    keepdim: bool,
) -> Result<Tensor> {
    if !eps.is_finite() || x.dtype() != y.dtype() {
        return Err(Error::InvalidArgument(
            "pairwise distance requires finite eps and matching dtypes".into(),
        ));
    }
    linalg::vector_norm(&x.sub(y)?.add_scalar(eps)?, p, -1, keepdim)
}
/// Pairwise row distances with broadcasting over leading batch axes.
pub fn cdist(x: &Tensor, y: &Tensor, p: f64) -> Result<Tensor> {
    if x.ndim() < 2
        || y.ndim() < 2
        || x.dtype() != y.dtype()
        || !x.dtype().is_floating()
        || x.shape()[x.ndim() - 1] != y.shape()[y.ndim() - 1]
        || p.is_nan()
        || p < 0.0
    {
        return Err(Error::InvalidArgument(
            "cdist requires matching floating feature dimensions, rank >= 2 and nonnegative p"
                .into(),
        ));
    }
    if distance::supported(x, p) {
        return distance::cdist(x, y, p);
    }
    cdist_graph(x, y, p)
}
fn cdist_graph(x: &Tensor, y: &Tensor, p: f64) -> Result<Tensor> {
    let difference = x.unsqueeze(-2)?.sub(&y.unsqueeze(-3)?)?;
    if x.shape()[x.ndim() - 1] == 0 {
        return difference.sum_dim(-1, false);
    }
    distance_norm(&difference, p)
}
pub fn pdist(input: &Tensor, p: f64) -> Result<Tensor> {
    if input.ndim() != 2 || !input.dtype().is_floating() || p.is_nan() || p < 0.0 {
        return Err(Error::InvalidArgument(
            "pdist requires a floating matrix and nonnegative p".into(),
        ));
    }
    let n = input.shape()[0];
    let count = n
        .checked_mul(n.saturating_sub(1))
        .map(|v| v / 2)
        .filter(|&v| v <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| Error::InvalidShape("pdist output size overflow".into()))?;
    if distance::supported(input, p) {
        return distance::pdist(input, count, p);
    }
    pdist_graph(input, count, p)
}
fn pdist_graph(input: &Tensor, count: usize, p: f64) -> Result<Tensor> {
    let n = input.shape()[0];
    let mut left = Vec::with_capacity(count);
    let mut right = Vec::with_capacity(count);
    for i in 0..n {
        for j in i + 1..n {
            left.push(i);
            right.push(j);
        }
    }
    let difference = input
        .index_select(0, &left)?
        .sub(&input.index_select(0, &right)?)?;
    if input.shape()[1] == 0 {
        return difference.sum_dim(-1, false);
    }
    distance_norm(&difference, p)
}
fn distance_norm(difference: &Tensor, p: f64) -> Result<Tensor> {
    let norm = linalg::vector_norm(difference, p, -1, false)?;
    if p != f64::INFINITY {
        return Ok(norm);
    }
    // Native PyTorch cdist/pdist propagate to every tied maximum, whereas
    // vector_norm shares the gradient. Preserve the distance-kernel convention.
    let maxima = norm.data();
    let features = difference.shape()[difference.ndim() - 1];
    let weights: Vec<_> = difference
        .data()
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if v != 0.0 && v.abs() == maxima[i / features] {
                v.signum()
            } else {
                0.0
            }
        })
        .collect();
    let graph_weights =
        Tensor::new_with_dtype(weights.clone(), difference.shape(), difference.dtype())?;
    Tensor::operation_with_dtype(
        maxima,
        norm.shape(),
        difference.dtype(),
        vec![difference.clone()],
        move |g| {
            Ok(vec![
                weights
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| g[i / features] * w)
                    .collect(),
            ])
        },
    )
    .map(|out| out.with_graph_backward(move |g| Ok(vec![g.unsqueeze(-1)?.mul(&graph_weights)?])))
}
pub fn softsign(input: &Tensor) -> Result<Tensor> {
    input.div(&input.abs()?.add_scalar(1.0)?)
}
pub fn tanhshrink(input: &Tensor) -> Result<Tensor> {
    input.sub(&input.tanh()?)
}
pub fn softmin(input: &Tensor, dim: isize) -> Result<Tensor> {
    let rank = input.ndim();
    let a = if dim < 0 { rank as isize + dim } else { dim };
    if a < 0 || a as usize >= rank {
        return Err(Error::InvalidShape(
            "softmin axis outside tensor rank".into(),
        ));
    }
    input.neg()?.softmax(a as usize)
}
/// Gumbel-softmax with explicit RNG. Hard mode uses a straight-through gradient;
/// its derivative is the soft relaxation, not a derivative of discrete argmax.
pub fn gumbel_softmax(
    logits: &Tensor,
    tau: f64,
    hard: bool,
    dim: isize,
    rng: &mut Rng,
) -> Result<Tensor> {
    let rank = logits.ndim();
    let a = if dim < 0 { rank as isize + dim } else { dim };
    if !logits.dtype().is_floating()
        || !tau.is_finite()
        || tau <= 0.0
        || a < 0
        || a as usize >= rank
        || logits.shape()[a as usize] == 0
    {
        return Err(Error::InvalidArgument("Gumbel-softmax needs floating logits, positive finite temperature and a nonempty valid dimension".into()));
    }
    if logits.numel() == 0 {
        return Ok(logits.copy());
    }
    let mut candidate = rng.clone();
    let noise = (0..logits.numel())
        .map(|_| {
            let u = candidate.uniform().clamp(f64::EPSILON, 1.0 - f64::EPSILON);
            -(-u.ln()).ln()
        })
        .collect();
    let soft = logits
        .add(&Tensor::new_with_dtype(
            noise,
            logits.shape(),
            logits.dtype(),
        )?)?
        .scale(1.0 / tau)?
        .softmax(a as usize)?;
    let result = if hard {
        let a = a as usize;
        let shape = soft.shape();
        let axis_len = shape[a];
        let inner: usize = shape[a + 1..].iter().product();
        let choices = soft.argmax(a)?;
        let mut values = vec![0.0; soft.numel()];
        for (at, &choice) in choices.iter().enumerate() {
            let outer = at / inner;
            let within = at % inner;
            values[(outer * axis_len + choice) * inner + within] = 1.0;
        }
        soft.sub(&soft.detach())?
            .add(&Tensor::new_with_dtype(values, shape, logits.dtype())?)?
    } else {
        soft
    };
    *rng = candidate;
    Ok(result)
}
