use super::{Criterion, floating};
use crate::{
    DType, Error, Result, Tensor,
    loss::{
        self, CtcOptions, DistanceFunction, Reduction, TripletDistanceOptions, TripletMarginOptions,
    },
};

/// Gaussian negative log likelihood for a predicted mean and variance.
#[derive(Clone, Copy, Debug)]
pub struct GaussianNllLoss {
    pub full: bool,
    pub eps: f64,
    pub reduction: Reduction,
}
impl Default for GaussianNllLoss {
    fn default() -> Self {
        Self {
            full: false,
            eps: 1e-6,
            reduction: Reduction::Mean,
        }
    }
}
impl GaussianNllLoss {
    pub fn forward(&self, mean: &Tensor, target: &Tensor, variance: &Tensor) -> Result<Tensor> {
        floating(mean, target)?;
        floating(mean, variance)?;
        loss::gaussian_nll_loss(mean, target, variance, self.full, self.eps, self.reduction)
    }
    /// Use a fixed homoscedastic variance without materializing a full variance tensor.
    pub fn forward_with_variance(
        &self,
        mean: &Tensor,
        target: &Tensor,
        variance: f64,
    ) -> Result<Tensor> {
        if !variance.is_finite() || variance < 0.0 {
            return Err(Error::InvalidArgument(
                "Gaussian variance must be finite and nonnegative".into(),
            ));
        }
        self.forward(mean, target, &Tensor::full(&[], variance, mean.dtype())?)
    }
}

/// Margin ranking for a pair of predictions and signed comparison targets.
#[derive(Clone, Copy, Debug, Default)]
pub struct MarginRankingLoss {
    pub margin: f64,
    pub reduction: Reduction,
}
impl MarginRankingLoss {
    pub fn forward(&self, first: &Tensor, second: &Tensor, targets: &Tensor) -> Result<Tensor> {
        floating(first, second)?;
        loss::margin_ranking_loss(first, second, targets, self.margin, self.reduction)
    }
}

/// Cosine embedding for a vector pair (scalar target) or matrices (one label per row).
#[derive(Clone, Copy, Debug, Default)]
pub struct CosineEmbeddingLoss {
    pub margin: f64,
    pub reduction: Reduction,
}
impl CosineEmbeddingLoss {
    pub fn forward(&self, first: &Tensor, second: &Tensor, targets: &Tensor) -> Result<Tensor> {
        floating(first, second)?;
        let shape = first.shape();
        if shape.is_empty() || targets.shape() != shape[..shape.len() - 1] {
            return Err(Error::InvalidShape(
                "cosine embedding needs one signed target per vector".into(),
            ));
        }
        loss::cosine_embedding_loss(first, second, &targets.data(), self.margin, self.reduction)
    }
}

/// Triplet margin using an Lp distance on the final axis (`p >= 1`).
#[derive(Clone, Debug, Default)]
pub struct TripletMarginLoss {
    pub options: TripletMarginOptions,
}
impl TripletMarginLoss {
    pub fn forward(&self, anchor: &Tensor, positive: &Tensor, negative: &Tensor) -> Result<Tensor> {
        loss::triplet_margin_loss(anchor, positive, negative, &self.options)
    }
}

/// Triplet margin using a reusable differentiable, nonnegative distance callback.
#[derive(Clone, Default)]
pub struct TripletMarginWithDistanceLoss<'a> {
    pub distance: Option<&'a DistanceFunction<'a>>,
    pub options: TripletDistanceOptions,
}
impl std::fmt::Debug for TripletMarginWithDistanceLoss<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TripletMarginWithDistanceLoss")
            .field("custom_distance", &self.distance.is_some())
            .field("options", &self.options)
            .finish()
    }
}
impl TripletMarginWithDistanceLoss<'_> {
    pub fn forward(&self, anchor: &Tensor, positive: &Tensor, negative: &Tensor) -> Result<Tensor> {
        loss::triplet_margin_with_distance_loss(
            anchor,
            positive,
            negative,
            self.distance,
            &self.options,
        )
    }
}

/// Multi-class hinge objective with I64 target indices. An unreduced loss
/// has the target shape, including the single-example scalar case.
#[derive(Clone, Debug)]
pub struct MultiMarginLoss {
    pub p: u32,
    pub margin: f64,
    pub weight: Option<Vec<f64>>,
    pub reduction: Reduction,
}
impl Default for MultiMarginLoss {
    fn default() -> Self {
        Self {
            p: 1,
            margin: 1.0,
            weight: None,
            reduction: Reduction::Mean,
        }
    }
}
impl Criterion for MultiMarginLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        if !input.dtype().is_floating() || target.ndim() > 1 {
            return Err(Error::InvalidArgument(
                "multi-margin needs floating predictions and scalar or vector class indices".into(),
            ));
        }
        let indices = target
            .data_i64()?
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| Error::InvalidArgument("invalid multi-margin class index".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let value = loss::multi_margin_loss(
            input,
            &indices,
            self.p,
            self.margin,
            self.weight.as_deref(),
            self.reduction,
        )?;
        if self.reduction == Reduction::None {
            value.reshape(&target.shape())
        } else {
            Ok(value)
        }
    }
}

/// Multi-label hinge with an I64 list of positive class indices in each target row.
/// The first -1 terminates a row. Each positive occurrence contributes to the loss.
#[derive(Clone, Copy, Debug, Default)]
pub struct MultiLabelMarginLoss {
    pub reduction: Reduction,
}
impl Criterion for MultiLabelMarginLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        if !input.dtype().is_floating()
            || target.dtype() != DType::I64
            || input.shape() != target.shape()
        {
            return Err(Error::InvalidArgument(
                "multilabel margin needs floating predictions and equally shaped I64 targets"
                    .into(),
            ));
        }
        let labels = target
            .data_i64()?
            .into_iter()
            .map(|v| {
                isize::try_from(v).map_err(|_| {
                    Error::InvalidArgument("multilabel class index exceeds platform range".into())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        loss::multilabel_margin_loss(input, &labels, self.reduction)
    }
}

/// Connectionist temporal classification. Accepts I64 padded or concatenated labels.
#[derive(Clone, Debug, Default)]
pub struct CtcLoss {
    pub options: CtcOptions,
}
impl CtcLoss {
    pub fn forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        input_lengths: &Tensor,
        target_lengths: &Tensor,
    ) -> Result<Tensor> {
        loss::ctc_loss_tensor(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            &self.options,
        )
    }
}
