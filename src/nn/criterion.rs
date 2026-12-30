//! Reusable, configured losses for tensor targets.
mod structured;
use crate::loss::{self, BinaryCrossEntropyOptions, CrossEntropyOptions, Reduction};
use crate::{DType, Error, Result, Tensor};
pub use structured::*;

/// A two-input objective. A criterion can be reused in a manual training loop
/// or passed to the trainer as `&mut criterion.as_loss_fn()`.
///
/// ```
/// use xiyiml::{Result, Tensor, nn::{Criterion, CrossEntropyLoss}};
/// # fn main() -> Result<()> {
/// let logits = Tensor::parameter(vec![0.5, -0.5, -1.0, 1.0], [2, 2])?;
/// let labels = Tensor::from_i64(vec![0, 1], [2])?;
/// CrossEntropyLoss::default().forward(&logits, &labels)?.backward()?;
/// # Ok(()) }
/// ```
pub trait Criterion {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor>;

    /// Adapt this objective to `fit_with_options`, `fit_from_source` and
    /// `evaluate_with_loss`. Choose a scalar mean reduction for minibatch training.
    fn as_loss_fn(&self) -> impl Fn(&Tensor, &Tensor) -> Result<Tensor> + '_
    where
        Self: Sized,
    {
        |input, target| self.forward(input, target)
    }
}

impl<C: Criterion + ?Sized> Criterion for Box<C> {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        (**self).forward(input, target)
    }
}

fn floating(input: &Tensor, target: &Tensor) -> Result<()> {
    if !input.dtype().is_floating() || !target.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "loss requires floating input and target".into(),
        ));
    }
    Ok(())
}

/// Mean squared error. Input and target may broadcast.
#[derive(Clone, Copy, Debug, Default)]
pub struct MseLoss {
    pub reduction: Reduction,
}
impl Criterion for MseLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::mse_with_reduction(input, target, self.reduction)
    }
}

/// Absolute error. Input and target may broadcast.
#[derive(Clone, Copy, Debug, Default)]
pub struct L1Loss {
    pub reduction: Reduction,
}
impl Criterion for L1Loss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::mae_with_reduction(input, target, self.reduction)
    }
}

/// Huber error with a quadratic region of width `delta` on either side of zero.
#[derive(Clone, Copy, Debug)]
pub struct HuberLoss {
    pub delta: f64,
    pub reduction: Reduction,
}
impl Default for HuberLoss {
    fn default() -> Self {
        Self {
            delta: 1.0,
            reduction: Reduction::Mean,
        }
    }
}
impl Criterion for HuberLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::huber_loss(input, target, self.delta, self.reduction)
    }
}

/// Smooth L1 error; `beta = 0` selects absolute error.
#[derive(Clone, Copy, Debug)]
pub struct SmoothL1Loss {
    pub beta: f64,
    pub reduction: Reduction,
}
impl Default for SmoothL1Loss {
    fn default() -> Self {
        Self {
            beta: 1.0,
            reduction: Reduction::Mean,
        }
    }
}
impl Criterion for SmoothL1Loss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::smooth_l1_loss(input, target, self.beta, self.reduction)
    }
}

/// Binary cross entropy for probabilities, with optional broadcast weights.
#[derive(Clone, Debug, Default)]
pub struct BceLoss {
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
}
impl Criterion for BceLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::binary_cross_entropy(input, target, self.weight.as_ref(), self.reduction)
    }
}

/// Stable binary cross entropy for logits. Both element and positive-label
/// weights in the options broadcast to the input shape.
#[derive(Clone, Debug, Default)]
pub struct BceWithLogitsLoss {
    pub options: BinaryCrossEntropyOptions,
}
impl Criterion for BceWithLogitsLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::binary_cross_entropy_with_logits_options(input, target, &self.options)
    }
}

/// Cross entropy for logits shaped `[C]` or `[N,C,...]`. I64 labels omit
/// the class dimension. Floating probability targets have the logits' shape.
/// Soft labels are used without normalization or range checks. Invalid
/// probabilities may yield misleading gradients. With index targets, a fully
/// ignored mean returns NaN and leaves the input gradient zero.
#[derive(Clone, Debug, Default)]
pub struct CrossEntropyLoss {
    pub options: CrossEntropyOptions,
}
impl Criterion for CrossEntropyLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        if target.dtype() == DType::I64 {
            return loss::cross_entropy_with_options(
                input,
                &indices(input, target)?,
                &self.options,
            );
        }
        floating(input, target)?;
        if self.options.ignore_index.is_some_and(|i| i >= 0) {
            return Err(Error::InvalidArgument(
                "ignore_index cannot select a probability target".into(),
            ));
        }
        loss::cross_entropy_soft_targets(input, target, &self.options)
    }
}

fn indices(input: &Tensor, target: &Tensor) -> Result<Vec<isize>> {
    if !input.dtype().is_floating() || target.dtype() != DType::I64 {
        return Err(Error::InvalidArgument(
            "classification requires floating predictions and I64 class indices".into(),
        ));
    }
    let mut shape = input.shape();
    if shape.is_empty() {
        return Err(Error::InvalidShape(
            "classification input requires a class dimension".into(),
        ));
    }
    shape.remove(usize::from(shape.len() > 1));
    if target.shape() != shape {
        return Err(Error::InvalidShape(format!(
            "class indices must have shape {shape:?}, received {:?}",
            target.shape()
        )));
    }
    target
        .data_i64()?
        .into_iter()
        .map(|index| {
            isize::try_from(index)
                .map_err(|_| Error::InvalidArgument("class index exceeds platform range".into()))
        })
        .collect()
}

/// Negative log likelihood for log probabilities and I64 class indices.
/// The mean divides by total selected class weight, excluding ignored targets.
#[derive(Clone, Debug, Default)]
pub struct NllLoss {
    options: CrossEntropyOptions,
}
impl NllLoss {
    pub fn new(
        weight: Option<Vec<f64>>,
        ignore_index: Option<isize>,
        reduction: Reduction,
    ) -> Self {
        Self {
            options: CrossEntropyOptions {
                weight,
                ignore_index,
                reduction,
                label_smoothing: 0.0,
            },
        }
    }
}
impl Criterion for NllLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        loss::nll_loss(input, &indices(input, target)?, &self.options)
    }
}

/// KL divergence for log-probability predictions. `BatchMean` divides by batch size.
#[derive(Clone, Copy, Debug, Default)]
pub struct KlDivLoss {
    pub log_target: bool,
    pub reduction: Reduction,
}
impl Criterion for KlDivLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::kl_div(input, target, self.log_target, self.reduction)
    }
}

/// Poisson negative log likelihood. `full` adds the Stirling approximation
/// for target counts above one.
#[derive(Clone, Copy, Debug)]
pub struct PoissonNllLoss {
    pub log_input: bool,
    pub full: bool,
    pub eps: f64,
    pub reduction: Reduction,
}
impl Default for PoissonNllLoss {
    fn default() -> Self {
        Self {
            log_input: true,
            full: false,
            eps: 1e-8,
            reduction: Reduction::Mean,
        }
    }
}
impl Criterion for PoissonNllLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::poisson_nll_loss(
            input,
            target,
            self.log_input,
            self.full,
            self.eps,
            self.reduction,
        )
    }
}

/// Logistic loss with target signs -1 and +1.
#[derive(Clone, Copy, Debug, Default)]
pub struct SoftMarginLoss {
    pub reduction: Reduction,
}
impl Criterion for SoftMarginLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::soft_margin_loss(input, target, self.reduction)
    }
}

/// Hinge embedding loss with target signs -1 and +1.
#[derive(Clone, Copy, Debug)]
pub struct HingeEmbeddingLoss {
    pub margin: f64,
    pub reduction: Reduction,
}
impl Default for HingeEmbeddingLoss {
    fn default() -> Self {
        Self {
            margin: 1.0,
            reduction: Reduction::Mean,
        }
    }
}
impl Criterion for HingeEmbeddingLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::hinge_embedding_loss(input, target, self.margin, self.reduction)
    }
}

/// Multi-label classification with independent binary logits. Each sample's
/// last (class) dimension is averaged before the selected reduction.
#[derive(Clone, Debug, Default)]
pub struct MultiLabelSoftMarginLoss {
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
}
impl Criterion for MultiLabelSoftMarginLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        floating(input, target)?;
        loss::multilabel_soft_margin_loss(input, target, self.weight.as_ref(), self.reduction)
    }
}
