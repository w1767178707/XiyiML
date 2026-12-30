//! Explicit linear classifiers with optional activation recomputation per chunk.
use super::{CrossEntropyOptions, Reduction, class_weights, finite};
use crate::{DType, Error, Result, Tensor, autograd, func};

#[derive(Clone, Debug)]
pub struct LinearCrossEntropyOptions {
    pub loss: CrossEntropyOptions,
    /// Number of input rows per chunk. `None` evaluates one dense batch.
    pub chunk_size: Option<usize>,
    /// Discard chunk logits and recompute them in backward when chunking is on.
    /// Higher derivatives remain available, with their usual graph workspace.
    pub recompute: bool,
}
impl Default for LinearCrossEntropyOptions {
    fn default() -> Self {
        Self {
            loss: CrossEntropyOptions::default(),
            chunk_size: None,
            recompute: true,
        }
    }
}
impl LinearCrossEntropyOptions {
    pub fn validate(&self, classes: usize) -> Result<()> {
        if classes == 0 || self.chunk_size == Some(0) {
            return Err(Error::InvalidArgument(
                "linear CE needs positive classes and chunk size".into(),
            ));
        }
        class_weights(classes, &self.loss)?;
        Ok(())
    }
}

fn raw_loss(logits: &Tensor, targets: &Tensor, options: &CrossEntropyOptions) -> Result<Tensor> {
    // CPU AMP keeps the linear projection in its registered low precision and
    // computes the stable classification objective in F32.
    let work = if matches!(logits.dtype(), DType::F16 | DType::BF16) {
        DType::F32
    } else {
        logits.dtype()
    };
    let logits = logits.to_dtype(work)?;
    finite(&logits)?;
    let shape = logits.shape();
    let classes = shape[1];
    let weights = class_weights(classes, options)?;
    if weights.iter().any(|&v| !work.can_represent_finite(v)) {
        return Err(Error::InvalidArgument(
            "class weight is outside the loss dtype range".into(),
        ));
    }
    let mut weight_shape = vec![1; shape.len()];
    weight_shape[1] = classes;
    let class_weight = Tensor::new_with_dtype(weights.clone(), weight_shape, work)?;
    let log_prob = logits.log_softmax(1)?;
    if targets.dtype() != DType::I64 {
        let target = targets.to_dtype(work)?;
        return target
            .scale(1.0 - options.label_smoothing)?
            .add_scalar(options.label_smoothing / classes as f64)?
            .mul(&class_weight)?
            .mul(&log_prob)?
            .sum_dim(1, false)?
            .neg();
    }
    let labels = targets.data_i64()?;
    let mut indices = Vec::with_capacity(labels.len());
    let mut target_weights = Vec::with_capacity(labels.len());
    let mut valid = Vec::with_capacity(labels.len());
    for label in labels {
        let ignored =
            isize::try_from(label).ok() == options.ignore_index && options.ignore_index.is_some();
        indices.push(if ignored { 0 } else { label });
        target_weights.push(if ignored {
            0.0
        } else {
            weights[label as usize]
        });
        valid.push(!ignored);
    }
    let mut index_shape = targets.shape();
    index_shape.insert(1, 1);
    let selected = log_prob
        .gather(1, &Tensor::from_i64(indices, index_shape)?)?
        .squeeze(Some(1))?;
    let hard = selected
        .neg()?
        .mul(&Tensor::new_with_dtype(
            target_weights,
            targets.shape(),
            work,
        )?)?
        .scale(1.0 - options.label_smoothing)?;
    let smooth = log_prob
        .mul(&class_weight)?
        .sum_dim(1, false)?
        .scale(-options.label_smoothing / classes as f64)?;
    let combined = hard.add(&smooth)?;
    Tensor::where_cond(
        &Tensor::from_bool(valid, targets.shape())?,
        &combined,
        &combined.zeros_like()?,
    )
}

/// Linear projection followed by weighted, optionally smoothed cross entropy.
///
/// Input is `[F]` or `[N,F]`; weight is `[C,spatial...,F]`, bias (if present)
/// is `[C,spatial...]`. I64 targets omit C; floating probability targets match
/// logits and may require gradients. Soft labels are consumed as supplied,
/// so invalid probabilities can yield misleading losses and gradients.
/// All floating inputs/parameters must have
/// matching dtype. Positive spatial axes are supported. An all-ignored mean
/// returns NaN with zero gradients, matching PyTorch.
///
/// Recomputed chunks bound retained logits to a chunk, but do not promise a
/// fused kernel, constant total memory or identical native reduction rounding.
pub fn linear_cross_entropy(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    targets: &Tensor,
    options: &LinearCrossEntropyOptions,
) -> Result<Tensor> {
    let input_shape = input.shape();
    let weight_shape = weight.shape();
    if !(1..=2).contains(&input_shape.len())
        || weight_shape.len() < 2
        || weight_shape.contains(&0)
        || !input.dtype().is_floating()
        || weight.dtype() != input.dtype()
        || input_shape.last() != weight_shape.last()
    {
        return Err(Error::InvalidShape("linear CE requires matching floating [F]/[N,F] input and positive [C,spatial...,F] weight".into()));
    }
    let output_shape = &weight_shape[..weight_shape.len() - 1];
    if bias.is_some_and(|b| b.shape() != output_shape || b.dtype() != input.dtype()) {
        return Err(Error::InvalidShape(
            "linear CE bias must match [C,spatial...] and input dtype".into(),
        ));
    }
    options.validate(weight_shape[0])?;
    let single = input_shape.len() == 1;
    let batch = if single { 1 } else { input_shape[0] };
    let spatial: usize = output_shape[1..].iter().product();
    let mut expected = if single { vec![] } else { vec![batch] };
    expected.extend_from_slice(&output_shape[1..]);
    let indexed = targets.dtype() == DType::I64;
    if !indexed {
        expected.insert(usize::from(!single), weight_shape[0]);
        if !targets.dtype().is_floating()
            || targets.dtype() != input.dtype()
            || options.loss.ignore_index.is_some_and(|i| i >= 0)
        {
            return Err(Error::InvalidArgument("linear CE probability targets need the input dtype and no nonnegative ignore_index".into()));
        }
        finite(targets)?;
    }
    if targets.shape() != expected {
        return Err(Error::InvalidShape(
            "linear CE target shape does not match its projection".into(),
        ));
    }
    let weights = class_weights(weight_shape[0], &options.loss)?;
    let mut valid_labels = 0usize;
    let denominator = if indexed {
        let mut denominator = 0.0;
        for label in targets.data_i64()? {
            let ignored = options.loss.ignore_index.is_some()
                && isize::try_from(label).ok() == options.loss.ignore_index;
            if ignored {
                continue;
            }
            if label < 0 || label as u128 >= weight_shape[0] as u128 {
                return Err(Error::InvalidArgument(
                    "linear CE class label out of range".into(),
                ));
            }
            valid_labels += 1;
            denominator += weights[label as usize];
        }
        denominator
    } else {
        (batch * spatial) as f64
    };
    if options.loss.reduction == Reduction::Mean && !denominator.is_finite() {
        return Err(Error::InvalidArgument(
            "mean linear CE has nonfinite target weight".into(),
        ));
    }
    if options.loss.reduction == Reduction::BatchMean && batch == 0 {
        return Err(Error::InvalidArgument(
            "batch-mean linear CE needs a nonempty batch".into(),
        ));
    }
    let input = if single {
        input.unsqueeze(0)?
    } else {
        input.clone()
    };
    let targets = if single {
        targets.unsqueeze(0)?
    } else {
        targets.clone()
    };
    let units = weight.numel() / weight_shape[weight_shape.len() - 1];
    let weight = weight.reshape(&[units, weight_shape[weight_shape.len() - 1]])?;
    let bias = bias.map(|b| b.reshape(&[units])).transpose()?;
    // A zero normalizer with active labels needs the native hard and
    // smoothing reductions separately, including their NaN/Inf gradients.
    if indexed
        && valid_labels != 0
        && denominator == 0.
        && options.loss.reduction == Reduction::Mean
    {
        let mut shape = vec![batch];
        shape.extend_from_slice(output_shape);
        let logits = func::linear(&input, &weight, bias.as_ref())?.reshape(&shape)?;
        let logits = if matches!(logits.dtype(), DType::F16 | DType::BF16) {
            logits.to_dtype(DType::F32)?
        } else {
            logits
        };
        let labels = targets
            .data_i64()?
            .into_iter()
            .map(|i| i as isize)
            .collect::<Vec<_>>();
        return super::cross_entropy_with_options(&logits, &labels, &options.loss);
    }
    let step = options.chunk_size.unwrap_or(batch.max(1));
    let mut start = 0;
    let mut pieces = Vec::new();
    loop {
        let count = step.min(batch - start);
        let mut args = vec![
            input.narrow(0, start, count)?,
            weight.clone(),
            targets.narrow(0, start, count)?,
        ];
        args.extend(bias.clone());
        let mut shape = vec![count];
        shape.extend_from_slice(output_shape);
        let chunk_options = options.loss.clone();
        let run = move |values: &[Tensor]| {
            let logits = func::linear(&values[0], &values[1], values.get(3))?.reshape(&shape)?;
            raw_loss(&logits, &values[2], &chunk_options)
        };
        let losses = if options.chunk_size.is_some() && options.recompute {
            autograd::checkpoint(&args, run)?
        } else {
            run(&args)?
        };
        pieces.push(if options.loss.reduction == Reduction::None {
            losses
        } else {
            losses.sum()?
        });
        start += count;
        if start == batch {
            break;
        }
    }
    if options.loss.reduction == Reduction::None {
        let output = Tensor::concat(&pieces, 0)?;
        return if single {
            output.squeeze(Some(0))
        } else {
            Ok(output)
        };
    }
    let value = pieces
        .into_iter()
        .reduce(|a, b| a.add(&b).expect("equal scalar dtype"))
        .expect("one chunk even for empty input");
    match options.loss.reduction {
        Reduction::Mean if denominator == 0. => super::scale_seed(value, f64::NAN, 0.),
        Reduction::Mean => value.scale(1.0 / denominator),
        Reduction::BatchMean => value.scale(1.0 / batch as f64),
        _ => Ok(value),
    }
}

#[derive(Clone, Debug)]
pub struct TripletDistanceOptions {
    pub margin: f64,
    pub swap: bool,
    pub reduction: Reduction,
}
pub type DistanceFunction<'a> = dyn Fn(&Tensor, &Tensor) -> Result<Tensor> + 'a;
impl Default for TripletDistanceOptions {
    fn default() -> Self {
        Self {
            margin: 1.0,
            swap: false,
            reduction: Reduction::Mean,
        }
    }
}

/// Triplet loss with a caller-supplied nonnegative differentiable distance.
/// `None` selects Euclidean pairwise distance with epsilon 1e-6. Callback results
/// must have equal shape/dtype and finite nonnegative values. The callback must
/// be pure: detected input writes are errors, but cannot be rolled back. This
/// implementation does not write inputs. Ties in the swapped minimum split
/// gradients evenly; the hinge uses
/// clamp_min's inclusive boundary derivative, as in PyTorch.
pub fn triplet_margin_with_distance_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    distance: Option<&DistanceFunction<'_>>,
    options: &TripletDistanceOptions,
) -> Result<Tensor> {
    if !options.margin.is_finite()
        || options.margin <= 0.0
        || !anchor.dtype().is_floating()
        || positive.dtype() != anchor.dtype()
        || negative.dtype() != anchor.dtype()
        || anchor.ndim() != positive.ndim()
        || anchor.ndim() != negative.ndim()
    {
        return Err(Error::InvalidArgument("triplet distance needs positive finite margin and matching floating input ranks/dtypes".into()));
    }
    for value in [anchor, positive, negative] {
        finite(value)?;
    }
    let versions = [anchor.version(), positive.version(), negative.version()];
    let default =
        |a: &Tensor, b: &Tensor| crate::nn::functional::pairwise_distance(a, b, 2.0, 1e-6, false);
    let distance = distance.unwrap_or(&default);
    let pos = distance(anchor, positive)?;
    let mut neg = distance(anchor, negative)?;
    let mut outputs = vec![pos.clone(), neg.clone()];
    if options.swap {
        let alt = distance(positive, negative)?;
        outputs.push(alt.clone());
        let tie = neg.add(&alt.sub(&neg)?.scale(0.5)?)?;
        neg = Tensor::where_cond(
            &neg.eq_tensor(&alt)?,
            &tie,
            &Tensor::where_cond(&neg.lt(&alt)?, &neg, &alt)?,
        )?;
    }
    if [anchor.version(), positive.version(), negative.version()] != versions {
        return Err(Error::Autograd(
            "distance callback mutated a triplet input".into(),
        ));
    }
    for value in outputs {
        if value.shape() != pos.shape()
            || value.dtype() != pos.dtype()
            || !value.dtype().is_floating()
            || value.data().iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Error::InvalidArgument(
                "distance callbacks must return equal-shape/dtype finite nonnegative values".into(),
            ));
        }
    }
    super::reduce(
        pos.sub(&neg)?
            .add_scalar(options.margin)?
            .clamp(0.0, f64::INFINITY)?,
        options.reduction,
    )
}
