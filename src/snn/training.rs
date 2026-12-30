use crate::{DType, Error, Result, Tensor, amp, loss, nn::Criterion};

/// Mean cross entropy for finite logits across time, batch and optional spatial dimensions.
/// Share I64 labels `[batch, ...]` or floating targets `[batch, classes, ...]`
/// across time. Gradients for probability targets accumulate over all frames.
/// As for ordinary soft cross entropy, callers supply normalized distributions.
/// The ignore index is -100. A fully ignored batch has NaN loss and zero gradient.
#[derive(Clone, Copy, Debug, Default)]
pub enum TemporalCrossEntropy {
    /// Logits from a sequence layer have shape `[batch, time, classes, ...]`.
    #[default]
    BatchFirst,
    /// Logits from an explicit recurrence have shape `[time, batch, classes, ...]`.
    TimeFirst,
}

impl Criterion for TemporalCrossEntropy {
    fn forward(&self, logits: &Tensor, target: &Tensor) -> Result<Tensor> {
        let shape = logits.shape();
        if !logits.dtype().is_floating()
            || !(target.dtype() == DType::I64 || target.dtype().is_floating())
        {
            return Err(Error::InvalidArgument(
                "temporal cross entropy requires floating logits and I64 labels or floating targets".into(),
            ));
        }
        if shape.len() < 3 || shape.contains(&0) {
            return Err(Error::InvalidShape(
                "temporal cross entropy requires nonempty batch, time and class axes".into(),
            ));
        }
        let batch_first = matches!(self, Self::BatchFirst);
        let (batch, time) = if batch_first {
            (shape[0], shape[1])
        } else {
            (shape[1], shape[0])
        };
        let classes = shape[2];
        let target_shape = target.shape();
        if target.dtype().is_floating() {
            if target_shape.first() != Some(&batch) || target_shape[1..] != shape[2..] {
                return Err(Error::InvalidShape(
                    "soft temporal targets must be [batch, classes, ...] without a time axis"
                        .into(),
                ));
            }
            let dtype = logits.dtype().promote(target.dtype());
            if matches!(dtype, DType::F32 | DType::F64) {
                // The teacher is constant over time. Reduce log probabilities
                // first, so neither the target nor its VJP is repeated T times.
                let logp = logits.to_dtype(dtype)?.log_softmax(2)?;
                return logp
                    .mean_dim(isize::from(batch_first), false)?
                    .mul(&target.to_dtype(dtype)?)?
                    .sum_dim(1, false)?
                    .mean()?
                    .scale(-1.);
            }
            let mut flat = shape[1..].to_vec();
            flat[0] = batch * time;
            let probabilities = target
                .to_dtype(dtype)?
                .unsqueeze(isize::from(batch_first))?
                .expand(&shape)?
                .reshape(&flat)?;
            return loss::cross_entropy_soft_targets(
                &logits.to_dtype(dtype)?.reshape(&flat)?,
                &probabilities,
                &Default::default(),
            );
        }
        if target_shape.first() != Some(&batch) || target_shape[1..] != shape[3..] {
            return Err(Error::InvalidShape(
                "temporal targets must have shape [batch, ...] matching the spatial axes".into(),
            ));
        }
        let mut labels = Vec::with_capacity(target.numel());
        let mut valid = 0;
        for label in target.data_i64()? {
            if label == -100 {
                labels.push(classes);
            } else {
                let class = usize::try_from(label)
                    .ok()
                    .filter(|&i| i < classes)
                    .ok_or_else(|| {
                        Error::InvalidArgument("temporal class label is out of range".into())
                    })?;
                labels.push(class);
                valid += 1;
            }
        }
        if valid == 0 {
            let empty = logits.narrow(0, 0, 0)?;
            let empty = if amp::is_autocast_enabled()
                && matches!(logits.dtype(), DType::F16 | DType::BF16)
            {
                empty.to_dtype(DType::F32)?
            } else {
                empty
            };
            return empty.sum()?.add_scalar(f64::NAN);
        }
        let spatial = labels.len() / batch;
        let rows = logits.numel() / classes;
        let logits = if spatial == 1 {
            logits.reshape(&[rows, classes])?
        } else {
            let axes: Vec<_> = [0, 1]
                .into_iter()
                .chain(3..shape.len())
                .chain([2])
                .collect();
            logits.permute(&axes)?.reshape(&[rows, classes])?
        };
        let masked = valid < labels.len();
        let mut indices = Vec::with_capacity(if masked { valid * time } else { 0 });
        let mut targets = Vec::with_capacity(valid * time);
        for frame in 0..batch * time {
            let sample = if batch_first {
                frame / time
            } else {
                frame % batch
            };
            let frame_labels = &labels[sample * spatial..(sample + 1) * spatial];
            if masked {
                for (site, &class) in frame_labels.iter().enumerate() {
                    if class < classes {
                        targets.push(class);
                        indices.push(frame * spatial + site);
                    }
                }
            } else {
                targets.extend_from_slice(frame_labels);
            }
        }
        let valid = if masked {
            logits.index_select(0, &indices)?
        } else {
            logits
        };
        loss::cross_entropy(&valid, &targets)
    }
}
