//! Hierarchical softmax for frequency-ordered, large class vocabularies.
use super::{Linear, Module, checked_elements};
use crate::{DType, Error, Result, Tensor, random::Rng};

/// Boundaries partition `[0, n_classes)`; `n_classes` itself is not a cutoff.
#[derive(Clone, Debug)]
pub struct AdaptiveLogSoftmaxConfig {
    pub in_features: usize,
    pub n_classes: usize,
    pub cutoffs: Vec<usize>,
    /// Tail `i` has `floor(in_features / div_value^(i+1))` hidden features.
    pub div_value: f64,
    pub head_bias: bool,
}

/// Target log probabilities and their mean negative log likelihood.
#[derive(Debug)]
pub struct AdaptiveLogSoftmaxOutput {
    pub output: Tensor,
    pub loss: Tensor,
}

/// Adaptive softmax with differentiable routing through the requested tails.
///
/// Labels must already be ordered by decreasing frequency. `forward_with_target`
/// evaluates each used tail only on its selected rows. `log_prob` materializes the
/// full class distribution; `predict` does so only for rows whose head prediction
/// is a cluster. Parameters and input support F32/F64. The unary [`Module`]
/// interface returns `log_prob`; targets use the explicit two-input method.
/// This layer disables autocast and preserves the supplied matching F32/F64
/// dtype; it does not promote low-precision inputs automatically.
#[derive(Debug)]
pub struct AdaptiveLogSoftmaxWithLoss {
    pub head: Linear,
    tails: Vec<(Tensor, Tensor)>,
    config: AdaptiveLogSoftmaxConfig,
    training: bool,
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

fn projection_weight(input: usize, output: usize, rng: &mut Rng) -> Result<Tensor> {
    let count = checked_elements(&[output, input])?;
    let bound = if input == 0 {
        0.0
    } else {
        1.0 / (input as f64).sqrt()
    };
    Tensor::parameter(
        (0..count)
            .map(|_| (2.0 * rng.uniform() - 1.0) * bound)
            .collect(),
        vec![output, input],
    )
}

impl AdaptiveLogSoftmaxWithLoss {
    pub fn new(
        in_features: usize,
        n_classes: usize,
        cutoffs: &[usize],
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::with_config(
            AdaptiveLogSoftmaxConfig {
                in_features,
                n_classes,
                cutoffs: cutoffs.to_vec(),
                div_value: 4.0,
                head_bias: false,
            },
            rng,
        )
    }

    pub fn with_config(config: AdaptiveLogSoftmaxConfig, rng: &mut Rng) -> Result<Self> {
        if config.in_features == 0
            || config.n_classes < 2
            || config.n_classes > i64::MAX as usize
            || config.cutoffs.is_empty()
            || config.cutoffs[0] == 0
            || config.cutoffs.iter().any(|&c| c >= config.n_classes)
            || config.cutoffs.windows(2).any(|p| p[0] >= p[1])
            || !config.div_value.is_finite()
            || config.div_value <= 0.0
        {
            return Err(invalid(
                "adaptive softmax requires positive features, >=2 classes, strictly increasing interior cutoffs and finite positive div_value",
            ));
        }
        let head_size = config.cutoffs[0]
            .checked_add(config.cutoffs.len())
            .ok_or_else(|| invalid("adaptive softmax head size overflows"))?;
        // Validate all dimensions before consuming RNG or constructing parameters.
        checked_elements(&[head_size, config.in_features])?;
        let mut dimensions = Vec::with_capacity(config.cutoffs.len());
        for (i, &low) in config.cutoffs.iter().enumerate() {
            // Python's float `//` corrects the quotient using the remainder;
            // floor(a/b) alone differs, e.g. 2 // 0.1 is 19 rather than 20.
            let divisor = config.div_value.powf(i as f64 + 1.0);
            let hidden = Tensor::scalar(config.in_features as f64)
                .floor_divide(&Tensor::scalar(divisor))?
                .item()?;
            if !hidden.is_finite() || hidden >= usize::MAX as f64 {
                return Err(invalid("adaptive softmax tail width overflows"));
            }
            let hidden = hidden as usize;
            let high = config
                .cutoffs
                .get(i + 1)
                .copied()
                .unwrap_or(config.n_classes);
            checked_elements(&[hidden, config.in_features])?;
            checked_elements(&[high - low, hidden])?;
            dimensions.push((hidden, high - low));
        }
        let head = Linear::new(config.in_features, head_size, config.head_bias, rng)?;
        let mut tails = Vec::with_capacity(dimensions.len());
        for (hidden, classes) in dimensions {
            tails.push((
                projection_weight(config.in_features, hidden, rng)?,
                projection_weight(hidden, classes, rng)?,
            ));
        }
        Ok(Self {
            head,
            tails,
            config,
            training: true,
        })
    }

    pub fn config(&self) -> &AdaptiveLogSoftmaxConfig {
        &self.config
    }

    /// Projection and class weights for a tail, including possible zero widths.
    pub fn tail_parameters(&self, index: usize) -> Option<(&Tensor, &Tensor)> {
        self.tails.get(index).map(|(a, b)| (a, b))
    }

    fn validate_input(&self, input: &Tensor, unbatched: bool) -> Result<()> {
        let shape = input.shape();
        if (shape.len() != 2 && !(unbatched && shape.len() == 1))
            || shape.last() != Some(&self.config.in_features)
        {
            return Err(Error::InvalidShape(
                "adaptive softmax expects [N, in_features], or [in_features] with a scalar target"
                    .into(),
            ));
        }
        if !matches!(input.dtype(), DType::F32 | DType::F64)
            || self.parameters().iter().any(|p| p.dtype() != input.dtype())
        {
            return Err(invalid(
                "adaptive softmax input and parameters require matching F32/F64 dtypes",
            ));
        }
        Ok(())
    }

    fn tail(&self, index: usize, input: &Tensor) -> Result<Tensor> {
        let (projection, classes) = &self.tails[index];
        input
            .matmul(&projection.transpose(0, 1)?)?
            .matmul(&classes.transpose(0, 1)?)
    }

    pub fn forward_with_target(
        &self,
        input: &Tensor,
        target: &Tensor,
    ) -> Result<AdaptiveLogSoftmaxOutput> {
        if crate::amp::is_autocast_enabled() {
            return crate::amp::disabled(|| self.forward_with_target(input, target));
        }
        self.validate_input(input, true)?;
        let single = input.ndim() == 1;
        let batch = if single { 1 } else { input.shape()[0] };
        let expected = if single { vec![] } else { vec![batch] };
        if target.shape() != expected || target.dtype() != DType::I64 {
            return Err(invalid(
                "adaptive softmax target must be I64 and match the input batch (scalar for unbatched input)",
            ));
        }
        let targets = target.data_i64()?;
        if targets
            .iter()
            .any(|&t| t < 0 || t as usize >= self.config.n_classes)
        {
            return Err(invalid("adaptive softmax target is outside [0, n_classes)"));
        }
        let input = if single {
            input.unsqueeze(0)?
        } else {
            input.clone()
        };
        let shortlist = self.config.cutoffs[0];
        let mut head_indices: Vec<i64> = targets.clone();
        let mut output = Tensor::new_with_dtype(vec![0.0; batch], vec![batch], input.dtype())?;
        for i in 0..self.tails.len() {
            let low = self.config.cutoffs[i];
            let high = self
                .config
                .cutoffs
                .get(i + 1)
                .copied()
                .unwrap_or(self.config.n_classes);
            let rows: Vec<_> = targets
                .iter()
                .enumerate()
                .filter_map(|(row, &t)| (t as usize >= low && (t as usize) < high).then_some(row))
                .collect();
            if rows.is_empty() {
                continue;
            }
            let local_indices = Tensor::from_i64(
                rows.iter().map(|&r| targets[r] - low as i64).collect(),
                vec![rows.len(), 1],
            )?;
            let local = self
                .tail(i, &input.index_select(0, &rows)?)?
                .log_softmax(1)?
                .gather(1, &local_indices)?
                .reshape(&[rows.len()])?;
            output = output.index_copy(0, &rows, &local)?;
            for row in rows {
                head_indices[row] = (shortlist + i) as i64;
            }
        }
        let head_indices = Tensor::from_i64(head_indices, vec![batch, 1])?;
        output = output.add(
            &self
                .head
                .forward(&input)?
                .log_softmax(1)?
                .gather(1, &head_indices)?
                .reshape(&[batch])?,
        )?;
        let loss = output.mean()?.neg()?;
        if single {
            output = output.reshape(&[])?;
        }
        Ok(AdaptiveLogSoftmaxOutput { output, loss })
    }

    fn full_log_prob(&self, input: &Tensor, head_output: &Tensor) -> Result<Tensor> {
        checked_elements(&[input.shape()[0], self.config.n_classes])?;
        let shortlist = self.config.cutoffs[0];
        let head = head_output.log_softmax(1)?;
        let mut chunks = vec![head.narrow(1, 0, shortlist)?];
        for i in 0..self.tails.len() {
            chunks.push(self.tail(i, input)?.log_softmax(1)?.add(&head.narrow(
                1,
                shortlist + i,
                1,
            )?)?);
        }
        Tensor::concat(&chunks, 1)
    }

    /// Full `[N, n_classes]` log probabilities; this evaluates every tail.
    pub fn log_prob(&self, input: &Tensor) -> Result<Tensor> {
        if crate::amp::is_autocast_enabled() {
            return crate::amp::disabled(|| self.log_prob(input));
        }
        self.validate_input(input, false)?;
        self.full_log_prob(input, &self.head.forward(input)?)
    }

    /// I64 class predictions. Head-shortlist winners need no tail evaluation.
    pub fn predict(&self, input: &Tensor) -> Result<Tensor> {
        if crate::amp::is_autocast_enabled() {
            return crate::amp::disabled(|| self.predict(input));
        }
        self.validate_input(input, false)?;
        let head = self.head.forward(input)?;
        let mut predictions = head.argmax(1)?;
        let rows: Vec<_> = predictions
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p >= self.config.cutoffs[0]).then_some(i))
            .collect();
        if !rows.is_empty() {
            let result = if rows.len() == predictions.len() {
                self.full_log_prob(input, &head)?
            } else {
                self.full_log_prob(
                    &input.index_select(0, &rows)?,
                    &head.index_select(0, &rows)?,
                )?
            }
            .argmax(1)?;
            for (&row, p) in rows.iter().zip(result) {
                predictions[row] = p;
            }
        }
        Tensor::from_i64(
            predictions.into_iter().map(|p| p as i64).collect(),
            vec![input.shape()[0]],
        )
    }
}

impl Module for AdaptiveLogSoftmaxWithLoss {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.log_prob(input)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut parameters: Vec<_> = self
            .head
            .named_parameters()
            .into_iter()
            .map(|(name, t)| (format!("head.{name}"), t))
            .collect();
        for (i, (projection, classes)) in self.tails.iter().enumerate() {
            parameters.push((format!("tail.{i}.0.weight"), projection.clone()));
            parameters.push((format!("tail.{i}.1.weight"), classes.clone()));
        }
        parameters
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
