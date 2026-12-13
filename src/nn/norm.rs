use super::{Module, checked_elements};
#[path = "sync_batch_norm.rs"]
mod sync;
use crate::func::FunctionalState;
use crate::{DType, Error, Result, Tensor};
pub use sync::SyncBatchNorm;

fn validate(features: usize, eps: f64) -> Result<()> {
    if features == 0 || !eps.is_finite() || eps <= 0.0 {
        return Err(Error::InvalidArgument(
            "normalization requires positive features and epsilon".into(),
        ));
    }
    checked_elements(&[features])?;
    Ok(())
}
fn channel_shape(rank: usize, channels: usize) -> Vec<usize> {
    let mut s = vec![1; rank];
    s[1] = channels;
    s
}

#[derive(Clone, Copy, Debug)]
pub struct ChannelNormOptions {
    pub use_input_stats: bool,
    pub momentum: f64,
    pub eps: f64,
}
impl Default for ChannelNormOptions {
    fn default() -> Self {
        Self {
            use_input_stats: true,
            momentum: 0.1,
            eps: 1e-5,
        }
    }
}

/// Apply channel normalization with explicit affine tensors and optional mutable running statistics.
pub fn batch_norm(
    x: &Tensor,
    running: Option<(&Tensor, &Tensor)>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    options: ChannelNormOptions,
) -> Result<Tensor> {
    functional_channel_norm(x, running, weight, bias, options, false)
}

/// Normalize each batch element independently over its spatial dimensions.
pub fn instance_norm(
    x: &Tensor,
    running: Option<(&Tensor, &Tensor)>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    options: ChannelNormOptions,
) -> Result<Tensor> {
    functional_channel_norm(x, running, weight, bias, options, true)
}

fn functional_channel_norm(
    x: &Tensor,
    running: Option<(&Tensor, &Tensor)>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    options: ChannelNormOptions,
    instance: bool,
) -> Result<Tensor> {
    let s = x.shape();
    if s.len() < 2 || (instance && s.len() < 3) || !x.dtype().is_floating() {
        return Err(Error::InvalidShape(
            "channel normalization requires a floating batched input".into(),
        ));
    }
    let channels = s[1];
    validate(channels, options.eps)?;
    validate_momentum(Some(options.momentum))?;
    if !options.use_input_stats && running.is_none() {
        return Err(Error::InvalidArgument(
            "evaluation requires running_mean and running_var".into(),
        ));
    }
    if let Some((mean, var)) = running {
        if mean.requires_grad() || var.requires_grad() {
            return Err(Error::InvalidArgument(
                "running statistics must not require gradients".into(),
            ));
        }
        if options.use_input_stats {
            mean.validate_assignment(channels)?;
            var.validate_assignment(channels)?;
            if mean.storage_id() == var.storage_id()
                || [Some(x), weight, bias].into_iter().flatten().any(|t| {
                    t.storage_id() == mean.storage_id() || t.storage_id() == var.storage_id()
                })
            {
                return Err(Error::InvalidArgument(
                    "mutable running statistics must have independent storage".into(),
                ));
            }
        }
    }
    let affine = weight.is_some() || bias.is_some();
    let option_dtype = weight
        .or(bias)
        .or(running.map(|r| r.0))
        .map_or(x.dtype(), Tensor::dtype);
    let weight = match weight {
        Some(w) => w.clone(),
        None if affine => Tensor::full(&[channels], 1.0, option_dtype)?,
        None => x.clone(),
    };
    let bias = match bias {
        Some(b) => b.clone(),
        None if affine => Tensor::full(&[channels], 0.0, option_dtype)?,
        None => x.clone(),
    };
    let (mean, var) = running.unwrap_or((x, x));
    let counter = Tensor::from_i64(vec![0], [])?;
    let dimensions = s.len().saturating_sub(2).max(1);
    if instance {
        let layer = InstanceNorm {
            weight,
            bias,
            running_mean: mean.clone(),
            running_var: var.clone(),
            num_batches_tracked: counter,
            channels,
            eps: options.eps,
            momentum: options.momentum,
            dimensions,
            affine,
            track_running: running.is_some(),
            training: options.use_input_stats,
        };
        let mut state = layer.channel_state();
        state.registered = false;
        layer.compute(x, state)
    } else {
        let layer = BatchNorm1d {
            weight,
            bias,
            running_mean: mean.clone(),
            running_var: var.clone(),
            num_batches_tracked: counter,
            features: channels,
            eps: options.eps,
            momentum: Some(options.momentum),
            dimensions,
            affine,
            track_running: running.is_some(),
            training: options.use_input_stats,
        };
        let mut state = layer.channel_state();
        state.registered = false;
        layer.compute(x, state)
    }
}
fn reduce_axes(input: &Tensor, axes: &[usize]) -> Result<Tensor> {
    axes.iter()
        .try_fold(input.clone(), |x, &axis| x.mean_axis(axis, true))
}
fn normalize(input: &Tensor, axes: &[usize], eps: f64) -> Result<Tensor> {
    let centered = input.sub(&reduce_axes(input, axes)?)?;
    centered.div(
        &reduce_axes(&centered.mul(&centered)?, axes)?
            .add_scalar(eps)?
            .sqrt()?,
    )
}

fn validate_momentum(momentum: Option<f64>) -> Result<()> {
    if momentum.is_some_and(|m| !m.is_finite() || !(0.0..=1.0).contains(&m)) {
        return Err(Error::InvalidArgument("momentum must be in [0,1]".into()));
    }
    Ok(())
}

fn validate_channel_state(
    input: &Tensor,
    features: usize,
    tensors: &[&Tensor],
    registered: bool,
) -> Result<()> {
    if !input.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "normalization requires floating input".into(),
        ));
    }
    for tensor in tensors {
        if tensor.shape() != [features]
            || tensor.dtype() != input.dtype()
            || (registered && !tensor.is_leaf())
        {
            return Err(Error::InvalidArgument(
                "normalization parameters and buffers must be channel-shaped leaves matching input dtype".into(),
            ));
        }
    }
    Ok(())
}

fn batch_counter(counter: &Tensor) -> Result<i64> {
    if counter.dtype() != DType::I64 || !counter.shape().is_empty() || !counter.is_leaf() {
        return Err(Error::InvalidArgument(
            "batch counter must be a scalar I64 leaf".into(),
        ));
    }
    let value = counter.data_i64()?[0];
    if value < 0 {
        return Err(Error::InvalidArgument(
            "batch counter must be nonnegative".into(),
        ));
    }
    Ok(value)
}

/// Normalize one or more trailing dimensions using population variance.
#[derive(Debug)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    normalized_shape: Vec<usize>,
    eps: f64,
    affine: bool,
}
impl LayerNorm {
    pub fn new(features: usize, eps: f64) -> Result<Self> {
        Self::with_shape(&[features], eps)
    }
    pub fn with_shape(shape: &[usize], eps: f64) -> Result<Self> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(Error::InvalidShape(
                "normalized shape must be nonempty and positive".into(),
            ));
        }
        let count = checked_elements(shape)?;
        validate(count, eps)?;
        Ok(Self {
            weight: Tensor::parameter(vec![1.0; count], shape.to_vec())?,
            bias: Tensor::parameter(vec![0.0; count], shape.to_vec())?,
            normalized_shape: shape.to_vec(),
            eps,
            affine: true,
        })
    }
    pub fn affine(mut self, enabled: bool) -> Self {
        self.affine = enabled;
        self
    }
}
impl LayerNorm {
    fn compute(&self, input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let affine_parameters = [weight, bias];
        if crate::amp::norm_input(input, if self.affine { &affine_parameters } else { &[] }) {
            return crate::amp::disabled(|| {
                self.compute(&input.to_dtype(DType::F32)?, weight, bias)?
                    .to_dtype(input.dtype())
            });
        }
        let shape = input.shape();
        if shape.len() < self.normalized_shape.len()
            || shape[shape.len() - self.normalized_shape.len()..] != self.normalized_shape
        {
            return Err(Error::InvalidShape(
                "layer norm trailing shape mismatch".into(),
            ));
        }
        let axes: Vec<_> = (shape.len() - self.normalized_shape.len()..shape.len()).collect();
        let output = normalize(input, &axes, self.eps)?;
        if self.affine {
            output.mul(weight)?.add(bias)
        } else {
            Ok(output)
        }
    }
}
impl Module for LayerNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.compute(input, &self.weight, &self.bias)
    }
    fn forward_with_state(&self, input: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        if self.affine {
            self.compute(input, state.get("weight")?, state.get("bias")?)
        } else {
            self.forward(input)
        }
    }
    fn parameters(&self) -> Vec<Tensor> {
        if self.affine {
            vec![self.weight.clone(), self.bias.clone()]
        } else {
            Vec::new()
        }
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        if self.affine {
            vec![
                ("weight".into(), self.weight.clone()),
                ("bias".into(), self.bias.clone()),
            ]
        } else {
            Vec::new()
        }
    }
}

/// Root mean square normalization over arbitrary trailing dimensions.
#[derive(Debug)]
pub struct RmsNorm {
    pub weight: Tensor,
    shape: Vec<usize>,
    eps: f64,
}
impl RmsNorm {
    pub fn new(features: usize, eps: f64) -> Result<Self> {
        Self::with_shape(&[features], eps)
    }
    pub fn with_shape(shape: &[usize], eps: f64) -> Result<Self> {
        let count = checked_elements(shape)?;
        validate(count, eps)?;
        if shape.is_empty() || shape.contains(&0) {
            return Err(Error::InvalidShape(
                "RMS normalized shape must be positive".into(),
            ));
        }
        Ok(Self {
            weight: Tensor::parameter(vec![1.0; count], shape.to_vec())?,
            shape: shape.to_vec(),
            eps,
        })
    }
}
impl RmsNorm {
    fn compute(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        if crate::amp::norm_input(input, &[weight]) {
            return crate::amp::disabled(|| {
                self.compute(&input.to_dtype(DType::F32)?, weight)?
                    .to_dtype(input.dtype())
            });
        }
        let s = input.shape();
        if s.len() < self.shape.len() || s[s.len() - self.shape.len()..] != self.shape {
            return Err(Error::InvalidShape(
                "RMS norm trailing shape mismatch".into(),
            ));
        }
        let axes: Vec<_> = (s.len() - self.shape.len()..s.len()).collect();
        input
            .div(
                &reduce_axes(&input.mul(input)?, &axes)?
                    .add_scalar(self.eps)?
                    .sqrt()?,
            )?
            .mul(weight)
    }
}
impl Module for RmsNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.compute(input, &self.weight)
    }
    fn forward_with_state(&self, input: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.compute(input, state.get("weight")?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".into(), self.weight.clone())]
    }
}

/// Borrow registered or externally supplied tensors without changing the module.
#[derive(Clone, Copy)]
struct ChannelState<'a> {
    weight: &'a Tensor,
    bias: &'a Tensor,
    running_mean: &'a Tensor,
    running_var: &'a Tensor,
    num_batches_tracked: &'a Tensor,
    registered: bool,
}
impl<'a> ChannelState<'a> {
    fn resolve(
        mut self,
        state: &FunctionalState<'a>,
        affine: bool,
        tracked: bool,
        training: bool,
    ) -> Result<Self> {
        self.registered = false;
        if affine {
            self.weight = state.get("weight")?;
            self.bias = state.get("bias")?;
        }
        if tracked {
            let buffer = |name| {
                if training {
                    state.buffer_for_update(name)
                } else {
                    state.get(name)
                }
            };
            self.running_mean = buffer("running_mean")?;
            self.running_var = buffer("running_var")?;
            self.num_batches_tracked = buffer("num_batches_tracked")?;
            if self.running_mean.requires_grad() || self.running_var.requires_grad() {
                return Err(Error::InvalidArgument(
                    "running statistics must not require gradients".into(),
                ));
            }
        }
        Ok(self)
    }
}

/// Batch normalization for `[N,C]` or `[N,C,L]` tensors.
#[derive(Debug)]
pub struct BatchNorm1d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    /// Persistent I64 counter, including when a fixed momentum is used.
    pub num_batches_tracked: Tensor,
    features: usize,
    eps: f64,
    momentum: Option<f64>,
    training: bool,
    dimensions: usize,
    affine: bool,
    track_running: bool,
}
impl BatchNorm1d {
    pub fn new(features: usize, eps: f64, momentum: f64) -> Result<Self> {
        Self::with_momentum(features, eps, Some(momentum))
    }
    /// `None` uses a cumulative average of batch statistics, as in PyTorch.
    pub fn with_momentum(features: usize, eps: f64, momentum: Option<f64>) -> Result<Self> {
        Self::new_dims(features, eps, momentum, 1)
    }
    fn new_dims(
        features: usize,
        eps: f64,
        momentum: Option<f64>,
        dimensions: usize,
    ) -> Result<Self> {
        validate(features, eps)?;
        validate_momentum(momentum)?;
        Ok(Self {
            weight: Tensor::parameter(vec![1.0; features], vec![features])?,
            bias: Tensor::parameter(vec![0.0; features], vec![features])?,
            running_mean: Tensor::zeros(&[features])?,
            running_var: Tensor::ones(&[features])?,
            num_batches_tracked: Tensor::from_i64(vec![0], vec![])?,
            features,
            eps,
            momentum,
            training: true,
            dimensions,
            affine: true,
            track_running: true,
        })
    }
    pub fn affine(mut self, enabled: bool) -> Self {
        self.affine = enabled;
        self
    }
    pub fn track_running_stats(mut self, enabled: bool) -> Self {
        self.track_running = enabled;
        self
    }
    pub fn momentum(mut self, momentum: Option<f64>) -> Result<Self> {
        validate_momentum(momentum)?;
        self.momentum = momentum;
        Ok(self)
    }
}
impl BatchNorm1d {
    /// Epsilon added to the population variance before normalization.
    pub fn eps(&self) -> f64 {
        self.eps
    }
    /// Weight of the newest batch, or None for the cumulative average.
    pub fn running_momentum(&self) -> Option<f64> {
        self.momentum
    }
    pub fn num_features(&self) -> usize {
        self.features
    }
    fn channel_state(&self) -> ChannelState<'_> {
        ChannelState {
            weight: &self.weight,
            bias: &self.bias,
            running_mean: &self.running_mean,
            running_var: &self.running_var,
            num_batches_tracked: &self.num_batches_tracked,
            registered: true,
        }
    }
    fn compute(&self, input: &Tensor, state: ChannelState<'_>) -> Result<Tensor> {
        let mut amp_parameters = Vec::new();
        if self.affine {
            amp_parameters.extend([state.weight, state.bias]);
        }
        if self.track_running {
            amp_parameters.extend([state.running_mean, state.running_var]);
        }
        if crate::amp::norm_input(input, &amp_parameters) {
            return crate::amp::disabled(|| {
                self.compute(&input.to_dtype(DType::F32)?, state)?
                    .to_dtype(input.dtype())
            });
        }
        let s = input.shape();
        if s.len() < 2
            || s[1] != self.features
            || !(s.len() == self.dimensions + 2 || (self.dimensions == 1 && s.len() == 2))
        {
            return Err(Error::InvalidShape(
                "batch norm input rank/channels mismatch".into(),
            ));
        }
        let broadcast = channel_shape(s.len(), self.features);
        let axes: Vec<_> = (0..s.len()).filter(|&axis| axis != 1).collect();
        let samples = input.numel() / self.features;
        validate_channel_state(input, self.features, &amp_parameters, state.registered)?;
        let count = if self.track_running {
            Some(batch_counter(state.num_batches_tracked)?)
        } else {
            None
        };
        let next_count = count
            .filter(|_| self.training)
            .map(|n| {
                n.checked_add(1)
                    .ok_or_else(|| Error::InvalidArgument("batch counter overflows I64".into()))
            })
            .transpose()?;
        let mut updates = None;
        let (mean, var) = if self.training || !self.track_running {
            if samples == 1 {
                return Err(Error::InvalidShape(
                    "batch norm training requires two values per channel".into(),
                ));
            }
            // Empty inputs preserve running statistics, but still count as a batch.
            let (mean, var) = if samples == 0 {
                (
                    Tensor::full(&broadcast, 0.0, input.dtype())?,
                    Tensor::full(&broadcast, 1.0, input.dtype())?,
                )
            } else {
                let mean = reduce_axes(input, &axes)?;
                let centered = input.sub(&mean)?;
                let var = reduce_axes(&centered.mul(&centered)?, &axes)?;
                (mean, var)
            };
            if let Some(count) = next_count.filter(|_| samples != 0) {
                let m = mean.data();
                let v = var.data();
                let oldm = state.running_mean.data();
                let oldv = state.running_var.data();
                let corr = samples as f64 / (samples - 1) as f64;
                let factor = self.momentum.unwrap_or(1.0 / count as f64);
                updates = Some((
                    oldm.iter()
                        .zip(m)
                        .map(|(a, b)| (1.0 - factor) * a + factor * b)
                        .collect::<Vec<_>>(),
                    oldv.iter()
                        .zip(v)
                        .map(|(a, b)| (1.0 - factor) * a + factor * b * corr)
                        .collect::<Vec<_>>(),
                ));
            }
            (mean, var)
        } else {
            (
                state.running_mean.detach().copy().reshape(&broadcast)?,
                state.running_var.detach().copy().reshape(&broadcast)?,
            )
        };
        let output = input.sub(&mean)?.div(&var.add_scalar(self.eps)?.sqrt()?)?;
        let output = if self.affine {
            output
                .mul(&state.weight.reshape(&broadcast)?)?
                .add(&state.bias.reshape(&broadcast)?)?
        } else {
            output
        };
        // Commit only after shape/dtype validation and graph construction succeed.
        if let Some((mean, var)) = updates {
            state.running_mean.assign(&mean)?;
            state.running_var.assign(&var)?;
        }
        if let Some(count) = next_count {
            state
                .num_batches_tracked
                .assign_tensor(&Tensor::from_i64(vec![count], vec![])?)?;
        }
        Ok(output)
    }
}
impl Module for BatchNorm1d {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.compute(input, self.channel_state())
    }
    fn forward_with_state(&self, input: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.compute(
            input,
            self.channel_state()
                .resolve(state, self.affine, self.track_running, self.training)?,
        )
    }
    fn parameters(&self) -> Vec<Tensor> {
        if self.affine {
            vec![self.weight.clone(), self.bias.clone()]
        } else {
            Vec::new()
        }
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        if self.affine {
            vec![
                ("weight".into(), self.weight.clone()),
                ("bias".into(), self.bias.clone()),
            ]
        } else {
            Vec::new()
        }
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        if self.track_running {
            vec![
                ("running_mean".into(), self.running_mean.clone()),
                ("running_var".into(), self.running_var.clone()),
                (
                    "num_batches_tracked".into(),
                    self.num_batches_tracked.clone(),
                ),
            ]
        } else {
            Vec::new()
        }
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
macro_rules! batch_wrapper {
    ($name:ident,$dim:expr) => {
        #[derive(Debug)]
        pub struct $name(BatchNorm1d);
        impl $name {
            pub fn new(features: usize, eps: f64, momentum: f64) -> Result<Self> {
                Self::with_momentum(features, eps, Some(momentum))
            }
            pub fn with_momentum(features: usize, eps: f64, momentum: Option<f64>) -> Result<Self> {
                Ok(Self(BatchNorm1d::new_dims(features, eps, momentum, $dim)?))
            }
            pub fn affine(mut self, enabled: bool) -> Self {
                self.0.affine = enabled;
                self
            }
            pub fn track_running_stats(mut self, enabled: bool) -> Self {
                self.0.track_running = enabled;
                self
            }
            pub fn momentum(mut self, momentum: Option<f64>) -> Result<Self> {
                validate_momentum(momentum)?;
                self.0.momentum = momentum;
                Ok(self)
            }
        }
        impl std::ops::Deref for $name {
            type Target = BatchNorm1d;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.0.forward(x)
            }
            fn forward_with_state(
                &self,
                input: &Tensor,
                state: &FunctionalState<'_>,
            ) -> Result<Tensor> {
                self.0.forward_with_state(input, state)
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.0.parameters()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.0.named_parameters()
            }
            fn named_buffers(&self) -> Vec<(String, Tensor)> {
                self.0.named_buffers()
            }
            fn train(&mut self) {
                self.0.train();
            }
            fn eval(&mut self) {
                self.0.eval();
            }
            fn is_training(&self) -> bool {
                self.0.is_training()
            }
        }
    };
}
batch_wrapper!(BatchNorm2d, 2);
batch_wrapper!(BatchNorm3d, 3);

#[derive(Debug)]
pub struct GroupNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    groups: usize,
    channels: usize,
    eps: f64,
    affine: bool,
}
impl GroupNorm {
    pub fn new(groups: usize, channels: usize, eps: f64) -> Result<Self> {
        validate(channels, eps)?;
        if groups == 0 || !channels.is_multiple_of(groups) {
            return Err(Error::InvalidArgument(
                "group norm channels must be divisible by groups".into(),
            ));
        }
        Ok(Self {
            weight: Tensor::parameter(vec![1.0; channels], vec![channels])?,
            bias: Tensor::parameter(vec![0.0; channels], vec![channels])?,
            groups,
            channels,
            eps,
            affine: true,
        })
    }
    pub fn affine(mut self, enabled: bool) -> Self {
        self.affine = enabled;
        self
    }
}
impl GroupNorm {
    fn compute(&self, input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let affine_parameters = [weight, bias];
        if crate::amp::norm_input(input, if self.affine { &affine_parameters } else { &[] }) {
            return crate::amp::disabled(|| {
                self.compute(&input.to_dtype(DType::F32)?, weight, bias)?
                    .to_dtype(input.dtype())
            });
        }
        let s = input.shape();
        if s.len() < 2 || s[1] != self.channels {
            return Err(Error::InvalidShape("group norm expects [N,C,...]".into()));
        }
        let group_size = checked_elements(&s[1..])? / self.groups;
        let grouped = input.reshape(&[s[0], self.groups, group_size])?;
        let output = normalize(&grouped, &[2], self.eps)?.reshape(&s)?;
        if self.affine {
            let broadcast = channel_shape(s.len(), self.channels);
            output
                .mul(&weight.reshape(&broadcast)?)?
                .add(&bias.reshape(&broadcast)?)
        } else {
            Ok(output)
        }
    }
}
impl Module for GroupNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.compute(input, &self.weight, &self.bias)
    }
    fn forward_with_state(&self, input: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        if self.affine {
            self.compute(input, state.get("weight")?, state.get("bias")?)
        } else {
            self.forward(input)
        }
    }
    fn parameters(&self) -> Vec<Tensor> {
        if self.affine {
            vec![self.weight.clone(), self.bias.clone()]
        } else {
            Vec::new()
        }
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        if self.affine {
            vec![
                ("weight".into(), self.weight.clone()),
                ("bias".into(), self.bias.clone()),
            ]
        } else {
            Vec::new()
        }
    }
}

/// Shared state for the spatial instance-normalization layers.
#[derive(Debug)]
pub struct InstanceNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    /// Kept for PyTorch-compatible state dictionaries; InstanceNorm does not increment it.
    pub num_batches_tracked: Tensor,
    channels: usize,
    eps: f64,
    momentum: f64,
    dimensions: usize,
    affine: bool,
    track_running: bool,
    training: bool,
}

impl InstanceNorm {
    fn new_dims(channels: usize, eps: f64, dimensions: usize) -> Result<Self> {
        validate(channels, eps)?;
        Ok(Self {
            weight: Tensor::parameter(vec![1.0; channels], vec![channels])?,
            bias: Tensor::parameter(vec![0.0; channels], vec![channels])?,
            running_mean: Tensor::zeros(&[channels])?,
            running_var: Tensor::ones(&[channels])?,
            num_batches_tracked: Tensor::from_i64(vec![0], vec![])?,
            channels,
            eps,
            momentum: 0.1,
            dimensions,
            affine: false,
            track_running: false,
            training: true,
        })
    }
}

impl InstanceNorm {
    fn channel_state(&self) -> ChannelState<'_> {
        ChannelState {
            weight: &self.weight,
            bias: &self.bias,
            running_mean: &self.running_mean,
            running_var: &self.running_var,
            num_batches_tracked: &self.num_batches_tracked,
            registered: true,
        }
    }
    fn compute(&self, input: &Tensor, state: ChannelState<'_>) -> Result<Tensor> {
        let mut amp_parameters = Vec::new();
        if self.affine {
            amp_parameters.extend([state.weight, state.bias]);
        }
        if self.track_running {
            amp_parameters.extend([state.running_mean, state.running_var]);
        }
        if crate::amp::norm_input(input, &amp_parameters) {
            return crate::amp::disabled(|| {
                self.compute(&input.to_dtype(DType::F32)?, state)?
                    .to_dtype(input.dtype())
            });
        }
        let unbatched = input.ndim() == self.dimensions + 1;
        let input = if unbatched {
            input.unsqueeze(0)?
        } else {
            input.clone()
        };
        let shape = input.shape();
        if shape.len() != self.dimensions + 2 || shape[1] != self.channels {
            return Err(Error::InvalidShape(
                "instance norm input rank/channels mismatch".into(),
            ));
        }
        validate_channel_state(&input, self.channels, &amp_parameters, state.registered)?;
        if self.track_running {
            batch_counter(state.num_batches_tracked)?;
        }
        let broadcast = channel_shape(shape.len(), self.channels);
        let use_input_stats = self.training || !self.track_running;
        let mut updates = None;
        let (mean, var) = if use_input_stats {
            let spatial = checked_elements(&shape[2..])?;
            if spatial == 1 {
                return Err(Error::InvalidShape(
                    "instance norm training requires two spatial values".into(),
                ));
            }
            let (mean, var) = if input.numel() == 0 {
                (
                    Tensor::full(&broadcast, 0.0, input.dtype())?,
                    Tensor::full(&broadcast, 1.0, input.dtype())?,
                )
            } else {
                let axes: Vec<_> = (2..shape.len()).collect();
                let mean = reduce_axes(&input, &axes)?;
                let centered = input.sub(&mean)?;
                let var = reduce_axes(&centered.square()?, &axes)?;
                (mean, var)
            };
            if self.training && self.track_running {
                // Each instance contributes its spatial statistics; variance is unbiased
                // before averaging instances, unlike the population variance used above.
                let (means, variances) = if input.numel() == 0 {
                    (vec![f64::NAN; self.channels], vec![f64::NAN; self.channels])
                } else {
                    let correction = spatial as f64 / (spatial - 1) as f64;
                    (
                        mean.mean_axis(0, false)?.data(),
                        var.mean_axis(0, false)?.scale(correction)?.data(),
                    )
                };
                let factor = self.momentum;
                updates = Some((
                    state
                        .running_mean
                        .data()
                        .iter()
                        .zip(means)
                        .map(|(old, value)| (1.0 - factor) * old + factor * value)
                        .collect::<Vec<_>>(),
                    state
                        .running_var
                        .data()
                        .iter()
                        .zip(variances)
                        .map(|(old, value)| (1.0 - factor) * old + factor * value)
                        .collect::<Vec<_>>(),
                ));
            }
            (mean, var)
        } else {
            (
                state.running_mean.detach().copy().reshape(&broadcast)?,
                state.running_var.detach().copy().reshape(&broadcast)?,
            )
        };
        let output = input.sub(&mean)?.div(&var.add_scalar(self.eps)?.sqrt()?)?;
        let output = if self.affine {
            output
                .mul(&state.weight.reshape(&broadcast)?)?
                .add(&state.bias.reshape(&broadcast)?)?
        } else {
            output
        };
        let output = if unbatched {
            output.squeeze(Some(0))?
        } else {
            output
        };
        if let Some((mean, var)) = updates {
            state.running_mean.assign(&mean)?;
            state.running_var.assign(&var)?;
        }
        Ok(output)
    }
}
impl Module for InstanceNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.compute(input, self.channel_state())
    }
    fn forward_with_state(&self, input: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.compute(
            input,
            self.channel_state()
                .resolve(state, self.affine, self.track_running, self.training)?,
        )
    }
    fn parameters(&self) -> Vec<Tensor> {
        if self.affine {
            vec![self.weight.clone(), self.bias.clone()]
        } else {
            Vec::new()
        }
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        if self.affine {
            vec![
                ("weight".into(), self.weight.clone()),
                ("bias".into(), self.bias.clone()),
            ]
        } else {
            Vec::new()
        }
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        if self.track_running {
            vec![
                ("running_mean".into(), self.running_mean.clone()),
                ("running_var".into(), self.running_var.clone()),
                (
                    "num_batches_tracked".into(),
                    self.num_batches_tracked.clone(),
                ),
            ]
        } else {
            Vec::new()
        }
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

macro_rules! instance_wrapper {
    ($name:ident,$dim:expr) => {
        /// Instance normalization with optional affine parameters and running statistics.
        #[derive(Debug)]
        pub struct $name(InstanceNorm);
        impl $name {
            pub fn new(channels: usize, eps: f64) -> Result<Self> {
                Ok(Self(InstanceNorm::new_dims(channels, eps, $dim)?))
            }
            pub fn affine(mut self, enabled: bool) -> Self {
                self.0.affine = enabled;
                self
            }
            pub fn track_running_stats(mut self, enabled: bool) -> Self {
                self.0.track_running = enabled;
                self
            }
            pub fn momentum(mut self, momentum: f64) -> Result<Self> {
                validate_momentum(Some(momentum))?;
                self.0.momentum = momentum;
                Ok(self)
            }
        }
        impl std::ops::Deref for $name {
            type Target = InstanceNorm;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.0.forward(x)
            }
            fn forward_with_state(
                &self,
                input: &Tensor,
                state: &FunctionalState<'_>,
            ) -> Result<Tensor> {
                self.0.forward_with_state(input, state)
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.0.parameters()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.0.named_parameters()
            }
            fn named_buffers(&self) -> Vec<(String, Tensor)> {
                self.0.named_buffers()
            }
            fn train(&mut self) {
                self.0.train();
            }
            fn eval(&mut self) {
                self.0.eval();
            }
            fn is_training(&self) -> bool {
                self.0.is_training()
            }
        }
    };
}
instance_wrapper!(InstanceNorm1d, 1);
instance_wrapper!(InstanceNorm2d, 2);
instance_wrapper!(InstanceNorm3d, 3);
