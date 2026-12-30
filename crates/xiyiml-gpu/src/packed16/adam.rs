//! Adam-family updates for true 16-bit parameters. Full or compact histories are separate
//! from the weights and are committed only after all candidates are finite.
use super::*;
use xiyiml::{
    amp::{GradScaler, StepOutcome},
    optim::{AdamConfig, ParameterGroupState},
    scheduler::{ScheduleMomentum, ScheduleRates, ScheduleTarget, SchedulerState},
};

mod resume;

// The fused update reads interleaved m, v and (for AMSGrad) max_v directly
// from the chosen storage. No persistent or temporary F32 mirror is needed.
#[derive(Clone, Debug)]
pub(crate) enum History {
    Full(GpuTensor),
    Packed(GpuTensor16),
}

impl History {
    fn new(gpu: &Gpu, shape: &[usize], dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::Full(gpu.allocate(shape)?)),
            DType::BF16 | DType::F16 => Ok(Self::Packed(GpuTensor16::allocate(gpu, shape, dtype)?)),
            _ => Err(invalid("invalid packed Adam moment dtype")),
        }
    }

    fn buffer(&self) -> &Buffer {
        match self {
            Self::Full(t) => &t.buffer,
            Self::Packed(t) => &t.buffer,
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Self::Full(_) => DType::F32,
            Self::Packed(t) => t.dtype,
        }
    }
}

#[derive(Debug)]
pub struct AcceleratedAdam16<'a> {
    model: &'a mut Accelerated16,
    configs: Vec<AdamConfig>,
    groups: Vec<Option<usize>>,
    steps: u64,
    parameter_steps: Vec<u64>,
    moments: Vec<Option<History>>,
}

fn raw_moments(dtype: DType) -> Result<()> {
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Err(invalid(
            "raw Adam moments require F32 or BF16 storage; use adam_f16 for F16 RMS storage",
        ));
    }
    Ok(())
}

fn validate(c: &AdamConfig) -> Result<()> {
    let valid = |x: f64| (x as f32).is_normal() && x > 0.;
    if !(c.learning_rate == 0. || valid(c.learning_rate))
        || !valid(c.epsilon)
        || [c.beta1, c.beta2]
            .iter()
            .any(|&v| v < 0. || !(0.0..1.0).contains(&(v as f32)))
        || c.weight_decay < 0.
        || !(c.learning_rate as f32 * c.weight_decay as f32).is_finite()
    {
        return Err(invalid("invalid packed Adam configuration"));
    }
    Ok(())
}

impl Accelerated16 {
    /// Attach fresh F32 moments to the compact weights. Select AdamW using
    /// decoupled_weight_decay. Dropping the optimizer retains the weights.
    pub fn adam(&mut self, config: AdamConfig) -> Result<AcceleratedAdam16<'_>> {
        self.adam_with_moments(config, DType::F32)
    }

    /// Native Vulkan F16 Adam or AdamW, including compact m and RMS state.
    ///
    /// Requires F16 weights and SHADER_F16. Storing sqrt(v) avoids squaring
    /// small gradients into zero. Loss unscaling, bias corrections and the
    /// epsilon-sensitive division use F32. The final decrement and the
    /// weight subtraction round in F16. Prefer the default F32 moments for
    /// small gradients, very long runs or decay coefficients near one.
    pub fn adam_f16(&mut self, config: AdamConfig) -> Result<AcceleratedAdam16<'_>> {
        self.adam_one_group(config, DType::F16)
    }

    /// Choose F32 (default) or BF16 moment storage independently of the
    /// weight dtype. BF16 rounds the retained state at every step. Current
    /// step bias correction and normalization still use F32 arithmetic.
    pub fn adam_with_moments(
        &mut self,
        config: AdamConfig,
        dtype: DType,
    ) -> Result<AcceleratedAdam16<'_>> {
        raw_moments(dtype)?;
        self.adam_one_group(config, dtype)
    }

    fn adam_one_group(
        &mut self,
        config: AdamConfig,
        dtype: DType,
    ) -> Result<AcceleratedAdam16<'_>> {
        let group = ParameterGroupState {
            parameter_indices: self
                .trainable16()
                .enumerate()
                .filter_map(|(i, b)| b.then_some(i))
                .collect(),
            learning_rate: config.learning_rate,
            weight_decay: config.weight_decay,
        };
        self.build_adam(&[group], config, dtype)
    }

    /// Partition by source parameter name. Settings are (learning rate, decay)
    /// pairs. All aliases of one trainable weight must choose the same group.
    pub fn adam_by_name(
        &mut self,
        settings: &[(f64, f64)],
        mut select: impl FnMut(&str, &Tensor) -> usize,
        config: AdamConfig,
    ) -> Result<AcceleratedAdam16<'_>> {
        let mut groups = settings
            .iter()
            .map(|&(learning_rate, weight_decay)| ParameterGroupState {
                parameter_indices: Vec::new(),
                learning_rate,
                weight_decay,
            })
            .collect::<Vec<_>>();
        let mut assigned = vec![None; self.parameters().len()];
        for (name, i) in self.parameter_names() {
            let p = self.host_parameter16(*i);
            if p.requires_grad() {
                let id = select(name, p);
                let g = groups.get_mut(id).ok_or_else(|| {
                    invalid(format!("unknown compact Adam group {id} for {name}"))
                })?;
                match assigned[*i].replace(id) {
                    None => g.parameter_indices.push(*i),
                    Some(old) if old != id => {
                        return Err(invalid("tied parameters must share one packed Adam group"));
                    }
                    _ => {}
                }
            }
        }
        self.adam_with_groups(&groups, config)
    }

    /// Group indices refer to parameters() and must cover trainable slots
    /// exactly once. Group rates and decay replace the config defaults.
    pub fn adam_with_groups(
        &mut self,
        settings: &[ParameterGroupState],
        config: AdamConfig,
    ) -> Result<AcceleratedAdam16<'_>> {
        self.adam_with_group_moments(settings, config, DType::F32)
    }

    /// Grouped Adam or AdamW with one common storage dtype for all moments.
    pub fn adam_with_group_moments(
        &mut self,
        settings: &[ParameterGroupState],
        config: AdamConfig,
        dtype: DType,
    ) -> Result<AcceleratedAdam16<'_>> {
        raw_moments(dtype)?;
        self.build_adam(settings, config, dtype)
    }

    /// Grouped version of [Self::adam_f16], with independent rates and decay.
    pub fn adam_f16_with_groups(
        &mut self,
        settings: &[ParameterGroupState],
        config: AdamConfig,
    ) -> Result<AcceleratedAdam16<'_>> {
        self.build_adam(settings, config, DType::F16)
    }

    fn build_adam(
        &mut self,
        settings: &[ParameterGroupState],
        config: AdamConfig,
        dtype: DType,
    ) -> Result<AcceleratedAdam16<'_>> {
        self.check_half_mode(dtype == DType::F16)?;
        let active = self.trainable16().collect::<Vec<_>>();
        let mut groups = vec![None; active.len()];
        let mut configs = Vec::with_capacity(settings.len());
        for (id, g) in settings.iter().enumerate() {
            if g.parameter_indices.is_empty() {
                return Err(invalid("empty packed Adam group"));
            }
            for &i in &g.parameter_indices {
                if i >= active.len() || !active[i] || groups[i].replace(id).is_some() {
                    return Err(invalid(
                        "unknown, frozen or duplicate packed Adam parameter",
                    ));
                }
            }
            let c = AdamConfig {
                learning_rate: g.learning_rate,
                weight_decay: g.weight_decay,
                ..config.clone()
            };
            validate(&c)?;
            configs.push(c);
        }
        if configs.is_empty()
            || groups
                .iter()
                .map(Option::is_some)
                .ne(active.iter().copied())
        {
            return Err(invalid("packed Adam groups must cover all trainable slots"));
        }
        let mut moments = Vec::new();
        let stride = 2 + usize::from(config.amsgrad);
        for (w, trainable) in self.parameters().iter().zip(self.trainable16()) {
            moments.push(
                trainable
                    .then(|| History::new(&w.gpu, &[w.numel(), stride], dtype))
                    .transpose()?,
            );
        }
        Ok(AcceleratedAdam16 {
            model: self,
            configs,
            groups,
            steps: 0,
            parameter_steps: vec![0; active.len()],
            moments,
        })
    }

    /// Equivalent to adam with decoupled weight decay enabled.
    pub fn adamw(&mut self, config: AdamConfig) -> Result<AcceleratedAdam16<'_>> {
        self.adam(AdamConfig {
            decoupled_weight_decay: true,
            ..config
        })
    }
}

fn scheduled(
    configs: &[AdamConfig],
    rates: &[f64],
    betas: Option<&[f64]>,
) -> Result<Vec<AdamConfig>> {
    if rates.len() != configs.len() || betas.is_some_and(|b| b.len() != rates.len()) {
        return Err(invalid("packed Adam group count differs from scheduler"));
    }
    let mut next = configs.to_vec();
    for (i, c) in next.iter_mut().enumerate() {
        c.learning_rate = rates[i];
        if let Some(values) = betas {
            c.beta1 = values[i];
        }
        validate(c)?;
    }
    Ok(next)
}
fn check_schedule(configs: &[AdamConfig], state: &SchedulerState) -> Result<()> {
    state.validate()?;
    if let Some((low, high)) = state.momentum_bounds()? {
        for b in [low, high] {
            scheduled(configs, &state.current_lrs, Some(b))?;
        }
    }
    Ok(())
}
impl ScheduleRates for AcceleratedAdam16<'_> {
    fn schedule_rates(&self) -> Vec<f64> {
        self.configs.iter().map(|c| c.learning_rate).collect()
    }
}
impl ScheduleMomentum for AcceleratedAdam16<'_> {
    fn validate_momentum_schedule(&self, state: &SchedulerState) -> Result<()> {
        check_schedule(&self.configs, state)
    }
}
impl ScheduleTarget for AcceleratedAdam16<'_> {
    fn apply_schedule_state(&mut self, state: &SchedulerState) -> Result<()> {
        check_schedule(&self.configs, state)?;
        self.configs = scheduled(
            &self.configs,
            &state.current_lrs,
            state.momentums()?.as_deref(),
        )?;
        Ok(())
    }
}

impl AcceleratedAdam16<'_> {
    pub fn model(&self) -> &Accelerated16 {
        self.model
    }
    /// Toggle normalization mode without discarding optimizer history.
    pub fn set_training(&mut self, training: bool) {
        self.model.set_training(training);
    }
    /// Validate a switch before touching either the model or optimizer state.
    pub fn try_set_training(&mut self, training: bool) -> Result<()> {
        self.model.try_set_training(training)
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }
    /// Configuration of the first group.
    pub fn config(&self) -> &AdamConfig {
        &self.configs[0]
    }
    pub fn group_configs(&self) -> &[AdamConfig] {
        &self.configs
    }
    pub fn parameter_steps(&self) -> &[u64] {
        &self.parameter_steps
    }
    pub fn parameter_groups(&self) -> Vec<ParameterGroupState> {
        let mut out: Vec<_> = self
            .configs
            .iter()
            .map(|c| ParameterGroupState {
                parameter_indices: Vec::new(),
                learning_rate: c.learning_rate,
                weight_decay: c.weight_decay,
            })
            .collect();
        for (i, id) in self.groups.iter().enumerate() {
            if let Some(idx) = *id {
                out[idx].parameter_indices.push(i);
            }
        }
        out
    }
    pub fn learning_rate(&self) -> f64 {
        self.config().learning_rate
    }
    /// Set the same rate for every group.
    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        self.configs = scheduled(&self.configs, &vec![lr; self.configs.len()], None)?;
        Ok(())
    }
    pub fn set_group_learning_rate(&mut self, index: usize, lr: f64) -> Result<()> {
        let slot = self
            .configs
            .get_mut(index)
            .ok_or_else(|| invalid("unknown packed Adam group"))?;
        let candidate = AdamConfig {
            learning_rate: lr,
            ..slot.clone()
        };
        validate(&candidate)?;
        *slot = candidate;
        Ok(())
    }
    /// Storage precision of the running first and second moments.
    pub fn moment_dtype(&self) -> DType {
        // Construction and resume require at least one non-empty group.
        self.moments
            .iter()
            .flatten()
            .next()
            .map_or(DType::F32, History::dtype)
    }

    /// Resident moment buffers, excluding candidate buffers and weights.
    pub fn state_bytes(&self) -> u64 {
        self.moments
            .iter()
            .flatten()
            .map(|m| m.buffer().size())
            .sum()
    }
    pub fn step(
        &mut self,
        input: &GpuTensor16,
        target: Target<'_>,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.apply(|model, update| model.train_target16(input, target, scaler, update))
    }
    pub fn step_objective(
        &mut self,
        inputs: &[&GpuTensor16],
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.apply(|model, update| model.train_objective16(inputs, scaler, update))
    }
    pub fn step_with_loss(
        &mut self,
        inputs: &[&GpuTensor16],
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.apply(|model, update| model.train_custom16(inputs, scaler, update, loss))
    }

    /// Apply unscaled device gradients, e.g. from a multi-call FP16 spike
    /// tape. Missing gradients leave the corresponding moments untouched.
    pub fn apply_gradients(&mut self, gradients: &[Option<GpuTensor16>]) -> Result<StepOutcome> {
        self.apply(|model, update| model.apply_gradients16(gradients, update))
            .map(|(_, status)| status)
    }

    fn apply(
        &mut self,
        run: impl FnOnce(&mut Accelerated16, Update16<'_>) -> Result<(GpuTensor, StepOutcome)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        if self
            .model
            .trainable16()
            .ne(self.moments.iter().map(Option::is_some))
        {
            return Err(invalid(
                "trainable parameters changed, recreate packed Adam",
            ));
        }
        let step = self
            .steps
            .checked_add(1)
            .ok_or_else(|| invalid("packed Adam step overflow"))?;
        let mut next = self.moments.clone();
        let mut counts = self.parameter_steps.clone();
        // Keep the common single-group update allocation free for coefficients.
        let mut one = [GroupStep::default()];
        let mut many;
        let coefficients = if self.configs.len() == 1 {
            &mut one[..]
        } else {
            many = vec![GroupStep::default(); self.configs.len()];
            &mut many[..]
        };
        let update = Update16::Adam {
            coefficients,
            configs: &self.configs,
            groups: &self.groups,
            counts: &mut counts,
            moments: &mut next,
        };
        let result = run(self.model, update)?;
        if result.1 == StepOutcome::Applied {
            self.moments = next;
            self.parameter_steps = counts;
            self.steps = step;
        }
        Ok(result)
    }
}

// Only valid during a single apply. Group options can change between calls
// and parameters missing a gradient need their own bias-correction step.
#[derive(Clone, Copy, Default)]
pub(crate) struct GroupStep {
    step: u64,
    words: [u32; 10],
}

impl GroupStep {
    fn for_step(&mut self, c: &AdamConfig, step: u64, half: bool) -> &[u32; 10] {
        // Step zero is the empty cache. candidate() increments before lookup.
        if self.step != step {
            let t = step as f64;
            let decay = if c.decoupled_weight_decay {
                1. - c.learning_rate * c.weight_decay
            } else {
                c.weight_decay
            };
            self.words = [
                c.beta1,
                c.beta2,
                1. - c.beta1,
                1. - c.beta2,
                (1. - c.beta1.powf(t)).recip(),
                (1. - c.beta2.powf(t)).sqrt().recip(),
                c.epsilon,
                decay,
                if half { c.beta2.sqrt() } else { 0. },
                if half { (1. - c.beta2).sqrt() } else { 0. },
            ]
            .map(|v| (v as f32).to_bits());
            self.step = step;
        }
        &self.words
    }
}

pub(crate) enum Update16<'a> {
    Sgd(f32, bool),
    Adam {
        configs: &'a [AdamConfig],
        coefficients: &'a mut [GroupStep],
        groups: &'a [Option<usize>],
        counts: &'a mut [u64],
        moments: &'a mut [Option<History>],
    },
}

impl Update16<'_> {
    pub(crate) fn candidate(
        &mut self,
        index: usize,
        w: &GpuTensor16,
        grad: &GpuTensor16,
        scale: f32,
        loss: &GpuTensor,
        flag: &GpuTensor,
    ) -> Result<GpuTensor16> {
        let (c, coeff, history) = match self {
            Self::Sgd(lr, half) => return w.sgd_candidate(grad, *lr, *half, scale, loss, flag),
            Self::Adam {
                configs,
                coefficients,
                groups,
                counts,
                moments,
            } => {
                let slot = groups[index]
                    .ok_or_else(|| invalid("frozen Adam parameter received a gradient"))?;
                counts[index] = counts[index]
                    .checked_add(1)
                    .ok_or_else(|| invalid("packed Adam parameter step overflow"))?;
                let config = &configs[slot];
                let history = moments[index]
                    .as_mut()
                    .ok_or_else(|| invalid("frozen Adam parameter received a gradient"))?;
                let coeff = coefficients[slot].for_step(
                    config,
                    counts[index],
                    history.dtype() == DType::F16,
                );
                (config, coeff, history)
            }
        };
        grad.check(&w.gpu, w.dtype)?;
        if w.shape() != grad.shape() {
            return Err(invalid("packed Adam gradient shape mismatch"));
        }
        let out = GpuTensor16::allocate(&w.gpu, w.shape(), w.dtype)?;
        let lanes = 2 + usize::from(c.amsgrad);
        let next = History::new(&w.gpu, &[w.numel(), lanes], history.dtype())?;
        let mut cfg = w.config(u32::from(c.decoupled_weight_decay), c.learning_rate as f32);
        cfg[5] = lanes as u32;
        cfg[6] = match history.dtype() {
            DType::F16 => 2,
            DType::BF16 => 1,
            _ => 0,
        };
        cfg[7] = scale.to_bits();
        cfg[8..18].copy_from_slice(coeff);
        w.encode(
            9,
            &cfg,
            &[
                &w.buffer,
                &out.buffer,
                &grad.buffer,
                &loss.buffer,
                &flag.buffer,
                history.buffer(),
                next.buffer(),
            ],
            grid_128(w.numel().div_ceil(2)),
        )?;
        *history = next;
        Ok(out)
    }
}
