//! Homogeneous grouped optimization for resident F32 and F64 device tensors.
use super::*;
use crate::cable::CableTensor;
use xiyiml::{
    optim::{OptimizerKind, ParameterGroupState},
    scheduler::{ScheduleRates, ScheduleTarget, SchedulerState},
};

mod config;
mod grouped64;
mod snapshot;
pub use config::GpuOptimizerConfig;

/// Device-resident optimizer. Group indices refer to the original parameter
/// list, so gradients always stay in model order. Frozen slots receive None.
///
/// ```no_run
/// # use xiyiml_gpu::{GpuOptimizer, GpuTensor64};
/// # use xiyiml::{optim::RmspropConfig, scheduler::LrScheduler};
/// # fn train(weights:&[GpuTensor64],grads:&[Option<GpuTensor64>])->xiyiml::Result<()> {
/// let mut opt=GpuOptimizer::new(weights, RmspropConfig::default())?;
/// let mut schedule=LrScheduler::step_lr(&opt, 20, 0.5)?;
/// opt.step_checked(grads)?;
/// schedule.advance(&mut opt,None)?;
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct GpuOptimizer<T = GpuTensor> {
    pub(super) parameters: Vec<T>,
    spike_readers: Option<crate::cable::SpikeReaders>,
    groups: Vec<Option<usize>>,
    pub(super) configs: Vec<GpuOptimizerConfig>,
    pub(super) history: Vec<Option<T>>,
    pub(super) steps: u64,
    pub(super) parameter_steps: Vec<u64>,
    names: Vec<String>,
}

enum Validation<'a, T> {
    Unchecked,
    Checked,
    AfterUnscale(CommandEncoder, GpuTensor),
    Graph64 { extra: Vec<&'a T>, loss: &'a T },
}

enum Commit {
    Applied(Option<f64>),
    NonFinite,
}

impl<T: CableTensor> GpuOptimizer<T> {
    /// Use a single group with the given optimizer configuration.
    pub fn new(parameters: &[T], config: impl Into<GpuOptimizerConfig>) -> Result<Self> {
        let config = config.into();
        Self::bind(
            parameters,
            config,
            &[ParameterGroupState {
                parameter_indices: (0..parameters.len()).collect(),
                learning_rate: config.rate,
                weight_decay: config.decay,
            }],
            &vec![true; parameters.len()],
        )
    }
    /// Partition all parameters into nonempty disjoint groups. Group rates and
    /// decay override the defaults in the optimizer configuration.
    pub fn with_groups(
        parameters: &[T],
        groups: &[ParameterGroupState],
        config: impl Into<GpuOptimizerConfig>,
    ) -> Result<Self> {
        Self::bind(
            parameters,
            config.into(),
            groups,
            &vec![true; parameters.len()],
        )
    }
    fn bind(
        parameters: &[T],
        config: GpuOptimizerConfig,
        settings: &[ParameterGroupState],
        trainable: &[bool],
    ) -> Result<Self> {
        if parameters.is_empty() || settings.is_empty() || parameters.len() != trainable.len() {
            return Err(invalid(
                "expected device parameters and nonempty optimizer groups",
            ));
        }
        let mut groups = vec![None; parameters.len()];
        let mut configs = Vec::with_capacity(settings.len());
        for (idx, group) in settings.iter().enumerate() {
            if group.parameter_indices.is_empty() {
                return Err(invalid("empty GPU optimizer group"));
            }
            for &i in &group.parameter_indices {
                if i >= parameters.len() || !trainable[i] || groups[i].replace(idx).is_some() {
                    return Err(invalid(
                        "unknown, frozen or duplicate parameter in GPU optimizer group",
                    ));
                }
            }
            let cfg = GpuOptimizerConfig {
                rate: group.learning_rate,
                decay: group.weight_decay,
                ..config
            };
            cfg.validate::<T>()?;
            configs.push(cfg);
        }
        if groups
            .iter()
            .zip(trainable)
            .any(|(group, active)| group.is_some() != *active)
        {
            return Err(invalid(
                "GPU optimizer groups must cover every trainable parameter",
            ));
        }
        let mut buffers = Vec::with_capacity(parameters.len());
        for p in parameters {
            p.check(parameters[0].gpu())?;
            if p.token_info().is_some() || !p.buffer().usage().contains(Usage::COPY_DST) {
                return Err(invalid("GPU optimizer expects writable floating tensors"));
            }
            buffers.push(p.buffer());
        }
        buffers.sort_unstable();
        if buffers.windows(2).any(|b| b[0] == b[1]) {
            return Err(invalid("GPU optimizer parameters cannot share storage"));
        }
        Ok(Self {
            parameters: parameters.to_vec(),
            spike_readers: None,
            configs,
            groups,
            history: vec![None; parameters.len()],
            steps: 0,
            parameter_steps: vec![0; parameters.len()],
            names: vec![],
        })
    }
    fn bind_named<'a>(
        source: &dyn xiyiml::nn::Module,
        parameters: impl Iterator<Item = &'a Tensor> + Clone,
        weights: &[T],
        groups: Vec<xiyiml::optim::ParameterGroup>,
        config: GpuOptimizerConfig,
    ) -> Result<Self> {
        let trainable = parameters
            .clone()
            .map(Tensor::requires_grad)
            .collect::<Vec<_>>();
        let indices = parameters
            .enumerate()
            .map(|(i, p)| (p.id(), i))
            .collect::<std::collections::HashMap<_, _>>();
        let mut slots = Vec::with_capacity(groups.len());
        for group in groups {
            let parameter_indices = group
                .parameters
                .iter()
                .map(|p| {
                    indices
                        .get(&p.id())
                        .copied()
                        .ok_or_else(|| invalid("parameter is not part of this GPU model"))
                })
                .collect::<Result<Vec<_>>>()?;
            slots.push(ParameterGroupState {
                parameter_indices,
                learning_rate: group.learning_rate,
                weight_decay: group.weight_decay,
            });
        }
        let mut optimizer = Self::bind(weights, config, &slots, &trainable)?;
        let mut names = vec![String::new(); weights.len()];
        for (name, p) in source.named_parameters() {
            if let Some(&i) = indices.get(&p.id()) {
                names[i] = name;
            }
        }
        optimizer.names = names;
        Ok(optimizer)
    }

    pub fn kind(&self) -> OptimizerKind {
        self.configs[0].kind
    }
    pub fn steps(&self) -> u64 {
        self.steps
    }
    /// One counter per parameter. A missing gradient does not advance this counter.
    pub fn parameter_steps(&self) -> &[u64] {
        &self.parameter_steps
    }
    pub fn parameter_groups(&self) -> Vec<ParameterGroupState> {
        let mut groups: Vec<_> = self
            .configs
            .iter()
            .map(|c| ParameterGroupState {
                parameter_indices: Vec::new(),
                learning_rate: c.rate,
                weight_decay: c.decay,
            })
            .collect();
        for (i, g) in self.groups.iter().enumerate() {
            if let Some(group) = g {
                groups[*group].parameter_indices.push(i);
            }
        }
        groups
    }
    pub fn set_group_learning_rate(&mut self, group: usize, lr: f64) -> Result<()> {
        let old = self
            .configs
            .get_mut(group)
            .ok_or_else(|| invalid("unknown GPU optimizer group"))?;
        let new = GpuOptimizerConfig { rate: lr, ..*old };
        new.validate::<T>()?;
        *old = new;
        Ok(())
    }
    /// Submit one asynchronous update. Parameters, gradients and history stay
    /// resident. A missing gradient skips the entire slot including its decay.
    pub fn step(&mut self, gradients: &[Option<T>]) -> Result<()> {
        self.update(gradients, Validation::Unchecked).map(|_| ())
    }
    /// Read one status flag before committing. Nonfinite candidates leave all
    /// parameter groups, their history, and every step counter unchanged.
    pub fn step_checked(&mut self, gradients: &[Option<T>]) -> Result<()> {
        if matches!(
            self.update(gradients, Validation::Checked)?,
            Commit::Applied(_)
        ) {
            Ok(())
        } else {
            Err(invalid("nonfinite GPU optimizer update"))
        }
    }
    fn update(&mut self, gradients: &[Option<T>], validation: Validation<'_, T>) -> Result<Commit> {
        let gpu = self.parameters[0].gpu();
        if gradients.len() != self.parameters.len() || gradients.iter().all(Option::is_none) {
            return Err(invalid(
                "expected nonempty gradients matching GPU optimizer parameters",
            ));
        }
        for (i, (p, grad)) in self.parameters.iter().zip(gradients).enumerate() {
            if let Some(g) = grad {
                g.check(gpu)?;
                if self.groups[i].is_none() || g.token_info().is_some() || p.shape() != g.shape() {
                    return Err(invalid("incompatible GPU optimizer gradient"));
                }
            }
        }
        let step = self
            .steps
            .checked_add(1)
            .filter(|&v| i64::try_from(v).is_ok())
            .ok_or_else(|| invalid("GPU optimizer step overflow"))?;
        let cache = &gpu.0.optimizer[usize::from(T::DOUBLE)];
        let kernel = match cache.get() {
            Some(k) => k,
            None => {
                let prefix = if T::DOUBLE {
                    "enable wgpu_f64; alias Real = f64;"
                } else {
                    "alias Real = f32;"
                };
                gpu.cached_program(
                    cache,
                    ["optimizer_step"],
                    &[],
                    &format!("{prefix}\n{}", include_str!("optimizer/step.wgsl")),
                )?
            }
        };
        // Scan the stored candidates in a distinct pass, so a backend's
        // floating-point optimizations cannot fold away intermediate checks.
        let (prepared, failed, objective) = match validation {
            Validation::Unchecked => (None, None, None),
            Validation::Checked => (None, Some(gpu.allocate(&[])?), None),
            Validation::AfterUnscale(enc, flag) => (Some(enc), Some(flag), None),
            Validation::Graph64 { extra, loss } => {
                (None, Some(gpu.allocate(&[])?), Some((extra, loss)))
            }
        };
        let check = if let Some(failed) = failed {
            let source = if T::DOUBLE {
                concat!(
                    include_str!("../hh_real64.wgsl"),
                    "\n",
                    include_str!("../cable_finite.wgsl")
                )
            } else {
                concat!(
                    include_str!("../hh_real.wgsl"),
                    "\n",
                    include_str!("../cable_finite.wgsl")
                )
            };
            let program = gpu.cached_program(
                &gpu.0.cable_finite[usize::from(T::DOUBLE)],
                ["check_values"],
                &[],
                source,
            )?;
            Some((failed, &program[0]))
        } else {
            None
        };
        let mut history = self.history.clone();
        let mut staged = Vec::new();
        let unscaled = prepared.is_some();
        let scan_value = |enc: &mut CommandEncoder, t: &T| {
            let Some((failed, scan)) = &check else {
                return Ok(());
            };
            let len = t.numel() as u32;
            let groups = len.div_ceil(64);
            gpu.dispatch(
                enc,
                scan,
                &[len],
                &[t.buffer(), &failed.buffer],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        };
        let mut record = |enc: &mut CommandEncoder| {
            if !unscaled && let Some((failed, _)) = &check {
                enc.clear_buffer(&failed.buffer);
            }
            for (i, slot) in gradients.iter().enumerate() {
                let Some(g) = slot else { continue };
                let p = &self.parameters[i];
                let output = T::allocate(gpu, p.shape())?;
                let group = self.groups[i].expect("checked trainable slot");
                let c = self.configs[group];
                let next = T::allocate(gpu, &[c.rows(), p.numel()])?;
                let cfg = c.uniform::<T>(
                    p.numel(),
                    self.parameter_steps[i] + 1,
                    self.history[i].is_none(),
                );
                let prev = self.history[i].as_ref().unwrap_or(g);
                gpu.dispatch(
                    enc,
                    &kernel[0],
                    &cfg,
                    &[
                        p.buffer(),
                        g.buffer(),
                        prev.buffer(),
                        output.buffer(),
                        next.buffer(),
                    ],
                    grid_128(p.numel()),
                )?;
                if check.is_some() {
                    // AMP already inspected each gradient as it was unscaled.
                    for t in [p, &output, &next]
                        .into_iter()
                        .chain((!unscaled).then_some(g))
                    {
                        scan_value(enc, t)?;
                    }
                }
                if c.kind != OptimizerKind::Sgd || c.first != 0. {
                    history[i] = Some(next);
                }
                staged.push((output, p));
            }
            Ok(())
        };
        let mut encoder = if let Some(mut existing) = prepared {
            record(&mut existing)?;
            existing
        } else {
            gpu.capture(|| gpu.record(record))?.0
        };
        let mut value = None;
        if let Some((failed, _)) = &check {
            if let Some((extra, loss)) = objective {
                for t in extra {
                    scan_value(&mut encoder, t)?;
                }
                // Only the F64 graph binding requests an objective. Keep the
                // objective and the candidate status in a single readback.
                let (valid, scalar) = gpu.finish_readback(
                    encoder,
                    12,
                    |enc, dst| {
                        enc.copy_buffer_to_buffer(&failed.buffer, 0, dst, 0, 4);
                        enc.copy_buffer_to_buffer(loss.buffer(), 0, dst, 4, 8);
                    },
                    |bytes| {
                        Ok((
                            bytes[..4] == [0; 4],
                            bytemuck::pod_read_unaligned::<f64>(&bytes[4..]),
                        ))
                    },
                )?;
                if !valid || !scalar.is_finite() {
                    return Ok(Commit::NonFinite);
                }
                value = Some(scalar);
            } else if !gpu.finite_flag(encoder, failed)? {
                return Ok(Commit::NonFinite);
            }
            encoder = CommandEncoder::new(gpu);
        }
        for (value, target) in &staged {
            encoder.copy_buffer_to_buffer(
                value.buffer(),
                0,
                target.buffer(),
                0,
                value.buffer().size(),
            );
        }
        self.submit_update(gpu, encoder)?;
        self.history = history;
        for (count, g) in self.parameter_steps.iter_mut().zip(gradients) {
            *count += u64::from(g.is_some());
        }
        self.steps = step;
        Ok(Commit::Applied(value))
    }

    fn submit_update(&self, gpu: &Gpu, encoder: CommandEncoder) -> Result<()> {
        match &self.spike_readers {
            Some(guard) => guard.commit(|| {
                gpu.submit(encoder);
            }),
            None => {
                gpu.submit(encoder);
                Ok(())
            }
        }
    }

    fn scheduled(
        &self,
        rates: &[f64],
        momentums: Option<&[f64]>,
    ) -> Result<Vec<GpuOptimizerConfig>> {
        if rates.len() != self.configs.len()
            || momentums
                .is_some_and(|m| m.len() != rates.len() || !self.configs[0].allows_momentum())
        {
            return Err(invalid(
                "optimizer and schedule groups or momentum support differ",
            ));
        }
        let mut configs = self.configs.clone();
        for (i, c) in configs.iter_mut().enumerate() {
            c.rate = rates[i];
            if let Some(m) = momentums {
                c.first = m[i];
            }
            c.validate::<T>()?;
        }
        Ok(configs)
    }
}

use xiyiml::scheduler::ScheduleMomentum;

impl<T> ScheduleRates for GpuOptimizer<T> {
    fn schedule_rates(&self) -> Vec<f64> {
        self.configs.iter().map(|c| c.rate).collect()
    }
}
impl<T: CableTensor> ScheduleMomentum for GpuOptimizer<T> {
    fn validate_momentum_schedule(&self, state: &SchedulerState) -> Result<()> {
        if let Some((low, high)) = state.momentum_bounds()? {
            self.scheduled(&state.current_lrs, Some(low))?;
            self.scheduled(&state.current_lrs, Some(high))?;
        }
        Ok(())
    }
}
impl<T: CableTensor> ScheduleTarget for GpuOptimizer<T> {
    fn apply_schedule_state(&mut self, state: &SchedulerState) -> Result<()> {
        self.validate_momentum_schedule(state)?;
        self.configs = self.scheduled(&state.current_lrs, state.momentums()?.as_deref())?;
        Ok(())
    }
}

impl GpuOptimizer {
    pub(super) fn step_after_unscale(
        &mut self,
        gradients: &[Option<GpuTensor>],
        encoder: CommandEncoder,
        failed: GpuTensor,
    ) -> Result<bool> {
        Ok(matches!(
            self.update(gradients, Validation::AfterUnscale(encoder, failed))?,
            Commit::Applied(_)
        ))
    }
}

impl Accelerated<'_> {
    /// Bind all trainable parameters, preserving the slot order of graph gradients.
    pub fn optimizer(&self, config: impl Into<GpuOptimizerConfig>) -> Result<GpuOptimizer> {
        let config = config.into();
        self.optimizer_by_name(&[(config.rate, config.decay)], |_, _| 0, config)
    }

    /// Assign trainable parameters by registration name. The selector returns
    /// an index into (learning rate, weight decay) pairs. Tied names must agree.
    pub fn optimizer_by_name(
        &self,
        settings: &[(f64, f64)],
        select: impl FnMut(&str, &Tensor) -> usize,
        config: impl Into<GpuOptimizerConfig>,
    ) -> Result<GpuOptimizer> {
        let groups = xiyiml::optim::ParameterGroup::by_name(self.source, settings, select)?;
        self.with_routing(|_, ops, params| {
            training::first_trainable(ops, params)?;
            let weights = ops
                .iter()
                .flat_map(Kernel::parameters)
                .cloned()
                .collect::<Vec<_>>();
            GpuOptimizer::bind_named(
                self.source,
                params.iter().flatten(),
                &weights,
                groups,
                config.into(),
            )
        })
    }

    pub(super) fn check_optimizer(&self, opt: &GpuOptimizer) -> Result<()> {
        self.with_routing(|_, ops, params| {
            training::first_trainable(ops, params)?;
            if ops
                .iter()
                .flat_map(Kernel::parameters)
                .map(CableTensor::buffer)
                .ne(opt.parameters.iter().map(CableTensor::buffer))
                || params
                    .iter()
                    .flatten()
                    .map(Tensor::requires_grad)
                    .ne(opt.groups.iter().map(Option::is_some))
            {
                return Err(invalid(
                    "GPU optimizer is bound to a different model or trainability layout",
                ));
            }
            Ok(())
        })
    }
    /// Use resident gradients previously returned by `vjp`.
    pub fn apply_optimizer_gradients(
        &mut self,
        optimizer: &mut GpuOptimizer,
        gradients: &[Option<GpuTensor>],
    ) -> Result<()> {
        self.check_optimizer(optimizer)?;
        optimizer.step(gradients)
    }

    /// Take one step from a single scalar objective on the device.
    pub fn optimize_objective(
        &mut self,
        optimizer: &mut GpuOptimizer,
        inputs: &[&GpuTensor],
    ) -> Result<GpuTensor> {
        self.optimize_with_loss(optimizer, inputs, Self::scalar_objective)
    }
    /// Differentiate the same forward pass consumed by the loss callback,
    /// then update all active groups without host transfers.
    pub fn optimize_with_loss(
        &mut self,
        optimizer: &mut GpuOptimizer,
        inputs: &[&GpuTensor],
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<GpuTensor> {
        self.check_optimizer(optimizer)?;
        let (value, grads) = self.capture_gradients(inputs, None, false, |outputs| {
            let (value, seeds) = loss(outputs)?;
            self.gpu.check(&value)?;
            if value.numel() != 1 || value.tokens.is_some() {
                return Err(invalid("loss must be a floating scalar"));
            }
            Ok((value, seeds))
        })?;
        optimizer.step(&grads.parameters)?;
        Ok(value)
    }
}
