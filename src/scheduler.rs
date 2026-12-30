//! Independent, serializable learning-rate schedules for optimizer parameter groups.
use crate::{Error, Result, optim::Optimizer};
mod extended;
mod momentum;
pub use extended::{AnnealStrategy, CyclicConfig, CyclicMode, OneCycleConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulerKind {
    Step,
    Cosine,
    Warmup,
    Plateau,
    Exponential,
    MultiStep,
    Linear,
    Polynomial,
    Constant,
    CosineWarmRestarts,
    OneCycle,
    Cyclic,
    Sequential,
    Chained,
    OneCycleMomentum,
    CyclicMomentum,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerState {
    pub kind: SchedulerKind,
    pub steps: u64,
    pub best: Option<f64>,
    pub bad_epochs: u64,
    pub base_lrs: Vec<f64>,
    pub current_lrs: Vec<f64>,
    pub config: Vec<f64>,
}
impl SchedulerState {
    pub fn validate(&self) -> Result<()> {
        validate(self)
    }
    /// The lower and upper bounds used by a momentum schedule.
    pub fn momentum_bounds(&self) -> Result<Option<(&[f64], &[f64])>> {
        self.validate()?;
        Ok(momentum::bounds(self))
    }
    pub fn momentums(&self) -> Result<Option<Vec<f64>>> {
        momentum::values(self)
    }
}
pub trait Scheduler: std::fmt::Debug {
    /// Advance one scheduling interval and return every parameter group's rate.
    fn step(&mut self, metric: Option<f64>) -> Result<Vec<f64>>;
    fn state_dict(&self) -> SchedulerState;
    fn load_state_dict(&mut self, state: &SchedulerState) -> Result<()>;
}

#[derive(Clone, Debug)]
pub struct LrScheduler {
    state: SchedulerState,
}
/// Initial rates for schedules that only depend on the parameter groups.
/// Device optimizers need not expose mutable host parameters.
pub trait ScheduleRates {
    fn schedule_rates(&self) -> Vec<f64>;
}
/// Targets that support coupled learning rate and momentum (or beta1) curves.
pub trait ScheduleMomentum: ScheduleRates {
    /// Verify both momentum bounds, including constraints such as Nesterov.
    fn validate_momentum_schedule(&self, state: &SchedulerState) -> Result<()>;
}
impl<O: Optimizer> ScheduleMomentum for O {
    fn validate_momentum_schedule(&self, state: &SchedulerState) -> Result<()> {
        validate_for_optimizer(self, state)
    }
}
/// Optimizers that can validate and atomically apply a scheduler interval.
pub trait ScheduleTarget {
    fn apply_schedule_state(&mut self, state: &SchedulerState) -> Result<()>;
}
impl<O: Optimizer + ?Sized> ScheduleTarget for O {
    fn apply_schedule_state(&mut self, state: &SchedulerState) -> Result<()> {
        apply_state(self, state)
    }
}
impl<O: Optimizer> ScheduleRates for O {
    fn schedule_rates(&self) -> Vec<f64> {
        self.parameter_groups()
            .iter()
            .map(|g| g.learning_rate)
            .collect()
    }
}
impl ScheduleRates for [f64; 1] {
    fn schedule_rates(&self) -> Vec<f64> {
        self.to_vec()
    }
}
impl LrScheduler {
    /// Reconstruct a schedule without replaying prior steps.
    pub fn from_state(state: SchedulerState) -> Result<Self> {
        state.validate()?;
        Ok(Self { state })
    }
}
impl LrScheduler {
    fn new(optimizer: &impl ScheduleRates, kind: SchedulerKind, config: Vec<f64>) -> Result<Self> {
        let base_lrs = optimizer.schedule_rates();
        let state = SchedulerState {
            kind,
            steps: 0,
            best: None,
            bad_epochs: 0,
            current_lrs: base_lrs.clone(),
            base_lrs,
            config,
        };
        validate(&state)?;
        Ok(Self { state })
    }
    pub fn step_lr(optimizer: &impl ScheduleRates, step_size: usize, gamma: f64) -> Result<Self> {
        Self::new(
            optimizer,
            SchedulerKind::Step,
            vec![step_size as f64, gamma],
        )
    }
    pub fn exponential(optimizer: &impl ScheduleRates, gamma: f64) -> Result<Self> {
        Self::new(optimizer, SchedulerKind::Exponential, vec![gamma])
    }
    pub fn cosine(optimizer: &impl ScheduleRates, t_max: usize, eta_min: f64) -> Result<Self> {
        Self::new(
            optimizer,
            SchedulerKind::Cosine,
            vec![t_max as f64, eta_min],
        )
    }
    /// Linear warmup. Apply the initial rates with `apply` before the first update.
    pub fn warmup(optimizer: &impl ScheduleRates, steps: usize, start_factor: f64) -> Result<Self> {
        let mut out = Self::new(
            optimizer,
            SchedulerKind::Warmup,
            vec![steps as f64, start_factor],
        )?;
        for (lr, base) in out.state.current_lrs.iter_mut().zip(&out.state.base_lrs) {
            *lr = base * start_factor;
        }
        Ok(out)
    }
    pub fn plateau(
        optimizer: &impl ScheduleRates,
        factor: f64,
        patience: usize,
        threshold: f64,
        min_lr: f64,
    ) -> Result<Self> {
        Self::new(
            optimizer,
            SchedulerKind::Plateau,
            vec![factor, patience as f64, threshold, min_lr],
        )
    }
    pub fn multistep(
        optimizer: &impl ScheduleRates,
        milestones: &[usize],
        gamma: f64,
    ) -> Result<Self> {
        let mut config = vec![gamma];
        config.extend(milestones.iter().map(|&s| s as f64));
        Self::new(optimizer, SchedulerKind::MultiStep, config)
    }
    pub fn apply(&self, optimizer: &mut (impl ScheduleTarget + ?Sized)) -> Result<()> {
        optimizer.apply_schedule_state(&self.state)
    }
    pub fn advance(
        &mut self,
        optimizer: &mut (impl ScheduleTarget + ?Sized),
        metric: Option<f64>,
    ) -> Result<()> {
        let mut candidate = self.clone();
        candidate.step(metric)?;
        optimizer.apply_schedule_state(&candidate.state)?;
        self.state = candidate.state;
        Ok(())
    }
}
pub fn apply_rates(optimizer: &mut (impl Optimizer + ?Sized), rates: &[f64]) -> Result<()> {
    if optimizer.parameter_groups().len() != rates.len()
        || rates.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(Error::InvalidArgument(
            "scheduler rates do not match optimizer groups".into(),
        ));
    }
    optimizer.apply_group_hyperparameters(rates, None)
}
pub fn validate_for_optimizer(
    optimizer: &(impl Optimizer + ?Sized),
    state: &SchedulerState,
) -> Result<()> {
    state.validate()?;
    optimizer.validate_group_hyperparameters(&state.current_lrs, state.momentums()?.as_deref())?;
    if let Some((low, high)) = momentum::bounds(state) {
        optimizer.validate_group_hyperparameters(&state.current_lrs, Some(low))?;
        optimizer.validate_group_hyperparameters(&state.current_lrs, Some(high))?;
    }
    Ok(())
}
pub fn apply_state(
    optimizer: &mut (impl Optimizer + ?Sized),
    state: &SchedulerState,
) -> Result<()> {
    validate_for_optimizer(optimizer, state)?;
    optimizer.apply_group_hyperparameters(&state.current_lrs, state.momentums()?.as_deref())
}
pub(crate) fn validate_checkpoint_momentums(
    state: &SchedulerState,
    optimizer: &crate::optim::OptimizerState,
) -> Result<()> {
    if let Some(expected) = state.momentums()? {
        if crate::optim::state_momentums(optimizer)?.as_ref() != Some(&expected) {
            return Err(Error::InvalidArgument(
                "checkpoint scheduler momentum/beta1 does not match optimizer groups".into(),
            ));
        }
        if optimizer.kind == crate::optim::OptimizerKind::Sgd
            && optimizer.config.get(3) == Some(&1.0)
            && momentum::bounds(state).is_some_and(|(lo, _)| lo.contains(&0.0))
        {
            return Err(Error::InvalidArgument(
                "Nesterov schedule requires positive momentum bounds".into(),
            ));
        }
    }
    Ok(())
}
impl Scheduler for LrScheduler {
    fn state_dict(&self) -> SchedulerState {
        self.state.clone()
    }
    fn load_state_dict(&mut self, s: &SchedulerState) -> Result<()> {
        validate(s)?;
        if s.kind != self.state.kind || s.base_lrs.len() != self.state.base_lrs.len() {
            return Err(Error::InvalidArgument(
                "incompatible scheduler state".into(),
            ));
        }
        self.state = s.clone();
        Ok(())
    }
    fn step(&mut self, metric: Option<f64>) -> Result<Vec<f64>> {
        let mut s = self.state.clone();
        s.steps = s
            .steps
            .checked_add(1)
            .ok_or_else(|| Error::InvalidArgument("scheduler counter overflow".into()))?;
        let c = &s.config;
        match s.kind {
            SchedulerKind::Step => {
                let factor = c[1].powf((s.steps / (c[0] as u64)) as f64);
                for (lr, base) in s.current_lrs.iter_mut().zip(&s.base_lrs) {
                    *lr = base * factor;
                }
            }
            SchedulerKind::Exponential => {
                for (lr, base) in s.current_lrs.iter_mut().zip(&s.base_lrs) {
                    *lr = base * c[0].powf(s.steps as f64);
                }
            }
            SchedulerKind::MultiStep => {
                let n = c[1..].iter().filter(|&&m| m <= s.steps as f64).count() as f64;
                for (lr, base) in s.current_lrs.iter_mut().zip(&s.base_lrs) {
                    *lr = base * c[0].powf(n);
                }
            }
            SchedulerKind::Cosine => {
                let cosine = (std::f64::consts::PI * s.steps as f64 / c[0]).cos();
                for (lr, base) in s.current_lrs.iter_mut().zip(&s.base_lrs) {
                    *lr = c[1] + (base - c[1]) * (1.0 + cosine) * 0.5;
                }
            }
            SchedulerKind::Warmup => {
                let t = (s.steps as f64 / c[0]).min(1.0);
                for (lr, base) in s.current_lrs.iter_mut().zip(&s.base_lrs) {
                    *lr = base * (c[1] + (1.0 - c[1]) * t);
                }
            }
            SchedulerKind::Plateau => {
                let metric = metric.filter(|v| v.is_finite()).ok_or_else(|| {
                    Error::InvalidArgument("plateau scheduler requires a finite metric".into())
                })?;
                if s.best.is_none_or(|best| metric < best - c[2]) {
                    s.best = Some(metric);
                    s.bad_epochs = 0;
                } else {
                    s.bad_epochs = s.bad_epochs.checked_add(1).ok_or_else(|| {
                        Error::InvalidArgument("scheduler patience overflow".into())
                    })?;
                }
                if s.bad_epochs > c[1] as u64 {
                    for lr in &mut s.current_lrs {
                        *lr = lr.min((*lr * c[0]).max(c[3]));
                    }
                    s.bad_epochs = 0;
                }
            }
            _ => extended::step_extended(&mut s)?,
        }
        validate(&s)?;
        let rates = s.current_lrs.clone();
        self.state = s;
        Ok(rates)
    }
}
fn validate(s: &SchedulerState) -> Result<()> {
    let bad = || Error::InvalidArgument("invalid scheduler state or configuration".into());
    if s.base_lrs.is_empty()
        || s.base_lrs.len() != s.current_lrs.len()
        || s.base_lrs
            .iter()
            .chain(&s.current_lrs)
            .any(|v| !v.is_finite() || *v < 0.0)
        || s.config.iter().any(|v| !v.is_finite())
        || s.best.is_some_and(|v| !v.is_finite())
    {
        return Err(bad());
    }
    let c = &s.config;
    let positive_integer = |v: f64| v >= 1.0 && v.fract() == 0.0 && v < (u64::MAX as f64);
    let valid = match s.kind {
        SchedulerKind::Step => c.len() == 2 && positive_integer(c[0]) && c[1] >= 0.0,
        SchedulerKind::Exponential => c.len() == 1 && c[0] >= 0.0,
        SchedulerKind::Cosine => c.len() == 2 && positive_integer(c[0]) && c[1] >= 0.0,
        SchedulerKind::Warmup => {
            c.len() == 2 && positive_integer(c[0]) && (0.0..=1.0).contains(&c[1])
        }
        SchedulerKind::Plateau => {
            c.len() == 4
                && c[0] > 0.0
                && c[0] < 1.0
                && c[1] >= 0.0
                && c[1].fract() == 0.0
                && c[2] >= 0.0
                && c[3] >= 0.0
        }
        SchedulerKind::MultiStep => {
            !c.is_empty()
                && c[0] >= 0.0
                && c[1..].iter().all(|&m| positive_integer(m))
                && c[1..].windows(2).all(|w| w[0] <= w[1])
        }
        _ => extended::validate_extended(s).is_ok(),
    };
    if !valid {
        return Err(bad());
    }
    Ok(())
}
