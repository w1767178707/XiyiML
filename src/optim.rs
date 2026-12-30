//! CPU optimizers, parameter groups and portable optimizer state.
use crate::{DType, Error, Result, Tensor, tensor::ContiguousUpdate};
use std::collections::HashSet;
mod adam_step;
pub mod functional;
mod hooks;
mod momentum_step;
pub use hooks::{HookedOptimizer, StepHookHandle};
mod gradients;
pub use gradients::{
    GradientStats, clip_grad_norm, clip_grad_value, clip_grads_with_norm, get_total_norm,
    gradient_stats, gradients_are_finite, total_grad_norm,
};
mod lbfgs;
pub use lbfgs::{Lbfgs, LbfgsConfig, LbfgsState};
mod matrix;
pub use matrix::{Adafactor, AdafactorConfig, Muon, MuonConfig, MuonLrAdjustment};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerKind {
    Sgd,
    Adam,
    Rmsprop,
    Adagrad,
    Adadelta,
    Adamax,
    RAdam,
    NAdam,
    /// Row-sparse Adam; implemented by `sparse::SparseAdam`, never this dense engine.
    SparseAdam,
    Rprop,
    Asgd,
    Muon,
    Adafactor,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterGroupState {
    pub parameter_indices: Vec<usize>,
    pub learning_rate: f64,
    pub weight_decay: f64,
}
#[derive(Clone, Debug)]
pub struct ParameterGroup {
    pub parameters: Vec<Tensor>,
    pub learning_rate: f64,
    pub weight_decay: f64,
}
impl ParameterGroup {
    /// Partition trainable leaves by registration name. The selector returns an
    /// index into `settings` (learning rate, weight decay). Tied names must select
    /// the same group. Frozen parameters are skipped, and all declared groups
    /// must receive at least one trainable leaf.
    pub fn by_name(
        model: &(impl crate::nn::Module + ?Sized),
        settings: &[(f64, f64)],
        mut select: impl FnMut(&str, &Tensor) -> usize,
    ) -> Result<Vec<Self>> {
        model.validate_initialized()?;
        if settings.is_empty() {
            return Err(invalid("expected at least one parameter group"));
        }
        let mut groups = vec![Vec::new(); settings.len()];
        let mut assigned = std::collections::HashMap::new();
        for (name, p) in model
            .named_parameters()
            .into_iter()
            .filter(|(_, p)| p.requires_grad())
        {
            let index = select(&name, &p);
            let group = groups
                .get_mut(index)
                .ok_or_else(|| invalid(format!("unknown group {index} for {name:?}")))?;
            match assigned.insert(p.id(), index) {
                None => group.push(p),
                Some(prev) if prev != index => {
                    return Err(invalid(format!(
                        "tied parameter {name:?} assigned to different groups"
                    )));
                }
                _ => {}
            }
        }
        groups
            .into_iter()
            .zip(settings)
            .enumerate()
            .map(|(i, (parameters, &(lr, decay)))| {
                if parameters.is_empty() {
                    return Err(invalid(format!("empty parameter group {i}")));
                }
                Self::new(parameters, lr, decay)
            })
            .collect()
    }
    pub fn new(parameters: Vec<Tensor>, learning_rate: f64, weight_decay: f64) -> Result<Self> {
        nonnegative(learning_rate, "learning rate")?;
        nonnegative(weight_decay, "weight decay")?;
        Ok(Self {
            parameters: prepare(parameters)?,
            learning_rate,
            weight_decay,
        })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerState {
    pub kind: OptimizerKind,
    pub step: u64,
    pub parameter_steps: Vec<u64>,
    pub learning_rate: f64,
    pub config: Vec<f64>,
    pub parameter_shapes: Vec<Vec<usize>>,
    pub first_moments: Vec<Vec<f64>>,
    pub second_moments: Vec<Vec<f64>>,
    pub extra_moments: Vec<Vec<f64>>,
    pub param_groups: Vec<ParameterGroupState>,
}
pub trait Optimizer: std::fmt::Debug {
    /// Attach removable pre/post-step callbacks. Registration order is execution order.
    fn with_step_hooks(self) -> HookedOptimizer<Self>
    where
        Self: Sized,
    {
        HookedOptimizer::new(self)
    }
    fn parameters(&self) -> &[Tensor];
    fn step(&mut self) -> Result<()>;
    /// A supported optimizer may expose staged, validated weights to a read-only
    /// probe. Errors discard the update. None means nothing was executed.
    #[doc(hidden)]
    fn try_step_with_probe(
        &mut self,
        _probe: &mut dyn FnMut(&[Tensor]) -> Result<()>,
    ) -> Option<Result<()>> {
        None
    }
    fn learning_rate(&self) -> f64;
    fn set_learning_rate(&mut self, learning_rate: f64) -> Result<()>;
    fn state_dict(&self) -> OptimizerState;
    fn load_state_dict(&mut self, state: &OptimizerState) -> Result<()>;
    fn parameter_groups(&self) -> Vec<ParameterGroupState> {
        self.state_dict().param_groups
    }
    fn set_group_learning_rate(&mut self, index: usize, learning_rate: f64) -> Result<()>;
    fn add_param_group(&mut self, group: ParameterGroup) -> Result<()>;
    /// Per-group SGD/RMSprop momentum or Adam-family beta1, when supported.
    fn group_momentums(&self) -> Option<Vec<f64>> {
        None
    }
    fn validate_group_hyperparameters(
        &self,
        rates: &[f64],
        momentums: Option<&[f64]>,
    ) -> Result<()> {
        if rates.len() != self.parameter_groups().len()
            || rates.iter().any(|v| !v.is_finite() || *v < 0.0)
            || momentums.is_some()
        {
            return Err(invalid("unsupported or invalid group hyperparameters"));
        }
        Ok(())
    }
    /// Built-in dense optimizers stage all groups before committing any rate/beta.
    fn apply_group_hyperparameters(
        &mut self,
        rates: &[f64],
        momentums: Option<&[f64]>,
    ) -> Result<()> {
        self.validate_group_hyperparameters(rates, momentums)?;
        for (i, &lr) in rates.iter().enumerate() {
            self.set_group_learning_rate(i, lr)?;
        }
        Ok(())
    }
    fn zero_grad(&mut self) {
        for p in self.parameters() {
            p.zero_grad();
        }
    }
    fn clip_grad_norm(&mut self, maximum: f64) -> Result<f64> {
        self.clip_grad_norm_with_type(maximum, 2.0)
    }
    fn clip_grad_norm_with_type(&mut self, maximum: f64, p: f64) -> Result<f64> {
        gradients::optimizer_clip_norm(self.parameters(), maximum, p)
    }
    fn clip_grad_value(&mut self, maximum: f64) -> Result<()> {
        nonnegative(maximum, "gradient value limit")?;
        gradients::validate_optimizer_gradients(self.parameters())?;
        gradients::clamp(self.parameters().iter(), maximum);
        Ok(())
    }
    /// Apply one ascent step while preserving the original gradient values.
    fn step_maximize(&mut self) -> Result<()> {
        let gradients = checked_gradients(self.parameters())?;
        for (p, g) in self.parameters().iter().zip(&gradients) {
            if let Some(g) = g {
                p.set_grad(g.iter().map(|v| -v).collect())?;
            }
        }
        let result = self.step();
        for (p, g) in self.parameters().iter().zip(gradients) {
            if let Some(g) = g {
                p.set_grad(g)?;
            }
        }
        result
    }
}
fn invalid(s: impl Into<String>) -> Error {
    Error::InvalidArgument(s.into())
}
fn positive(x: f64, n: &str) -> Result<()> {
    if !x.is_finite() || x <= 0.0 {
        Err(invalid(format!("{n} must be finite and positive")))
    } else {
        Ok(())
    }
}
fn nonnegative(x: f64, n: &str) -> Result<()> {
    if !x.is_finite() || x < 0.0 {
        Err(invalid(format!("{n} must be finite and nonnegative")))
    } else {
        Ok(())
    }
}
fn unit(x: f64, n: &str) -> Result<()> {
    if !x.is_finite() || !(0.0..1.0).contains(&x) {
        Err(invalid(format!("{n} must lie in [0,1)")))
    } else {
        Ok(())
    }
}
fn flag(x: f64) -> Result<()> {
    if x == 0.0 || x == 1.0 {
        Ok(())
    } else {
        Err(invalid("boolean configuration must equal zero or one"))
    }
}
fn prepare(parameters: Vec<Tensor>) -> Result<Vec<Tensor>> {
    let mut seen = HashSet::new();
    let mut out = vec![];
    for p in parameters {
        if !p.is_leaf() || !p.requires_grad() {
            return Err(invalid("optimizer parameters must be trainable leaves"));
        }
        if seen.insert(p.id()) {
            out.push(p);
        }
    }
    if out.is_empty() {
        return Err(invalid("optimizer needs at least one parameter"));
    }
    Ok(out)
}
fn checked_gradients(parameters: &[Tensor]) -> Result<Vec<Option<Vec<f64>>>> {
    parameters
        .iter()
        .map(|p| {
            if !p.is_leaf() || !p.requires_grad() || !p.all_finite() {
                return Err(invalid("parameter is not a finite trainable leaf"));
            }
            let g = p.grad();
            if g.as_ref()
                .is_some_and(|g| g.len() != p.numel() || g.iter().any(|v| !v.is_finite()))
            {
                return Err(invalid("invalid or nonfinite gradient"));
            }
            Ok(g)
        })
        .collect()
}
fn increment(x: u64) -> Result<u64> {
    x.checked_add(1)
        .ok_or_else(|| invalid("optimizer step counter overflow"))
}
fn momentum_layout(k: OptimizerKind, c: &[f64]) -> Option<(usize, usize)> {
    match k {
        OptimizerKind::Sgd => Some((4, 0)),
        OptimizerKind::Adam => Some((if c.len() == 5 { 5 } else { 6 }, 0)),
        OptimizerKind::Rmsprop => Some((4, 2)),
        OptimizerKind::Adamax => Some((3, 0)),
        OptimizerKind::RAdam => Some((4, 0)),
        OptimizerKind::NAdam => Some((5, 0)),
        _ => None,
    }
}
pub(crate) fn state_momentums(state: &OptimizerState) -> Result<Option<Vec<f64>>> {
    Ok(group_momentums(state)?.map(Iterator::collect))
}

fn group_momentums(state: &OptimizerState) -> Result<Option<impl Iterator<Item = f64> + '_>> {
    let Some((base, index)) = momentum_layout(state.kind, &state.config) else {
        return Ok(None);
    };
    if state.config.len() < base {
        return Err(invalid("truncated optimizer configuration"));
    }
    let values = if state.config.len() == base {
        std::slice::from_ref(&state.config[index])
    } else if state.config.len() == base + state.param_groups.len() {
        &state.config[base..]
    } else {
        return Err(invalid("momentum group configuration mismatch"));
    };
    for &value in values {
        unit(value, "momentum/beta1")?;
    }
    Ok(Some(
        values
            .iter()
            .copied()
            .cycle()
            .take(state.param_groups.len()),
    ))
}
fn validate_config(k: OptimizerKind, config: &[f64]) -> Result<()> {
    let c = if let Some((base, _)) = momentum_layout(k, config) {
        if config.len() > base {
            for &v in &config[base..] {
                unit(v, "group momentum/beta1")?;
            }
            &config[..base]
        } else {
            config
        }
    } else {
        config
    };
    if k == OptimizerKind::SparseAdam {
        return Err(invalid(
            "SparseAdam state requires the row-sparse optimizer",
        ));
    }
    let n = match k {
        OptimizerKind::Sgd
        | OptimizerKind::Rmsprop
        | OptimizerKind::RAdam
        | OptimizerKind::Rprop => 4,
        OptimizerKind::Adam | OptimizerKind::NAdam => 5,
        OptimizerKind::Adagrad | OptimizerKind::Adamax | OptimizerKind::Asgd => 3,
        OptimizerKind::Adadelta => 2,
        OptimizerKind::SparseAdam => return Err(invalid("SparseAdam is not a dense optimizer")),
        OptimizerKind::Muon | OptimizerKind::Adafactor => {
            return Err(invalid("matrix optimizer uses its dedicated engine"));
        }
    };
    if (c.len() != n && !(k == OptimizerKind::Adam && c.len() == 6))
        || c.iter().any(|v| !v.is_finite())
    {
        return Err(invalid("invalid optimizer configuration"));
    }
    match k {
        OptimizerKind::Sgd => {
            unit(c[0], "momentum")?;
            unit(c[1], "dampening")?;
            nonnegative(c[2], "decay")?;
            flag(c[3])?;
            if c[3] == 1.0 && (c[0] == 0.0 || c[1] != 0.0) {
                return Err(invalid("Nesterov requires momentum and zero dampening"));
            }
        }
        OptimizerKind::Adam => {
            unit(c[0], "beta1")?;
            unit(c[1], "beta2")?;
            positive(c[2], "epsilon")?;
            nonnegative(c[3], "decay")?;
            flag(c[4])?;
            if c.len() == 6 {
                flag(c[5])?;
            }
        }
        OptimizerKind::Rmsprop => {
            unit(c[0], "alpha")?;
            positive(c[1], "epsilon")?;
            unit(c[2], "momentum")?;
            flag(c[3])?;
        }
        OptimizerKind::Adagrad => {
            nonnegative(c[0], "lr decay")?;
            nonnegative(c[1], "initial accumulator")?;
            positive(c[2], "epsilon")?;
        }
        OptimizerKind::Adadelta => {
            unit(c[0], "rho")?;
            positive(c[1], "epsilon")?;
        }
        OptimizerKind::Adamax => {
            unit(c[0], "beta1")?;
            unit(c[1], "beta2")?;
            positive(c[2], "epsilon")?;
        }
        OptimizerKind::RAdam => {
            unit(c[0], "beta1")?;
            unit(c[1], "beta2")?;
            positive(c[2], "epsilon")?;
            flag(c[3])?;
        }
        OptimizerKind::NAdam => {
            unit(c[0], "beta1")?;
            unit(c[1], "beta2")?;
            positive(c[2], "epsilon")?;
            nonnegative(c[3], "momentum decay")?;
            flag(c[4])?;
        }
        OptimizerKind::Rprop => {
            if c[0] <= 0.0 || c[0] >= 1.0 || c[1] <= 1.0 || c[2] < 0.0 || c[3] < c[2] {
                return Err(invalid(
                    "Rprop needs eta_minus in (0,1), eta_plus >1 and ordered nonnegative step bounds",
                ));
            }
        }
        OptimizerKind::Asgd => {
            nonnegative(c[0], "lambda")?;
            nonnegative(c[1], "alpha")?;
            nonnegative(c[2], "t0")?;
        }
        OptimizerKind::SparseAdam => return Err(invalid("SparseAdam is not a dense optimizer")),
        OptimizerKind::Muon | OptimizerKind::Adafactor => {
            return Err(invalid("matrix optimizer uses its dedicated engine"));
        }
    }
    Ok(())
}
fn slots(k: OptimizerKind, n: usize, c: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    match k {
        OptimizerKind::Sgd => (vec![], vec![], vec![]),
        OptimizerKind::Adagrad => (vec![c[1]; n], vec![], vec![]),
        OptimizerKind::Rmsprop => (vec![0.0; n], vec![0.0; n], vec![0.0; n]),
        OptimizerKind::NAdam => (vec![0.0; n], vec![0.0; n], vec![1.0]),
        OptimizerKind::Rprop => (vec![0.0; n], vec![0.0; n], vec![]),
        OptimizerKind::Asgd => (vec![0.0; n], vec![], vec![]),
        OptimizerKind::Adam if c.len() >= 6 && c[5] == 1.0 => {
            (vec![0.0; n], vec![0.0; n], vec![0.0; n])
        }
        _ => (vec![0.0; n], vec![0.0; n], vec![]),
    }
}
#[derive(Default)]
struct Candidate {
    active: bool,
    weight: ContiguousUpdate,
    moments: [Vec<f64>; 3],
}

impl std::fmt::Debug for Candidate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Candidate").finish_non_exhaustive()
    }
}

impl Candidate {
    fn trim(&mut self, remaining: &mut usize) {
        fn retain<T>(values: &mut Vec<T>, remaining: &mut usize) {
            let bytes = values.capacity() * size_of::<T>();
            if bytes > *remaining {
                *values = Vec::new();
            } else {
                *remaining -= bytes;
            }
        }
        match &mut self.weight {
            ContiguousUpdate::F32(v) => retain(v, remaining),
            ContiguousUpdate::F64(v) => retain(v, remaining),
        }
        for values in &mut self.moments {
            retain(values, remaining);
        }
    }
}

type StepProbe<'a> = dyn FnMut(&[Tensor]) -> Result<()> + 'a;

#[derive(Debug)]
struct Engine {
    parameters: Vec<Tensor>,
    state: OptimizerState,
    scratch: Vec<Candidate>,
}
impl Engine {
    fn hyper_config(&self, rates: &[f64], momentums: Option<&[f64]>) -> Result<Vec<f64>> {
        if rates.len() != self.state.param_groups.len()
            || rates.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(invalid("invalid group learning rates"));
        }
        let mut config = self.state.config.clone();
        if let Some(values) = momentums {
            if values.len() != rates.len() {
                return Err(invalid("momentum group count mismatch"));
            }
            if self.state.kind == OptimizerKind::Adam && config.len() == 5 {
                config.push(0.0);
            }
            let (base, _) = momentum_layout(self.state.kind, &config)
                .ok_or_else(|| invalid("optimizer does not support momentum cycling"))?;
            for &v in values {
                unit(v, "group momentum/beta1")?;
            }
            if self.state.kind == OptimizerKind::Sgd && config[3] == 1.0 && values.contains(&0.0) {
                return Err(invalid("Nesterov requires positive group momentum"));
            }
            config.truncate(base);
            config.extend_from_slice(values);
        }
        validate_config(self.state.kind, &config)?;
        Ok(config)
    }
    fn apply_hyper(&mut self, rates: &[f64], momentums: Option<&[f64]>) -> Result<()> {
        let config = self.hyper_config(rates, momentums)?;
        self.state.config = config;
        self.state.learning_rate = rates[0];
        for (group, &lr) in self.state.param_groups.iter_mut().zip(rates) {
            group.learning_rate = lr;
        }
        Ok(())
    }
    fn new(p: Vec<Tensor>, k: OptimizerKind, lr: f64, decay: f64, c: Vec<f64>) -> Result<Self> {
        Self::with_groups(vec![ParameterGroup::new(p, lr, decay)?], k, c)
    }
    fn with_groups(
        groups: Vec<ParameterGroup>,
        kind: OptimizerKind,
        config: Vec<f64>,
    ) -> Result<Self> {
        validate_config(kind, &config)?;
        if groups.is_empty() {
            return Err(invalid("optimizer needs groups"));
        }
        let mut out = Self {
            parameters: vec![],
            scratch: Vec::new(),
            state: OptimizerState {
                kind,
                step: 0,
                parameter_steps: vec![],
                learning_rate: groups[0].learning_rate,
                config,
                parameter_shapes: vec![],
                first_moments: vec![],
                second_moments: vec![],
                extra_moments: vec![],
                param_groups: vec![],
            },
        };
        for g in groups {
            out.add_group(g)?;
        }
        Ok(out)
    }
    fn add_group(&mut self, g: ParameterGroup) -> Result<()> {
        nonnegative(g.learning_rate, "learning rate")?;
        nonnegative(g.weight_decay, "weight decay")?;
        if self.state.kind == OptimizerKind::Rprop && g.weight_decay != 0.0 {
            return Err(invalid("Rprop does not support weight decay"));
        }
        let p = prepare(g.parameters)?;
        if p.iter()
            .any(|p| self.parameters.iter().any(|q| q.id() == p.id()))
        {
            return Err(invalid("parameter occurs in multiple groups"));
        }
        let start = self.parameters.len();
        if let Some((base, index)) = momentum_layout(self.state.kind, &self.state.config)
            && self.state.config.len() > base
        {
            self.state.config.push(self.state.config[index]);
        }
        for p in &p {
            let (a, mut b, c) = slots(self.state.kind, p.numel(), &self.state.config);
            if self.state.kind == OptimizerKind::Rprop {
                b.fill(g.learning_rate);
            }
            self.state.parameter_shapes.push(p.shape());
            self.state.parameter_steps.push(0);
            self.state.first_moments.push(a);
            self.state.second_moments.push(b);
            self.state.extra_moments.push(c);
        }
        self.parameters.extend(p);
        self.state.param_groups.push(ParameterGroupState {
            parameter_indices: (start..self.parameters.len()).collect(),
            learning_rate: g.learning_rate,
            weight_decay: g.weight_decay,
        });
        Ok(())
    }
    fn set_lr(&mut self, lr: f64) -> Result<()> {
        nonnegative(lr, "learning rate")?;
        self.state.learning_rate = lr;
        for g in &mut self.state.param_groups {
            g.learning_rate = lr;
        }
        Ok(())
    }
    fn set_group_lr(&mut self, i: usize, lr: f64) -> Result<()> {
        nonnegative(lr, "learning rate")?;
        self.state
            .param_groups
            .get_mut(i)
            .ok_or_else(|| invalid("group index out of range"))?
            .learning_rate = lr;
        if i == 0 {
            self.state.learning_rate = lr;
        }
        Ok(())
    }
    fn validate(&self, s: &OptimizerState) -> Result<()> {
        if s.kind != self.state.kind
            || s.parameter_shapes
                != self
                    .parameters
                    .iter()
                    .map(Tensor::shape)
                    .collect::<Vec<_>>()
        {
            return Err(invalid("optimizer kind or parameter shapes do not match"));
        }
        nonnegative(s.learning_rate, "learning rate")?;
        validate_config(s.kind, &s.config)?;
        let n = self.parameters.len();
        if s.parameter_steps.len() != n
            || s.first_moments.len() != n
            || s.second_moments.len() != n
            || s.extra_moments.len() != n
            || s.param_groups.is_empty()
        {
            return Err(invalid("invalid optimizer state lengths"));
        }
        let mut seen = HashSet::new();
        for g in &s.param_groups {
            nonnegative(g.learning_rate, "group learning rate")?;
            nonnegative(g.weight_decay, "weight decay")?;
            if s.kind == OptimizerKind::Rprop && g.weight_decay != 0.0 {
                return Err(invalid("Rprop does not support weight decay"));
            }
            if g.parameter_indices.is_empty()
                || g.parameter_indices
                    .iter()
                    .any(|&i| i >= n || !seen.insert(i))
            {
                return Err(invalid("invalid parameter group membership"));
            }
        }
        if seen.len() != n || s.learning_rate != s.param_groups[0].learning_rate {
            return Err(invalid("incomplete groups or inconsistent learning rate"));
        }
        let momentums = state_momentums(s)?;
        if s.kind == OptimizerKind::Sgd
            && s.config[3] == 1.0
            && momentums.as_ref().is_some_and(|m| m.contains(&0.0))
        {
            return Err(invalid("Nesterov requires positive group momentum"));
        }
        for (i, p) in self.parameters.iter().enumerate() {
            let (a, b, c) = (
                &s.first_moments[i],
                &s.second_moments[i],
                &s.extra_moments[i],
            );
            let step = s.parameter_steps[i];
            let valid = match s.kind {
                OptimizerKind::Sgd => {
                    (a.is_empty() || a.len() == p.numel()) && b.is_empty() && c.is_empty()
                }
                OptimizerKind::Adagrad => a.len() == p.numel() && b.is_empty() && c.is_empty(),
                OptimizerKind::Rmsprop => {
                    a.len() == p.numel() && b.len() == p.numel() && c.len() == p.numel()
                }
                OptimizerKind::NAdam => {
                    a.len() == p.numel() && b.len() == p.numel() && c.len() == 1
                }
                OptimizerKind::Asgd => {
                    a.len() == p.numel()
                        && if step == 0 {
                            b.is_empty() && c.is_empty()
                        } else {
                            b.len() == 1 && c.len() == 1 && b[0] >= 0.0 && c[0] > 0.0 && c[0] <= 1.0
                        }
                }
                OptimizerKind::Adam if s.config.len() >= 6 && s.config[5] == 1.0 => {
                    a.len() == p.numel() && b.len() == p.numel() && c.len() == p.numel()
                }
                _ => a.len() == p.numel() && b.len() == p.numel() && c.is_empty(),
            };
            if !valid || step > s.step || a.iter().chain(b).chain(c).any(|v| !v.is_finite()) {
                return Err(invalid("invalid optimizer moments or counters"));
            }
            if s.kind == OptimizerKind::Rprop
                && (b.iter().any(|v| *v < 0.0)
                    || step > 0 && b.iter().any(|&v| v < s.config[2] || v > s.config[3]))
            {
                return Err(invalid("invalid Rprop step sizes"));
            }
            if s.kind == OptimizerKind::Asgd && step == 0 && a.iter().any(|&v| v != 0.0) {
                return Err(invalid("uninitialized ASGD average must be zero"));
            }
            if s.kind == OptimizerKind::Asgd
                && a.iter().any(|&v| !p.dtype().can_represent_finite(v))
            {
                return Err(invalid(
                    "ASGD average is not representable in parameter dtype",
                ));
            }
            if matches!(
                s.kind,
                OptimizerKind::Adam
                    | OptimizerKind::Adamax
                    | OptimizerKind::RAdam
                    | OptimizerKind::NAdam
                    | OptimizerKind::Adadelta
            ) && b.iter().any(|v| *v < 0.0)
            {
                return Err(invalid("negative second moment"));
            }
            if matches!(
                s.kind,
                OptimizerKind::Rmsprop | OptimizerKind::Adagrad | OptimizerKind::Adadelta
            ) && a.iter().any(|v| *v < 0.0)
            {
                return Err(invalid("negative squared accumulator"));
            }
            let momentum_trailer =
                momentum_layout(s.kind, &s.config).is_some_and(|(base, _)| s.config.len() > base);
            if s.kind == OptimizerKind::Sgd && step == 0 && !a.is_empty() {
                return Err(invalid("uninitialized momentum buffer"));
            }
            let group_index = s
                .param_groups
                .iter()
                .position(|g| g.parameter_indices.contains(&i))
                .expect("validated membership");
            if s.kind == OptimizerKind::Sgd
                && p.numel() > 0
                && !momentum_trailer
                && momentums.as_ref().is_some_and(|m| m[group_index] > 0.0)
                && ((step == 0) != a.is_empty())
            {
                return Err(invalid("momentum initialization does not match steps"));
            }
            if step == 0
                && matches!(
                    s.kind,
                    OptimizerKind::Adam
                        | OptimizerKind::Adamax
                        | OptimizerKind::RAdam
                        | OptimizerKind::NAdam
                )
                && a.iter().chain(b).any(|v| *v != 0.0)
            {
                return Err(invalid("uninitialized parameters must have zero moments"));
            }
            if s.kind == OptimizerKind::NAdam
                && (!(0.0..=1.0).contains(&c[0]) || (step == 0 && c[0] != 1.0))
            {
                return Err(invalid("invalid NAdam momentum product"));
            }
            if s.kind == OptimizerKind::Adam
                && s.config.len() >= 6
                && s.config[5] == 1.0
                && c.iter().zip(b).any(|(maximum, current)| maximum < current)
            {
                return Err(invalid("AMSGrad maximum is below current second moment"));
            }
        }
        Ok(())
    }
    fn dense_step(&mut self, probe: Option<&mut StepProbe<'_>>) -> Result<()> {
        let step = increment(self.state.step)?;
        // Keep the scratch indexed by parameter, even when groups are reordered.
        // Taking ownership drops all staged values on an early error.
        let mut updates = std::mem::take(&mut self.scratch);
        updates.resize_with(self.parameters.len(), Candidate::default);
        let momentums = group_momentums(&self.state)?.expect("Adam and SGD have momentum");
        if self.state.kind == OptimizerKind::Adam {
            self.stage_adam(&mut updates, momentums)?;
        } else {
            self.stage_sgd(&mut updates, momentums)?;
        }

        // A full-storage swap keeps the old values in scratch until the probe
        // succeeds. Reverse commit order also restores aliased leaves.
        let probing = probe.is_some();
        if let Some(probe) = probe {
            for (p, update) in self.parameters.iter().zip(&mut updates) {
                if update.active {
                    update.weight.commit(p);
                }
            }
            if let Err(error) = probe(&self.parameters) {
                for (p, update) in self.parameters.iter().zip(&mut updates).rev() {
                    if update.active {
                        update.weight.commit(p);
                    }
                }
                return Err(error);
            }
        }
        // All reads finish before the first write, including overlapping leaves.
        let mut remaining = 32 * 1024 * 1024;
        for (i, update) in updates.iter_mut().enumerate() {
            if update.active {
                let p = &self.parameters[i];
                if !probing {
                    match &mut update.weight {
                        ContiguousUpdate::F64(values)
                            if p.dtype() != DType::F64 || !p.is_contiguous() =>
                        {
                            p.assign(values)?;
                        }
                        values => values.commit(p),
                    }
                }
                let [first, second, maxima] = &mut update.moments;
                if self.state.kind == OptimizerKind::Adam {
                    std::mem::swap(&mut self.state.first_moments[i], first);
                    std::mem::swap(&mut self.state.second_moments[i], second);
                    std::mem::swap(&mut self.state.extra_moments[i], maxima);
                } else if !first.is_empty() {
                    std::mem::swap(&mut self.state.first_moments[i], first);
                }
                self.state.parameter_steps[i] += 1;
                update.active = false;
            }
            update.trim(&mut remaining);
        }
        self.state.step = step;
        self.scratch = updates;
        Ok(())
    }

    fn step(&mut self) -> Result<()> {
        if self.state.kind == OptimizerKind::Adam
            || (self.state.kind == OptimizerKind::Sgd
                && self
                    .parameters
                    .iter()
                    .all(|p| p.is_contiguous() && matches!(p.dtype(), DType::F32 | DType::F64)))
        {
            return self.dense_step(None);
        }
        let momentums = state_momentums(&self.state)?;
        let gradients = checked_gradients(&self.parameters)?;
        let mut s = self.state.clone();
        s.step = increment(s.step)?;
        let mut candidates = vec![None; self.parameters.len()];
        for (group_index, group) in s.param_groups.iter().enumerate() {
            for &i in &group.parameter_indices {
                let Some(gradient) = &gradients[i] else {
                    continue;
                };
                s.parameter_steps[i] = increment(s.parameter_steps[i])?;
                if s.kind == OptimizerKind::Rprop && s.parameter_steps[i] == 1 {
                    s.second_moments[i].fill(group.learning_rate);
                }
                let step = s.parameter_steps[i] as f64;
                let values = self.parameters[i].data();
                let mut updated = Vec::with_capacity(values.len());
                let mut effective_config = s.config.clone();
                if let Some((base, index)) = momentum_layout(s.kind, &s.config) {
                    effective_config.truncate(base);
                    effective_config[index] =
                        momentums.as_ref().expect("supported momentum")[group_index];
                }
                let c = &effective_config;
                let k = s.kind;
                if k == OptimizerKind::Sgd && c[0] == 0.0 {
                    // No momentum update: keep any previously saved buffer for a future schedule.
                    updated.extend(
                        values
                            .iter()
                            .zip(gradient)
                            .map(|(&v, &g)| v - group.learning_rate * (g + group.weight_decay * v)),
                    );
                    candidates[i] = Some(updated);
                    continue;
                }
                let decoupled = match k {
                    OptimizerKind::RAdam => c[3] == 1.0,
                    OptimizerKind::NAdam => c[4] == 1.0,
                    _ => false,
                };
                if k == OptimizerKind::Asgd && s.second_moments[i].is_empty() {
                    s.second_moments[i] = vec![group.learning_rate];
                    s.extra_moments[i] = vec![1.0];
                }
                let momentum_initialized =
                    k == OptimizerKind::Sgd && c[0] > 0.0 && s.first_moments[i].is_empty();
                if momentum_initialized {
                    s.first_moments[i] = gradient
                        .iter()
                        .zip(&values)
                        .map(|(g, v)| g + group.weight_decay * v)
                        .collect();
                }
                let mu = if k == OptimizerKind::NAdam {
                    c[0] * (1.0 - 0.5 * 0.96_f64.powf(step * c[3]))
                } else {
                    0.0
                };
                let mu_next = if k == OptimizerKind::NAdam {
                    c[0] * (1.0 - 0.5 * 0.96_f64.powf((step + 1.0) * c[3]))
                } else {
                    0.0
                };
                if k == OptimizerKind::NAdam {
                    s.extra_moments[i][0] *= mu;
                }
                // Each parameter has its own step and each group can have its own
                // beta1. Keep bias correction and rectification outside the element loop.
                let first_correction = if matches!(k, OptimizerKind::Adamax | OptimizerKind::RAdam)
                {
                    1.0 - c[0].powf(step)
                } else {
                    1.0
                };
                let second_power = if matches!(k, OptimizerKind::RAdam | OptimizerKind::NAdam) {
                    c[1].powf(step)
                } else {
                    0.0
                };
                let second_correction = 1.0 - second_power;
                let rectification = if k == OptimizerKind::RAdam {
                    let limit = 2.0 / (1.0 - c[1]) - 1.0;
                    let rho = limit - 2.0 * step * second_power / second_correction;
                    (rho > 5.0).then(|| {
                        let factor = ((rho - 4.0) * (rho - 2.0) * limit
                            / ((limit - 4.0) * (limit - 2.0) * rho))
                            .sqrt();
                        (factor, second_correction.sqrt())
                    })
                } else {
                    None
                };
                for (j, (&value, &raw)) in values.iter().zip(gradient).enumerate() {
                    let g = if decoupled {
                        raw
                    } else {
                        raw + group.weight_decay * value
                    };
                    let base = if decoupled {
                        value * (1.0 - group.learning_rate * group.weight_decay)
                    } else {
                        value
                    };
                    let lr = group.learning_rate;
                    let mut averaged_value = None;
                    let delta = match k {
                        OptimizerKind::SparseAdam
                        | OptimizerKind::Muon
                        | OptimizerKind::Adafactor => {
                            return Err(invalid("SparseAdam cannot execute a dense update"));
                        }
                        OptimizerKind::Rprop => {
                            let previous = s.first_moments[i][j];
                            let sign = |v: f64| {
                                if v > 0.0 {
                                    1.0
                                } else if v < 0.0 {
                                    -1.0
                                } else {
                                    0.0
                                }
                            };
                            let product = sign(g) * sign(previous);
                            let factor = if product > 0.0 {
                                c[1]
                            } else if product < 0.0 {
                                c[0]
                            } else {
                                1.0
                            };
                            s.second_moments[i][j] =
                                (s.second_moments[i][j] * factor).clamp(c[2], c[3]);
                            let current = if product < 0.0 { 0.0 } else { g };
                            s.first_moments[i][j] = current;
                            sign(current) * s.second_moments[i][j]
                        }
                        OptimizerKind::Asgd => {
                            let eta = s.second_moments[i][0];
                            let next = value * (1.0 - c[0] * eta) - eta * g;
                            let mu = s.extra_moments[i][0];
                            if mu == 1.0 {
                                s.first_moments[i][j] = next;
                            } else {
                                s.first_moments[i][j] += mu * (next - s.first_moments[i][j]);
                            }
                            averaged_value = Some(next);
                            0.0
                        }
                        OptimizerKind::Sgd => {
                            let direction = if c[0] == 0.0 {
                                g
                            } else {
                                if !momentum_initialized {
                                    s.first_moments[i][j] =
                                        c[0] * s.first_moments[i][j] + (1.0 - c[1]) * g;
                                }
                                if c[3] == 1.0 {
                                    g + c[0] * s.first_moments[i][j]
                                } else {
                                    s.first_moments[i][j]
                                }
                            };
                            lr * direction
                        }
                        OptimizerKind::Rmsprop => {
                            s.first_moments[i][j] =
                                c[0] * s.first_moments[i][j] + (1.0 - c[0]) * g * g;
                            let mut variance = s.first_moments[i][j];
                            if c[3] == 1.0 {
                                s.extra_moments[i][j] =
                                    c[0] * s.extra_moments[i][j] + (1.0 - c[0]) * g;
                                variance -= s.extra_moments[i][j].powi(2);
                            }
                            let normalized = g / (variance.max(0.0).sqrt() + c[1]);
                            let direction = if c[2] > 0.0 {
                                s.second_moments[i][j] = c[2] * s.second_moments[i][j] + normalized;
                                s.second_moments[i][j]
                            } else {
                                normalized
                            };
                            lr * direction
                        }
                        OptimizerKind::Adagrad => {
                            s.first_moments[i][j] += g * g;
                            lr / (1.0 + (step - 1.0) * c[0]) * g
                                / (s.first_moments[i][j].sqrt() + c[2])
                        }
                        OptimizerKind::Adadelta => {
                            s.first_moments[i][j] =
                                c[0] * s.first_moments[i][j] + (1.0 - c[0]) * g * g;
                            let d = ((s.second_moments[i][j] + c[1])
                                / (s.first_moments[i][j] + c[1]))
                                .sqrt()
                                * g;
                            s.second_moments[i][j] =
                                c[0] * s.second_moments[i][j] + (1.0 - c[0]) * d * d;
                            lr * d
                        }
                        OptimizerKind::Adamax => {
                            s.first_moments[i][j] = c[0] * s.first_moments[i][j] + (1.0 - c[0]) * g;
                            s.second_moments[i][j] =
                                (c[1] * s.second_moments[i][j]).max(g.abs() + c[2]);
                            lr * s.first_moments[i][j] / first_correction / s.second_moments[i][j]
                        }
                        OptimizerKind::Adam => unreachable!("Adam handled above"),
                        OptimizerKind::RAdam | OptimizerKind::NAdam => {
                            s.first_moments[i][j] = c[0] * s.first_moments[i][j] + (1.0 - c[0]) * g;
                            s.second_moments[i][j] =
                                c[1] * s.second_moments[i][j] + (1.0 - c[1]) * g * g;
                            let second = s.second_moments[i][j];
                            if k == OptimizerKind::NAdam {
                                let variance = second / second_correction;
                                let product = s.extra_moments[i][0];
                                lr * ((1.0 - mu) * g / (1.0 - product)
                                    + mu_next * s.first_moments[i][j] / (1.0 - product * mu_next))
                                    / (variance.sqrt() + c[2])
                            } else {
                                let mean = s.first_moments[i][j] / first_correction;
                                if let Some((factor, correction_sqrt)) = rectification {
                                    lr * mean * factor * correction_sqrt / (second.sqrt() + c[2])
                                } else {
                                    lr * mean
                                }
                            }
                        }
                    };
                    updated.push(averaged_value.unwrap_or(base - delta));
                }
                if k == OptimizerKind::Asgd {
                    s.second_moments[i][0] =
                        group.learning_rate / (1.0 + c[0] * group.learning_rate * step).powf(c[1]);
                    s.extra_moments[i][0] = 1.0 / (step - c[2]).max(1.0);
                }
                candidates[i] = Some(updated);
            }
        }
        if s.first_moments
            .iter()
            .flatten()
            .chain(s.second_moments.iter().flatten())
            .chain(s.extra_moments.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(invalid("optimizer update would produce nonfinite values"));
        }
        for (p, v) in self.parameters.iter().zip(&candidates) {
            if let Some(values) = v {
                p.validate_assignment(values.len())?;
                let dtype = p.dtype();
                if values.iter().any(|&v| !dtype.can_represent_finite(v)) {
                    return Err(invalid(
                        "optimizer update is nonfinite or exceeds the parameter dtype range",
                    ));
                }
            }
        }
        if s.kind == OptimizerKind::Asgd
            && self
                .parameters
                .iter()
                .zip(&s.first_moments)
                .any(|(p, a)| a.iter().any(|&v| !p.dtype().can_represent_finite(v)))
        {
            return Err(invalid("ASGD average overflowed parameter dtype"));
        }
        for (p, v) in self.parameters.iter().zip(candidates) {
            if let Some(v) = v {
                p.assign(&v)?;
            }
        }
        self.state = s;
        Ok(())
    }
}
macro_rules! impl_optimizer {
    ($name:ident) => {
        impl Optimizer for $name {
            fn parameters(&self) -> &[Tensor] {
                &self.inner.parameters
            }
            fn step(&mut self) -> Result<()> {
                self.inner.step()
            }
            fn try_step_with_probe(
                &mut self,
                probe: &mut dyn FnMut(&[Tensor]) -> Result<()>,
            ) -> Option<Result<()>> {
                if matches!(
                    self.inner.state.kind,
                    OptimizerKind::Sgd | OptimizerKind::Adam
                ) && self.inner.parameters.iter().all(Tensor::can_swap_update)
                {
                    Some(self.inner.dense_step(Some(probe)))
                } else {
                    None
                }
            }
            fn learning_rate(&self) -> f64 {
                self.inner.state.learning_rate
            }
            fn set_learning_rate(&mut self, x: f64) -> Result<()> {
                self.inner.set_lr(x)
            }
            fn state_dict(&self) -> OptimizerState {
                self.inner.state.clone()
            }
            fn load_state_dict(&mut self, s: &OptimizerState) -> Result<()> {
                self.inner.validate(s)?;
                self.inner.state = s.clone();
                Ok(())
            }
            fn parameter_groups(&self) -> Vec<ParameterGroupState> {
                self.inner.state.param_groups.clone()
            }
            fn set_group_learning_rate(&mut self, i: usize, x: f64) -> Result<()> {
                self.inner.set_group_lr(i, x)
            }
            fn add_param_group(&mut self, g: ParameterGroup) -> Result<()> {
                self.inner.add_group(g)
            }
            fn group_momentums(&self) -> Option<Vec<f64>> {
                state_momentums(&self.inner.state).expect("validated optimizer configuration")
            }
            fn validate_group_hyperparameters(
                &self,
                rates: &[f64],
                momentums: Option<&[f64]>,
            ) -> Result<()> {
                self.inner.hyper_config(rates, momentums).map(|_| ())
            }
            fn apply_group_hyperparameters(
                &mut self,
                rates: &[f64],
                momentums: Option<&[f64]>,
            ) -> Result<()> {
                self.inner.apply_hyper(rates, momentums)
            }
        }
    };
}
#[derive(Clone, Debug)]
pub struct SgdConfig {
    pub learning_rate: f64,
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
}
impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        }
    }
}
impl SgdConfig {
    fn vector(&self) -> Vec<f64> {
        vec![
            self.momentum,
            self.dampening,
            self.weight_decay,
            f64::from(self.nesterov),
        ]
    }
}
#[derive(Debug)]
pub struct Sgd {
    inner: Engine,
}
impl Sgd {
    pub fn new(p: Vec<Tensor>, lr: f64) -> Result<Self> {
        Self::with_config(
            p,
            SgdConfig {
                learning_rate: lr,
                ..SgdConfig::default()
            },
        )
    }
    pub fn with_config(p: Vec<Tensor>, c: SgdConfig) -> Result<Self> {
        Ok(Self {
            inner: Engine::new(
                p,
                OptimizerKind::Sgd,
                c.learning_rate,
                c.weight_decay,
                c.vector(),
            )?,
        })
    }
    pub fn with_groups(g: Vec<ParameterGroup>, c: SgdConfig) -> Result<Self> {
        Ok(Self {
            inner: Engine::with_groups(g, OptimizerKind::Sgd, c.vector())?,
        })
    }
}
impl_optimizer!(Sgd);
#[derive(Clone, Debug)]
pub struct AdamConfig {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    pub decoupled_weight_decay: bool,
    pub amsgrad: bool,
}
impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
            decoupled_weight_decay: false,
            amsgrad: false,
        }
    }
}
impl AdamConfig {
    fn vector(&self) -> Vec<f64> {
        vec![
            self.beta1,
            self.beta2,
            self.epsilon,
            self.weight_decay,
            f64::from(self.decoupled_weight_decay),
            f64::from(self.amsgrad),
        ]
    }
}
#[derive(Debug)]
pub struct Adam {
    inner: Engine,
}
impl Adam {
    /// Number of completed optimizer steps, including those restored from a checkpoint.
    pub fn steps(&self) -> u64 {
        self.inner.state.step
    }
    pub fn new(p: Vec<Tensor>, lr: f64) -> Result<Self> {
        Self::with_config(
            p,
            AdamConfig {
                learning_rate: lr,
                ..AdamConfig::default()
            },
        )
    }
    pub fn adamw(p: Vec<Tensor>, lr: f64, d: f64) -> Result<Self> {
        Self::with_config(
            p,
            AdamConfig {
                learning_rate: lr,
                weight_decay: d,
                decoupled_weight_decay: true,
                ..AdamConfig::default()
            },
        )
    }
    pub fn with_config(p: Vec<Tensor>, c: AdamConfig) -> Result<Self> {
        Ok(Self {
            inner: Engine::new(
                p,
                OptimizerKind::Adam,
                c.learning_rate,
                c.weight_decay,
                c.vector(),
            )?,
        })
    }
    pub fn with_groups(g: Vec<ParameterGroup>, c: AdamConfig) -> Result<Self> {
        Ok(Self {
            inner: Engine::with_groups(g, OptimizerKind::Adam, c.vector())?,
        })
    }
}
impl_optimizer!(Adam);
macro_rules! adaptive{($name:ident,$config:ident,$kind:ident,$lr:expr,{$($field:ident:$ty:ty=$value:expr),+},$vector:expr)=>{
    #[derive(Clone,Debug)]pub struct $config{pub learning_rate:f64,pub weight_decay:f64,$(pub $field:$ty),+}
    impl Default for $config{fn default()->Self{Self{learning_rate:$lr,weight_decay:0.0,$($field:$value),+}}}
    #[derive(Debug)]pub struct $name{inner:Engine}
    impl $name{pub fn new(p:Vec<Tensor>,lr:f64)->Result<Self>{Self::with_config(p,$config{learning_rate:lr,..$config::default()})}pub fn with_config(p:Vec<Tensor>,c:$config)->Result<Self>{let v:Vec<f64>=($vector)(&c);Ok(Self{inner:Engine::new(p,OptimizerKind::$kind,c.learning_rate,c.weight_decay,v)?})}pub fn with_groups(g:Vec<ParameterGroup>,c:$config)->Result<Self>{let v:Vec<f64>=($vector)(&c);Ok(Self{inner:Engine::with_groups(g,OptimizerKind::$kind,v)?})}}
    impl_optimizer!($name);
}}
adaptive!(Rmsprop,RmspropConfig,Rmsprop,0.01,{alpha:f64=0.99,epsilon:f64=1e-8,momentum:f64=0.0,centered:bool=false},|c:&RmspropConfig|vec![c.alpha,c.epsilon,c.momentum,f64::from(c.centered)]);
adaptive!(Adagrad,AdagradConfig,Adagrad,0.01,{learning_rate_decay:f64=0.0,initial_accumulator:f64=0.0,epsilon:f64=1e-10},|c:&AdagradConfig|vec![c.learning_rate_decay,c.initial_accumulator,c.epsilon]);
adaptive!(Adadelta,AdadeltaConfig,Adadelta,1.0,{rho:f64=0.9,epsilon:f64=1e-6},|c:&AdadeltaConfig|vec![c.rho,c.epsilon]);
adaptive!(Adamax,AdamaxConfig,Adamax,0.002,{beta1:f64=0.9,beta2:f64=0.999,epsilon:f64=1e-8},|c:&AdamaxConfig|vec![c.beta1,c.beta2,c.epsilon]);
adaptive!(RAdam,RAdamConfig,RAdam,0.001,{beta1:f64=0.9,beta2:f64=0.999,epsilon:f64=1e-8,decoupled_weight_decay:bool=false},|c:&RAdamConfig|vec![c.beta1,c.beta2,c.epsilon,f64::from(c.decoupled_weight_decay)]);
adaptive!(NAdam,NAdamConfig,NAdam,0.002,{beta1:f64=0.9,beta2:f64=0.999,epsilon:f64=1e-8,momentum_decay:f64=0.004,decoupled_weight_decay:bool=false},|c:&NAdamConfig|vec![c.beta1,c.beta2,c.epsilon,c.momentum_decay,f64::from(c.decoupled_weight_decay)]);
adaptive!(Rprop,RpropConfig,Rprop,0.01,{eta_minus:f64=0.5,eta_plus:f64=1.2,step_min:f64=1e-6,step_max:f64=50.0},|c:&RpropConfig|vec![c.eta_minus,c.eta_plus,c.step_min,c.step_max]);
adaptive!(Asgd,AsgdConfig,Asgd,0.01,{lambda:f64=1e-4,alpha:f64=0.75,t0:f64=1e6},|c:&AsgdConfig|vec![c.lambda,c.alpha,c.t0]);
impl Asgd {
    /// Independent averaged parameter snapshots; unused parameters keep their values.
    pub fn averaged_parameters(&self) -> Result<Vec<Tensor>> {
        self.inner
            .parameters
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let values = if self.inner.state.parameter_steps[i] == 0 {
                    p.data()
                } else {
                    self.inner.state.first_moments[i].clone()
                };
                if values.iter().any(|&v| !p.dtype().can_represent_finite(v)) {
                    return Err(invalid(
                        "ASGD average is not representable in parameter dtype",
                    ));
                }
                Tensor::new_with_dtype(values, p.shape(), p.dtype())
            })
            .collect()
    }
}
