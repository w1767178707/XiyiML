//! Callbacks around a successful optimizer update, including updates issued by Trainer.
use super::{Optimizer, OptimizerState, ParameterGroup, ParameterGroupState};
use crate::{Result, Tensor};
use std::{cell::Cell, fmt, rc::Rc};

/// Removing a handle immediately disables its callback and is idempotent.
/// The optimizer releases captures when it next prunes the corresponding hook
/// list during registration or a step, or when it is dropped. Dropping the
/// handle alone leaves the hook registered.
#[derive(Clone, Debug)]
pub struct StepHookHandle(Rc<Cell<bool>>);

impl StepHookHandle {
    pub fn remove(&self) {
        self.0.set(false);
    }
}

struct Hook<F: ?Sized> {
    enabled: Rc<Cell<bool>>,
    callback: Box<F>,
}

impl<F: ?Sized> Hook<F> {
    fn register(hooks: &mut Vec<Self>, callback: Box<F>) -> StepHookHandle {
        hooks.retain(|hook| hook.enabled.get());
        let enabled = Rc::new(Cell::new(true));
        hooks.push(Self {
            enabled: enabled.clone(),
            callback,
        });
        StepHookHandle(enabled)
    }
}

type Before<O> = dyn FnMut(&mut O) -> Result<()>;
type After<O> = dyn FnMut(&O);

/// Wrap any optimizer without changing its checkpoint format or scheduling behavior.
/// Pre-hooks may edit gradients or group settings and may veto the step with an error.
/// Their own side effects are retained. Post-hooks run only after the update succeeds.
pub struct HookedOptimizer<O> {
    inner: O,
    before: Vec<Hook<Before<O>>>,
    after: Vec<Hook<After<O>>>,
}

impl<O: fmt::Debug> fmt::Debug for HookedOptimizer<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HookedOptimizer")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl<O: Optimizer> HookedOptimizer<O> {
    pub fn new(inner: O) -> Self {
        Self {
            inner,
            before: vec![],
            after: vec![],
        }
    }

    pub fn register_step_pre_hook(
        &mut self,
        hook: impl FnMut(&mut O) -> Result<()> + 'static,
    ) -> StepHookHandle {
        Hook::register(&mut self.before, Box::new(hook))
    }

    pub fn register_step_post_hook(&mut self, hook: impl FnMut(&O) + 'static) -> StepHookHandle {
        Hook::register(&mut self.after, Box::new(hook))
    }

    pub fn inner(&self) -> &O {
        &self.inner
    }

    pub fn into_inner(self) -> O {
        self.inner
    }

    fn run(&mut self, update: impl FnOnce(&mut O) -> Result<()>) -> Result<()> {
        self.before.retain(|hook| hook.enabled.get());
        for hook in &mut self.before {
            if hook.enabled.get() {
                (hook.callback)(&mut self.inner)?;
            }
        }
        update(&mut self.inner)?;
        self.after.retain(|hook| hook.enabled.get());
        for hook in &mut self.after {
            if hook.enabled.get() {
                (hook.callback)(&self.inner);
            }
        }
        Ok(())
    }
}

impl<O: Optimizer> Optimizer for HookedOptimizer<O> {
    fn parameters(&self) -> &[Tensor] {
        self.inner.parameters()
    }
    fn step(&mut self) -> Result<()> {
        self.run(O::step)
    }
    fn step_maximize(&mut self) -> Result<()> {
        self.run(O::step_maximize)
    }
    fn learning_rate(&self) -> f64 {
        self.inner.learning_rate()
    }
    fn set_learning_rate(&mut self, value: f64) -> Result<()> {
        self.inner.set_learning_rate(value)
    }
    fn state_dict(&self) -> OptimizerState {
        self.inner.state_dict()
    }
    fn load_state_dict(&mut self, state: &OptimizerState) -> Result<()> {
        self.inner.load_state_dict(state)
    }
    fn parameter_groups(&self) -> Vec<ParameterGroupState> {
        self.inner.parameter_groups()
    }
    fn set_group_learning_rate(&mut self, index: usize, lr: f64) -> Result<()> {
        self.inner.set_group_learning_rate(index, lr)
    }
    fn add_param_group(&mut self, group: ParameterGroup) -> Result<()> {
        self.inner.add_param_group(group)
    }
    fn group_momentums(&self) -> Option<Vec<f64>> {
        self.inner.group_momentums()
    }
    fn validate_group_hyperparameters(
        &self,
        rates: &[f64],
        momentums: Option<&[f64]>,
    ) -> Result<()> {
        self.inner.validate_group_hyperparameters(rates, momentums)
    }
    fn apply_group_hyperparameters(
        &mut self,
        rates: &[f64],
        momentums: Option<&[f64]>,
    ) -> Result<()> {
        self.inner.apply_group_hyperparameters(rates, momentums)
    }
    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }
    fn clip_grad_norm(&mut self, max: f64) -> Result<f64> {
        self.inner.clip_grad_norm(max)
    }
    fn clip_grad_norm_with_type(&mut self, max: f64, p: f64) -> Result<f64> {
        self.inner.clip_grad_norm_with_type(max, p)
    }
    fn clip_grad_value(&mut self, max: f64) -> Result<()> {
        self.inner.clip_grad_value(max)
    }
}
