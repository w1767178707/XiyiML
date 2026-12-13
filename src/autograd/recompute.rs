//! Activation checkpointing: retain explicit inputs, recompute intermediates for VJP.
use super::CompressedActivation;
use crate::{
    DType, Error, Result, Tensor, enable_grad, is_grad_enabled, nn::Module, no_grad,
    random::RngState,
};
use std::{
    cell::{Ref, RefCell, RefMut},
    collections::{BTreeMap, HashSet},
    rc::Rc,
};

#[derive(Clone, Copy, Debug)]
pub struct CheckpointOptions {
    /// Save output values and require an exact replay match (NaNs compare equal).
    pub verify_outputs: bool,
}
impl Default for CheckpointOptions {
    fn default() -> Self {
        Self {
            verify_outputs: true,
        }
    }
}

#[derive(Debug)]
struct OutputSpec {
    shape: Vec<usize>,
    dtype: DType,
    values: Option<CompressedActivation>,
}
impl OutputSpec {
    fn capture(output: &Tensor, options: CheckpointOptions, data: &[f64]) -> Result<Self> {
        if !output.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "activation checkpoint output must be floating".into(),
            ));
        }
        Ok(Self {
            shape: output.shape(),
            dtype: output.dtype(),
            values: options
                .verify_outputs
                .then(|| CompressedActivation::capture(output, data)),
        })
    }
    fn check(&self, output: &Tensor) -> Result<()> {
        if output.shape() != self.shape || output.dtype() != self.dtype {
            return Err(Error::Autograd(
                "checkpoint replay changed output shape or dtype".into(),
            ));
        }
        if let Some(expected) = &self.values
            && !output.with_f64_data(|data| expected.matches(data))
        {
            return Err(Error::Autograd(
                "checkpoint replay changed output values; preserve randomness and external state"
                    .into(),
            ));
        }
        Ok(())
    }
    fn seed(&self, g: &[f64]) -> Result<Tensor> {
        Tensor::new_with_dtype(g.to_vec(), self.shape.clone(), self.dtype)
    }
}
fn unchanged(inputs: &[Tensor], versions: &[u64]) -> Result<()> {
    if inputs.iter().zip(versions).any(|(t, &v)| t.version() != v) {
        return Err(Error::Autograd(
            "checkpoint function modified an explicit input or parameter".into(),
        ));
    }
    Ok(())
}
fn copies(inputs: &[Tensor]) -> Result<Vec<Tensor>> {
    inputs
        .iter()
        .map(|t| {
            let copy = t.detach().copy();
            copy.set_requires_grad(t.requires_grad())?;
            Ok(copy)
        })
        .collect()
}
fn checked_forward(inputs: &[Tensor], run: impl FnOnce() -> Result<Tensor>) -> Result<Tensor> {
    let versions = inputs.iter().map(Tensor::version).collect::<Vec<_>>();
    let output = run()?;
    unchanged(inputs, &versions)?;
    Ok(output)
}
fn vjp(
    output: &Tensor,
    inputs: &[Tensor],
    seed: &Tensor,
    create_graph: bool,
) -> Result<Vec<Option<Tensor>>> {
    let active: Vec<Tensor> = inputs
        .iter()
        .filter(|t| t.requires_grad())
        .cloned()
        .collect();
    let computed = if output.requires_grad() && !active.is_empty() {
        output.local_gradients(&active, seed, create_graph)?
    } else {
        vec![None; active.len()]
    };
    let mut gradients = computed.into_iter();
    inputs
        .iter()
        .map(|t| {
            if t.requires_grad() {
                Ok(gradients.next().expect("one gradient per active input"))
            } else {
                Ok(None)
            }
        })
        .collect()
}

/// Recompute a deterministic pure function during backward. Every differentiable
/// capture must be passed explicitly in inputs. Input mutation is rejected.
///
/// ```
/// use xiyiml::{Result, Tensor, autograd::checkpoint};
/// # fn main() -> Result<()> {
/// let x = Tensor::parameter(vec![2.0], vec![])?;
/// let y = checkpoint(std::slice::from_ref(&x), |v| v[0].powf(3.0))?;
/// y.backward()?;
/// assert_eq!(x.grad().unwrap(), vec![12.0]);
/// # Ok(()) }
/// ```
pub fn checkpoint<F>(inputs: &[Tensor], function: F) -> Result<Tensor>
where
    F: Fn(&[Tensor]) -> Result<Tensor> + 'static,
{
    checkpoint_with_options(inputs, function, CheckpointOptions::default())
}

pub fn checkpoint_with_options<F>(
    inputs: &[Tensor],
    function: F,
    options: CheckpointOptions,
) -> Result<Tensor>
where
    F: Fn(&[Tensor]) -> Result<Tensor> + 'static,
{
    if !is_grad_enabled() || !inputs.iter().any(Tensor::requires_grad) {
        return function(inputs);
    }
    let function = Rc::new(function);
    let autocast = crate::amp::autocast_config();
    let inputs = inputs.to_vec();
    let versions = inputs.iter().map(Tensor::version).collect::<Vec<_>>();
    let output = no_grad(|| function(&inputs))?;
    unchanged(&inputs, &versions)?;
    let data = output.data();
    let spec = Rc::new(OutputSpec::capture(&output, options, &data)?);
    let graph_inputs = inputs.clone();
    let backward_inputs = inputs.clone();
    let graph_function = function.clone();
    let graph_spec = spec.clone();
    let backward_spec = spec.clone();
    Tensor::operation_with_optional_vjp(
        data,
        output.shape(),
        output.dtype(),
        inputs,
        move |g| {
            enable_grad(|| {
                let replay = copies(&backward_inputs)?;
                let out = checked_forward(&replay, || {
                    crate::amp::autocast(autocast, || function(&replay))
                })?;
                backward_spec.check(&out)?;
                let seed = backward_spec.seed(g)?;
                Ok(vjp(&out, &replay, &seed, false)?
                    .iter()
                    .map(|t| t.as_ref().map(Tensor::data))
                    .collect())
            })
        },
        move |g| {
            enable_grad(|| {
                let proxies = graph_inputs.iter().map(Tensor::copy).collect::<Vec<_>>();
                let out = checked_forward(&proxies, || {
                    crate::amp::autocast(autocast, || graph_function(&proxies))
                })?;
                graph_spec.check(&out)?;
                vjp(&out, &proxies, g, true)
            })
        },
    )
}

#[derive(Clone, Debug)]
struct ModuleState {
    buffers: Vec<(String, Tensor)>,
    rng: Vec<(String, RngState)>,
    modes: Vec<(String, bool)>,
}
impl ModuleState {
    fn capture(model: &impl Module) -> Result<Self> {
        let mut seen = HashSet::new();
        let mut buffers = Vec::new();
        for (name, tensor) in model.named_buffers() {
            if !seen.insert(name.clone()) || !tensor.is_leaf() || tensor.requires_grad() {
                return Err(Error::InvalidArgument(
                    "checkpoint module needs unique named non-differentiable leaf buffers".into(),
                ));
            }
            buffers.push((name, tensor.detach().copy()));
        }
        Ok(Self {
            buffers,
            rng: model.rng_states(),
            modes: model.named_mode_states(),
        })
    }
    fn apply(&self, model: &mut impl Module) -> Result<()> {
        let current = model.named_buffers();
        let expected: BTreeMap<_, _> = self.buffers.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let names = current
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<HashSet<_>>();
        if current.len() != expected.len()
            || names.len() != current.len()
            || current.iter().any(|(n, t)| {
                expected.get(n.as_str()).is_none_or(|s| {
                    s.shape() != t.shape()
                        || s.dtype() != t.dtype()
                        || !t.is_leaf()
                        || t.requires_grad()
                        || t.strides()
                            .iter()
                            .zip(t.shape())
                            .any(|(&stride, dim)| stride == 0 && dim > 1)
                })
            })
        {
            return Err(Error::Autograd(
                "checkpoint module changed its buffer schema".into(),
            ));
        }
        model.validate_rng_states(&self.rng)?;
        model.validate_mode_states(&self.modes)?;
        model.load_mode_states(&self.modes)?;
        for (name, tensor) in current {
            let saved = expected[name.as_str()];
            let same = match tensor.dtype() {
                DType::I64 => tensor.data_i64()? == saved.data_i64()?,
                DType::Bool => tensor.data_bool()? == saved.data_bool()?,
                _ => tensor
                    .data()
                    .iter()
                    .zip(saved.data())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            };
            if !same {
                tensor.assign_tensor(saved)?;
            }
        }
        model.load_rng_states(&self.rng)
    }
}
struct RestoreModule<M: Module> {
    module: Rc<RefCell<M>>,
    state: ModuleState,
    armed: bool,
}
impl<M: Module> RestoreModule<M> {
    fn restore(&mut self) -> Result<()> {
        let result = self.state.apply(
            &mut *self
                .module
                .try_borrow_mut()
                .map_err(|_| Error::Autograd("checkpoint module is still borrowed".into()))?,
        );
        if result.is_ok() {
            self.armed = false;
        }
        result
    }
}
impl<M: Module> Drop for RestoreModule<M> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.restore();
        }
    }
}
fn replay_module<M: Module + 'static, T>(
    module: Rc<RefCell<M>>,
    before: &ModuleState,
    run: impl FnOnce(&M) -> Result<T>,
) -> Result<T> {
    let current = ModuleState::capture(
        &*module
            .try_borrow()
            .map_err(|_| Error::Autograd("checkpoint module is already borrowed".into()))?,
    )?;
    let mut guard = RestoreModule {
        module: module.clone(),
        state: current,
        armed: true,
    };
    let result = (|| {
        before.apply(
            &mut *module
                .try_borrow_mut()
                .map_err(|_| Error::Autograd("checkpoint module is already borrowed".into()))?,
        )?;
        let model = module
            .try_borrow()
            .map_err(|_| Error::Autograd("checkpoint module is already borrowed".into()))?;
        run(&*model)
    })();
    let restored = guard.restore();
    match (result, restored) {
        (Err(error), _) => Err(error),
        (_, Err(error)) => Err(error),
        (Ok(value), Ok(())) => Ok(value),
    }
}

/// Stateful module checkpointing preserves forward RNG, buffers and mode during
/// replay, then restores their state as it was immediately before recomputation.
/// Custom modules must expose all state. Mutable buffers used as constants in a
/// derivative graph need independent `detach().copy()` snapshots in forward.
pub fn checkpoint_module<M: Module + 'static>(
    module: Rc<RefCell<M>>,
    input: &Tensor,
    options: CheckpointOptions,
) -> Result<Tensor> {
    if !is_grad_enabled() {
        return module
            .try_borrow()
            .map_err(|_| Error::Autograd("checkpoint module is already borrowed".into()))?
            .forward(input);
    }
    let parameters = {
        let model = module
            .try_borrow()
            .map_err(|_| Error::Autograd("checkpoint module is already borrowed".into()))?;
        model.validate_initialized()?;
        let mut seen = HashSet::new();
        model
            .parameters()
            .into_iter()
            .filter(|p| seen.insert(p.id()))
            .collect::<Vec<_>>()
    };
    let mut parents = vec![input.clone()];
    parents.extend(parameters);
    if !parents.iter().any(Tensor::requires_grad) {
        return module.borrow().forward(input);
    }
    let versions = parents.iter().map(Tensor::version).collect::<Vec<_>>();
    let autocast = crate::amp::autocast_config();
    let before = Rc::new(ModuleState::capture(&*module.borrow())?);
    let mut forward_guard = RestoreModule {
        module: module.clone(),
        state: (*before).clone(),
        armed: true,
    };
    let output = no_grad(|| module.borrow().forward(input))?;
    unchanged(&parents, &versions)?;
    validate_parameters(&*module.borrow(), &parents[1..])?;
    let data = output.data();
    let spec = Rc::new(OutputSpec::capture(&output, options, &data)?);
    let numeric_module = module.clone();
    let graph_module = module;
    let numeric_before = before.clone();
    let graph_before = before;
    let numeric_parents = parents.clone();
    let graph_parents = parents.clone();
    let numeric_spec = spec.clone();
    let graph_spec = spec;
    let result = Tensor::operation_with_optional_vjp(
        data,
        output.shape(),
        output.dtype(),
        parents,
        move |g| {
            replay_module(numeric_module.clone(), &numeric_before, |model| {
                enable_grad(|| {
                    let replay_input = copies(&numeric_parents[..1])?.remove(0);
                    validate_parameters(model, &numeric_parents[1..])?;
                    let mut replay_parents = vec![replay_input.clone()];
                    replay_parents.extend(numeric_parents[1..].iter().cloned());
                    let out = checked_forward(&replay_parents, || {
                        crate::amp::autocast(autocast, || model.forward(&replay_input))
                    })?;
                    validate_parameters(model, &numeric_parents[1..])?;
                    numeric_spec.check(&out)?;
                    Ok(vjp(&out, &replay_parents, &numeric_spec.seed(g)?, false)?
                        .iter()
                        .map(|t| t.as_ref().map(Tensor::data))
                        .collect())
                })
            })
        },
        move |g| {
            replay_module(graph_module.clone(), &graph_before, |model| {
                enable_grad(|| {
                    let proxy = graph_parents[0].copy();
                    validate_parameters(model, &graph_parents[1..])?;
                    let mut targets = vec![proxy.clone()];
                    targets.extend(graph_parents[1..].iter().cloned());
                    let out = checked_forward(&targets, || {
                        crate::amp::autocast(autocast, || model.forward(&proxy))
                    })?;
                    validate_parameters(model, &graph_parents[1..])?;
                    graph_spec.check(&out)?;
                    vjp(&out, &targets, g, true)
                })
            })
        },
    );
    if result.is_ok() {
        forward_guard.armed = false;
    }
    result
}

fn validate_parameters(model: &impl Module, expected: &[Tensor]) -> Result<()> {
    let mut seen = HashSet::new();
    let current = model
        .parameters()
        .into_iter()
        .filter(|t| seen.insert(t.id()))
        .collect::<Vec<_>>();
    if current.len() != expected.len()
        || current.iter().zip(expected).any(|(a, b)| a.id() != b.id())
    {
        return Err(Error::Autograd(
            "checkpoint module replaced or reordered parameters after forward".into(),
        ));
    }
    Ok(())
}

/// Wrap any Module while retaining the same parameter identities and state APIs.
#[derive(Debug)]
pub struct CheckpointModule<M: Module + 'static> {
    inner: Rc<RefCell<M>>,
    options: CheckpointOptions,
}
impl<M: Module + 'static> CheckpointModule<M> {
    pub fn new(module: M) -> Self {
        Self::with_options(module, CheckpointOptions::default())
    }
    pub fn with_options(module: M, options: CheckpointOptions) -> Self {
        Self {
            inner: Rc::new(RefCell::new(module)),
            options,
        }
    }
    pub fn from_shared(inner: Rc<RefCell<M>>, options: CheckpointOptions) -> Self {
        Self { inner, options }
    }
    pub fn shared(&self) -> Rc<RefCell<M>> {
        self.inner.clone()
    }
    pub fn inner(&self) -> Ref<'_, M> {
        self.inner.borrow()
    }
    pub fn inner_mut(&self) -> RefMut<'_, M> {
        self.inner.borrow_mut()
    }
}
impl<M: Module + 'static> Module for CheckpointModule<M> {
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        self.inner
            .try_borrow()
            .map_err(|_| Error::Autograd("checkpoint module is already borrowed".into()))?
            .apply_dtype_preference(dtype)
    }
    fn validate_initialized(&self) -> Result<()> {
        self.inner
            .try_borrow()
            .map_err(|_| Error::Autograd("checkpoint module is already borrowed".into()))?
            .validate_initialized()
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.inner.borrow().validate_state_dict(state)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        checkpoint_module(self.inner.clone(), input, self.options)
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.inner
            .try_borrow()
            .map_err(|_| Error::Autograd("checkpoint module is already borrowed".into()))?
            .forward_with_state(input, state)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.inner.borrow().parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner.borrow().named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner.borrow().named_buffers()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.inner.borrow().rng_states()
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.inner.borrow().validate_rng_states(states)
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.inner.borrow().load_rng_states(states)
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.inner.borrow().named_mode_states()
    }
    fn validate_mode_states(&self, states: &[(String, bool)]) -> Result<()> {
        self.inner.borrow().validate_mode_states(states)
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.inner.borrow_mut().load_mode_states(states)
    }
    fn train(&mut self) {
        self.inner.borrow_mut().train();
    }
    fn eval(&mut self) {
        self.inner.borrow_mut().eval();
    }
    fn is_training(&self) -> bool {
        self.inner.borrow().is_training()
    }
}
