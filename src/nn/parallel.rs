use super::{Module, StepMode};
use crate::{
    Error, Result, Tensor,
    cpu::{self, LinearPrecision},
    data::OwnedTensor,
    random::{Rng, RngState},
};
use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, Sender},
    },
    thread,
};

mod inference;

type Gradients = Vec<Option<Vec<f64>>>;
type Backward = (Vec<f64>, Sender<Result<Gradients>>);

fn failure(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

struct Output {
    data: OwnedTensor,
    track: bool,
    updates: Vec<(String, OwnedTensor)>,
    rng: Vec<(String, RngState)>,
}
struct ReplicaState {
    weights: Vec<(String, OwnedTensor)>,
    modes: Vec<(String, bool)>,
    layouts: Vec<StepMode>,
    rng: Vec<(String, RngState)>,
    flags: Vec<(String, bool)>,
    schema: String,
    trainable_names: Vec<String>,
}
#[derive(Clone, Copy)]
struct Execution {
    autocast: crate::amp::AutocastConfig,
    linear: LinearPrecision,
    matmul: cpu::MatmulPrecision,
    single_vjp: bool,
    attention: super::SdpaBackend,
}
impl Execution {
    fn current() -> Self {
        Self {
            autocast: crate::amp::autocast_config(),
            linear: cpu::linear_precision(),
            matmul: cpu::matmul_precision(),
            single_vjp: cpu::single_vjp(),
            attention: super::sdpa_backend(),
        }
    }
    fn forward(&self, model: &impl Module, x: &Tensor, track: bool) -> Result<Tensor> {
        cpu::with_single_vjp(self.single_vjp, || {
            cpu::with_linear_precision(self.linear, || {
                cpu::with_matmul_precision(self.matmul, || {
                    super::with_sdpa_backend(self.attention, || {
                        crate::amp::autocast(self.autocast, || {
                            crate::tensor::set_grad_enabled(track, || model.forward(x))
                        })
                    })
                })
            })
        })
    }
}
struct Shard {
    data: OwnedTensor,
    track: bool,
    input_grad: bool,
    rank: usize,
}

impl ReplicaState {
    fn capture(
        module: &impl Module,
        named: Vec<(String, Tensor)>,
        trainable: &[(String, Tensor)],
        layouts: Vec<StepMode>,
    ) -> Result<Self> {
        let flags = named
            .iter()
            .map(|(name, p)| (name.clone(), p.requires_grad()))
            .collect();
        Ok(Self {
            schema: super::distributed::schema(&named),
            trainable_names: trainable.iter().map(|(name, _)| name.clone()).collect(),
            weights: snapshot(named.into_iter().chain(module.named_buffers()).collect())?,
            modes: module.named_mode_states(),
            layouts,
            rng: module.rng_states(),
            flags,
        })
    }
}
fn snapshot(tensors: Vec<(String, Tensor)>) -> Result<Vec<(String, OwnedTensor)>> {
    tensors
        .into_iter()
        .map(|(name, t)| Ok((name, OwnedTensor::from_tensor(&t)?)))
        .collect()
}

fn replica_rng(streams: &[(String, RngState)], rank: usize) -> Vec<(String, RngState)> {
    let mut rng = streams.to_vec();
    if rank != 0 {
        for (_, stream) in &mut rng {
            stream.state =
                Rng::new(stream.state ^ (rank as u64).wrapping_mul(0x9e3779b97f4a7c15)).next_u64();
            stream.spare = None;
        }
    }
    rng
}

fn make_replica<M: Module>(
    factory: impl Fn() -> Result<M>,
    state: &ReplicaState,
    rank: usize,
) -> Result<(M, Vec<Tensor>)> {
    let mut model = factory()?;
    if !state.layouts.is_empty() {
        apply_layouts(&mut model, &mut state.layouts.iter().copied());
        if replica_layouts(&model, true)? != state.layouts {
            return Err(failure(
                "replica time layouts differ from the primary model",
            ));
        }
    }
    let weights = state
        .weights
        .iter()
        .map(|(n, t)| Ok((n.clone(), t.clone().into_tensor()?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    for (name, tensor) in model
        .named_parameters()
        .into_iter()
        .chain(model.named_buffers())
    {
        if let Some(target) = weights.get(&name)
            && tensor.dtype().is_floating()
            && target.dtype().is_floating()
        {
            tensor.to_dtype_in_place(target.dtype())?;
        }
    }
    model.load_state_dict(&weights)?;
    model.load_mode_states(&state.modes)?;
    let parameters = model.named_parameters();
    if parameters.len() != state.flags.len() {
        return Err(failure("replica parameter schema differs"));
    }
    for ((name, t), (expected, flag)) in parameters.iter().zip(&state.flags) {
        if name != expected {
            return Err(failure("replica parameter registration order differs"));
        }
        t.set_requires_grad(*flag)?;
    }
    if super::distributed::schema(&parameters) != state.schema {
        return Err(failure("replica parameter shapes or ties differ"));
    }
    let rng = replica_rng(&state.rng, rank);
    model.load_rng_states(&rng)?;
    let trainable = super::distributed::named_trainable(&model, &parameters)?;
    if !trainable
        .iter()
        .map(|(n, _)| n)
        .eq(state.trainable_names.iter())
    {
        return Err(failure("replica trainable registration differs"));
    }
    Ok((model, trainable.into_iter().map(|(_, p)| p).collect()))
}

fn worker<M: Module>(
    factory: impl Fn() -> Result<M>,
    state: Arc<ReplicaState>,
    execution: Execution,
    shard: Shard,
    ready: Sender<Result<Output>>,
    requests: Receiver<Backward>,
) {
    let build = || -> Result<_> {
        let (model, trainable) = make_replica(factory, &state, shard.rank)?;
        let x = shard.data.into_tensor()?;
        x.set_requires_grad(shard.input_grad)?;
        let mut parents = vec![x.clone()];
        parents.extend(trainable);
        let primary = (shard.rank == 0).then(|| {
            model
                .named_parameters()
                .into_iter()
                .chain(model.named_buffers())
                .map(|(name, t)| {
                    let version = t.version();
                    (name, t, version)
                })
                .collect::<Vec<_>>()
        });
        let y = execution.forward(&model, &x, shard.track)?;
        let result = Output {
            data: OwnedTensor::from_tensor(&y)?,
            track: y.requires_grad(),
            updates: snapshot(
                primary
                    .into_iter()
                    .flatten()
                    .filter(|(_, t, v)| t.version() != *v)
                    .map(|(name, t, _)| (name, t))
                    .collect(),
            )?,
            rng: if shard.rank == 0 {
                model.rng_states()
            } else {
                Vec::new()
            },
        };
        Ok((result, y, parents))
    };
    let (result, y, parents) = match build() {
        Ok(result) => result,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    drop(state);
    let track = result.track;
    if ready.send(Ok(result)).is_err() || !track {
        return;
    }
    for (seed, response) in requests {
        for p in &parents {
            p.zero_grad();
        }
        let result = y
            .backward_with_grad(&seed)
            .map(|()| parents.iter().map(Tensor::grad).collect());
        if response.send(result).is_err() {
            break;
        }
    }
}

/// Apply independent module replicas on CPU threads. Input is split on axis
/// zero, outputs are concatenated on axis zero, and scalar outputs are stacked.
/// The factory builds the same initialized architecture and parameter ties as the
/// primary model. Registered parameters, buffers, training modes and RNG state
/// are copied to replicas. The first active replica supplies in-place parameter and buffer updates and
/// RNG state. Pass one batched tensor and return a tensor.
/// Backward sums replica parameter gradients and concatenates input gradients.
/// Each retained first-order graph keeps its participating worker threads alive.
///
/// ```
/// use xiyiml::{Result, Tensor, nn::{Linear, Module, functional}, random::Rng};
/// # fn main() -> Result<()> {
/// let replica = || Linear::new(2, 1, true, &mut Rng::new(7));
/// let model = replica()?;
/// let x = Tensor::ones(&[5, 2])?;
/// let y = functional::data_parallel(&model, &x, 2, replica)?;
/// y.sum()?.backward()?;
/// assert_eq!(model.weight.grad().unwrap(), vec![5.0, 5.0]);
/// # Ok(()) }
/// ```
pub fn data_parallel<M, F>(module: &M, input: &Tensor, workers: usize, factory: F) -> Result<Tensor>
where
    M: Module,
    F: Fn() -> Result<M> + Send + Sync + 'static,
{
    data_parallel_shared(module, input, workers, Arc::new(factory))
}

// Axis zero is split on every call. A time axis there cuts recurrent history,
// and fresh replicas cannot carry live single-step state between calls.
fn replica_layouts(module: &dyn Module, split: bool) -> Result<Vec<StepMode>> {
    fn collect(module: &dyn Module, layouts: &mut Vec<StepMode>, mut split: bool) -> Result<()> {
        if module.training_process_group().is_some() {
            return Err(failure(
                "wrap DataParallel in DistributedDataParallel to synchronize training across ranks",
            ));
        }
        if split && let Some(mode) = module.step_mode() {
            if matches!(mode, StepMode::TimeMajor | StepMode::Single) {
                return Err(failure(
                    "multi-worker DataParallel requires batch-first or time-last sequences",
                ));
            }
            layouts.push(mode);
            split = false;
        }
        for (_, child) in module.named_children() {
            collect(child, layouts, split)?;
        }
        Ok(())
    }
    let mut layouts = Vec::new();
    collect(module, &mut layouts, split)?;
    Ok(layouts)
}

fn apply_layouts(model: &mut dyn Module, layouts: &mut impl Iterator<Item = StepMode>) {
    if let Some(current) = model.step_mode() {
        if let Some(mode) = layouts.next()
            && mode != current
            && model.supports_step_mode(mode)
        {
            model.set_step_mode(mode);
        }
    } else {
        model.visit_step_children(&mut |child| apply_layouts(child, layouts));
    }
}

fn commit_primary(
    module: &dyn Module,
    saved: BTreeMap<String, Tensor>,
    rng: &[(String, RngState)],
) -> Result<()> {
    module.validate_rng_states(rng)?;
    if !saved.is_empty() {
        let targets = module
            .named_parameters()
            .into_iter()
            .chain(module.named_buffers())
            .filter(|(n, _)| saved.contains_key(n))
            .collect::<Vec<_>>();
        let mut candidate = module.state_dict();
        candidate.extend(saved.iter().map(|(n, t)| (n.clone(), t.clone())));
        module.validate_state_dict(&candidate)?;
        crate::checkpoint::restore_named_tensors(&targets, &saved.into_iter().collect::<Vec<_>>())?;
    }
    if !rng.is_empty() {
        module.load_rng_states(rng)?;
    }
    Ok(())
}

/// Split a batch as in [data_parallel], retaining a single differentiable
/// CPU graph across all shards. Each shard runs sequentially through
/// [Module::forward_with_state] with private buffers and RNG streams. Shared
/// parameters stay connected to their original graph, so higher derivatives
/// work when all participating operations have graph backward rules.
/// Only the first shard commits buffer and stream updates after gathering.
/// Hooks must respect the functional state contract and avoid parameter writes.
pub fn data_parallel_higher(module: &dyn Module, input: &Tensor, workers: usize) -> Result<Tensor> {
    replica_layouts(module, workers > 1)?;
    module.validate_initialized()?;
    let Some(&batch) = input.shape_ref().first().filter(|_| workers != 0) else {
        return Err(failure(
            "DataParallel requires at least one worker and a batched input",
        ));
    };
    crate::autograd::with_forward_state(module, None, || {
        if workers == 1 || batch <= 1 {
            return module.forward(input);
        }
        let n = batch.min(workers);
        let streams = module.rng_states();
        let mut primary = None;
        let mut outputs = Vec::with_capacity(n);
        let mut start = 0;
        for rank in 0..n {
            let len = batch / n + usize::from(rank < batch % n);
            let shard = input.narrow(0, start, len)?;
            let call = crate::func::functional_call_with_rng(
                module,
                &BTreeMap::new(),
                &shard,
                false,
                &replica_rng(&streams, rank),
            )?;
            if rank == 0 {
                // Functional buffer copies start at version zero. Avoid replacing
                // untouched live buffers, which would invalidate earlier graphs.
                let updates = call
                    .buffers
                    .into_iter()
                    .filter(|(_, buffer)| buffer.version() != 0)
                    .collect();
                primary = Some((updates, call.rng_states));
            }
            outputs.push(call.output);
            start += len;
        }
        if outputs.iter().any(|out| out.dtype() != outputs[0].dtype()) {
            return Err(failure("replica output dtypes differ"));
        }
        let gathered = if outputs[0].ndim() == 0 {
            Tensor::stack(&outputs, 0)?
        } else {
            Tensor::concat(&outputs, 0)?
        };
        let (updates, rng) = primary.expect("non-empty replica set");
        commit_primary(module, updates, &rng)?;
        Ok(gathered)
    })
}

fn data_parallel_shared<M, F>(
    module: &M,
    input: &Tensor,
    workers: usize,
    factory: Arc<F>,
) -> Result<Tensor>
where
    M: Module,
    F: Fn() -> Result<M> + Send + Sync + 'static,
{
    let layouts = replica_layouts(module, workers > 1)?;
    module.validate_initialized()?;
    let shape = input.shape();
    if workers == 0 || shape.is_empty() {
        return Err(failure(
            "DataParallel requires at least one worker and a batched input",
        ));
    }
    let batch = shape[0];
    if workers == 1 || batch <= 1 {
        return module.forward(input);
    }
    let n = batch.min(workers);
    let named = module.named_parameters();
    let trainable = super::distributed::named_trainable(module, &named)?;
    let state = Arc::new(ReplicaState::capture(module, named, &trainable, layouts)?);
    let execution = Execution::current();
    let stride = input.numel() / batch;
    let thread_budget = (cpu::num_threads() / n).max(1);
    let mut start = 0;
    let mut handles = Vec::new();
    for rank in 0..n {
        let len = batch / n + usize::from(rank < batch % n);
        let shard = Shard {
            data: OwnedTensor::from_tensor(&input.detach().narrow(0, start, len)?)?,
            track: crate::tensor::is_grad_enabled(),
            input_grad: input.requires_grad(),
            rank,
        };
        start += len;
        let replica = Arc::clone(&factory);
        let shared = Arc::clone(&state);
        let (tx, rx) = mpsc::channel();
        let (send, recv) = mpsc::channel();
        thread::Builder::new().spawn(move || {
            cpu::with_thread_budget(thread_budget, || {
                worker(|| replica(), shared, execution, shard, tx, recv)
            })
        })?;
        handles.push((rx, send, len * stride));
    }
    let mut outputs = Vec::new();
    for (rx, send, input_len) in handles {
        outputs.push((
            rx.recv()
                .map_err(|_| failure("DataParallel forward worker exited"))??,
            send,
            input_len,
        ));
    }
    let mut data = Vec::with_capacity(n);
    let mut workers = Vec::with_capacity(n);
    let mut primary = None;
    let mut any_grad = false;
    for (rank, (y, send, input_len)) in outputs.into_iter().enumerate() {
        if rank == 0 {
            primary = Some((y.updates, y.rng));
        }
        any_grad |= y.track;
        workers.push((y.data.numel(), input_len, y.track, send));
        data.push(y.data);
    }
    let gathered = OwnedTensor::gather_batch(data)?;
    let (updates, rng) = primary.expect("non-empty replica set");
    let saved = updates
        .into_iter()
        .map(|(n, t)| Ok((n, t.into_tensor()?)))
        .collect::<Result<_>>()?;
    commit_primary(module, saved, &rng)?;
    if !any_grad {
        return Ok(gathered);
    }
    let mut parents = vec![input.clone()];
    parents.extend(trainable.into_iter().map(|(_, p)| p));
    let parent_count = parents.len();
    Ok(gathered.with_optional_vjp(
        parents,
        move |g| {
            let mut sent = Vec::new();
            let mut start = 0;
            for (output_len, input_len, track, send) in &workers {
                let end = start + output_len;
                let receive = if *track {
                    let (reply, receive) = mpsc::channel();
                    send.send((g[start..end].to_vec(), reply))
                        .map_err(|_| failure("DataParallel backward worker exited"))?;
                    Some(receive)
                } else {
                    None
                };
                sent.push((*input_len, receive));
                start = end;
            }
            let mut result: Gradients = vec![None; parent_count];
            let mut input_gradient = Vec::new();
            let mut used_input = false;
            for (input_len, receive) in sent {
                let mut gradients = match receive {
                    Some(rx) => rx
                        .recv()
                        .map_err(|_| failure("DataParallel gradient response lost"))??,
                    None => vec![None; parent_count],
                };
                if gradients.len() != parent_count {
                    return Err(failure("replica trainable parameter schema differs"));
                }
                if let Some(dx) = gradients[0].take() {
                    input_gradient.extend(dx);
                    used_input = true;
                } else {
                    input_gradient.resize(input_gradient.len() + input_len, 0.0);
                }
                for (slot, g) in result.iter_mut().skip(1).zip(gradients.into_iter().skip(1)) {
                    if let Some(g) = g {
                        if let Some(sum) = slot {
                            for (a, b) in sum.iter_mut().zip(g) {
                                *a += b;
                            }
                        } else {
                            *slot = Some(g);
                        }
                    }
                }
            }
            if used_input {
                result[0] = Some(input_gradient);
            }
            Ok(result)
        },
        |_| {
            Err(Error::Autograd(
                "DataParallel supports first-order gradients".into(),
            ))
        },
    ))
}

/// Reusable CPU replica factory. Optimizers bind to `module.parameters()`.
/// Side-effect-free modules may opt in to keeping workers and replicas across
/// no-grad evaluation calls. Changes to registered weights invalidate replicas.
pub struct DataParallel<M, F> {
    pub module: M,
    workers: usize,
    factory: Arc<F>,
    inference: Mutex<Option<inference::Replicas>>,
}
impl<M: fmt::Debug, F> fmt::Debug for DataParallel<M, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DataParallel")
            .field("module", &self.module)
            .field("workers", &self.workers)
            .finish_non_exhaustive()
    }
}
impl<M: Module, F: Fn() -> Result<M> + Send + Sync + 'static> DataParallel<M, F> {
    /// Retain differentiable CPU shards for higher-order gradients.
    /// See [data_parallel_higher] for the functional module requirements.
    pub fn forward_higher(&self, input: &Tensor) -> Result<Tensor> {
        self.inference
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        data_parallel_higher(&self.module, input, self.workers)
    }

    pub fn new(module: M, workers: usize, factory: F) -> Result<Self> {
        if workers == 0 {
            return Err(failure("DataParallel workers must be positive"));
        }
        replica_layouts(&module, false)?;
        Ok(Self {
            module,
            workers,
            factory: Arc::new(factory),
            inference: Mutex::new(None),
        })
    }
}
impl<M: Module, F: Fn() -> Result<M> + Send + Sync + 'static> Module for DataParallel<M, F> {
    fn visit_step_children(&mut self, visit: &mut dyn FnMut(&mut dyn Module)) {
        visit(&mut self.module);
    }
    fn supports_step_mode(&self, mode: StepMode) -> bool {
        self.workers == 1 || matches!(mode, StepMode::BatchFirst | StepMode::TimeLast)
    }
    fn step_mode(&self) -> Option<StepMode> {
        self.module.step_mode()
    }
    fn temporal_memory(&self) -> Option<&dyn super::TemporalMemory> {
        self.module.temporal_memory()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if !crate::tensor::is_grad_enabled()
            && !self.module.is_training()
            && self.module.reusable_inference_replica()
            && let Some(&batch) = x.shape().first()
            && self.workers.min(batch) > 1
        {
            let layouts = replica_layouts(&self.module, true)?;
            self.module.validate_initialized()?;
            return inference::forward(
                &mut self.inference.lock().unwrap_or_else(|p| p.into_inner()),
                &self.module,
                x,
                batch.min(self.workers),
                &self.factory,
                layouts,
            );
        }
        self.inference
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        data_parallel_shared(&self.module, x, self.workers, Arc::clone(&self.factory))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.module.parameters()
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.module.named_children()
    }
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        self.module.apply_dtype_preference(dtype)
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.module.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.module.named_buffers()
    }
    fn validate_initialized(&self) -> Result<()> {
        replica_layouts(&self.module, false)?;
        self.module.validate_initialized()
    }
    fn train(&mut self) {
        self.module.train();
    }
    fn eval(&mut self) {
        self.module.eval();
    }
    fn is_training(&self) -> bool {
        self.module.is_training()
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.module.validate_state_dict(state)
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.module.rng_states()
    }
    fn validate_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.module.validate_rng_states(s)
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.module.load_rng_states(s)
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.module.named_mode_states()
    }
    fn validate_mode_states(&self, s: &[(String, bool)]) -> Result<()> {
        self.module.validate_mode_states(s)
    }
    fn load_mode_states(&mut self, s: &[(String, bool)]) -> Result<()> {
        self.module.load_mode_states(s)
    }
}
