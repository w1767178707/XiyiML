use super::Module;
use crate::{
    DType, Error, Result, Tensor,
    random::{Rng, RngState},
    safetensors::{self, SafeTensors},
};
use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
    thread,
};

type Gradients = Vec<Option<Vec<f64>>>;
type Backward = (Vec<f64>, Sender<Result<Gradients>>);

fn failure(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

struct Output {
    shape: Vec<usize>,
    dtype: DType,
    data: Vec<f64>,
    track: bool,
    buffers: Option<Vec<u8>>,
    rng: Vec<(String, RngState)>,
}
#[derive(Clone)]
struct ReplicaState {
    weights: Vec<u8>,
    modes: Vec<(String, bool)>,
    rng: Vec<(String, RngState)>,
    flags: Vec<(String, bool)>,
    schema: String,
    autocast: crate::amp::AutocastConfig,
}
struct Shard {
    shape: Vec<usize>,
    dtype: DType,
    data: Vec<f64>,
    track: bool,
    input_grad: bool,
    rank: usize,
}

fn archive(tensors: Vec<(String, Tensor)>) -> Result<Vec<u8>> {
    safetensors::encode(&SafeTensors::new(tensors, BTreeMap::new())?)
}

fn worker<M: Module>(
    factory: impl Fn() -> Result<M>,
    state: &ReplicaState,
    shard: Shard,
    ready: Sender<Result<Output>>,
    requests: Receiver<Backward>,
) {
    let build = || -> Result<_> {
        let mut model = factory()?;
        let weights = safetensors::decode(&state.weights)?;
        for (name, tensor) in model
            .named_parameters()
            .into_iter()
            .chain(model.named_buffers())
        {
            if let Some(target) = weights.tensors.get(&name)
                && tensor.dtype().is_floating()
                && target.dtype().is_floating()
            {
                tensor.to_dtype_in_place(target.dtype())?;
            }
        }
        weights.restore_model(&model)?;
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
        let mut rng = state.rng.clone();
        if shard.rank != 0 {
            for (_, stream) in &mut rng {
                stream.state =
                    Rng::new(stream.state ^ (shard.rank as u64).wrapping_mul(0x9e3779b97f4a7c15))
                        .next_u64();
                stream.spare = None;
            }
        }
        model.load_rng_states(&rng)?;
        let x = Tensor::new_with_dtype(shard.data, shard.shape, shard.dtype)?;
        x.set_requires_grad(shard.input_grad)?;
        let mut parents = vec![x.clone()];
        parents.extend(model.trainable_parameters()?);
        let y = crate::amp::autocast(state.autocast, || {
            crate::tensor::set_grad_enabled(shard.track, || model.forward(&x))
        })?;
        if !y.dtype().is_floating() {
            return Err(failure("DataParallel expects a floating output"));
        }
        let result = Output {
            shape: y.shape(),
            dtype: y.dtype(),
            data: y.data(),
            track: y.requires_grad(),
            buffers: if shard.rank == 0 && !model.named_buffers().is_empty() {
                Some(archive(model.named_buffers())?)
            } else {
                None
            },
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
/// are copied to replicas. The first active replica supplies updated buffers and
/// RNG state. Pass floating batched input and return one floating tensor.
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
    module.validate_initialized()?;
    let shape = input.shape();
    if workers == 0 || shape.is_empty() || !input.dtype().is_floating() {
        return Err(failure(
            "DataParallel requires at least one worker and floating batched input",
        ));
    }
    let batch = shape[0];
    if workers == 1 || batch <= 1 {
        return module.forward(input);
    }
    let n = batch.min(workers);
    let trainable = module.trainable_parameters()?;
    let named = module.named_parameters();
    let flags = named
        .iter()
        .map(|(name, p)| (name.clone(), p.requires_grad()))
        .collect();
    let state = Arc::new(ReplicaState {
        schema: super::distributed::schema(&named),
        autocast: crate::amp::autocast_config(),
        weights: archive(named.into_iter().chain(module.named_buffers()).collect())?,
        modes: module.named_mode_states(),
        rng: module.rng_states(),
        flags,
    });
    let stride = input.numel() / batch;
    let values = input.data();
    let mut start = 0;
    let mut handles = Vec::new();
    for rank in 0..n {
        let len = batch / n + usize::from(rank < batch % n);
        let mut dims = shape.clone();
        dims[0] = len;
        let shard = Shard {
            shape: dims,
            dtype: input.dtype(),
            data: values[start * stride..(start + len) * stride].to_vec(),
            track: crate::tensor::is_grad_enabled(),
            input_grad: input.requires_grad(),
            rank,
        };
        start += len;
        let replica = Arc::clone(&factory);
        let shared = Arc::clone(&state);
        let (tx, rx) = mpsc::channel();
        let (send, recv) = mpsc::channel();
        thread::Builder::new().spawn(move || worker(|| replica(), &shared, shard, tx, recv))?;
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
    let first = &outputs[0].0;
    let dtype = first.dtype;
    let scalar = first.shape.is_empty();
    let mut dims = if scalar { vec![0] } else { first.shape.clone() };
    dims[0] = 0;
    let mut values = Vec::new();
    let mut any_grad = false;
    for (y, _, _) in &outputs {
        if y.dtype != dtype
            || y.shape.is_empty() != scalar
            || (!scalar && y.shape[1..] != dims[1..])
        {
            return Err(failure(
                "replica outputs must have matching dtype, rank and trailing dimensions",
            ));
        }
        dims[0] = dims[0]
            .checked_add(y.shape.first().copied().unwrap_or(1))
            .ok_or_else(|| failure("gathered dimension overflow"))?;
        values.extend_from_slice(&y.data);
        any_grad |= y.track;
    }
    module.validate_rng_states(&first.rng)?;
    if let Some(bytes) = &first.buffers {
        let buffers = safetensors::decode(bytes)?
            .tensors
            .into_iter()
            .collect::<Vec<_>>();
        crate::checkpoint::restore_named_tensors(&module.named_buffers(), &buffers)?;
    }
    if !first.rng.is_empty() {
        module.load_rng_states(&first.rng)?;
    }
    if !any_grad {
        return Tensor::new_with_dtype(values, dims, dtype);
    }
    let workers = outputs
        .into_iter()
        .map(|(y, send, input_len)| (y.data.len(), input_len, y.track, send))
        .collect::<Vec<_>>();
    let mut parents = vec![input.clone()];
    parents.extend(trainable);
    let parent_count = parents.len();
    Tensor::operation_with_optional_vjp(
        values,
        dims,
        dtype,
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
    )
}

/// Reusable CPU replica factory. Optimizers bind to `module.parameters()`.
pub struct DataParallel<M, F> {
    pub module: M,
    workers: usize,
    factory: Arc<F>,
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
    pub fn new(module: M, workers: usize, factory: F) -> Result<Self> {
        if workers == 0 {
            return Err(failure("DataParallel workers must be positive"));
        }
        Ok(Self {
            module,
            workers,
            factory: Arc::new(factory),
        })
    }
}
impl<M: Module, F: Fn() -> Result<M> + Send + Sync + 'static> Module for DataParallel<M, F> {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        data_parallel_shared(&self.module, x, self.workers, Arc::clone(&self.factory))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.module.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.module.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.module.named_buffers()
    }
    fn validate_initialized(&self) -> Result<()> {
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
