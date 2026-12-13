use super::*;

struct Request {
    input: OwnedTensor,
    input_grad: bool,
    execution: Execution,
    budget: usize,
}

type Worker = (Sender<Request>, Receiver<Result<OwnedTensor>>);

pub(super) struct Replicas {
    tensors: Vec<(String, u64, u64)>,
    modes: Vec<(String, bool)>,
    layouts: Vec<StepMode>,
    rng: Vec<(String, RngState)>,
    workers: Vec<Worker>,
}

fn start<M: Module, F: Fn() -> Result<M> + Send + Sync + 'static>(
    factory: Arc<F>,
    state: Arc<ReplicaState>,
    rank: usize,
) -> Result<Worker> {
    let (send, requests) = mpsc::channel::<Request>();
    let (response, receive) = mpsc::channel();
    thread::Builder::new().spawn(move || {
        let model = match make_replica(|| factory(), &state, rank) {
            Ok((model, _)) => model,
            Err(error) => {
                let _ = response.send(Err(error));
                return;
            }
        };
        drop(state);
        for request in requests {
            let result = cpu::with_thread_budget(request.budget, || {
                let x = request.input.into_tensor()?;
                x.set_requires_grad(request.input_grad)?;
                let y = request.execution.forward(&model, &x, false)?;
                OwnedTensor::from_tensor(&y)
            });
            if response.send(result).is_err() {
                break;
            }
        }
    })?;
    Ok((send, receive))
}

impl Replicas {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let batch = input.shape()[0];
        let n = self.workers.len();
        let budget = (cpu::num_threads() / n).max(1);
        let execution = Execution::current();
        let mut first = 0;
        for (rank, (sender, response)) in self.workers.iter().enumerate() {
            let len = batch / n + usize::from(rank < batch % n);
            let request = Request {
                input: OwnedTensor::from_tensor(&input.narrow(0, first, len)?)?,
                input_grad: input.requires_grad(),
                execution,
                budget,
            };
            if sender.send(request).is_err() {
                return Err(response
                    .recv()
                    .ok()
                    .and_then(Result::err)
                    .unwrap_or_else(|| failure("DataParallel inference worker exited")));
            }
            first += len;
        }
        let outputs = self
            .workers
            .iter()
            .map(|(_, response)| {
                response
                    .recv()
                    .map_err(|_| failure("DataParallel inference worker exited"))?
            })
            .collect::<Result<_>>()?;
        OwnedTensor::gather_batch(outputs)
    }
}

pub(super) fn forward<M: Module, F: Fn() -> Result<M> + Send + Sync + 'static>(
    cache: &mut Option<Replicas>,
    module: &M,
    input: &Tensor,
    n: usize,
    factory: &Arc<F>,
    layouts: Vec<StepMode>,
) -> Result<Tensor> {
    let named = module.named_parameters();
    let tensors = named
        .iter()
        .chain(&module.named_buffers())
        .map(|(name, t)| (name.clone(), t.cache_identity(), t.version()))
        .collect::<Vec<_>>();
    let modes = module.named_mode_states();
    let rng = module.rng_states();
    if cache.as_ref().is_none_or(|r| {
        r.workers.len() != n
            || tensors != r.tensors
            || modes != r.modes
            || rng != r.rng
            || layouts != r.layouts
    }) {
        let trainable = super::super::distributed::named_trainable(module, &named)?;
        let state = Arc::new(ReplicaState::capture(
            module,
            named,
            &trainable,
            layouts.clone(),
        )?);
        let workers = (0..n)
            .map(|rank| start(factory.clone(), state.clone(), rank))
            .collect::<Result<_>>()?;
        *cache = Some(Replicas {
            tensors,
            modes,
            layouts,
            rng,
            workers,
        });
    }
    let output = cache
        .as_ref()
        .expect("initialized inference replicas")
        .forward(input);
    if output.is_err() {
        cache.take();
    }
    output
}
