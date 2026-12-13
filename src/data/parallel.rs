//! Worker threads exchange owned buffers, never Rc-backed autograd tensors.
use super::*;
use crate::DType;
use std::{
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
};

#[derive(Clone, Debug, PartialEq)]
pub enum OwnedTensorData {
    F16(Vec<u16>),
    BF16(Vec<u16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}
impl OwnedTensorData {
    fn len(&self) -> usize {
        match self {
            Self::F16(v) | Self::BF16(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }
    fn slice(&self, start: usize, end: usize) -> Self {
        match self {
            Self::F16(v) => Self::F16(v[start..end].to_vec()),
            Self::BF16(v) => Self::BF16(v[start..end].to_vec()),
            Self::F32(v) => Self::F32(v[start..end].to_vec()),
            Self::F64(v) => Self::F64(v[start..end].to_vec()),
            Self::I64(v) => Self::I64(v[start..end].to_vec()),
            Self::Bool(v) => Self::Bool(v[start..end].to_vec()),
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedTensor {
    data: OwnedTensorData,
    shape: Vec<usize>,
}
impl OwnedTensor {
    pub fn new(data: OwnedTensorData, shape: Vec<usize>) -> Result<Self> {
        let count = crate::tensor::elements(&shape)?;
        if count != data.len() {
            return Err(Error::InvalidShape(
                "owned tensor data length differs from shape".into(),
            ));
        }
        Ok(Self { data, shape })
    }
    pub fn from_tensor(tensor: &Tensor) -> Result<Self> {
        let data = match tensor.dtype() {
            DType::F16 => OwnedTensorData::F16(tensor.data_f16_bits()?),
            DType::BF16 => OwnedTensorData::BF16(tensor.data_bf16_bits()?),
            DType::F32 => OwnedTensorData::F32(tensor.with_f32_data(<[f32]>::to_vec)),
            DType::F64 => OwnedTensorData::F64(tensor.data()),
            DType::I64 => OwnedTensorData::I64(tensor.data_i64()?),
            DType::Bool => OwnedTensorData::Bool(tensor.data_bool()?),
        };
        Self::new(data, tensor.shape())
    }
    pub fn into_tensor(self) -> Result<Tensor> {
        match self.data {
            OwnedTensorData::F16(v) => Tensor::from_f16_bits(v, self.shape),
            OwnedTensorData::BF16(v) => Tensor::from_bf16_bits(v, self.shape),
            OwnedTensorData::F32(v) => Tensor::from_f32_values(v, self.shape),
            OwnedTensorData::F64(v) => Tensor::new_with_dtype(v, self.shape, DType::F64),
            OwnedTensorData::I64(v) => Tensor::from_i64(v, self.shape),
            OwnedTensorData::Bool(v) => Tensor::from_bool(v, self.shape),
        }
    }

    /// Concatenate worker outputs on axis zero, stacking scalars into a vector.
    pub(crate) fn gather_batch(parts: Vec<Self>) -> Result<Tensor> {
        let mut parts = parts.into_iter();
        let mut combined = parts
            .next()
            .ok_or_else(|| Error::InvalidShape("empty gather".into()))?;
        let scalar = combined.shape.is_empty();
        if scalar {
            combined.shape.push(1);
        }
        for part in parts {
            if part.shape.is_empty() != scalar
                || (!scalar && part.shape[1..] != combined.shape[1..])
            {
                return Err(Error::InvalidShape(
                    "replica output ranks or trailing dimensions differ".into(),
                ));
            }
            combined.shape[0] = combined.shape[0]
                .checked_add(part.shape.first().copied().unwrap_or(1))
                .ok_or_else(|| Error::InvalidShape("gathered dimension overflow".into()))?;
            match (&mut combined.data, part.data) {
                (OwnedTensorData::F16(a), OwnedTensorData::F16(b))
                | (OwnedTensorData::BF16(a), OwnedTensorData::BF16(b)) => a.extend(b),
                (OwnedTensorData::F32(a), OwnedTensorData::F32(b)) => a.extend(b),
                (OwnedTensorData::F64(a), OwnedTensorData::F64(b)) => a.extend(b),
                (OwnedTensorData::I64(a), OwnedTensorData::I64(b)) => a.extend(b),
                (OwnedTensorData::Bool(a), OwnedTensorData::Bool(b)) => a.extend(b),
                _ => {
                    return Err(Error::InvalidArgument(
                        "replica output dtypes differ".into(),
                    ));
                }
            }
        }
        combined.into_tensor()
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub(crate) fn numel(&self) -> usize {
        self.data.len()
    }
    pub fn data(&self) -> &OwnedTensorData {
        &self.data
    }
    pub fn dtype(&self) -> DType {
        match self.data {
            OwnedTensorData::F16(_) => DType::F16,
            OwnedTensorData::BF16(_) => DType::BF16,
            OwnedTensorData::F32(_) => DType::F32,
            OwnedTensorData::F64(_) => DType::F64,
            OwnedTensorData::I64(_) => DType::I64,
            OwnedTensorData::Bool(_) => DType::Bool,
        }
    }
    fn row(&self, index: usize) -> Result<Self> {
        let n = self.shape[0];
        if index >= n {
            return Err(Error::InvalidArgument(
                "owned dataset index out of range".into(),
            ));
        }
        let width = self.data.len() / n;
        Self::new(
            self.data.slice(index * width, (index + 1) * width),
            self.shape[1..].to_vec(),
        )
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedSample {
    pub input: OwnedTensor,
    pub target: OwnedTensor,
}
impl OwnedSample {
    pub fn from_sample(sample: &Sample) -> Result<Self> {
        Ok(Self {
            input: OwnedTensor::from_tensor(&sample.input)?,
            target: OwnedTensor::from_tensor(&sample.target)?,
        })
    }
    pub fn into_sample(self) -> Result<Sample> {
        Ok(Sample {
            input: self.input.into_tensor()?,
            target: self.target.into_tensor()?,
        })
    }
}

/// Workers receive a fresh RNG per sample position, so results are independent
/// of worker count, execution order and prefetch timing. Keep get_owned free of
/// unrecorded external state when exact resume is required. Length must remain
/// constant while a loader is active; loaders diagnose observed length changes.
pub trait ThreadDataset: Debug + Send + Sync + 'static {
    fn len(&self) -> usize;
    fn get_owned(&self, index: usize, rng: &mut Rng) -> Result<OwnedSample>;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
/// A portable snapshot of dense tensors, usable from both kinds of loader.
#[derive(Clone, Debug)]
pub struct OwnedTensorDataset {
    inputs: OwnedTensor,
    targets: OwnedTensor,
    length: usize,
}
impl OwnedTensorDataset {
    pub fn new(inputs: OwnedTensor, targets: OwnedTensor) -> Result<Self> {
        if inputs.shape.is_empty()
            || targets.shape.is_empty()
            || inputs.shape[0] != targets.shape[0]
        {
            return Err(Error::InvalidShape(
                "owned dataset tensors require matching sample axes".into(),
            ));
        }
        let length = inputs.shape[0];
        Ok(Self {
            inputs,
            targets,
            length,
        })
    }
    pub fn from_tensors(inputs: &Tensor, targets: &Tensor) -> Result<Self> {
        Self::new(
            OwnedTensor::from_tensor(inputs)?,
            OwnedTensor::from_tensor(targets)?,
        )
    }
    pub fn from_dataset(dataset: &TensorDataset) -> Result<Self> {
        Self::from_tensors(dataset.inputs(), dataset.targets())
    }
    pub fn inputs(&self) -> &OwnedTensor {
        &self.inputs
    }
    pub fn targets(&self) -> &OwnedTensor {
        &self.targets
    }
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
}
impl ThreadDataset for OwnedTensorDataset {
    fn len(&self) -> usize {
        self.length
    }
    fn get_owned(&self, index: usize, _rng: &mut Rng) -> Result<OwnedSample> {
        Ok(OwnedSample {
            input: self.inputs.row(index)?,
            target: self.targets.row(index)?,
        })
    }
}
impl Dataset for OwnedTensorDataset {
    fn len(&self) -> usize {
        self.length
    }
    fn get(&self, index: usize) -> Result<Sample> {
        self.get_owned(index, &mut Rng::new(0))?.into_sample()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ParallelLoaderConfig {
    pub workers: usize,
    pub prefetch_factor: usize,
}
impl Default for ParallelLoaderConfig {
    fn default() -> Self {
        Self {
            workers: 2,
            prefetch_factor: 2,
        }
    }
}
impl ParallelLoaderConfig {
    fn capacity(self) -> Result<usize> {
        if self.workers == 0 || self.prefetch_factor == 0 {
            return Err(Error::InvalidArgument(
                "parallel loader needs positive worker count and prefetch factor".into(),
            ));
        }
        self.workers
            .checked_mul(self.prefetch_factor)
            .filter(|&v| v <= isize::MAX as usize / size_of::<Task>())
            .ok_or_else(|| Error::InvalidArgument("parallel prefetch capacity overflows".into()))
    }
}
/// Only consumed batches are committed. In-flight work is deliberately omitted
/// and recreated with the same sample-position seeds on restore.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParallelDataLoaderState {
    pub loader: DataLoaderState,
    pub seed: u64,
    pub dataset_len: usize,
}
impl ParallelDataLoaderState {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = b"NFPLDR01".to_vec();
        bytes.extend_from_slice(&self.seed.to_le_bytes());
        bytes.extend_from_slice(&(self.dataset_len as u64).to_le_bytes());
        bytes.extend(self.loader.to_bytes());
        bytes
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 49 || &bytes[..8] != b"NFPLDR01" {
            return Err(Error::Format("invalid parallel loader state header".into()));
        }
        let seed = u64::from_le_bytes(bytes[8..16].try_into().expect("checked header"));
        let dataset_len = usize::try_from(u64::from_le_bytes(
            bytes[16..24].try_into().expect("checked header"),
        ))
        .map_err(|_| Error::Format("dataset length exceeds platform capacity".into()))?;
        let loader = DataLoaderState::from_bytes(&bytes[24..])?;
        if loader.indices.iter().any(|&i| i >= dataset_len) {
            return Err(Error::Format(
                "parallel loader index outside saved dataset length".into(),
            ));
        }
        Ok(Self {
            loader,
            seed,
            dataset_len,
        })
    }
}
#[derive(Debug)]
struct Task {
    start: usize,
    indices: Vec<usize>,
    seed: u64,
}
#[derive(Debug)]
struct Completed {
    start: usize,
    result: Result<Vec<OwnedSample>>,
}
#[derive(Debug)]
struct Pool {
    jobs: Option<SyncSender<Task>>,
    results: Option<Receiver<Completed>>,
    cancel: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
    pending: BTreeMap<usize, Result<Vec<OwnedSample>>>,
}
impl Pool {
    fn new<D: ThreadDataset + ?Sized>(
        dataset: Arc<D>,
        config: ParallelLoaderConfig,
    ) -> Result<Self> {
        let capacity = config.capacity()?;
        let (job_tx, job_rx) = mpsc::sync_channel::<Task>(capacity);
        let (result_tx, result_rx) = mpsc::sync_channel::<Completed>(capacity);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut pool = Self {
            jobs: Some(job_tx),
            results: Some(result_rx),
            cancel: cancel.clone(),
            workers: Vec::new(),
            pending: BTreeMap::new(),
        };
        for worker in 0..config.workers {
            let dataset = dataset.clone();
            let jobs = job_rx.clone();
            let results = result_tx.clone();
            let cancel = cancel.clone();
            let handle = thread::Builder::new()
                .name(format!("xiyiml-loader-{worker}"))
                .spawn(move || {
                    while !cancel.load(Ordering::Acquire) {
                        let task = match jobs.lock() {
                            Ok(rx) => rx.recv(),
                            Err(_) => break,
                        };
                        let Ok(task) = task else { break };
                        if cancel.load(Ordering::Acquire) {
                            break;
                        }
                        let result = catch_unwind(AssertUnwindSafe(|| {
                            let mut samples = Vec::with_capacity(task.indices.len());
                            for (offset, &index) in task.indices.iter().enumerate() {
                                if cancel.load(Ordering::Acquire) {
                                    return Err(Error::InvalidArgument(
                                        "parallel loading cancelled".into(),
                                    ));
                                }
                                let ordinal = task.start + offset;
                                let mut mixer = Rng::new(task.seed.wrapping_add(
                                    (ordinal as u64).wrapping_mul(0x9e3779b97f4a7c15),
                                ));
                                samples.push(
                                    dataset.get_owned(index, &mut Rng::new(mixer.next_u64()))?,
                                );
                            }
                            Ok(samples)
                        }))
                        .unwrap_or_else(|_| {
                            Err(Error::InvalidArgument(
                                "parallel dataset worker panicked".into(),
                            ))
                        });
                        if cancel.load(Ordering::Acquire)
                            || results
                                .send(Completed {
                                    start: task.start,
                                    result,
                                })
                                .is_err()
                        {
                            break;
                        }
                    }
                })?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }
    fn submit(&self, task: Task) -> Result<()> {
        self.jobs
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("parallel loader closed".into()))?
            .send(task)
            .map_err(|_| Error::InvalidArgument("parallel loader workers stopped".into()))
    }
    fn receive(&mut self, start: usize) -> Result<Vec<OwnedSample>> {
        if let Some(result) = self.pending.remove(&start) {
            return result;
        }
        loop {
            let completed = self
                .results
                .as_ref()
                .expect("active pool")
                .recv()
                .map_err(|_| {
                    Error::InvalidArgument(
                        "parallel workers disconnected before completing a batch".into(),
                    )
                })?;
            if completed.start == start {
                return completed.result;
            }
            self.pending.insert(completed.start, completed.result);
        }
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.jobs.take();
        self.results.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
fn end_position(state: &DataLoaderState, start: usize) -> Option<usize> {
    let remaining = state.indices.len() - start;
    if remaining == 0 || state.drop_last && remaining < state.batch_size {
        None
    } else {
        Some(
            start
                .saturating_add(state.batch_size)
                .min(state.indices.len()),
        )
    }
}
fn enqueue(pool: &Pool, state: &ParallelDataLoaderState, position: &mut usize) -> Result<()> {
    if let Some(end) = end_position(&state.loader, *position) {
        pool.submit(Task {
            start: *position,
            indices: state.loader.indices[*position..end].to_vec(),
            seed: state.seed,
        })?;
        *position = end;
    }
    Ok(())
}

/// Ordered, bounded worker prefetch. Collation and Tensor reconstruction happen
/// on the caller thread. Drop disconnects both channels and joins workers; it
/// cannot interrupt a user get_owned call that never returns.
#[derive(Debug)]
pub struct ParallelDataLoader<D: ThreadDataset + ?Sized, C: Collate = StackCollate> {
    dataset: Arc<D>,
    config: ParallelLoaderConfig,
    state: ParallelDataLoaderState,
    collate: C,
    pool: Option<Pool>,
    scheduled: usize,
}
impl<D: ThreadDataset + ?Sized> ParallelDataLoader<D, StackCollate> {
    pub fn new(
        dataset: Arc<D>,
        batch: BatchConfig,
        parallel: ParallelLoaderConfig,
    ) -> Result<Self> {
        if batch.shuffle {
            Self::with_sampler(
                dataset,
                batch,
                parallel,
                &RandomSampler::default(),
                StackCollate,
            )
        } else {
            Self::with_sampler(dataset, batch, parallel, &SequentialSampler, StackCollate)
        }
    }
}
impl<D: ThreadDataset + ?Sized, C: Collate> ParallelDataLoader<D, C> {
    pub fn with_sampler(
        dataset: Arc<D>,
        batch: BatchConfig,
        parallel: ParallelLoaderConfig,
        sampler: &impl Sampler,
        collate: C,
    ) -> Result<Self> {
        batch.validate()?;
        parallel.capacity()?;
        let indices = sampler.sample(dataset.len(), &mut Rng::new(batch.seed))?;
        Self::from_indices(dataset, indices, batch, parallel, collate)
    }
    pub fn from_indices(
        dataset: Arc<D>,
        indices: Vec<usize>,
        batch: BatchConfig,
        parallel: ParallelLoaderConfig,
        collate: C,
    ) -> Result<Self> {
        batch.validate()?;
        parallel.capacity()?;
        let state = ParallelDataLoaderState {
            loader: DataLoaderState {
                indices,
                position: 0,
                batch_size: batch.batch_size,
                drop_last: batch.drop_last,
            },
            seed: batch.seed,
            dataset_len: dataset.len(),
        };
        Self::validate_state(&*dataset, &state)?;
        let (pool, scheduled) = Self::start(dataset.clone(), &state, parallel)?;
        Ok(Self {
            dataset,
            config: parallel,
            state,
            collate,
            pool,
            scheduled,
        })
    }
    fn validate_state(dataset: &D, state: &ParallelDataLoaderState) -> Result<()> {
        if state.loader.position > state.loader.indices.len()
            || state.loader.batch_size == 0
            || state.dataset_len != dataset.len()
            || state.loader.indices.iter().any(|&i| i >= state.dataset_len)
        {
            return Err(Error::InvalidArgument(
                "invalid parallel loader cursor, batch size, dataset length or indices".into(),
            ));
        }
        Ok(())
    }
    fn start(
        dataset: Arc<D>,
        state: &ParallelDataLoaderState,
        config: ParallelLoaderConfig,
    ) -> Result<(Option<Pool>, usize)> {
        let mut scheduled = state.loader.position;
        if end_position(&state.loader, scheduled).is_none() {
            return Ok((None, scheduled));
        }
        let pool = Pool::new(dataset, config)?;
        for _ in 0..config.capacity()? {
            enqueue(&pool, state, &mut scheduled)?;
        }
        Ok((Some(pool), scheduled))
    }
    pub fn state_dict(&self) -> ParallelDataLoaderState {
        self.state.clone()
    }
    pub fn load_state_dict(&mut self, state: &ParallelDataLoaderState) -> Result<()> {
        Self::validate_state(&*self.dataset, state)?;
        let (pool, scheduled) = Self::start(self.dataset.clone(), state, self.config)?;
        self.pool = pool;
        self.scheduled = scheduled;
        self.state = state.clone();
        Ok(())
    }
    pub fn prefetch_capacity(&self) -> usize {
        self.config.workers * self.config.prefetch_factor
    }
}
impl<D: ThreadDataset + ?Sized, C: Collate> Iterator for ParallelDataLoader<D, C> {
    type Item = Result<Batch>;
    fn next(&mut self) -> Option<Self::Item> {
        let start = self.state.loader.position;
        let Some(end) = end_position(&self.state.loader, start) else {
            self.state.loader.position = self.state.loader.indices.len();
            self.pool.take();
            return None;
        };
        if self.dataset.len() != self.state.dataset_len {
            self.state.loader.position = end;
            self.pool.take();
            return Some(Err(Error::InvalidArgument(
                "parallel dataset length changed after loader construction".into(),
            )));
        }
        let samples = match self.pool.as_mut() {
            Some(pool) => pool.receive(start),
            None => Err(Error::InvalidArgument(
                "parallel loader has no active workers".into(),
            )),
        };
        let indices = self.state.loader.indices[start..end].to_vec();
        self.state.loader.position = end;
        if self.dataset.len() != self.state.dataset_len {
            self.pool.take();
            return Some(Err(Error::InvalidArgument(
                "parallel dataset length changed while loading a batch".into(),
            )));
        }
        if let Some(pool) = &self.pool
            && let Err(error) = enqueue(pool, &self.state, &mut self.scheduled)
        {
            self.pool.take();
            return Some(Err(error));
        }
        Some((|| {
            let samples = samples?
                .into_iter()
                .map(OwnedSample::into_sample)
                .collect::<Result<Vec<_>>>()?;
            let (inputs, targets) = self.collate.collate(&samples)?;
            Ok(Batch {
                inputs,
                targets,
                indices,
            })
        })())
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.state.loader.indices.len() - self.state.loader.position;
        let count = if self.state.loader.drop_last {
            remaining / self.state.loader.batch_size
        } else {
            remaining.div_ceil(self.state.loader.batch_size)
        };
        (count, Some(count))
    }
}
impl<D: ThreadDataset + ?Sized, C: Collate> ExactSizeIterator for ParallelDataLoader<D, C> {}
