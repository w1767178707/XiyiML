//! Map-style and iterable datasets, samplers, collation and resumable batches.
use crate::{Error, Result, Tensor, random::Rng};
use std::fmt::Debug;
mod composition;
mod parallel;
mod samplers;
pub use composition::{
    ChainDataset, ConcatDataset, StackDataset, Subset, random_split, random_split_fractions,
};
pub use parallel::{
    OwnedSample, OwnedTensor, OwnedTensorData, OwnedTensorDataset, ParallelDataLoader,
    ParallelDataLoaderState, ParallelLoaderConfig, ThreadDataset,
};
pub use samplers::{BatchSampler, DistributedSampler, SubsetRandomSampler, WeightedRandomSampler};

#[derive(Clone, Debug)]
pub struct Sample {
    pub input: Tensor,
    pub target: Tensor,
}

/// A random-access dataset. Sample tensors omit the leading batch dimension.
pub trait Dataset: Debug {
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> Result<Sample>;
    /// Optional bulk equivalent of stacking `get` results in the supplied order.
    fn stacked_batch(&self, _indices: &[usize]) -> Option<Result<(Tensor, Tensor)>> {
        None
    }
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// An iterable source may generate samples lazily without knowing its length.
pub trait IterableDataset: Debug {
    fn iter(&self) -> Box<dyn Iterator<Item = Result<Sample>> + '_>;
}

pub trait Collate: Debug {
    fn collate(&self, samples: &[Sample]) -> Result<(Tensor, Tensor)>;
    /// Opt into a dataset's bulk implementation of standard axis-zero stacking.
    fn is_standard_stack(&self) -> bool {
        false
    }
}

/// Default collation requires uniform sample shapes and stacks along axis zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct StackCollate;

impl Collate for StackCollate {
    fn is_standard_stack(&self) -> bool {
        true
    }
    fn collate(&self, samples: &[Sample]) -> Result<(Tensor, Tensor)> {
        if samples.is_empty() {
            return Err(Error::InvalidArgument(
                "cannot collate an empty batch".into(),
            ));
        }
        let inputs: Vec<_> = samples.iter().map(|s| s.input.clone()).collect();
        let targets: Vec<_> = samples.iter().map(|s| s.target.clone()).collect();
        Ok((Tensor::stack(&inputs, 0)?, Tensor::stack(&targets, 0)?))
    }
}

pub trait Sampler: Debug {
    fn sample(&self, length: usize, rng: &mut Rng) -> Result<Vec<usize>>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SequentialSampler;

impl Sampler for SequentialSampler {
    fn sample(&self, length: usize, _rng: &mut Rng) -> Result<Vec<usize>> {
        index_budget(length)?;
        Ok((0..length).collect())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RandomSampler {
    pub replacement: bool,
    pub num_samples: Option<usize>,
}

impl Sampler for RandomSampler {
    fn sample(&self, length: usize, rng: &mut Rng) -> Result<Vec<usize>> {
        let count = self.num_samples.unwrap_or(length);
        index_budget(count)?;
        if !self.replacement {
            index_budget(length)?;
        }
        if length == 0 || count == 0 || (!self.replacement && count > length) {
            return Err(Error::InvalidArgument(
                "invalid random sampler length or sample count".into(),
            ));
        }
        if self.replacement {
            (0..count).map(|_| rng.index(length)).collect()
        } else {
            let mut indices: Vec<_> = (0..length).collect();
            rng.shuffle(&mut indices);
            indices.truncate(count);
            Ok(indices)
        }
    }
}

fn index_budget(count: usize) -> Result<()> {
    if count > isize::MAX as usize / size_of::<usize>() {
        return Err(Error::InvalidShape("index sequence size overflow".into()));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct BatchConfig {
    pub batch_size: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub drop_last: bool,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            batch_size: 32,
            shuffle: true,
            seed: 42,
            drop_last: false,
        }
    }
}

impl BatchConfig {
    fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(Error::InvalidArgument("batch size must be positive".into()));
        }
        Ok(())
    }
}

/// Complete sampled order and cursor, independent of the original sampler RNG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataLoaderState {
    pub indices: Vec<usize>,
    pub position: usize,
    pub batch_size: usize,
    pub drop_last: bool,
}

impl DataLoaderState {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for value in [self.indices.len(), self.position, self.batch_size] {
            bytes.extend_from_slice(&(value as u64).to_le_bytes());
        }
        bytes.push(u8::from(self.drop_last));
        for &index in &self.indices {
            bytes.extend_from_slice(&(index as u64).to_le_bytes());
        }
        bytes
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 25 {
            return Err(Error::Format("truncated data loader state".into()));
        }
        let read = |offset| -> Result<usize> {
            let value = u64::from_le_bytes(
                bytes[offset..offset + 8]
                    .try_into()
                    .map_err(|_| Error::Format("invalid loader integer".into()))?,
            );
            usize::try_from(value)
                .map_err(|_| Error::Format("loader integer exceeds platform capacity".into()))
        };
        let count = read(0)?;
        if count != (bytes.len() - 25) / 8 || !(bytes.len() - 25).is_multiple_of(8) || bytes[24] > 1
        {
            return Err(Error::Format(
                "invalid data loader state length or flags".into(),
            ));
        }
        let position = read(8)?;
        let batch_size = read(16)?;
        if position > count || batch_size == 0 {
            return Err(Error::Format("invalid loader cursor or batch size".into()));
        }
        let indices = (0..count)
            .map(|i| read(25 + i * 8))
            .collect::<Result<_>>()?;
        Ok(Self {
            indices,
            position,
            batch_size,
            drop_last: bytes[24] != 0,
        })
    }
}

/// A dense in-memory dataset owns independent detached copies of its inputs.
#[derive(Clone, Debug)]
pub struct TensorDataset {
    inputs: Tensor,
    targets: Tensor,
    len: usize,
}

impl TensorDataset {
    pub fn new(inputs: Tensor, targets: Tensor) -> Result<Self> {
        let a = inputs.shape();
        let b = targets.shape();
        if a.is_empty() || b.is_empty() || a[0] != b[0] || a[0] == 0 {
            return Err(Error::InvalidShape(
                "dataset tensors need the same nonempty sample axis".into(),
            ));
        }
        Ok(Self {
            inputs: inputs.detach().copy(),
            targets: targets.detach().copy(),
            len: a[0],
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn inputs(&self) -> &Tensor {
        &self.inputs
    }
    pub fn targets(&self) -> &Tensor {
        &self.targets
    }
    pub fn batches(&self, batch_size: usize, shuffle: bool, seed: u64) -> Result<DataLoader<'_>> {
        self.batches_with_config(BatchConfig {
            batch_size,
            shuffle,
            seed,
            drop_last: false,
        })
    }
    pub fn batches_with_config(&self, config: BatchConfig) -> Result<DataLoader<'_>> {
        DataLoader::new(self, config)
    }
    pub fn split(&self, fraction: f64, seed: u64) -> Result<(Self, Self)> {
        if !fraction.is_finite() || !(0.0..1.0).contains(&fraction) || fraction == 0.0 {
            return Err(Error::InvalidArgument(
                "validation fraction must be strictly between zero and one".into(),
            ));
        }
        let count = (self.len as f64 * fraction).round() as usize;
        if count == 0 || count >= self.len {
            return Err(Error::InvalidArgument(
                "split would create an empty partition".into(),
            ));
        }
        let mut indices: Vec<_> = (0..self.len).collect();
        Rng::new(seed).shuffle(&mut indices);
        let (validation, training) = indices.split_at(count);
        let partition = |indices: &[usize]| -> Result<Self> {
            Ok(Self {
                inputs: self.inputs.gather_rows(indices)?,
                targets: self.targets.gather_rows(indices)?,
                len: indices.len(),
            })
        };
        crate::no_grad(|| Ok((partition(training)?, partition(validation)?)))
    }
}

impl Dataset for TensorDataset {
    fn stacked_batch(&self, indices: &[usize]) -> Option<Result<(Tensor, Tensor)>> {
        Some((|| {
            if indices.is_empty() {
                return Err(Error::InvalidArgument(
                    "cannot collate an empty batch".into(),
                ));
            }
            Ok((
                self.inputs.gather_rows(indices)?,
                self.targets.gather_rows(indices)?,
            ))
        })())
    }
    fn len(&self) -> usize {
        self.len
    }
    fn get(&self, index: usize) -> Result<Sample> {
        if index >= self.len {
            return Err(Error::InvalidArgument("dataset index out of range".into()));
        }
        let input_shape = self.inputs.shape();
        let target_shape = self.targets.shape();
        Ok(Sample {
            input: self
                .inputs
                .narrow(0, index, 1)?
                .reshape(&input_shape[1..])?,
            target: self
                .targets
                .narrow(0, index, 1)?
                .reshape(&target_shape[1..])?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Batch {
    pub inputs: Tensor,
    pub targets: Tensor,
    pub indices: Vec<usize>,
}

#[derive(Debug)]
pub struct DataLoader<'a, D: Dataset + ?Sized = TensorDataset, C: Collate = StackCollate> {
    dataset: &'a D,
    state: DataLoaderState,
    collate: C,
}

impl<'a, D: Dataset + ?Sized> DataLoader<'a, D, StackCollate> {
    pub fn new(dataset: &'a D, config: BatchConfig) -> Result<Self> {
        if config.shuffle {
            Self::with_sampler(dataset, config, &RandomSampler::default(), StackCollate)
        } else {
            Self::with_sampler(dataset, config, &SequentialSampler, StackCollate)
        }
    }
}

impl<'a, D: Dataset + ?Sized, C: Collate> DataLoader<'a, D, C> {
    pub fn with_sampler(
        dataset: &'a D,
        config: BatchConfig,
        sampler: &impl Sampler,
        collate: C,
    ) -> Result<Self> {
        config.validate()?;
        let indices = sampler.sample(dataset.len(), &mut Rng::new(config.seed))?;
        Self::from_indices(dataset, indices, config, collate)
    }
    pub fn from_indices(
        dataset: &'a D,
        indices: Vec<usize>,
        config: BatchConfig,
        collate: C,
    ) -> Result<Self> {
        config.validate()?;
        if indices.iter().any(|&index| index >= dataset.len()) {
            return Err(Error::InvalidArgument(
                "sampler returned an out-of-range index".into(),
            ));
        }
        Ok(Self {
            dataset,
            state: DataLoaderState {
                indices,
                position: 0,
                batch_size: config.batch_size,
                drop_last: config.drop_last,
            },
            collate,
        })
    }
    pub fn state_dict(&self) -> DataLoaderState {
        self.state.clone()
    }
    pub fn load_state_dict(&mut self, state: &DataLoaderState) -> Result<()> {
        if state.position > state.indices.len()
            || state.batch_size == 0
            || state.indices.iter().any(|&i| i >= self.dataset.len())
        {
            return Err(Error::InvalidArgument(
                "invalid loader cursor, batch size or indices".into(),
            ));
        }
        self.state = state.clone();
        Ok(())
    }
}

impl<D: Dataset + ?Sized, C: Collate> Iterator for DataLoader<'_, D, C> {
    type Item = Result<Batch>;
    fn next(&mut self) -> Option<Self::Item> {
        let remaining = self.state.indices.len() - self.state.position;
        if remaining == 0 || (self.state.drop_last && remaining < self.state.batch_size) {
            self.state.position = self.state.indices.len();
            return None;
        }
        let end = self
            .state
            .position
            .saturating_add(self.state.batch_size)
            .min(self.state.indices.len());
        let indices = self.state.indices[self.state.position..end].to_vec();
        self.state.position = end;
        Some((|| {
            let (inputs, targets) = match self
                .collate
                .is_standard_stack()
                .then(|| self.dataset.stacked_batch(&indices))
                .flatten()
            {
                Some(batch) => batch?,
                None => {
                    let samples = indices
                        .iter()
                        .map(|&i| self.dataset.get(i))
                        .collect::<Result<Vec<_>>>()?;
                    self.collate.collate(&samples)?
                }
            };
            Ok(Batch {
                inputs,
                targets,
                indices,
            })
        })())
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.state.indices.len() - self.state.position;
        let count = if self.state.drop_last {
            remaining / self.state.batch_size
        } else {
            remaining.div_ceil(self.state.batch_size)
        };
        (count, Some(count))
    }
}
impl<D: Dataset + ?Sized, C: Collate> ExactSizeIterator for DataLoader<'_, D, C> {}

pub struct IterableDataLoader<'a, C: Collate = StackCollate> {
    source: Box<dyn Iterator<Item = Result<Sample>> + 'a>,
    collate: C,
    batch_size: usize,
    drop_last: bool,
    position: usize,
    finished: bool,
}

impl<C: Collate> Debug for IterableDataLoader<'_, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IterableDataLoader")
            .field("batch_size", &self.batch_size)
            .field("drop_last", &self.drop_last)
            .field("position", &self.position)
            .finish_non_exhaustive()
    }
}

impl<'a> IterableDataLoader<'a, StackCollate> {
    pub fn new(
        dataset: &'a (impl IterableDataset + ?Sized),
        batch_size: usize,
        drop_last: bool,
    ) -> Result<Self> {
        Self::with_collate(dataset, batch_size, drop_last, StackCollate)
    }
}

impl<'a, C: Collate> IterableDataLoader<'a, C> {
    pub fn with_collate(
        dataset: &'a (impl IterableDataset + ?Sized),
        batch_size: usize,
        drop_last: bool,
        collate: C,
    ) -> Result<Self> {
        if batch_size == 0 {
            return Err(Error::InvalidArgument("batch size must be positive".into()));
        }
        Ok(Self {
            source: dataset.iter(),
            collate,
            batch_size,
            drop_last,
            position: 0,
            finished: false,
        })
    }
}

impl<C: Collate> Iterator for IterableDataLoader<'_, C> {
    type Item = Result<Batch>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let start = self.position;
        let mut samples = Vec::new();
        for _ in 0..self.batch_size {
            match self.source.next() {
                Some(Ok(sample)) => {
                    samples.push(sample);
                    self.position += 1;
                }
                Some(Err(error)) => {
                    self.finished = true;
                    return Some(Err(error));
                }
                None => {
                    self.finished = true;
                    break;
                }
            }
        }
        if samples.is_empty() || (self.drop_last && samples.len() < self.batch_size) {
            return None;
        }
        Some(
            self.collate
                .collate(&samples)
                .map(|(inputs, targets)| Batch {
                    inputs,
                    targets,
                    indices: (start..self.position).collect(),
                }),
        )
    }
}
