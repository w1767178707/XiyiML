//! Re-creatable minibatch sources. External content and custom collation must
//! remain deterministic for the caller-supplied identity across a resumed run.
use crate::{Error, Result, checkpoint::TrainingMetadata, data::*, random::Rng};
use std::{fmt::Debug, rc::Rc, sync::Arc};

pub const BATCH_SOURCE_KEY: &str = "neuroforge.batch_source.v1";
const MAX_ORDER: usize = 16_777_216;
const MAX_SCHEMA: usize = 16_384;
fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Full epoch order and the consumed *minibatch* cursor. This does not contain
/// the dataset itself, worker queues, or unfinished gradient accumulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchSourceState {
    pub schema: Vec<u8>,
    pub epoch: usize,
    pub batch_size: usize,
    pub accumulation_steps: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub drop_last: bool,
    pub batch_cursor: usize,
    pub exhausted: bool,
    pub order: Option<Rc<Vec<usize>>>,
    pub total_batches: Option<usize>,
}
impl BatchSourceState {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.schema.is_empty()
            || self.schema.len() > MAX_SCHEMA
            || self.epoch == 0
            || self.batch_size == 0
            || self.accumulation_steps == 0
            || (!self.exhausted && !self.batch_cursor.is_multiple_of(self.accumulation_steps))
            || (self.exhausted && self.total_batches != Some(self.batch_cursor))
            || self.order.as_ref().is_some_and(|v| v.len() > MAX_ORDER)
            || self.total_batches.is_some_and(|n| {
                self.batch_cursor > n || (self.exhausted && self.batch_cursor != n)
            })
        {
            return Err(invalid("invalid batch source state"));
        }
        if let Some(order) = &self.order {
            let expected = if self.drop_last {
                order.len() / self.batch_size
            } else {
                order.len().div_ceil(self.batch_size)
            };
            if self.total_batches != Some(expected) {
                return Err(invalid("batch source order and length disagree"));
            }
        }
        let mut out = b"NFBATCH1".to_vec();
        let mut put = |n: u64| out.extend_from_slice(&n.to_le_bytes());
        for n in [
            self.schema.len() as u64,
            self.epoch as u64,
            self.batch_size as u64,
            self.seed,
            self.batch_cursor as u64,
            self.total_batches.map(|n| n as u64).unwrap_or(u64::MAX),
            self.order
                .as_ref()
                .map(|v| v.len() as u64)
                .unwrap_or(u64::MAX),
            self.accumulation_steps as u64,
        ] {
            put(n);
        }
        out.extend([
            u8::from(self.shuffle),
            u8::from(self.drop_last),
            u8::from(self.exhausted),
        ]);
        out.extend(&self.schema);
        if let Some(order) = &self.order {
            for &n in order.iter() {
                out.extend_from_slice(&(n as u64).to_le_bytes());
            }
        }
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 75 || &bytes[..8] != b"NFBATCH1" || bytes[72..75].iter().any(|&b| b > 1) {
            return Err(invalid("invalid batch source encoding"));
        }
        let number = |i: usize| {
            u64::from_le_bytes(
                bytes[8 + i * 8..16 + i * 8]
                    .try_into()
                    .expect("bounded header"),
            )
        };
        let usize_value = |n: u64| {
            usize::try_from(n)
                .map_err(|_| invalid("batch source integer exceeds platform capacity"))
        };
        let schema_len = usize_value(number(0))?;
        let order_len = if number(6) == u64::MAX {
            None
        } else {
            Some(usize_value(number(6))?)
        };
        if schema_len > MAX_SCHEMA || order_len.is_some_and(|n| n > MAX_ORDER) {
            return Err(invalid("batch source resource limit exceeded"));
        }
        let expected = 75usize
            .checked_add(schema_len)
            .and_then(|n| n.checked_add(order_len.unwrap_or(0).checked_mul(8)?));
        if expected != Some(bytes.len()) {
            return Err(invalid("batch source encoding length differs"));
        }
        let order = order_len
            .map(|n| {
                (0..n)
                    .map(|i| {
                        let start = 75 + schema_len + i * 8;
                        usize_value(u64::from_le_bytes(
                            bytes[start..start + 8].try_into().expect("bounded order"),
                        ))
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(Rc::new)
            })
            .transpose()?;
        let out = Self {
            schema: bytes[75..75 + schema_len].to_vec(),
            epoch: usize_value(number(1))?,
            batch_size: usize_value(number(2))?,
            seed: number(3),
            batch_cursor: usize_value(number(4))?,
            total_batches: if number(5) == u64::MAX {
                None
            } else {
                Some(usize_value(number(5))?)
            },
            order,
            shuffle: bytes[72] == 1,
            drop_last: bytes[73] == 1,
            exhausted: bytes[74] == 1,
            accumulation_steps: usize_value(number(7))?,
        };
        out.to_bytes()?;
        Ok(out)
    }
    pub fn from_metadata(metadata: &TrainingMetadata) -> Result<Option<Self>> {
        metadata
            .extra
            .get(BATCH_SOURCE_KEY)
            .map(|b| Self::from_bytes(b))
            .transpose()
    }
    pub(super) fn matches(&self, schema: &[u8], config: BatchConfig) -> Result<()> {
        self.to_bytes()?;
        if self.schema != schema
            || self.batch_size != config.batch_size
            || self.drop_last != config.drop_last
            || self.shuffle != config.shuffle
            || self.seed != config.seed
        {
            return Err(invalid(
                "resumed batch source identity or configuration differs",
            ));
        }
        Ok(())
    }
}

/// Iterator and checkpoint description of one epoch. A missing total length is
/// supported. Custom sources must stop or impose a finite iteration budget.
pub struct BatchStream<'a> {
    pub batches: Box<dyn Iterator<Item = Result<Batch>> + 'a>,
    pub order: Option<Rc<Vec<usize>>>,
    pub total_batches: Option<usize>,
}
impl Debug for BatchStream<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchStream")
            .field("total_batches", &self.total_batches)
            .finish_non_exhaustive()
    }
}
/// Recreate a deterministic epoch. `saved_order` is the exact sampled sequence
/// persisted by the trainer; map sources must use it without drawing again.
/// `schema` must identify source content/version, collation and sampling policy.
/// Custom source implementations share this replay and finite-epoch contract.
pub trait BatchSource: Debug {
    fn schema(&self) -> Result<Vec<u8>>;
    fn epoch(&self, config: BatchConfig, saved_order: Option<&[usize]>) -> Result<BatchStream<'_>>;
}
#[derive(Debug)]
struct BorrowedCollate<'a>(&'a dyn Collate);
impl Collate for BorrowedCollate<'_> {
    fn is_standard_stack(&self) -> bool {
        self.0.is_standard_stack()
    }
    fn collate(&self, samples: &[Sample]) -> Result<(crate::Tensor, crate::Tensor)> {
        self.0.collate(samples)
    }
}
// Checkpoints use the public paths from before the workspace split.
fn collate_type<C>() -> String {
    let mut name = String::new();
    for part in std::any::type_name::<C>()
        .split_inclusive(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':'))
    {
        let replacement = [
            ("xiyiml_core::dtype::DType", "xiyiml::tensor::DType"),
            ("xiyiml::foundation::dtype::DType", "xiyiml::tensor::DType"),
            ("xiyiml::foundation::", "xiyiml::"),
            ("xiyiml_cpu_ann::", "xiyiml::"),
            ("xiyiml_datasets::datasets::", "xiyiml::datasets::"),
            ("xiyiml_core::", "xiyiml::"),
        ]
        .into_iter()
        .find_map(|(old, new)| part.strip_prefix(old).map(|tail| (new, tail)));
        if let Some((prefix, tail)) = replacement {
            name.push_str(prefix);
            name.push_str(tail);
        } else {
            name.push_str(part);
        }
    }
    name
}

fn schema(key: &str, kind: &str, detail: &str) -> Result<Vec<u8>> {
    if key.is_empty() || key.contains('\0') {
        return Err(invalid(
            "batch source identity must be nonempty and contain no NUL",
        ));
    }
    let out = format!("{kind}\0{key}\0{detail}").into_bytes();
    if out.len() > MAX_SCHEMA {
        return Err(invalid("batch source schema too large"));
    }
    Ok(out)
}

// Hash the Debug description incrementally: sampler weights can have millions
// of entries, but the replay descriptor must remain small. This only catches
// accidental sampling-policy changes; identities are not content authentication.
fn sampler_fingerprint(sampler: Option<&dyn Sampler>) -> Result<u64> {
    struct Fingerprint(u64);
    impl std::fmt::Write for Fingerprint {
        fn write_str(&mut self, value: &str) -> std::fmt::Result {
            for &byte in value.as_bytes() {
                self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
            Ok(())
        }
    }
    let mut fingerprint = Fingerprint(0xcbf29ce484222325);
    std::fmt::write(&mut fingerprint, format_args!("{sampler:?}"))
        .map_err(|_| invalid("sampler policy description failed"))?;
    Ok(fingerprint.0)
}
fn order(
    length: usize,
    config: BatchConfig,
    sampler: Option<&dyn Sampler>,
    saved: Option<&[usize]>,
) -> Result<Rc<Vec<usize>>> {
    if config.batch_size == 0 {
        return Err(invalid("batch size must be positive"));
    }
    let values = if let Some(saved) = saved {
        saved.to_vec()
    } else if let Some(sampler) = sampler {
        sampler.sample(length, &mut Rng::new(config.seed))?
    } else if config.shuffle {
        RandomSampler::default().sample(length, &mut Rng::new(config.seed))?
    } else {
        SequentialSampler.sample(length, &mut Rng::new(config.seed))?
    };
    if values.len() > MAX_ORDER || values.iter().any(|&i| i >= length) {
        return Err(invalid("batch source order too large or out of range"));
    }
    Ok(Rc::new(values))
}
fn total(order: &[usize], config: BatchConfig) -> usize {
    if config.drop_last {
        order.len() / config.batch_size
    } else {
        order.len().div_ceil(config.batch_size)
    }
}

/// Random access source. Identity is caller-owned and must change when external
/// content or custom collation changes. Custom samplers ignore config.shuffle.
#[derive(Debug)]
pub struct MapBatchSource<'a, D: Dataset + ?Sized, C: Collate = StackCollate> {
    dataset: &'a D,
    collate: C,
    sampler: Option<&'a dyn Sampler>,
    key: String,
}
impl<'a, D: Dataset + ?Sized> MapBatchSource<'a, D> {
    pub fn new(dataset: &'a D, key: impl Into<String>) -> Self {
        Self {
            dataset,
            collate: StackCollate,
            sampler: None,
            key: key.into(),
        }
    }
}
impl<'a, D: Dataset + ?Sized, C: Collate> MapBatchSource<'a, D, C> {
    pub fn with_collate<N: Collate>(self, collate: N) -> MapBatchSource<'a, D, N> {
        MapBatchSource {
            dataset: self.dataset,
            collate,
            sampler: self.sampler,
            key: self.key,
        }
    }
    pub fn with_sampler(mut self, sampler: &'a dyn Sampler) -> Self {
        self.sampler = Some(sampler);
        self
    }
}
impl<D: Dataset + ?Sized, C: Collate> BatchSource for MapBatchSource<'_, D, C> {
    fn schema(&self) -> Result<Vec<u8>> {
        schema(
            &self.key,
            "map",
            &format!(
                "{}:{}:{:016x}",
                self.dataset.len(),
                collate_type::<C>(),
                sampler_fingerprint(self.sampler)?
            ),
        )
    }
    fn epoch(&self, config: BatchConfig, saved: Option<&[usize]>) -> Result<BatchStream<'_>> {
        let order = order(self.dataset.len(), config, self.sampler, saved)?;
        let loader = DataLoader::from_indices(
            self.dataset,
            (*order).clone(),
            config,
            BorrowedCollate(&self.collate),
        )?;
        Ok(BatchStream {
            total_batches: Some(total(&order, config)),
            order: Some(order),
            batches: Box::new(loader),
        })
    }
}

/// Owned worker payloads retain deterministic sample-position seeds. Worker
/// count/prefetch tuning does not affect schema or the consumed sample sequence.
#[derive(Debug)]
pub struct ParallelBatchSource<'a, D: ThreadDataset + ?Sized, C: Collate = StackCollate> {
    dataset: Arc<D>,
    parallel: ParallelLoaderConfig,
    collate: C,
    sampler: Option<&'a dyn Sampler>,
    key: String,
}
impl<D: ThreadDataset + ?Sized> ParallelBatchSource<'_, D> {
    pub fn new(dataset: Arc<D>, parallel: ParallelLoaderConfig, key: impl Into<String>) -> Self {
        Self {
            dataset,
            parallel,
            collate: StackCollate,
            sampler: None,
            key: key.into(),
        }
    }
}
impl<'a, D: ThreadDataset + ?Sized, C: Collate> ParallelBatchSource<'a, D, C> {
    pub fn with_collate<N: Collate>(self, collate: N) -> ParallelBatchSource<'a, D, N> {
        ParallelBatchSource {
            dataset: self.dataset,
            parallel: self.parallel,
            collate,
            sampler: self.sampler,
            key: self.key,
        }
    }
    pub fn with_sampler(mut self, sampler: &'a dyn Sampler) -> Self {
        self.sampler = Some(sampler);
        self
    }
}
impl<D: ThreadDataset + ?Sized, C: Collate> BatchSource for ParallelBatchSource<'_, D, C> {
    fn schema(&self) -> Result<Vec<u8>> {
        schema(
            &self.key,
            "parallel",
            &format!(
                "{}:{}:{:016x}",
                self.dataset.len(),
                collate_type::<C>(),
                sampler_fingerprint(self.sampler)?
            ),
        )
    }
    fn epoch(&self, config: BatchConfig, saved: Option<&[usize]>) -> Result<BatchStream<'_>> {
        let order = order(self.dataset.len(), config, self.sampler, saved)?;
        let loader = ParallelDataLoader::from_indices(
            self.dataset.clone(),
            (*order).clone(),
            config,
            self.parallel,
            BorrowedCollate(&self.collate),
        )?;
        Ok(BatchStream {
            total_batches: Some(total(&order, config)),
            order: Some(order),
            batches: Box::new(loader),
        })
    }
}

/// Bounded lazy epochs over a source whose iter() is deterministic and replayable
/// for this identity. Restart/resume re-reads the consumed prefix; it does not
/// snapshot arbitrary file/network/one-shot stream state. No shuffle is supported.
#[derive(Debug)]
pub struct ReplayableIterableSource<'a, D: IterableDataset + ?Sized, C: Collate = StackCollate> {
    dataset: &'a D,
    collate: C,
    key: String,
    max_batches: usize,
}
impl<'a, D: IterableDataset + ?Sized> ReplayableIterableSource<'a, D> {
    pub fn new(dataset: &'a D, max_batches: usize, key: impl Into<String>) -> Self {
        Self {
            dataset,
            collate: StackCollate,
            key: key.into(),
            max_batches,
        }
    }
}
impl<'a, D: IterableDataset + ?Sized, C: Collate> ReplayableIterableSource<'a, D, C> {
    pub fn with_collate<N: Collate>(self, collate: N) -> ReplayableIterableSource<'a, D, N> {
        ReplayableIterableSource {
            dataset: self.dataset,
            collate,
            key: self.key,
            max_batches: self.max_batches,
        }
    }
}
impl<D: IterableDataset + ?Sized, C: Collate> BatchSource for ReplayableIterableSource<'_, D, C> {
    fn schema(&self) -> Result<Vec<u8>> {
        if self.max_batches == 0 {
            return Err(invalid("iterable max_batches must be positive"));
        }
        schema(
            &self.key,
            "replayable_iterable",
            &format!("{}:{}", self.max_batches, collate_type::<C>()),
        )
    }
    fn epoch(&self, config: BatchConfig, saved: Option<&[usize]>) -> Result<BatchStream<'_>> {
        if config.shuffle || saved.is_some() {
            return Err(invalid(
                "replayable iterable source does not support shuffle or sampled orders",
            ));
        }
        self.schema()?;
        let loader = IterableDataLoader::with_collate(
            self.dataset,
            config.batch_size,
            config.drop_last,
            BorrowedCollate(&self.collate),
        )?;
        Ok(BatchStream {
            batches: Box::new(loader.take(self.max_batches)),
            order: None,
            total_batches: None,
        })
    }
}

pub(super) fn combined_schema(
    source: &dyn BatchSource,
    validation: Option<&dyn BatchSource>,
) -> Result<Vec<u8>> {
    let first = source.schema()?;
    let second = validation.map(BatchSource::schema).transpose()?;
    let mut out = (first.len() as u64).to_le_bytes().to_vec();
    out.extend(first);
    if let Some(second) = second {
        out.push(1);
        out.extend(second);
    } else {
        out.push(0);
    }
    if out.len() > MAX_SCHEMA {
        return Err(invalid("combined batch source schema too large"));
    }
    Ok(out)
}
