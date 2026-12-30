//! SafeTensors model weights and training checkpoints with optional legacy NFG support.
//!
//! The model architecture is constructed by the caller. Loading first validates
//! the entire name/shape schema, so an incompatible checkpoint cannot partially
//! update a model. Files are written to a unique sibling and atomically renamed.
//! The legacy NFG format additionally carries a checksum for accidental corruption.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs::{self, File, OpenOptions},
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    Error, Result, Tensor,
    nn::Module,
    optim::{Optimizer, OptimizerKind, OptimizerState, ParameterGroupState},
    random::RngState,
    tensor::DType,
};

mod weights;
pub use weights::{
    WeightFormat, encode_named_tensors_with_format, load_model_with_format, save_model_with_format,
};
const MAGIC: &[u8; 8] = b"NFRGANN\0";
const VERSION: u32 = 2;
const HEADER_BYTES: usize = 16;
const CHECKSUM_BYTES: usize = 8;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Limits applied before allocating payload storage from untrusted input.
#[derive(Clone, Copy, Debug)]
pub struct CheckpointLimits {
    pub max_bytes: usize,
    pub max_tensors: usize,
    pub max_rank: usize,
    pub max_name_bytes: usize,
    /// Maximum number of elements across all tensors.
    pub max_elements: usize,
}

impl Default for CheckpointLimits {
    fn default() -> Self {
        Self {
            max_bytes: 256 * 1024 * 1024,
            max_tensors: 65_536,
            max_rank: 32,
            max_name_bytes: 4_096,
            max_elements: 32 * 1024 * 1024,
        }
    }
}

impl CheckpointLimits {
    fn validate(self) -> Result<()> {
        if self.max_bytes < HEADER_BYTES + CHECKSUM_BYTES
            || self.max_bytes == usize::MAX
            || self.max_tensors > u32::MAX as usize
            || self.max_rank > u32::MAX as usize
            || self.max_name_bytes > u32::MAX as usize
        {
            return Err(Error::InvalidArgument("invalid checkpoint limits".into()));
        }
        Ok(())
    }
}

/// Encode sorted named tensors with the default size limits.
pub fn encode_named_tensors(tensors: &[(String, Tensor)]) -> Result<Vec<u8>> {
    encode_named_tensors_with_limits(tensors, CheckpointLimits::default())
}

/// Encode named tensors using explicit resource limits.
pub fn encode_named_tensors_with_limits(
    tensors: &[(String, Tensor)],
    limits: CheckpointLimits,
) -> Result<Vec<u8>> {
    weights::encode_records(tensors, WeightFormat::SafeTensors, limits)
}

fn encode_nfg(tensors: &[(String, Tensor)], limits: CheckpointLimits) -> Result<Vec<u8>> {
    limits.validate()?;
    if tensors.len() > limits.max_tensors {
        return Err(format_error("tensor count exceeds the configured limit"));
    }
    let mut ordered = BTreeMap::new();
    let mut total_elements = 0_usize;
    let mut size = HEADER_BYTES + CHECKSUM_BYTES;
    for (name, tensor) in tensors {
        validate_name(name, limits)?;
        if ordered.insert(name, tensor).is_some() {
            return Err(format_error(format!("duplicate tensor name {name:?}")));
        }
        let shape = tensor.shape();
        let elements = validate_shape(&shape, limits)?;
        total_elements = checked_sum(total_elements, elements)?;
        if total_elements > limits.max_elements {
            return Err(format_error("element count exceeds the configured limit"));
        }
        size = checked_sum(size, checked_sum(name.len(), 17)?)?;
        size = checked_sum(size, checked_product(shape.len(), 8)?)?;
        size = checked_sum(
            size,
            checked_product(elements, dtype_width(tensor.dtype()))?,
        )?;
        if size > limits.max_bytes {
            return Err(format_error("checkpoint exceeds the configured byte limit"));
        }
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| format_error("cannot allocate checkpoint buffer"))?;
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&(ordered.len() as u32).to_le_bytes());
    for (name, tensor) in ordered {
        let data = tensor.data();
        if data.iter().any(|v| !v.is_finite()) {
            return Err(format_error(format!(
                "tensor {name:?} contains nonfinite values"
            )));
        }
        bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(dtype_tag(tensor.dtype()));
        let shape = tensor.shape();
        bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for dimension in shape {
            bytes.extend_from_slice(&(dimension as u64).to_le_bytes());
        }
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        match tensor.dtype() {
            DType::F16 | DType::BF16 => {
                for index in 0..tensor.numel() {
                    bytes.extend_from_slice(&tensor.value_half_bits(index)?.to_le_bytes());
                }
            }
            DType::F64 => {
                for value in data {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            DType::F32 => {
                for value in data {
                    bytes.extend_from_slice(&(value as f32).to_le_bytes());
                }
            }
            DType::I64 => {
                for value in tensor.data_i64()? {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            DType::Bool => {
                for value in tensor.data_bool()? {
                    bytes.push(u8::from(value));
                }
            }
        }
    }
    let checksum = checksum(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    Ok(bytes)
}

/// Decode named tensors with the default size limits.
pub fn decode_named_tensors(bytes: &[u8]) -> Result<Vec<(String, Tensor)>> {
    decode_named_tensors_with_limits(bytes, CheckpointLimits::default())
}

/// Detect the format by content and validate its size and structure.
pub fn decode_named_tensors_with_limits(
    bytes: &[u8],
    limits: CheckpointLimits,
) -> Result<Vec<(String, Tensor)>> {
    limits.validate()?;
    if !bytes.starts_with(MAGIC) {
        let archive = crate::safetensors::decode_with_limits(bytes, weights::safe_limits(limits))?;
        return weights::checked_records(archive.tensors.into_iter().collect(), limits);
    }
    if bytes.len() < HEADER_BYTES + CHECKSUM_BYTES || bytes.len() > limits.max_bytes {
        return Err(format_error("invalid checkpoint byte length"));
    }
    let payload_end = bytes.len() - CHECKSUM_BYTES;
    let expected = u64::from_le_bytes(
        bytes[payload_end..]
            .try_into()
            .map_err(|_| format_error("missing checksum"))?,
    );
    if checksum(&bytes[..payload_end]) != expected {
        return Err(format_error("checksum mismatch"));
    }
    let mut reader = Reader {
        bytes: &bytes[..payload_end],
        offset: 0,
    };
    if reader.take(MAGIC.len())? != MAGIC {
        return Err(format_error("unrecognized checkpoint magic"));
    }
    let version = reader.u32()?;
    if version != 1 && version != VERSION {
        return Err(format_error("unsupported checkpoint version"));
    }
    let count = reader.u32()? as usize;
    // Even a scalar with a one-byte name needs 25 bytes.
    if count > limits.max_tensors || count > reader.remaining() / if version == 1 { 25 } else { 19 }
    {
        return Err(format_error("invalid tensor count"));
    }
    let mut names = BTreeSet::new();
    let mut tensors = Vec::new();
    let mut total_elements = 0_usize;
    for _ in 0..count {
        let name_len = reader.u32()? as usize;
        if name_len == 0 || name_len > limits.max_name_bytes {
            return Err(format_error("invalid tensor name length"));
        }
        let name = std::str::from_utf8(reader.take(name_len)?)
            .map_err(|_| format_error("tensor name is not UTF-8"))?
            .to_owned();
        if !names.insert(name.clone()) {
            return Err(format_error(format!("duplicate tensor name {name:?}")));
        }
        let dtype = if version == 1 {
            DType::F64
        } else {
            parse_dtype(reader.take(1)?[0])?
        };
        let rank = reader.u32()? as usize;
        if rank > limits.max_rank || rank > reader.remaining() / 8 {
            return Err(format_error("invalid tensor rank"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(
                usize::try_from(reader.u64()?)
                    .map_err(|_| format_error("dimension exceeds platform capacity"))?,
            );
        }
        let elements = validate_shape(&shape, limits)?;
        let stored_elements = usize::try_from(reader.u64()?)
            .map_err(|_| format_error("element count exceeds platform capacity"))?;
        if stored_elements != elements {
            return Err(format_error("stored element count disagrees with shape"));
        }
        total_elements = checked_sum(total_elements, elements)?;
        if total_elements > limits.max_elements {
            return Err(format_error("element count exceeds the configured limit"));
        }
        let raw = reader.take(checked_product(elements, dtype_width(dtype))?)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(elements)
            .map_err(|_| format_error("cannot allocate tensor data"))?;
        let tensor = match dtype {
            DType::F16 | DType::BF16 => {
                let bits = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| u16::from_le_bytes(*v))
                    .collect();
                if dtype == DType::F16 {
                    Tensor::from_f16_bits(bits, shape)?
                } else {
                    Tensor::from_bf16_bits(bits, shape)?
                }
            }
            DType::F64 => {
                for chunk in raw.as_chunks::<8>().0 {
                    values.push(f64::from_le_bytes(*chunk));
                }
                Tensor::new(values, shape)?
            }
            DType::F32 => {
                for chunk in raw.as_chunks::<4>().0 {
                    values.push(f64::from(f32::from_le_bytes(*chunk)));
                }
                Tensor::new_with_dtype(values, shape, dtype)?
            }
            DType::I64 => Tensor::from_i64(
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| i64::from_le_bytes(*chunk))
                    .collect(),
                shape,
            )?,
            DType::Bool => {
                if raw.iter().any(|&v| v > 1) {
                    return Err(format_error("invalid boolean value"));
                }
                Tensor::from_bool(raw.iter().map(|&v| v != 0).collect(), shape)?
            }
        };
        if tensor.data().iter().any(|v| !v.is_finite()) {
            return Err(format_error(format!(
                "tensor {name:?} contains nonfinite values"
            )));
        }
        tensors.push((name, tensor));
    }
    if reader.remaining() != 0 {
        return Err(format_error("trailing checkpoint payload"));
    }
    Ok(tensors)
}

/// Write a checkpoint through a unique temporary sibling, then rename it.
///
/// The containing directory must already exist. `sync_all` flushes the file;
/// power-loss durability of the directory entry depends on the operating system.
pub fn save_named_tensors(path: impl AsRef<Path>, tensors: &[(String, Tensor)]) -> Result<()> {
    save_named_tensors_with_limits(path, tensors, CheckpointLimits::default())
}

/// Save SafeTensors by default. A .nfg or .nfrg extension selects NFG.
pub fn save_named_tensors_with_limits(
    path: impl AsRef<Path>,
    tensors: &[(String, Tensor)],
    limits: CheckpointLimits,
) -> Result<()> {
    weights::save_records(path.as_ref(), tensors, limits, None)
}

fn save_nfg(path: &Path, tensors: &[(String, Tensor)], limits: CheckpointLimits) -> Result<()> {
    let ordered = validate_stream_schema(tensors, limits)?;
    write_atomic_stream(path, |file| {
        let mut buffered = BufWriter::new(file);
        let mut writer = HashWriter {
            writer: &mut buffered,
            hash: 0xcbf29ce484222325,
        };
        writer.bytes(MAGIC)?;
        writer.bytes(&VERSION.to_le_bytes())?;
        writer.bytes(&(ordered.len() as u32).to_le_bytes())?;
        for (name, tensor) in ordered {
            writer.bytes(&(name.len() as u32).to_le_bytes())?;
            writer.bytes(name.as_bytes())?;
            writer.bytes(&[dtype_tag(tensor.dtype())])?;
            let shape = tensor.shape();
            writer.bytes(&(shape.len() as u32).to_le_bytes())?;
            for dim in shape {
                writer.bytes(&(dim as u64).to_le_bytes())?;
            }
            writer.bytes(&(tensor.numel() as u64).to_le_bytes())?;
            for index in 0..tensor.numel() {
                match tensor.dtype() {
                    DType::F16 | DType::BF16 => {
                        if !tensor.value_f64(index)?.is_finite() {
                            return Err(format_error("nonfinite checkpoint value"));
                        }
                        writer.bytes(&tensor.value_half_bits(index)?.to_le_bytes())?;
                    }
                    DType::I64 => writer.bytes(&tensor.value_i64(index)?.to_le_bytes())?,
                    DType::Bool => writer.bytes(&[u8::from(tensor.value_f64(index)? != 0.0)])?,
                    dtype => {
                        let value = tensor.value_f64(index)?;
                        if !value.is_finite() {
                            return Err(format_error("nonfinite checkpoint value"));
                        }
                        if dtype == DType::F64 {
                            writer.bytes(&value.to_le_bytes())?;
                        } else {
                            writer.bytes(&(value as f32).to_le_bytes())?;
                        }
                    }
                }
            }
        }
        let hash = writer.hash;
        writer.writer.write_all(&hash.to_le_bytes())?;
        buffered.flush()?;
        Ok(())
    })
}

/// Read a checkpoint, bounded even if another process grows it during the read.
pub fn load_named_tensors(path: impl AsRef<Path>) -> Result<Vec<(String, Tensor)>> {
    load_named_tensors_with_limits(path, CheckpointLimits::default())
}

pub fn load_named_tensors_with_limits(
    path: impl AsRef<Path>,
    limits: CheckpointLimits,
) -> Result<Vec<(String, Tensor)>> {
    let (file, format) = weights::open(path.as_ref(), limits)?;
    weights::read_records(file, format, limits)
}

/// Save both learnable parameters and persistent state such as BatchNorm buffers.
pub fn save_model(path: impl AsRef<Path>, model: &(impl Module + ?Sized)) -> Result<()> {
    save_model_with_limits(path, model, CheckpointLimits::default())
}

pub fn save_model_with_limits(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    limits: CheckpointLimits,
) -> Result<()> {
    let path = path.as_ref();
    weights::save_weights(path, model, WeightFormat::for_path(path), limits)
}

/// Restore the entire model state after validating all names, shapes and aliases.
///
/// This loads values into the existing tensors, preserving optimizer references
/// and tied parameters. An old autograd graph must not be reused after loading.
pub fn load_model(path: impl AsRef<Path>, model: &(impl Module + ?Sized)) -> Result<()> {
    load_model_with_limits(path, model, CheckpointLimits::default())
}

pub fn load_model_with_limits(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    limits: CheckpointLimits,
) -> Result<()> {
    let (file, format) = weights::open(path.as_ref(), limits)?;
    weights::restore_weights(file, model, format, limits)
}

fn restore_nfg_model(model: &(impl Module + ?Sized), records: NamedTensors) -> Result<()> {
    let (saved, rng) = split_model_rng(records)?;
    if !rng.is_empty() {
        model.validate_rng_states(&rng)?;
    }
    let assignments = validate_assignments(&model_tensors(model), &saved)?;
    validate_model_state(model, &saved)?;
    apply_assignments(assignments)?;
    if !rng.is_empty() {
        model.load_rng_states(&rng)?;
    }
    Ok(())
}

/// Transactionally validate a complete state dictionary before updating targets.
pub fn restore_named_tensors(
    targets: &[(String, Tensor)],
    saved: &[(String, Tensor)],
) -> Result<()> {
    apply_assignments(validate_assignments(targets, saved)?)
}
pub(crate) fn restore_named_tensors_with_validation(
    targets: &[(String, Tensor)],
    saved: &[(String, Tensor)],
    validate: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let assignments = validate_assignments(targets, saved)?;
    validate()?;
    apply_assignments(assignments)
}

pub(crate) fn validate_assignments(
    targets: &[(String, Tensor)],
    saved: &[(String, Tensor)],
) -> Result<Vec<(Tensor, Tensor)>> {
    let mut source = BTreeMap::new();
    for (name, tensor) in saved {
        if source.insert(name, tensor).is_some() {
            return Err(format_error(format!("duplicate saved name {name:?}")));
        }
    }
    if source.len() != targets.len() {
        return Err(format_error(
            "model and checkpoint have different tensor counts",
        ));
    }
    let mut seen_names = BTreeSet::new();
    let target_storage: BTreeSet<_> = targets.iter().map(|(_, t)| t.storage_id()).collect();
    let mut assignments = BTreeMap::<usize, (Tensor, Tensor)>::new();
    for (name, target) in targets {
        if !seen_names.insert(name) {
            return Err(format_error(format!("duplicate model name {name:?}")));
        }
        let saved = source
            .get(name)
            .ok_or_else(|| format_error(format!("missing model tensor {name:?}")))?;
        if target.shape() != saved.shape() {
            return Err(format_error(format!(
                "shape mismatch for {name:?}: model expects {:?}, checkpoint has {:?}",
                target.shape(),
                saved.shape()
            )));
        }
        if target.dtype() != saved.dtype() {
            return Err(format_error(format!(
                "dtype mismatch for {name:?}: model expects {:?}, checkpoint has {:?}",
                target.dtype(),
                saved.dtype()
            )));
        }
        if !target.is_leaf() {
            return Err(format_error(format!("model tensor {name:?} is not a leaf")));
        }
        if target.numel() != 0
            && target
                .strides()
                .iter()
                .zip(target.shape())
                .any(|(&stride, dim)| stride == 0 && dim > 1)
        {
            return Err(format_error(format!(
                "model tensor {name:?} is an overlapping expanded view"
            )));
        }
        if !saved.all_finite() {
            return Err(format_error(format!(
                "saved tensor {name:?} contains nonfinite values"
            )));
        }
        if let Some((_, existing)) = assignments.get(&target.id()) {
            if !tensor_bits_equal(existing, saved)? {
                return Err(format_error(format!(
                    "inconsistent values for tied model tensor {name:?}"
                )));
            }
        } else {
            let snapshot = if target_storage.contains(&saved.storage_id()) {
                saved.detach().copy()
            } else {
                (*saved).clone()
            };
            assignments.insert(target.id(), (target.clone(), snapshot));
        }
    }
    // Distinct view identities can overlap the same physical storage. Validate
    // those writes too, before the first assignment; consistent aliases commute.
    let mut groups = BTreeMap::<usize, Vec<&(Tensor, Tensor)>>::new();
    for assignment in assignments.values() {
        groups
            .entry(assignment.0.storage_id())
            .or_default()
            .push(assignment);
    }
    for group in groups.values().filter(|g| g.len() > 1) {
        let mut writes = BTreeMap::<usize, u64>::new();
        for (target, saved) in group {
            for i in 0..target.numel() {
                let bits = match saved.dtype() {
                    DType::F16 | DType::BF16 => u64::from(saved.value_half_bits(i)?),
                    DType::I64 => saved.value_i64(i)? as u64,
                    DType::F64 => saved.value_f64(i)?.to_bits(),
                    DType::F32 => (saved.value_f64(i)? as f32).to_bits() as u64,
                    DType::Bool => u64::from(saved.value_f64(i)? != 0.0),
                };
                if let Some(old) = writes.insert(target.storage_position(i), bits)
                    && old != bits
                {
                    return Err(format_error(
                        "inconsistent values for overlapping model views",
                    ));
                }
            }
        }
    }
    Ok(assignments.into_values().collect())
}

pub(crate) fn apply_assignments(assignments: Vec<(Tensor, Tensor)>) -> Result<()> {
    for (tensor, values) in assignments {
        tensor.assign_tensor(&values)?;
    }
    Ok(())
}

fn tensor_bits_equal(a: &Tensor, b: &Tensor) -> Result<bool> {
    if a.dtype() != b.dtype() || a.shape() != b.shape() {
        return Ok(false);
    }
    Ok(match a.dtype() {
        DType::I64 => a.data_i64()? == b.data_i64()?,
        DType::Bool => a.data_bool()? == b.data_bool()?,
        _ => a
            .data()
            .iter()
            .zip(b.data())
            .all(|(x, y)| x.to_bits() == y.to_bits()),
    })
}

/// Save optimizer hyperparameters, step counters and momentum estimates.
pub fn save_optimizer(path: impl AsRef<Path>, optimizer: &(impl Optimizer + ?Sized)) -> Result<()> {
    save_optimizer_with_limits(path, optimizer, CheckpointLimits::default())
}

pub fn save_optimizer_with_limits(
    path: impl AsRef<Path>,
    optimizer: &(impl Optimizer + ?Sized),
    limits: CheckpointLimits,
) -> Result<()> {
    save_named_tensors_with_limits(path, &optimizer_tensors(&optimizer.state_dict())?, limits)
}

/// Restore optimizer state into an optimizer bound to the same parameter shapes.
pub fn load_optimizer(
    path: impl AsRef<Path>,
    optimizer: &mut (impl Optimizer + ?Sized),
) -> Result<()> {
    load_optimizer_with_limits(path, optimizer, CheckpointLimits::default())
}

pub fn load_optimizer_with_limits(
    path: impl AsRef<Path>,
    optimizer: &mut (impl Optimizer + ?Sized),
    limits: CheckpointLimits,
) -> Result<()> {
    let state = parse_optimizer_tensors(load_named_tensors_with_limits(path, limits)?, limits)?;
    optimizer.load_state_dict(&state)
}

/// Save model values and optimizer state in one atomic checkpoint.
///
/// Parameter names also bind each optimizer slot to its model parameter. This
/// prevents a same-shaped parameter reorder from silently swapping momentum.
/// Use `save_training_checkpoint_with_metadata` to include progress and loader state.
pub fn save_training_checkpoint(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    optimizer: &(impl Optimizer + ?Sized),
) -> Result<()> {
    save_training_checkpoint_with_limits(path, model, optimizer, CheckpointLimits::default())
}

pub fn save_training_checkpoint_with_limits(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    optimizer: &(impl Optimizer + ?Sized),
    limits: CheckpointLimits,
) -> Result<()> {
    weights::save_records(
        path.as_ref(),
        &training_tensors(model, optimizer)?,
        limits,
        Some(weights::TRAINING),
    )
}

/// Named training records for applications that add their own namespaced state.
/// Save them using the named tensor writer and use [restore_training_tensors_checked] to resume.
pub fn training_tensors(
    model: &(impl Module + ?Sized),
    optimizer: &(impl Optimizer + ?Sized),
) -> Result<NamedTensors> {
    model.validate_initialized()?;
    let mut tensors = model_tensors(model);
    tensors.extend(model_rng_tensors(model)?);
    tensors.extend(optimizer_tensors(&optimizer.state_dict())?);
    for (index, name) in optimizer_bindings(model, optimizer)?.iter().enumerate() {
        tensors.push((
            format!("optimizer/binding/{index}"),
            Tensor::new(
                name.as_bytes().iter().map(|b| f64::from(*b)).collect(),
                vec![name.len()],
            )?,
        ));
    }
    Ok(tensors)
}

/// Validate all model values and optimizer state, then restore both together.
pub fn load_training_checkpoint(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    optimizer: &mut (impl Optimizer + ?Sized),
) -> Result<()> {
    load_training_checkpoint_with_options(path, model, optimizer, CheckpointLimits::default())
        .map(|_| ())
}

/// A portable snapshot of caller-owned training progress and random/data state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingMetadata {
    pub training: crate::train::TrainingState,
    pub scheduler: Option<crate::scheduler::SchedulerState>,
    pub scheduler_interval: crate::train::SchedulerInterval,
    pub data_rng: Option<RngState>,
    pub loader: Option<crate::data::DataLoaderState>,
    pub model_training: bool,
    pub extra: BTreeMap<String, Vec<u8>>,
    pub best_snapshot: Option<std::rc::Rc<crate::train::BestSnapshot>>,
}
impl TrainingMetadata {
    /// Compatibility convenience for validated trainer events.
    ///
    /// # Panics
    /// Panics if a manually constructed event contains invalid AMP state. Use
    /// [`Self::try_from_event`] when accepting caller-constructed event values.
    pub fn from_event(event: &crate::train::TrainingEvent) -> Self {
        Self::try_from_event(event).expect("validated training event")
    }
    /// Snapshot progress and optional AMP state without panicking on invalid input.
    pub fn try_from_event(event: &crate::train::TrainingEvent) -> Result<Self> {
        let mut extra: BTreeMap<String, Vec<u8>> = event
            .amp
            .as_ref()
            .map(|state| -> Result<_> {
                Ok(
                    // Trainer events contain validated boundary states. Preserve the
                    // versioned extension without changing the checkpoint wire format.
                    (crate::train::TRAINER_AMP_KEY.to_owned(), state.to_bytes()?),
                )
            })
            .transpose()?
            .into_iter()
            .collect();
        if let Some(source) = &event.batch_source {
            extra.insert(
                crate::train::BATCH_SOURCE_KEY.to_owned(),
                source.to_bytes()?,
            );
        }
        Ok(Self {
            training: event.state.clone(),
            scheduler: event.scheduler.clone(),
            scheduler_interval: event.scheduler_interval,
            best_snapshot: event.best_snapshot.clone(),
            extra,
            ..Default::default()
        })
    }
}

pub fn save_training_checkpoint_with_metadata(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    optimizer: &(impl Optimizer + ?Sized),
    metadata: &TrainingMetadata,
) -> Result<()> {
    save_training_checkpoint_with_options(
        path,
        model,
        optimizer,
        metadata,
        CheckpointLimits::default(),
    )
}

pub fn save_training_checkpoint_with_options(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    optimizer: &(impl Optimizer + ?Sized),
    metadata: &TrainingMetadata,
    limits: CheckpointLimits,
) -> Result<()> {
    let mut tensors = training_tensors(model, optimizer)?;
    tensors.extend(metadata_tensors(
        metadata,
        model.is_training(),
        WeightFormat::for_path(&path),
    )?);
    weights::save_records(path.as_ref(), &tensors, limits, Some(weights::TRAINING))
}

pub fn load_training_checkpoint_with_metadata(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    optimizer: &mut (impl Optimizer + ?Sized),
) -> Result<TrainingMetadata> {
    load_training_checkpoint_with_options(path, model, optimizer, CheckpointLimits::default())
}

/// Restore tensor, optimizer and module RNG state and return validated caller state.
/// Callers apply returned scheduler, loader and progress snapshots before continuing.
pub fn load_training_checkpoint_with_options(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    optimizer: &mut (impl Optimizer + ?Sized),
    limits: CheckpointLimits,
) -> Result<TrainingMetadata> {
    let tensors = load_named_tensors_with_limits(path, limits)?;
    restore_training_records(tensors, model, optimizer, limits)
}
type PreparedTraining = (
    TrainingMetadata,
    Vec<(Tensor, Tensor)>,
    NamedRngStates,
    OptimizerState,
);
fn prepare_training_records(
    tensors: NamedTensors,
    model: &(impl Module + ?Sized),
    optimizer: &(impl Optimizer + ?Sized),
    limits: CheckpointLimits,
) -> Result<PreparedTraining> {
    let mut model_values = Vec::new();
    let mut optimizer_values = BTreeMap::new();
    let mut metadata_values = Vec::new();
    for (name, tensor) in tensors {
        if name.starts_with("optimizer/") {
            optimizer_values.insert(name, tensor);
        } else if name.starts_with("metadata/") {
            metadata_values.push((name, tensor));
        } else {
            model_values.push((name, tensor));
        }
    }
    for (index, expected) in optimizer_bindings(model, optimizer)?.iter().enumerate() {
        let key = format!("optimizer/binding/{index}");
        let binding = optimizer_values
            .remove(&key)
            .ok_or_else(|| format_error("missing optimizer parameter binding"))?;
        let values = binding.data();
        if binding.shape() != [expected.len()]
            || values.len() != expected.len()
            || !values
                .iter()
                .zip(expected.as_bytes())
                .all(|(value, byte)| *value == f64::from(*byte))
        {
            return Err(format_error("optimizer parameter binding mismatch"));
        }
    }
    let metadata = parse_metadata_tensors(metadata_values)?;
    let (model_values, rng) = split_model_rng(model_values)?;
    if !rng.is_empty() {
        model.validate_rng_states(&rng)?;
    }
    let assignments = validate_assignments(&model_tensors(model), &model_values)?;
    validate_model_state(model, &model_values)?;
    let state = parse_optimizer_tensors(optimizer_values.into_iter().collect(), limits)?;
    if let Some(schedule) = &metadata.scheduler
        && (schedule.current_lrs.len() != state.param_groups.len()
            || !schedule
                .current_lrs
                .iter()
                .zip(&state.param_groups)
                .all(|(&rate, group)| rate == group.learning_rate))
    {
        return Err(format_error(
            "checkpoint scheduler rates do not match optimizer parameter groups",
        ));
    }
    if let Some(schedule) = &metadata.scheduler {
        crate::scheduler::validate_checkpoint_momentums(schedule, &state)?;
    }
    if let Some(best) = &metadata.best_snapshot {
        let historical = best.metadata()?;
        if historical.training.best_validation_loss != metadata.training.best_validation_loss
            || historical.training.epoch > metadata.training.epoch
            || historical.training.global_step > metadata.training.global_step
            || historical.training.batch_cursor != 0
        {
            return Err(format_error(
                "historical best snapshot does not match outer training progress",
            ));
        }
        match (&metadata.scheduler, &historical.scheduler) {
            (Some(current), Some(previous))
                if current.kind == previous.kind
                    && current.config == previous.config
                    && current.base_lrs.len() == previous.base_lrs.len() => {}
            (None, None) => {}
            _ => {
                return Err(format_error(
                    "historical best scheduler does not match checkpoint scheduler",
                ));
            }
        }
    }
    Ok((metadata, assignments, rng, state))
}
/// Validate and apply a snapshot produced by [training_tensors]. Pass only
/// the original training records, with application-specific entries removed.
pub fn restore_training_tensors_checked(
    tensors: Vec<(String, Tensor)>,
    model: &(impl Module + ?Sized),
    optimizer: &mut (impl Optimizer + ?Sized),
    check: impl FnOnce(&OptimizerState) -> Result<()>,
) -> Result<TrainingMetadata> {
    let mut keys = std::collections::HashSet::new();
    if tensors.iter().any(|(k, _)| !keys.insert(k)) {
        return Err(format_error("duplicate training record"));
    }
    let prepared =
        prepare_training_records(tensors, model, optimizer, CheckpointLimits::default())?;
    model.validate_rng_states(&prepared.2)?;
    check(&prepared.3)?;
    apply_training_records(prepared, model, optimizer)
}

fn restore_training_records(
    tensors: NamedTensors,
    model: &(impl Module + ?Sized),
    optimizer: &mut (impl Optimizer + ?Sized),
    limits: CheckpointLimits,
) -> Result<TrainingMetadata> {
    let prepared = prepare_training_records(tensors, model, optimizer, limits)?;
    apply_training_records(prepared, model, optimizer)
}
fn apply_training_records(
    (metadata, assignments, rng, state): PreparedTraining,
    model: &(impl Module + ?Sized),
    optimizer: &mut (impl Optimizer + ?Sized),
) -> Result<TrainingMetadata> {
    if let Some(best) = &metadata.best_snapshot {
        validate_best_snapshot_for(best, model, optimizer)?;
    }
    // Optimizers validate their complete state before changing any fields.
    optimizer.load_state_dict(&state)?;
    apply_assignments(assignments)?;
    if !rng.is_empty() {
        model.load_rng_states(&rng)?;
    }
    Ok(metadata)
}

pub(crate) fn capture_best_snapshot(
    model: &(impl Module + ?Sized),
    optimizer: &(impl Optimizer + ?Sized),
    progress: &crate::train::TrainingState,
    scheduler: Option<crate::scheduler::SchedulerState>,
    scheduler_interval: crate::train::SchedulerInterval,
    amp: Option<&crate::train::TrainerAmpState>,
    source: Option<&crate::train::BatchSourceState>,
) -> Result<crate::train::BestSnapshot> {
    let mut metadata = TrainingMetadata {
        training: progress.clone(),
        scheduler,
        scheduler_interval,
        extra: amp
            .map(|state| -> Result<_> {
                Ok((crate::train::TRAINER_AMP_KEY.to_owned(), state.to_bytes()?))
            })
            .transpose()?
            .into_iter()
            .collect(),
        ..Default::default()
    };
    if let Some(source) = source {
        metadata.extra.insert(
            crate::train::BATCH_SOURCE_KEY.to_owned(),
            source.to_bytes()?,
        );
    }
    let mut records = training_tensors(model, optimizer)?;
    records.extend(metadata_tensors(
        &metadata,
        model.is_training(),
        WeightFormat::Nfg,
    )?);
    Ok(crate::train::BestSnapshot {
        // In-memory Trainer history retains its compact, checksummed encoding.
        bytes: encode_named_tensors_with_format(&records, WeightFormat::Nfg)?,
    })
}
pub(crate) fn validate_best_snapshot_bytes(bytes: &[u8]) -> Result<()> {
    let records = decode_named_tensors(bytes)?;
    if records.iter().any(|(n, _)| n == "metadata/best_snapshot")
        || !records.iter().any(|(n, _)| n == "optimizer/meta")
        || !records.iter().any(|(n, _)| n == "metadata/training")
    {
        return Err(format_error("invalid or recursively nested best snapshot"));
    }
    parse_metadata_tensors(
        records
            .into_iter()
            .filter(|(n, _)| n.starts_with("metadata/"))
            .collect(),
    )?;
    Ok(())
}
pub(crate) fn best_snapshot_metadata(
    snapshot: &crate::train::BestSnapshot,
) -> Result<TrainingMetadata> {
    parse_metadata_tensors(
        decode_named_tensors(&snapshot.bytes)?
            .into_iter()
            .filter(|(n, _)| n.starts_with("metadata/"))
            .collect(),
    )
}
pub(crate) fn validate_best_snapshot_for(
    snapshot: &crate::train::BestSnapshot,
    model: &(impl Module + ?Sized),
    optimizer: &mut (impl Optimizer + ?Sized),
) -> Result<TrainingMetadata> {
    let (metadata, _, _, state) = prepare_training_records(
        decode_named_tensors(&snapshot.bytes)?,
        model,
        optimizer,
        CheckpointLimits::default(),
    )?;
    let original = optimizer.state_dict();
    optimizer.load_state_dict(&state)?;
    optimizer.load_state_dict(&original)?;
    Ok(metadata)
}
pub(crate) fn restore_best_snapshot(
    snapshot: &crate::train::BestSnapshot,
    model: &(impl Module + ?Sized),
    optimizer: &mut (impl Optimizer + ?Sized),
) -> Result<TrainingMetadata> {
    restore_training_records(
        decode_named_tensors(&snapshot.bytes)?,
        model,
        optimizer,
        CheckpointLimits::default(),
    )
}

fn metadata_tensors(
    metadata: &TrainingMetadata,
    training: bool,
    format: WeightFormat,
) -> Result<NamedTensors> {
    validate_amp_metadata(metadata)?;
    let mut values = Vec::new();
    let state = &metadata.training;
    let mut progress = BlobWriter::default();
    progress.u64(state.epoch as u64);
    progress.u64(state.global_step);
    progress.u64(state.batch_cursor as u64);
    progress.optional(state.best_validation_loss)?;
    progress.u64(state.epochs_without_improvement as u64);
    progress.flag(training);
    values.push(("metadata/training".into(), bytes_tensor(&progress.0)?));
    if let Some(best) = &metadata.best_snapshot {
        validate_best_snapshot_bytes(best.as_bytes())?;
        let bytes = best.as_bytes();
        let transcoded;
        let payload = if bytes.starts_with(MAGIC) == (format == WeightFormat::Nfg) {
            bytes
        } else {
            transcoded = encode_named_tensors_with_format(&decode_named_tensors(bytes)?, format)?;
            &transcoded
        };
        values.push(("metadata/best_snapshot".into(), bytes_tensor(payload)?));
    }
    if let Some(state) = &metadata.data_rng {
        state.validate()?;
        let mut bytes = BlobWriter::default();
        bytes.u64(state.state);
        bytes.optional(state.spare)?;
        values.push(("metadata/data_rng".into(), bytes_tensor(&bytes.0)?));
    }
    if let Some(state) = &metadata.loader {
        let bytes = state.to_bytes();
        crate::data::DataLoaderState::from_bytes(&bytes)?;
        values.push(("metadata/loader".into(), bytes_tensor(&bytes)?));
    }
    if let Some(state) = &metadata.scheduler {
        values.push(("metadata/scheduler".into(), state.to_tensor()?));
    }
    if metadata.scheduler_interval == crate::train::SchedulerInterval::OptimizerStep {
        if metadata
            .scheduler
            .as_ref()
            .is_none_or(|s| s.steps != metadata.training.global_step)
        {
            return Err(format_error(
                "optimizer-step interval requires matching scheduler/global_step",
            ));
        }
        values.push(("metadata/scheduler_interval".into(), bytes_tensor(&[1])?));
    }
    for (name, bytes) in &metadata.extra {
        if name.is_empty() {
            return Err(format_error("empty custom metadata name"));
        }
        values.push((format!("metadata/extra/{name}"), bytes_tensor(bytes)?));
    }
    Ok(values)
}

fn parse_metadata_tensors(values: NamedTensors) -> Result<TrainingMetadata> {
    let mut metadata = TrainingMetadata::default();
    let mut seen = BTreeSet::new();
    for (name, tensor) in values {
        if !seen.insert(name.clone()) {
            return Err(format_error("duplicate metadata name"));
        }
        let bytes = tensor_bytes(&tensor)?;
        let mut reader = BlobReader::new(&bytes);
        match name.as_str() {
            "metadata/best_snapshot" => {
                metadata.best_snapshot = Some(std::rc::Rc::new(
                    crate::train::BestSnapshot::from_bytes(bytes)?,
                ));
            }
            "metadata/training" => {
                metadata.training = crate::train::TrainingState {
                    epoch: reader.usize()?,
                    global_step: reader.u64()?,
                    batch_cursor: reader.usize()?,
                    best_validation_loss: reader.optional()?,
                    epochs_without_improvement: reader.usize()?,
                };
                metadata.model_training = reader.flag()?;
                reader.finish()?;
            }
            "metadata/data_rng" => {
                let state = RngState {
                    state: reader.u64()?,
                    spare: reader.optional()?,
                };
                state.validate()?;
                reader.finish()?;
                metadata.data_rng = Some(state);
            }
            "metadata/loader" => {
                metadata.loader = Some(crate::data::DataLoaderState::from_bytes(&bytes)?);
            }
            "metadata/scheduler" => {
                metadata.scheduler = Some(crate::scheduler::SchedulerState::from_reader(reader)?);
            }
            "metadata/scheduler_interval" => {
                metadata.scheduler_interval = match reader.byte()? {
                    0 => crate::train::SchedulerInterval::Epoch,
                    1 => crate::train::SchedulerInterval::OptimizerStep,
                    _ => return Err(format_error("unknown scheduler interval")),
                };
                reader.finish()?;
            }
            name => {
                let key = name
                    .strip_prefix("metadata/extra/")
                    .filter(|key| !key.is_empty())
                    .ok_or_else(|| format_error("unknown metadata record"))?;
                metadata.extra.insert(key.to_owned(), bytes);
            }
        }
    }
    if !seen.is_empty() && !seen.contains("metadata/training") {
        return Err(format_error("metadata lacks training progress"));
    }
    if metadata.scheduler_interval == crate::train::SchedulerInterval::OptimizerStep {
        let state = metadata
            .scheduler
            .as_ref()
            .ok_or_else(|| format_error("optimizer-step interval lacks scheduler"))?;
        if state.steps != metadata.training.global_step {
            return Err(format_error(
                "optimizer-step scheduler counter differs from global_step",
            ));
        }
    }
    if metadata.training.epochs_without_improvement > metadata.training.epoch {
        return Err(format_error(
            "early stopping counter exceeds completed epochs",
        ));
    }
    validate_amp_metadata(&metadata)?;
    Ok(metadata)
}

/// Reserved trainer state is validated before committing model/optimizer state;
/// arbitrary user extension keys continue to carry opaque bytes.
fn validate_amp_metadata(metadata: &TrainingMetadata) -> Result<()> {
    validate_source_metadata(metadata)?;
    let current = crate::train::TrainerAmpState::from_metadata(metadata)?;
    if let Some(best) = &metadata.best_snapshot {
        let historical = crate::train::TrainerAmpState::from_metadata(&best.metadata()?)?;
        crate::train::TrainerAmpState::validate_pair(current.as_ref(), historical.as_ref())?;
    }
    Ok(())
}

fn validate_source_metadata(metadata: &TrainingMetadata) -> Result<()> {
    if let Some(source) = crate::train::BatchSourceState::from_metadata(metadata)? {
        let progress = &metadata.training;
        let epoch = if progress.batch_cursor == 0 {
            progress.epoch
        } else {
            progress
                .epoch
                .checked_add(1)
                .ok_or_else(|| format_error("source epoch overflow"))?
        };
        if source.epoch != epoch
            || (progress.batch_cursor == 0 && !source.exhausted)
            || (progress.batch_cursor != 0 && source.batch_cursor != progress.batch_cursor)
        {
            return Err(format_error("source cursor differs from training progress"));
        }
        if let Some(best) = &metadata.best_snapshot {
            let historical = crate::train::BatchSourceState::from_metadata(&best.metadata()?)?
                .ok_or_else(|| format_error("best snapshot lacks batch source state"))?;
            if source.schema != historical.schema
                || source.batch_size != historical.batch_size
                || source.accumulation_steps != historical.accumulation_steps
                || source.drop_last != historical.drop_last
                || source.shuffle != historical.shuffle
                || source.seed.wrapping_sub(source.epoch as u64)
                    != historical.seed.wrapping_sub(historical.epoch as u64)
            {
                return Err(format_error("best snapshot batch source differs"));
            }
        }
    } else if let Some(best) = &metadata.best_snapshot
        && crate::train::BatchSourceState::from_metadata(&best.metadata()?)?.is_some()
    {
        return Err(format_error(
            "outer metadata lacks best snapshot batch source state",
        ));
    }
    Ok(())
}

fn bytes_tensor(bytes: &[u8]) -> Result<Tensor> {
    let mut values = Vec::with_capacity(bytes.len().div_ceil(8) + 1);
    values.push(i64::try_from(bytes.len()).map_err(|_| format_error("metadata blob too large"))?);
    for chunk in bytes.chunks(8) {
        let mut packed = [0; 8];
        packed[..chunk.len()].copy_from_slice(chunk);
        values.push(i64::from_le_bytes(packed));
    }
    let length = values.len();
    Tensor::from_i64(values, vec![length])
}
fn tensor_bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    if tensor.dtype() != DType::I64 || tensor.shape() != [tensor.numel()] || tensor.numel() == 0 {
        return Err(format_error("metadata blob must be an I64 vector"));
    }
    let values = tensor.data_i64()?;
    let length =
        usize::try_from(values[0]).map_err(|_| format_error("invalid metadata blob length"))?;
    if length.div_ceil(8) != values.len() - 1 {
        return Err(format_error("metadata blob length mismatch"));
    }
    let mut bytes = Vec::with_capacity((values.len() - 1) * 8);
    for &value in &values[1..] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    if bytes[length..].iter().any(|&value| value != 0) {
        return Err(format_error("nonzero metadata padding"));
    }
    bytes.truncate(length);
    Ok(bytes)
}

#[derive(Default)]
struct BlobWriter(Vec<u8>);
impl BlobWriter {
    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    fn flag(&mut self, value: bool) {
        self.0.push(u8::from(value));
    }
    fn optional(&mut self, value: Option<f64>) -> Result<()> {
        self.flag(value.is_some());
        if let Some(value) = value {
            self.f64(value)?;
        }
        Ok(())
    }
    fn f64(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(format_error("nonfinite training metadata"));
        }
        self.0.extend_from_slice(&value.to_le_bytes());
        Ok(())
    }
    fn vector(&mut self, values: &[f64]) -> Result<()> {
        self.u64(values.len() as u64);
        for &value in values {
            self.f64(value)?;
        }
        Ok(())
    }
}
struct BlobReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}
impl<'a> BlobReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = self
            .offset
            .checked_add(N)
            .ok_or_else(|| format_error("metadata length overflow"))?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| format_error("truncated training metadata"))?
            .try_into()
            .map_err(|_| format_error("truncated training metadata"))?;
        self.offset = end;
        Ok(value)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }
    fn flag(&mut self) -> Result<bool> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(format_error("invalid metadata flag")),
        }
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?)
            .map_err(|_| format_error("metadata integer exceeds platform capacity"))
    }
    fn f64(&mut self) -> Result<f64> {
        let value = f64::from_le_bytes(self.bytes()?);
        if !value.is_finite() {
            return Err(format_error("nonfinite training metadata"));
        }
        Ok(value)
    }
    fn optional(&mut self) -> Result<Option<f64>> {
        if self.flag()? {
            Ok(Some(self.f64()?))
        } else {
            Ok(None)
        }
    }
    fn vector(&mut self) -> Result<Vec<f64>> {
        let length = self.usize()?;
        if length > (self.bytes.len() - self.offset) / 8 {
            return Err(format_error("invalid metadata vector length"));
        }
        (0..length).map(|_| self.f64()).collect()
    }
    fn finish(&self) -> Result<()> {
        if self.offset != self.bytes.len() {
            return Err(format_error("trailing training metadata"));
        }
        Ok(())
    }
}
impl crate::scheduler::SchedulerState {
    /// A single named tensor suitable for a device checkpoint's extra state.
    pub fn to_tensor(&self) -> Result<Tensor> {
        self.validate()?;
        let mut bytes = BlobWriter::default();
        bytes.0.push(scheduler_kind_tag(&self.kind));
        bytes.u64(self.steps);
        bytes.optional(self.best)?;
        bytes.u64(self.bad_epochs);
        bytes.vector(&self.base_lrs)?;
        bytes.vector(&self.current_lrs)?;
        bytes.vector(&self.config)?;
        bytes_tensor(&bytes.0)
    }

    /// Validate and restore a scheduler snapshot encoded by [Self::to_tensor].
    pub fn from_tensor(value: &Tensor) -> Result<Self> {
        Self::from_reader(BlobReader::new(&tensor_bytes(value)?))
    }
    fn from_reader(mut reader: BlobReader<'_>) -> Result<Self> {
        let kind = parse_scheduler_kind(reader.byte()?)?;
        let steps = reader.u64()?;
        let best = reader.optional()?;
        let bad_epochs = reader.u64()?;
        let state = crate::scheduler::SchedulerState {
            kind,
            steps,
            best,
            bad_epochs,
            base_lrs: reader.vector()?,
            current_lrs: reader.vector()?,
            config: reader.vector()?,
        };
        reader.finish()?;
        state.validate()?;
        Ok(state)
    }
}

fn scheduler_kind_tag(kind: &crate::scheduler::SchedulerKind) -> u8 {
    use crate::scheduler::SchedulerKind::*;
    match kind {
        Step => 0,
        Cosine => 1,
        Warmup => 2,
        Plateau => 3,
        Exponential => 4,
        MultiStep => 5,
        Linear => 6,
        Polynomial => 7,
        Constant => 8,
        CosineWarmRestarts => 9,
        OneCycle => 10,
        Cyclic => 11,
        Sequential => 12,
        Chained => 13,
        OneCycleMomentum => 14,
        CyclicMomentum => 15,
    }
}
fn parse_scheduler_kind(tag: u8) -> Result<crate::scheduler::SchedulerKind> {
    use crate::scheduler::SchedulerKind::*;
    match tag {
        0 => Ok(Step),
        1 => Ok(Cosine),
        2 => Ok(Warmup),
        3 => Ok(Plateau),
        4 => Ok(Exponential),
        5 => Ok(MultiStep),
        6 => Ok(Linear),
        7 => Ok(Polynomial),
        8 => Ok(Constant),
        9 => Ok(CosineWarmRestarts),
        10 => Ok(OneCycle),
        11 => Ok(Cyclic),
        12 => Ok(Sequential),
        13 => Ok(Chained),
        14 => Ok(OneCycleMomentum),
        15 => Ok(CyclicMomentum),
        _ => Err(format_error("unknown scheduler kind")),
    }
}

fn optimizer_bindings(
    model: &(impl Module + ?Sized),
    optimizer: &(impl Optimizer + ?Sized),
) -> Result<Vec<String>> {
    model.validate_initialized()?;
    let mut names = BTreeMap::new();
    for (name, tensor) in model.named_parameters() {
        names.entry(tensor.id()).or_insert(name);
    }
    optimizer
        .parameters()
        .iter()
        .map(|parameter| {
            names.get(&parameter.id()).cloned().ok_or_else(|| {
                Error::InvalidArgument("optimizer contains a parameter outside this model".into())
            })
        })
        .collect()
}

fn optimizer_tensors(state: &OptimizerState) -> Result<Vec<(String, Tensor)>> {
    let count = state.parameter_shapes.len();
    if state.parameter_steps.len() != count
        || state.first_moments.len() != count
        || state.second_moments.len() != count
        || state.extra_moments.len() != count
    {
        return Err(format_error("inconsistent optimizer state lengths"));
    }
    let mut metadata = vec![2.0, optimizer_kind_tag(&state.kind)];
    push_integer(&mut metadata, state.step);
    metadata.push(state.learning_rate);
    push_integer(&mut metadata, state.config.len() as u64);
    metadata.extend_from_slice(&state.config);
    push_integer(&mut metadata, count as u64);
    let mut tensors = Vec::new();
    for index in 0..count {
        let shape = &state.parameter_shapes[index];
        push_integer(&mut metadata, shape.len() as u64);
        for &dimension in shape {
            push_integer(&mut metadata, dimension as u64);
        }
        push_integer(&mut metadata, state.parameter_steps[index]);
        for (name, moments) in [
            ("first", &state.first_moments[index]),
            ("second", &state.second_moments[index]),
            ("extra", &state.extra_moments[index]),
        ] {
            push_integer(&mut metadata, moments.len() as u64);
            if !moments.is_empty() {
                tensors.push((
                    format!("optimizer/{name}/{index}"),
                    Tensor::new(moments.clone(), vec![moments.len()])?,
                ));
            }
        }
    }
    push_integer(&mut metadata, state.param_groups.len() as u64);
    for group in &state.param_groups {
        push_integer(&mut metadata, group.parameter_indices.len() as u64);
        for &index in &group.parameter_indices {
            push_integer(&mut metadata, index as u64);
        }
        metadata.push(group.learning_rate);
        metadata.push(group.weight_decay);
    }
    tensors.push((
        "optimizer/meta".into(),
        Tensor::new(metadata.clone(), vec![metadata.len()])?,
    ));
    Ok(tensors)
}

fn parse_optimizer_tensors(
    tensors: Vec<(String, Tensor)>,
    limits: CheckpointLimits,
) -> Result<OptimizerState> {
    let mut tensors: BTreeMap<_, _> = tensors.into_iter().collect();
    let metadata = tensors
        .remove("optimizer/meta")
        .ok_or_else(|| format_error("missing optimizer metadata"))?;
    if metadata.shape() != [metadata.numel()] {
        return Err(format_error("optimizer metadata must be a vector"));
    }
    let values = metadata.data();
    let mut reader = MetadataReader {
        values: &values,
        offset: 0,
    };
    let version = reader.value()?;
    if version != 1.0 && version != 2.0 {
        return Err(format_error("unsupported optimizer metadata version"));
    }
    let kind = parse_optimizer_kind(reader.value()?)?;
    let step = reader.integer()?;
    let learning_rate = reader.value()?;
    let config_len = reader.usize()?;
    if config_len > 16 || config_len > reader.remaining() {
        return Err(format_error("invalid optimizer configuration length"));
    }
    let mut config = Vec::with_capacity(config_len);
    for _ in 0..config_len {
        config.push(reader.value()?);
    }
    let count = reader.usize()?;
    if count > limits.max_tensors || count > reader.remaining() / 8 {
        return Err(format_error("invalid optimizer parameter count"));
    }
    let mut parameter_shapes = Vec::new();
    let mut parameter_steps = Vec::new();
    let mut first_moments = Vec::new();
    let mut second_moments = Vec::new();
    let mut extra_moments = Vec::new();
    for index in 0..count {
        let rank = reader.usize()?;
        if rank > limits.max_rank || rank > reader.remaining() / 2 {
            return Err(format_error("invalid optimizer parameter rank"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(reader.usize()?);
        }
        validate_shape(&shape, limits)?;
        parameter_shapes.push(shape);
        parameter_steps.push(reader.integer()?);
        for (name, target) in [
            ("first", &mut first_moments),
            ("second", &mut second_moments),
            ("extra", &mut extra_moments),
        ] {
            if version == 1.0 && name == "extra" {
                target.push(Vec::new());
                continue;
            }
            let length = reader.usize()?;
            if length > limits.max_elements {
                return Err(format_error("optimizer moment length exceeds limit"));
            }
            if length == 0 {
                target.push(Vec::new());
            } else {
                let moment = tensors
                    .remove(&format!("optimizer/{name}/{index}"))
                    .ok_or_else(|| format_error("missing optimizer moments"))?;
                if moment.shape() != [length] {
                    return Err(format_error("optimizer moment shape mismatch"));
                }
                target.push(moment.data());
            }
        }
    }
    let mut param_groups = Vec::new();
    if version == 2.0 {
        let groups = reader.usize()?;
        if groups > count || groups > reader.remaining() / 4 {
            return Err(format_error("invalid optimizer group count"));
        }
        for _ in 0..groups {
            let length = reader.usize()?;
            if length > count || length > reader.remaining() / 2 {
                return Err(format_error("invalid optimizer group length"));
            }
            let mut parameter_indices = Vec::new();
            for _ in 0..length {
                parameter_indices.push(reader.usize()?);
            }
            param_groups.push(ParameterGroupState {
                parameter_indices,
                learning_rate: reader.value()?,
                weight_decay: reader.value()?,
            });
        }
    } else {
        let weight_decay = match kind {
            OptimizerKind::Sgd => config.get(2),
            OptimizerKind::Adam => config.get(3),
            _ => None,
        }
        .copied()
        .unwrap_or(0.0);
        param_groups.push(ParameterGroupState {
            parameter_indices: (0..count).collect(),
            learning_rate,
            weight_decay,
        });
    }
    if reader.remaining() != 0 || !tensors.is_empty() {
        return Err(format_error("unexpected optimizer state fields"));
    }
    Ok(OptimizerState {
        kind,
        step,
        parameter_steps,
        learning_rate,
        config,
        parameter_shapes,
        first_moments,
        second_moments,
        extra_moments,
        param_groups,
    })
}

fn optimizer_kind_tag(kind: &OptimizerKind) -> f64 {
    match kind {
        OptimizerKind::Sgd => 0.0,
        OptimizerKind::Adam => 1.0,
        OptimizerKind::Rmsprop => 2.0,
        OptimizerKind::Adagrad => 3.0,
        OptimizerKind::Adadelta => 4.0,
        OptimizerKind::Adamax => 5.0,
        OptimizerKind::RAdam => 6.0,
        OptimizerKind::NAdam => 7.0,
        OptimizerKind::SparseAdam => 8.0,
        OptimizerKind::Rprop => 9.0,
        OptimizerKind::Asgd => 10.0,
        OptimizerKind::Muon => 11.0,
        OptimizerKind::Adafactor => 12.0,
    }
}
fn parse_optimizer_kind(tag: f64) -> Result<OptimizerKind> {
    match tag {
        0.0 => Ok(OptimizerKind::Sgd),
        1.0 => Ok(OptimizerKind::Adam),
        2.0 => Ok(OptimizerKind::Rmsprop),
        3.0 => Ok(OptimizerKind::Adagrad),
        4.0 => Ok(OptimizerKind::Adadelta),
        5.0 => Ok(OptimizerKind::Adamax),
        6.0 => Ok(OptimizerKind::RAdam),
        7.0 => Ok(OptimizerKind::NAdam),
        8.0 => Ok(OptimizerKind::SparseAdam),
        9.0 => Ok(OptimizerKind::Rprop),
        10.0 => Ok(OptimizerKind::Asgd),
        11.0 => Ok(OptimizerKind::Muon),
        12.0 => Ok(OptimizerKind::Adafactor),
        _ => Err(format_error("unknown optimizer kind")),
    }
}

fn push_integer(values: &mut Vec<f64>, value: u64) {
    values.push(f64::from(value as u32));
    values.push(f64::from((value >> 32) as u32));
}

struct MetadataReader<'a> {
    values: &'a [f64],
    offset: usize,
}

impl MetadataReader<'_> {
    fn remaining(&self) -> usize {
        self.values.len() - self.offset
    }
    fn value(&mut self) -> Result<f64> {
        let value = *self
            .values
            .get(self.offset)
            .ok_or_else(|| format_error("truncated optimizer metadata"))?;
        self.offset += 1;
        if !value.is_finite() {
            return Err(format_error("nonfinite optimizer metadata"));
        }
        Ok(value)
    }
    fn integer(&mut self) -> Result<u64> {
        let low = self.value()?;
        let high = self.value()?;
        if [low, high]
            .iter()
            .any(|value| value.fract() != 0.0 || *value < 0.0 || *value > f64::from(u32::MAX))
        {
            return Err(format_error("invalid optimizer integer metadata"));
        }
        Ok(low as u64 | ((high as u64) << 32))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.integer()?)
            .map_err(|_| format_error("optimizer integer exceeds platform capacity"))
    }
}

fn validate_model_state(model: &(impl Module + ?Sized), values: &[(String, Tensor)]) -> Result<()> {
    model.validate_initialized()?;
    // Match Module::state_dict's parameter-then-buffer precedence. The binary
    // format keeps namespaces separate, including legacy same-named entries.
    let mut state = BTreeMap::new();
    for namespace in ["parameter/", "buffer/"] {
        for (name, value) in values {
            if let Some(name) = name.strip_prefix(namespace) {
                state.insert(name.to_owned(), value.clone());
            }
        }
    }
    model.validate_state_dict(&state)
}

fn model_tensors(model: &(impl Module + ?Sized)) -> Vec<(String, Tensor)> {
    model
        .named_parameters()
        .into_iter()
        .map(|(name, tensor)| (format!("parameter/{name}"), tensor))
        .chain(
            model
                .named_buffers()
                .into_iter()
                .map(|(name, tensor)| (format!("buffer/{name}"), tensor)),
        )
        .collect()
}

fn format_error(message: impl Into<String>) -> Error {
    Error::Format(message.into())
}

fn dtype_tag(dtype: DType) -> u8 {
    match dtype {
        DType::F16 => 4,
        DType::BF16 => 5,
        DType::F64 => 0,
        DType::F32 => 1,
        DType::I64 => 2,
        DType::Bool => 3,
    }
}
fn parse_dtype(tag: u8) -> Result<DType> {
    match tag {
        0 => Ok(DType::F64),
        1 => Ok(DType::F32),
        2 => Ok(DType::I64),
        3 => Ok(DType::Bool),
        4 => Ok(DType::F16),
        5 => Ok(DType::BF16),
        _ => Err(format_error("unknown tensor dtype")),
    }
}
fn dtype_width(dtype: DType) -> usize {
    match dtype {
        DType::F16 | DType::BF16 => 2,
        DType::F64 | DType::I64 => 8,
        DType::F32 => 4,
        DType::Bool => 1,
    }
}

fn checked_sum(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| format_error("checkpoint size overflow"))
}

fn checked_product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| format_error("checkpoint size overflow"))
}

fn validate_name(name: &str, limits: CheckpointLimits) -> Result<()> {
    if name.is_empty() || name.len() > limits.max_name_bytes {
        return Err(format_error("invalid tensor name length"));
    }
    Ok(())
}

fn validate_shape(shape: &[usize], limits: CheckpointLimits) -> Result<usize> {
    if shape.len() > limits.max_rank {
        return Err(format_error("tensor rank exceeds the configured limit"));
    }
    if shape.contains(&0) {
        return Ok(0);
    }
    let mut elements = 1_usize;
    for &dimension in shape {
        elements = checked_product(elements, dimension)?;
    }
    if elements > limits.max_elements {
        return Err(format_error("element count exceeds the configured limit"));
    }
    Ok(elements)
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or_else(|| format_error("record size overflow"))?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| format_error("truncated checkpoint"))?;
        self.offset = end;
        Ok(slice)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| format_error("truncated integer"))?,
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| format_error("truncated integer"))?,
        ))
    }
}

fn validate_stream_schema(
    tensors: &[(String, Tensor)],
    limits: CheckpointLimits,
) -> Result<BTreeMap<&String, &Tensor>> {
    limits.validate()?;
    if tensors.len() > limits.max_tensors {
        return Err(format_error("tensor count exceeds limit"));
    }
    let mut ordered = BTreeMap::new();
    let mut size = HEADER_BYTES + CHECKSUM_BYTES;
    let mut total = 0;
    for (name, tensor) in tensors {
        validate_name(name, limits)?;
        if ordered.insert(name, tensor).is_some() {
            return Err(format_error("duplicate tensor name"));
        }
        let shape = tensor.shape();
        let count = validate_shape(&shape, limits)?;
        total = checked_sum(total, count)?;
        size = checked_sum(size, checked_sum(name.len(), 17)?)?;
        size = checked_sum(size, checked_product(shape.len(), 8)?)?;
        size = checked_sum(size, checked_product(count, dtype_width(tensor.dtype()))?)?;
        if size > limits.max_bytes || total > limits.max_elements {
            return Err(format_error("checkpoint exceeds configured limits"));
        }
    }
    Ok(ordered)
}

struct HashWriter<W> {
    writer: W,
    hash: u64,
}
impl<W: Write> HashWriter<W> {
    fn bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.writer.write_all(bytes)?;
        self.hash = hash_extend(self.hash, bytes);
        Ok(())
    }
}
fn hash_extend(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

struct StreamReader<R> {
    reader: R,
    hash: u64,
    total: usize,
    limit: usize,
}
impl<R: Read> StreamReader<R> {
    fn raw(&mut self, bytes: &mut [u8]) -> Result<()> {
        self.total = checked_sum(self.total, bytes.len())?;
        if self.total > self.limit {
            return Err(format_error("checkpoint byte limit exceeded"));
        }
        self.reader.read_exact(bytes).map_err(|error| {
            if error.kind() == std::io::ErrorKind::UnexpectedEof {
                format_error("truncated checkpoint")
            } else {
                error.into()
            }
        })
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.raw(&mut bytes)?;
        self.hash = hash_extend(self.hash, &bytes);
        Ok(bytes)
    }
    fn blob(&mut self, length: usize) -> Result<Vec<u8>> {
        if length > self.limit.saturating_sub(self.total) {
            return Err(format_error("record exceeds checkpoint byte limit"));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| format_error("cannot allocate checkpoint record"))?;
        bytes.resize(length, 0);
        self.raw(&mut bytes)?;
        self.hash = hash_extend(self.hash, &bytes);
        Ok(bytes)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn finish(mut self) -> Result<()> {
        let mut stored = [0; 8];
        self.raw(&mut stored)?;
        if self.hash != u64::from_le_bytes(stored) {
            return Err(format_error("checksum mismatch"));
        }
        let mut extra = [0];
        if self.reader.read(&mut extra)? != 0 {
            return Err(format_error("trailing checkpoint bytes"));
        }
        Ok(())
    }
}

fn read_named_stream(reader: impl Read, limits: CheckpointLimits) -> Result<Vec<(String, Tensor)>> {
    limits.validate()?;
    let mut reader = StreamReader {
        reader,
        hash: 0xcbf29ce484222325,
        total: 0,
        limit: limits.max_bytes,
    };
    if reader.bytes::<8>()? != *MAGIC {
        return Err(format_error("unrecognized checkpoint magic"));
    }
    let version = reader.u32()?;
    if version != 1 && version != VERSION {
        return Err(format_error("unsupported checkpoint version"));
    }
    let count = reader.u32()? as usize;
    if count > limits.max_tensors {
        return Err(format_error("tensor count exceeds limit"));
    }
    let mut names = BTreeSet::new();
    let mut tensors = Vec::new();
    let mut total = 0;
    for _ in 0..count {
        let length = reader.u32()? as usize;
        if length == 0 || length > limits.max_name_bytes {
            return Err(format_error("invalid tensor name length"));
        }
        let name = String::from_utf8(reader.blob(length)?)
            .map_err(|_| format_error("tensor name is not UTF-8"))?;
        if !names.insert(name.clone()) {
            return Err(format_error("duplicate tensor name"));
        }
        let dtype = if version == 1 {
            DType::F64
        } else {
            parse_dtype(reader.bytes::<1>()?[0])?
        };
        let rank = reader.u32()? as usize;
        if rank > limits.max_rank {
            return Err(format_error("tensor rank exceeds limit"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(
                usize::try_from(reader.u64()?)
                    .map_err(|_| format_error("dimension exceeds platform capacity"))?,
            );
        }
        let elements = validate_shape(&shape, limits)?;
        if reader.u64()? != elements as u64 {
            return Err(format_error("shape/element count mismatch"));
        }
        total = checked_sum(total, elements)?;
        if total > limits.max_elements {
            return Err(format_error("element count exceeds limit"));
        }
        let payload_bytes = checked_product(elements, dtype_width(dtype))?;
        if payload_bytes > reader.limit.saturating_sub(reader.total) {
            return Err(format_error("tensor payload exceeds byte budget"));
        }
        let tensor = match dtype {
            DType::F16 | DType::BF16 => {
                let mut bits = Vec::new();
                bits.try_reserve_exact(elements)
                    .map_err(|_| format_error("cannot allocate half payload"))?;
                for _ in 0..elements {
                    bits.push(u16::from_le_bytes(reader.bytes()?));
                }
                let tensor = if dtype == DType::F16 {
                    Tensor::from_f16_bits(bits, shape)?
                } else {
                    Tensor::from_bf16_bits(bits, shape)?
                };
                if tensor.data().iter().any(|v| !v.is_finite()) {
                    return Err(format_error("nonfinite tensor payload"));
                }
                tensor
            }
            DType::F64 | DType::F32 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elements)
                    .map_err(|_| format_error("cannot allocate tensor payload"))?;
                for _ in 0..elements {
                    let value = if dtype == DType::F64 {
                        f64::from_le_bytes(reader.bytes()?)
                    } else {
                        f64::from(f32::from_le_bytes(reader.bytes()?))
                    };
                    if !value.is_finite() {
                        return Err(format_error("nonfinite tensor payload"));
                    }
                    values.push(value);
                }
                Tensor::new_with_dtype(values, shape, dtype)?
            }
            DType::I64 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elements)
                    .map_err(|_| format_error("cannot allocate integer payload"))?;
                for _ in 0..elements {
                    values.push(i64::from_le_bytes(reader.bytes()?));
                }
                Tensor::from_i64(values, shape)?
            }
            DType::Bool => {
                let values = reader.blob(elements)?;
                if values.iter().any(|&value| value > 1) {
                    return Err(format_error("invalid boolean payload"));
                }
                Tensor::from_bool(values.into_iter().map(|v| v != 0).collect(), shape)?
            }
        };
        tensors.push((name, tensor));
    }
    reader.finish()?;
    Ok(tensors)
}

fn model_rng_tensors(model: &(impl Module + ?Sized)) -> Result<Vec<(String, Tensor)>> {
    model
        .rng_states()
        .into_iter()
        .map(|(name, state)| {
            state.validate()?;
            Ok((
                format!("rng/{name}"),
                Tensor::from_i64(
                    vec![
                        state.state as i64,
                        i64::from(state.spare.is_some()),
                        state.spare.unwrap_or(0.0).to_bits() as i64,
                    ],
                    vec![3],
                )?,
            ))
        })
        .collect()
}
type NamedTensors = Vec<(String, Tensor)>;
type NamedRngStates = Vec<(String, RngState)>;
fn split_model_rng(tensors: NamedTensors) -> Result<(NamedTensors, NamedRngStates)> {
    let mut values = Vec::new();
    let mut states = Vec::new();
    for (name, tensor) in tensors {
        if let Some(name) = name.strip_prefix("rng/") {
            if tensor.dtype() != DType::I64 || tensor.shape() != [3] {
                return Err(format_error("invalid model RNG record"));
            }
            let data = tensor.data_i64()?;
            if data[1] != 0 && data[1] != 1 {
                return Err(format_error("invalid RNG cache flag"));
            }
            let state = RngState {
                state: data[0] as u64,
                spare: if data[1] != 0 {
                    Some(f64::from_bits(data[2] as u64))
                } else {
                    None
                },
            };
            state.validate()?;
            states.push((name.to_owned(), state));
        } else {
            values.push((name, tensor));
        }
    }
    Ok((values, states))
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(crate) fn write_atomic_stream(
    path: &Path,
    write: impl FnOnce(&mut File) -> Result<()>,
) -> Result<()> {
    let name = path
        .file_name()
        .ok_or_else(|| Error::InvalidArgument("checkpoint path needs a file name".into()))?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    for _ in 0..64 {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let mut temp_name = OsString::from(".");
        temp_name.push(name);
        temp_name.push(format!(".{}.{}.tmp", std::process::id(), sequence));
        let temp_path = parent.join(temp_name);
        let opened = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp_path);
        let mut file = match opened {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        };
        let cleanup = TempFile(temp_path);
        let write_result = write(&mut file).and_then(|()| file.sync_all().map_err(Error::from));
        drop(file);
        write_result?;
        fs::rename(&cleanup.0, path)?;
        return Ok(());
    }
    Err(Error::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "cannot obtain a unique checkpoint temporary file",
    )))
}
