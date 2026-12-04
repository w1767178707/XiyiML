//! Bounded, dependency-free SafeTensors weight interchange.
//!
//! This is an owned CPU reader/writer, not mmap or zero-copy. All six supported
//! storage dtypes use little-endian C-order bytes. Noncontiguous views are packed
//! in logical order. The codec preserves nonfinite values and raw float bits;
//! model restoration retains the checkpoint layer's finite-value requirement.
//! Architecture, optimizer, RNG and training progress are not part of this format.
use crate::{DType, Error, Result, Tensor, nn::Module};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufWriter, Write},
    path::Path,
};
mod file;
mod json;
pub use file::{SafeTensorFile, TensorInfo};

const MAX_STANDARD_HEADER: usize = 100_000_000;

fn invalid(message: impl Into<String>) -> Error {
    Error::Format(format!("safetensors: {}", message.into()))
}

/// Resource bounds checked before constructing tensors. Limits concern logical
/// elements and file bytes; owned decoding also needs intermediate allocations.
#[derive(Clone, Copy, Debug)]
pub struct SafeTensorLimits {
    pub max_file_bytes: usize,
    pub max_header_bytes: usize,
    pub max_tensors: usize,
    pub max_rank: usize,
    pub max_elements: usize,
    pub max_name_bytes: usize,
    pub max_metadata_entries: usize,
    pub max_metadata_bytes: usize,
}
impl Default for SafeTensorLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 256 * 1024 * 1024,
            max_header_bytes: 8 * 1024 * 1024,
            max_tensors: 65_536,
            max_rank: 32,
            max_elements: 32 * 1024 * 1024,
            max_name_bytes: 4_096,
            max_metadata_entries: 4_096,
            max_metadata_bytes: 4 * 1024 * 1024,
        }
    }
}
impl SafeTensorLimits {
    fn validate(self) -> Result<()> {
        if self.max_file_bytes < 10
            || self.max_file_bytes >= isize::MAX as usize
            || self.max_header_bytes > MAX_STANDARD_HEADER
            || self.max_rank > 32
        {
            return Err(invalid("invalid limits"));
        }
        Ok(())
    }
}

/// Independent named weights and string metadata. Clone shares Tensor handles;
/// encode/decode creates independent contiguous leaf storage without AD history.
#[derive(Clone, Debug, Default)]
pub struct SafeTensors {
    pub tensors: BTreeMap<String, Tensor>,
    pub metadata: BTreeMap<String, String>,
}
impl SafeTensors {
    /// Reject duplicate names before building the dictionary.
    pub fn new(
        tensors: impl IntoIterator<Item = (String, Tensor)>,
        metadata: BTreeMap<String, String>,
    ) -> Result<Self> {
        let mut out = BTreeMap::new();
        for (name, tensor) in tensors {
            if name == "__metadata__" || out.insert(name, tensor).is_some() {
                return Err(invalid("reserved or duplicate tensor name"));
            }
        }
        Ok(Self {
            tensors: out,
            metadata,
        })
    }
    /// Restore an exact model state, validating schema, shared aliases and custom
    /// semantic hooks before the first assignment. Nonfinite model values are
    /// rejected, matching [`crate::checkpoint::restore_named_tensors`]. Modes,
    /// requires_grad, RNG and optimizer state are unchanged.
    pub fn restore_model(&self, model: &(impl Module + ?Sized)) -> Result<()> {
        model.validate_initialized()?;
        let targets = model
            .named_parameters()
            .into_iter()
            .chain(model.named_buffers())
            .collect::<Vec<_>>();
        // Hugging Face save_model may retain one name per tied parameter and
        // record dropped -> kept names in metadata. Honor only exact aliases
        // already present in the target architecture.
        let mut expanded = std::borrow::Cow::Borrowed(&self.tensors);
        for (name, target) in &targets {
            if self.tensors.contains_key(name) {
                continue;
            }
            if let Some(kept) = self.metadata.get(name)
                && let Some(value) = self.tensors.get(kept)
                && targets.iter().any(|(k, t)| {
                    k == kept
                        && t.storage_id() == target.storage_id()
                        && t.storage_offset() == target.storage_offset()
                        && t.shape() == target.shape()
                        && t.strides() == target.strides()
                })
            {
                expanded.to_mut().insert(name.clone(), value.clone());
            }
        }
        let values = expanded
            .iter()
            .map(|(n, t)| (n.clone(), t.clone()))
            .collect::<Vec<_>>();
        crate::checkpoint::restore_named_tensors_with_validation(&targets, &values, || {
            model.validate_state_dict(&expanded)
        })
    }
}

fn elements(shape: &[usize], limits: SafeTensorLimits) -> Result<usize> {
    if shape.len() > limits.max_rank {
        return Err(invalid("rank exceeds limit"));
    }
    // Match the core's prefix-product allocation check, including empty shapes.
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| invalid("shape size overflow"))
    })
}
fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::F32 => "F32",
        DType::F64 => "F64",
        DType::I64 => "I64",
        DType::Bool => "BOOL",
    }
}
fn parse_dtype(name: &str) -> Result<DType> {
    match name {
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        "F32" => Ok(DType::F32),
        "F64" => Ok(DType::F64),
        "I64" => Ok(DType::I64),
        "BOOL" => Ok(DType::Bool),
        _ => Err(invalid(format!(
            "unsupported dtype {name:?}; no implicit conversion"
        ))),
    }
}
fn validate_metadata(metadata: &BTreeMap<String, String>, limits: SafeTensorLimits) -> Result<()> {
    if metadata.len() > limits.max_metadata_entries {
        return Err(invalid("metadata count exceeds limit"));
    }
    let mut total = 0usize;
    for (key, value) in metadata {
        total = total
            .checked_add(key.len())
            .and_then(|v| v.checked_add(value.len()))
            .ok_or_else(|| invalid("metadata size overflow"))?;
        if total > limits.max_metadata_bytes {
            return Err(invalid("metadata bytes exceed limit"));
        }
    }
    Ok(())
}

/// Serialize weights with the default resource limits. Tensor names are ordered
/// deterministically; the standard does not require a particular key order.
pub fn encode(weights: &SafeTensors) -> Result<Vec<u8>> {
    encode_with_limits(weights, SafeTensorLimits::default())
}
pub fn encode_with_limits(weights: &SafeTensors, limits: SafeTensorLimits) -> Result<Vec<u8>> {
    let (mut out, size) = header(weights, limits)?;
    out.try_reserve_exact(size - out.len())
        .map_err(|_| invalid("cannot allocate encoded file"))?;
    for tensor in weights.tensors.values() {
        write_data(&mut out, tensor)?;
    }
    Ok(out)
}

fn header(weights: &SafeTensors, limits: SafeTensorLimits) -> Result<(Vec<u8>, usize)> {
    limits.validate()?;
    validate_metadata(&weights.metadata, limits)?;
    if weights.tensors.len() > limits.max_tensors {
        return Err(invalid("tensor count exceeds limit"));
    }
    let mut infos = Vec::with_capacity(weights.tensors.len());
    let mut total_elements = 0usize;
    let mut offset = 0usize;
    for (name, tensor) in &weights.tensors {
        if name == "__metadata__" || name.len() > limits.max_name_bytes {
            return Err(invalid("reserved tensor name or name exceeds limit"));
        }
        let count = elements(&tensor.shape(), limits)?;
        total_elements = total_elements
            .checked_add(count)
            .ok_or_else(|| invalid("total elements overflow"))?;
        if total_elements > limits.max_elements {
            return Err(invalid("total elements exceed limit"));
        }
        let bytes = count
            .checked_mul(tensor.dtype().element_size())
            .ok_or_else(|| invalid("tensor byte size overflow"))?;
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| invalid("data offset overflow"))?;
        if end > limits.max_file_bytes {
            return Err(invalid("data bytes exceed file limit"));
        }
        infos.push((
            name,
            TensorInfo {
                dtype: tensor.dtype(),
                shape: tensor.shape(),
                begin: offset,
                end,
            },
        ));
        offset = end;
    }
    let mut header = String::from("{");
    let mut first = true;
    if !weights.metadata.is_empty() {
        header.push_str("\"__metadata__\":{");
        for (i, (key, value)) in weights.metadata.iter().enumerate() {
            if i != 0 {
                header.push(',');
            }
            json::quoted(&mut header, key, limits.max_header_bytes)?;
            header.push(':');
            json::quoted(&mut header, value, limits.max_header_bytes)?;
        }
        header.push('}');
        first = false;
    }
    for (name, info) in infos {
        if !first {
            header.push(',');
        }
        first = false;
        json::quoted(&mut header, name, limits.max_header_bytes)?;
        header.push_str(":{\"dtype\":\"");
        header.push_str(dtype_name(info.dtype));
        header.push_str("\",\"shape\":[");
        for (i, dim) in info.shape.iter().enumerate() {
            if i != 0 {
                header.push(',');
            }
            header.push_str(&dim.to_string());
        }
        header.push_str("],\"data_offsets\":[");
        header.push_str(&info.begin.to_string());
        header.push(',');
        header.push_str(&info.end.to_string());
        header.push_str("]}");
        if header.len() > limits.max_header_bytes {
            return Err(invalid("header exceeds limit"));
        }
    }
    header.push('}');
    let padded = header
        .len()
        .checked_add(7)
        .ok_or_else(|| invalid("header size overflow"))?
        / 8
        * 8;
    if padded > limits.max_header_bytes {
        return Err(invalid("header exceeds limit"));
    }
    let size = 8usize
        .checked_add(padded)
        .and_then(|v| v.checked_add(offset))
        .ok_or_else(|| invalid("file size overflow"))?;
    if size > limits.max_file_bytes {
        return Err(invalid("file exceeds limit"));
    }
    let mut out = Vec::with_capacity(8 + padded);
    out.extend_from_slice(&(padded as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.resize(8 + padded, b' ');
    Ok((out, size))
}

// Buffer small typed chunks, preserving raw bits even for noncontiguous views.
fn write_values<T, const N: usize>(
    out: &mut impl Write,
    values: &[T],
    bytes: impl Fn(&T) -> [u8; N],
) -> Result<()> {
    let mut block = [0u8; 8192];
    for chunk in values.chunks(block.len() / N) {
        for (dst, value) in block.as_chunks_mut::<N>().0.iter_mut().zip(chunk) {
            dst.copy_from_slice(&bytes(value));
        }
        out.write_all(&block[..chunk.len() * N])?;
    }
    Ok(())
}
fn write_data(out: &mut impl Write, tensor: &Tensor) -> Result<()> {
    match tensor.dtype() {
        DType::F16 => write_values(out, &tensor.data_f16_bits()?, |v| v.to_le_bytes()),
        DType::BF16 => write_values(out, &tensor.data_bf16_bits()?, |v| v.to_le_bytes()),
        DType::F32 => {
            if let Some(done) =
                tensor.with_contiguous_f32(|xs| write_values(out, xs, |v| v.to_le_bytes()))
            {
                return done;
            }
            write_values(out, &tensor.data_f32_bits()?, |v| v.to_le_bytes())
        }
        DType::F64 => tensor.with_f64_data(|xs| write_values(out, xs, |v| v.to_le_bytes())),
        DType::I64 => write_values(out, &tensor.data_i64()?, |v| v.to_le_bytes()),
        DType::Bool => write_values(out, &tensor.data_bool()?, |v| [u8::from(*v)]),
    }
}

/// Decode all owned CPU weights, validating the complete header and data layout
/// before constructing any Tensor. Unknown dtypes are explicitly rejected.
pub fn decode(bytes: &[u8]) -> Result<SafeTensors> {
    decode_with_limits(bytes, SafeTensorLimits::default())
}
pub fn decode_with_limits(bytes: &[u8], limits: SafeTensorLimits) -> Result<SafeTensors> {
    limits.validate()?;
    if bytes.len() < 10 || bytes.len() > limits.max_file_bytes {
        return Err(invalid("file size outside limits"));
    }
    let header_len = usize::try_from(u64::from_le_bytes(
        bytes[..8].try_into().expect("length checked"),
    ))
    .map_err(|_| invalid("header length exceeds platform capacity"))?;
    if header_len > limits.max_header_bytes {
        return Err(invalid("header exceeds limit"));
    }
    let data_start = 8usize
        .checked_add(header_len)
        .filter(|&v| v <= bytes.len())
        .ok_or_else(|| invalid("truncated header"))?;
    let header = &bytes[8..data_start];
    let (infos, metadata) = parse_header(header, bytes.len() - data_start, limits)?;
    let tensors = infos
        .into_iter()
        .map(|(name, info)| {
            let data = &bytes[data_start + info.begin..data_start + info.end];
            tensor_from_bytes(data, info.dtype, info.shape).map(|t| (name, t))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    Ok(SafeTensors { tensors, metadata })
}
type ParsedHeader = (BTreeMap<String, TensorInfo>, BTreeMap<String, String>);
fn parse_header(
    header: &[u8],
    payload_bytes: usize,
    limits: SafeTensorLimits,
) -> Result<ParsedHeader> {
    if header.first() != Some(&b'{') {
        return Err(invalid("header must begin with object"));
    }
    let header = std::str::from_utf8(header).map_err(|_| invalid("header is not UTF-8"))?;
    let (infos, metadata) = json::parse(header, limits)?;
    let mut intervals: Vec<_> = infos.values().collect();
    intervals.sort_by_key(|info| (info.begin, info.end));
    let mut position = 0usize;
    let mut total_elements = 0usize;
    for info in intervals {
        let count = elements(&info.shape, limits)?;
        total_elements = total_elements
            .checked_add(count)
            .ok_or_else(|| invalid("total elements overflow"))?;
        if total_elements > limits.max_elements {
            return Err(invalid("total elements exceed limit"));
        }
        let size = count
            .checked_mul(info.dtype.element_size())
            .ok_or_else(|| invalid("tensor size overflow"))?;
        if info.begin != position
            || info.end.checked_sub(info.begin) != Some(size)
            || info.end > payload_bytes
        {
            return Err(invalid(
                "invalid/overlapping offsets, holes or shape-byte mismatch",
            ));
        }
        position = info.end;
    }
    if position != payload_bytes {
        return Err(invalid("unindexed trailing tensor bytes"));
    }
    Ok((infos, metadata))
}
fn tensor_from_bytes(bytes: &[u8], dtype: DType, shape: Vec<usize>) -> Result<Tensor> {
    match dtype {
        DType::F16 => Tensor::from_f16_bits(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| u16::from_le_bytes(*v))
                .collect(),
            shape,
        ),
        DType::BF16 => Tensor::from_bf16_bits(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| u16::from_le_bytes(*v))
                .collect(),
            shape,
        ),
        DType::F32 => Tensor::from_f32_bits(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect(),
            shape,
        ),
        DType::F64 => Tensor::new(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|v| f64::from_bits(u64::from_le_bytes(*v)))
                .collect(),
            shape,
        ),
        DType::I64 => Tensor::from_i64(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|v| i64::from_le_bytes(*v))
                .collect(),
            shape,
        ),
        DType::Bool => {
            if bytes.iter().any(|&v| v > 1) {
                return Err(invalid("BOOL storage must contain zero or one"));
            }
            Tensor::from_bool(bytes.iter().map(|&v| v != 0).collect(), shape)
        }
    }
}

pub fn load(path: impl AsRef<Path>) -> Result<SafeTensors> {
    load_with_limits(path, SafeTensorLimits::default())
}
pub fn load_with_limits(path: impl AsRef<Path>, limits: SafeTensorLimits) -> Result<SafeTensors> {
    SafeTensorFile::open_with_limits(path, limits)?.read_all()
}
pub fn save(path: impl AsRef<Path>, weights: &SafeTensors) -> Result<()> {
    save_with_limits(path, weights, SafeTensorLimits::default())
}
pub fn save_with_limits(
    path: impl AsRef<Path>,
    weights: &SafeTensors,
    limits: SafeTensorLimits,
) -> Result<()> {
    let (header, _) = header(weights, limits)?;
    crate::checkpoint::write_atomic_stream(path.as_ref(), |file| {
        let mut writer = BufWriter::new(file);
        writer.write_all(&header)?;
        for tensor in weights.tensors.values() {
            write_data(&mut writer, tensor)?;
        }
        writer.flush()?;
        Ok(())
    })
}
/// Export parameters and persistent buffers. Shared aliases are duplicated in
/// the file, because SafeTensors has no general stride or shared-storage schema.
pub fn save_model(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    metadata: BTreeMap<String, String>,
) -> Result<()> {
    model.validate_initialized()?;
    let values = model
        .named_parameters()
        .into_iter()
        .chain(model.named_buffers());
    save(path, &SafeTensors::new(values, metadata)?)
}
pub fn load_model(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
) -> Result<BTreeMap<String, String>> {
    let weights = load(path)?;
    weights.restore_model(model)?;
    Ok(weights.metadata)
}
