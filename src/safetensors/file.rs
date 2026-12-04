use super::{SafeTensorLimits, SafeTensors, invalid, parse_header, tensor_from_bytes};
use crate::{DType, Result, Tensor};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// Tensor descriptor from the validated file header. Offsets are relative to
/// the payload, as in the SafeTensors wire format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub(super) begin: usize,
    pub(super) end: usize,
}
impl TensorInfo {
    pub fn data_offsets(&self) -> std::ops::Range<usize> {
        self.begin..self.end
    }
}

/// Owned file handle and validated header. Opening reads no tensor payloads.
/// Reading a tensor decodes independent CPU storage in its original dtype.
#[derive(Debug)]
pub struct SafeTensorFile {
    file: File,
    start: u64,
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
}
impl SafeTensorFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_limits(path, SafeTensorLimits::default())
    }
    pub fn open_with_limits(path: impl AsRef<Path>, limits: SafeTensorLimits) -> Result<Self> {
        Self::from_file(File::open(path)?, limits)
    }
    pub(crate) fn from_file(mut file: File, limits: SafeTensorLimits) -> Result<Self> {
        limits.validate()?;
        let size = file.metadata()?.len();
        if size < 10 || size > limits.max_file_bytes as u64 {
            return Err(invalid("file size outside limits"));
        }
        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)?;
        let len = u64::from_le_bytes(prefix);
        if len > limits.max_header_bytes as u64 || len > size - 8 {
            return Err(invalid("invalid header length"));
        }
        let mut bytes = vec![0; len as usize];
        file.read_exact(&mut bytes)?;
        let start = 8 + len;
        let (tensors, metadata) = parse_header(&bytes, (size - start) as usize, limits)?;
        Ok(Self {
            file,
            start,
            tensors,
            metadata,
        })
    }
    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
    /// Decode only the requested tensor; other payloads remain unread.
    pub fn read_tensor(&mut self, name: &str) -> Result<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| invalid(format!("unknown tensor {name:?}")))?;
        self.file
            .seek(SeekFrom::Start(self.start + info.begin as u64))?;
        let mut bytes = vec![0; info.end - info.begin];
        self.file.read_exact(&mut bytes)?;
        tensor_from_bytes(&bytes, info.dtype, info.shape.clone())
    }
    /// Decode all tensors in file offset order, reusing one payload buffer.
    pub fn read_all(mut self) -> Result<SafeTensors> {
        self.file.seek(SeekFrom::Start(self.start))?;
        let mut entries: Vec<_> = self.tensors.into_iter().collect();
        entries.sort_unstable_by_key(|(_, info)| (info.begin, info.end));
        let mut bytes = Vec::new();
        let mut tensors = BTreeMap::new();
        for (name, info) in entries {
            bytes.resize(info.end - info.begin, 0);
            self.file.read_exact(&mut bytes)?;
            tensors.insert(name, tensor_from_bytes(&bytes, info.dtype, info.shape)?);
        }
        if self.file.metadata()?.len() != self.file.stream_position()? {
            return Err(invalid("file size changed during read"));
        }
        Ok(SafeTensors {
            tensors,
            metadata: self.metadata,
        })
    }
}
