//! Offline, sequential sample archives written by packaging/export_pytorch_dataset.py.
use crate::{Error, Result, Tensor};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

#[derive(Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Integer(i64),
    Float(f64),
    Text(String),
    Bytes(Vec<u8>),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Array(Array),
    Image {
        mode: String,
        pixels: Array,
        palette_rgba: Option<Vec<u8>>,
        transparency: Box<Value>,
    },
}

/// Little-endian C-contiguous elements. Numeric arrays keep the source dtype and layout.
#[derive(Debug, PartialEq)]
pub struct Array {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Array {
    pub fn dtype(&self) -> &str {
        &self.dtype
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// Narrow integer formats are widened exactly to I64. Complex arrays and U64
    /// values beyond I64 range remain accessible through bytes().
    pub fn tensor(&self) -> Result<Tensor> {
        let shape = self.shape.clone();
        let data = &self.bytes;
        macro_rules! numbers {
            ($t:ty) => {
                data.chunks_exact(size_of::<$t>())
                    .map(|b| <$t>::from_le_bytes(b.try_into().unwrap()))
            };
        }
        match self.dtype.as_str() {
            "bool" => Tensor::from_bool(data.iter().map(|&x| x != 0).collect(), shape),
            "int8" => Tensor::from_i64(numbers!(i8).map(i64::from).collect(), shape),
            "uint8" => Tensor::from_i64(numbers!(u8).map(i64::from).collect(), shape),
            "int16" => Tensor::from_i64(numbers!(i16).map(i64::from).collect(), shape),
            "uint16" => Tensor::from_i64(numbers!(u16).map(i64::from).collect(), shape),
            "int32" => Tensor::from_i64(numbers!(i32).map(i64::from).collect(), shape),
            "uint32" => Tensor::from_i64(numbers!(u32).map(i64::from).collect(), shape),
            "int64" => Tensor::from_i64(numbers!(i64).collect(), shape),
            "uint64" => Tensor::from_i64(
                numbers!(u64)
                    .map(|x| {
                        i64::try_from(x).map_err(|_| {
                            Error::InvalidArgument("U64 element exceeds I64 range".into())
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                shape,
            ),
            "float16" => Tensor::from_f16_bits(numbers!(u16).collect(), shape),
            "bf16" => Tensor::from_bf16_bits(numbers!(u16).collect(), shape),
            "float32" => Tensor::from_f32_bits(numbers!(u32).collect(), shape),
            "float64" => Tensor::new(numbers!(f64).collect(), shape),
            _ => Err(Error::InvalidArgument(format!(
                "no framework tensor representation for {}",
                self.dtype
            ))),
        }
    }
}
fn bad(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
struct Decoder<'a> {
    bytes: &'a [u8],
    nodes: usize,
}
impl<'a> Decoder<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let (prefix, rest) = self
            .bytes
            .split_at_checked(n)
            .ok_or_else(|| bad("truncated sample"))?;
        self.bytes = rest;
        Ok(prefix)
    }
    fn size(&mut self) -> io::Result<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .map_err(|_| bad("size overflow"))
    }
    fn blob(&mut self) -> io::Result<&'a [u8]> {
        let n = self.size()?;
        self.take(n)
    }
    fn text(&mut self) -> io::Result<String> {
        String::from_utf8(self.blob()?.into()).map_err(|_| bad("invalid sample UTF-8"))
    }
    fn array(&mut self) -> io::Result<Array> {
        let dtype = self.text()?;
        let width = match dtype.as_str() {
            "bool" | "int8" | "uint8" => 1,
            "int16" | "uint16" | "float16" | "bf16" => 2,
            "int32" | "uint32" | "float32" => 4,
            "int64" | "uint64" | "float64" | "complex64" => 8,
            "complex128" => 16,
            _ => return Err(bad("unknown array dtype")),
        };
        let rank = self.size()?;
        if rank > 64 {
            return Err(bad("rank exceeds 64"));
        }
        let shape = (0..rank)
            .map(|_| self.size())
            .collect::<io::Result<Vec<_>>>()?;
        let bytes = self.blob()?;
        if shape
            .iter()
            .try_fold(width, |n: usize, &d| n.checked_mul(d))
            != Some(bytes.len())
        {
            return Err(bad("array shape and payload differ"));
        }
        Ok(Array {
            dtype,
            shape,
            bytes: bytes.into(),
        })
    }
    fn value(&mut self, depth: usize) -> io::Result<Value> {
        if depth > 64 || self.nodes == 0 {
            return Err(bad("sample nesting or node limit exceeded"));
        }
        self.nodes -= 1;
        let tag = self.take(1)?[0];
        Ok(match tag {
            b'N' => Value::Null,
            b'B' => Value::Bool(match self.take(1)?[0] {
                0 => false,
                1 => true,
                _ => return Err(bad("invalid boolean")),
            }),
            b'I' => Value::Integer(i64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            b'F' => Value::Float(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            b'S' => Value::Text(self.text()?),
            b'Y' => Value::Bytes(self.blob()?.into()),
            b'A' => Value::Array(self.array()?),
            b'L' | b'T' | b'D' => {
                let n = self.size()?;
                let children = if tag == b'D' {
                    n.checked_mul(2).ok_or_else(|| bad("map too large"))?
                } else {
                    n
                };
                if children > self.nodes || children > self.bytes.len() {
                    return Err(bad("invalid container length"));
                }
                if tag == b'D' {
                    Value::Dict(
                        (0..n)
                            .map(|_| Ok((self.value(depth + 1)?, self.value(depth + 1)?)))
                            .collect::<io::Result<_>>()?,
                    )
                } else {
                    let items = (0..n)
                        .map(|_| self.value(depth + 1))
                        .collect::<io::Result<_>>()?;
                    if tag == b'L' {
                        Value::List(items)
                    } else {
                        Value::Tuple(items)
                    }
                }
            }
            b'P' => {
                let mode = self.text()?;
                let Value::Array(pixels) = self.value(depth + 1)? else {
                    return Err(bad("expected image pixels"));
                };
                let palette_rgba = match self.value(depth + 1)? {
                    Value::Null => None,
                    Value::Bytes(b) if b.len().is_multiple_of(4) => Some(b),
                    _ => return Err(bad("invalid palette")),
                };
                Value::Image {
                    mode,
                    pixels,
                    palette_rgba,
                    transparency: Box::new(self.value(depth + 1)?),
                }
            }
            _ => return Err(bad("unknown sample tag")),
        })
    }
}

pub fn open(path: impl AsRef<Path>) -> io::Result<impl Iterator<Item = io::Result<Value>>> {
    open_with_limit(path, 256 * 1024 * 1024)
}
pub fn open_with_limit(
    path: impl AsRef<Path>,
    max_record_bytes: usize,
) -> io::Result<impl Iterator<Item = io::Result<Value>>> {
    let file = File::open(path)?;
    let mut remaining = file.metadata()?.len();
    let mut input = BufReader::new(file);
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    if &header != b"XIYIDAT1" {
        return Err(bad("unknown sample archive format"));
    }
    remaining = remaining
        .checked_sub(8)
        .ok_or_else(|| bad("incomplete archive"))?;
    let mut done = false;
    Ok(std::iter::from_fn(move || {
        if done {
            return None;
        }
        let item = (|| -> io::Result<Option<Value>> {
            input.read_exact(&mut header)?;
            remaining = remaining
                .checked_sub(8)
                .ok_or_else(|| bad("truncated record header"))?;
            let size = u64::from_le_bytes(header);
            if size == 0 {
                if remaining != 0 {
                    return Err(bad("trailing archive bytes"));
                }
                return Ok(None);
            }
            remaining = remaining
                .checked_sub(size)
                .ok_or_else(|| bad("truncated sample"))?;
            if size > max_record_bytes as u64 {
                return Err(bad("sample exceeds configured record limit"));
            }
            let mut record = vec![0u8; size as usize];
            input.read_exact(&mut record)?;
            let mut decoder = Decoder {
                bytes: &record,
                nodes: 1_000_000,
            };
            let value = decoder.value(0)?;
            if !decoder.bytes.is_empty() {
                return Err(bad("trailing sample bytes"));
            }
            Ok(Some(value))
        })();
        done = !matches!(item, Ok(Some(_)));
        item.transpose()
    }))
}
