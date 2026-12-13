//! Local numeric NumPy archives. Stored and DEFLATE ZIP entries only, no pickle.
//! Files and aggregate decoded payloads are capped at 128 MiB.
use super::{DType, Error, Event, EventFormat, EventStream, Result, Tensor};
use std::{io::Read, path::Path};
pub(super) mod archive;
mod npy;
use npy::{Array, Column};
const MAX: usize = 128 << 20;
fn bad() -> Error {
    Error::Format("invalid, oversized or unsupported numeric NumPy archive".into())
}
pub(super) fn read(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    std::fs::File::open(path)?
        .take(MAX as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() > MAX {
        return Err(bad());
    }
    Ok(data)
}

/// Load the frames member as F32, as in SpikingJelly.
pub fn load_npz_frames(path: impl AsRef<Path>) -> Result<Tensor> {
    decode_npz_frames(&read(path)?, DType::F32)
}
pub fn decode_npz_frames(bytes: &[u8], dtype: DType) -> Result<Tensor> {
    let data = archive::unpack(bytes)?;
    let a = Array::parse(data.get("frames").ok_or_else(bad)?)?;
    if a.dims.is_empty() || a.dims.contains(&0) {
        return Err(bad());
    }
    let field = a.field("")?;
    if dtype == DType::I64 {
        let values = (0..a.count)
            .map(|i| match field.get(i) {
                npy::Value::Signed(v) => Ok(v),
                npy::Value::Unsigned(v) => i64::try_from(v).map_err(|_| bad()),
                npy::Value::Float(v)
                    if v.fract() == 0. && v >= i64::MIN as f64 && v < i64::MAX as f64 =>
                {
                    Ok(v as i64)
                }
                _ => Err(bad()),
            })
            .collect::<Result<Vec<_>>>()?;
        return Tensor::from_i64(values, a.dims);
    }
    if dtype == DType::Bool {
        let values = (0..a.count)
            .map(|i| match field.get(i).number() {
                0. => Ok(false),
                1. => Ok(true),
                _ => Err(bad()),
            })
            .collect::<Result<Vec<_>>>()?;
        return Tensor::from_bool(values, a.dims);
    }
    if !dtype.is_floating() {
        return Err(bad());
    }
    let mut values = Vec::with_capacity(a.count);
    for i in 0..a.count {
        let value = field.get(i).number();
        if !dtype.can_represent_finite(value) {
            return Err(bad());
        }
        values.push(value);
    }
    Tensor::new_with_dtype(values, a.dims, dtype)
}
/// Preserve F16, F32, F64, I64 or Bool data. NumPy has no portable BF16 dtype.
pub fn encode_npz_frames(frames: &Tensor, compressed: bool) -> Result<Vec<u8>> {
    if frames.ndim() == 0 || frames.numel() == 0 || frames.numel() > MAX / 8 {
        return Err(bad());
    }
    let (desc, width) = match frames.dtype() {
        DType::F16 => ("<f2", 2),
        DType::F32 => ("<f4", 4),
        DType::F64 => ("<f8", 8),
        DType::I64 => ("<i8", 8),
        DType::Bool => ("|b1", 1),
        _ => return Err(bad()),
    };
    let mut data = npy::header(desc, &frames.shape(), frames.numel() * width)?;
    match frames.dtype() {
        DType::F16 => data.extend(
            frames
                .data_f16_bits()?
                .into_iter()
                .flat_map(u16::to_le_bytes),
        ),
        DType::F32 => data.extend(
            frames
                .data_f32_bits()?
                .into_iter()
                .flat_map(u32::to_le_bytes),
        ),
        DType::F64 => data.extend(frames.data().into_iter().flat_map(f64::to_le_bytes)),
        DType::I64 => data.extend(frames.data_i64()?.into_iter().flat_map(i64::to_le_bytes)),
        DType::Bool => data.extend(frames.data_bool()?.into_iter().map(u8::from)),
        _ => return Err(bad()),
    }
    archive::pack(vec![("frames", data)], compressed)
}
pub fn save_npz_frames(path: impl AsRef<Path>, frames: &Tensor, compressed: bool) -> Result<()> {
    std::fs::write(path, encode_npz_frames(frames, compressed)?)?;
    Ok(())
}
impl EventStream {
    /// Store t, x and y as unsigned 64-bit data and polarity as a byte.
    pub fn to_npz(&self, compressed: bool) -> Result<Vec<u8>> {
        let n = self.events.len();
        if n > MAX / 32 {
            return Err(bad());
        }
        let mut arrays = Vec::new();
        for key in ["t", "x", "y", "p"] {
            let mut data = if key == "p" {
                npy::header("|u1", &[n], n)?
            } else {
                npy::header("<u8", &[n], n * 8)?
            };
            for e in &self.events {
                match key {
                    "t" => data.extend(e.time.to_le_bytes()),
                    "x" => data.extend((e.x as u64).to_le_bytes()),
                    "y" => data.extend((e.y as u64).to_le_bytes()),
                    _ => data.push(u8::from(e.positive)),
                }
            }
            arrays.push((key, data));
        }
        archive::pack(arrays, compressed)
    }
    pub fn save_npz(&self, path: impl AsRef<Path>, compressed: bool) -> Result<()> {
        std::fs::write(path, self.to_npz(compressed)?)?;
        Ok(())
    }
}
fn coordinate(c: &Column<'_>, i: usize) -> Result<usize> {
    usize::try_from(c.get(i).index()?).map_err(|_| bad())
}
fn events(columns: [Column<'_>; 4], n: usize) -> Result<Vec<Event>> {
    if n > MAX / 32 {
        return Err(bad());
    }
    let [t, x, y, p] = columns;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(Event {
            time: t.get(i).index()?,
            x: coordinate(&x, i)?,
            y: coordinate(&y, i)?,
            positive: match p.get(i).index()? {
                0 => false,
                1 => true,
                _ => return Err(bad()),
            },
        })
    }
    Ok(out)
}
pub(super) fn stream(bytes: &[u8], format: EventFormat) -> Result<EventStream> {
    let (w, h) = match format {
        EventFormat::Npz { width, height } => (width, height),
        EventFormat::EsImageNet => (256, 256),
        EventFormat::AslDvs => (240, 180),
        EventFormat::DvsLip => (128, 128),
        EventFormat::Hardvs | EventFormat::Bullying10k => (346, 260),
        _ => return Err(bad()),
    };
    if bytes.starts_with(b"\x93NUMPY") {
        let a = Array::parse(bytes)?;
        if format == EventFormat::Bullying10k
            && a.dims.len() >= 2
            && let Ok(c) = a.field("")
        {
            let cols = *a.dims.last().ok_or_else(bad)?;
            if cols < 4 || a.count / cols > MAX / 32 {
                return Err(bad());
            }
            let mut out = Vec::with_capacity(a.count / cols);
            for i in (0..a.count).step_by(cols) {
                out.push(Event {
                    time: c.get(i).index()?,
                    x: coordinate(&c, i + 1)?,
                    y: coordinate(&c, i + 2)?,
                    positive: match c.get(i + 3).index()? {
                        0 => false,
                        1 => true,
                        _ => return Err(bad()),
                    },
                });
            }
            return EventStream::new(w, h, out);
        }
        if a.dims.len() != 1 && format != EventFormat::Bullying10k {
            return Err(bad());
        }
        let columns = [
            a.field("t").or_else(|_| a.field("timestamp"))?,
            a.field("x")?,
            a.field("y")?,
            a.field("p").or_else(|_| a.field("polarity"))?,
        ];
        return EventStream::new(w, h, events(columns, a.count)?);
    }
    let data = archive::unpack(bytes)?;
    let arr = |k: &str| Array::parse(data.get(k).ok_or_else(bad)?);
    if format == EventFormat::EsImageNet {
        let mut out = Vec::new();
        for (key, positive) in [("pos", true), ("neg", false)] {
            let a = arr(key)?;
            if !matches!(a.dims.as_slice(), [_, 3]) || out.len() + a.count / 3 > MAX / 32 {
                return Err(bad());
            }
            let c = a.field("")?;
            for i in (0..a.count).step_by(3) {
                out.push(Event {
                    x: coordinate(&c, i + 1)?,
                    y: coordinate(&c, i)?,
                    time: c.get(i + 2).index()?,
                    positive,
                });
            }
        }
        out.sort_by_key(|e| e.time);
        return EventStream::new(w, h, out);
    }
    let (t, x, y, p) = (arr("t")?, arr("x")?, arr("y")?, arr("p")?);
    if [&t, &x, &y, &p]
        .iter()
        .any(|a| a.count != t.count || a.dims.len() > 1)
    {
        return Err(bad());
    }
    let columns = [t.field("")?, x.field("")?, y.field("")?, p.field("")?];
    EventStream::new(w, h, events(columns, t.count)?)
}
