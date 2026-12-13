//! Restricted HDF5 v0 codec for NIR. No links, executable filters, or external storage.
use super::*;
use std::collections::BTreeSet;
pub(crate) mod inflate;
mod reader;
pub(super) use reader::decode;

pub(super) const MAX_BYTES: usize = 256 << 20;
const MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
pub(super) type Group = BTreeMap<String, Value>;
#[derive(Debug)]
pub(super) enum Value {
    Group(Group),
    Numeric(Tensor),
    Text(Vec<String>),
}
impl Value {
    pub(super) fn string(s: &str) -> Self {
        Self::Text(vec![s.to_string()])
    }
    pub(super) fn tensor(&self) -> Result<&Tensor> {
        match self {
            Self::Numeric(t) => Ok(t),
            _ => Err(invalid()),
        }
    }
    pub(super) fn group(&self) -> Result<&Group> {
        match self {
            Self::Group(g) => Ok(g),
            _ => Err(invalid()),
        }
    }
    pub(super) fn text(&self) -> Result<&str> {
        match self {
            Self::Text(t) if t.len() == 1 => Ok(&t[0]),
            _ => Err(invalid()),
        }
    }
}
fn put(dst: &mut [u8], at: usize, v: usize) {
    dst[at..at + 8].copy_from_slice(&(v as u64).to_le_bytes());
}
fn object(file: &mut Vec<u8>, messages: &[(u8, &[u8])]) -> usize {
    let offset = file.len();
    let sz = messages
        .iter()
        .map(|(_, v)| 8 + v.len().next_multiple_of(8))
        .sum::<usize>();
    file.extend([1, 0, messages.len() as u8, 0, 1, 0, 0, 0]);
    file.extend((sz as u64).to_le_bytes());
    for &(id, msg) in messages {
        let len = msg.len().next_multiple_of(8);
        file.extend([id, 0, len as u8, (len >> 8) as u8, 0, 0, 0, 0]);
        file.extend(msg);
        file.resize(file.len().next_multiple_of(8), 0);
    }
    offset
}
fn write_dataset(file: &mut Vec<u8>, v: &Value) -> Result<usize> {
    let at = file.len();
    let (shape, format) = match v {
        Value::Numeric(t) => {
            let fmt = match t.dtype() {
                DType::F32 => {
                    for b in t.data_f32_bits()? {
                        file.extend(b.to_le_bytes());
                    }
                    vec![
                        17, 32, 31, 0, 4, 0, 0, 0, 0, 0, 32, 0, 23, 8, 0, 23, 127, 0, 0, 0,
                    ]
                }
                DType::F64 => {
                    for x in t.data() {
                        file.extend(x.to_le_bytes());
                    }
                    vec![
                        17, 32, 63, 0, 8, 0, 0, 0, 0, 0, 64, 0, 52, 11, 0, 52, 255, 3, 0, 0,
                    ]
                }
                DType::I64 => {
                    for x in t.data_i64()? {
                        file.extend(x.to_le_bytes());
                    }
                    vec![16, 8, 0, 0, 8, 0, 0, 0, 0, 0, 64, 0]
                }
                _ => return Err(invalid()),
            };
            (t.shape(), fmt)
        }
        Value::Text(items) => {
            let width = items.iter().map(String::len).max().ok_or_else(invalid)?;
            if !(1..=1024).contains(&width) {
                return Err(invalid());
            }
            for s in items {
                file.extend(s.as_bytes());
                file.resize(file.len() + width - s.len(), 0);
            }
            let mut fmt = vec![19, 17, 0, 0];
            fmt.extend((width as u32).to_le_bytes());
            (
                if items.len() == 1 {
                    vec![]
                } else {
                    vec![items.len() / 2, 2]
                },
                fmt,
            )
        }
        _ => return Err(invalid()),
    };
    let mut shape_msg = vec![1, shape.len() as u8, 0, 0, 0, 0, 0, 0];
    for n in shape {
        shape_msg.extend((n as u64).to_le_bytes());
    }
    let mut layout = vec![3, 1];
    layout.extend((at as u64).to_le_bytes());
    layout.extend(((file.len() - at) as u64).to_le_bytes());
    file.resize(file.len().next_multiple_of(8), 0);
    Ok(object(file, &[(1, &shape_msg), (3, &format), (8, &layout)]))
}
fn write_group(file: &mut Vec<u8>, g: &Group) -> Result<usize> {
    let mut names = vec![0; 8];
    let mut children = Vec::new();
    for (name, data) in g {
        let addr = match data {
            Value::Group(group) => write_group(file, group)?,
            _ => write_dataset(file, data)?,
        };
        if file.len() > MAX_BYTES {
            return Err(invalid());
        }
        children.push((names.len(), addr));
        names.extend(name.as_bytes());
        names.push(0);
        names.resize(names.len().next_multiple_of(8), 0);
    }
    let heap = file.len();
    file.extend(b"HEAP\0\0\0\0");
    file.extend((names.len() as u64).to_le_bytes());
    file.extend(1u64.to_le_bytes());
    file.extend(((heap + 32) as u64).to_le_bytes());
    file.extend(names);
    let mut page = Vec::new();
    for segment in children.chunks(8) {
        let pos = file.len();
        file.resize(pos + 328, 0);
        let node = &mut file[pos..];
        node[..8].copy_from_slice(&[83, 78, 79, 68, 1, 0, segment.len() as u8, 0]);
        for (j, &(key, child)) in segment.iter().enumerate() {
            put(node, 8 + j * 40, key);
            put(node, 16 + j * 40, child);
        }
        page.push((segment[segment.len() - 1].0, pos));
    }
    let mut level = 0u8;
    let tree = loop {
        let mut parent = Vec::new();
        let mut left = 0;
        let mut prev = None;
        for segment in page.chunks(32) {
            let pos = file.len();
            if let Some(at) = prev {
                put(file, at + 16, pos);
            }
            file.resize(pos + 544, 0);
            let b = &mut file[pos..];
            b[..8].copy_from_slice(&[84, 82, 69, 69, 0, level, segment.len() as u8, 0]);
            b[8..24].fill(255);
            if let Some(at) = prev {
                put(b, 8, at);
            }
            prev = Some(pos);
            put(b, 24, left);
            for (j, &(key, child)) in segment.iter().enumerate() {
                put(b, 32 + j * 16, child);
                put(b, 40 + j * 16, key);
                left = key;
            }
            parent.push((left, pos));
        }
        if parent.len() == 1 {
            break parent[0].1;
        }
        if parent.is_empty() {
            return Err(invalid());
        }
        page = parent;
        level += 1;
    };
    let mut symbol = [0; 16];
    put(&mut symbol, 0, tree);
    put(&mut symbol, 8, heap);
    Ok(object(file, &[(17, &symbol)]))
}
pub(super) fn encode(g: &Group) -> Result<Vec<u8>> {
    let mut file = vec![0; 96];
    file[..8].copy_from_slice(MAGIC);
    file[13..20].copy_from_slice(&[8, 8, 0, 4, 0, 16, 0]);
    file[32..40].fill(255);
    file[48..56].fill(255);
    let root = write_group(&mut file, g)?;
    let n = file.len();
    if n > MAX_BYTES {
        return Err(invalid());
    }
    put(&mut file, 40, n);
    put(&mut file, 64, root);
    Ok(file)
}
