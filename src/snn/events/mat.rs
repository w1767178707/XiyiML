//! MATLAB level 5 numeric vectors, including individually compressed variables.
use super::{Error, Event, EventStream, Result};
use crate::snn::exchange::hdf5::inflate::bounded_zlib;
use std::collections::BTreeMap;
const LIMIT: usize = 128 << 20;
fn bad() -> Error {
    Error::Format("invalid ASL-DVS MATLAB v5 numeric vectors".into())
}

#[derive(Copy, Clone)]
struct Reader {
    little: bool,
}
impl Reader {
    fn uint(self, x: &[u8]) -> u64 {
        let mut bytes = [0; 8];
        if self.little {
            bytes[..x.len()].copy_from_slice(x);
            u64::from_le_bytes(bytes)
        } else {
            bytes[8 - x.len()..].copy_from_slice(x);
            u64::from_be_bytes(bytes)
        }
    }
    fn item<'a>(self, bytes: &mut &'a [u8]) -> Result<(u64, &'a [u8])> {
        let header = bytes.get(..8).ok_or_else(bad)?;
        let tag = self.uint(&header[..4]);
        let (kind, n, start, end) = if tag > u16::MAX as u64 {
            let n = self.uint(&header[2..4]) as usize;
            if !(1..=4).contains(&n) {
                return Err(bad());
            }
            (self.uint(&header[..2]), n, 4, 8)
        } else {
            let n = self.uint(&header[4..]) as usize;
            if n > LIMIT {
                return Err(bad());
            }
            (
                tag,
                n,
                8,
                8 + if tag == 15 { n } else { n.next_multiple_of(8) },
            )
        };
        let body = bytes.get(start..start + n).ok_or_else(bad)?;
        *bytes = bytes.get(end..).ok_or_else(bad)?;
        Ok((kind, body))
    }
    fn matrix(self, mut data: &[u8], out: &mut BTreeMap<String, Vec<u64>>) -> Result<()> {
        let (6, flags) = self.item(&mut data)? else {
            return Err(bad());
        };
        let (5, shape) = self.item(&mut data)? else {
            return Err(bad());
        };
        let (1, name) = self.item(&mut data)? else {
            return Err(bad());
        };
        if !matches!(name, b"ts" | b"x" | b"y" | b"pol") {
            return Ok(());
        }
        if flags.len() != 8 || shape.len() != 8 || self.uint(&flags[..4]) & 0x800 != 0 {
            return Err(bad());
        }
        let h = self.uint(&shape[..4]);
        let w = self.uint(&shape[4..]);
        let n = h * w;
        if h > 1 && w > 1 || n > (LIMIT / 32) as u64 {
            return Err(bad());
        }
        let (kind, values) = self.item(&mut data)?;
        let width = match kind {
            1 | 2 => 1,
            3 | 4 => 2,
            5..=7 => 4,
            9 | 12 | 13 => 8,
            _ => return Err(bad()),
        };
        if values.len() != width * n as usize || !data.is_empty() {
            return Err(bad());
        }
        let key = std::str::from_utf8(name).map_err(|_| bad())?;
        if out.contains_key(key) {
            return Err(bad());
        }
        let mut column = Vec::with_capacity(n as usize);
        for chunk in values.chunks_exact(width) {
            let bits = self.uint(chunk);
            let value = match kind {
                7 | 9 => {
                    let x = if kind == 7 {
                        f64::from(f32::from_bits(bits as u32))
                    } else {
                        f64::from_bits(bits)
                    };
                    if x < 0. || x >= u64::MAX as f64 || x.fract() != 0. {
                        return Err(bad());
                    }
                    x as u64
                }
                1 | 3 | 5 | 12 if bits >> (8 * width - 1) != 0 => return Err(bad()),
                _ => bits,
            };
            column.push(value);
        }
        out.insert(key.to_owned(), column);
        Ok(())
    }
}
pub(super) fn parse(data: &[u8]) -> Result<EventStream> {
    if data.len() > LIMIT || data.len() < 128 {
        return Err(bad());
    }
    let little = match &data[126..128] {
        b"IM" => true,
        b"MI" => false,
        _ => return Err(bad()),
    };
    let r = Reader { little };
    if r.uint(&data[124..126]) != 0x100 {
        return Err(bad());
    }
    let mut input = &data[128..];
    let mut budget = LIMIT;
    let mut columns = BTreeMap::new();
    while !input.is_empty() {
        let (kind, body) = r.item(&mut input)?;
        match kind {
            14 => r.matrix(body, &mut columns)?,
            15 => {
                let matrix = bounded_zlib(body, budget)?;
                budget -= matrix.len();
                let mut bytes = &matrix[..];
                let (14, body) = r.item(&mut bytes)? else {
                    return Err(bad());
                };
                if !bytes.is_empty() {
                    return Err(bad());
                }
                r.matrix(body, &mut columns)?;
            }
            _ => return Err(bad()),
        }
    }
    let mut take = |name: &str| columns.remove(name).ok_or_else(bad);
    let (ts, x, y, pol) = (take("ts")?, take("x")?, take("y")?, take("pol")?);
    if [x.len(), y.len(), pol.len()].iter().any(|&n| n != ts.len()) {
        return Err(bad());
    }
    let mut events = Vec::with_capacity(ts.len());
    for i in 0..ts.len() {
        if x[i] >= 240 || y[i] >= 180 || pol[i] > 1 {
            return Err(bad());
        }
        events.push(Event {
            time: ts[i],
            x: 239 - x[i] as usize,
            y: 179 - y[i] as usize,
            positive: pol[i] != 0,
        });
    }
    EventStream::new(240, 180, events)
}
