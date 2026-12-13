use super::{MAX, Result, bad};
use crate::snn::exchange::hdf5::inflate;
use std::collections::BTreeMap;

pub(in crate::snn::events) fn crc(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut x = i as u32;
            let mut j = 0;
            while j < 8 {
                x = (x >> 1) ^ if x & 1 == 1 { 0xedb88320 } else { 0 };
                j += 1;
            }
            table[i] = x;
            i += 1;
        }
        table
    };
    !data
        .iter()
        .fold(!0u32, |x, &b| (x >> 8) ^ TABLE[usize::from(x as u8 ^ b)])
}
fn slice(b: &[u8], start: usize, n: usize) -> Result<&[u8]> {
    b.get(start..).and_then(|v| v.get(..n)).ok_or_else(bad)
}
fn u16at(b: &[u8], i: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(slice(b, i, 2)?.try_into().unwrap()) as usize)
}
fn u32at(b: &[u8], i: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(slice(b, i, 4)?.try_into().unwrap()) as usize)
}
pub(super) fn unpack(b: &[u8]) -> Result<BTreeMap<String, Vec<u8>>> {
    if b.len() > MAX {
        return Err(bad());
    }
    let end = b.len().checked_sub(22).ok_or_else(bad)?;
    let e = &b[end..];
    let n = u16at(e, 10)?;
    let central = u32at(e, 16)?;
    if !e.starts_with(b"PK\x05\x06")
        || u32at(e, 4)? != 0
        || u16at(e, 8)? != n
        || !(1..=64).contains(&n)
        || u16at(e, 20)? != 0
        || end.checked_sub(central) != Some(u32at(e, 12)?)
    {
        return Err(bad());
    }
    let mut dir = &b[central..end];
    let mut seen = Vec::new();
    let mut budget = MAX;
    let mut arrays = BTreeMap::new();
    for _ in 0..n {
        if !dir.starts_with(b"PK\x01\x02") {
            return Err(bad());
        }
        let flags = u16at(dir, 8)?;
        let method = u16at(dir, 10)?;
        let checksum = u32at(dir, 16)?;
        let len = u32at(dir, 20)?;
        let size = u32at(dir, 24)?;
        let k = u16at(dir, 28)?;
        let start = u32at(dir, 42)?;
        if flags & !0x806 != 0
            || !matches!(method, 0 | 8)
            || size > budget
            || start >= central
            || u16at(dir, 34)? != 0
        {
            return Err(bad());
        }
        let filename = slice(dir, 46, k)?;
        let name = std::str::from_utf8(filename)
            .ok()
            .and_then(|s| s.strip_suffix(".npy"))
            .ok_or_else(bad)?;
        if name.is_empty()
            || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
            || arrays.contains_key(name)
        {
            return Err(bad());
        }
        dir = dir
            .get(46 + k + u16at(dir, 30)? + u16at(dir, 32)?..)
            .ok_or_else(bad)?;
        let local = &b[start..central];
        if !local.starts_with(b"PK\x03\x04")
            || u16at(local, 6)? != flags
            || u16at(local, 8)? != method
            || u32at(local, 14)? != checksum
            || u16at(local, 26)? != k
            || slice(local, 30, k)? != filename
        {
            return Err(bad());
        }
        let extra = slice(local, 30 + k, u16at(local, 28)?)?;
        let sizes = (u32at(local, 18)?, u32at(local, 22)?);
        if sizes == (u32::MAX as usize, u32::MAX as usize) {
            if !extra.starts_with(&[1, 0, 16, 0])
                || slice(extra, 4, 8)? != (size as u64).to_le_bytes()
                || slice(extra, 12, 8)? != (len as u64).to_le_bytes()
            {
                return Err(bad());
            }
        } else if sizes != (len, size) {
            return Err(bad());
        }
        let offset = 30 + k + extra.len();
        let bytes = slice(local, offset, len)?;
        let stop = start + offset + len;
        if seen.iter().any(|&(a, b)| a < stop && b > start) {
            return Err(bad());
        }
        seen.push((start, stop));
        let data = match method {
            0 if len == size => bytes.to_vec(),
            8 => inflate::raw(bytes, size).map_err(|_| bad())?,
            _ => return Err(bad()),
        };
        if crc(&data) as usize != checksum {
            return Err(bad());
        }
        budget -= size;
        arrays.insert(name.to_owned(), data);
    }
    if !dir.is_empty() {
        return Err(bad());
    }
    Ok(arrays)
}

#[derive(Default)]
struct Bits {
    data: Vec<u8>,
    value: u32,
    used: usize,
}
impl Bits {
    fn push(&mut self, x: usize, n: usize) {
        self.value |= (x as u32) << self.used;
        self.used += n;
        while self.used >= 8 {
            self.data.push(self.value as u8);
            self.value >>= 8;
            self.used -= 8;
        }
    }
    fn code(&mut self, value: usize, n: usize) {
        self.push(value.reverse_bits() >> (usize::BITS as usize - n), n);
    }
    fn symbol(&mut self, v: usize) {
        match v {
            0..144 => self.code(v + 48, 8),
            144..256 => self.code(v + 256, 9),
            256..280 => self.code(v - 256, 7),
            _ => self.code(v - 88, 8),
        }
    }
    fn reference(&mut self, len: usize, distance: usize) {
        if len == 258 {
            self.symbol(285);
        } else if len < 11 {
            self.symbol(len + 254);
        } else {
            let n = (len - 3).ilog2() as usize - 2;
            self.symbol(265 + 4 * (n - 1) + (((len - 3) >> n) - 4));
            self.push((len - 3) & ((1 << n) - 1), n);
        }
        if distance <= 4 {
            self.code(distance - 1, 5);
        } else {
            let n = (distance - 1).ilog2() as usize - 1;
            self.code(2 * n + ((distance - 1) >> n), 5);
            self.push((distance - 1) & ((1 << n) - 1), n);
        }
    }
}
// A single fixed-Huffman block, with bounded look-back and one candidate per hash.
pub(in crate::snn::events) fn deflate(data: &[u8]) -> Vec<u8> {
    let mut out = Bits::default();
    out.push(3, 3);
    let mut table = vec![usize::MAX; 16384];
    let mut i = 0;
    while i < data.len() {
        if i + 3 <= data.len() {
            let hash = (usize::from(data[i]) * 529
                + usize::from(data[i + 1]) * 23
                + usize::from(data[i + 2]))
                & 16383;
            let prev = std::mem::replace(&mut table[hash], i);
            if prev < i && i - prev <= 32768 {
                let mut n = 0;
                while n < 258 && i + n < data.len() && data[prev + n] == data[i + n] {
                    n += 1;
                }
                if n >= 3 {
                    out.reference(n, i - prev);
                    i += n;
                    continue;
                }
            }
        }
        out.symbol(data[i] as usize);
        i += 1;
    }
    out.symbol(256);
    if out.used > 0 {
        out.data.push(out.value as u8);
    }
    out.data
}
fn word(v: &mut Vec<u8>, x: usize) {
    v.extend((x as u16).to_le_bytes());
}
fn dword(v: &mut Vec<u8>, x: usize) {
    v.extend((x as u32).to_le_bytes());
}
pub(super) fn pack(arrays: Vec<(&str, Vec<u8>)>, compressed: bool) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut dir = Vec::new();
    let n = arrays.len();
    let mut budget = MAX;
    for (key, data) in arrays {
        budget = budget.checked_sub(data.len()).ok_or_else(bad)?;
        let name = format!("{key}.npy");
        let start = out.len();
        let len = data.len();
        let checksum = crc(&data);
        let bytes = if compressed { deflate(&data) } else { data };
        out.extend(b"PK\x03\x04");
        for x in [20, 0, if compressed { 8 } else { 0 }, 0, 33] {
            word(&mut out, x);
        }
        for x in [checksum as usize, bytes.len(), len] {
            dword(&mut out, x);
        }
        word(&mut out, name.len());
        word(&mut out, 0);
        dir.extend(b"PK\x01\x02");
        word(&mut dir, 20);
        dir.extend(&out[start + 4..]);
        dir.extend([0; 10]);
        dword(&mut dir, start);
        dir.extend(name.as_bytes());
        out.extend(name.as_bytes());
        out.extend(bytes);
    }
    let at = out.len();
    out.extend(&dir);
    out.extend(b"PK\x05\x06");
    dword(&mut out, 0);
    word(&mut out, n);
    word(&mut out, n);
    dword(&mut out, dir.len());
    dword(&mut out, at);
    word(&mut out, 0);
    if out.len() > MAX {
        return Err(bad());
    }
    Ok(out)
}
