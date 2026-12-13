//! Bounded RFC 1950/1951 decoder for an individual HDF5 deflate chunk.
use super::{Result, invalid};
struct Bits<'a> {
    b: &'a [u8],
    at: usize,
}
impl Bits<'_> {
    fn read(&mut self, n: usize) -> Result<usize> {
        let mut out = 0;
        for bit in 0..n {
            let v = self.b.get(self.at / 8).ok_or_else(invalid)?;
            out |= usize::from((v >> (self.at % 8)) & 1) << bit;
            self.at += 1;
        }
        Ok(out)
    }
}
struct Code {
    counts: [usize; 16],
    symbols: Vec<usize>,
}
impl Code {
    fn new(lengths: &[usize]) -> Result<Self> {
        let mut counts = [0; 16];
        for &bits in lengths {
            if bits > 0 {
                counts[bits] += 1;
            }
        }
        let mut index = [0; 16];
        let mut available = 1usize;
        for i in 1..16 {
            available = (2 * available).checked_sub(counts[i]).ok_or_else(invalid)?;
            index[i] = index[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0; lengths.len()];
        for (s, &bits) in lengths.iter().enumerate() {
            if bits > 0 {
                symbols[index[bits]] = s;
                index[bits] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }
    fn next(&self, b: &mut Bits<'_>) -> Result<usize> {
        let (mut offset, mut code) = (0, 0);
        for &count in &self.counts[1..] {
            code = code * 2 + b.read(1)?;
            if code < count {
                return Ok(self.symbols[offset + code]);
            }
            code -= count;
            offset += count;
        }
        Err(invalid())
    }
}
fn codes(b: &mut Bits<'_>, kind: usize) -> Result<(Code, Code)> {
    if kind == 1 {
        let mut l = [8; 288];
        l[144..256].fill(9);
        l[256..280].fill(7);
        return Ok((Code::new(&l)?, Code::new(&[5; 32])?));
    }
    if kind != 2 {
        return Err(invalid());
    }
    let nl = b.read(5)? + 257;
    let nd = b.read(5)? + 1;
    let nc = b.read(4)? + 4;
    let mut lengths = [0; 19];
    for &i in &[
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ][..nc]
    {
        lengths[i] = b.read(3)?;
    }
    let cl = Code::new(&lengths)?;
    let mut all = Vec::with_capacity(nl + nd);
    while all.len() < nl + nd {
        let (val, n) = match cl.next(b)? {
            16 => (*all.last().ok_or_else(invalid)?, b.read(2)? + 3),
            17 => (0, b.read(3)? + 3),
            18 => (0, b.read(7)? + 11),
            k => (k, 1),
        };
        all.resize(all.len() + n, val);
    }
    if all.len() != nl + nd || all[256] == 0 {
        return Err(invalid());
    }
    Ok((Code::new(&all[..nl])?, Code::new(&all[nl..])?))
}
pub(super) fn zlib(input: &[u8], max: usize) -> Result<Vec<u8>> {
    let out = bounded_zlib(input, max)?;
    if out.len() != max {
        return Err(invalid());
    }
    Ok(out)
}
pub(crate) fn bounded_zlib(input: &[u8], max: usize) -> Result<Vec<u8>> {
    if input.len() < 6
        || input[0] & 15 != 8
        || input[0] >> 4 > 7
        || input[1] & 32 != 0
        || !u16::from_be_bytes([input[0], input[1]]).is_multiple_of(31)
    {
        return Err(invalid());
    }
    let end = input.len() - 4;
    let out = bounded_raw(&input[2..end], max)?;
    let (mut lo, mut hi) = (1u32, 0u32);
    for &v in &out {
        lo = (lo + u32::from(v)) % 65521;
        hi = (hi + lo) % 65521;
    }
    if (hi << 16 | lo).to_be_bytes() != input[end..] {
        return Err(invalid());
    }
    Ok(out)
}
pub(crate) fn raw(input: &[u8], max: usize) -> Result<Vec<u8>> {
    let out = bounded_raw(input, max)?;
    if out.len() != max {
        return Err(invalid());
    }
    Ok(out)
}
fn bounded_raw(input: &[u8], max: usize) -> Result<Vec<u8>> {
    let mut bits = Bits { b: input, at: 0 };
    let mut out = Vec::new();
    out.try_reserve_exact(max.min(input.len().saturating_mul(4)))
        .map_err(|_| invalid())?;
    loop {
        let last = bits.read(1)?;
        let kind = bits.read(2)?;
        if kind == 0 {
            bits.at = bits.at.next_multiple_of(8);
            let n = bits.read(16)?;
            if bits.read(16)? != 65535 - n || n > max - out.len() {
                return Err(invalid());
            }
            let i = bits.at / 8;
            out.extend_from_slice(bits.b.get(i..i + n).ok_or_else(invalid)?);
            bits.at += n * 8;
        } else {
            let (lit, dist) = codes(&mut bits, kind)?;
            loop {
                let symbol = lit.next(&mut bits)?;
                if symbol == 256 {
                    break;
                }
                if out.len() == max {
                    return Err(invalid());
                }
                if symbol < 256 {
                    out.push(symbol as u8);
                    continue;
                }
                let length = match symbol {
                    257..=264 => symbol - 254,
                    265..=284 => {
                        let n = (symbol - 261) / 4;
                        3 + ((4 + (symbol - 265) % 4) << n) + bits.read(n)?
                    }
                    285 => 258,
                    _ => return Err(invalid()),
                };
                let d = match dist.next(&mut bits)? {
                    k @ 0..=3 => k + 1,
                    k @ 4..=29 => {
                        let n = k / 2 - 1;
                        1 + ((2 + k % 2) << n) + bits.read(n)?
                    }
                    _ => return Err(invalid()),
                };
                if d > out.len() || length > max - out.len() {
                    return Err(invalid());
                }
                for _ in 0..length {
                    out.push(out[out.len() - d]);
                }
            }
        }
        if last != 0 {
            break;
        }
    }
    if bits.at.div_ceil(8) != bits.b.len() {
        return Err(invalid());
    }
    Ok(out)
}
