//! Seek only the label and spike tables, then index the numeric variable-length heap entries.
use super::{Result, bad};
use crate::snn::exchange::hdf5::inflate::bounded_zlib;
use std::{
    collections::BTreeMap,
    io::{Read, Seek, SeekFrom},
};

fn val(b: &[u8], p: usize, n: usize) -> Result<usize> {
    let mut bytes = [0; 8];
    bytes[..n].copy_from_slice(
        b.get(p..p.checked_add(n).ok_or_else(bad)?)
            .ok_or_else(bad)?,
    );
    usize::try_from(u64::from_le_bytes(bytes)).map_err(|_| bad())
}
fn num(b: &[u8], p: usize) -> Result<usize> {
    val(b, p, 8)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Record {
    pub(super) start: usize,
    pub(super) size: usize,
    pub(super) width: usize,
}
impl Record {
    pub(super) fn read(&self, source: &mut (impl Read + Seek)) -> Result<Vec<u8>> {
        source.seek(SeekFrom::Start(self.start as u64))?;
        let mut v = vec![0; self.size];
        source.read_exact(&mut v)?;
        Ok(v)
    }
}
struct Reader<'a, F> {
    source: &'a mut F,
    len: usize,
    budget: usize,
    heap: BTreeMap<(usize, usize), (usize, usize)>,
}
type Messages = BTreeMap<usize, Vec<u8>>;

#[derive(Clone, Copy)]
enum Filters {
    None,
    Deflate,
    ShuffleDeflate,
}

impl Filters {
    fn parse(bytes: &[u8], width: usize) -> Result<Self> {
        if bytes.starts_with(&[1, 1]) && val(bytes, 8, 2)? == 1 {
            return Ok(Self::Deflate);
        }
        if !bytes.starts_with(&[1, 2]) || val(bytes, 8, 2)? != 2 || val(bytes, 14, 2)? != 1 {
            return Err(bad());
        }
        let name_len = val(bytes, 10, 2)?;
        let params = 16 + name_len;
        if !name_len.is_multiple_of(8)
            || val(bytes, params, 4)? != width
            || val(bytes, params + 8, 2)? != 1
        {
            return Err(bad());
        }
        Ok(Self::ShuffleDeflate)
    }

    fn decode(
        self,
        mut block: Vec<u8>,
        mask: usize,
        chunk: usize,
        width: usize,
    ) -> Result<Vec<u8>> {
        // Each mask bit skips the corresponding filter in the file's write order.
        let (allowed, deflate, shuffled) = match self {
            Self::None => (0, false, false),
            Self::Deflate => (1, mask & 1 == 0, false),
            Self::ShuffleDeflate => (3, mask & 2 == 0, mask & 1 == 0),
        };
        if mask > allowed {
            return Err(bad());
        }
        if deflate {
            block = bounded_zlib(&block, chunk * width)?;
        }
        if block.len() != chunk * width {
            return Err(bad());
        }
        if shuffled {
            let mut result = vec![0; block.len()];
            for (byte, plane) in block.chunks_exact(chunk).enumerate() {
                for (record, &value) in result.chunks_exact_mut(width).zip(plane) {
                    record[byte] = value;
                }
            }
            return Ok(result);
        }
        Ok(block)
    }
}

impl<F: Read + Seek> Reader<'_, F> {
    fn get(&mut self, start: usize, n: usize) -> Result<Vec<u8>> {
        self.budget = self.budget.checked_sub(n).ok_or_else(bad)?;
        if n > 32 << 20 || start.checked_add(n).is_none_or(|end| end > self.len) {
            return Err(bad());
        }
        Record {
            start,
            size: n,
            width: 1,
        }
        .read(self.source)
    }
    fn messages(&mut self, addr: usize) -> Result<Messages> {
        let head = self.get(addr, 16)?;
        if head[0] != 1 {
            return Err(bad());
        }
        let mut queue = vec![(addr + 16, val(&head, 8, 4)?)];
        let mut fields = Messages::new();
        let mut n = 0;
        while let Some((start, len)) = queue.pop() {
            n += 1;
            if n > 32 || len > 1 << 20 {
                return Err(bad());
            }
            let data = self.get(start, len)?;
            let mut p = 0;
            while p < data.len() {
                let kind = val(&data, p, 2)?;
                let size = val(&data, p + 2, 2)?;
                let body = data.get(p + 8..p + 8 + size).ok_or_else(bad)?;
                if data[p + 4] & 2 != 0 {
                    return Err(bad());
                }
                match kind {
                    0 | 5 | 12 | 18 => (),
                    16 => queue.push((num(body, 0)?, num(body, 8)?)),
                    1 | 3 | 8 | 11 | 17 if fields.insert(kind, body.to_vec()).is_none() => (),
                    _ => return Err(bad()),
                }
                p += 8 + size;
            }
        }
        Ok(fields)
    }
    fn children(&mut self, addr: usize) -> Result<BTreeMap<String, usize>> {
        let fields = self.messages(addr)?;
        let refs = fields.get(&17).ok_or_else(bad)?;
        let heap = self.get(num(refs, 8)?, 32)?;
        if &heap[..5] != b"HEAP\0" {
            return Err(bad());
        }
        let names = self.get(num(&heap, 24)?, num(&heap, 8)?)?;
        let mut stack = vec![num(refs, 0)?];
        let mut out = BTreeMap::new();
        let mut pages = 0;
        while let Some(off) = stack.pop() {
            pages += 1;
            if pages > 64 {
                return Err(bad());
            }
            let tree = self.get(off, 24)?;
            let n = val(&tree, 6, 2)?;
            if &tree[..5] != b"TREE\0" || n > 32 {
                return Err(bad());
            }
            let keys = self.get(off + 24, n * 16)?;
            for i in 0..n {
                let child = num(&keys, 8 + i * 16)?;
                if tree[5] != 0 {
                    stack.push(child);
                    continue;
                }
                let node = self.get(child, 8)?;
                let entries = val(&node, 6, 2)?;
                if &node[..5] != b"SNOD\x01" || entries > 8 {
                    return Err(bad());
                }
                let syms = self.get(child + 8, 40 * entries)?;
                for e in syms.as_chunks::<40>().0 {
                    if val(e, 16, 4)? > 1 {
                        return Err(bad());
                    }
                    let tail = names.get(num(e, 0)?..).ok_or_else(bad)?;
                    let end = tail
                        .iter()
                        .take(1025)
                        .position(|x| *x == 0)
                        .ok_or_else(bad)?;
                    let key = std::str::from_utf8(&tail[..end]).map_err(|_| bad())?;
                    if out.insert(key.to_owned(), num(e, 8)?).is_some() {
                        return Err(bad());
                    }
                }
            }
        }
        Ok(out)
    }
    fn table(&mut self, addr: usize, kind: Field) -> Result<(usize, Vec<u8>)> {
        let fields = self.messages(addr)?;
        let space = fields.get(&1).ok_or_else(bad)?;
        let fmt = fields.get(&3).ok_or_else(bad)?;
        let layout = fields.get(&8).ok_or_else(bad)?;
        if !space.starts_with(&[1, 1]) {
            return Err(bad());
        }
        let n = num(space, 8)?;
        let width = val(fmt, 4, 4)?;
        let base = if matches!(kind, Field::Label) {
            fmt.as_slice()
        } else {
            if fmt[0] & 15 != 9 || fmt[1] & 15 != 0 || width != 16 {
                return Err(bad());
            }
            &fmt[8..]
        };
        let w = val(base, 4, 4)?;
        if n == 0
            || n > 500_000
            || base[1] & 1 != 0
            || !match kind {
                Field::Time => {
                    base[0] & 15 == 1
                        && (matches!(w, 4 | 8)
                            || base.starts_with(&[
                                17, 32, 15, 0, 2, 0, 0, 0, 0, 0, 16, 0, 10, 5, 0, 10, 15, 0, 0, 0,
                            ]))
                }
                _ => base[0] & 15 == 0 && matches!(w, 1 | 2 | 4 | 8),
            }
        {
            return Err(bad());
        }
        let bytes = n * width;
        if layout.starts_with(&[3, 1]) && !fields.contains_key(&11) && num(layout, 10)? == bytes {
            return Ok((w, self.get(num(layout, 2)?, bytes)?));
        }
        if !layout.starts_with(&[3, 2, 2]) || val(layout, 15, 4)? != width {
            return Err(bad());
        }
        let chunk = val(layout, 11, 4)?;
        if chunk == 0 || chunk > 500_000 {
            return Err(bad());
        }
        let filters = if let Some(f) = fields.get(&11) {
            Filters::parse(f, width)?
        } else {
            Filters::None
        };
        let mut stack = vec![num(layout, 3)?];
        let mut seen = vec![false; n.div_ceil(chunk)];
        let mut result = vec![0; bytes];
        let mut pages = 0;
        while let Some(off) = stack.pop() {
            pages += 1;
            if pages > 32768 {
                return Err(bad());
            }
            let tree = self.get(off, 24)?;
            let count = val(&tree, 6, 2)?;
            if &tree[..5] != b"TREE\x01" || count > 128 {
                return Err(bad());
            }
            let body = self.get(off + 24, count * 32)?;
            for entry in body.as_chunks::<32>().0 {
                let child = num(entry, 24)?;
                if tree[5] != 0 {
                    if stack.len() > 32768 {
                        return Err(bad());
                    }
                    stack.push(child);
                    continue;
                }
                let index = num(entry, 8)?;
                let mask = val(entry, 4, 4)?;
                if index >= n || !index.is_multiple_of(chunk) || seen[index / chunk] {
                    return Err(bad());
                }
                seen[index / chunk] = true;
                let block = self.get(child, val(entry, 0, 4)?)?;
                let block = filters.decode(block, mask, chunk, width)?;
                let size = (n - index).min(chunk) * width;
                result[index * width..index * width + size].copy_from_slice(&block[..size]);
            }
        }
        if !seen.iter().all(|v| *v) {
            return Err(bad());
        }
        Ok((w, result))
    }
    fn record(&mut self, entry: &[u8], width: usize) -> Result<Record> {
        let count = val(entry, 0, 4)?;
        if count > 2_000_000 {
            return Err(bad());
        }
        let heap = num(entry, 4)?;
        let id = val(entry, 12, 4)?;
        if count == 0 && heap == 0 && id == 0 {
            return Ok(Record {
                start: 0,
                size: 0,
                width,
            });
        }
        if !self.heap.contains_key(&(heap, 0)) {
            let head = self.get(heap, 16)?;
            if &head[..5] != b"GCOL\x01" {
                return Err(bad());
            }
            let size = num(&head, 8)?;
            if !(16..=64 << 20).contains(&size) || size > self.len - heap {
                return Err(bad());
            }
            self.heap.insert((heap, 0), (heap, size));
            let mut p = 16;
            while p + 16 <= size {
                let header = self.get(heap + p, 16)?;
                let object = val(&header, 0, 2)?;
                if object == 0 {
                    break;
                }
                let len = num(&header, 8)?;
                p += 16;
                if len > size - p
                    || self.heap.len() > 1_200_000
                    || self.heap.insert((heap, object), (heap + p, len)).is_some()
                {
                    return Err(bad());
                }
                p += len.next_multiple_of(8);
            }
        }
        let &(start, size) = self.heap.get(&(heap, id)).ok_or_else(bad)?;
        if id == 0 || size != count * width {
            return Err(bad());
        }
        Ok(Record { start, size, width })
    }
}
enum Field {
    Time,
    Unit,
    Label,
}
pub(super) fn index(
    file: &mut (impl Read + Seek),
    classes: usize,
) -> Result<Vec<(Record, Record, i64)>> {
    let len = usize::try_from(file.seek(SeekFrom::End(0))?).map_err(|_| bad())?;
    let mut r = Reader {
        source: file,
        len,
        budget: 128 << 20,
        heap: BTreeMap::new(),
    };
    let head = r.get(0, 96)?;
    if &head[..9] != b"\x89HDF\r\n\x1a\n\0"
        || head[13..15] != [8, 8]
        || num(&head, 24)? != 0
        || num(&head, 40)? != len
    {
        return Err(bad());
    }
    let root = r.children(num(&head, 64)?)?;
    let spikes = r.children(*root.get("spikes").ok_or_else(bad)?)?;
    let (lw, labels) = r.table(*root.get("labels").ok_or_else(bad)?, Field::Label)?;
    let (tw, times) = r.table(*spikes.get("times").ok_or_else(bad)?, Field::Time)?;
    let (uw, units) = r.table(*spikes.get("units").ok_or_else(bad)?, Field::Unit)?;
    let n = labels.len() / lw;
    if n * 16 != times.len() || units.len() != times.len() {
        return Err(bad());
    }
    let mut index = Vec::with_capacity(n);
    for (i, (t, u)) in times
        .as_chunks::<16>()
        .0
        .iter()
        .zip(units.as_chunks::<16>().0)
        .enumerate()
    {
        let label = val(&labels, i * lw, lw)?;
        if label >= classes || val(t, 0, 4)? != val(u, 0, 4)? {
            return Err(bad());
        }
        index.push((r.record(t, tw)?, r.record(u, uw)?, label as i64));
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shd_filter_order_and_skipped_stages() -> Result<()> {
        let mut metadata = [
            1, 2, 0, 0, 0, 0, 0, 0, 2, 0, 8, 0, 1, 0, 1, 0, 115, 104, 117, 102, 102, 108, 101, 0,
            2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 8, 0, 1, 0, 1, 0, 100, 101, 102, 108, 97, 116, 101, 0, 1,
            0, 0, 0, 0, 0, 0, 0,
        ];
        let filters = Filters::parse(&metadata, 2)?;
        let original = vec![1, 2, 3, 4, 5, 6];
        let shuffled = vec![1, 3, 5, 2, 4, 6];
        let compressed = vec![120, 156, 99, 100, 98, 102, 97, 101, 3, 0, 0, 62, 0, 22];
        let both = vec![120, 156, 99, 100, 102, 101, 98, 97, 3, 0, 0, 67, 0, 22];
        for (mask, data) in [both, compressed, shuffled, original.clone()]
            .into_iter()
            .enumerate()
        {
            assert_eq!(filters.decode(data, mask, 3, 2)?, original);
        }
        assert!(filters.decode(original, 4, 3, 2).is_err());
        assert!(Filters::parse(&metadata, 16).is_err());
        metadata[32] = 8;
        assert!(Filters::parse(&metadata, 2).is_err());
        Ok(())
    }
}
