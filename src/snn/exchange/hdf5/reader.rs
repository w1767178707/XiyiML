use super::*;
fn slice(b: &[u8], off: usize, n: usize) -> Result<&[u8]> {
    b.get(off..off.checked_add(n).ok_or_else(invalid)?)
        .ok_or_else(invalid)
}
fn val(b: &[u8], off: usize, n: usize) -> Result<usize> {
    let mut bytes = [0; 8];
    bytes[..n].copy_from_slice(slice(b, off, n)?);
    usize::try_from(u64::from_le_bytes(bytes)).map_err(|_| invalid())
}
fn number(b: &[u8], at: usize) -> Result<usize> {
    val(b, at, 8)
}
fn address(b: &[u8], at: usize) -> Result<usize> {
    let x = number(b, at)?;
    if x > MAX_BYTES {
        return Err(invalid());
    }
    Ok(x)
}
fn string(b: &[u8]) -> Result<String> {
    let end = b.iter().take(1025).position(|&c| c == 0).unwrap_or(b.len());
    if !(1..=1024).contains(&end) {
        return Err(invalid());
    }
    String::from_utf8(b[..end].to_vec()).map_err(|_| invalid())
}
fn size(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n > 0 && n <= MAX_BYTES)
        .ok_or_else(invalid)
}
struct Reader<'a> {
    data: &'a [u8],
    visited: BTreeSet<usize>,
    budget: usize,
}
impl<'a> Reader<'a> {
    fn claim(&mut self, n: usize) -> Result<()> {
        self.budget = self.budget.checked_sub(n).ok_or_else(invalid)?;
        Ok(())
    }
    fn node(&mut self, off: usize, head: &[u8]) -> Result<&'a [u8]> {
        self.claim(64)?;
        if self.visited.len() >= 131072
            || !self.visited.insert(off)
            || slice(self.data, off, head.len())? != head
        {
            return Err(invalid());
        }
        Ok(&self.data[off..])
    }
    fn page(
        &mut self,
        addr: usize,
        heap: &[u8],
        depth: usize,
        out: &mut Group,
        level: usize,
    ) -> Result<()> {
        let tree = self.node(addr, b"TREE\0")?;
        let n = val(tree, 6, 2)?;
        if level > 8 || n > 32 {
            return Err(invalid());
        }
        for branch in 0..n {
            let ptr = address(tree, 32 + branch * 16)?;
            if tree[5] > 0 {
                self.page(ptr, heap, depth, out, level + 1)?;
                continue;
            }
            let sym = self.node(ptr, b"SNOD\x01")?;
            let entries = val(sym, 6, 2)?;
            if entries > 8 {
                return Err(invalid());
            }
            for i in 0..entries {
                let p = 8 + i * 40;
                if val(sym, p + 16, 4)? > 1 {
                    return Err(invalid());
                }
                let key = string(heap.get(address(sym, p)?..).ok_or_else(invalid)?)?;
                self.claim(key.len() + size_of::<(String, Value)>())?;
                let object = self.object(address(sym, p + 8)?, depth + 1)?;
                if out.insert(key, object).is_some() {
                    return Err(invalid());
                }
            }
        }
        Ok(())
    }
    fn object(&mut self, off: usize, depth: usize) -> Result<Value> {
        if depth > 4 + 2 * super::super::MAX_NESTING {
            return Err(invalid());
        }
        let h = self.node(off, &[1])?;
        let mut bytes = slice(h, 16, val(h, 8, 4)?)?;
        self.claim(bytes.len())?;
        let mut messages = BTreeMap::new();
        while !bytes.is_empty() {
            let kind = val(bytes, 0, 2)?;
            let len = val(bytes, 2, 2)?;
            let body = slice(bytes, 8, len)?;
            if bytes[4] & 2 != 0 {
                return Err(invalid());
            }
            match kind {
                0 | 5 | 12 | 18 => {}
                1 | 3 | 8 | 11 | 17 => {
                    if messages.insert(kind, body).is_some() {
                        return Err(invalid());
                    }
                }
                _ => return Err(invalid()),
            }
            bytes = &bytes[8 + len..];
        }
        if let Some(&symbol) = messages.get(&17) {
            let heap_off = address(symbol, 8)?;
            let heap = slice(self.data, heap_off, 32)?;
            if &heap[..5] != b"HEAP\0" {
                return Err(invalid());
            }
            let names = slice(self.data, address(heap, 24)?, number(heap, 8)?)?;
            let mut out = Group::new();
            self.page(address(symbol, 0)?, names, depth, &mut out, 0)?;
            return Ok(Value::Group(out));
        }
        let at = |n| messages.get(&n).copied().ok_or_else(invalid);
        let space = at(1)?;
        let rank = val(space, 1, 1)?;
        if space[0] != 1 || rank > 16 {
            return Err(invalid());
        }
        let shape = (0..rank)
            .map(|i| number(space, 8 + i * 8))
            .collect::<Result<Vec<_>>>()?;
        let fmt = at(3)?;
        let width = val(fmt, 4, 4)?;
        let class = fmt[0] & 15;
        let elements = size(&shape)?;
        let text = matches!(class, 3 | 9);
        if text {
            if elements > 131072
                || !(shape.is_empty() || shape.len() == 2 && shape[1] == 2)
                || class == 9 && (width != 16 || fmt[1] & 15 != 1)
                || class == 3 && width > 1024
            {
                return Err(invalid());
            }
            self.claim(elements * size_of::<String>())?;
        } else if !matches!((class, width), (0 | 1, 4 | 8)) || fmt[1] & 1 != 0 {
            return Err(invalid());
        }
        let bytes = size(&[width, elements])?;
        self.claim(elements.checked_mul(width.max(8)).ok_or_else(invalid)?)?;
        let layout = at(8)?;
        let buf;
        let payload = match slice(layout, 0, 2)? {
            [3, 1] if number(layout, 10)? == bytes && !messages.contains_key(&11) => {
                slice(self.data, address(layout, 2)?, bytes)?
            }
            [3, 2] if val(layout, 2, 1)? == rank + 1 => {
                let chunk = (0..=rank)
                    .map(|i| val(layout, 11 + 4 * i, 4))
                    .collect::<Result<Vec<_>>>()?;
                if chunk[rank] != width || rank == 0 {
                    return Err(invalid());
                }
                let compressed = if let Some(&filter) = messages.get(&11) {
                    if slice(filter, 0, 2)? != [1, 1] || val(filter, 8, 2)? != 1 {
                        return Err(invalid());
                    }
                    true
                } else {
                    false
                };
                buf = self.chunks(&shape, &chunk, address(layout, 3)?, compressed, bytes)?;
                &buf[..]
            }
            _ => return Err(invalid()),
        };
        if text {
            let mut items = Vec::with_capacity(elements);
            for e in payload.chunks_exact(width) {
                let text = if class == 9 {
                    let n = val(e, 0, 4)?;
                    if !(1..=1024).contains(&n) {
                        return Err(invalid());
                    }
                    // Every variable-length reference creates an owned copy, even for shared heaps.
                    self.claim(n)?;
                    let heap = self.data.get(address(e, 4)?..).ok_or_else(invalid)?;
                    if slice(heap, 0, 5)? != b"GCOL\x01" {
                        return Err(invalid());
                    }
                    let target = val(e, 12, 4)?;
                    let heap = slice(heap, 0, number(heap, 8)?)?;
                    let mut i = 16;
                    loop {
                        self.claim(16)?;
                        let id = val(heap, i, 2)?;
                        let len = address(heap, i + 8)?;
                        if id == target && len == n && id != 0 {
                            break string(slice(heap, i + 16, n)?)?;
                        }
                        if id == 0 {
                            return Err(invalid());
                        }
                        i += 16 + len.next_multiple_of(8);
                    }
                } else {
                    self.claim(width)?;
                    string(e)?
                };
                items.push(text);
            }
            return Ok(Value::Text(items));
        }
        let tensor = match (class, width) {
            (1, 4) => Tensor::from_f32_bits(
                payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| u32::from_le_bytes(b))
                    .collect(),
                shape,
            )?,
            (1, 8) => Tensor::new(
                payload
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&b| f64::from_le_bytes(b))
                    .collect(),
                shape,
            )?,
            (0, 8) => Tensor::from_i64(
                payload
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&b| i64::from_le_bytes(b))
                    .collect(),
                shape,
            )?,
            (0, 4) => Tensor::from_i64(
                payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| i64::from(i32::from_le_bytes(b)))
                    .collect(),
                shape,
            )?,
            _ => return Err(invalid()),
        };
        Ok(Value::Numeric(tensor))
    }
    fn chunks(
        &mut self,
        shape: &[usize],
        chunk: &[usize],
        root: usize,
        compressed: bool,
        bytes: usize,
    ) -> Result<Vec<u8>> {
        let rank = shape.len();
        let width = chunk[rank];
        let len = size(chunk)?;
        let mut out = Vec::new();
        let mut stack = vec![root];
        let mut starts = BTreeSet::new();
        let mut written = 0;
        while let Some(ptr) = stack.pop() {
            let tree = self.node(ptr, b"TREE\x01")?;
            let n = val(tree, 6, 2)?;
            if n > 128 {
                return Err(invalid());
            }
            for j in 0..n {
                let p = 24 + (rank + 3) * 8 * j;
                let child = address(tree, p + (rank + 2) * 8)?;
                if tree[5] != 0 {
                    if stack.len() >= 131072 {
                        return Err(invalid());
                    }
                    stack.push(child);
                    continue;
                }
                let src = slice(self.data, child, val(tree, p, 4)?)?;
                let mask = val(tree, p + 4, 4)?;
                self.claim(64 + std::mem::size_of_val(shape))?;
                let start = (0..rank)
                    .map(|i| number(tree, p + 8 + i * 8))
                    .collect::<Result<Vec<_>>>()?;
                if (0..rank).any(|i| start[i] >= shape[i] || !start[i].is_multiple_of(chunk[i]))
                    || !starts.insert(start.clone())
                {
                    return Err(invalid());
                }
                self.claim(len)?;
                let buf;
                let data = if compressed && mask == 0 {
                    self.claim(src.len())?;
                    buf = inflate::zlib(src, len)?;
                    &buf[..]
                } else if src.len() == len && mask <= 1 {
                    src
                } else {
                    return Err(invalid());
                };
                if out.is_empty() {
                    out.try_reserve_exact(bytes).map_err(|_| invalid())?;
                    out.resize(bytes, 0);
                }
                let row = chunk[rank - 1] * width;
                let copy = width * (shape[rank - 1] - start[rank - 1]).min(chunk[rank - 1]);
                'rows: for (i, line) in data.chunks_exact(row).enumerate() {
                    let mut index = start[rank - 1];
                    let mut stride = shape[rank - 1];
                    let mut k = i;
                    for a in (0..rank - 1).rev() {
                        let coord = start[a] + k % chunk[a];
                        if coord >= shape[a] {
                            continue 'rows;
                        }
                        index += coord * stride;
                        stride *= shape[a];
                        k /= chunk[a];
                    }
                    let dst = index * width;
                    out[dst..dst + copy].copy_from_slice(&line[..copy]);
                    written += copy;
                }
            }
        }
        if written != bytes {
            return Err(invalid());
        }
        Ok(out)
    }
}
pub(in crate::snn::exchange) fn decode(b: &[u8]) -> Result<Group> {
    if b.len() > MAX_BYTES
        || slice(b, 0, 9)? != [MAGIC.as_slice(), &[0]].concat()
        || slice(b, 13, 2)? != [8, 8]
        || number(b, 24)? != 0
        || number(b, 40)? != b.len()
    {
        return Err(invalid());
    }
    let mut h = Reader {
        data: b,
        visited: BTreeSet::new(),
        budget: MAX_BYTES * 2,
    };
    if let Value::Group(g) = h.object(address(b, 64)?, 0)? {
        Ok(g)
    } else {
        Err(invalid())
    }
}
