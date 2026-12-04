use super::{Buffer, DType, Error, Result, Tensor};
use std::cmp::Ordering;

// Numeric ties include the two signed zeros. NaNs sort after the numbers
// irrespective of sign or payload, and retain source order within a tie.
pub(super) fn float_order(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

impl Tensor {
    pub(crate) fn with_i64_data<T>(&self, read: impl FnOnce(&[i64]) -> T) -> T {
        let storage = self.0.storage.data.borrow();
        let Buffer::I64(values) = &*storage else {
            unreachable!("I64 kernel dispatch")
        };
        if let Some(range) = self.contiguous_range() {
            read(&values[range])
        } else {
            read(&self.collect_values(values, |x| x))
        }
    }

    pub(super) fn extreme_indices<const MAX: bool>(&self, axis: usize) -> Result<Vec<usize>> {
        let shape = &self.0.shape;
        let Some(&dim) = shape.get(axis) else {
            return Err(Error::InvalidShape("selection axis out of range".into()));
        };
        if dim == 0 {
            return Err(Error::InvalidShape(
                "selection requires a nonempty axis".into(),
            ));
        }
        if self.numel() == 0 {
            return Ok(Vec::new());
        }
        let inner = shape[axis + 1..].iter().product::<usize>();
        Ok(match self.dtype() {
            DType::I64 => self.with_i64_data(|x| extrema::<MAX, _>(x, dim, inner, |_| false)),
            DType::F32 => self.with_f32_data(|x| extrema::<MAX, _>(x, dim, inner, f32::is_nan)),
            _ => self.with_f64_data(|x| extrema::<MAX, _>(x, dim, inner, f64::is_nan)),
        })
    }

    pub(super) fn topk_indices(
        &self,
        k: usize,
        axis: usize,
        largest: bool,
    ) -> (Vec<usize>, Vec<i64>) {
        if k == 0 || self.numel() == 0 {
            return (Vec::new(), Vec::new());
        }
        let dim = self.0.shape[axis];
        let inner = self.0.shape[axis + 1..].iter().product::<usize>();
        match self.dtype() {
            DType::I64 => self.with_i64_data(|x| topk(x, k, dim, inner, largest, i64::cmp)),
            DType::F32 => self.with_f32_data(|x| {
                topk(x, k, dim, inner, largest, |&a, &b| {
                    float_order(&f64::from(a), &f64::from(b))
                })
            }),
            _ => self.with_f64_data(|x| topk(x, k, dim, inner, largest, float_order)),
        }
    }
}

fn extrema<const MAX: bool, T: Copy + PartialOrd>(
    values: &[T],
    dim: usize,
    inner: usize,
    nan: impl Fn(T) -> bool,
) -> Vec<usize> {
    let better = |a: T, b: T| if MAX { a > b } else { a < b };
    if inner == 1 {
        return values
            .chunks_exact(dim)
            .map(|row| extreme_row(row, better, &nan))
            .collect();
    }
    let mut out = Vec::with_capacity(values.len() / dim);
    for block in values.chunks_exact(dim * inner) {
        for lane in 0..inner {
            let mut best = block[lane];
            let mut index = 0;
            for (i, &value) in block[lane..].iter().step_by(inner).enumerate().skip(1) {
                if !nan(best) && (nan(value) || better(value, best)) {
                    best = value;
                    index = i;
                }
            }
            out.push(index);
        }
    }
    out
}

fn extreme_row<T: Copy + PartialEq>(
    row: &[T],
    better: impl Fn(T, T) -> bool,
    nan: impl Fn(T) -> bool,
) -> usize {
    let mut best = row[0];
    let mut index = 0;
    let mut offset = 0;
    if row.len() >= 32 {
        // Independent running maxima shorten the dependency chain on wide class axes.
        let (blocks, _) = row.as_chunks::<4>();
        let mut values = [best; 4];
        let mut indices = [0; 4];
        for (i, block) in blocks.iter().enumerate() {
            for j in 0..4 {
                if nan(block[j]) {
                    return i * 4 + j;
                }
                if better(block[j], values[j]) {
                    values[j] = block[j];
                    indices[j] = i * 4 + j;
                }
            }
        }
        for j in 0..4 {
            if better(values[j], best) || (values[j] == best && indices[j] < index) {
                best = values[j];
                index = indices[j];
            }
        }
        offset = blocks.len() * 4;
    }
    for (j, &value) in row[offset..].iter().enumerate() {
        if nan(value) {
            return offset + j;
        }
        if better(value, best) {
            best = value;
            index = offset + j;
        }
    }
    index
}

fn topk<T>(
    values: &[T],
    k: usize,
    dim: usize,
    inner: usize,
    largest: bool,
    compare: impl Fn(&T, &T) -> Ordering,
) -> (Vec<usize>, Vec<i64>) {
    let len = values.len() / dim * k;
    let mut map = vec![0; len];
    let mut indices = vec![0; len];
    let mut order = Vec::new();
    for (outer, block) in values.chunks_exact(dim * inner).enumerate() {
        for lane in 0..inner {
            let cmp = |&a: &usize, &b: &usize| {
                let ord = compare(&block[a * inner + lane], &block[b * inner + lane]);
                (if largest { ord.reverse() } else { ord }).then_with(|| a.cmp(&b))
            };
            let base = outer * dim * inner + lane;
            let out = outer * k * inner + lane;
            if k == 1 {
                let best = (0..dim).min_by(cmp).expect("nonempty axis");
                map[out] = base + best * inner;
                indices[out] = best as i64;
                continue;
            }
            order.clear();
            order.extend(0..dim);
            if k < dim {
                order.select_nth_unstable_by(k, cmp);
            }
            order[..k].sort_unstable_by(cmp);
            for (r, &index) in order[..k].iter().enumerate() {
                map[out + r * inner] = base + index * inner;
                indices[out + r * inner] = index as i64;
            }
        }
    }
    (map, indices)
}
