//! Validated indexing, shape transforms and Einstein contractions.
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScatterReduction {
    Sum,
    Product,
    Mean,
    Amax,
    Amin,
}

fn axis(dim: isize, rank: usize) -> Result<usize> {
    let d = if dim < 0 { rank as isize + dim } else { dim };
    if d < 0 || d as usize >= rank {
        return Err(Error::InvalidShape("axis outside tensor rank".into()));
    }
    Ok(d as usize)
}
fn scatter_map(base: &Tensor, dim: isize, index: &Tensor, source: &Tensor) -> Result<Vec<usize>> {
    let a = axis(dim, base.ndim())?;
    let s = source.shape();
    if index.shape() != s
        || s.len() != base.ndim()
        || base.dtype() != source.dtype()
        || s.iter()
            .enumerate()
            .any(|(i, &d)| i != a && d > base.0.shape[i])
    {
        return Err(Error::InvalidShape(
            "scatter source/index shape or dtype mismatch".into(),
        ));
    }
    let ds = strides(&base.shape());
    let ss = strides(&s);
    index
        .data_i64()?
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let v = usize::try_from(v)
                .ok()
                .filter(|&v| v < base.0.shape[a])
                .ok_or_else(|| Error::InvalidArgument("scatter index out of range".into()))?;
            Ok(v * ds[a]
                + (0..s.len())
                    .filter(|&d| d != a)
                    .map(|d| (i / ss[d] % s[d]) * ds[d])
                    .sum::<usize>())
        })
        .collect()
}

impl Tensor {
    /// Product reduction, including exact I64 wrapping arithmetic and zero-safe VJPs.
    pub fn prod_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        if self.dtype() == DType::Bool {
            return self.to_dtype(DType::I64)?.prod_dim(dim, keepdim);
        }
        let a = axis(dim, self.ndim())?;
        let s = self.shape();
        let ss = strides(&s);
        let mut output = s.clone();
        if keepdim {
            output[a] = 1;
        } else {
            output.remove(a);
        }
        let os = strides(&output);
        let indices = (0..self.numel())
            .map(|i| {
                let mut target = 0;
                let mut k = 0;
                for d in 0..s.len() {
                    if d == a {
                        if keepdim {
                            k += 1;
                        }
                        continue;
                    }
                    target += (i / ss[d] % s[d]) * os[k];
                    k += 1;
                }
                target as i64
            })
            .collect::<Vec<_>>();
        let index = Self::from_i64(indices, vec![self.numel()])?;
        Self::full(&[elements(&output)?], 1., self.dtype())?
            .scatter_reduce(
                0,
                &index,
                &self.flatten()?,
                ScatterReduction::Product,
                false,
            )?
            .reshape(&output)
    }
    pub fn prod(&self) -> Result<Self> {
        self.flatten()?.prod_dim(0, false)
    }
    /// Tiling with NumPy/PyTorch rank padding semantics.
    pub fn tile(&self, dims: &[usize]) -> Result<Self> {
        let mut repeats = vec![1; self.ndim().saturating_sub(dims.len())];
        repeats.extend_from_slice(dims);
        self.repeat(&repeats)
    }
    pub fn flip(&self, dims: &[isize]) -> Result<Self> {
        let axes = dims
            .iter()
            .map(|&d| axis(d, self.ndim()))
            .collect::<Result<Vec<_>>>()?;
        if axes.iter().copied().collect::<HashSet<_>>().len() != axes.len() {
            return Err(Error::InvalidArgument(
                "flip dimensions must be unique".into(),
            ));
        }
        let s = self.shape();
        let st = strides(&s);
        let map = (0..self.numel())
            .map(|i| {
                (0..s.len())
                    .map(|d| {
                        let c = i / st[d] % s[d];
                        (if axes.contains(&d) { s[d] - 1 - c } else { c }) * st[d]
                    })
                    .sum()
            })
            .collect();
        self.take_map(map, s)
    }
    /// Empty dims flatten the tensor first; otherwise each shift has one axis.
    pub fn roll(&self, shifts: &[isize], dims: &[isize]) -> Result<Self> {
        if dims.is_empty() {
            if shifts.len() != 1 {
                return Err(Error::InvalidArgument(
                    "flattened roll needs one shift".into(),
                ));
            }
            return self.flatten()?.roll(shifts, &[0])?.reshape(&self.shape());
        }
        if shifts.len() != dims.len() {
            return Err(Error::InvalidArgument("roll shifts/dims differ".into()));
        }
        let s = self.shape();
        let st = strides(&s);
        let empty = self.numel() == 0;
        let mut offsets = vec![0usize; s.len()];
        for (&shift, &dim) in shifts.iter().zip(dims) {
            let a = axis(dim, s.len())?;
            if s[a] != 0 && !empty {
                offsets[a] = (offsets[a] + shift.rem_euclid(s[a] as isize) as usize) % s[a];
            }
        }
        let map = (0..self.numel())
            .map(|i| {
                (0..s.len())
                    .map(|d| {
                        let c = i / st[d] % s[d];
                        ((c + s[d] - offsets[d]) % s[d]) * st[d]
                    })
                    .sum()
            })
            .collect();
        self.take_map(map, s)
    }
    pub fn unbind(&self, dim: isize) -> Result<Vec<Self>> {
        let a = axis(dim, self.ndim())?;
        elements(&[self.0.shape[a]])?;
        (0..self.0.shape[a])
            .map(|i| self.select(dim, i as isize))
            .collect()
    }
    pub fn split_with_sizes(&self, sizes: &[usize], dim: isize) -> Result<Vec<Self>> {
        let a = axis(dim, self.ndim())?;
        let total = sizes.iter().try_fold(0usize, |n, &d| {
            n.checked_add(d)
                .ok_or_else(|| Error::InvalidShape("split sizes overflow".into()))
        })?;
        if total != self.0.shape[a] {
            return Err(Error::InvalidShape(
                "split sizes must sum to axis size".into(),
            ));
        }
        let mut start = 0;
        sizes
            .iter()
            .map(|&n| {
                let t = self.narrow(a, start, n);
                start += n;
                t
            })
            .collect()
    }
    /// Diagonal along two dimensions; the diagonal dimension is appended last.
    pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        let a = axis(dim1, self.ndim())?;
        let b = axis(dim2, self.ndim())?;
        if a == b {
            return Err(Error::InvalidArgument(
                "diagonal dimensions must differ".into(),
            ));
        }
        let s = self.shape();
        let st = strides(&s);
        let row = offset.unsigned_abs() * usize::from(offset < 0);
        let col = offset.unsigned_abs() * usize::from(offset > 0);
        let n = s[a].saturating_sub(row).min(s[b].saturating_sub(col));
        let others = (0..s.len())
            .filter(|&d| d != a && d != b)
            .collect::<Vec<_>>();
        let mut shape = others.iter().map(|&d| s[d]).collect::<Vec<_>>();
        shape.push(n);
        let count = elements(&shape)?;
        let os = strides(&shape);
        let size = self.numel();
        let original = self.shape();
        let mut layout = others
            .iter()
            .map(|&d| self.0.strides[d])
            .collect::<Vec<_>>();
        let empty = count == 0;
        layout.push(if empty {
            self.0.strides[a].saturating_add(self.0.strides[b])
        } else {
            self.0.strides[a]
                .checked_add(self.0.strides[b])
                .ok_or_else(|| Error::InvalidShape("diagonal stride overflow".into()))?
        });
        let offset = if empty {
            self.0.offset
        } else {
            row.checked_mul(self.0.strides[a])
                .and_then(|r| {
                    col.checked_mul(self.0.strides[b])
                        .and_then(|c| r.checked_add(c))
                })
                .and_then(|d| self.0.offset.checked_add(d))
                .ok_or_else(|| Error::InvalidShape("diagonal offset overflow".into()))?
        };
        let position = move |i: usize| {
            let j = i % n;
            (row + j) * st[a]
                + (col + j) * st[b]
                + others
                    .iter()
                    .enumerate()
                    .map(|(k, &d)| (i / os[k] % s[d]) * st[d])
                    .sum::<usize>()
        };
        let graph_position = position.clone();
        self.alias_operation(shape, layout, offset, move |g| {
            let mut dx = vec![0.; size];
            for (i, &v) in g.iter().enumerate() {
                dx[position(i)] += v;
            }
            Ok(vec![dx])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                let map: Vec<_> = (0..count).map(&graph_position).collect();
                Ok(vec![Self::scatter_flat(g, &map, &original)?])
            })
        })
    }
    pub fn diag(&self, offset: isize) -> Result<Self> {
        match self.ndim() {
            1 => self.diag_embed(offset, -2, -1),
            2 => Ok(self.diagonal(offset, 0, 1)?.copy()),
            _ => Err(Error::InvalidShape(
                "diag requires one or two dimensions".into(),
            )),
        }
    }
    pub fn diag_embed(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        if self.ndim() == 0 {
            return Err(Error::InvalidShape(
                "diag_embed requires at least one dimension".into(),
            ));
        }
        let rank = self.ndim() + 1;
        let a = axis(dim1, rank)?;
        let b = axis(dim2, rank)?;
        if a == b {
            return Err(Error::InvalidArgument(
                "diag_embed dimensions must differ".into(),
            ));
        }
        let s = self.shape();
        let n = s[s.len() - 1];
        let d = n
            .checked_add(offset.unsigned_abs())
            .ok_or_else(|| Error::InvalidShape("diagonal size overflow".into()))?;
        let mut batch = s[..s.len() - 1].iter();
        let mut shape = vec![0; rank];
        for (i, out) in shape.iter_mut().enumerate() {
            *out = if i == a || i == b {
                d
            } else {
                *batch.next().expect("batch dimension")
            };
        }
        elements(&shape)?;
        let dst = strides(&shape);
        let src = strides(&s);
        let others = (0..rank).filter(|&i| i != a && i != b).collect::<Vec<_>>();
        let row = offset.unsigned_abs() * usize::from(offset < 0);
        let col = offset.unsigned_abs() * usize::from(offset > 0);
        let map = (0..self.numel())
            .map(|i| {
                let j = i % n;
                (j + row) * dst[a]
                    + (j + col) * dst[b]
                    + others
                        .iter()
                        .enumerate()
                        .map(|(k, &d)| (i / src[k] % s[k]) * dst[d])
                        .sum::<usize>()
            })
            .collect::<Vec<_>>();
        if self.dtype() == DType::I64 {
            let mut out = vec![0; elements(&shape)?];
            for (&i, v) in map.iter().zip(self.data_i64()?) {
                out[i] = v;
            }
            Self::from_i64(out, shape)
        } else if self.dtype() == DType::Bool {
            let mut out = vec![false; elements(&shape)?];
            for (&i, v) in map.iter().zip(self.data_bool()?) {
                out[i] = v;
            }
            Self::from_bool(out, shape)
        } else {
            Self::scatter_flat(self, &map, &shape)
        }
    }
    /// `indexing_xy=true` swaps the first two output dimensions; scalars are length-one vectors.
    pub fn meshgrid(inputs: &[Tensor], indexing_xy: bool) -> Result<Vec<Tensor>> {
        if inputs.is_empty()
            || inputs
                .iter()
                .any(|t| t.ndim() > 1 || t.dtype() != inputs[0].dtype())
        {
            return Err(Error::InvalidArgument(
                "meshgrid needs scalar/vector tensors with uniform dtype".into(),
            ));
        }
        let mut shape = inputs.iter().map(Tensor::numel).collect::<Vec<_>>();
        if indexing_xy && shape.len() > 1 {
            shape.swap(0, 1);
        }
        inputs
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let mut s = vec![1; inputs.len()];
                let a = if indexing_xy && i < 2 && inputs.len() > 1 {
                    1 - i
                } else {
                    i
                };
                s[a] = t.numel();
                t.reshape(&s)?.expand(&shape)
            })
            .collect()
    }
    pub fn index_add(
        &self,
        dim: isize,
        indices: &[usize],
        source: &Tensor,
        alpha: f64,
    ) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        let mut expected = self.shape();
        expected[a] = indices.len();
        if source.shape() != expected
            || source.dtype() != self.dtype()
            || indices.iter().any(|&i| i >= self.0.shape[a])
        {
            return Err(Error::InvalidShape(
                "index_add index/source mismatch".into(),
            ));
        }
        let st = strides(&source.shape());
        let dst = strides(&self.shape());
        let map = (0..source.numel())
            .map(|i| {
                (0..self.ndim())
                    .map(|d| {
                        let c = i / st[d] % source.0.shape[d];
                        (if d == a { indices[c] } else { c }) * dst[d]
                    })
                    .sum::<usize>()
            })
            .collect::<Vec<_>>();
        if self.dtype() == DType::I64 {
            if !alpha.is_finite()
                || alpha.fract() != 0.0
                || alpha < i64::MIN as f64
                || alpha >= -(i64::MIN as f64)
            {
                return Err(Error::InvalidArgument(
                    "integer index_add requires representable integer alpha".into(),
                ));
            }
            let mut out = self.data_i64()?;
            for (&i, v) in map.iter().zip(source.data_i64()?) {
                out[i] = out[i].wrapping_add(v.wrapping_mul(alpha as i64));
            }
            Self::from_i64(out, self.shape())
        } else if self.dtype().is_floating() {
            self.add(&Self::scatter_flat(
                &source.scale(alpha)?,
                &map,
                &self.shape(),
            )?)
        } else {
            Err(Error::InvalidArgument(
                "index_add requires numeric dtype".into(),
            ))
        }
    }
    pub fn index_copy(&self, dim: isize, indices: &[usize], source: &Tensor) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        let mut s = self.shape();
        s[a] = indices.len();
        if source.shape() != s
            || source.dtype() != self.dtype()
            || indices.iter().any(|&i| i >= self.0.shape[a])
        {
            return Err(Error::InvalidShape(
                "index_copy index/source mismatch".into(),
            ));
        }
        let st = strides(&s);
        let dst = strides(&self.shape());
        let map = (0..source.numel())
            .map(|i| {
                (0..s.len())
                    .map(|d| {
                        let c = i / st[d] % s[d];
                        (if d == a { indices[c] } else { c }) * dst[d]
                    })
                    .sum::<usize>()
            })
            .collect::<Vec<_>>();
        self.put_map(&map, source, false)
    }
    /// Broadcasted integer indices address leading dimensions. Boolean masks are
    /// expressed separately using masked operators. Overwrite duplicates are rejected.
    pub fn index_put(&self, indices: &[Tensor], values: &Tensor, accumulate: bool) -> Result<Self> {
        if indices.is_empty() || indices.len() > self.ndim() || values.dtype() != self.dtype() {
            return Err(Error::InvalidArgument(
                "index_put needs integer indices and matching value dtype".into(),
            ));
        }
        let (map, expected) = self.advanced_index_map(indices)?;
        let source = values.expand(&expected)?;
        self.put_map(&map, &source, accumulate)
    }
    /// Broadcasted integer advanced indexing of leading dimensions. Indices may
    /// be negative; trailing dimensions are copied in full. The result is a copy.
    pub fn index(&self, indices: &[Tensor]) -> Result<Self> {
        let (map, shape) = self.advanced_index_map(indices)?;
        self.take_map(map, shape)
    }
    fn advanced_index_map(&self, indices: &[Tensor]) -> Result<(Vec<usize>, Vec<usize>)> {
        if indices.is_empty() || indices.len() > self.ndim() {
            return Err(Error::InvalidArgument(
                "integer indices must address leading tensor dimensions".into(),
            ));
        }
        let shape = indices
            .iter()
            .try_fold(Vec::new(), |s, t| broadcast_shape(&s, &t.shape()))?;
        let count = elements(&shape)?;
        let mut expanded = Vec::new();
        for (a, t) in indices.iter().enumerate() {
            let data = t.data_i64()?;
            let map = broadcast_map(&shape, &t.shape());
            let n = self.0.shape[a];
            expanded.push(
                map.into_iter()
                    .map(|i| {
                        let v = data[i];
                        let v = if v < 0 {
                            usize::try_from(v.unsigned_abs())
                                .ok()
                                .and_then(|v| n.checked_sub(v))
                        } else {
                            usize::try_from(v).ok()
                        };
                        v.filter(|&v| v < n).ok_or_else(|| {
                            Error::InvalidArgument("index_put index out of range".into())
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        let tail = &self.0.shape[indices.len()..];
        let dst = strides(&self.shape());
        let mut expected = shape;
        expected.extend_from_slice(tail);
        let total = elements(&expected)?;
        if total == 0 {
            return Ok((Vec::new(), expected));
        }
        let width = elements(tail)?;
        let mut map = Vec::with_capacity(total);
        for i in 0..count {
            let at = expanded
                .iter()
                .enumerate()
                .map(|(a, v)| v[i] * dst[a])
                .sum::<usize>();
            map.extend((0..width).map(|j| at + j));
        }
        Ok((map, expected))
    }
    fn put_map(&self, map: &[usize], source: &Tensor, accumulate: bool) -> Result<Self> {
        if !accumulate && map.iter().copied().collect::<HashSet<_>>().len() != map.len() {
            return Err(Error::InvalidArgument(
                "duplicate overwrite indices are ambiguous; use accumulate=true".into(),
            ));
        }
        if self.dtype() == DType::I64 {
            let mut out = self.data_i64()?;
            for (&i, v) in map.iter().zip(source.data_i64()?) {
                out[i] = if accumulate {
                    out[i].wrapping_add(v)
                } else {
                    v
                };
            }
            return Self::from_i64(out, self.shape());
        }
        if self.dtype() == DType::Bool {
            let mut out = self.data_bool()?;
            for (&i, v) in map.iter().zip(source.data_bool()?) {
                out[i] = if accumulate { out[i] || v } else { v };
            }
            return Self::from_bool(out, self.shape());
        }
        let mut keep = vec![1.; self.numel()];
        if !accumulate {
            for &i in map {
                keep[i] = 0.;
            }
        }
        // Selection must remove overwritten infinities/NaNs, rather than
        // multiply them by zero and contaminate otherwise finite replacements.
        let kept = if accumulate {
            self.clone()
        } else {
            Self::where_cond(
                &Self::from_bool(keep.iter().map(|&v| v != 0.).collect(), self.shape())?,
                self,
                &Self::full(&self.shape(), 0., self.dtype())?,
            )?
        };
        let raw = if !accumulate && matches!(self.dtype(), DType::F16 | DType::BF16) {
            let mut raw = self.half_bits(self.dtype())?;
            for (&i, v) in map.iter().zip(source.half_bits(self.dtype())?) {
                raw[i] = v;
            }
            Some(raw)
        } else {
            None
        };
        kept.add(&Self::scatter_flat(source, map, &self.shape())?)
            .map(|out| out.with_preserved_half_storage(raw))
    }
    pub fn scatter_reduce(
        &self,
        dim: isize,
        index: &Tensor,
        source: &Tensor,
        reduction: ScatterReduction,
        include_self: bool,
    ) -> Result<Self> {
        let map = scatter_map(self, dim, index, source)?;
        let mut groups = vec![Vec::new(); self.numel()];
        for (j, &i) in map.iter().enumerate() {
            groups[i].push(j);
        }
        if self.dtype() == DType::I64 {
            let base = self.data_i64()?;
            let src = source.data_i64()?;
            let mut out = base.clone();
            for (i, group) in groups.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
                let values = group
                    .iter()
                    .map(|&j| src[j])
                    .chain(include_self.then_some(base[i]));
                out[i] = match reduction {
                    ScatterReduction::Sum => values.fold(0i64, i64::wrapping_add),
                    ScatterReduction::Product => values.fold(1i64, i64::wrapping_mul),
                    ScatterReduction::Mean => values
                        .fold(0i64, i64::wrapping_add)
                        .div_euclid((group.len() + usize::from(include_self)) as i64),
                    ScatterReduction::Amax => values.max().expect("nonempty"),
                    ScatterReduction::Amin => values.min().expect("nonempty"),
                };
            }
            return Self::from_i64(out, self.shape());
        }
        if !self.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "scatter_reduce requires floating or I64 dtype".into(),
            ));
        }
        let base = self.data();
        let src = source.data();
        let mut out = base.clone();
        let mut cb = vec![1.; base.len()];
        let mut cs = vec![0.; src.len()];
        for (i, group) in groups.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
            let values = group
                .iter()
                .map(|&j| src[j])
                .chain(include_self.then_some(base[i]))
                .collect::<Vec<_>>();
            out[i] = match reduction {
                ScatterReduction::Sum => values.iter().sum(),
                ScatterReduction::Product => values.iter().product(),
                ScatterReduction::Mean => mean_values(values.iter().copied(), values.len()),
                ScatterReduction::Amax => values.iter().copied().fold(f64::NEG_INFINITY, |a, b| {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.max(b)
                    }
                }),
                ScatterReduction::Amin => values.iter().copied().fold(f64::INFINITY, |a, b| {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.min(b)
                    }
                }),
            };
            cb[i] = if include_self { 1. } else { 0. };
            if matches!(reduction, ScatterReduction::Amax | ScatterReduction::Amin) {
                // PyTorch includes a matching self value in the tie divisor even
                // with include_self=false; the self gradient is still zero then.
                let ties = group.iter().filter(|&&j| src[j] == out[i]).count()
                    + usize::from(base[i] == out[i]);
                cb[i] = if !include_self {
                    0.
                } else if out[i].is_nan() {
                    f64::NAN
                } else if base[i] == out[i] {
                    1. / ties as f64
                } else {
                    0.
                };
                for &j in group {
                    cs[j] = if out[i].is_nan() {
                        f64::NAN
                    } else if src[j] == out[i] {
                        1. / ties as f64
                    } else {
                        0.
                    };
                }
            } else if reduction == ScatterReduction::Product {
                cb[i] = if include_self {
                    group.iter().map(|&j| src[j]).product()
                } else {
                    0.
                };
                let mut prefix = vec![if include_self { base[i] } else { 1. }];
                for &j in group {
                    prefix.push(prefix.last().unwrap() * src[j]);
                }
                let mut suffix = 1.;
                for (k, &j) in group.iter().enumerate().rev() {
                    cs[j] = prefix[k] * suffix;
                    suffix *= src[j];
                }
                if out[i].is_nan() {
                    cb[i] = if include_self { f64::NAN } else { 0. };
                    for &j in group {
                        cs[j] = f64::NAN;
                    }
                }
            } else {
                let factor = if reduction == ScatterReduction::Mean {
                    1. / values.len() as f64
                } else {
                    1.
                };
                cb[i] *= factor;
                for &j in group {
                    cs[j] = factor;
                }
            }
        }
        let numeric_map = map.clone();
        let numeric_cb = cb.clone();
        let numeric_cs = cs.clone();
        let base_tensor = self.clone();
        let src_tensor = source.clone();
        let base_shape = self.shape();
        let src_shape = source.shape();
        let dtype = self.dtype();
        Self::operation_with_graph(
            out,
            self.shape(),
            vec![self.clone(), source.clone()],
            move |g| {
                Ok(vec![
                    g.iter().zip(&numeric_cb).map(|(g, c)| g * c).collect(),
                    numeric_map
                        .iter()
                        .zip(&numeric_cs)
                        .map(|(&i, c)| g[i] * c)
                        .collect(),
                ])
            },
            move |g| {
                if reduction == ScatterReduction::Product {
                    return product_vjp(&base_tensor, &src_tensor, g, &groups, include_self);
                }
                Ok(vec![
                    g.mul(&Self::new_with_dtype(
                        cb.clone(),
                        base_shape.clone(),
                        dtype,
                    )?)?,
                    g.take_map(map.clone(), src_shape.clone())?
                        .mul(&Self::new_with_dtype(cs.clone(), src_shape.clone(), dtype)?)?,
                ])
            },
        )
    }
}

fn product_vjp(
    base: &Tensor,
    source: &Tensor,
    g: &Tensor,
    groups: &[Vec<usize>],
    include: bool,
) -> Result<Vec<Tensor>> {
    let src = source.flatten()?;
    let b = base.flatten()?;
    let grad = g.flatten()?;
    let one = Tensor::full(&[], 1., base.dtype())?;
    let zero = Tensor::full(&[], 0., base.dtype())?;
    let mut db = Vec::new();
    let mut ds = Vec::new();
    let mut smap = Vec::new();
    let base_values = base.data();
    let src_values = source.data();
    for (i, group) in groups.iter().enumerate() {
        let gi = grad.select(0, i as isize)?;
        if group.is_empty() {
            db.push(gi);
            continue;
        }
        if group
            .iter()
            .map(|&j| src_values[j])
            .chain(include.then_some(base_values[i]))
            .product::<f64>()
            .is_nan()
        {
            db.push(if include {
                gi.scale(f64::NAN)?
            } else {
                zero.clone()
            });
            for &j in group {
                ds.push(gi.scale(f64::NAN)?);
                smap.push(j);
            }
            continue;
        }
        let values = group
            .iter()
            .map(|&j| src.select(0, j as isize))
            .collect::<Result<Vec<_>>>()?;
        let mut prefix = vec![if include {
            b.select(0, i as isize)?
        } else {
            one.clone()
        }];
        for v in &values {
            prefix.push(prefix.last().unwrap().mul(v)?);
        }
        let mut suffix = one.clone();
        for (k, &j) in group.iter().enumerate().rev() {
            ds.push(gi.mul(&prefix[k].mul(&suffix)?)?);
            smap.push(j);
            suffix = suffix.mul(&values[k])?;
        }
        db.push(if include {
            gi.mul(&suffix)?
        } else {
            zero.clone()
        });
    }
    let db = if db.is_empty() {
        base.zeros_like()?
    } else {
        Tensor::stack(&db, 0)?.reshape(&base.shape())?
    };
    let ds = if ds.is_empty() {
        source.zeros_like()?
    } else {
        Tensor::scatter_flat(&Tensor::stack(&ds, 0)?, &smap, &source.shape())?
    };
    Ok(vec![db, ds])
}

fn labels(term: &str) -> Result<(Vec<Option<u8>>, bool)> {
    let bytes = term.as_bytes();
    let mut result = Vec::new();
    let mut ellipsis = false;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            result.push(Some(bytes[i]));
            i += 1;
        } else if bytes[i..].starts_with(b"...") && !ellipsis {
            result.push(None);
            ellipsis = true;
            i += 3;
        } else {
            return Err(Error::InvalidArgument(
                "einsum expects alphabetic labels and at most one ellipsis".into(),
            ));
        }
    }
    Ok((result, ellipsis))
}
pub(super) fn einsum(equation: &str, inputs: &[Tensor]) -> Result<Tensor> {
    if inputs.is_empty() {
        return Err(Error::InvalidArgument("einsum requires inputs".into()));
    }
    let compact = equation
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect::<String>();
    let parts = compact.split("->").collect::<Vec<_>>();
    if parts.len() > 2 {
        return Err(Error::InvalidArgument(
            "multiple einsum output arrows".into(),
        ));
    }
    let terms = parts[0].split(',').collect::<Vec<_>>();
    if terms.len() != inputs.len() {
        return Err(Error::InvalidArgument("einsum input count mismatch".into()));
    }
    let dtype = inputs[0].dtype();
    if dtype == DType::Bool || inputs.iter().any(|t| t.dtype() != dtype) {
        return Err(Error::InvalidArgument(
            "einsum requires uniform numeric dtype".into(),
        ));
    }
    let parsed = terms
        .iter()
        .zip(inputs)
        .map(|(term, t)| {
            let (tokens, ellipsis) = labels(term)?;
            let named = tokens.iter().filter(|v| v.is_some()).count();
            if named > t.ndim() || (!ellipsis && named != t.ndim()) {
                return Err(Error::InvalidShape(
                    "einsum subscripts do not match operand rank".into(),
                ));
            }
            Ok((tokens, t.ndim() - named))
        })
        .collect::<Result<Vec<_>>>()?;
    let max_ell = parsed.iter().map(|(_, n)| *n).max().unwrap_or(0);
    let ell_ids = (0..max_ell).map(|i| 256 + i).collect::<Vec<_>>();
    let mut mappings = Vec::new();
    let mut dimensions = BTreeMap::<usize, usize>::new();
    let mut counts = BTreeMap::<usize, usize>::new();
    for ((tokens, ell), t) in parsed.iter().zip(inputs) {
        let mut mapping = Vec::new();
        for token in tokens {
            if let Some(c) = token {
                mapping.push(*c as usize);
            } else {
                mapping.extend_from_slice(&ell_ids[max_ell - ell..]);
            }
        }
        let mut local = HashMap::new();
        for (&label, &dim) in mapping.iter().zip(&t.shape()) {
            if local.insert(label, dim).is_some_and(|old| old != dim) {
                return Err(Error::InvalidShape(
                    "repeated einsum labels require equal dimensions within an operand".into(),
                ));
            }
            *counts.entry(label).or_default() += 1;
            let old = dimensions.entry(label).or_insert(dim);
            if *old != dim && *old != 1 && dim != 1 {
                return Err(Error::InvalidShape(
                    "einsum label dimensions cannot broadcast".into(),
                ));
            }
            if *old == 1 {
                *old = dim;
            }
        }
        mappings.push(mapping);
    }
    let output = if parts.len() == 2 {
        let (tokens, _) = labels(parts[1])?;
        let mut output = Vec::new();
        for token in tokens {
            if let Some(c) = token {
                output.push(c as usize);
            } else {
                output.extend_from_slice(&ell_ids);
            }
        }
        output
    } else {
        ell_ids
            .iter()
            .copied()
            .chain(
                counts
                    .iter()
                    .filter(|(k, n)| **k < 256 && **n == 1)
                    .map(|(&k, _)| k),
            )
            .collect()
    };
    if output.iter().copied().collect::<HashSet<_>>().len() != output.len()
        || output.iter().any(|l| !dimensions.contains_key(l))
    {
        return Err(Error::InvalidArgument(
            "einsum output contains duplicate or absent labels".into(),
        ));
    }
    let ids = dimensions.keys().copied().collect::<Vec<_>>();
    let sizes = ids.iter().map(|l| dimensions[l]).collect::<Vec<_>>();
    let n = elements(&sizes)?;
    if n > 20_000_000 {
        return Err(Error::InvalidArgument(
            "reference einsum exceeds 20M contraction combinations".into(),
        ));
    }
    let st = strides(&sizes);
    let label_axis = ids
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, i))
        .collect::<HashMap<_, _>>();
    let shape = output.iter().map(|l| dimensions[l]).collect::<Vec<_>>();
    let os = strides(&shape);
    let output_map = (0..n)
        .map(|i| {
            output
                .iter()
                .enumerate()
                .map(|(j, l)| {
                    let a = label_axis[l];
                    (i / st[a] % sizes[a]) * os[j]
                })
                .sum()
        })
        .collect::<Vec<usize>>();
    let mut selected = Vec::new();
    for (t, mapping) in inputs.iter().zip(mappings) {
        let ts = t.shape();
        let its = strides(&ts);
        let map = (0..n)
            .map(|i| {
                mapping
                    .iter()
                    .enumerate()
                    .map(|(j, l)| {
                        let a = label_axis[l];
                        if ts[j] == 1 {
                            0
                        } else {
                            (i / st[a] % sizes[a]) * its[j]
                        }
                    })
                    .sum()
            })
            .collect();
        selected.push(t.take_map(map, vec![n])?);
    }
    let mut product = selected.remove(0);
    for t in selected {
        product = product.mul(&t)?;
    }
    if dtype == DType::I64 {
        let mut out = vec![0i64; elements(&shape)?];
        for (&i, v) in output_map.iter().zip(product.data_i64()?) {
            out[i] = out[i].wrapping_add(v);
        }
        Tensor::from_i64(out, shape)
    } else {
        Tensor::scatter_flat(&product, &output_map, &shape)
    }
}
