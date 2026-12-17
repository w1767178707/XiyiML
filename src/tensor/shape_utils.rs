//! Shape conveniences composed from strided views and differentiable index maps.
use super::*;

impl Tensor {
    /// Collapse an inclusive range of dimensions, preserving the other axes.
    pub fn flatten_range(&self, start: isize, end: isize) -> Result<Self> {
        let mut shape = self.shape();
        let (a, b) = (axis(start, shape.len())?, axis(end, shape.len())?);
        if a > b {
            return Err(Error::InvalidShape("flatten start exceeds end".into()));
        }
        let width = elements(&shape[a..=b])?;
        shape.splice(a..=b, [width]);
        self.reshape(&shape)
    }
    /// Move several axes simultaneously, preserving the relative order of all others.
    /// Sources and destinations must each be unique; negative axes are accepted.
    /// Like PyTorch, scalar axes 0 and -1 refer to its implicit singleton axis.
    pub fn movedim(&self, source: &[isize], destination: &[isize]) -> Result<Self> {
        if source.len() != destination.len() {
            return Err(Error::InvalidArgument(
                "movedim source/destination lengths differ".into(),
            ));
        }
        let rank = self.ndim().max(1);
        let source = source
            .iter()
            .map(|&d| axis(d, rank))
            .collect::<Result<Vec<_>>>()?;
        let destination = destination
            .iter()
            .map(|&d| axis(d, rank))
            .collect::<Result<Vec<_>>>()?;
        if source.iter().copied().collect::<HashSet<_>>().len() != source.len()
            || destination.iter().copied().collect::<HashSet<_>>().len() != destination.len()
        {
            return Err(Error::InvalidArgument("movedim axes must be unique".into()));
        }
        if self.ndim() == 0 {
            return self.permute(&[]);
        }
        let mut permutation = (0..rank)
            .filter(|d| !source.contains(d))
            .collect::<Vec<_>>();
        let mut moves = destination.into_iter().zip(source).collect::<Vec<_>>();
        moves.sort_unstable_by_key(|&(d, _)| d);
        for (d, s) in moves {
            permutation.insert(d, s);
        }
        self.permute(&permutation)
    }

    /// Split one dimension into a nonempty list of sizes. One size may be -1.
    /// This is a shared-storage view even when the input is noncontiguous.
    pub fn unflatten(&self, dim: isize, sizes: &[isize]) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        if sizes.is_empty() {
            return Err(Error::InvalidShape(
                "unflatten sizes must be nonempty".into(),
            ));
        }
        let mut infer = None;
        let mut known = 1usize;
        let mut sizes = sizes
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                if d == -1 {
                    if infer.replace(i).is_some() {
                        return Err(Error::InvalidShape(
                            "only one inferred dimension allowed".into(),
                        ));
                    }
                    Ok(1)
                } else if d < 0 {
                    Err(Error::InvalidShape("negative unflatten size".into()))
                } else {
                    let d = d as usize;
                    known = known
                        .checked_mul(d)
                        .ok_or_else(|| Error::InvalidShape("unflatten size overflow".into()))?;
                    Ok(d)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let old = self.shape();
        if let Some(i) = infer {
            if known == 0 || !old[a].is_multiple_of(known) {
                return Err(Error::InvalidShape(
                    "ambiguous or indivisible inferred size".into(),
                ));
            }
            sizes[i] = old[a] / known;
        } else if known != old[a] {
            return Err(Error::InvalidShape(
                "unflatten sizes must multiply to the axis size".into(),
            ));
        }
        let mut shape = old[..a].to_vec();
        shape.extend_from_slice(&sizes);
        shape.extend_from_slice(&old[a + 1..]);
        elements(&shape)?;
        let mut layout = self.0.strides[..a].to_vec();
        for stride in strides(&sizes) {
            layout.push(
                stride
                    .checked_mul(self.0.strides[a])
                    .ok_or_else(|| Error::InvalidShape("unflatten stride overflow".into()))?,
            );
        }
        layout.extend_from_slice(&self.0.strides[a + 1..]);
        self.alias_operation(shape, layout, self.0.offset, |g| Ok(vec![g.to_vec()]))
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.reshape(&old)?])))
    }

    /// Return contiguous one-dimensional storage, copying only when required.
    pub fn ravel(&self) -> Result<Self> {
        self.reshape(&[self.numel()])
    }

    /// Rotate by k quarter turns in the ordered plane specified by dims.
    /// Negative k reverses the direction. The output has independent storage.
    pub fn rot90(&self, k: isize, dims: [isize; 2]) -> Result<Self> {
        let a = axis(dims[0], self.ndim())?;
        let b = axis(dims[1], self.ndim())?;
        if a == b {
            return Err(Error::InvalidArgument(
                "rot90 dimensions must differ".into(),
            ));
        }
        match k.rem_euclid(4) {
            0 => Ok(self.copy()),
            1 => self.flip(&[b as isize])?.transpose(a, b),
            2 => self.flip(&[a as isize, b as isize]),
            _ => self.flip(&[a as isize])?.transpose(a, b),
        }
    }

    /// Repeat each element/slice according to nonnegative I64 scalar or vector counts.
    /// A length-one vector broadcasts. None flattens the input first.
    /// Counts are discrete metadata; gradients accumulate into repeated inputs.
    pub fn repeat_interleave(&self, repeats: &Tensor, dim: Option<isize>) -> Result<Self> {
        if repeats.dtype() != DType::I64 || repeats.ndim() > 1 {
            return Err(Error::InvalidArgument(
                "repeat_interleave needs scalar/vector I64 counts".into(),
            ));
        }
        let input = if dim.is_none() {
            self.ravel()?
        } else {
            self.clone()
        };
        let a = axis(dim.unwrap_or(0), input.ndim())?;
        let mut shape = input.shape();
        let n = shape[a];
        let counts = repeats.data_i64()?;
        if counts.len() != 1 && counts.len() != n {
            return Err(Error::InvalidShape(
                "repeat counts must broadcast to the selected axis".into(),
            ));
        }
        let counts = counts
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| Error::InvalidArgument("repeat counts must be nonnegative".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let count_at = |i: usize| counts[if counts.len() == 1 { 0 } else { i }];
        let total = if counts.len() == 1 {
            counts[0].checked_mul(n)
        } else {
            counts.iter().try_fold(0usize, |sum, &v| sum.checked_add(v))
        }
        .ok_or_else(|| Error::InvalidShape("repeat_interleave output size overflow".into()))?;
        shape[a] = total;
        let size = elements(&shape)?;
        if size == 0 {
            return input.take_map(Vec::new(), shape);
        }
        let inner: usize = shape[a + 1..].iter().product();
        let outer: usize = shape[..a].iter().product();
        if input.dtype() == DType::F32 && (!is_grad_enabled() || !input.requires_grad()) {
            return Self::cpu_f32_destination(shape, |dst| {
                input.with_f32_data(|src| {
                    let mut parts = dst.chunks_exact_mut(inner);
                    for (i, segment) in src.chunks_exact(inner).enumerate() {
                        for block in parts.by_ref().take(count_at(i % n)) {
                            block.copy_from_slice(segment);
                        }
                    }
                })
            });
        }
        let mut map = Vec::with_capacity(size);
        for o in 0..outer {
            for i in 0..n {
                for _ in 0..count_at(i) {
                    map.extend((0..inner).map(|j| (o * n + i) * inner + j));
                }
            }
        }
        input.take_map(map, shape)
    }

    /// Split into exactly sections shared-storage views. Earlier pieces receive
    /// one extra element when the axis is indivisible; pieces may be empty.
    pub fn tensor_split(&self, sections: usize, dim: isize) -> Result<Vec<Self>> {
        if sections == 0 {
            return Err(Error::InvalidArgument(
                "tensor_split sections must be positive".into(),
            ));
        }
        elements(&[sections])?;
        let a = axis(dim, self.ndim())?;
        let n = self.0.shape[a];
        let mut start = 0;
        (0..sections)
            .map(|i| {
                let len = n / sections + usize::from(i < n % sections);
                let part = self.narrow(a, start, len);
                start += len;
                part
            })
            .collect()
    }

    /// Split at ordered slice boundaries. Negative indices count from the end;
    /// out-of-range cuts clamp, and decreasing cuts create empty/overlapping pieces.
    pub fn tensor_split_indices(&self, indices: &[isize], dim: isize) -> Result<Vec<Self>> {
        let a = axis(dim, self.ndim())?;
        let n = self.0.shape[a];
        let pieces = indices
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::InvalidShape("split output count overflow".into()))?;
        elements(&[pieces])?;
        let clamp = |i: isize| {
            if i < 0 {
                n.saturating_sub(i.unsigned_abs())
            } else {
                (i as usize).min(n)
            }
        };
        let mut start = 0;
        let mut parts = Vec::with_capacity(pieces);
        for end in indices.iter().copied().map(clamp).chain(std::iter::once(n)) {
            parts.push(self.narrow(a, start, end.saturating_sub(start))?);
            start = end;
        }
        Ok(parts)
    }

    /// Cartesian product of same-dtype 1D tensors, with the final input varying
    /// fastest. A single input returns a one-dimensional tensor, as in PyTorch.
    pub fn cartesian_prod(inputs: &[Tensor]) -> Result<Self> {
        let Some(first) = inputs.first() else {
            return Err(Error::InvalidArgument(
                "cartesian_prod needs at least one input".into(),
            ));
        };
        if inputs
            .iter()
            .any(|t| t.ndim() != 1 || t.dtype() != first.dtype())
        {
            return Err(Error::InvalidArgument(
                "cartesian_prod requires same-dtype 1D tensors".into(),
            ));
        }
        let shape = inputs.iter().map(Self::numel).collect::<Vec<_>>();
        let rows = elements(&shape)?;
        if inputs.len() == 1 {
            return Ok(first.clone());
        }
        elements(&[rows, inputs.len()])?;
        let columns = Self::meshgrid(inputs, false)?
            .iter()
            .map(Self::ravel)
            .collect::<Result<Vec<_>>>()?;
        Self::stack(&columns, 1)
    }

    /// Broadcast inputs to a common shape without changing their individual
    /// dtypes. Outputs are shared-storage views, including zero-stride axes.
    pub fn broadcast_tensors(inputs: &[Tensor]) -> Result<Vec<Self>> {
        let shape = inputs
            .iter()
            .try_fold(Vec::new(), |shape, t| broadcast_shape(&shape, &t.shape()))?;
        inputs.iter().map(|t| t.expand(&shape)).collect()
    }
}
