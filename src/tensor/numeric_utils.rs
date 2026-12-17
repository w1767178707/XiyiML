//! NaN-aware reductions, triangular masks and categorical encodings.
use super::*;

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

// A fixed linear VJP that keeps the multiplication in the differentiable graph.
// IEEE multiplication is intentional: PyTorch also propagates a nonfinite seed
// through a zero mask, and all-NaN nanmean lanes have NaN coefficients.
fn fixed_factors(input: &Tensor, factors: Vec<f64>) -> Result<Tensor> {
    let backward = factors.clone();
    Tensor::operation_with_dtype(
        input
            .data()
            .iter()
            .zip(&factors)
            .map(|(v, f)| v * f)
            .collect(),
        input.shape(),
        input.dtype(),
        vec![input.clone()],
        move |g| Ok(vec![g.iter().zip(&backward).map(|(v, f)| v * f).collect()]),
    )
    .map(|out| out.with_graph_backward(move |g| Ok(vec![fixed_factors(g, factors.clone())?])))
}

fn reduction_map(
    shape: &[usize],
    dims: &[isize],
    keepdim: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let rank = shape.len();
    let mut axes = if dims.is_empty() {
        (0..rank).collect::<Vec<_>>()
    } else {
        dims.iter()
            .map(|&dim| {
                if rank == 0 && (dim == 0 || dim == -1) {
                    return Ok(0);
                }
                let axis = if dim < 0 { rank as isize + dim } else { dim };
                if axis < 0 || axis as usize >= rank {
                    Err(Error::InvalidShape("reduction axis outside rank".into()))
                } else {
                    Ok(axis as usize)
                }
            })
            .collect::<Result<Vec<_>>>()?
    };
    axes.sort_unstable();
    if axes.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid("reduction dimensions must be unique"));
    }
    if rank == 0 {
        axes.clear();
    }
    let mut reduced = vec![false; rank];
    for a in axes {
        reduced[a] = true;
    }
    let output_shape = shape
        .iter()
        .enumerate()
        .filter_map(|(a, &size)| {
            if reduced[a] {
                keepdim.then_some(1)
            } else {
                Some(size)
            }
        })
        .collect::<Vec<_>>();
    let source_strides = strides(shape);
    let output_strides = strides(&output_shape);
    let map = (0..elements(shape)?)
        .map(|i| {
            let mut j = 0;
            let mut target = 0;
            for a in 0..rank {
                if !reduced[a] {
                    target += i / source_strides[a] % shape[a] * output_strides[j];
                    j += 1;
                } else if keepdim {
                    j += 1;
                }
            }
            target
        })
        .collect();
    Ok((map, output_shape))
}

fn nan_reduce(input: &Tensor, dims: &[isize], keepdim: bool, mean: bool) -> Result<Tensor> {
    let (map, shape) = reduction_map(&input.shape(), dims, keepdim)?;
    let mut sums = vec![0.; elements(&shape)?];
    let mut counts = vec![0usize; sums.len()];
    let values = input.data();
    for (&group, &value) in map.iter().zip(&values) {
        if !value.is_nan() {
            sums[group] += value;
            counts[group] += 1;
        }
    }
    // nanmean divides the dtype-rounded nansum by an integer count. In
    // particular, F16 nansum may overflow even when the mean would be finite.
    if mean {
        sums = Tensor::new_with_dtype(sums, shape.clone(), input.dtype())?.data();
        for (sum, &count) in sums.iter_mut().zip(&counts) {
            *sum /= count as f64;
        }
    }
    let factors = values
        .iter()
        .zip(&map)
        .map(|(value, &group)| {
            let mask = f64::from(!value.is_nan());
            if mean {
                mask / counts[group] as f64
            } else {
                mask
            }
        })
        .collect::<Vec<_>>();
    let graph_map = map.clone();
    let graph_factors = factors.clone();
    let original_shape = input.shape();
    Tensor::operation_with_dtype(sums, shape, input.dtype(), vec![input.clone()], move |g| {
        Ok(vec![
            map.iter().zip(&factors).map(|(&i, f)| g[i] * f).collect(),
        ])
    })
    .map(|out| {
        out.with_graph_backward(move |g| {
            // Gather first; this handles empty dimensions and broadcasts the
            // incoming reduction gradient without dividing by shape lengths.
            let expanded = g.take_map(graph_map.clone(), original_shape.clone())?;
            Ok(vec![fixed_factors(&expanded, graph_factors.clone())?])
        })
    })
}

fn finite_max(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => 65_504.,
        DType::BF16 => f32::from_bits(0x7f7f_0000) as f64,
        DType::F32 => f32::MAX as f64,
        DType::F64 => f64::MAX,
        DType::I64 | DType::Bool => unreachable!("floating dtype checked"),
    }
}

fn triangular(input: &Tensor, offset: isize, upper: bool) -> Result<Tensor> {
    let shape = input.shape();
    if shape.len() < 2 {
        return Err(Error::InvalidShape(
            "triangular masking requires rank >= 2".into(),
        ));
    }
    let rows = shape[shape.len() - 2];
    let cols = shape[shape.len() - 1];
    if input.numel() > 0
        && matches!(input.dtype(), DType::F32 | DType::F64)
        && (!is_grad_enabled() || !input.requires_grad())
        && !crate::amp::is_autocast_enabled()
    {
        let mask = |i: usize| {
            let pivot =
                (i as i128 + offset as i128 + i128::from(!upper)).clamp(0, cols as i128) as usize;
            if upper { 0..pivot } else { pivot..cols }
        };
        fn clear<T: Default + Copy>(
            v: &mut [T],
            rows: usize,
            cols: usize,
            mask: &impl Fn(usize) -> std::ops::Range<usize>,
        ) -> Result<()> {
            for matrix in v.chunks_exact_mut(rows * cols) {
                for (i, row) in matrix.chunks_exact_mut(cols).enumerate() {
                    row[mask(i)].fill(T::default());
                }
            }
            Ok(())
        }
        return input.cpu_map_detached(
            |v| clear(v, rows, cols, &mask),
            |v| clear(v, rows, cols, &mask),
        );
    }
    let mask = (0..input.numel())
        .map(|i| {
            let diagonal = (i % cols) as i128 - ((i / cols) % rows) as i128;
            if upper {
                diagonal >= offset as i128
            } else {
                diagonal <= offset as i128
            }
        })
        .collect();
    // Selection preserves exact integer/half storage and does not turn a
    // masked-out NaN or infinity into NaN as multiplication by zero would.
    Tensor::where_cond(
        &Tensor::from_bool(mask, shape)?,
        input,
        &Tensor::full(&[], 0., input.dtype())?,
    )
}

fn lower_count(rows: i128, cols: i128, offset: i128) -> i128 {
    let start = (-offset).clamp(0, rows);
    let full = (cols - offset - 1).clamp(start, rows);
    let n = full - start;
    n * (start + full - 1 + 2 * (offset + 1)) / 2 + (rows - full) * cols
}

fn triangular_indices(rows: usize, cols: usize, offset: isize, upper: bool) -> Result<Tensor> {
    if rows > i64::MAX as usize || cols > i64::MAX as usize {
        return Err(invalid("triangular dimensions must fit I64 coordinates"));
    }
    let (r, c, k) = (rows as i128, cols as i128, offset as i128);
    let count = if upper {
        r * c - lower_count(r, c, k - 1)
    } else {
        lower_count(r, c, k)
    };
    let count = usize::try_from(count)
        .map_err(|_| Error::InvalidShape("triangular index count overflow".into()))?;
    elements(&[2, count])?;
    let mut row_indices = Vec::with_capacity(count);
    let mut col_indices = Vec::with_capacity(count);
    if count != 0 {
        let first = if upper { 0 } else { (-k).clamp(0, r) };
        let last = if upper { (c - k).clamp(0, r) } else { r };
        for row in first..last {
            let (first_col, last_col) = if upper {
                ((row + k).clamp(0, c), c)
            } else {
                (0, (row + k + 1).clamp(0, c))
            };
            for col in first_col..last_col {
                row_indices.push(row as i64);
                col_indices.push(col as i64);
            }
        }
    }
    debug_assert_eq!(row_indices.len(), count);
    row_indices.extend(col_indices);
    Tensor::from_i64(row_indices, vec![2, count])
}

impl Tensor {
    /// Replace NaN and infinities, defaulting to 0 and the dtype's finite limits.
    /// Integral inputs are copied unchanged. Replacement constants are cast to
    /// the input dtype and may themselves be nonfinite, as in PyTorch.
    pub fn nan_to_num(
        &self,
        nan: Option<f64>,
        posinf: Option<f64>,
        neginf: Option<f64>,
    ) -> Result<Self> {
        let _profile = crate::profiler::record_operation("nan_to_num", &[self]);
        if !self.dtype().is_floating() {
            return Ok(self.copy());
        }
        let maximum = finite_max(self.dtype());
        let factors = self
            .data()
            .iter()
            .map(|v| f64::from(v.is_finite()))
            .collect::<Vec<_>>();
        let data = self
            .data()
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    nan.unwrap_or(0.)
                } else if v == f64::INFINITY {
                    posinf.unwrap_or(maximum)
                } else if v == f64::NEG_INFINITY {
                    neginf.unwrap_or(-maximum)
                } else {
                    v
                }
            })
            .collect();
        let graph_factors = factors.clone();
        Self::operation_with_dtype(
            data,
            self.shape(),
            self.dtype(),
            vec![self.clone()],
            move |g| Ok(vec![g.iter().zip(&factors).map(|(v, f)| v * f).collect()]),
        )
        .map(|out| {
            out.with_graph_backward(move |g| Ok(vec![fixed_factors(g, graph_factors.clone())?]))
        })
    }

    /// Sum with NaNs treated as zero. Empty dims reduce all axes; Bool becomes I64.
    pub fn nansum(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        let _profile = crate::profiler::record_operation("nansum", &[self]);
        if !self.dtype().is_floating() {
            return self.sum_dims(dims, keepdim);
        }
        nan_reduce(self, dims, keepdim, false)
    }

    /// Mean over non-NaN values. Empty and all-NaN groups return NaN, and
    /// all-NaN groups have NaN input gradients, following the CPU reference.
    pub fn nanmean(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        let _profile = crate::profiler::record_operation("nanmean", &[self]);
        if !self.dtype().is_floating() {
            return Err(invalid("nanmean requires floating dtype"));
        }
        nan_reduce(self, dims, keepdim, true)
    }

    /// Keep the lower triangular part of each matrix in the last two axes.
    pub fn tril(&self, offset: isize) -> Result<Self> {
        let _profile = crate::profiler::record_operation("tril", &[self]);
        triangular(self, offset, false)
    }

    /// Keep the upper triangular part of each matrix in the last two axes.
    pub fn triu(&self, offset: isize) -> Result<Self> {
        let _profile = crate::profiler::record_operation("triu", &[self]);
        triangular(self, offset, true)
    }

    /// Row-major lower triangular coordinates as an I64 tensor of shape [2, N].
    pub fn tril_indices(rows: usize, cols: usize, offset: isize) -> Result<Self> {
        triangular_indices(rows, cols, offset, false)
    }

    /// Row-major upper triangular coordinates as an I64 tensor of shape [2, N].
    pub fn triu_indices(rows: usize, cols: usize, offset: isize) -> Result<Self> {
        triangular_indices(rows, cols, offset, true)
    }

    /// Append a class axis and encode I64 labels as I64 one-hot vectors.
    /// `None` infers max(label)+1; empty labels require an explicit class count.
    pub fn one_hot(&self, num_classes: Option<usize>) -> Result<Self> {
        let labels = self.data_i64()?;
        if labels.iter().any(|&v| v < 0) {
            return Err(invalid("one_hot labels must be nonnegative"));
        }
        let classes = match num_classes {
            Some(n) if n > 0 => n,
            Some(_) => return Err(invalid("one_hot class count must be positive")),
            None => labels
                .iter()
                .max()
                .copied()
                .ok_or_else(|| invalid("cannot infer one_hot classes from empty input"))?
                .try_into()
                .ok()
                .and_then(|n: usize| n.checked_add(1))
                .ok_or_else(|| invalid("one_hot class count overflow"))?,
        };
        if labels.iter().any(|&label| label as u128 >= classes as u128) {
            return Err(invalid("one_hot label outside class count"));
        }
        let mut shape = self.shape();
        shape.push(classes);
        let mut data = vec![0; elements(&shape)?];
        for (i, label) in labels.into_iter().enumerate() {
            data[i * classes + label as usize] = 1;
        }
        Self::from_i64(data, shape)
    }
}
