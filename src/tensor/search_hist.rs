//! Discrete CPU binary searches and one/multi-dimensional histograms.
use super::*;

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

fn real_search_tensor(t: &Tensor) -> Result<()> {
    if t.dtype() == DType::Bool {
        return Err(invalid("searchsorted and bucketize do not support Bool"));
    }
    Ok(())
}

fn histogram_dtype(t: &Tensor) -> Result<()> {
    if !matches!(t.dtype(), DType::F32 | DType::F64) {
        return Err(invalid("CPU histograms require F32 or F64"));
    }
    Ok(())
}

fn rounded(value: f64, dtype: DType) -> f64 {
    if dtype == DType::F32 {
        f64::from(value as f32)
    } else {
        value
    }
}

fn histogram_output(
    data: Vec<f64>,
    shape: Vec<usize>,
    dtype: DType,
    parents: &[Tensor],
) -> Result<Tensor> {
    Tensor::operation_with_dtype(data, shape, dtype, parents.to_vec(), |_| {
        Err(Error::Autograd(
            "histogram backward is not implemented".into(),
        ))
    })
    .map(|out| {
        out.with_graph_backward(|_| {
            Err(Error::Autograd(
                "histogram backward is not implemented".into(),
            ))
        })
    })
}

fn equal_edges(
    values: impl Iterator<Item = f64>,
    bins: usize,
    range: Option<(f64, f64)>,
    dtype: DType,
) -> Result<Vec<f64>> {
    if bins == 0 {
        return Err(invalid("histogram bins must be positive"));
    }
    let length = bins
        .checked_add(1)
        .ok_or_else(|| invalid("histogram edge count overflow"))?;
    elements(&[length])?;
    let (mut lower, mut upper) = if let Some(range) = range {
        range
    } else {
        let mut lower = f64::INFINITY;
        let mut upper = f64::NEG_INFINITY;
        let mut empty = true;
        for value in values {
            if !value.is_finite() {
                return Err(invalid("automatic histogram range must be finite"));
            }
            lower = lower.min(value);
            upper = upper.max(value);
            empty = false;
        }
        if empty { (0.0, 1.0) } else { (lower, upper) }
    };
    if !lower.is_finite() || !upper.is_finite() || lower > upper {
        return Err(invalid("histogram range must be finite and ordered"));
    }
    if lower == upper {
        lower -= 0.5;
        upper += 0.5;
    }
    lower = rounded(lower, dtype);
    upper = rounded(upper, dtype);
    // PyTorch's CPU linspace uses the output opmath dtype for step and
    // arithmetic. F64 intermediates for F32 would move edges by one ULP and
    // assign values exactly on those edges to the wrong bin.
    let step = rounded(
        rounded(upper - lower, dtype) / rounded(bins as f64, dtype),
        dtype,
    );
    let edges = (0..=bins)
        .map(|i| {
            rounded(
                if i < length / 2 {
                    lower + rounded(rounded(i as f64, dtype) * step, dtype)
                } else {
                    upper - rounded(rounded((bins - i) as f64, dtype) * step, dtype)
                },
                dtype,
            )
        })
        .collect::<Vec<_>>();
    validate_edges(&edges)?;
    Ok(edges)
}

fn validate_edges(edges: &[f64]) -> Result<()> {
    if edges.len() < 2
        || edges.iter().any(|v| !v.is_finite())
        || edges.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(invalid(
            "histogram edges must be finite, strictly increasing, and contain at least two values",
        ));
    }
    Ok(())
}

fn bin_index(value: f64, edges: &[f64]) -> Option<usize> {
    if value.is_nan() || value < edges[0] || value > edges[edges.len() - 1] {
        return None;
    }
    // Each bin includes its left edge; the final bin also includes its right edge.
    Some(
        edges
            .partition_point(|&e| e <= value)
            .saturating_sub(1)
            .min(edges.len() - 2),
    )
}

fn histogram_kernel(
    input: &Tensor,
    values: &[f64],
    weight_shape: &[usize],
    edges: &[Vec<f64>],
    weights: Option<&Tensor>,
    density: bool,
    mut parents: Vec<Tensor>,
) -> Result<Tensor> {
    let shape = edges.iter().map(|e| e.len() - 1).collect::<Vec<_>>();
    let dimensions = edges.len();
    let size = elements(&shape)?;
    let stride = strides(&shape);
    let dtype = input.dtype();
    let weights = if let Some(weights) = weights {
        if weights.dtype() != dtype || weights.shape() != weight_shape {
            return Err(invalid(
                "histogram weights must match input dtype and point shape",
            ));
        }
        parents.push(weights.clone());
        Some(weights.data())
    } else {
        None
    };
    let mut counts = vec![0.0; size];
    for (point, coordinates) in values.chunks_exact(dimensions).enumerate() {
        let mut index = 0;
        let mut in_range = true;
        for (d, &coordinate) in coordinates.iter().enumerate() {
            if let Some(bin) = bin_index(coordinate, &edges[d]) {
                index += bin * stride[d];
            } else {
                in_range = false;
                break;
            }
        }
        if in_range {
            let value = weights.as_ref().map_or(1.0, |w| w[point]);
            counts[index] = rounded(counts[index] + value, dtype);
        }
    }
    if density {
        let total = counts.iter().fold(0.0, |sum, &c| rounded(sum + c, dtype));
        for (index, count) in counts.iter_mut().enumerate() {
            *count = rounded(*count / total, dtype);
            for (d, edge) in edges.iter().enumerate() {
                let bin = index / stride[d] % shape[d];
                *count = rounded(*count / rounded(edge[bin + 1] - edge[bin], dtype), dtype);
            }
        }
    }
    histogram_output(counts, shape, dtype, &parents)
}

impl Tensor {
    /// Binary-search insertion positions along the last dimension of `self`.
    ///
    /// A vector sequence accepts values of any shape (including a scalar).
    /// Batched sequences require matching leading dimensions. `right=false`
    /// selects the lower bound; `right=true` selects the upper bound. Results
    /// are I64 and do not record gradients. I64/I64 comparisons are exact;
    /// mixed numeric dtypes follow the framework's promotion rule.
    ///
    /// Optional `sorter` must be an I64 permutation of each sequence row and
    /// order that row. Unlike PyTorch's unchecked undefined-input cases, this
    /// API rejects unordered/NaN sequences and invalid sorters. Query NaNs go
    /// after the sequence; infinities participate in ordinary comparisons.
    pub fn searchsorted(
        &self,
        values: &Tensor,
        right: bool,
        sorter: Option<&Tensor>,
    ) -> Result<Self> {
        let mut inputs = vec![self, values];
        inputs.extend(sorter);
        let _profile = crate::profiler::record_operation("searchsorted", &inputs);
        real_search_tensor(self)?;
        real_search_tensor(values)?;
        if self.ndim() == 0 {
            return Err(invalid(
                "searchsorted sequence must have at least one dimension",
            ));
        }
        let shape = self.shape();
        let n = shape[shape.len() - 1];
        if self.ndim() > 1
            && (values.ndim() != self.ndim()
                || values.shape()[..values.ndim() - 1] != shape[..shape.len() - 1])
        {
            return Err(invalid(
                "searchsorted batched leading dimensions must match",
            ));
        }
        let rows = elements(&shape[..shape.len() - 1])?;
        if let Some(sorter) = sorter
            && (sorter.dtype() != DType::I64 || sorter.shape() != shape)
        {
            return Err(invalid(
                "searchsorted sorter must be I64 and match sequence shape",
            ));
        }
        // Empty rows can have arbitrarily many logical batch entries while
        // occupying no storage. Validate metadata, then avoid scanning them.
        if n == 0 {
            return Self::from_i64(vec![0; values.numel()], values.shape());
        }
        let order = if let Some(sorter) = sorter {
            let order = sorter.data_i64()?;
            for row in 0..rows {
                let mut seen = vec![false; n];
                for &at in &order[row * n..(row + 1) * n] {
                    let at = usize::try_from(at)
                        .ok()
                        .filter(|&at| at < n)
                        .ok_or_else(|| invalid("searchsorted sorter index out of range"))?;
                    if std::mem::replace(&mut seen[at], true) {
                        return Err(invalid("searchsorted sorter row must be a permutation"));
                    }
                }
            }
            Some(order)
        } else {
            None
        };
        let sequence_index =
            |row: usize, i: usize| row * n + order.as_ref().map_or(i, |o| o[row * n + i] as usize);
        let width = values.shape().last().copied().unwrap_or(1);
        let mut output = Vec::with_capacity(values.numel());
        if self.dtype() == DType::I64 && values.dtype() == DType::I64 {
            let sequence = self.data_i64()?;
            let query = values.data_i64()?;
            for row in 0..rows {
                for i in 1..n {
                    if sequence[sequence_index(row, i - 1)] > sequence[sequence_index(row, i)] {
                        return Err(invalid("searchsorted sequence rows must be sorted"));
                    }
                }
            }
            for (i, &value) in query.iter().enumerate() {
                let row = if self.ndim() == 1 { 0 } else { i / width };
                let (mut low, mut high) = (0, n);
                while low < high {
                    let middle = low + (high - low) / 2;
                    let probe = sequence[sequence_index(row, middle)];
                    if probe < value || (right && probe == value) {
                        low = middle + 1;
                    } else {
                        high = middle;
                    }
                }
                output.push(low as i64);
            }
        } else {
            let dtype = self.dtype().promote(values.dtype());
            let (sequence, query) = no_grad(|| -> Result<_> {
                Ok((self.to_dtype(dtype)?.data(), values.to_dtype(dtype)?.data()))
            })?;
            for row in 0..rows {
                for i in 0..n {
                    let value = sequence[sequence_index(row, i)];
                    if value.is_nan() || (i > 0 && sequence[sequence_index(row, i - 1)] > value) {
                        return Err(invalid(
                            "searchsorted sequence rows must be sorted without NaNs",
                        ));
                    }
                }
            }
            for (i, &value) in query.iter().enumerate() {
                let row = if self.ndim() == 1 { 0 } else { i / width };
                let (mut low, mut high) = (0, n);
                while low < high {
                    let middle = low + (high - low) / 2;
                    let probe = sequence[sequence_index(row, middle)];
                    if value.is_nan() || probe < value || (right && probe == value) {
                        low = middle + 1;
                    } else {
                        high = middle;
                    }
                }
                output.push(low as i64);
            }
        }
        Self::from_i64(output, values.shape())
    }

    /// Locate values in strictly increasing 1D boundaries, returning I64 bins.
    /// Boundary and query dtypes may differ, with the same promotion and NaN
    /// behavior as `searchsorted`. Invalid/duplicate boundaries are rejected.
    pub fn bucketize(&self, boundaries: &Tensor, right: bool) -> Result<Self> {
        let _profile = crate::profiler::record_operation("bucketize", &[self, boundaries]);
        real_search_tensor(boundaries)?;
        if boundaries.ndim() != 1 {
            return Err(invalid("bucketize boundaries must be one-dimensional"));
        }
        let ordered = if boundaries.dtype() == DType::I64 {
            boundaries.data_i64()?.windows(2).all(|w| w[0] < w[1])
        } else {
            let data = boundaries.data();
            data.iter().all(|x| !x.is_nan()) && data.windows(2).all(|w| w[0] < w[1])
        };
        if !ordered {
            return Err(invalid(
                "bucketize boundaries must be strictly increasing without NaNs",
            ));
        }
        boundaries.searchsorted(self, right, None)
    }

    /// F32/F64 CPU histogram of flattened input with equal-width bins.
    ///
    /// Without a range, nonfinite input is rejected; empty input uses `[0,1]`.
    /// A constant/equal range expands by +/-0.5. With an explicit finite range,
    /// out-of-range values and NaNs are ignored. Optional weights match the
    /// input shape and dtype. Density divides by included total weight and bin
    /// width, retaining IEEE NaN/Inf for a zero total as in PyTorch. Negative or
    /// nonfinite weights are not silently filtered.
    ///
    /// Histogram and returned edges both reject backward, including paths
    /// from trainable input, weights or edges. Use `no_grad` for diagnostics.
    /// This API validates finite, strictly increasing representable edges.
    pub fn histogram(
        &self,
        bins: usize,
        range: Option<(f64, f64)>,
        weights: Option<&Tensor>,
        density: bool,
    ) -> Result<(Self, Self)> {
        let mut inputs = vec![self];
        inputs.extend(weights);
        let _profile = crate::profiler::record_operation("histogram", &inputs);
        histogram_dtype(self)?;
        let data = self.data();
        let edges = equal_edges(data.iter().copied(), bins, range, self.dtype())?;
        self.histogram_edges_impl(&data, &edges, weights, density, Vec::new())
    }

    /// Histogram with explicit F32/F64 bin edges of the input dtype. Edges
    /// must be finite and strictly increasing. The last edge is included.
    pub fn histogram_edges(
        &self,
        edges: &Tensor,
        weights: Option<&Tensor>,
        density: bool,
    ) -> Result<(Self, Self)> {
        let mut inputs = vec![self, edges];
        inputs.extend(weights);
        let _profile = crate::profiler::record_operation("histogram", &inputs);
        histogram_dtype(self)?;
        if edges.dtype() != self.dtype() || edges.ndim() != 1 {
            return Err(invalid("histogram edges must be 1D and match input dtype"));
        }
        let edge_data = edges.data();
        validate_edges(&edge_data)?;
        self.histogram_edges_impl(
            &self.data(),
            &edge_data,
            weights,
            density,
            vec![edges.clone()],
        )
    }

    fn histogram_edges_impl(
        &self,
        data: &[f64],
        edges: &[f64],
        weights: Option<&Tensor>,
        density: bool,
        mut parents: Vec<Tensor>,
    ) -> Result<(Self, Self)> {
        parents.push(self.clone());
        let histogram = histogram_kernel(
            self,
            data,
            &self.shape(),
            &[edges.to_vec()],
            weights,
            density,
            parents.clone(),
        )?;
        if let Some(weights) = weights {
            parents.push(weights.clone());
        }
        let edges = histogram_output(edges.to_vec(), vec![edges.len()], self.dtype(), &parents)?;
        Ok((histogram, edges))
    }

    /// Multi-dimensional F32/F64 histogram. The final input axis contains
    /// coordinates; all leading axes enumerate points. One bin count and an
    /// optional range are supplied per coordinate. Weights have the leading
    /// input shape. Density integrates to one using each cell's volume.
    /// Requires rank >=2 and a positive coordinate dimension; unlike PyTorch's
    /// degenerate zero-coordinate case this returns an explicit error.
    pub fn histogramdd(
        &self,
        bins: &[usize],
        range: Option<&[(f64, f64)]>,
        weights: Option<&Tensor>,
        density: bool,
    ) -> Result<(Self, Vec<Self>)> {
        let mut inputs = vec![self];
        inputs.extend(weights);
        let _profile = crate::profiler::record_operation("histogramdd", &inputs);
        histogram_dtype(self)?;
        let dimensions = self.histogram_dimensions()?;
        if bins.len() != dimensions || range.is_some_and(|r| r.len() != dimensions) {
            return Err(invalid(
                "histogramdd bins/range length must match coordinate dimension",
            ));
        }
        elements(bins)?;
        let data = self.data();
        let edges = bins
            .iter()
            .enumerate()
            .map(|(d, &bins)| {
                equal_edges(
                    data.iter().skip(d).step_by(dimensions).copied(),
                    bins,
                    range.map(|r| r[d]),
                    self.dtype(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        self.histogramdd_impl(&data, &edges, weights, density, Vec::new())
    }

    /// Multi-dimensional histogram with one explicit edge vector per coordinate.
    /// Shares `histogramdd`'s shape/dtype/backward rules and `histogram_edges`'s
    /// finite strictly increasing edge validation.
    pub fn histogramdd_edges(
        &self,
        edges: &[Tensor],
        weights: Option<&Tensor>,
        density: bool,
    ) -> Result<(Self, Vec<Self>)> {
        let mut inputs = vec![self];
        inputs.extend(edges);
        inputs.extend(weights);
        let _profile = crate::profiler::record_operation("histogramdd", &inputs);
        histogram_dtype(self)?;
        let dimensions = self.histogram_dimensions()?;
        if edges.len() != dimensions {
            return Err(invalid(
                "histogramdd edge count must match coordinate dimension",
            ));
        }
        let edges_data = edges
            .iter()
            .map(|edge| {
                if edge.dtype() != self.dtype() || edge.ndim() != 1 {
                    return Err(invalid(
                        "histogramdd edges must be 1D and match input dtype",
                    ));
                }
                let data = edge.data();
                validate_edges(&data)?;
                Ok(data)
            })
            .collect::<Result<Vec<_>>>()?;
        self.histogramdd_impl(&self.data(), &edges_data, weights, density, edges.to_vec())
    }

    fn histogram_dimensions(&self) -> Result<usize> {
        if self.ndim() < 2 || self.shape().last() == Some(&0) {
            return Err(invalid(
                "histogramdd requires rank >=2 with a positive last dimension",
            ));
        }
        Ok(self.shape()[self.ndim() - 1])
    }

    fn histogramdd_impl(
        &self,
        data: &[f64],
        edges: &[Vec<f64>],
        weights: Option<&Tensor>,
        density: bool,
        mut parents: Vec<Tensor>,
    ) -> Result<(Self, Vec<Self>)> {
        parents.push(self.clone());
        let shape = self.shape();
        let hist = histogram_kernel(
            self,
            data,
            &shape[..shape.len() - 1],
            edges,
            weights,
            density,
            parents.clone(),
        )?;
        if let Some(weights) = weights {
            parents.push(weights.clone());
        }
        let edge_tensors = edges
            .iter()
            .map(|edge| histogram_output(edge.clone(), vec![edge.len()], self.dtype(), &parents))
            .collect::<Result<Vec<_>>>()?;
        Ok((hist, edge_tensors))
    }
}
