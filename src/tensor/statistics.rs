//! CPU statistics, stable selections and differentiable cumulative operations.
use super::*;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantileInterpolation {
    Linear,
    Lower,
    Higher,
    Midpoint,
    Nearest,
}
#[derive(Clone, Debug)]
pub struct UniqueResult {
    pub values: Tensor,
    pub inverse: Tensor,
    pub counts: Tensor,
}
fn axis(dim: isize, rank: usize) -> Result<usize> {
    if rank == 0 && (dim == 0 || dim == -1) {
        return Ok(0);
    }
    let d = if dim < 0 { rank as isize + dim } else { dim };
    if d < 0 || d as usize >= rank {
        return Err(Error::InvalidShape("statistics axis outside rank".into()));
    }
    Ok(d as usize)
}
fn axes(dims: &[isize], rank: usize) -> Result<Vec<usize>> {
    if dims.is_empty() {
        return Ok((0..rank).collect());
    }
    let mut result = dims
        .iter()
        .map(|&d| axis(d, rank))
        .collect::<Result<Vec<_>>>()?;
    result.sort_unstable();
    if result.windows(2).any(|v| v[0] == v[1]) {
        return Err(Error::InvalidArgument(
            "reduction dimensions must be unique".into(),
        ));
    }
    if rank == 0 {
        result.clear();
    }
    Ok(result)
}
fn floating(input: &Tensor) -> Result<()> {
    if !input.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "statistics operation requires floating dtype".into(),
        ));
    }
    Ok(())
}
fn safe_sqrt(input: &Tensor) -> Result<Tensor> {
    let data = input.data();
    let values: Vec<_> = data.iter().map(|x| x.sqrt()).collect();
    let coefficients: Vec<_> = values
        .iter()
        .map(|&v| if v == 0.0 { 0.0 } else { 0.5 / v })
        .collect();
    let zero = Tensor::new_with_dtype(
        values.iter().map(|&v| f64::from(v == 0.0)).collect(),
        input.shape(),
        input.dtype(),
    )?;
    let keep = zero.neg()?.add_scalar(1.0)?;
    let x = input.clone();
    Tensor::operation_with_dtype(
        values,
        input.shape(),
        input.dtype(),
        vec![input.clone()],
        move |g| {
            Ok(vec![
                g.iter().zip(&coefficients).map(|(g, c)| g * c).collect(),
            ])
        },
    )
    .map(|out| {
        out.with_graph_backward(move |g| {
            Ok(vec![
                g.div(&safe_sqrt(&x)?.add(&zero)?)?.scale(0.5)?.mul(&keep)?,
            ])
        })
    })
}
// In inference only the values escape. Stream contiguous lanes without an
// index tensor, keeping the first signed zero and the first NaN on ties.
fn extreme_values<const MAX: bool, T: Copy + PartialOrd>(
    values: &[T],
    dim: usize,
    inner: usize,
    nan: impl Fn(T) -> bool,
) -> Vec<T> {
    let mut out = Vec::with_capacity(values.len() / dim);
    for block in values.chunks_exact(dim * inner) {
        let first = out.len();
        out.extend_from_slice(&block[..inner]);
        let lane = &mut out[first..];
        for row in block[inner..].chunks_exact(inner) {
            for (best, &x) in lane.iter_mut().zip(row) {
                let better = if MAX { x > *best } else { x < *best };
                if better | (nan(x) & !nan(*best)) {
                    *best = x;
                }
            }
        }
    }
    out
}

fn lane_shape(shape: &[usize], a: usize, keepdim: bool) -> Vec<usize> {
    let mut result = shape.to_vec();
    if keepdim {
        result[a] = 1;
    } else {
        result.remove(a);
    }
    result
}
fn lane_indices(shape: &[usize], a: usize) -> Result<Vec<Vec<usize>>> {
    let out = lane_shape(shape, a, false);
    let count = elements(&out)?;
    if count == 0 {
        return Ok(vec![]);
    }
    let inner: usize = shape[a + 1..].iter().product();
    Ok((0..count)
        .map(|i| {
            (0..shape[a])
                .map(|k| ((i / inner) * shape[a] + k) * inner + i % inner)
                .collect()
        })
        .collect())
}
fn compare_values(input: &Tensor) -> Box<dyn Fn(usize, usize) -> Ordering> {
    if input.dtype() == DType::I64 {
        let values = input.data_i64().expect("I64 tensor");
        Box::new(move |a, b| values[a].cmp(&values[b]))
    } else {
        let values = input.data();
        Box::new(move |a, b| super::selection::float_order(&values[a], &values[b]))
    }
}
fn group_map(shape: &[usize], dims: &[usize], keepdim: bool) -> Result<(Vec<usize>, Vec<usize>)> {
    let output = shape
        .iter()
        .enumerate()
        .filter_map(|(a, &n)| {
            if dims.contains(&a) {
                keepdim.then_some(1)
            } else {
                Some(n)
            }
        })
        .collect::<Vec<_>>();
    elements(&output)?;
    let st = strides(shape);
    let os = strides(&output);
    let map = (0..elements(shape)?)
        .map(|i| {
            let mut out = 0;
            let mut k = 0;
            for a in 0..shape.len() {
                if dims.contains(&a) {
                    if keepdim {
                        k += 1;
                    }
                } else {
                    out += (i / st[a] % shape[a]) * os[k];
                    k += 1;
                }
            }
            out
        })
        .collect();
    Ok((map, output))
}

impl Tensor {
    pub fn aminmax(&self, dim: Option<isize>, keepdim: bool) -> Result<(Self, Self)> {
        if let Some(dim) = dim {
            return Ok((self.amin(dim, keepdim)?, self.amax(dim, keepdim)?));
        }
        let input = self.flatten()?;
        let low = input.amin(0, false)?;
        let high = input.amax(0, false)?;
        if keepdim {
            let shape = vec![1; self.ndim()];
            Ok((low.reshape(&shape)?, high.reshape(&shape)?))
        } else {
            Ok((low, high))
        }
    }
    pub fn cummax(&self, dim: isize) -> Result<(Self, Self)> {
        self.cumulative_selection(dim, true)
    }
    pub fn cummin(&self, dim: isize) -> Result<(Self, Self)> {
        self.cumulative_selection(dim, false)
    }
    fn cumulative_selection(&self, dim: isize, maximum: bool) -> Result<(Self, Self)> {
        let a = axis(dim, self.ndim())?;
        if self.ndim() == 0 {
            return Ok((self.copy(), Self::from_i64(vec![0], vec![])?));
        }
        if self.numel() == 0 {
            return Ok((self.copy(), Self::from_i64(vec![], self.shape())?));
        }
        let shape = self.shape();
        let inner: usize = shape[a + 1..].iter().product();
        let values = self.data();
        let ints = if self.dtype() == DType::I64 {
            Some(self.data_i64()?)
        } else {
            None
        };
        let mut map = vec![0; self.numel()];
        let mut indices = vec![0; self.numel()];
        for lane in lane_indices(&shape, a)? {
            let mut best = lane[0];
            for &at in &lane {
                let select = ints.as_ref().map_or(
                    if maximum {
                        values[at] >= values[best]
                    } else {
                        values[at] <= values[best]
                    },
                    |v| {
                        if maximum {
                            v[at] >= v[best]
                        } else {
                            v[at] <= v[best]
                        }
                    },
                );
                if select || values[at].is_nan() {
                    best = at;
                }
                map[at] = best;
                indices[at] = ((best / inner) % shape[a]) as i64;
            }
        }
        Ok((
            self.take_map(map, shape.clone())?,
            Self::from_i64(indices, shape)?,
        ))
    }
    /// Empty dims reduce every axis. Duplicate axes are rejected.
    pub fn sum_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        if self.dtype() == DType::Bool {
            return self.to_dtype(DType::I64)?.sum_dims(dims, keepdim);
        }
        if self.numel() == 0 {
            let dims = axes(dims, self.ndim())?;
            let (_, shape) = group_map(&self.shape(), &dims, keepdim)?;
            let input = if self.dtype() == DType::Bool {
                self.to_dtype(DType::I64)?
            } else {
                self.clone()
            };
            return Self::scatter_flat(&input, &[], &shape);
        }
        let mut out = self.clone();
        for a in axes(dims, self.ndim())?.into_iter().rev() {
            out = out.sum_axis(a, keepdim)?;
        }
        Ok(out)
    }
    pub fn mean_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        if self.numel() == 0 {
            floating(self)?;
            axes(dims, self.ndim())?;
            return self.sum_dims(dims, keepdim)?.scale(f64::INFINITY);
        }
        floating(self)?;
        let mut out = self.clone();
        for a in axes(dims, self.ndim())?.into_iter().rev() {
            out = out.mean_axis(a, keepdim)?;
        }
        Ok(out)
    }
    pub fn var_mean(
        &self,
        dims: &[isize],
        correction: usize,
        keepdim: bool,
    ) -> Result<(Self, Self)> {
        floating(self)?;
        let ax = axes(dims, self.ndim())?;
        let n = ax.iter().try_fold(1usize, |n, &a| {
            n.checked_mul(self.shape()[a])
                .ok_or_else(|| Error::InvalidShape("variance sample count overflow".into()))
        })?;
        let mean = self.mean_dims(dims, true)?;
        let centered = self.sub(&mean)?;
        let variance = centered
            .square()?
            .sum_dims(dims, keepdim)?
            .scale(1.0 / n.saturating_sub(correction) as f64)?;
        let mean = if keepdim {
            mean
        } else {
            let mut out = mean;
            for &a in ax.iter().rev() {
                out = out.squeeze(Some(a as isize))?;
            }
            out
        };
        Ok((variance, mean))
    }
    pub fn var_dims(&self, dims: &[isize], correction: usize, keepdim: bool) -> Result<Self> {
        Ok(self.var_mean(dims, correction, keepdim)?.0)
    }
    pub fn std_mean(
        &self,
        dims: &[isize],
        correction: usize,
        keepdim: bool,
    ) -> Result<(Self, Self)> {
        let (v, m) = self.var_mean(dims, correction, keepdim)?;
        Ok((safe_sqrt(&v)?, m))
    }
    pub fn std_dims(&self, dims: &[isize], correction: usize, keepdim: bool) -> Result<Self> {
        Ok(self.std_mean(dims, correction, keepdim)?.0)
    }
    fn detached_scan(&self) -> bool {
        matches!(self.dtype(), DType::F32 | DType::F64)
            && (!is_grad_enabled() || !self.requires_grad())
            && !crate::amp::is_autocast_enabled()
    }

    // Round every intermediate as in the two-element tensor reduction.
    fn scan_pairs(&self, axis: usize, log_sum: bool) -> Result<Self> {
        let shape = self.shape_ref();
        let inner = shape[axis + 1..].iter().product::<usize>();
        let block = shape[axis] * inner;
        macro_rules! kernel {
            ($ty:ty) => {
                |values: &mut [$ty]| {
                    for rows in values.chunks_exact_mut(block) {
                        for i in (inner..block).step_by(inner) {
                            let (before, rest) = rows.split_at_mut(i);
                            let pairs = rest[..inner].iter_mut().zip(&before[i - inner..]);
                            if log_sum {
                                for (value, &last) in pairs {
                                    let max = last.max(*value);
                                    let shift = if max.is_finite() { max } else { 0. };
                                    let left = f64::from(last - shift).exp() as $ty;
                                    let right = f64::from(*value - shift).exp() as $ty;
                                    *value = f64::from(left + right).ln() as $ty + shift;
                                }
                            } else {
                                for (value, &last) in pairs {
                                    *value *= last;
                                }
                            }
                        }
                    }
                    Ok(())
                }
            };
        }
        self.cpu_map_detached(kernel!(f32), kernel!(f64))
    }
    pub fn cumprod(&self, dim: isize) -> Result<Self> {
        if self.dtype() == DType::Bool {
            return self.to_dtype(DType::I64)?.cumprod(dim);
        }
        let a = axis(dim, self.ndim())?;
        if self.ndim() == 0 || self.numel() == 0 {
            return Ok(self.copy());
        }
        if self.detached_scan() {
            return self.scan_pairs(a, false);
        }
        let mut values = Vec::with_capacity(self.shape()[a]);
        let mut value = self.select(a as isize, 0)?;
        values.push(value.clone());
        for k in 1..self.shape()[a] {
            value = value.mul(&self.select(a as isize, k as isize)?)?;
            values.push(value.clone());
        }
        Self::stack(&values, a)
    }
    pub fn logcumsumexp(&self, dim: isize) -> Result<Self> {
        floating(self)?;
        let a = axis(dim, self.ndim())?;
        if self.ndim() == 0 || self.numel() == 0 {
            return Ok(self.copy());
        }
        if self.detached_scan() {
            return self.scan_pairs(a, true);
        }
        let mut values = Vec::with_capacity(self.shape()[a]);
        let mut value = self.select(a as isize, 0)?;
        values.push(value.clone());
        for k in 1..self.shape()[a] {
            value = Self::stack(&[value, self.select(a as isize, k as isize)?], 0)?
                .logsumexp(0, false)?;
            values.push(value.clone());
        }
        Self::stack(&values, a)
    }
    /// Stable sort; NaNs sort last ascending and first descending.
    pub fn sort(&self, dim: isize, descending: bool) -> Result<(Self, Self)> {
        let a = axis(dim, self.ndim())?;
        if self.ndim() == 0 {
            return Ok((self.copy(), Self::from_i64(vec![0], vec![])?));
        }
        let shape = self.shape();
        let compare = compare_values(self);
        let mut map = vec![0; self.numel()];
        let mut indices = vec![0i64; self.numel()];
        for mut lane in lane_indices(&shape, a)? {
            let original = lane.clone();
            lane.sort_by(|&x, &y| {
                let c = compare(x, y);
                if descending { c.reverse() } else { c }
            });
            let inner = if lane.is_empty() {
                1
            } else {
                shape[a + 1..].iter().product()
            };
            for (&at, &source) in original.iter().zip(&lane) {
                map[at] = source;
                indices[at] = ((source / inner) % shape[a]) as i64;
            }
        }
        Ok((
            self.take_map(map, shape.clone())?,
            Self::from_i64(indices, shape)?,
        ))
    }
    pub fn argsort(&self, dim: isize, descending: bool) -> Result<Self> {
        Ok(self.sort(dim, descending)?.1)
    }
    /// Select the first maximum, including its gradient when several values tie.
    pub fn max_first(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.first_extreme::<true>(dim, keepdim)
    }
    pub fn min_first(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.first_extreme::<false>(dim, keepdim)
    }
    fn first_extreme<const MAX: bool>(&self, dim: isize, keep: bool) -> Result<Self> {
        if self.ndim() > 0 && self.numel() > 0 && self.detached_scan() {
            let a = axis(dim, self.ndim())?;
            let shape = self.shape_ref();
            let inner = shape[a + 1..].iter().product();
            if inner > 1 {
                let output = lane_shape(shape, a, keep);
                if self.dtype() == DType::F32 {
                    let data = self.with_f32_data(|x| {
                        extreme_values::<MAX, _>(x, shape[a], inner, f32::is_nan)
                    });
                    return Self::from_f32_values(data, output);
                }
                let data = self
                    .with_f64_data(|x| extreme_values::<MAX, _>(x, shape[a], inner, f64::is_nan));
                return Self::new(data, output);
            }
        }
        let indices = self.extreme_dim::<MAX>(dim, true)?;
        if self.ndim() == 0 {
            return Ok(self.copy());
        }
        let result = self.gather(dim, &indices)?;
        if keep {
            Ok(result)
        } else {
            result.squeeze(Some(dim))
        }
    }
    /// Return first-maximum class indices in an I64 tensor, with optional axis retention.
    pub fn argmax_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.extreme_dim::<true>(dim, keepdim)
    }
    pub fn argmin(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.extreme_dim::<false>(dim, keepdim)
    }
    fn extreme_dim<const MAX: bool>(&self, dim: isize, keepdim: bool) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        if self.ndim() == 0 {
            return Self::from_i64(vec![0], vec![]);
        }
        let indices = self
            .extreme_indices::<MAX>(a)?
            .into_iter()
            .map(|i| i as i64)
            .collect();
        Self::from_i64(indices, lane_shape(&self.shape(), a, keepdim))
    }
    pub fn median_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        self.median_selection(dim, keepdim, false)
    }
    pub fn nanmedian_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        self.median_selection(dim, keepdim, true)
    }
    fn median_selection(
        &self,
        dim: isize,
        keepdim: bool,
        ignore_nan: bool,
    ) -> Result<(Self, Self)> {
        let a = axis(dim, self.ndim())?;
        if self.ndim() == 0 {
            return Ok((self.copy(), Self::from_i64(vec![0], vec![])?));
        }
        if self.shape()[a] == 0 {
            return Err(Error::InvalidShape(
                "median dimension must be nonempty".into(),
            ));
        }
        let compare = compare_values(self);
        let values = self.data();
        let inner: usize = if self.numel() == 0 {
            1
        } else {
            self.shape()[a + 1..].iter().product()
        };
        let mut map = Vec::new();
        let mut indices = Vec::new();
        for mut lane in lane_indices(&self.shape(), a)? {
            let nan = lane.iter().find(|&&i| values[i].is_nan()).copied();
            if ignore_nan {
                lane.retain(|&i| !values[i].is_nan());
            }
            lane.sort_by(|&a, &b| compare(a, b));
            let selected = if let Some(nan) = nan.filter(|_| !ignore_nan) {
                nan
            } else if lane.is_empty() {
                nan.expect("all NaN lane")
            } else {
                lane[(lane.len() - 1) / 2]
            };
            map.push(selected);
            indices.push(((selected / inner) % self.shape()[a]) as i64);
        }
        let shape = lane_shape(&self.shape(), a, keepdim);
        Ok((
            self.take_map(map, shape.clone())?,
            Self::from_i64(indices, shape)?,
        ))
    }
    pub fn median(&self) -> Result<Self> {
        self.global_median(false)
    }
    pub fn nanmedian(&self) -> Result<Self> {
        self.global_median(true)
    }
    fn global_median(&self, ignore_nan: bool) -> Result<Self> {
        if !self.dtype().is_floating() {
            if self.numel() == 0 && self.dtype() == DType::I64 {
                return Self::from_i64(vec![i64::MIN], vec![]);
            }
            return Ok(self.flatten()?.median_selection(0, false, ignore_nan)?.0);
        }
        if self.numel() == 0 {
            return Self::operation_with_graph(
                vec![f64::NAN],
                vec![],
                vec![self.clone()],
                move |_| Ok(vec![vec![]]),
                {
                    let shape = self.shape();
                    let dtype = self.dtype();
                    move |_| Ok(vec![Self::full(&shape, 0., dtype)?])
                },
            );
        }
        let selected = self
            .flatten()?
            .median_selection(0, false, ignore_nan)?
            .0
            .item()?;
        let values = self.data();
        let count = values
            .iter()
            .filter(|&&v| v == selected || v.is_nan() && selected.is_nan())
            .count();
        let weights: Vec<_> = values
            .iter()
            .map(|&v| {
                if v == selected || v.is_nan() && selected.is_nan() {
                    1.0 / count as f64
                } else {
                    0.0
                }
            })
            .collect();
        let mask = Self::new_with_dtype(weights.clone(), self.shape(), self.dtype())?;
        Self::operation_with_dtype(
            vec![selected],
            vec![],
            self.dtype(),
            vec![self.clone()],
            move |g| Ok(vec![weights.iter().map(|v| g[0] * v).collect()]),
        )
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&mask)?])))
    }
    pub fn quantile(
        &self,
        q: f64,
        dim: Option<isize>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
    ) -> Result<Self> {
        self.quantiles(&[q], dim, keepdim, interpolation, false)?
            .select(0, 0)
    }
    pub fn nanquantile(
        &self,
        q: f64,
        dim: Option<isize>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
    ) -> Result<Self> {
        self.quantiles(&[q], dim, keepdim, interpolation, true)?
            .select(0, 0)
    }
    /// Fixed q values; output prepends a q axis. q is not a trainable tensor.
    pub fn quantiles(
        &self,
        qs: &[f64],
        dim: Option<isize>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
        ignore_nan: bool,
    ) -> Result<Self> {
        floating(self)?;
        if self.numel() > 16_777_216 {
            return Err(Error::InvalidArgument(
                "quantile input exceeds 2^24 elements".into(),
            ));
        }
        if qs
            .iter()
            .any(|q| !q.is_finite() || !(0.0..=1.0).contains(q))
        {
            return Err(Error::InvalidArgument(
                "quantiles must be finite in [0,1]".into(),
            ));
        }
        if self.ndim() == 0 {
            if let Some(d) = dim {
                axis(d, 0)?;
            }
            return self.unsqueeze(0)?.expand(&[qs.len()]);
        }
        let input = if dim.is_none() {
            self.flatten()?
        } else {
            self.clone()
        };
        let a = axis(dim.unwrap_or(0), input.ndim())?;
        if input.ndim() == 0 {
            return self
                .reshape(&[1])?
                .quantiles(qs, Some(0), keepdim, interpolation, ignore_nan);
        }
        if input.shape()[a] == 0 {
            return Err(Error::InvalidShape("quantile axis must be nonempty".into()));
        }
        let lanes = lane_indices(&input.shape(), a)?;
        let compare = compare_values(&input);
        let values = input.data();
        let mut low = Vec::new();
        let mut high = Vec::new();
        let mut mix = Vec::new();
        for &q in qs {
            for lane in &lanes {
                let mut lane = lane.clone();
                let nan = if ignore_nan {
                    lane.iter().find(|&&i| values[i].is_nan()).copied()
                } else {
                    lane.iter().rev().find(|&&i| values[i].is_nan()).copied()
                };
                if ignore_nan {
                    lane.retain(|&i| !values[i].is_nan());
                }
                lane.sort_by(|&a, &b| compare(a, b));
                if (!ignore_nan && nan.is_some()) || lane.is_empty() {
                    let n = nan.expect("NaN selection");
                    low.push(n);
                    high.push(n);
                    mix.push(0.0);
                    continue;
                }
                let rank = if self.dtype() == DType::F32 {
                    f64::from(q as f32 * (lane.len() - 1) as f32)
                } else {
                    q * (lane.len() - 1) as f64
                };
                let (lo, hi, w) = match interpolation {
                    QuantileInterpolation::Linear => {
                        (rank.floor() as usize, rank.ceil() as usize, rank.fract())
                    }
                    QuantileInterpolation::Lower => {
                        (rank.floor() as usize, rank.floor() as usize, 0.0)
                    }
                    QuantileInterpolation::Higher => {
                        (rank.ceil() as usize, rank.ceil() as usize, 0.0)
                    }
                    QuantileInterpolation::Nearest => (
                        rank.round_ties_even() as usize,
                        rank.round_ties_even() as usize,
                        0.0,
                    ),
                    QuantileInterpolation::Midpoint => {
                        (rank.floor() as usize, rank.ceil() as usize, 0.5)
                    }
                };
                low.push(lane[lo]);
                high.push(lane[hi]);
                mix.push(w);
            }
        }
        let mut outshape = vec![qs.len()];
        if dim.is_none() {
            if keepdim {
                outshape.extend(vec![1; self.ndim()]);
            }
        } else {
            outshape.extend(lane_shape(&input.shape(), a, keepdim));
        }
        let low = input.take_map(low, outshape.clone())?;
        if matches!(
            interpolation,
            QuantileInterpolation::Lower
                | QuantileInterpolation::Higher
                | QuantileInterpolation::Nearest
        ) {
            return Ok(low);
        }
        let lower_branch =
            Self::from_bool(mix.iter().map(|&w| w < 0.5).collect(), outshape.clone())?;
        let weight = Self::new_with_dtype(mix, outshape.clone(), self.dtype())?;
        let high = input.take_map(high, outshape)?;
        let delta = high.sub(&low)?;
        Self::where_cond(
            &lower_branch,
            &low.add(&delta.mul(&weight)?)?,
            &high.sub(&delta.mul(&weight.neg()?.add_scalar(1.0)?)?)?,
        )
    }
    pub fn count_nonzero(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        let dims = axes(dims, self.ndim())?;
        let (map, shape) = group_map(&self.shape(), &dims, keepdim)?;
        let mut counts = vec![0i64; elements(&shape)?];
        for (i, x) in self.data().into_iter().enumerate() {
            if x != 0.0 {
                counts[map[i]] += 1;
            }
        }
        Self::from_i64(counts, shape)
    }
    pub fn all(&self) -> Result<Self> {
        self.all_dims(&[], false)
    }
    pub fn any(&self) -> Result<Self> {
        self.any_dims(&[], false)
    }
    pub fn all_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        self.logical_reduce(dims, keepdim, true)
    }
    pub fn any_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        self.logical_reduce(dims, keepdim, false)
    }
    fn logical_reduce(&self, dims: &[isize], keepdim: bool, every: bool) -> Result<Self> {
        let dims = axes(dims, self.ndim())?;
        let (map, shape) = group_map(&self.shape(), &dims, keepdim)?;
        let mut out = vec![every; elements(&shape)?];
        for (i, x) in self.data().into_iter().enumerate() {
            if every {
                out[map[i]] &= x != 0.0;
            } else {
                out[map[i]] |= x != 0.0;
            }
        }
        Self::from_bool(out, shape)
    }
    /// CPU unique sorts values even when sorted=false in PyTorch. No derivative
    /// of the data-dependent grouping is supplied; backward reports an error.
    pub fn unique(&self) -> Result<UniqueResult> {
        self.unique_impl(false)
    }
    pub fn unique_consecutive(&self) -> Result<UniqueResult> {
        self.unique_impl(true)
    }
    fn unique_impl(&self, consecutive: bool) -> Result<UniqueResult> {
        let mut order = (0..self.numel()).collect::<Vec<_>>();
        let compare = compare_values(self);
        if !consecutive {
            order.sort_by(|&a, &b| compare(a, b));
        }
        let data = self.data();
        let integer = if self.dtype() == DType::I64 {
            Some(self.data_i64()?)
        } else {
            None
        };
        let equal = |a: usize, b: usize| {
            integer
                .as_ref()
                .map_or(data[a] == data[b], |v| v[a] == v[b])
        };
        let mut selected = Vec::new();
        let mut inverse = vec![0i64; self.numel()];
        let mut counts = Vec::<i64>::new();
        for at in order {
            if selected.last().is_none_or(|&last| !equal(last, at)) {
                selected.push(at);
                counts.push(0);
            }
            let group = selected.len() - 1;
            inverse[at] = group as i64;
            counts[group] += 1;
        }
        let len = selected.len();
        let values = if self.dtype().is_floating() {
            Self::operation_with_dtype(
                selected.iter().map(|&i| data[i]).collect(),
                vec![len],
                self.dtype(),
                vec![self.clone()],
                |_| {
                    Err(Error::Autograd(
                        "unique grouping is not differentiable".into(),
                    ))
                },
            )?
            .with_graph_backward(|_| {
                Err(Error::Autograd(
                    "unique grouping is not differentiable".into(),
                ))
            })
        } else {
            self.take_map(selected, vec![len])?
        };
        Ok(UniqueResult {
            values,
            inverse: Self::from_i64(inverse, self.shape())?,
            counts: Self::from_i64(counts, vec![len])?,
        })
    }
    /// Weighted bincount extends PyTorch with a differentiable weight path.
    pub fn bincount(&self, weights: Option<&Tensor>, minlength: usize) -> Result<Self> {
        if self.dtype() != DType::I64 || self.ndim() != 1 {
            return Err(Error::InvalidArgument(
                "bincount needs a 1D I64 input".into(),
            ));
        }
        let indices = self.data_i64()?;
        if indices.iter().any(|&i| i < 0) {
            return Err(Error::InvalidArgument(
                "bincount input must be nonnegative".into(),
            ));
        }
        let count = indices
            .iter()
            .max()
            .map_or(Ok(0usize), |&i| {
                usize::try_from(i)
                    .ok()
                    .and_then(|i| i.checked_add(1))
                    .ok_or_else(|| Error::InvalidShape("bincount size overflow".into()))
            })?
            .max(minlength);
        elements(&[count])?;
        if let Some(weights) = weights {
            floating(weights)?;
            if weights.shape() != self.shape() {
                return Err(Error::InvalidShape("bincount weight shape mismatch".into()));
            }
            if self.numel() == 0 {
                return Self::from_i64(vec![0; count], vec![count]);
            }
            return Self::full(&[count], 0.0, weights.dtype())?.scatter_add(0, self, weights);
        }
        let mut values = vec![0i64; count];
        for index in indices {
            values[index as usize] += 1;
        }
        Self::from_i64(values, vec![count])
    }
    /// Variables are rows and observations are columns, with optional frequency
    /// and differentiable observation weights. fweights are nonnegative I64.
    pub fn cov(
        &self,
        correction: usize,
        fweights: Option<&Tensor>,
        aweights: Option<&Tensor>,
    ) -> Result<Self> {
        floating(self)?;
        if self.ndim() > 2 {
            return Err(Error::InvalidShape("cov expects rank <=2".into()));
        }
        let input = match self.ndim() {
            0 => self.reshape(&[1, 1])?,
            1 => self.unsqueeze(0)?,
            _ => self.clone(),
        };
        let shape = input.shape();
        let n = shape[1];
        let frequency = if let Some(f) = fweights {
            if f.dtype() != DType::I64 || f.shape() != [n] || f.data_i64()?.iter().any(|&x| x < 0) {
                return Err(Error::InvalidArgument(
                    "cov fweights must be nonnegative I64 observations".into(),
                ));
            }
            f.to_dtype(self.dtype())?
        } else {
            Self::full(&[n], 1.0, self.dtype())?
        };
        let weight = if let Some(a) = aweights {
            if a.dtype() != self.dtype()
                || a.shape() != [n]
                || a.data().iter().any(|v| !v.is_finite() || *v < 0.0)
            {
                return Err(Error::InvalidArgument(
                    "cov aweights must be finite nonnegative observations of matching dtype".into(),
                ));
            }
            frequency.mul(a)?
        } else {
            frequency
        };
        let total = weight.sum()?;
        if (fweights.is_some() || aweights.is_some()) && total.item()? <= 0.0 {
            return Err(Error::InvalidArgument(
                "cov weights must have positive total".into(),
            ));
        }
        let mean = input.mul(&weight)?.sum_axis(1, true)?.div(&total)?;
        let centered = input.sub(&mean)?;
        let correction_term = if let Some(a) = aweights {
            weight
                .mul(a)?
                .sum()?
                .div(&total)?
                .scale(correction as f64)?
        } else {
            Self::full(&[], correction as f64, self.dtype())?
        };
        let denominator = total.sub(&correction_term)?;
        let denominator = if denominator.item()? < 0.0 {
            denominator.scale(0.0)?.add_scalar(0.0)?
        } else {
            denominator
        };
        centered
            .mul(&weight)?
            .matmul(&centered.transpose(0, 1)?)?
            .div(&denominator)?
            .squeeze(None)
    }
    pub fn corrcoef(&self) -> Result<Self> {
        let covariance = self.cov(1, None, None)?;
        if covariance.ndim() == 0 {
            return covariance.div(&covariance);
        }
        let diag = covariance.diagonal(0, 0, 1)?;
        let std = safe_sqrt(&diag)?;
        let result = covariance
            .div(&std.unsqueeze(1)?)?
            .div(&std.unsqueeze(0)?)?;
        let data = result.data();
        let mask: Vec<_> = data
            .iter()
            .map(|&x| f64::from((-1.0..=1.0).contains(&x)))
            .collect();
        let graph_mask = Self::new_with_dtype(mask.clone(), result.shape(), result.dtype())?;
        Self::operation_with_dtype(
            data.iter().map(|x| x.clamp(-1.0, 1.0)).collect(),
            result.shape(),
            result.dtype(),
            vec![result],
            move |g| Ok(vec![g.iter().zip(&mask).map(|(g, m)| g * m).collect()]),
        )
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&graph_mask)?])))
    }
}
