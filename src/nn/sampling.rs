//! Spatial sampling with differentiable, piecewise polynomial interpolation.
//! Reference graph paths retain one record per interpolation connection.
use super::{Module, PoolConfig, checked_elements, higher::scatter_sum};
use crate::{Error, Result, Tensor};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridSampleMode {
    Bilinear,
    Nearest,
    Bicubic,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridPaddingMode {
    Zeros,
    Border,
    Reflection,
}

fn coords(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut point = vec![0; shape.len()];
    for a in (0..shape.len()).rev() {
        point[a] = index % shape[a];
        index /= shape[a];
    }
    point
}
fn flatten(point: &[usize], shape: &[usize]) -> usize {
    point.iter().zip(shape).fold(0, |i, (&p, &n)| i * n + p)
}
fn reflect(value: f64, low: f64, high: f64) -> (f64, f64) {
    if low == high {
        return (low, 0.0);
    }
    let width = high - low;
    let delta = value - low;
    let sign = if delta < 0.0 { -1.0 } else { 1.0 };
    let distance = delta.abs();
    let part = distance % width;
    if (distance / width).floor() % 2.0 == 0.0 {
        (low + part, sign)
    } else {
        (high - part, -sign)
    }
}
fn padded(value: f64, n: usize, padding: GridPaddingMode, align: bool) -> (f64, f64) {
    let (value, slope) = if padding == GridPaddingMode::Reflection {
        reflect(
            value,
            if align { 0.0 } else { -0.5 },
            if align {
                (n - 1) as f64
            } else {
                n as f64 - 0.5
            },
        )
    } else {
        (value, 1.0)
    };
    if padding != GridPaddingMode::Zeros {
        (
            value.clamp(0.0, (n - 1) as f64),
            if value <= 0.0 || value >= (n - 1) as f64 {
                0.0
            } else {
                slope
            },
        )
    } else {
        (value, slope)
    }
}
fn integer_source(value: i64, n: usize, padding: GridPaddingMode, align: bool) -> Option<usize> {
    if padding == GridPaddingMode::Zeros {
        (value >= 0 && (value as usize) < n).then_some(value as usize)
    } else {
        Some(padded(value as f64, n, padding, align).0 as usize)
    }
}

/// Sample NCHW or NCDHW input at a grid `[N, spatial..., 2/3]`. Grid components
/// are x,y,(z). Bilinear denotes trilinear in 3D. NaNs in the grid mean -1.
/// Infinite or nonrepresentable coordinates return an error. Higher derivatives
/// follow the current interpolation cell/reflection branch; boundaries are nonsmooth.
pub fn grid_sample(
    input: &Tensor,
    grid: &Tensor,
    mode: GridSampleMode,
    padding: GridPaddingMode,
    align_corners: bool,
) -> Result<Tensor> {
    let s = input.shape();
    let gs = grid.shape();
    let d = s.len().saturating_sub(2);
    if !(d == 2 || d == 3)
        || gs.len() != d + 2
        || gs[0] != s[0]
        || gs[d + 1] != d
        || s[2..].contains(&0)
        || !input.dtype().is_floating()
        || input.dtype() != grid.dtype()
        || d == 3 && mode == GridSampleMode::Bicubic
    {
        return Err(Error::InvalidShape(
            "grid_sample requires matching floating NCHW/NCDHW and N-spatial-XY(Z) grid".into(),
        ));
    }
    let mut shape = s[..2].to_vec();
    shape.extend(&gs[1..d + 1]);
    checked_elements(&shape)?;
    let config = Grid {
        mode,
        padding,
        align_corners,
    };
    if mode != GridSampleMode::Bicubic
        && matches!(input.dtype(), crate::DType::F32 | crate::DType::F64)
    {
        return config.direct(input, grid, shape);
    }
    config.graph(input, grid, shape)
}

#[derive(Clone, Copy)]
struct Grid {
    mode: GridSampleMode,
    padding: GridPaddingMode,
    align_corners: bool,
}
mod direct;
impl Grid {
    #[inline]
    fn coordinate(self, raw: f64, n: usize) -> Result<(f64, f64)> {
        let Self {
            mode,
            padding,
            align_corners,
        } = self;
        let scale = if align_corners {
            (n - 1) as f64 / 2.0
        } else {
            n as f64 / 2.0
        };
        let v = if raw.is_nan() { -1.0 } else { raw };
        let location = if align_corners {
            (v + 1.0) * scale
        } else {
            (v + 1.0) * scale - 0.5
        };
        if !location.is_finite() || location.abs() > 4_503_599_627_370_496.0 {
            return Err(Error::InvalidArgument(
                "grid coordinate exceeds representable sampling range".into(),
            ));
        }
        let (location, multiplier) = if mode == GridSampleMode::Bicubic {
            (location, 1.0)
        } else {
            padded(location, n, padding, align_corners)
        };
        Ok((
            location,
            if raw.is_nan() {
                0.0
            } else {
                scale * multiplier
            },
        ))
    }
    // Round normalized positions before selecting a cell in the F32
    // image kernel. The derivative graph must choose exactly the same cell,
    // including at a rounded integer coordinate.
    #[inline]
    fn image_coordinate(self, raw: f32, n: usize) -> Result<(f64, f64)> {
        let scale = if self.align_corners {
            (n - 1) as f32 * 0.5
        } else {
            n as f32 * 0.5
        };
        let v = if raw.is_nan() { -1. } else { raw };
        let location = (v + 1.) * scale - if self.align_corners { 0. } else { 0.5 };
        if !location.is_finite() || location.abs() > 4_503_599_627_370_496. {
            return Err(Error::InvalidArgument(
                "grid coordinate exceeds representable sampling range".into(),
            ));
        }
        let (loc, slope) = padded(f64::from(location), n, self.padding, self.align_corners);
        Ok((
            loc,
            if raw.is_nan() {
                0.
            } else {
                f64::from(scale) * slope
            },
        ))
    }
    fn graph(self, input: &Tensor, grid: &Tensor, shape: Vec<usize>) -> Result<Tensor> {
        let Self {
            mode,
            padding,
            align_corners,
        } = self;
        let s = input.shape_ref();
        let gs = grid.shape();
        let d = gs.len() - 2;
        let mut values = Vec::with_capacity(grid.numel());
        let mut slopes = Vec::with_capacity(grid.numel());
        for (i, &raw) in grid.data().iter().enumerate() {
            let n = s[2 + d - 1 - i % d];
            let (value, slope) = if d == 2
                && mode == GridSampleMode::Bilinear
                && grid.dtype() == crate::DType::F32
            {
                self.image_coordinate(raw as f32, n)?
            } else {
                self.coordinate(raw, n)?
            };
            values.push(value);
            slopes.push(slope);
        }
        let graph_slopes = Tensor::new_with_dtype(slopes.clone(), gs.clone(), grid.dtype())?;
        let location = Tensor::operation_with_dtype(
            values.clone(),
            gs,
            grid.dtype(),
            vec![grid.clone()],
            move |g| Ok(vec![g.iter().zip(&slopes).map(|(a, b)| a * b).collect()]),
        )?
        .with_graph_backward(move |g| Ok(vec![g.mul(&graph_slopes)?]));
        let output_spatial = checked_elements(&shape[2..])?;
        let input_spatial = checked_elements(&s[2..])?;
        let mut sources = Vec::new();
        let mut targets = Vec::new();
        let mut grid_indices = vec![Vec::new(); d];
        let mut shifts = vec![Vec::new(); d];
        let mut directions = vec![Vec::new(); d];
        let mut coefficients = vec![vec![Vec::<f64>::new(); 4]; d];
        let choices = if mode == GridSampleMode::Bicubic {
            4usize
        } else if mode == GridSampleMode::Nearest {
            1
        } else {
            2
        };
        let combinations = choices.pow(d as u32);
        for batch in 0..s[0] {
            for out in 0..output_spatial {
                let pos = &values
                    [(batch * output_spatial + out) * d..(batch * output_spatial + out + 1) * d];
                for combination in 0..combinations {
                    let mut which = combination;
                    let mut point = [0; 3];
                    let mut polynomials = [[0.0; 4]; 3];
                    let mut offsets = [0.0; 3];
                    let mut signs = [1.0; 3];
                    let mut valid = true;
                    for a in 0..d {
                        let choice = which % choices;
                        which /= choices;
                        let coordinate = pos[a];
                        let neighbor = if mode == GridSampleMode::Nearest {
                            coordinate.round_ties_even() as i64
                        } else {
                            coordinate.floor() as i64 + choice as i64
                                - if mode == GridSampleMode::Bicubic {
                                    1
                                } else {
                                    0
                                }
                        };
                        let Some(source) =
                            integer_source(neighbor, s[2 + d - 1 - a], padding, align_corners)
                        else {
                            valid = false;
                            break;
                        };
                        point[d - 1 - a] = source;
                        offsets[a] = -(neighbor as f64);
                        polynomials[a] = match mode {
                            GridSampleMode::Nearest => [1.0, 0.0, 0.0, 0.0],
                            GridSampleMode::Bilinear => {
                                if choice == 0 {
                                    [1.0, -1.0, 0.0, 0.0]
                                } else {
                                    [1.0, 1.0, 0.0, 0.0]
                                }
                            }
                            GridSampleMode::Bicubic => {
                                signs[a] = if coordinate - (neighbor as f64) < 0.0 {
                                    -1.0
                                } else {
                                    1.0
                                };
                                let a = -0.75;
                                if (coordinate - neighbor as f64).abs() <= 1.0 {
                                    [1.0, 0.0, -(a + 3.0), a + 2.0]
                                } else {
                                    [-4.0 * a, 8.0 * a, -5.0 * a, a]
                                }
                            }
                        };
                    }
                    if !valid {
                        continue;
                    }
                    for channel in 0..s[1] {
                        sources.push(
                            (batch * s[1] + channel) * input_spatial + flatten(&point, &s[2..]),
                        );
                        targets.push((batch * s[1] + channel) * output_spatial + out);
                        for a in 0..d {
                            grid_indices[a].push((batch * output_spatial + out) * d + a);
                            shifts[a].push(offsets[a]);
                            directions[a].push(signs[a]);
                            for k in 0..4 {
                                coefficients[a][k].push(polynomials[a][k]);
                            }
                        }
                    }
                }
            }
        }
        let count = sources.len();
        let mut weight = Tensor::full(&[count], 1.0, input.dtype())?;
        let locations = location.flatten()?;
        for a in 0..d {
            let x = locations
                .index_select(0, &grid_indices[a])?
                .add(&Tensor::new_with_dtype(
                    shifts[a].clone(),
                    vec![count],
                    input.dtype(),
                )?)?
                .mul(&Tensor::new_with_dtype(
                    directions[a].clone(),
                    vec![count],
                    input.dtype(),
                )?)?;
            let mut polynomial =
                Tensor::new_with_dtype(coefficients[a][3].clone(), vec![count], input.dtype())?;
            for k in (0..3).rev() {
                polynomial = polynomial.mul(&x)?.add(&Tensor::new_with_dtype(
                    coefficients[a][k].clone(),
                    vec![count],
                    input.dtype(),
                )?)?;
            }
            weight = weight.mul(&polynomial)?;
        }
        let gathered = input.flatten()?.index_select(0, &sources)?;
        scatter_sum(&gathered.mul(&weight)?, &targets, &shape)
    }
}

/// Generate XY(Z) sampling coordinates from batched 2x3 or 3x4 affine matrices.
pub fn affine_grid(theta: &Tensor, size: &[usize], align_corners: bool) -> Result<Tensor> {
    let d = size.len().saturating_sub(2);
    if !(d == 2 || d == 3)
        || !theta.dtype().is_floating()
        || theta.shape() != [size[0], d, d + 1]
        || size[1..].contains(&0)
    {
        return Err(Error::InvalidShape(
            "affine_grid needs floating N-by-2x3/3x4 theta and positive NC spatial size".into(),
        ));
    }
    checked_elements(size)?;
    let spatial = checked_elements(&size[2..])?;
    checked_elements(&[spatial, d + 1])?;
    let mut base = Vec::with_capacity(spatial * (d + 1));
    for i in 0..spatial {
        let point = coords(i, &size[2..]);
        for a in (0..d).rev() {
            let n = size[a + 2];
            base.push(if n == 1 {
                0.0
            } else if align_corners {
                2.0 * point[a] as f64 / (n - 1) as f64 - 1.0
            } else {
                (2.0 * point[a] as f64 + 1.0) / n as f64 - 1.0
            });
        }
        base.push(1.0);
    }
    let base = Tensor::new_with_dtype(base, vec![spatial, d + 1], theta.dtype())?;
    let result = base.matmul(&theta.transpose_dim(-2, -1)?)?;
    let mut shape = vec![size[0]];
    shape.extend(&size[2..]);
    shape.push(d);
    result.reshape(&shape)
}

#[derive(Clone, Debug)]
pub struct MaxUnpoolNd {
    config: PoolConfig,
}
impl MaxUnpoolNd {
    pub fn new(config: PoolConfig) -> Result<Self> {
        let d = config.kernel_size.len();
        if !(1..=3).contains(&d)
            || config.stride.len() != d
            || config.padding.len() != d
            || config.dilation.len() != d
            || config.kernel_size.contains(&0)
            || config.stride.contains(&0)
            || config.dilation.iter().any(|&x| x != 1)
        {
            return Err(Error::InvalidArgument(
                "max unpool requires 1-3 positive kernel/stride dimensions and dilation one".into(),
            ));
        }
        Ok(Self { config })
    }
    /// Accept spatial indices in an I64 tensor of the same shape as the values.
    pub fn forward_with_index_tensor(
        &self,
        input: &Tensor,
        indices: &Tensor,
        output_size: Option<&[usize]>,
    ) -> Result<Tensor> {
        if indices.shape() != input.shape() || indices.dtype() != crate::DType::I64 {
            return Err(Error::InvalidShape(
                "unpool indices must be an I64 tensor matching the input shape".into(),
            ));
        }
        let indices = indices
            .data_i64()?
            .into_iter()
            .map(|i| {
                usize::try_from(i)
                    .map_err(|_| Error::InvalidArgument("invalid spatial unpool index".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        self.forward(input, &indices, output_size)
    }
    /// Indices are flattened within each batch/channel plane, as returned by
    /// PoolNd::forward_with_indices. Repeated destinations are rejected because
    /// their overwrite result is not deterministic in PyTorch.
    pub fn forward(
        &self,
        input: &Tensor,
        indices: &[usize],
        output_size: Option<&[usize]>,
    ) -> Result<Tensor> {
        self.plan(&input.shape(), indices, output_size)?
            .forward(input)
    }
    /// Bind fixed per-plane indices once, for use as a layer or in a compiled graph.
    pub fn plan(
        &self,
        s: &[usize],
        indices: &[usize],
        output_size: Option<&[usize]>,
    ) -> Result<MaxUnpoolPlan> {
        let d = self.config.kernel_size.len();
        if ![d + 1, d + 2].contains(&s.len()) || checked_elements(s)? != indices.len() {
            return Err(Error::InvalidShape(
                "max unpool needs matching C-spatial or NC-spatial input and indices".into(),
            ));
        }
        let first = s.len() - d;
        if let Some(size) = output_size
            && size.len() != d
            && (size.len() != s.len() || size[..first] != s[..first])
        {
            return Err(Error::InvalidShape(
                "unpool output size must be spatial or full with matching batch/channels".into(),
            ));
        }
        let mut shape = s[..first].to_vec();
        for a in 0..d {
            let natural = (s[first + a] as i128 - 1)
                .checked_mul(self.config.stride[a] as i128)
                .and_then(|n| n.checked_add(self.config.kernel_size[a] as i128))
                .and_then(|n| n.checked_sub(2 * self.config.padding[a] as i128))
                .ok_or_else(|| Error::InvalidShape("unpool output size overflow".into()))?;
            let given = if let Some(size) = output_size {
                size[size.len() - d + a] as i128
            } else {
                natural
            };
            let stride = self.config.stride[a] as i128;
            if given <= 0
                || given > usize::MAX as i128
                || given <= natural.saturating_sub(stride)
                || given >= natural.saturating_add(stride)
            {
                return Err(Error::InvalidShape(
                    "unpool output size is outside the pooling ambiguity range".into(),
                ));
            }
            shape.push(given as usize);
        }
        checked_elements(&shape)?;
        let spatial = checked_elements(&shape[first..])?;
        let per_plane = checked_elements(&s[first..])?;
        let mut destinations = Vec::with_capacity(indices.len());
        let mut seen = HashSet::new();
        for (i, &index) in indices.iter().enumerate() {
            if index >= spatial {
                return Err(Error::InvalidArgument(
                    "unpool index outside output plane".into(),
                ));
            }
            let target = (i / per_plane) * spatial + index;
            if !seen.insert(target) {
                return Err(Error::InvalidArgument(
                    "unpool duplicate indices have an ambiguous overwrite result".into(),
                ));
            }
            destinations.push(target);
        }
        Ok(MaxUnpoolPlan {
            input_shape: s.to_vec(),
            shape,
            destinations,
        })
    }
}

/// A reusable max-unpool layer with fixed, unique spatial destinations.
#[derive(Clone, Debug)]
pub struct MaxUnpoolPlan {
    input_shape: Vec<usize>,
    shape: Vec<usize>,
    destinations: Vec<usize>,
}
impl MaxUnpoolPlan {
    pub fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }
    pub fn output_shape(&self) -> &[usize] {
        &self.shape
    }
    /// Flattened absolute indices into the destination tensor.
    pub fn destinations(&self) -> &[usize] {
        &self.destinations
    }
}
impl Module for MaxUnpoolPlan {
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(input)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.shape() != self.input_shape || !input.dtype().is_floating() {
            return Err(Error::InvalidShape(
                "max unpool needs floating input matching its plan".into(),
            ));
        }
        scatter_sum(&input.flatten()?, &self.destinations, &self.shape)
    }
}
macro_rules! unpool {
    ($name:ident,$d:expr) => {
        #[derive(Clone, Debug)]
        pub struct $name(MaxUnpoolNd);
        impl $name {
            pub fn new(config: PoolConfig) -> Result<Self> {
                if config.kernel_size.len() != $d {
                    return Err(Error::InvalidShape("unpool spatial rank mismatch".into()));
                }
                Ok(Self(MaxUnpoolNd::new(config)?))
            }
            pub fn forward(
                &self,
                input: &Tensor,
                indices: &[usize],
                output_size: Option<&[usize]>,
            ) -> Result<Tensor> {
                self.0.forward(input, indices, output_size)
            }
            pub fn plan(
                &self,
                input_shape: &[usize],
                indices: &[usize],
                output_size: Option<&[usize]>,
            ) -> Result<MaxUnpoolPlan> {
                self.0.plan(input_shape, indices, output_size)
            }
            /// Accept I64 indices from a tensor-returning max pool.
            pub fn forward_with_index_tensor(
                &self,
                input: &Tensor,
                indices: &Tensor,
                output_size: Option<&[usize]>,
            ) -> Result<Tensor> {
                self.0
                    .forward_with_index_tensor(input, indices, output_size)
            }
        }
    };
}
unpool!(MaxUnpool1d, 1);
unpool!(MaxUnpool2d, 2);
unpool!(MaxUnpool3d, 3);

/// Lp pooling follows PyTorch's signed sum of powers (not absolute powers).
/// p must be finite and positive; zero sums have zero derivatives by convention.
#[derive(Clone, Debug)]
pub struct LpPoolNd {
    config: PoolConfig,
    p: f64,
}
impl LpPoolNd {
    pub fn config(&self) -> &PoolConfig {
        &self.config
    }
    pub fn p(&self) -> f64 {
        self.p
    }

    pub fn new(p: f64, config: PoolConfig) -> Result<Self> {
        let d = config.kernel_size.len();
        if !p.is_finite()
            || p <= 0.0
            || !(1..=3).contains(&d)
            || config.stride.len() != d
            || config.padding.len() != d
            || config.dilation.len() != d
            || config.kernel_size.contains(&0)
            || config.stride.contains(&0)
            || config.padding.iter().any(|&n| n != 0)
            || config.dilation.iter().any(|&n| n != 1)
            || config.divisor_override.is_some()
        {
            return Err(Error::InvalidArgument(
                "LpPool needs positive p/kernel/stride, zero padding and dilation one".into(),
            ));
        }
        Ok(Self { config, p })
    }
}
impl Module for LpPoolNd {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let d = self.config.kernel_size.len();
        let s = input.shape();
        if s.len() == d + 1 {
            return self.forward(&input.unsqueeze(0)?)?.squeeze(Some(0));
        }
        if s.len() != d + 2 || !input.dtype().is_floating() || s[1..].contains(&0) {
            return Err(Error::InvalidShape(
                "LpPool spatial rank/dtype mismatch".into(),
            ));
        }
        if d == 3
            && s[2..]
                .iter()
                .zip(&self.config.kernel_size)
                .any(|(n, k)| n < k)
        {
            return Err(Error::InvalidShape(
                "3-D Lp pool kernel exceeds input".into(),
            ));
        }
        let mut shape = s[..2].to_vec();
        for a in 0..d {
            let n = s[a + 2] as i128 - self.config.kernel_size[a] as i128;
            let step = self.config.stride[a] as i128;
            let mut out = if self.config.ceil_mode {
                (n + step - 1).div_euclid(step) + 1
            } else {
                n.div_euclid(step) + 1
            };
            if self.config.ceil_mode && (out - 1) * step >= s[a + 2] as i128 {
                out -= 1;
            }
            if out <= 0 {
                return Err(Error::InvalidShape(
                    "LpPool output size must be positive".into(),
                ));
            }
            shape.push(out as usize);
        }
        let count = checked_elements(&shape)?;
        if count != 0 && matches!(input.dtype(), crate::DType::F32 | crate::DType::F64) {
            let layer = self.clone();
            let target = shape.clone();
            return super::spatial::pooling::lp(input, shape, &self.config, self.p, move |x| {
                layer.reference(x, target.clone())
            });
        }
        self.reference(input, shape)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
impl LpPoolNd {
    fn reference(&self, input: &Tensor, shape: Vec<usize>) -> Result<Tensor> {
        let d = self.config.kernel_size.len();
        let s = input.shape_ref();
        let count = checked_elements(&shape)?;
        let ni = checked_elements(&s[2..])?;
        let no = checked_elements(&shape[2..])?;
        let nk = checked_elements(&self.config.kernel_size)?;
        let mut sources = Vec::new();
        let mut targets = Vec::new();
        let mut factors = vec![1.0; count];
        for (i, factor) in factors.iter_mut().enumerate() {
            let start = sources.len();
            let point = coords(i % no, &shape[2..]);
            for k in 0..nk {
                let kp = coords(k, &self.config.kernel_size);
                let pos: Vec<_> = (0..d)
                    .map(|a| point[a] * self.config.stride[a] + kp[a])
                    .collect();
                if pos.iter().zip(&s[2..]).any(|(&p, &n)| p >= n) {
                    continue;
                }
                sources.push(i / no * ni + flatten(&pos, &s[2..]));
                targets.push(i);
            }
            *factor = nk as f64 / (sources.len() - start) as f64;
        }
        let gathered = input.flatten()?.index_select(0, &sources)?;
        let factors = Tensor::new_with_dtype(factors, shape.clone(), input.dtype())?;
        let raw_sum = scatter_sum(&gathered.powf(self.p)?, &targets, &shape)?.mul(&factors)?;
        let zero: Vec<_> = raw_sum.data().iter().map(|&x| x == 0.0).collect();
        let connection_zero = Tensor::from_bool(
            targets.iter().map(|&i| zero[i]).collect(),
            vec![targets.len()],
        )?;
        let safe_input = Tensor::where_cond(&connection_zero, &gathered.ones_like()?, &gathered)?;
        let sum = scatter_sum(&safe_input.powf(self.p)?, &targets, &shape)?.mul(&factors)?;
        let zero = Tensor::from_bool(zero, shape.clone())?;
        let safe_sum = Tensor::where_cond(&zero, &sum.ones_like()?, &sum)?;
        Tensor::where_cond(
            &zero,
            &Tensor::full(&shape, 0.0, input.dtype())?,
            &safe_sum.powf(1.0 / self.p)?,
        )
    }
}
macro_rules! lp_pool {
    ($name:ident,$d:expr) => {
        #[derive(Clone, Debug)]
        pub struct $name(LpPoolNd);
        impl std::ops::Deref for $name {
            type Target = LpPoolNd;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl $name {
            pub fn new(p: f64, config: PoolConfig) -> Result<Self> {
                if config.kernel_size.len() != $d {
                    return Err(Error::InvalidShape("LpPool spatial rank mismatch".into()));
                }
                Ok(Self(LpPoolNd::new(p, config)?))
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.0.forward(x)
            }
            fn parameters(&self) -> Vec<Tensor> {
                Vec::new()
            }
        }
    };
}
lp_pool!(LpPool1d, 1);
lp_pool!(LpPool2d, 2);
lp_pool!(LpPool3d, 3);
