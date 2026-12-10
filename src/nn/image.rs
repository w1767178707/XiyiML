//! Differentiable image resampling, padding, and patch transforms.
use super::{Module, checked_elements};
use crate::{Error, Result, Tensor};

fn coords(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut c = vec![0; shape.len()];
    for axis in (0..shape.len()).rev() {
        c[axis] = index % shape[axis];
        index /= shape[axis];
    }
    c
}
fn flat(c: &[usize], shape: &[usize]) -> usize {
    c.iter().zip(shape).fold(0, |n, (&p, &d)| n * d + p)
}
fn indexed_transform(
    input: &Tensor,
    shape: Vec<usize>,
    mapping: Vec<Option<usize>>,
    fill: f64,
) -> Result<Tensor> {
    if input.dtype() == crate::DType::I64 {
        let x = input.data_i64()?;
        let fill = Tensor::full(&[], fill, crate::DType::I64)?.data_i64()?[0];
        return Tensor::from_i64(
            mapping.iter().map(|i| i.map_or(fill, |i| x[i])).collect(),
            shape,
        );
    }
    if input.dtype() == crate::DType::Bool {
        let x = input.data_bool()?;
        return Tensor::from_bool(
            mapping
                .iter()
                .map(|i| i.map_or(fill != 0.0, |i| x[i]))
                .collect(),
            shape,
        );
    }
    let x = input.data();
    let y = mapping.iter().map(|i| i.map_or(fill, |i| x[i])).collect();
    let edges = mapping
        .into_iter()
        .map(|index| index.map(|i| (i, 1.0)).into_iter().collect())
        .collect();
    super::higher::linear_operation(input, y, shape, edges)
}

#[derive(Clone, Copy, Debug)]
pub enum PaddingMode {
    Constant(f64),
    Reflect,
    Replicate,
    Circular,
}
/// Padding follows PyTorch's reversed spatial order: `[left,right,top,bottom,...]`.
/// Negative values crop the corresponding side. Reflections use the original input edge.
pub fn pad(input: &Tensor, padding: &[isize], mode: PaddingMode) -> Result<Tensor> {
    let shape = input.shape();
    if !padding.len().is_multiple_of(2) || padding.len() / 2 > shape.len() {
        return Err(Error::InvalidArgument(
            "padding must have pairs for trailing dimensions".into(),
        ));
    }
    if !input.dtype().is_floating() && matches!(mode,PaddingMode::Constant(v)if !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "constant padding value must be finite".into(),
        ));
    }
    let mut starts = vec![0usize; shape.len()];
    let mut cropped = shape.clone();
    let mut left = vec![0isize; shape.len()];
    let mut output = shape.clone();
    for pair in 0..padding.len() / 2 {
        let a = shape.len() - 1 - pair;
        let lo = padding[2 * pair];
        let hi = padding[2 * pair + 1];
        if matches!(mode, PaddingMode::Replicate | PaddingMode::Reflect) {
            if shape[a] == 0
                || (matches!(mode, PaddingMode::Reflect)
                    && (lo as i128 >= shape[a] as i128 || hi as i128 >= shape[a] as i128))
            {
                return Err(Error::InvalidShape(
                    "invalid source dimension or reflection extent".into(),
                ));
            }
            output[a] = usize::try_from(shape[a] as i128 + lo as i128 + hi as i128)
                .map_err(|_| Error::InvalidShape("invalid padding output size".into()))?;
            left[a] = lo;
            continue;
        }
        let start = lo.unsigned_abs() * usize::from(lo < 0);
        let end = hi.unsigned_abs() * usize::from(hi < 0);
        let dim = shape[a]
            .checked_sub(start)
            .and_then(|d| d.checked_sub(end))
            .ok_or_else(|| Error::InvalidShape("negative padding crops beyond input".into()))?;
        if dim == 0 && !matches!(mode, PaddingMode::Constant(_)) {
            return Err(Error::InvalidShape(
                "nonconstant padding needs a nonempty source".into(),
            ));
        }
        starts[a] = start;
        cropped[a] = dim;
        left[a] = lo.max(0);
        let right = if hi > 0 { hi as usize } else { 0 };
        if matches!(mode, PaddingMode::Circular) && (left[a] as usize > dim || right > dim) {
            return Err(Error::InvalidArgument(
                "circular padding cannot wrap more than once".into(),
            ));
        }
        output[a] = dim
            .checked_add(left[a] as usize)
            .and_then(|d| d.checked_add(right))
            .ok_or_else(|| Error::InvalidShape("padding output overflows".into()))?;
    }
    let count = checked_elements(&output)?;
    let mut map = Vec::with_capacity(count);
    for i in 0..count {
        let point = coords(i, &output);
        let mut source = vec![0; shape.len()];
        let mut valid = true;
        for a in 0..shape.len() {
            let p = point[a] as i128 - left[a] as i128;
            let n = cropped[a] as i128;
            let mapped = if p >= 0 && p < n {
                p
            } else {
                match mode {
                    PaddingMode::Constant(_) => {
                        valid = false;
                        break;
                    }
                    PaddingMode::Replicate => p.clamp(0, n - 1),
                    PaddingMode::Circular => p.rem_euclid(n),
                    PaddingMode::Reflect => {
                        let period = 2 * (n - 1);
                        let r = p.rem_euclid(period);
                        if r < n { r } else { period - r }
                    }
                }
            };
            source[a] = mapped as usize + starts[a];
        }
        map.push(if valid {
            Some(flat(&source, &shape))
        } else {
            None
        });
    }
    indexed_transform(
        input,
        output,
        map,
        if let PaddingMode::Constant(value) = mode {
            value
        } else {
            0.0
        },
    )
}

#[derive(Clone, Copy, Debug)]
pub enum InterpolationMode {
    Area,
    Nearest,
    NearestExact,
    Linear,
    Bilinear,
    Trilinear,
    Bicubic,
}
fn cubic(x: f64) -> f64 {
    cubic_filter(x, -0.75)
}
fn cubic_filter(x: f64, a: f64) -> f64 {
    let x = x.abs();
    if x <= 1.0 {
        (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
    } else if x < 2.0 {
        a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
    } else {
        0.0
    }
}

/// Antialiased bilinear or bicubic resampling of a floating NCHW image.
/// Each separable filter is normalized over the available input pixels at the border.
pub fn interpolate_antialias(
    input: &Tensor,
    size: [usize; 2],
    mode: InterpolationMode,
    align_corners: bool,
) -> Result<Tensor> {
    if input.ndim() != 4
        || input.shape()[2..].contains(&0)
        || size.contains(&0)
        || !input.dtype().is_floating()
    {
        return Err(Error::InvalidShape(
            "antialiased interpolation requires floating NCHW and positive spatial sizes".into(),
        ));
    }
    let radius = match mode {
        InterpolationMode::Bilinear => 1.0,
        InterpolationMode::Bicubic => 2.0,
        _ => {
            return Err(Error::InvalidArgument(
                "antialias requires bilinear or bicubic interpolation".into(),
            ));
        }
    };
    let dtype = input.dtype();
    let mut result = if matches!(dtype, crate::DType::BF16 | crate::DType::F16) {
        input.to_dtype(crate::DType::F32)?
    } else {
        input.clone()
    };
    for (axis, target) in [(3, size[1]), (2, size[0])] {
        let mut shape = result.shape();
        let source = shape[axis];
        if source == target {
            continue;
        }
        let stride: usize = shape[axis + 1..].iter().product();
        shape[axis] = target;
        let count = checked_elements(&shape)?;
        if count == 0 {
            result = result.reshape(&shape)?;
            continue;
        }
        let scale = if !align_corners {
            source as f64 / target as f64
        } else if target > 1 {
            (source - 1) as f64 / (target - 1) as f64
        } else {
            0.0
        };
        let stretch = scale.max(1.0);
        let support = radius * stretch;
        let mut filters = Vec::with_capacity(target);
        for i in 0..target {
            let center = (i as f64 + 0.5) * scale;
            let start = ((center - support + 0.5) as usize).min(source);
            let stop = ((center + support + 0.5) as usize).min(source);
            let mut taps = Vec::with_capacity(stop - start);
            let mut total = 0.0;
            for j in start..stop {
                let distance = (j as f64 + 0.5 - center) / stretch;
                let w = if radius == 1.0 {
                    (1.0 - distance.abs()).max(0.0)
                } else {
                    cubic_filter(distance, -0.5)
                };
                if w != 0.0 {
                    taps.push((j, w));
                    total += w;
                }
            }
            for (_, w) in &mut taps {
                *w /= total;
            }
            filters.push(taps);
        }
        let data = result.data();
        let mut values = Vec::with_capacity(count);
        let mut edges = Vec::with_capacity(count);
        for idx in 0..count {
            let base = idx / stride / target * source * stride + idx % stride;
            let row: Vec<_> = filters[(idx / stride) % target]
                .iter()
                .map(|&(j, w)| (base + j * stride, w))
                .collect();
            values.push(row.iter().map(|&(j, w)| data[j] * w).sum());
            edges.push(row);
        }
        result = super::higher::linear_operation(&result, values, shape, edges)?;
    }
    result.to_dtype(dtype)
}
/// Resample NC-spatial tensors to explicit output sizes. Linear variants use
/// PyTorch's half-pixel convention unless align_corners is true. No antialiasing.
pub fn interpolate(
    input: &Tensor,
    output_size: &[usize],
    mode: InterpolationMode,
    align_corners: bool,
) -> Result<Tensor> {
    if !input.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "interpolation requires a floating tensor".into(),
        ));
    }
    let s = input.shape();
    let d = output_size.len();
    if !(1..=3).contains(&d) || s.len() != d + 2 || s[2..].contains(&0) || output_size.contains(&0)
    {
        return Err(Error::InvalidShape(
            "interpolation needs positive NC spatial dimensions".into(),
        ));
    }
    let expected = match mode {
        InterpolationMode::Linear => Some(1),
        InterpolationMode::Bilinear | InterpolationMode::Bicubic => Some(2),
        InterpolationMode::Trilinear => Some(3),
        _ => None,
    };
    if expected.is_some_and(|n| n != d) {
        return Err(Error::InvalidArgument(
            "interpolation mode and spatial rank disagree".into(),
        ));
    }
    if matches!(mode, InterpolationMode::Area) {
        return super::AdaptivePoolNd::new(output_size.to_vec(), false)?.forward(input);
    }
    let mut output_shape = s[..2].to_vec();
    output_shape.extend(output_size);
    let count = checked_elements(&output_shape)?;
    let ni: usize = s[2..].iter().product();
    let no: usize = output_size.iter().product();
    let x = input.data();
    let mut y = vec![0.0; count];
    let mut edges = vec![Vec::<(usize, f64)>::new(); count];
    for flat_index in 0..count {
        let point = coords(flat_index % no, output_size);
        let mut choices = Vec::<Vec<(usize, f64)>>::new();
        for a in 0..d {
            let n = s[a + 2];
            let out = output_size[a];
            let p = point[a];
            let options = match mode {
                InterpolationMode::Nearest => vec![((p * n / out).min(n - 1), 1.0)],
                InterpolationMode::NearestExact => vec![(
                    (((p as f64 + 0.5) * n as f64 / out as f64).floor() as usize).min(n - 1),
                    1.0,
                )],
                _ => {
                    let location = if align_corners {
                        if out == 1 {
                            0.0
                        } else {
                            p as f64 * (n - 1) as f64 / (out - 1) as f64
                        }
                    } else {
                        (p as f64 + 0.5) * n as f64 / out as f64 - 0.5
                    };
                    if matches!(mode, InterpolationMode::Bicubic) {
                        let lo = location.floor() as isize;
                        (-1..=2)
                            .map(|delta| {
                                let i = lo + delta;
                                ((i.max(0) as usize).min(n - 1), cubic(location - i as f64))
                            })
                            .collect()
                    } else {
                        let location = location.max(0.0);
                        let lo = (location.floor() as usize).min(n - 1);
                        let hi = (lo + 1).min(n - 1);
                        let frac = location - location.floor();
                        vec![(lo, 1.0 - frac), (hi, frac)]
                    }
                }
            };
            choices.push(options);
        }
        let combinations: usize = choices.iter().map(Vec::len).product();
        for mut combination in 0..combinations {
            let mut source = vec![0; d];
            let mut weight = 1.0;
            for a in (0..d).rev() {
                let choice = combination % choices[a].len();
                combination /= choices[a].len();
                source[a] = choices[a][choice].0;
                weight *= choices[a][choice].1;
            }
            let index = flat_index / no * ni + flat(&source, &s[2..]);
            y[flat_index] += weight * x[index];
            edges[flat_index].push((index, weight));
        }
    }
    super::higher::linear_operation(input, y, output_shape, edges)
}
#[derive(Clone, Debug)]
pub struct Upsample {
    pub output_size: Vec<usize>,
    pub mode: InterpolationMode,
    pub align_corners: bool,
}
impl Module for Upsample {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        interpolate(x, &self.output_size, self.mode, self.align_corners)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

macro_rules! upsample2d {
    ($name:ident, $mode:expr, $align:expr) => {
        #[derive(Clone, Copy, Debug)]
        pub struct $name {
            pub output_size: [usize; 2],
        }
        impl $name {
            pub fn new(output_size: [usize; 2]) -> Self {
                Self { output_size }
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                interpolate(x, &self.output_size, $mode, $align)
            }
            fn parameters(&self) -> Vec<Tensor> {
                Vec::new()
            }
            fn forward_with_state(
                &self,
                x: &Tensor,
                _: &crate::func::FunctionalState<'_>,
            ) -> Result<Tensor> {
                self.forward(x)
            }
        }
    };
}
upsample2d!(UpsamplingNearest2d, InterpolationMode::Nearest, false);
upsample2d!(UpsamplingBilinear2d, InterpolationMode::Bilinear, true);

#[derive(Clone, Copy, Debug)]
pub struct PixelShuffle {
    factor: usize,
}
impl PixelShuffle {
    pub fn new(factor: usize) -> Result<Self> {
        if factor == 0 {
            return Err(Error::InvalidArgument(
                "pixel shuffle factor must be positive".into(),
            ));
        }
        Ok(Self { factor })
    }
}
impl Module for PixelShuffle {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.shape();
        if s.len() < 3 {
            return Err(Error::InvalidShape(
                "pixel shuffle needs [...,C,H,W]".into(),
            ));
        }
        let rank = s.len();
        let r = self.factor;
        let square = r
            .checked_mul(r)
            .ok_or_else(|| Error::InvalidShape("pixel shuffle factor overflows".into()))?;
        if !s[rank - 3].is_multiple_of(square) {
            return Err(Error::InvalidShape(
                "pixel shuffle channels not divisible by factor squared".into(),
            ));
        }
        let mut expanded = s[..rank - 3].to_vec();
        expanded.extend([s[rank - 3] / square, r, r, s[rank - 2], s[rank - 1]]);
        let prefix = rank - 3;
        let mut axes: Vec<_> = (0..prefix).collect();
        axes.extend([prefix, prefix + 3, prefix + 1, prefix + 4, prefix + 2]);
        let mut output = s[..rank - 3].to_vec();
        output.extend([
            s[rank - 3] / square,
            s[rank - 2]
                .checked_mul(r)
                .ok_or_else(|| Error::InvalidShape("pixel shuffle height overflows".into()))?,
            s[rank - 1]
                .checked_mul(r)
                .ok_or_else(|| Error::InvalidShape("pixel shuffle width overflows".into()))?,
        ]);
        x.reshape(&expanded)?.permute(&axes)?.reshape(&output)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct PixelUnshuffle {
    factor: usize,
}
impl PixelUnshuffle {
    pub fn new(factor: usize) -> Result<Self> {
        if factor == 0 {
            return Err(Error::InvalidArgument(
                "pixel unshuffle factor must be positive".into(),
            ));
        }
        Ok(Self { factor })
    }
}
impl Module for PixelUnshuffle {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.shape();
        let rank = s.len();
        let r = self.factor;
        if rank < 3 || !s[rank - 2].is_multiple_of(r) || !s[rank - 1].is_multiple_of(r) {
            return Err(Error::InvalidShape(
                "pixel unshuffle spatial dimensions mismatch".into(),
            ));
        }
        let prefix = rank - 3;
        let mut expanded = s[..prefix].to_vec();
        expanded.extend([s[prefix], s[prefix + 1] / r, r, s[prefix + 2] / r, r]);
        let mut axes: Vec<_> = (0..prefix).collect();
        axes.extend([prefix, prefix + 2, prefix + 4, prefix + 1, prefix + 3]);
        let mut output = s[..prefix].to_vec();
        output.extend([
            s[prefix]
                .checked_mul(r)
                .and_then(|n| n.checked_mul(r))
                .ok_or_else(|| Error::InvalidShape("pixel unshuffle channels overflow".into()))?,
            s[prefix + 1] / r,
            s[prefix + 2] / r,
        ]);
        x.reshape(&expanded)?.permute(&axes)?.reshape(&output)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Unfold {
    pub kernel_size: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [usize; 2],
    pub stride: [usize; 2],
}
impl Unfold {
    pub fn new(kernel_size: [usize; 2]) -> Self {
        Self {
            kernel_size,
            dilation: [1, 1],
            padding: [0, 0],
            stride: [1, 1],
        }
    }
    fn validate(&self) -> Result<()> {
        if self.kernel_size.contains(&0) || self.dilation.contains(&0) || self.stride.contains(&0) {
            return Err(Error::InvalidArgument(
                "unfold kernel, dilation, and stride must be positive".into(),
            ));
        }
        Ok(())
    }
    fn out_dims(&self, h: usize, w: usize) -> Result<[usize; 2]> {
        self.validate()?;
        let mut out = [0; 2];
        for (a, n) in [h, w].into_iter().enumerate() {
            let effective = (self.kernel_size[a] as i128 - 1) * self.dilation[a] as i128 + 1;
            let padded = n as i128 + 2 * self.padding[a] as i128;
            if padded < effective {
                return Err(Error::InvalidShape(
                    "unfold kernel exceeds padded input".into(),
                ));
            }
            let dim = (padded - effective) / self.stride[a] as i128 + 1;
            if dim > usize::MAX as i128 {
                return Err(Error::InvalidShape("unfold output overflows".into()));
            }
            out[a] = dim as usize;
        }
        Ok(out)
    }
}
impl Module for Unfold {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.shape();
        if s.len() != 4 {
            return Err(Error::InvalidShape("unfold expects NCHW".into()));
        }
        let [oh, ow] = self.out_dims(s[2], s[3])?;
        let patches = oh
            .checked_mul(ow)
            .ok_or_else(|| Error::InvalidShape("unfold patches overflow".into()))?;
        let channels = checked_elements(&[s[1], self.kernel_size[0], self.kernel_size[1]])?;
        let output_shape = vec![s[0], channels, patches];
        let count = checked_elements(&output_shape)?;
        let mut mapping = Vec::with_capacity(count);
        for batch in 0..s[0] {
            for c in 0..s[1] {
                for ky in 0..self.kernel_size[0] {
                    for kx in 0..self.kernel_size[1] {
                        for oy in 0..oh {
                            for ox in 0..ow {
                                let iy = oy as i128 * self.stride[0] as i128
                                    + ky as i128 * self.dilation[0] as i128
                                    - self.padding[0] as i128;
                                let ix = ox as i128 * self.stride[1] as i128
                                    + kx as i128 * self.dilation[1] as i128
                                    - self.padding[1] as i128;
                                mapping.push(
                                    if iy >= 0 && ix >= 0 && iy < s[2] as i128 && ix < s[3] as i128
                                    {
                                        Some(
                                            ((batch * s[1] + c) * s[2] + iy as usize) * s[3]
                                                + ix as usize,
                                        )
                                    } else {
                                        None
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }
        indexed_transform(x, output_shape, mapping, 0.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Fold {
    pub output_size: [usize; 2],
    pub options: Unfold,
}
impl Fold {
    pub fn new(output_size: [usize; 2], kernel_size: [usize; 2]) -> Self {
        Self {
            output_size,
            options: Unfold::new(kernel_size),
        }
    }
}
impl Module for Fold {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.shape();
        self.options.validate()?;
        let kernel = checked_elements(&self.options.kernel_size)?;
        let [oh, ow] = self
            .options
            .out_dims(self.output_size[0], self.output_size[1])?;
        if s.len() != 3 || !s[1].is_multiple_of(kernel) || s[2] != oh * ow {
            return Err(Error::InvalidShape(
                "fold patch dimensions mismatch output/kernel".into(),
            ));
        }
        let channels = s[1] / kernel;
        let output_shape = vec![s[0], channels, self.output_size[0], self.output_size[1]];
        let count = checked_elements(&output_shape)?;
        let input = x.data();
        let mut out = vec![0.0; count];
        let mut mapping = Vec::with_capacity(input.len());
        for batch in 0..s[0] {
            for c in 0..channels {
                for ky in 0..self.options.kernel_size[0] {
                    for kx in 0..self.options.kernel_size[1] {
                        for oy in 0..oh {
                            for ox in 0..ow {
                                let iy = oy as i128 * self.options.stride[0] as i128
                                    + ky as i128 * self.options.dilation[0] as i128
                                    - self.options.padding[0] as i128;
                                let ix = ox as i128 * self.options.stride[1] as i128
                                    + kx as i128 * self.options.dilation[1] as i128
                                    - self.options.padding[1] as i128;
                                let mapped = if iy >= 0
                                    && ix >= 0
                                    && iy < self.output_size[0] as i128
                                    && ix < self.output_size[1] as i128
                                {
                                    Some(
                                        ((batch * channels + c) * self.output_size[0]
                                            + iy as usize)
                                            * self.output_size[1]
                                            + ix as usize,
                                    )
                                } else {
                                    None
                                };
                                if let Some(i) = mapped {
                                    out[i] += input[mapping.len()];
                                }
                                mapping.push(mapped);
                            }
                        }
                    }
                }
            }
        }
        let mut edges = vec![Vec::new(); count];
        for (input, output) in mapping.into_iter().enumerate() {
            if let Some(output) = output {
                edges[output].push((input, 1.0));
            }
        }
        super::higher::linear_operation(x, out, output_shape, edges)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
