//! Differentiable image resampling, padding, and patch transforms.
use super::{Module, checked_elements};
use crate::{Error, Result, Tensor};
mod constant;
mod interpolation;
mod resize;
pub use interpolation::{InterpolationOptions, interpolate_with_options};

// Reuse last-axis spans across all output rows without a per-pixel index table.
fn padded_rows<T: Copy>(src: &[T], rows: &[usize], cols: &[usize], dst: &mut [T]) {
    let mut spans = Vec::new();
    let mut start = cols[0];
    let mut end = start + 1;
    for &col in &cols[1..] {
        if col != end {
            spans.push(start..end);
            start = col;
        }
        end = col + 1;
    }
    spans.push(start..end);
    let out = dst.chunks_exact_mut(cols.len());
    let mut left = 0;
    for span in &spans {
        let right = cols.len() - left - span.len();
        if left <= 4 && right <= 4 {
            let (prefix, tail) = cols.split_at(left);
            let suffix = &tail[span.len()..];
            for (&base, row) in rows.iter().zip(out) {
                let (lo, body) = row.split_at_mut(left);
                let (body, hi) = body.split_at_mut(span.len());
                body.copy_from_slice(&src[base + span.start..base + span.end]);
                for (d, &i) in lo.iter_mut().zip(prefix) {
                    *d = src[base + i];
                }
                for (d, &i) in hi.iter_mut().zip(suffix) {
                    *d = src[base + i];
                }
            }
            return;
        }
        left += span.len();
    }
    for (&base, row) in rows.iter().zip(out) {
        let mut offset = 0;
        for span in &spans {
            row[offset..][..span.len()].copy_from_slice(&src[base + span.start..base + span.end]);
            offset += span.len();
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum PaddingMode {
    Constant(f64),
    Reflect,
    Replicate,
    Circular,
}
/// Validated mapping for a padded axis. Reflect and replicate keep the original borders.
#[derive(Clone, Copy, Debug)]
pub struct PaddingAxis {
    pub output: usize,
    pub start: usize,
    pub extent: usize,
    pub left: isize,
}

impl PaddingMode {
    pub fn axis_layout(self, size: usize, lo: isize, hi: isize) -> Result<PaddingAxis> {
        if matches!(self, PaddingMode::Replicate | PaddingMode::Reflect) {
            if size == 0
                || (matches!(self, PaddingMode::Reflect)
                    && (lo as i128 >= size as i128 || hi as i128 >= size as i128))
            {
                return Err(Error::InvalidShape(
                    "invalid source dimension or reflection extent".into(),
                ));
            }
            let output = usize::try_from(size as i128 + lo as i128 + hi as i128)
                .map_err(|_| Error::InvalidShape("invalid padding output size".into()))?;
            if output == 0 {
                return Err(Error::InvalidShape(
                    "reflection and replication require positive output dimensions".into(),
                ));
            }
            return Ok(PaddingAxis {
                output,
                start: 0,
                extent: size,
                left: lo,
            });
        }
        let start = lo.unsigned_abs() * usize::from(lo < 0);
        let end = hi.unsigned_abs() * usize::from(hi < 0);
        let dim = size
            .checked_sub(start)
            .and_then(|d| d.checked_sub(end))
            .ok_or_else(|| Error::InvalidShape("negative padding crops beyond input".into()))?;
        let left = lo.max(0);
        let right = if hi > 0 { hi as usize } else { 0 };
        if matches!(self, PaddingMode::Circular) && (left as usize > dim || right > dim) {
            return Err(Error::InvalidArgument(
                "circular padding cannot wrap more than once".into(),
            ));
        }
        let output = dim
            .checked_add(left as usize)
            .and_then(|d| d.checked_add(right))
            .ok_or_else(|| Error::InvalidShape("padding output overflows".into()))?;
        Ok(PaddingAxis {
            output,
            start,
            extent: dim,
            left,
        })
    }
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
    if matches!(mode, PaddingMode::Reflect | PaddingMode::Replicate)
        && shape.len() > padding.len() / 2
        && shape[shape.len() - padding.len() / 2 - 1] == 0
    {
        return Err(Error::InvalidShape(
            "reflection and replication require nonempty channels".into(),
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
        let layout = mode.axis_layout(shape[a], lo, hi)?;
        starts[a] = layout.start;
        cropped[a] = layout.extent;
        left[a] = layout.left;
        output[a] = layout.output;
    }
    if let PaddingMode::Constant(fill) = mode {
        return constant::pad(input, output, &starts, &left, &cropped, fill, padding);
    }
    let count = checked_elements(&output)?;
    if count == 0 || shape.is_empty() {
        return input.take_map((0..count).collect(), output);
    }
    let last = shape.len() - 1;
    let indices = |axis: usize| {
        let n = cropped[axis] as i128;
        (0..output[axis])
            .map(|q| {
                let p = q as i128 - left[axis] as i128;
                let mapped = if (0..n).contains(&p) {
                    p
                } else {
                    match mode {
                        PaddingMode::Constant(_) => unreachable!(),
                        PaddingMode::Replicate => p.clamp(0, n - 1),
                        PaddingMode::Circular => p.rem_euclid(n),
                        PaddingMode::Reflect => {
                            if p < 0 {
                                -p
                            } else {
                                2 * (n - 1) - p
                            }
                        }
                    }
                };
                starts[axis] + mapped as usize
            })
            .collect::<Vec<_>>()
    };
    let mut rows = vec![0];
    for (axis, &width) in shape.iter().enumerate().take(last) {
        let offsets = indices(axis);
        let mut next = Vec::with_capacity(rows.len() * offsets.len());
        for r in rows {
            next.extend(offsets.iter().map(|&c| r * width + c));
        }
        rows = next;
    }
    for base in &mut rows {
        *base *= shape[last];
    }
    let cols = indices(last);
    if !crate::is_grad_enabled() || !input.requires_grad() {
        match input.dtype() {
            crate::DType::F32 => {
                return Tensor::cpu_f32_destination(output, |out| {
                    input.with_f32_data(|src| padded_rows(src, &rows, &cols, out))
                });
            }
            crate::DType::F64 => {
                return Tensor::new(
                    input.with_f64_data(|src| {
                        let mut out = vec![0.; rows.len() * cols.len()];
                        padded_rows(src, &rows, &cols, &mut out);
                        out
                    }),
                    output,
                );
            }
            _ => {}
        }
    }
    let mut map = Vec::with_capacity(count);
    for r in rows {
        map.extend(cols.iter().map(|&c| r + c));
    }
    input.take_map(map, output)
}

#[derive(Clone, Copy, Debug)]
pub enum InterpolationMode {
    Area,
    /// OpenCV-style 2-D pixel coverage. Unlike Area, border pixels may have fractional weights.
    InterArea,
    Nearest,
    NearestExact,
    Linear,
    Bilinear,
    Trilinear,
    Bicubic,
    /// Windowed sinc resampling for 2-D images with antialiasing.
    Lanczos,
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

impl InterpolationMode {
    /// Normalized source indices and coefficients for one spatial axis.
    pub fn axis_weights(
        self,
        source: usize,
        target: usize,
        align_corners: bool,
        antialias: bool,
    ) -> Result<Vec<Vec<(usize, f64)>>> {
        self.axis_weights_scaled(source, target, align_corners, antialias, None)
    }

    /// Build one axis of an inter-area image filter. The two spatial axes
    /// share the expanding policy when either scale exceeds one.
    pub fn inter_area_weights(
        source: usize,
        target: usize,
        scale: Option<f64>,
        growing: bool,
    ) -> Result<Vec<Vec<(usize, f64)>>> {
        if source == 0
            || target == 0
            || target > isize::MAX as usize / 32
            || scale.is_some_and(|f| {
                !f.is_finite() || f <= 0. || (source as f64 * f).floor() as usize != target
            })
        {
            return Err(Error::InvalidShape("invalid inter-area axis".into()));
        }
        Ok(interpolation::inter_area(
            source,
            target,
            scale.unwrap_or(target as f64 / source as f64),
            growing,
        ))
    }

    /// Axis coefficients for a requested output extent and an optional original
    /// scale factor. Pass None to derive the coordinates from the final size.
    pub fn axis_weights_scaled(
        self,
        source: usize,
        target: usize,
        align_corners: bool,
        antialias: bool,
        factor: Option<f64>,
    ) -> Result<Vec<Vec<(usize, f64)>>> {
        if source == 0
            || target == 0
            || factor.is_some_and(|f| {
                !f.is_finite() || f <= 0. || (source as f64 * f).floor() as usize != target
            })
            || source > isize::MAX as usize / 2
            || target > isize::MAX as usize / 32
        {
            return Err(Error::InvalidShape("invalid interpolation axis".into()));
        }
        let scale = if align_corners && !matches!(self, Self::Nearest | Self::NearestExact) {
            if target > 1 {
                (source - 1) as f64 / (target - 1) as f64
            } else {
                0.
            }
        } else {
            factor.map_or_else(|| source as f64 / target as f64, f64::recip)
        };
        if matches!(self, Self::Lanczos) && (!antialias || align_corners) {
            return Err(Error::InvalidArgument(
                "Lanczos requires antialiasing and unaligned corners".into(),
            ));
        }
        if !antialias {
            let (n, out) = (source, target);
            let mut filters = Vec::with_capacity(target);
            for p in 0..target {
                let options = match self {
                    InterpolationMode::Nearest => vec![(
                        factor
                            .map_or_else(
                                || (p as u128 * n as u128 / out as u128) as usize,
                                |f| (p as f32 * f.recip() as f32) as usize,
                            )
                            .min(n - 1),
                        1.0,
                    )],
                    InterpolationMode::NearestExact => vec![(
                        factor
                            .map_or_else(
                                || ((p as f64 + 0.5) * n as f64 / out as f64).floor() as usize,
                                |f| ((p as f32 + 0.5) * f.recip() as f32) as usize,
                            )
                            .min(n - 1),
                        1.0,
                    )],
                    InterpolationMode::InterArea => {
                        return Err(Error::InvalidArgument(
                            "inter-area weights require both spatial axes".into(),
                        ));
                    }
                    InterpolationMode::Area => {
                        let start = (p as u128 * n as u128 / out as u128) as usize;
                        let end = ((p as u128 + 1) * n as u128).div_ceil(out as u128) as usize;
                        let w = 1. / (end - start) as f64;
                        (start..end).map(|i| (i, w)).collect()
                    }
                    _ => {
                        let location =
                            if n == out && factor.is_none() && !matches!(self, Self::Bicubic) {
                                p as f64
                            } else if align_corners {
                                p as f64 * scale
                            } else {
                                (p as f64 + 0.5) * scale - 0.5
                            };
                        if matches!(self, InterpolationMode::Bicubic) {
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

                filters.push(options);
            }
            return Ok(filters);
        }
        let radius = match self {
            InterpolationMode::Bilinear => 1.,
            InterpolationMode::Bicubic => 2.,
            InterpolationMode::Lanczos => 3.,
            _ => {
                return Err(Error::InvalidArgument(
                    "antialias requires bilinear, bicubic or Lanczos interpolation".into(),
                ));
            }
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
                let w = match self {
                    Self::Bilinear => (1.0 - distance.abs()).max(0.0),
                    Self::Bicubic => cubic_filter(distance, -0.5),
                    Self::Lanczos => interpolation::lanczos(distance),
                    _ => unreachable!(),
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
        Ok(filters)
    }
}

/// Antialiased bilinear, bicubic or Lanczos resampling of a floating NCHW image.
/// Each separable filter is normalized over the available input pixels at the border.
pub fn interpolate_antialias(
    input: &Tensor,
    size: [usize; 2],
    mode: InterpolationMode,
    align_corners: bool,
) -> Result<Tensor> {
    resample(input, &size, mode, align_corners, true, None)
}

fn separable_2d(
    input: &Tensor,
    size: &[usize],
    mode: InterpolationMode,
    align_corners: bool,
    factors: Option<&[f64]>,
) -> Result<Tensor> {
    let spatial = &input.shape()[2..];
    let inter_area = matches!(mode, InterpolationMode::InterArea);
    let factor = |i: usize| factors.map_or_else(|| size[i] as f64 / spatial[i] as f64, |f| f[i]);
    let growing = inter_area && (0..2).any(|i| factor(i) > 1.);
    let dtype = input.dtype();
    let mut result = if matches!(dtype, crate::DType::BF16 | crate::DType::F16) {
        input.to_dtype(crate::DType::F32)?
    } else {
        input.clone()
    };
    for (axis, target) in [(3, size[1]), (2, size[0])] {
        let mut shape = result.shape();
        let source = shape[axis];
        let track = crate::is_grad_enabled() && result.requires_grad();
        let scaled = factor(axis - 2) != 1.;
        let copy = source == target && (!growing || spatial == size || !scaled);
        // On rounded unchanged axes, PyTorch skips the antialias forward pass
        // but still uses the explicit scale when building its backward filter.
        if copy && (!track || inter_area || !scaled || align_corners) {
            continue;
        }
        let stride: usize = shape[axis + 1..].iter().product();
        shape[axis] = target;
        let count = checked_elements(&shape)?;
        if count == 0 {
            result = result.reshape(&shape)?;
            continue;
        }
        let filters = if inter_area {
            interpolation::inter_area(source, target, factor(axis - 2), growing)
        } else {
            mode.axis_weights_scaled(
                source,
                target,
                align_corners,
                true,
                factors.map(|f| f[axis - 2]),
            )?
        };
        if !track && result.dtype() == crate::DType::F32 {
            result = Tensor::cpu_f32_destination(shape, |out| {
                result.with_f32_data(|v| resize::filter(v, source, stride, &filters, out))
            })?;
            continue;
        }
        let data = result.data();
        let mut values = Vec::with_capacity(count);
        let mut edges = Vec::with_capacity(if track { count } else { 0 });
        for group in (0..data.len()).step_by(source * stride) {
            for taps in &filters {
                for base in group..group + stride {
                    let indices = taps.iter().map(|&(j, w)| (base + j * stride, w));
                    values.push(if copy {
                        data[values.len()]
                    } else {
                        indices.clone().map(|(j, w)| data[j] * w).sum()
                    });
                    if track {
                        edges.push(indices.collect());
                    }
                }
            }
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
    resample(input, output_size, mode, align_corners, false, None)
}

fn resample(
    input: &Tensor,
    output_size: &[usize],
    mode: InterpolationMode,
    align_corners: bool,
    antialias: bool,
    factors: Option<&[f64]>,
) -> Result<Tensor> {
    if !input.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "interpolation requires a floating tensor".into(),
        ));
    }
    let s = input.shape();
    let d = output_size.len();
    if !(1..=3).contains(&d) || s.len() != d + 2 || s[1..].contains(&0) || output_size.contains(&0)
    {
        return Err(Error::InvalidShape(
            "interpolation requires positive channel and spatial dimensions".into(),
        ));
    }
    let expected = match mode {
        InterpolationMode::Linear => Some(1),
        InterpolationMode::Bilinear
        | InterpolationMode::Bicubic
        | InterpolationMode::InterArea
        | InterpolationMode::Lanczos => Some(2),
        InterpolationMode::Trilinear => Some(3),
        _ => None,
    };
    if expected.is_some_and(|n| n != d) {
        return Err(Error::InvalidArgument(
            "interpolation mode and spatial rank disagree".into(),
        ));
    }
    if antialias
        && !matches!(
            mode,
            InterpolationMode::Bilinear | InterpolationMode::Bicubic | InterpolationMode::Lanczos
        )
    {
        return Err(Error::InvalidArgument(
            "antialias requires bilinear, bicubic or Lanczos interpolation".into(),
        ));
    }
    if matches!(mode, InterpolationMode::Lanczos) && (!antialias || align_corners) {
        return Err(Error::InvalidArgument(
            "Lanczos requires antialiasing and unaligned corners".into(),
        ));
    }
    if matches!(mode, InterpolationMode::InterArea) && align_corners {
        return Err(Error::InvalidArgument(
            "inter-area does not align corners".into(),
        ));
    }
    if matches!(mode, InterpolationMode::Area) {
        return super::AdaptivePoolNd::new(output_size.to_vec(), false)?.forward(input);
    }
    let mut output_shape = s[..2].to_vec();
    output_shape.extend(output_size);
    let count = checked_elements(&output_shape)?;
    if count == 0 {
        return input.take_map(Vec::new(), output_shape);
    }
    if antialias || matches!(mode, InterpolationMode::InterArea) {
        return separable_2d(input, output_size, mode, align_corners, factors);
    }
    let ni: usize = s[2..].iter().product();
    let no: usize = output_size.iter().product();
    let track = crate::is_grad_enabled() && input.requires_grad();
    if !track
        && input.dtype() == crate::DType::F32
        && !align_corners
        && matches!(
            mode,
            InterpolationMode::Bilinear
                | InterpolationMode::Nearest
                | InterpolationMode::NearestExact
        )
        && d == 2
        && factors.is_none_or(|f| f == [2., 2.])
        && output_size[0] == s[2].saturating_mul(2)
        && output_size[1] == s[3].saturating_mul(2)
    {
        return Tensor::cpu_f32_destination(output_shape, |out| {
            input.with_f32_data(|v| {
                resize::double(
                    v,
                    s[2],
                    s[3],
                    matches!(mode, InterpolationMode::Bilinear),
                    out,
                )
            })
        });
    }
    if matches!(
        mode,
        InterpolationMode::Nearest | InterpolationMode::NearestExact
    ) {
        return interpolation::nearest(
            input,
            output_shape,
            factors,
            matches!(mode, InterpolationMode::NearestExact),
        );
    }
    let x = input.data();
    let mut y = vec![0.0; count];
    let filters = output_size
        .iter()
        .enumerate()
        .map(|(a, &target)| {
            mode.axis_weights_scaled(
                s[a + 2],
                target,
                align_corners,
                false,
                factors
                    .filter(|_| target != s[a + 2] || matches!(mode, InterpolationMode::Bicubic))
                    .map(|f| f[a]),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut edges = Vec::with_capacity(if track { count } else { 0 });
    if !track && matches!(mode, InterpolationMode::Bilinear) {
        let width = s[3];
        for (src, dst) in x.chunks_exact(ni).zip(y.chunks_exact_mut(no)) {
            for (out, ys) in dst.chunks_exact_mut(output_size[1]).zip(&filters[0]) {
                let [(a, wa), (b, wb)] = ys[..] else {
                    unreachable!()
                };
                let upper = &src[a * width..(a + 1) * width];
                let lower = &src[b * width..(b + 1) * width];
                for (pixel, xs) in out.iter_mut().zip(&filters[1]) {
                    let [(l, wl), (r, wr)] = xs[..] else {
                        unreachable!()
                    };
                    *pixel = 0.
                        + wl * wa * upper[l]
                        + wr * wa * upper[r]
                        + wl * wb * lower[l]
                        + wr * wb * lower[r];
                }
            }
        }
        return super::higher::linear_operation(input, y, output_shape, edges);
    }
    let mut row = Vec::with_capacity(16);
    // One stencil per spatial point, reused across every batch and channel.
    for point in 0..no {
        row.clear();
        let mut index = point;
        let mut choices = [&[][..]; 3];
        let mut combinations = 1;
        for a in (0..d).rev() {
            choices[a] = filters[a][index % output_size[a]].as_slice();
            combinations *= choices[a].len();
            index /= output_size[a];
        }
        for mut combination in 0..combinations {
            let mut offset = 0;
            let mut stride = 1;
            let mut weight = 1.;
            for a in (0..d).rev() {
                let (idx, coefficient) = choices[a][combination % choices[a].len()];
                combination /= choices[a].len();
                offset += idx * stride;
                stride *= s[a + 2];
                weight *= coefficient;
            }
            row.push((offset, weight));
        }
        for (plane, out) in y.chunks_exact_mut(no).enumerate() {
            let base = plane * ni;
            let mut value = 0.;
            for &(i, w) in &row {
                value += w * x[base + i];
            }
            out[point] = value;
        }
        if track {
            edges.push(row.clone());
        }
    }
    if track {
        for plane in 1..count / no {
            for point in 0..no {
                let stencil = edges[point]
                    .iter()
                    .map(|&(i, w)| (plane * ni + i, w))
                    .collect();
                edges.push(stencil);
            }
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
    pub fn factor(&self) -> usize {
        self.factor
    }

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
    pub fn factor(&self) -> usize {
        self.factor
    }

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
    /// Spatial grid of sliding windows for an input of height h and width w.
    pub fn out_dims(&self, h: usize, w: usize) -> Result<[usize; 2]> {
        self.validate()?;
        let mut out = [0; 2];
        for (a, n) in [h, w].into_iter().enumerate() {
            let effective = (self.kernel_size[a] as u128 - 1) * self.dilation[a] as u128 + 1;
            let padded = n as u128 + 2 * self.padding[a] as u128;
            if padded < effective {
                return Err(Error::InvalidShape(
                    "unfold kernel exceeds padded input".into(),
                ));
            }
            let dim = (padded - effective) / self.stride[a] as u128 + 1;
            if dim > usize::MAX as u128 {
                return Err(Error::InvalidShape("unfold output overflows".into()));
            }
            out[a] = dim as usize;
        }
        Ok(out)
    }
}
// One valid horizontal span per window row, shared across all N*C planes.
struct PatchRows {
    image: usize,
    columns: usize,
    stride: usize,
    spans: Vec<(usize, usize, usize)>,
}

impl PatchRows {
    fn new(
        u: Unfold,
        [h, w]: [usize; 2],
        [oh, ow]: [usize; 2],
        image: usize,
        columns: usize,
    ) -> Self {
        let [sy, sx] = u.stride;
        let [py, px] = u.padding.map(|v| v as u128);
        let [dy, dx] = u.dilation.map(|v| v as u128);
        let mut spans = Vec::new();
        if image != 0 && columns != 0 {
            let planes = image / (h * w);
            let pitch = columns / planes;
            for ky in 0..u.kernel_size[0] {
                for kx in 0..u.kernel_size[1] {
                    let offset = kx as u128 * dx;
                    let start = px.saturating_sub(offset).div_ceil(sx as u128);
                    let end = (px + w as u128)
                        .saturating_sub(offset)
                        .div_ceil(sx as u128)
                        .min(ow as u128);
                    if start >= end {
                        continue;
                    }
                    let ix = (start * sx as u128 + offset - px) as usize;
                    let base = (ky * u.kernel_size[1] + kx) * oh;
                    for oy in 0..oh {
                        let iy = ky as u128 * dy + oy as u128 * sy as u128;
                        if iy >= py && iy < py + h as u128 {
                            spans.push((
                                (iy - py) as usize * w + ix,
                                (base + oy) * ow + start as usize,
                                (end - start) as usize,
                            ));
                        }
                    }
                }
            }
            return Self {
                image: h * w,
                columns: pitch,
                stride: sx,
                spans,
            };
        }
        Self {
            image: 1,
            columns: 1,
            stride: sx,
            spans,
        }
    }

    fn gather<T: Copy + Default>(&self, input: &[T], size: usize) -> Vec<T> {
        let mut out = vec![T::default(); size];
        for (src, dst) in input
            .chunks_exact(self.image)
            .zip(out.chunks_exact_mut(self.columns))
        {
            for &(i, j, len) in &self.spans {
                let row = &mut dst[j..j + len];
                if self.stride == 1 {
                    row.copy_from_slice(&src[i..i + len]);
                } else {
                    for (v, &x) in row.iter_mut().zip(src[i..].iter().step_by(self.stride)) {
                        *v = x;
                    }
                }
            }
        }
        out
    }

    fn scatter<T: Copy + Into<f64>>(&self, input: &[T], size: usize) -> Vec<f64> {
        let mut out = vec![0.; size];
        for (src, dst) in input
            .chunks_exact(self.columns)
            .zip(out.chunks_exact_mut(self.image))
        {
            for &(i, j, len) in &self.spans {
                let row = &src[j..j + len];
                if self.stride == 1 {
                    for (v, &x) in dst[i..i + len].iter_mut().zip(row) {
                        *v += x.into();
                    }
                } else {
                    for (v, &x) in dst[i..].iter_mut().step_by(self.stride).zip(row) {
                        *v += x.into();
                    }
                }
            }
        }
        out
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
        let size = x.numel();
        let adjoint = Fold {
            output_size: [s[2], s[3]],
            options: *self,
        };
        let plan = PatchRows::new(*self, adjoint.output_size, [oh, ow], size, count);
        let reverse = move |g: &Tensor| Ok(vec![adjoint.forward(g)?]);
        match x.dtype() {
            crate::DType::I64 => Tensor::from_i64(plan.gather(&x.data_i64()?, count), output_shape),
            crate::DType::Bool => {
                Tensor::from_bool(plan.gather(&x.data_bool()?, count), output_shape)
            }
            crate::DType::F32 => {
                let values = x.with_f32_data(|data| plan.gather(data, count));
                Tensor::operation_f32_with_graph(
                    values,
                    output_shape,
                    vec![x.clone()],
                    move |g| Ok(vec![plan.scatter(g, size)]),
                    reverse,
                )
            }
            _ => {
                let values = x.with_f64_data(|data| plan.gather(data, count));
                Tensor::operation_with_graph(
                    values,
                    output_shape,
                    vec![x.clone()],
                    move |g| Ok(vec![plan.scatter(g, size)]),
                    reverse,
                )
            }
        }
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
        if s.len() != 3 || !s[1].is_multiple_of(kernel) || oh.checked_mul(ow) != Some(s[2]) {
            return Err(Error::InvalidShape(
                "fold patch dimensions mismatch output/kernel".into(),
            ));
        }
        let channels = s[1] / kernel;
        let output_shape = vec![s[0], channels, self.output_size[0], self.output_size[1]];
        let count = checked_elements(&output_shape)?;
        let size = x.numel();
        let adjoint = self.options;
        let plan = PatchRows::new(adjoint, self.output_size, [oh, ow], count, size);
        let out = if x.dtype() == crate::DType::F32 {
            x.with_f32_data(|data| plan.scatter(data, count))
        } else {
            x.with_f64_data(|data| plan.scatter(data, count))
        };
        Tensor::operation_with_graph(
            out,
            output_shape,
            vec![x.clone()],
            move |g| Ok(vec![plan.gather(g, size)]),
            move |g| Ok(vec![adjoint.forward(g)?]),
        )
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
