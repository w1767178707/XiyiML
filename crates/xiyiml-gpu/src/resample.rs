use super::*;
use std::mem::{Discriminant, discriminant};
use xiyiml::nn::{InterpolationMode, InterpolationOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Key {
    source: usize,
    target: usize,
    mode: Discriminant<InterpolationMode>,
    scale_bits: Option<u64>,
    growing: bool,
    align: bool,
    aa: bool,
    reverse: bool,
    double: bool,
}

pub(super) fn valid_resize(mode: InterpolationMode, align: bool, aa: bool, dims: usize) -> bool {
    use InterpolationMode::*;
    match mode {
        Nearest | NearestExact | Area => !aa && (1..=3).contains(&dims),
        Linear => !aa && dims == 1,
        Bilinear | Bicubic => dims == 2,
        Lanczos => aa && !align && dims == 2,
        InterArea => !align && !aa && dims == 2,
        Trilinear => !aa && dims == 3,
    }
}

pub(super) fn resize_axes(
    input: &[usize],
    shape: &[usize],
    mode: InterpolationMode,
    align: bool,
    aa: bool,
    factors: Option<&[f64]>,
    reverse: bool,
) -> Vec<(usize, Key)> {
    use InterpolationMode::*;
    let size = &shape[2..];
    let same = shape == input;
    let growing = matches!(mode, InterArea)
        && (0..size.len()).any(|i| factors.map_or_else(|| size[i] > input[i + 2], |v| v[i] > 1.));
    // CUDA nearest-2D copies unchanged axes in forward. In backward it
    // only short-circuits a fully unchanged image. An explicit noninteger
    // scale can still move coordinates on axes whose lengths rounded down.
    let use_scale = match mode {
        Nearest | NearestExact => size.len() != 2 || (reverse && !same),
        InterArea => growing && !same,
        _ => !align && (!same || (aa && !reverse)),
    };
    let mut axes: Vec<_> = (2..shape.len())
        .rev()
        .filter(|&i| input[i] != shape[i] || (use_scale && factors.is_some_and(|v| v[i - 2] != 1.)))
        .collect();
    if !aa && !matches!(mode, InterArea) {
        axes.sort_by_key(|&i| shape[i] > input[i]);
    }
    if reverse {
        axes.reverse();
    }
    axes.into_iter()
        .map(|axis| {
            (
                axis,
                Key {
                    source: input[axis],
                    target: shape[axis],
                    mode: discriminant(&mode),
                    scale_bits: factors.map(|v| v[axis - 2].to_bits()),
                    growing,
                    align,
                    aa,
                    reverse,
                    double: false,
                },
            )
        })
        .collect()
}

impl Key {
    pub(super) fn double(self) -> Self {
        Self {
            double: true,
            ..self
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Filters(Vec<(Key, Buffer)>);

impl Gpu {
    fn filter_table(&self, key: &Key, mode: InterpolationMode) -> Result<Vec<u32>> {
        let Key {
            source,
            target,
            align,
            aa,
            reverse,
            ..
        } = *key;
        let rows = if reverse { source } else { target };
        self.bytes(&[rows + 1 + 2 * target])?;
        let factor = key.scale_bits.map(f64::from_bits);
        if matches!(
            mode,
            InterpolationMode::Nearest | InterpolationMode::NearestExact
        ) {
            // CUDA computes reverse row bounds independently with ceilf. At
            // F32 boundaries the result can differ from transposing floorf.
            // Each output contributes one unit weight, so write CSR directly.
            let half = if matches!(mode, InterpolationMode::NearestExact) {
                0.5
            } else {
                0.
            };
            let scale = factor.unwrap_or(target as f64 / source as f64) as f32;
            let inv = factor.map_or(source as f64 / target as f64, f64::recip) as f32;
            let weights = (rows + 1 + 2 * target).next_multiple_of(2);
            if key.double {
                self.bytes(&[weights + 2])?;
            }
            let mut table = Vec::with_capacity(rows + 1 + 2 * target);
            for i in 0..=rows {
                let first = if reverse {
                    (((i as f32 * scale - half).ceil()) as usize).min(target)
                } else {
                    i
                };
                table.push((rows + 1 + 2 * first) as u32);
            }
            for i in 0..target {
                let col = if reverse {
                    i
                } else {
                    (((i as f32 + half) * inv) as usize).min(source - 1)
                };
                table.extend([
                    col as u32,
                    if key.double {
                        (weights / 2) as u32
                    } else {
                        1f32.to_bits()
                    },
                ]);
            }
            if key.double {
                table.resize(weights, 0);
                table.extend_from_slice(bytemuck::cast_slice(&[1f64]));
            }
            return Ok(table);
        }
        let filters = if matches!(mode, InterpolationMode::InterArea) {
            InterpolationMode::inter_area_weights(source, target, factor, key.growing)?
        } else {
            mode.axis_weights_scaled(source, target, align, aa, factor)?
        };
        let count = filters.iter().map(Vec::len).sum::<usize>();
        let mut words = rows + 1 + 2 * count;
        // F64 uses a second read-only view of the same allocation. Its weights
        // start at an eight-byte boundary after the integer CSR records.
        let mut weights = words.next_multiple_of(2);
        if key.double {
            words = weights + 2 * count;
        }
        self.bytes(&[words])?;
        let mut table = vec![0u32; words];
        table[0] = (rows + 1) as u32;
        for (out, taps) in filters.iter().enumerate() {
            for &(idx, _) in taps {
                let row = if reverse { idx } else { out };
                table[row + 1] += 2;
            }
        }
        for i in 1..=rows {
            table[i] += table[i - 1];
        }
        let mut cursor = table[..rows].to_vec();
        for (out, taps) in filters.into_iter().enumerate() {
            for (idx, w) in taps {
                let (row, col) = if reverse { (idx, out) } else { (out, idx) };
                let offset = cursor[row] as usize;
                table[offset] = col as u32;
                if key.double {
                    table[offset + 1] = (weights / 2) as u32;
                    table[weights..weights + 2].copy_from_slice(bytemuck::cast_slice(&[w]));
                    weights += 2;
                } else {
                    table[offset + 1] = (w as f32).to_bits();
                }
                cursor[row] += 2;
            }
        }
        Ok(table)
    }

    // Cache by axis lengths and coordinate mapping. Channels, batches and repeated
    // graph nodes share the same coefficients. Transposed rows avoid scatter races.
    pub(super) fn filter(&self, key: Key, mode: InterpolationMode) -> Result<Buffer> {
        let mut cache = self.0.filters.lock().map_err(backend)?;
        if let Some(i) = cache.0.iter().position(|(other, _)| other == &key) {
            cache.0.swap(i, 0);
            return Ok(cache.0[0].1.clone());
        }
        let table = self.filter_table(&key, mode)?;
        let buffer = self.init(&table, Usage::STORAGE);
        const LIMIT: u64 = 8 * 1024 * 1024;
        if buffer.size() <= LIMIT {
            let mut used = buffer.size();
            cache.0.retain(|(_, b)| {
                if used + b.size() > LIMIT {
                    return false;
                }
                used += b.size();
                true
            });
            cache.0.truncate(15);
            cache.0.insert(0, (key, buffer.clone()));
        }
        Ok(buffer)
    }
}

impl GpuTensor {
    /// Resize using explicit extents or per-axis scale factors.
    pub fn interpolate_with_options(&self, options: &InterpolationOptions) -> Result<Self> {
        self.resize_options(options, None)
    }
    pub fn interpolate_with_options_vjp(
        &self,
        options: &InterpolationOptions,
        grad: &Self,
    ) -> Result<Self> {
        self.resize_options(options, Some(grad))
    }
    fn resize_options(&self, options: &InterpolationOptions, grad: Option<&Self>) -> Result<Self> {
        let (size, factors) = options.resolve(self.shape())?;
        self.resize_impl(
            &size,
            options.mode,
            options.align_corners.unwrap_or(false),
            options.antialias,
            factors.as_deref(),
            grad,
        )
    }
    /// Resize [N,C,spatial...] with one to three spatial axes.
    pub fn interpolate(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align_corners: bool,
    ) -> Result<Self> {
        self.resize_impl(size, mode, align_corners, false, None, None)
    }

    pub fn interpolate_vjp(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.resize_impl(size, mode, align_corners, false, None, Some(grad))
    }

    pub fn interpolate_antialias(
        &self,
        size: [usize; 2],
        mode: InterpolationMode,
        align_corners: bool,
    ) -> Result<Self> {
        self.resize_impl(&size, mode, align_corners, true, None, None)
    }

    pub fn interpolate_antialias_vjp(
        &self,
        size: [usize; 2],
        mode: InterpolationMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.resize_impl(&size, mode, align_corners, true, None, Some(grad))
    }

    fn resize_impl(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align: bool,
        aa: bool,
        factors: Option<&[f64]>,
        grad: Option<&Self>,
    ) -> Result<Self> {
        use InterpolationMode::*;
        let gpu = &self.gpu;
        let valid = valid_resize(mode, align, aa, size.len());
        if !valid || self.shape.len() != size.len() + 2 || self.tokens.is_some() {
            return Err(Error::InvalidShape(
                "incompatible interpolation mode, input or spatial rank".into(),
            ));
        }
        let mut shape = self.shape.clone();
        shape[2..].copy_from_slice(size);
        gpu.bytes(&shape)?;
        if let Some(g) = grad {
            gpu.check(g)?;
            if g.shape() != shape || g.tokens.is_some() {
                return Err(Error::InvalidShape(
                    "resize gradient must match the output".into(),
                ));
            }
        }
        if matches!(mode, Area) {
            let layer = xiyiml::nn::AdaptivePoolNd::new(size.to_vec(), false)?;
            return match grad {
                Some(g) => gpu.adaptive_pool_nd_backward(self, &layer, g),
                None => gpu.adaptive_pool_nd(self, &layer),
            };
        }
        let reverse = grad.is_some();
        if !aa
            && factors.is_none_or(|f| f == [2., 2.])
            && size.len() == 2
            && size[0] == 2 * self.shape[2]
            && size[1] == 2 * self.shape[3]
            && (matches!(mode, Nearest | NearestExact)
                || (matches!(mode, Bilinear) && !align && !reverse))
        {
            let x = grad.unwrap_or(self);
            let y = gpu.allocate(if reverse { self.shape() } else { &shape })?;
            let count = self.numel() as u32;
            let groups = count.div_ceil(128);
            let kind = if reverse {
                2
            } else {
                u32::from(matches!(mode, Bilinear))
            };
            gpu.record(|enc| {
                gpu.dispatch(
                    enc,
                    &gpu.0.resize_double,
                    &[count, self.shape[3] as u32, self.shape[2] as u32, kind],
                    &[&x.buffer, &y.buffer],
                    [groups.min(65535), groups.div_ceil(65535)],
                )
            })?;
            return Ok(y);
        }
        let axes = resize_axes(&self.shape, &shape, mode, align, aa, factors, reverse);
        if axes.is_empty() {
            return Ok(grad.unwrap_or(self).clone());
        }
        if !aa
            && shape.len() == 4
            && axes.len() == 2
            && matches!(mode, Nearest | NearestExact | Bilinear)
            && (!reverse || (shape[2] <= 2 * self.shape[2] && shape[3] <= 2 * self.shape[3]))
        {
            let x = grad.unwrap_or(self);
            let y = gpu.allocate(if reverse { self.shape() } else { &shape })?;
            let height_first = axes[0].0 == 2;
            let tx = gpu.filter(axes[height_first as usize].1, mode)?;
            let ty = gpu.filter(axes[(!height_first) as usize].1, mode)?;
            let count = y.numel() as u32;
            let groups = count.div_ceil(256);
            let cfg = [
                count,
                x.shape[3] as u32,
                x.shape[2] as u32,
                y.shape[3] as u32,
                y.shape[2] as u32,
                height_first as u32,
            ];
            gpu.record(|enc| {
                gpu.dispatch(
                    enc,
                    &gpu.0.resample_plane,
                    &cfg,
                    &[&x.buffer, &tx, &ty, &y.buffer],
                    [groups.min(65535), groups.div_ceil(65535)],
                )
            })?;
            return Ok(y);
        }
        gpu.segment(|| {
            let mut x = grad.unwrap_or(self).clone();
            for (axis, key) in axes {
                let mut dst = x.shape.clone();
                dst[axis] = if reverse { key.source } else { key.target };
                let y = gpu.allocate(&dst)?;
                let filters = gpu.filter(key, mode)?;
                let groups = (y.numel() as u32).div_ceil(256);
                let stride = dst[axis + 1..].iter().product::<usize>();
                gpu.record(|enc| {
                    gpu.dispatch(
                        enc,
                        &gpu.0.resample,
                        &[
                            y.numel() as u32,
                            x.shape[axis] as u32,
                            dst[axis] as u32,
                            stride as u32,
                        ],
                        &[&x.buffer, &filters, &y.buffer],
                        [groups.min(65535), groups.div_ceil(65535)],
                    )
                })?;
                x = y;
            }
            Ok(x)
        })
    }
}
