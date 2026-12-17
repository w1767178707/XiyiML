use super::*;
use std::mem::{Discriminant, discriminant};
use xiyiml::nn::InterpolationMode;

#[derive(Debug, PartialEq, Eq)]
struct Key {
    source: usize,
    target: usize,
    mode: Discriminant<InterpolationMode>,
    align: bool,
    aa: bool,
    reverse: bool,
}

#[derive(Debug, Default)]
pub(super) struct Filters(Vec<(Key, Buffer)>);

impl Gpu {
    // The table depends only on two axis lengths. Channels, batches and repeated
    // graph nodes share the same coefficients. Transposed rows avoid scatter races.
    fn filter(&self, key: Key, mode: InterpolationMode) -> Result<Buffer> {
        let mut cache = self.0.filters.lock().map_err(backend)?;
        if let Some(i) = cache.0.iter().position(|(other, _)| other == &key) {
            cache.0.swap(i, 0);
            return Ok(cache.0[0].1.clone());
        }
        let Key {
            source,
            target,
            align,
            aa,
            reverse,
            ..
        } = key;
        let rows = if reverse { source } else { target };
        self.bytes(&[rows + 1 + 2 * target])?;
        let filters = mode.axis_weights(source, target, align, aa)?;
        let words = rows + 1 + 2 * filters.iter().map(Vec::len).sum::<usize>();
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
                table[offset + 1] = (w as f32).to_bits();
                cursor[row] += 2;
            }
        }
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
    /// Resize [N,C,spatial...] with one to three spatial axes.
    pub fn interpolate(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align_corners: bool,
    ) -> Result<Self> {
        self.resize_impl(size, mode, align_corners, false, None)
    }

    pub fn interpolate_vjp(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.resize_impl(size, mode, align_corners, false, Some(grad))
    }

    pub fn interpolate_antialias(
        &self,
        size: [usize; 2],
        mode: InterpolationMode,
        align_corners: bool,
    ) -> Result<Self> {
        self.resize_impl(&size, mode, align_corners, true, None)
    }

    pub fn interpolate_antialias_vjp(
        &self,
        size: [usize; 2],
        mode: InterpolationMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.resize_impl(&size, mode, align_corners, true, Some(grad))
    }

    fn resize_impl(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align: bool,
        aa: bool,
        grad: Option<&Self>,
    ) -> Result<Self> {
        use InterpolationMode::*;
        let gpu = &self.gpu;
        let valid = match mode {
            Nearest | NearestExact | Area => !aa && (1..=3).contains(&size.len()),
            Linear => !aa && size.len() == 1,
            Bilinear | Bicubic => size.len() == 2,
            Trilinear => !aa && size.len() == 3,
        };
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
        let mut axes: Vec<_> = (2..shape.len())
            .rev()
            .filter(|&i| self.shape[i] != shape[i])
            .collect();
        if axes.is_empty() {
            return Ok(grad.unwrap_or(self).clone());
        }
        if !aa {
            axes.sort_by_key(|&i| shape[i] > self.shape[i]);
        }
        if reverse {
            axes.reverse();
        }
        let filter_key = |axis: usize| Key {
            source: self.shape[axis],
            target: shape[axis],
            mode: discriminant(&mode),
            align,
            aa,
            reverse,
        };
        if !aa
            && shape.len() == 4
            && axes.len() == 2
            && matches!(mode, Nearest | NearestExact | Bilinear)
            && (!reverse || (shape[2] <= 2 * self.shape[2] && shape[3] <= 2 * self.shape[3]))
        {
            let x = grad.unwrap_or(self);
            let y = gpu.allocate(if reverse { self.shape() } else { &shape })?;
            let tx = gpu.filter(filter_key(3), mode)?;
            let ty = gpu.filter(filter_key(2), mode)?;
            let count = y.numel() as u32;
            let groups = count.div_ceil(256);
            let cfg = [
                count,
                x.shape[3] as u32,
                x.shape[2] as u32,
                y.shape[3] as u32,
                y.shape[2] as u32,
                (axes[0] == 2) as u32,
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
            for axis in axes {
                let key = filter_key(axis);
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
