//! Compact transforms share layout validation and filter tables with F32.
use super::*;
use crate::accelerate::rearrange::{channel_layout, pixel_layout, unflatten_shape};
use xiyiml::nn::{AdaptivePoolNd, InterpolationMode, InterpolationOptions, PaddingMode};

impl GpuTensor16 {
    /// Swap two axes without converting compact values to floating point.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        if dim0 >= self.shape.len() || dim1 >= self.shape.len() {
            return Err(Error::InvalidShape("invalid transpose dimension".into()));
        }
        let mut axes: Vec<_> = (0..self.shape.len()).collect();
        axes.swap(dim0, dim1);
        self.permute(&axes)
    }

    /// Reorder up to eight axes, preserving every F16/BF16 bit. Permutations
    /// that only move singleton axes share the original device allocation.
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        let (shape, layout) = map::permutation(&self.shape, axes)?;
        let Some(mut cfg) = layout else {
            return self.reshape(&shape);
        };
        let out = Self::allocate(&self.gpu, &shape, self.dtype)?;
        cfg[0] = self.numel() as u32;
        out.encode(
            31,
            &cfg,
            &[&self.buffer, &out.buffer],
            grid_128(out.numel().div_ceil(2)),
        )?;
        Ok(out)
    }

    /// Split one axis as a view. A single -1 infers the remaining extent.
    pub fn unflatten(&self, dim: isize, sizes: &[isize]) -> Result<Self> {
        let dims = unflatten_shape(&self.shape, dim, sizes)?;
        self.reshape(&map::inferred_shape(self.numel(), &dims)?)
    }

    pub fn channel_shuffle(&self, groups: usize) -> Result<Self> {
        let split = channel_layout(&self.shape, groups)?;
        self.reshape(&split)?.transpose(1, 2)?.reshape(&self.shape)
    }

    pub fn pixel_shuffle(&self, factor: usize) -> Result<Self> {
        self.pixels(factor, false)
    }

    pub fn pixel_unshuffle(&self, factor: usize) -> Result<Self> {
        self.pixels(factor, true)
    }

    fn pixels(&self, factor: usize, inverse: bool) -> Result<Self> {
        let (shape, split, axes) = pixel_layout(&self.shape, factor, inverse)?;
        self.reshape(&split)?.permute(&axes)?.reshape(&shape)
    }

    pub fn pad(&self, padding: &[isize], mode: PaddingMode) -> Result<Self> {
        self.pad16(padding, mode, None)
    }
    pub fn pad_vjp(&self, padding: &[isize], mode: PaddingMode, grad: &Self) -> Result<Self> {
        self.pad16(padding, mode, Some(grad))
    }

    pub(crate) fn pad16(
        &self,
        padding: &[isize],
        mode: PaddingMode,
        grad: Option<&Self>,
    ) -> Result<Self> {
        let rank = self.shape.len();
        if !padding.len().is_multiple_of(2) || padding.len() / 2 > rank {
            return Err(invalid("padding must specify pairs for trailing axes"));
        }
        let mut output = self.shape.clone();
        let mut axes = Vec::new();
        for (i, &[lo, hi]) in padding.as_chunks::<2>().0.iter().enumerate() {
            if lo == 0 && hi == 0 {
                continue;
            }
            let axis = rank - 1 - i;
            let n = output[axis];
            let spec = mode.axis_layout(n, lo, hi)?;
            if n.max(spec.output).max(spec.left.unsigned_abs()) > i32::MAX as usize / 3 {
                return Err(invalid("padding axis exceeds device range"));
            }
            output[axis] = spec.output;
            axes.push((axis, spec));
        }
        self.gpu.bytes(&output)?;
        if let Some(dy) = grad {
            dy.check(&self.gpu, self.dtype)?;
            if dy.shape != output {
                return Err(invalid("compact padding seed shape mismatch"));
            }
        }
        if axes.is_empty() {
            return Ok(grad.unwrap_or(self).clone());
        }
        let (kind, fill) = match mode {
            PaddingMode::Constant(v) => (0, v as f32),
            PaddingMode::Reflect => (1, 0.),
            PaddingMode::Replicate => (2, 0.),
            PaddingMode::Circular => (3, 0.),
        };
        let reverse = grad.is_some();
        // Fuse up to three arbitrary axes. For higher ranks shrink first
        // to avoid an oversized intermediate after mixed cropping/padding.
        if axes.len() > 3 {
            axes.sort_by_key(|&(axis, spec)| spec.output > self.shape[axis]);
            if reverse {
                axes.reverse();
            }
        }
        self.gpu.segment(|| {
            let mut source = grad.unwrap_or(self).clone();
            for pass in axes.chunks(3) {
                let mut shape = source.shape.clone();
                for &(axis, spec) in pass {
                    shape[axis] = if reverse {
                        self.shape[axis]
                    } else {
                        spec.output
                    };
                }
                let out = Self::allocate(&self.gpu, &shape, self.dtype)?;
                let mut cfg = out.config(kind, fill);
                cfg[4] = pass.len() as u32;
                cfg[5] = u32::from(reverse);
                let mut ordered = pass.to_vec();
                ordered.sort_by_key(|&(axis, _)| std::cmp::Reverse(axis));
                for (i, (axis, spec)) in ordered.into_iter().enumerate() {
                    let stride = |s: &[usize]| s[axis + 1..].iter().product::<usize>() as u32;
                    cfg[8 + 8 * i..16 + 8 * i].copy_from_slice(&[
                        source.shape[axis] as u32,
                        shape[axis] as u32,
                        stride(&source.shape),
                        stride(&shape),
                        spec.start as u32,
                        spec.extent as u32,
                        spec.left as u32,
                        0,
                    ]);
                }
                out.encode(
                    23,
                    &cfg,
                    &[&source.buffer, &out.buffer],
                    grid_128(out.numel().div_ceil(2)),
                )?;
                source = out;
            }
            Ok(source)
        })
    }

    pub fn interpolate(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align_corners: bool,
    ) -> Result<Self> {
        self.resize16(size, mode, align_corners, false, None, None)
    }
    pub fn interpolate_vjp(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.resize16(size, mode, align_corners, false, None, Some(grad))
    }
    pub fn interpolate_antialias(
        &self,
        size: [usize; 2],
        mode: InterpolationMode,
        align_corners: bool,
    ) -> Result<Self> {
        self.resize16(&size, mode, align_corners, true, None, None)
    }
    pub fn interpolate_antialias_vjp(
        &self,
        size: [usize; 2],
        mode: InterpolationMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.resize16(&size, mode, align_corners, true, None, Some(grad))
    }
    pub fn interpolate_with_options(&self, options: &InterpolationOptions) -> Result<Self> {
        self.resize_options16(options, None)
    }
    pub fn interpolate_with_options_vjp(
        &self,
        options: &InterpolationOptions,
        grad: &Self,
    ) -> Result<Self> {
        self.resize_options16(options, Some(grad))
    }
    pub(crate) fn resize_options16(
        &self,
        options: &InterpolationOptions,
        grad: Option<&Self>,
    ) -> Result<Self> {
        let (size, factors) = options.resolve(self.shape())?;
        self.resize16(
            &size,
            options.mode,
            options.align_corners.unwrap_or(false),
            options.antialias,
            factors.as_deref(),
            grad,
        )
    }

    pub(crate) fn resize16(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align: bool,
        aa: bool,
        factors: Option<&[f64]>,
        grad: Option<&Self>,
    ) -> Result<Self> {
        if !resample::valid_resize(mode, align, aa, size.len())
            || self.shape.len() != size.len() + 2
        {
            return Err(invalid("incompatible compact interpolation mode or rank"));
        }
        let mut shape = self.shape.clone();
        shape[2..].copy_from_slice(size);
        self.gpu.bytes(&shape)?;
        if let Some(g) = grad {
            g.check(&self.gpu, self.dtype)?;
            if g.shape != shape {
                return Err(invalid("compact interpolation seed shape mismatch"));
            }
        }
        if matches!(mode, InterpolationMode::Area) {
            return self.pool16(
                &pooling::PoolOp::adaptive(&AdaptivePoolNd::new(size.to_vec(), false)?)?,
                grad,
            );
        }
        let reverse = grad.is_some();
        let source = grad.unwrap_or(self);
        let axes = resample::resize_axes(&self.shape, &shape, mode, align, aa, factors, reverse);
        if axes.is_empty() {
            return Ok(source.clone());
        }
        let out = Self::allocate(
            &self.gpu,
            if reverse { self.shape() } else { &shape },
            self.dtype,
        )?;
        let mut cfg = out.config(axes.len() as u32, 0.);
        let mut tables = Vec::with_capacity(3);
        let mut sorted = Vec::with_capacity(3);
        for (i, (axis, key)) in axes.into_iter().enumerate() {
            let desc = [
                source.shape[axis] as u32,
                out.shape[axis] as u32,
                source.shape[axis + 1..].iter().product::<usize>() as u32,
                out.shape[axis + 1..].iter().product::<usize>() as u32,
            ];
            cfg[8 + 4 * i..12 + 4 * i].copy_from_slice(&desc);
            sorted.push((axis, desc));
            tables.push(self.gpu.filter(key, mode)?);
        }
        // The filter order controls summation. A separate inner-to-outer
        // traversal maps all dimensions not being resized into the input.
        sorted.sort_by_key(|&(axis, _)| std::cmp::Reverse(axis));
        for (i, (_, desc)) in sorted.into_iter().enumerate() {
            cfg[20 + 4 * i..24 + 4 * i].copy_from_slice(&desc);
        }
        out.encode(
            24,
            &cfg,
            &[
                &source.buffer,
                &out.buffer,
                &tables[0],
                tables.get(1).unwrap_or(&tables[0]),
                tables.get(2).unwrap_or(&tables[0]),
            ],
            grid_128(out.numel().div_ceil(2)),
        )?;
        Ok(out)
    }
}
