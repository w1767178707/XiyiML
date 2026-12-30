//! Resident F64 tensor entry points use the same plans as the graph tape.
use super::*;
use nn::{GridPaddingMode, GridSampleMode, InterpolationMode, InterpolationOptions, PaddingMode};

fn continuous(gpu: &Gpu, v: &V) -> Result<()> {
    v.check(gpu)?;
    if v.token_info().is_some() {
        return Err(invalid("spatial operations require floating-point tensors"));
    }
    Ok(())
}

macro_rules! pool_api {
    ($forward:ident,$backward:ident,$ty:ident) => {
        pub fn $forward(&self, layer: &nn::$ty) -> Result<Self> {
            self.pool_impl(layer, None)
        }
        pub fn $backward(&self, layer: &nn::$ty, grad: &Self) -> Result<Self> {
            self.pool_impl(layer, Some(grad))
        }
    };
}

impl V {
    fn spatial(&self, m: Layer<'_>, grad: Option<&Self>) -> Result<Self> {
        let gpu = self.gpu();
        continuous(gpu, self)?;
        gpu.segment(|| {
            let Some(grad) = grad else {
                return m.forward(self, &mut Saved::None);
            };
            continuous(gpu, grad)?;
            let mut history = Saved::None;
            if let Layer::Pool(pool) = &m {
                let (p, shape) = pool.layout(self)?;
                if grad.shape() != shape {
                    return Err(invalid("pooling gradient must match output"));
                }
                if p[3] & (1 | 8) != 0 {
                    pool.forward(self, &mut history)?;
                }
            }
            m.reverse(self, grad, &history)
        })
    }

    fn pool_impl(&self, m: &dyn Any, grad: Option<&Self>) -> Result<Self> {
        let plan =
            pool::Pool::lower(self.gpu(), m)?.ok_or_else(|| invalid("expected a pooling layer"))?;
        self.spatial(Layer::Pool(plan), grad)
    }

    pool_api!(pool_nd, pool_nd_backward, PoolNd);
    pool_api!(adaptive_pool_nd, adaptive_pool_nd_backward, AdaptivePoolNd);
    pool_api!(lp_pool_nd, lp_pool_nd_backward, LpPoolNd);

    pub fn max_pool2d(
        &self,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> Result<Self> {
        self.pool_impl(&nn::MaxPool2d::new(kernel, stride, padding)?, None)
    }
    pub fn max_pool2d_backward(
        &self,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        grad: &Self,
    ) -> Result<Self> {
        self.pool_impl(&nn::MaxPool2d::new(kernel, stride, padding)?, Some(grad))
    }
    pub fn avg_pool2d(
        &self,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        count_include_pad: bool,
    ) -> Result<Self> {
        self.pool_impl(
            &nn::AvgPool2d::new(kernel, stride, padding)?.count_include_pad(count_include_pad),
            None,
        )
    }
    pub fn avg_pool2d_backward(
        &self,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        count_include_pad: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.pool_impl(
            &nn::AvgPool2d::new(kernel, stride, padding)?.count_include_pad(count_include_pad),
            Some(grad),
        )
    }
    pub fn adaptive_avg_pool2d(&self, size: [usize; 2]) -> Result<Self> {
        self.adaptive_pool_nd(&nn::AdaptivePoolNd::new(size, false)?)
    }
    pub fn adaptive_avg_pool2d_backward(&self, size: [usize; 2], grad: &Self) -> Result<Self> {
        self.adaptive_pool_nd_backward(&nn::AdaptivePoolNd::new(size, false)?, grad)
    }
    pub fn adaptive_max_pool2d(&self, size: [usize; 2]) -> Result<Self> {
        self.adaptive_pool_nd(&nn::AdaptivePoolNd::new(size, true)?)
    }
    pub fn adaptive_max_pool2d_backward(&self, size: [usize; 2], grad: &Self) -> Result<Self> {
        self.adaptive_pool_nd_backward(&nn::AdaptivePoolNd::new(size, true)?, grad)
    }

    /// Pool and retain the selected locations on the device for max-unpool.
    /// If windows overlap, the final window owns a shared destination.
    pub fn max_pool_nd_with_indices(&self, layer: &nn::PoolNd) -> Result<(Self, GpuMaxUnpool)> {
        if !layer.is_max() {
            return Err(invalid("only max pooling provides an index map"));
        }
        self.max_pool_map(layer)
    }
    pub fn adaptive_max_pool_nd_with_indices(
        &self,
        layer: &nn::AdaptivePoolNd,
    ) -> Result<(Self, GpuMaxUnpool)> {
        if !layer.is_max() {
            return Err(invalid("only adaptive max pooling provides an index map"));
        }
        self.max_pool_map(layer)
    }
    fn max_pool_map(&self, m: &dyn Any) -> Result<(Self, GpuMaxUnpool)> {
        let gpu = self.gpu();
        continuous(gpu, self)?;
        let plan = pool::Pool::lower(gpu, m)?.ok_or_else(|| invalid("expected max pooling"))?;
        let (_, _, disjoint) = plan.op.index_layout(self.shape())?;
        let (cfg, shape) = plan.layout(self)?;
        let indices = gpu.allocate(&shape)?;
        let values = Self::allocate(gpu, &shape)?;
        let kernels = pool::Pool::kernels(gpu)?;
        let map = gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernels[3],
                &cfg,
                &[self.buffer(), values.buffer(), &indices.buffer],
                grid_128(values.numel()),
            )?;
            gpu.unpool_map(enc, indices, self.shape(), disjoint)
        })?;
        Ok((values, map))
    }
    pub fn max_unpool_nd(
        &self,
        layer: &nn::MaxUnpoolNd,
        indices: &[usize],
        size: Option<&[usize]>,
    ) -> Result<Self> {
        let plan = layer.plan(self.shape(), indices, size)?;
        GpuMaxUnpool::new(self.gpu(), &plan)?.forward_f64(self)
    }

    /// Resize NCW, NCHW or NCDHW without converting values or coefficients to F32.
    pub fn interpolate_with_options(&self, options: &InterpolationOptions) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Resize(options.clone())), None)
    }
    pub fn interpolate_with_options_vjp(
        &self,
        options: &InterpolationOptions,
        grad: &Self,
    ) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Resize(options.clone())), Some(grad))
    }
    pub fn interpolate(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align_corners: bool,
    ) -> Result<Self> {
        self.spatial(
            Layer::Rearrange(resize(size, mode, align_corners, false)),
            None,
        )
    }
    pub fn interpolate_vjp(
        &self,
        size: &[usize],
        mode: InterpolationMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.spatial(
            Layer::Rearrange(resize(size, mode, align_corners, false)),
            Some(grad),
        )
    }
    pub fn interpolate_antialias(
        &self,
        size: [usize; 2],
        mode: InterpolationMode,
        align_corners: bool,
    ) -> Result<Self> {
        self.spatial(
            Layer::Rearrange(resize(size, mode, align_corners, true)),
            None,
        )
    }
    pub fn interpolate_antialias_vjp(
        &self,
        size: [usize; 2],
        mode: InterpolationMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.spatial(
            Layer::Rearrange(resize(size, mode, align_corners, true)),
            Some(grad),
        )
    }

    pub fn pad(&self, widths: &[isize], mode: PaddingMode) -> Result<Self> {
        self.spatial(Layer::Pad(widths.to_vec(), mode), None)
    }
    pub fn pad_vjp(&self, widths: &[isize], mode: PaddingMode, grad: &Self) -> Result<Self> {
        self.spatial(Layer::Pad(widths.to_vec(), mode), Some(grad))
    }
    pub fn pixel_shuffle(&self, factor: usize) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Pixel(factor)), None)
    }
    pub fn pixel_unshuffle(&self, factor: usize) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Unpixel(factor)), None)
    }
    pub fn channel_shuffle(&self, groups: usize) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Channel(groups)), None)
    }
    pub fn unflatten(&self, dim: isize, sizes: &[isize]) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Unflatten(dim, sizes.to_vec())), None)
    }
    pub fn unfold(&self, m: &nn::Unfold) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Unfold(*m)), None)
    }
    pub fn unfold_vjp(&self, m: &nn::Unfold, grad: &Self) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Unfold(*m)), Some(grad))
    }
    pub fn fold(&self, m: &nn::Fold) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Fold(*m)), None)
    }
    pub fn fold_vjp(&self, m: &nn::Fold, grad: &Self) -> Result<Self> {
        self.spatial(Layer::Rearrange(R::Fold(*m)), Some(grad))
    }

    pub fn affine_grid(&self, size: &[usize], align_corners: bool) -> Result<Self> {
        self.spatial(Layer::Affine(size.to_vec(), align_corners), None)
    }
    pub fn affine_grid_vjp(
        &self,
        size: &[usize],
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        let (_, cfg) = affine_layout(self.gpu(), size, align_corners)?;
        let d = cfg[3] as usize;
        if self.shape() != [size[0], d, d + 1] {
            return Err(invalid("affine_grid input shape mismatch"));
        }
        self.spatial(Layer::Affine(size.to_vec(), align_corners), Some(grad))
    }
    pub fn grid_sample(
        &self,
        grid: &Self,
        mode: GridSampleMode,
        padding: GridPaddingMode,
        align_corners: bool,
    ) -> Result<Self> {
        grid.check(self.gpu())?;
        Grid(mode, padding, align_corners).apply(self, grid, None)
    }
    pub fn grid_sample_vjp(
        &self,
        grid: &Self,
        mode: GridSampleMode,
        padding: GridPaddingMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<(Self, Self)> {
        grid.check(self.gpu())?;
        continuous(self.gpu(), grad)?;
        Grid(mode, padding, align_corners).reverse(self, grid, grad, None)
    }
}

impl GpuMaxUnpool {
    pub fn forward_f64(&self, input: &V) -> Result<V> {
        continuous(&self.gpu, input)?;
        unpool(input, self, false)
    }
    pub fn backward_f64(&self, grad: &V) -> Result<V> {
        continuous(&self.gpu, grad)?;
        unpool(grad, self, true)
    }
}
