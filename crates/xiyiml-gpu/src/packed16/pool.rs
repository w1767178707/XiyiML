//! Reuse the checked F32 pooling geometry, including adaptive and ceil windows.
use super::*;
use pooling::FractionalSamples as Samples;

impl GpuTensor16 {
    pub fn pool_nd(&self, layer: &xiyiml::nn::PoolNd) -> Result<Self> {
        self.pool16(&pooling::PoolOp::standard(layer)?, None)
    }

    pub fn adaptive_pool_nd(&self, layer: &xiyiml::nn::AdaptivePoolNd) -> Result<Self> {
        self.pool16(&pooling::PoolOp::adaptive(layer)?, None)
    }

    pub(crate) fn pool16(&self, op: &pooling::PoolOp<'_>, dy: Option<&Self>) -> Result<Self> {
        let (mut cfg, shape, _) = op.layout(&self.shape)?;
        if let Some(grad) = dy {
            grad.check(&self.gpu, self.dtype)?;
            if grad.shape != shape {
                return Err(invalid("compact pooling seed shape mismatch"));
            }
        }
        let gpu = &self.gpu;
        let kernels = gpu.packed_pool_program()?;
        let result = Self::allocate(
            gpu,
            if dy.is_some() { &self.shape } else { &shape },
            self.dtype,
        )?;
        cfg[19] = format(self.dtype)?;
        cfg[23] = result.numel() as u32;
        let grid = grid_128(result.numel().div_ceil(2));
        gpu.record(|enc| {
            if let Some(grad) = dy {
                // Average pooling needs no scratch. A single integer winner
                // or power sum per window avoids rescanning it per input.
                let cache = op.needs_cache().then(|| gpu.allocate(&shape)).transpose()?;
                if let Some(aux) = &cache {
                    gpu.dispatch(
                        enc,
                        &kernels[1],
                        &cfg,
                        &[&self.buffer, &aux.buffer],
                        grid_128(grad.numel()),
                    )?;
                }
                gpu.dispatch(
                    enc,
                    &kernels[2],
                    &cfg,
                    &[
                        &self.buffer,
                        &result.buffer,
                        &grad.buffer,
                        cache.as_ref().map_or(&gpu.0.dummy, |a| &a.buffer),
                    ],
                    grid,
                )
            } else {
                gpu.dispatch(
                    enc,
                    &kernels[0],
                    &cfg,
                    &[&self.buffer, &result.buffer],
                    grid,
                )
            }
        })?;
        Ok(result)
    }
}

impl Gpu {
    fn packed_pool_program(&self) -> Result<&[ComputePipeline; 5]> {
        self.cached_program(
            &self.0.packed_pool16,
            [
                "pool16_forward",
                "pool16_cache",
                "pool16_reverse",
                "fractional16_forward",
                "fractional16_reverse",
            ],
            &[],
            concat!(
                include_str!("../rounding.wgsl"),
                include_str!("../pool_geometry.wgsl"),
                include_str!("../pooling/value.wgsl"),
                include_str!("../pooling/fractional.wgsl"),
                include_str!("pool.wgsl")
            ),
        )
    }
}

/// A compact fractional max pool, including the exact integer winners used
/// by backward. Samples and indices stay resident until explicitly requested.
#[derive(Debug, Clone)]
pub struct GpuFractionalPool16 {
    pub output: GpuTensor16,
    input: Vec<usize>,
    config: [u32; 24],
    indices: GpuTensor,
    samples: GpuTensor,
}

impl GpuFractionalPool16 {
    pub fn indices(&self) -> Result<Tensor> {
        pooling::pool_indices(&self.indices)
    }

    pub fn backward(&self, dy: &GpuTensor16) -> Result<GpuTensor16> {
        let gpu = &self.indices.gpu;
        let mut cfg = self.config;
        dy.check(gpu, self.output.dtype)?;
        if format(dy.dtype)? != cfg[19] {
            return Err(invalid("compact fractional pooling seed dtype mismatch"));
        }
        if dy.shape() != self.indices.shape() {
            return Err(invalid("compact fractional pooling seed shape mismatch"));
        }
        let dx = GpuTensor16::allocate(gpu, &self.input, dy.dtype)?;
        cfg[23] = dx.numel() as u32;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.packed_pool_program()?[4],
                &cfg,
                &[
                    &dy.buffer,
                    &dx.buffer,
                    &self.samples.buffer,
                    &self.indices.buffer,
                ],
                grid_128(dx.numel().div_ceil(2)),
            )
        })?;
        Ok(dx)
    }
}

impl GpuTensor16 {
    /// Use explicit F32 samples in `[batch, channels, 2]`, ordered W, H.
    pub fn fractional_max_pool2d(
        &self,
        layer: &xiyiml::nn::FractionalMaxPool2d,
        samples: &Tensor,
    ) -> Result<GpuFractionalPool16> {
        self.fractional16(
            pooling::FractionalSpec::D2(layer.kernel_size(), layer.output_spec()),
            Samples::Fixed(samples),
        )
    }

    /// Use explicit F32 samples in `[batch, channels, 3]`, ordered T, H, W.
    pub fn fractional_max_pool3d(
        &self,
        layer: &xiyiml::nn::FractionalMaxPool3d,
        samples: &Tensor,
    ) -> Result<GpuFractionalPool16> {
        self.fractional16(
            pooling::FractionalSpec::D3(layer.kernel_size(), layer.output_spec()),
            Samples::Fixed(samples),
        )
    }

    pub(crate) fn fractional16(
        &self,
        spec: pooling::FractionalSpec,
        source: Samples<'_>,
    ) -> Result<GpuFractionalPool16> {
        let (mut config, shape) = spec.layout(&self.shape)?;
        let gpu = &self.gpu;
        let output = Self::allocate(gpu, &shape, self.dtype)?;
        let indices = gpu.allocate(&shape)?;
        let planes = config[15] as usize;
        let rank = config[7] as usize;
        let samples = match source {
            Samples::Stream(_) => gpu.allocate(&[planes, rank])?,
            Samples::Fixed(t) => pooling::upload_samples(gpu, self.shape(), planes, rank, t)?,
        };
        config[19] = format(self.dtype)?;
        config[23] = output.numel() as u32;
        gpu.record(|enc| {
            if let Samples::Stream(stream) = source {
                gpu.dispatch(
                    enc,
                    &gpu.0.pooling[3],
                    &config,
                    &[&samples.buffer, stream],
                    [1, 1],
                )?;
            }
            gpu.dispatch(
                enc,
                &gpu.packed_pool_program()?[3],
                &config,
                &[
                    &self.buffer,
                    &output.buffer,
                    &samples.buffer,
                    &indices.buffer,
                ],
                grid_128(output.numel().div_ceil(2)),
            )
        })?;
        Ok(GpuFractionalPool16 {
            output,
            input: self.shape.clone(),
            config,
            indices,
            samples,
        })
    }
}
