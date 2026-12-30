//! Device-side spatial transformer and max-unpool operators.
use super::*;
use std::sync::OnceLock;
use xiyiml::nn::{GridPaddingMode, GridSampleMode, MaxUnpoolNd, MaxUnpoolPlan};

#[derive(Debug, Default)]
pub(super) struct Pipelines {
    grid: OnceLock<[ComputePipeline; 2]>,
    affine: OnceLock<[ComputePipeline; 2]>,
    unpool: OnceLock<[ComputePipeline; 4]>,
}

fn check_f32(gpu: &Gpu, tensor: &GpuTensor, shape: &[usize]) -> Result<()> {
    gpu.check(tensor)?;
    if tensor.tokens.is_some() || tensor.shape() != shape {
        return Err(Error::InvalidShape(format!(
            "expected F32 tensor of shape {shape:?}"
        )));
    }
    Ok(())
}

fn spatial_xyz(size: &[usize]) -> [u32; 3] {
    let mut xyz = [1; 3];
    for (dst, &n) in xyz.iter_mut().zip(size.iter().rev()) {
        *dst = n as u32;
    }
    xyz
}

pub(super) fn affine_layout(
    gpu: &Gpu,
    size: &[usize],
    align: bool,
) -> Result<(Vec<usize>, [u32; 8])> {
    let d = size.len().saturating_sub(2);
    if !(2..=3).contains(&d)
        || size.contains(&0)
        || size
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .is_none()
    {
        return Err(Error::InvalidShape(
            "affine_grid needs a valid NCHW/NCDHW target size".into(),
        ));
    }
    let mut shape = vec![size[0]];
    shape.extend_from_slice(&size[2..]);
    shape.push(d);
    gpu.bytes(&shape)?;
    let [w, h, z] = spatial_xyz(&size[2..]);
    let cfg = [
        w,
        h,
        z,
        d as u32,
        w * h * z,
        size[0] as u32,
        align as u32,
        0,
    ];
    Ok((shape, cfg))
}

pub(super) fn sample_layout(
    gpu: &Gpu,
    s: &[usize],
    g: &[usize],
    mode: GridSampleMode,
    padding: GridPaddingMode,
    align: bool,
) -> Result<(Vec<usize>, [u32; 12])> {
    let d = s.len().saturating_sub(2);
    if !(2..=3).contains(&d)
        || g.len() != d + 2
        || g[0] != s[0]
        || g[d + 1] != d
        || (d == 3 && mode == GridSampleMode::Bicubic)
    {
        return Err(Error::InvalidShape(
            "grid_sample expects NCHW/NCDHW and N-spatial-xy(z) grid; bicubic requires 2D".into(),
        ));
    }
    let mut shape = s[..2].to_vec();
    shape.extend_from_slice(&g[1..d + 1]);
    gpu.bytes(&shape)?;
    let [w, h, z] = spatial_xyz(&s[2..]);
    let taps = match mode {
        GridSampleMode::Nearest => 1,
        GridSampleMode::Bilinear => 2,
        GridSampleMode::Bicubic => 4,
    };
    let pad = match padding {
        GridPaddingMode::Zeros => 0,
        GridPaddingMode::Border => 1,
        GridPaddingMode::Reflection => 2,
    };
    Ok((
        shape,
        [
            w,
            h,
            z,
            d as u32,
            s[0] as u32,
            s[1] as u32,
            (g.iter().product::<usize>() / (s[0] * d)) as u32,
            w * h * z,
            taps,
            pad,
            align as u32,
            0,
        ],
    ))
}

impl GpuTensor {
    fn sample_params(
        &self,
        grid: &Self,
        mode: GridSampleMode,
        padding: GridPaddingMode,
        align: bool,
    ) -> Result<(Vec<usize>, [u32; 12])> {
        let s = self.shape();
        let g = grid.shape();
        check_f32(&self.gpu, self, s)?;
        check_f32(&self.gpu, grid, g)?;
        sample_layout(&self.gpu, s, g, mode, padding, align)
    }

    /// Sample NCHW or NCDHW at normalized xy or xyz coordinates. Bilinear
    /// interpolation on a volume uses all eight trilinear neighbours.
    pub fn grid_sample(
        &self,
        grid: &Self,
        mode: GridSampleMode,
        padding: GridPaddingMode,
        align_corners: bool,
    ) -> Result<Self> {
        let (shape, cfg) = self.sample_params(grid, mode, padding, align_corners)?;
        let gpu = &self.gpu;
        let out = gpu.allocate(&shape)?;
        let kernels = gpu.sample_kernels()?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernels[0],
                &cfg,
                &[&self.buffer, &grid.buffer, &out.buffer],
                grid_128(out.numel()),
            )
        })?;
        Ok(out)
    }

    /// Return gradients for the image and grid. Overlapping image contributions
    /// use atomic F32 accumulation, so low bits can vary with execution order.
    pub fn grid_sample_vjp(
        &self,
        grid: &Self,
        mode: GridSampleMode,
        padding: GridPaddingMode,
        align_corners: bool,
        grad: &Self,
    ) -> Result<(Self, Self)> {
        let (shape, cfg) = self.sample_params(grid, mode, padding, align_corners)?;
        let gpu = &self.gpu;
        check_f32(gpu, grad, &shape)?;
        let dx = gpu.allocate(self.shape())?;
        let dg = gpu.allocate(grid.shape())?;
        let kernels = gpu.sample_kernels()?;
        gpu.record(|enc| {
            enc.clear_buffer(&dx.buffer);
            gpu.dispatch(
                enc,
                &kernels[1],
                &cfg,
                &[
                    &self.buffer,
                    &grid.buffer,
                    &dg.buffer,
                    &grad.buffer,
                    &dx.buffer,
                ],
                grid_128(grid.numel() / cfg[3] as usize),
            )
        })?;
        Ok((dx, dg))
    }

    /// Convert a batch of 2x3 / 3x4 transformations to a normalized sampling grid.
    pub fn affine_grid(&self, size: &[usize], align_corners: bool) -> Result<Self> {
        self.affine_impl(size, align_corners, None)
    }
    /// Backpropagate from a coordinate grid to the affine matrices.
    pub fn affine_grid_vjp(
        &self,
        size: &[usize],
        align_corners: bool,
        grad: &Self,
    ) -> Result<Self> {
        self.affine_impl(size, align_corners, Some(grad))
    }
    fn affine_impl(&self, size: &[usize], align: bool, grad: Option<&Self>) -> Result<Self> {
        let gpu = &self.gpu;
        let (shape, cfg) = affine_layout(gpu, size, align)?;
        let d = cfg[3] as usize;
        check_f32(gpu, self, &[size[0], d, d + 1])?;
        let kernels = gpu.cached_program(
            &gpu.0.vision_ops.affine,
            ["affine_grid", "affine_vjp"],
            &[],
            concat!(
                "alias SpatialReal=f32;\n",
                include_str!("vision_ops/affine.wgsl")
            ),
        )?;
        let (input, out, groups) = if let Some(dy) = grad {
            check_f32(gpu, dy, &shape)?;
            let n = self.numel() as u32;
            (
                dy,
                gpu.allocate(self.shape())?,
                [n.min(65535), n.div_ceil(65535)],
            )
        } else {
            let y = gpu.allocate(&shape)?;
            let groups = grid_128(y.numel() / d);
            (self, y, groups)
        };
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernels[grad.is_some() as usize],
                &cfg,
                &[&input.buffer, &out.buffer],
                groups,
            )
        })?;
        Ok(out)
    }

    /// One-shot max-unpool over one to three spatial axes. For repeated calls
    /// compile a [MaxUnpoolPlan] with [GpuMaxUnpool::new] to reuse the indices.
    pub fn max_unpool_nd(
        &self,
        layer: &MaxUnpoolNd,
        indices: &[usize],
        output_size: Option<&[usize]>,
    ) -> Result<Self> {
        let plan = layer.plan(self.shape(), indices, output_size)?;
        GpuMaxUnpool::new(&self.gpu, &plan)?.forward(self)
    }
}

impl Gpu {
    /// Return maxima and a device-resident unpool map targeting the original shape.
    /// If overlapping windows choose the same index, the final window in row-major
    /// order owns that destination and receives its gradient. This resolves an
    /// otherwise nondeterministic overwrite. No indices are copied to the host.
    pub fn max_pool_nd_with_indices(
        &self,
        x: &GpuTensor,
        layer: &xiyiml::nn::PoolNd,
    ) -> Result<(GpuTensor, GpuMaxUnpool)> {
        if !layer.is_max() {
            return Err(invalid("only max pooling provides an index map"));
        }
        self.pool_map(x, pooling::PoolOp::standard(layer)?)
    }

    /// Adaptive counterpart of [Gpu::max_pool_nd_with_indices].
    pub fn adaptive_max_pool_nd_with_indices(
        &self,
        x: &GpuTensor,
        layer: &xiyiml::nn::AdaptivePoolNd,
    ) -> Result<(GpuTensor, GpuMaxUnpool)> {
        if !layer.is_max() {
            return Err(invalid("only adaptive max pooling provides an index map"));
        }
        self.pool_map(x, pooling::PoolOp::adaptive(layer)?)
    }

    fn pool_map(
        &self,
        x: &GpuTensor,
        pool: pooling::PoolOp<'_>,
    ) -> Result<(GpuTensor, GpuMaxUnpool)> {
        check_f32(self, x, x.shape())?;
        let (params, shape, disjoint) = pool.index_layout(x.shape())?;
        let indices = self.allocate(&shape)?;
        let values = self.allocate(&shape)?;
        let kernels = self.unpool_kernels()?;
        let cfg = [values.numel() as u32, 0, 0, 0];
        let grid = grid_128(values.numel());
        self.record(|enc| {
            self.dispatch(
                enc,
                &self.0.pooling[0],
                &params,
                &[&indices.buffer, &x.buffer],
                grid,
            )?;
            self.dispatch(
                enc,
                &kernels[1],
                &cfg,
                &[&x.buffer, &indices.buffer, &values.buffer],
                grid,
            )?;
            self.unpool_map(enc, indices, x.shape(), disjoint)
        })
        .map(|map| (values, map))
    }

    // Window collisions are resolved once when the map is built, regardless
    // of the floating-point precision used to select the winning pixels.
    pub(super) fn unpool_map(
        &self,
        enc: &mut CommandEncoder,
        indices: GpuTensor,
        output: &[usize],
        disjoint: bool,
    ) -> Result<GpuMaxUnpool> {
        if !disjoint {
            let owners = self.allocate(output)?;
            enc.clear_buffer(&owners.buffer);
            let cfg = [indices.numel() as u32, 0, 0, 0];
            for k in &self.unpool_kernels()?[2..] {
                self.dispatch(
                    enc,
                    k,
                    &cfg,
                    &[&indices.buffer, &owners.buffer],
                    grid_128(indices.numel()),
                )?;
            }
        }
        Ok(GpuMaxUnpool {
            gpu: self.clone(),
            input: indices.shape().to_vec(),
            output: output.to_vec(),
            indices: indices.buffer,
        })
    }

    fn unpool_kernels(&self) -> Result<&[ComputePipeline; 4]> {
        self.cached_program(
            &self.0.vision_ops.unpool,
            ["unpool", "unpool_vjp", "choose_owner", "filter_collisions"],
            &[],
            concat!(
                "alias SpatialReal=f32;\n",
                include_str!("vision_ops/unpool.wgsl")
            ),
        )
    }

    fn sample_kernels(&self) -> Result<&[ComputePipeline; 2]> {
        self.cached_program(
            &self.0.vision_ops.grid,
            ["grid_sample", "grid_vjp"],
            &[],
            concat!(
                include_str!("vision_ops/grid_geometry.wgsl"),
                "\n",
                include_str!("vision_ops/grid.wgsl")
            ),
        )
    }
}

/// Max-unpool with a validated, device-resident map of unique destinations.
/// Channels and batch items use separate index spaces.
#[derive(Clone, Debug)]
pub struct GpuMaxUnpool {
    pub(super) gpu: Gpu,
    pub(super) input: Vec<usize>,
    pub(super) output: Vec<usize>,
    pub(super) indices: storage::Storage,
}
impl GpuMaxUnpool {
    pub fn new(gpu: &Gpu, plan: &MaxUnpoolPlan) -> Result<Self> {
        gpu.bytes(plan.input_shape())?;
        gpu.bytes(plan.output_shape())?;
        let indices: Vec<_> = plan.destinations().iter().map(|&i| i as u32).collect();
        Ok(Self {
            gpu: gpu.clone(),
            input: plan.input_shape().to_vec(),
            output: plan.output_shape().to_vec(),
            indices: gpu.init(&indices, Usage::STORAGE).into(),
        })
    }
    pub fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        self.run(x, false)
    }
    pub fn backward(&self, grad: &GpuTensor) -> Result<GpuTensor> {
        self.run(grad, true)
    }
    fn run(&self, x: &GpuTensor, reverse: bool) -> Result<GpuTensor> {
        let gpu = &self.gpu;
        let (source, dest) = if reverse {
            (&self.output, &self.input)
        } else {
            (&self.input, &self.output)
        };
        check_f32(gpu, x, source)?;
        let y = gpu.allocate(dest)?;
        let kernels = gpu.unpool_kernels()?;
        let n = self.input.iter().product::<usize>();
        gpu.record(|enc| {
            if !reverse {
                enc.clear_buffer(&y.buffer);
            }
            gpu.dispatch(
                enc,
                &kernels[reverse as usize],
                &[n as u32, 0, 0, 0],
                &[&x.buffer, &self.indices, &y.buffer],
                grid_128(n),
            )
        })?;
        Ok(y)
    }
}
