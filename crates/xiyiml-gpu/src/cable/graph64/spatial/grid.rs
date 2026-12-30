use super::*;
use crate::vision_ops::sample_layout;

#[derive(Debug, Clone)]
pub(in crate::cable::graph64) struct Grid(
    pub nn::GridSampleMode,
    pub nn::GridPaddingMode,
    pub bool,
);

impl Grid {
    fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 3]> {
        gpu.cached_program(
            &gpu.0.grid64,
            ["grid_apply", "grid_reverse", "grid_gather"],
            &[],
            concat!(
                include_str!("../../../hh_real64.wgsl"),
                "\n",
                include_str!("../../../vision_ops/grid_geometry.wgsl"),
                "\n",
                include_str!("grid.wgsl")
            ),
        )
    }
    fn layout(&self, x: &V, grid: &V) -> Result<(Vec<usize>, [u32; 12])> {
        if x.token_info().is_some() || grid.token_info().is_some() {
            return Err(invalid(
                "grid sampling requires floating-point input and coordinates",
            ));
        }
        sample_layout(x.gpu(), x.shape(), grid.shape(), self.0, self.1, self.2)
    }
    pub(in crate::cable::graph64) fn apply(
        &self,
        x: &V,
        grid: &V,
        d: Option<(&V, &V)>,
    ) -> Result<V> {
        let gpu = x.gpu();
        let (shape, mut cfg) = self.layout(x, grid)?;
        cfg[11] = d.is_some() as u32;
        let (dx, dgrid) = d.unwrap_or((x, grid));
        let y = V::allocate(gpu, &shape)?;
        let kernels = Self::kernels(gpu)?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &kernels[0],
                &cfg,
                &[
                    x.buffer(),
                    grid.buffer(),
                    y.buffer(),
                    dx.buffer(),
                    dgrid.buffer(),
                ],
                grid_128(y.numel()),
            )
        })?;
        Ok(y)
    }
    pub(in crate::cable::graph64) fn reverse(
        &self,
        x: &V,
        grid: &V,
        g: &V,
        d: Option<(&V, &V)>,
    ) -> Result<(V, V)> {
        let gpu = x.gpu();
        let (output, mut cfg) = self.layout(x, grid)?;
        if g.shape() != output {
            return Err(invalid("grid sampling gradient shape mismatch"));
        }
        cfg[11] = d.is_some() as u32;
        let (dx, dgrid) = d.unwrap_or((x, grid));
        let (d, taps) = (cfg[3], cfg[8]);
        let points = grid.numel() / d as usize;
        let heads = gpu.allocate(&[cfg[4] as usize, cfg[7] as usize])?;
        let edges = gpu.allocate(&[points, taps.pow(d) as usize, 4])?;
        let gx = V::allocate(gpu, x.shape())?;
        let gg = V::allocate(gpu, grid.shape())?;
        let kernels = Self::kernels(gpu)?;
        gpu.record(|e| {
            e.clear_buffer(&heads.buffer);
            gpu.dispatch(
                e,
                &kernels[1],
                &cfg,
                &[
                    x.buffer(),
                    grid.buffer(),
                    gg.buffer(),
                    dx.buffer(),
                    dgrid.buffer(),
                    g.buffer(),
                    &heads.buffer,
                    &edges.buffer,
                ],
                grid_128(points),
            )?;
            gpu.dispatch(
                e,
                &kernels[2],
                &cfg,
                &[g.buffer(), &heads.buffer, gx.buffer(), &edges.buffer],
                grid_128(x.numel()),
            )
        })?;
        Ok((gx, gg))
    }
}
