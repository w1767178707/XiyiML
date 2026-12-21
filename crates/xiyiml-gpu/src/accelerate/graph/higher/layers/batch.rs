//! BatchNorm Hessian products share the first-order reduction order.
//! Only ten F32 values per channel are retained in addition to the input.
use super::*;
use batch_norm::BatchNorm;

fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 4]> {
    gpu.cached_program(
        &gpu.0.batch_norm_hvp,
        [
            "batch_stats",
            "batch_tangent",
            "batch_project",
            "batch_pullback",
        ],
        &[],
        concat!(
            include_str!("../../../batch_norm.wgsl"),
            "\n",
            include_str!("../../../batch_hvp.wgsl")
        ),
    )
}

fn grid(n: u32) -> [u32; 2] {
    [n.min(65535), n.div_ceil(65535)]
}

pub(in super::super) struct Batch {
    params: [u32; 8],
    tape: GpuTensor,
}

impl Batch {
    pub(super) fn forward(layer: &BatchNorm, x: &Dual, dw: &[GpuTensor]) -> Result<(Dual, Self)> {
        let Dual(v, dv) = x;
        let gpu = &v.gpu;
        let params = layer.config(v, true)?;
        let k = kernels(gpu)?;
        // The primal owns all running-stat updates. The derivative kernels
        // read fixed statistics only in evaluation mode.
        let y = layer.forward(v)?;
        let mean = layer.history(gpu, 0)?;
        let variance = layer.history(gpu, 1)?;
        let tape = gpu.allocate(&[layer.channels, 10])?;
        let dy = gpu.allocate(v.shape())?;
        let w = layer.params.first().map_or(&gpu.0.dummy, |t| &t.buffer);
        let dscale = dw.first().map_or(&gpu.0.dummy, |t| &t.buffer);
        let dbias = dw.get(1).map_or(&gpu.0.dummy, |t| &t.buffer);
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &k[0],
                &params,
                &[
                    dscale,
                    &v.buffer,
                    w,
                    &dv.buffer,
                    &mean.buffer,
                    &variance.buffer,
                    &tape.buffer,
                ],
                grid(params[0]),
            )?;
            gpu.dispatch(
                enc,
                &k[1],
                &params,
                &[dbias, &v.buffer, &tape.buffer, &dv.buffer, &dy.buffer],
                grid((v.numel() as u32).div_ceil(128)),
            )
        })?;
        Ok((Dual(y, dy), Self { params, tape }))
    }

    pub(super) fn backward(
        self,
        x: &Dual,
        g: Dual,
        mut weight: impl FnMut(usize, GpuTensor) -> Result<()>,
    ) -> Result<Dual> {
        let gpu = &x.0.gpu;
        let p = &self.params;
        let k = kernels(gpu)?;
        let run = |stage: usize, count: u32, shape: &[usize]| {
            let a = gpu.allocate(shape)?;
            let b = gpu.allocate(shape)?;
            gpu.record(|enc| {
                gpu.dispatch(
                    enc,
                    &k[stage],
                    p,
                    &[
                        &a.buffer,
                        &x.0.buffer,
                        &g.0.buffer,
                        &x.1.buffer,
                        &g.1.buffer,
                        &b.buffer,
                        &self.tape.buffer,
                    ],
                    grid(count),
                )
            })?;
            Ok::<_, Error>((a, b))
        };
        if p[6] != 2 || p[3] != 0 {
            let channels = if p[3] == 0 { 1 } else { p[0] as usize };
            let (dw, db) = run(2, p[0], &[channels])?;
            if p[3] != 0 {
                weight(0, dw)?;
                weight(1, db)?;
            }
        }
        let (dx, ddx) = run(3, (x.0.numel() as u32).div_ceil(128), x.0.shape())?;
        Ok(Dual(dx, ddx))
    }
}
