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
    frames: usize,
}

impl Batch {
    pub(super) fn forward(
        layer: &BatchNorm,
        x: &Dual,
        dw: &[GpuTensor],
        retained: Option<&GpuTensor>,
    ) -> Result<(Dual, Self)> {
        let Dual(v, dv) = x;
        let gpu = &v.gpu;
        // A contiguous [B,T,C,H,W] tensor has the same reduction groups
        // as [B,T*C,H,W]. Weights are tied across the T channel groups.
        let (params, frames) = if layer.framewise {
            let &[b, t, c, h, w] = v.shape() else {
                return Err(invalid("frame BatchNorm HVP expects [B,T,C,H,W]"));
            };
            if c != layer.channels {
                return Err(invalid("frame BatchNorm HVP channel mismatch"));
            }
            let mut flat = layer.clone();
            flat.channels = t * c;
            (flat.config(&v.reshape(&[b, t * c, h, w])?, true)?, t)
        } else {
            (layer.config(v, true)?, 1)
        };
        let k = kernels(gpu)?;
        // The primal owns all running-stat updates. The derivative kernels
        // read fixed statistics only in evaluation mode.
        let y = match retained {
            Some(y) => y.clone(),
            None => layer.forward(v)?,
        };
        let expand = |v: &GpuTensor| {
            if frames == 1 {
                Ok(v.clone())
            } else {
                v.broadcast_to(&[frames, layer.channels])
            }
        };
        let history = |i| {
            let h = layer.history(gpu, i)?;
            if layer.mode == 2 { expand(&h) } else { Ok(h) }
        };
        let mean = history(0)?;
        let variance = history(1)?;
        let tape = gpu.allocate(&[params[0] as usize, 10])?;
        let dy = gpu.allocate(v.shape())?;
        let w = layer.params.first().map(expand).transpose()?;
        let dscale = dw.first().map(expand).transpose()?;
        let dbias = dw.get(1).map(expand).transpose()?;
        let w = w.as_ref().map_or(&gpu.0.dummy, |t| &t.buffer);
        let dscale = dscale.as_ref().map_or(&gpu.0.dummy, |t| &t.buffer);
        let dbias = dbias.as_ref().map_or(&gpu.0.dummy, |t| &t.buffer);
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
        Ok((
            Dual(y, dy),
            Self {
                params,
                tape,
                frames,
            },
        ))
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
                let reduce = |g: GpuTensor| {
                    if self.frames == 1 {
                        Ok(g)
                    } else {
                        g.reshape(&[self.frames, channels / self.frames])?
                            .sum_dim(0, false)
                    }
                };
                weight(0, reduce(dw)?)?;
                weight(1, reduce(db)?)?;
            }
        }
        let (dx, ddx) = run(3, (x.0.numel() as u32).div_ceil(128), x.0.shape())?;
        Ok(Dual(dx, ddx))
    }
}
