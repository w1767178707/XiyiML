//! Ordered normalization of [batch, time, channel, height, width]. Statistics
//! and VJPs use one group per (time, channel). Only history updates are causal.
use super::*;

fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 4]> {
    gpu.cached_program(
        &gpu.0.frame_batch_norm,
        ["forward", "update", "reverse", "merge"],
        &[],
        include_str!("frame.wgsl"),
    )
}

impl BatchNorm {
    fn frame_config(&self, x: &GpuTensor, need_input: bool) -> Result<[u32; 12]> {
        let &[b, t, c, h, w] = x.shape() else {
            return Err(invalid(
                "frame batch normalization expects [batch,time,channels,height,width]",
            ));
        };
        if x.tokens.is_some() || c != self.channels || (self.mode != 2 && b * h * w < 2) {
            return Err(invalid(
                "frame batch normalization needs matching channels and at least two samples per training frame",
            ));
        }
        Ok([
            c as u32,
            t as u32,
            (h * w) as u32,
            (b * h * w) as u32,
            self.mode,
            u32::from(!self.params.is_empty()),
            u32::from(need_input),
            self.eps.to_bits(),
            self.momentum.to_bits(),
            0,
            0,
            0,
        ])
    }

    pub(super) fn frame_forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let p = self.frame_config(x, false)?;
        let gpu = &x.gpu;
        let k = kernels(gpu)?;
        let rows = p[0] * p[1];
        let mean = self.history(gpu, 0)?;
        let variance = self.history(gpu, 1)?;
        let stats = gpu.allocate(&[if self.mode == 1 { rows as usize * 2 } else { 1 }])?;
        let weight = self.params.first().map_or(&gpu.0.dummy, |w| &w.buffer);
        let bias = self.params.get(1).map_or(&gpu.0.dummy, |b| &b.buffer);
        let y = gpu.allocate(x.shape())?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &k[0],
                &p,
                &[
                    &x.buffer,
                    &mean.buffer,
                    &variance.buffer,
                    &stats.buffer,
                    weight,
                    bias,
                    &y.buffer,
                ],
                [rows.min(65535), rows.div_ceil(65535)],
            )?;
            if self.mode == 1 {
                let counter = self.history(gpu, 2)?;
                gpu.dispatch(
                    enc,
                    &k[1],
                    &p,
                    &[
                        &stats.buffer,
                        &mean.buffer,
                        &variance.buffer,
                        &counter.buffer,
                    ],
                    [1, 1],
                )?;
            }
            Ok(y)
        })
    }

    pub(super) fn frame_gradients(
        &self,
        x: &GpuTensor,
        dy: &GpuTensor,
        need_input: bool,
    ) -> Result<(Option<GpuTensor>, [GpuTensor; 2])> {
        let gpu = &x.gpu;
        gpu.check(dy)?;
        if dy.shape() != x.shape() || dy.tokens.is_some() {
            return Err(invalid("invalid frame batch normalization gradient"));
        }
        let p = self.frame_config(x, need_input)?;
        let k = kernels(gpu)?;
        let rows = p[0] * p[1];
        let mean = self.history(gpu, 0)?;
        let variance = self.history(gpu, 1)?;
        let affine = !self.params.is_empty();
        let width = if affine { self.channels } else { 1 };
        let partial = gpu.allocate(&[if affine { rows as usize * 2 } else { 1 }])?;
        let weight = self.params.first().map_or(&gpu.0.dummy, |w| &w.buffer);
        let dx = gpu.allocate(if need_input { x.shape() } else { &[1] })?;
        let dw = gpu.allocate(&[width])?;
        let db = gpu.allocate(&[width])?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &k[2],
                &p,
                &[
                    &x.buffer,
                    &mean.buffer,
                    &variance.buffer,
                    &partial.buffer,
                    weight,
                    &dy.buffer,
                    &dx.buffer,
                ],
                [rows.min(65535), rows.div_ceil(65535)],
            )?;
            if affine {
                gpu.dispatch(
                    enc,
                    &k[3],
                    &p,
                    &[&partial.buffer, &dw.buffer, &db.buffer],
                    grid_128(width),
                )?;
            }
            Ok((need_input.then_some(dx), [dw, db]))
        })
    }
}
