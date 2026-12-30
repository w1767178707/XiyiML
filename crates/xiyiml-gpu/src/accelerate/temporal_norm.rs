use super::{
    batch_norm::{self, BatchNorm},
    training::LayerStep,
    *,
};
use xiyiml::snn::normalization::{BatchNormThroughTime, TemporalEffectiveBatchNorm};

#[derive(Debug, Clone)]
pub(super) struct TemporalNorm {
    pub(super) frames: Vec<BatchNorm>,
    layout: StepMode,
    through_time: bool,
    pub(super) params: Vec<GpuTensor>,
    pub(super) running: Vec<(Tensor, GpuTensor)>,
}

impl TemporalNorm {
    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let (source, n, channels, cfg, through_time): (&dyn Module, _, _, _, _) =
            if let Some(l) = any.downcast_ref::<TemporalEffectiveBatchNorm>() {
                let (ch, cfg) = l.config();
                (l, 1, ch, cfg, false)
            } else if let Some(l) = any.downcast_ref::<BatchNormThroughTime>() {
                let (steps, ch, cfg) = l.config();
                if l.step_mode() == Some(StepMode::Single) {
                    return Err(invalid("BNTT needs an explicit sequence on the GPU"));
                }
                (l, steps, ch, cfg, true)
            } else {
                return Ok(None);
            };
        let eps = cfg.eps as f32;
        if !(eps.is_finite() && eps > 0.) {
            return Err(invalid("invalid F32 temporal norm epsilon"));
        }
        let params = source
            .parameters()
            .iter()
            .map(|t| gpu.upload(t))
            .collect::<Result<Vec<_>>>()?;
        let mut running = Vec::new();
        let mode = if !cfg.track_running_stats {
            0
        } else if source.is_training() {
            1
        } else {
            2
        };
        let mut states = source
            .named_buffers()
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut frames = Vec::with_capacity(n);
        let zero = (through_time && cfg.affine)
            .then(|| gpu.allocate(&[channels]))
            .transpose()?;
        for i in 0..n {
            let mut stats = Vec::new();
            if cfg.track_running_stats {
                let prefix = if through_time {
                    format!("bn_list.{i}.")
                } else {
                    String::new()
                };
                for key in ["running_mean", "running_var", "num_batches_tracked"] {
                    let t = states
                        .remove(&format!("{prefix}{key}"))
                        .ok_or_else(|| invalid("missing temporal normalization buffer"))?;
                    let d = if key == "num_batches_tracked" {
                        batch_norm::upload_count(gpu, &t, mode == 1)?
                    } else {
                        if t.shape() != [channels]
                            || t.requires_grad()
                            || t.data()
                                .iter()
                                .any(|&v| !v.is_finite() || (key == "running_var" && v < 0.))
                        {
                            return Err(invalid("invalid temporal normalization state"));
                        }
                        gpu.upload(&t)?
                    };
                    stats.push((t, d));
                }
                running.extend(stats.iter().cloned());
            }
            let affine = if let Some(z) = &zero {
                vec![params[i].clone(), z.clone()]
            } else if cfg.affine {
                params[..2].to_vec()
            } else {
                vec![]
            };
            frames.push(BatchNorm {
                framewise: false,
                local_training: true,
                dimensions: 1,
                channels,
                eps,
                momentum: cfg.momentum as f32,
                mode,
                params: affine,
                running: stats,
            });
        }
        Ok(Some(Self {
            frames,
            layout: source.step_mode().unwrap_or(StepMode::BatchFirst),
            through_time,
            params,
            running,
        }))
    }

    // Shared statistics do not depend on the order of the two leading axes.
    // Move only time-last input. This keeps batch-first and time-first contiguous.
    fn shared_layout(&self, x: &GpuTensor, to_major: bool) -> Result<GpuTensor> {
        if self.layout == StepMode::TimeLast {
            x.spike_layout(self.layout, to_major)
        } else {
            Ok(x.clone())
        }
    }

    fn shared(&self, x: &GpuTensor) -> Result<(GpuTensor, GpuTensor)> {
        let s = x.shape();
        let gain = self.params.last().unwrap();
        let time = usize::from(self.layout == StepMode::BatchFirst);
        if !(3..=6).contains(&s.len())
            || gain.shape() != [s[time]]
            || s[2] != self.frames[0].channels
        {
            return Err(invalid("temporal gain, channel or sequence shape mismatch"));
        }
        let flat = x.reshape(&[s[0] * s[1], s[2], s[3..].iter().product()])?;
        let mut dims = vec![1; s.len()];
        dims[time] = s[time];
        Ok((flat, gain.reshape(&dims)?))
    }

    fn sequence(&self, x: &GpuTensor, mode: StepMode) -> Result<GpuTensor> {
        let v = x.spike_layout(mode, true)?;
        let s = v.shape();
        if !(3..=6).contains(&s.len())
            || s[0] > self.frames.len()
            || s[2] != self.frames[0].channels
        {
            return Err(invalid("BNTT steps or channels mismatch"));
        }
        Ok(v)
    }

    fn frame(x: &GpuTensor, i: usize) -> Result<GpuTensor> {
        let s = x.shape();
        x.narrow(0, i, 1)?
            .reshape(&[s[1], s[2], s[3..].iter().product()])
    }

    fn store(dst: &GpuTensor, i: usize, frame: &GpuTensor) -> Result<()> {
        dst.gpu.record(|enc| {
            let bytes = frame.buffer.size();
            enc.copy_buffer_to_buffer(&frame.buffer, 0, &dst.buffer, i as u64 * bytes, bytes);
            Ok(())
        })
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let mode = self.layout;
        if !self.through_time {
            let x = self.shared_layout(x, true)?;
            let (flat, gain) = self.shared(&x)?;
            let y = self.frames[0]
                .forward(&flat)?
                .reshape(x.shape())?
                .mul(&gain)?;
            return self.shared_layout(&y, false);
        }
        let x = self.sequence(x, mode)?;
        let out = x.gpu.allocate(x.shape())?;
        for (i, frame) in self.frames.iter().take(x.shape()[0]).enumerate() {
            let y = frame.forward(&Self::frame(&x, i)?)?;
            Self::store(&out, i, &y)?;
        }
        out.spike_layout(mode, false)
    }

    pub(super) fn reverse(
        &self,
        x: &GpuTensor,
        dy: &GpuTensor,
        params: &[Tensor],
        step: &mut LayerStep<'_>,
        need_input: bool,
    ) -> Result<Option<GpuTensor>> {
        let mode = self.layout;
        if !self.through_time {
            let x = self.shared_layout(x, true)?;
            let dy = self.shared_layout(dy, true)?;
            let (flat, gain) = self.shared(&x)?;
            let frame = &self.frames[0];
            let grad = dy.mul(&gain)?.reshape(flat.shape())?;
            let last = params.len() - 1;
            if params[last].requires_grad() {
                // Recompute the unscaled output without updating running state twice.
                let mut replay = frame.clone();
                if replay.mode == 1 {
                    replay.mode = 0;
                }
                let raw = replay.forward(&flat)?.reshape(x.shape())?;
                let dscale = raw
                    .mul(&dy)?
                    .reshape(&[x.shape()[0], x.shape()[1], x.shape()[2..].iter().product()])?
                    .sum_dim(2, false)?
                    .sum_dim(isize::from(mode != StepMode::BatchFirst), false)?;
                step.apply(last, &self.params[last], &dscale)?;
            }
            return frame
                .reverse(&flat, &grad, &params[..last], step, need_input)?
                .map(|v| self.shared_layout(&v.reshape(x.shape())?, false))
                .transpose();
        };
        let x = self.sequence(x, mode)?;
        let dy = dy.spike_layout(mode, true)?;
        let dx = need_input.then(|| x.gpu.allocate(x.shape())).transpose()?;
        for (i, frame) in self.frames.iter().take(x.shape()[0]).enumerate() {
            let (d, [dw, _]) =
                frame.gradients(&Self::frame(&x, i)?, &Self::frame(&dy, i)?, need_input)?;
            if let (Some(out), Some(part)) = (&dx, d) {
                Self::store(out, i, &part)?;
            }
            if params.get(i).is_some_and(Tensor::requires_grad) {
                step.apply(i, &self.params[i], &dw)?;
            }
        }
        dx.map(|d| d.spike_layout(mode, false)).transpose()
    }
}
