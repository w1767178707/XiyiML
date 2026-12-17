use super::{
    batch_norm::{self, BatchNorm},
    training::LayerStep,
    *,
};
use xiyiml::snn::normalization::{BatchNormThroughTime, TemporalEffectiveBatchNorm};

#[derive(Debug, Clone)]
pub(super) struct TemporalNorm {
    frames: Vec<BatchNorm>,
    layout: Option<StepMode>,
    pub(super) params: Vec<GpuTensor>,
    pub(super) running: Vec<(Tensor, GpuTensor)>,
}

impl TemporalNorm {
    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let (source, n, channels, cfg, layout): (&dyn Module, _, _, _, _) =
            if let Some(l) = any.downcast_ref::<TemporalEffectiveBatchNorm>() {
                let (ch, cfg) = l.config();
                (l, 1, ch, cfg, None)
            } else if let Some(l) = any.downcast_ref::<BatchNormThroughTime>() {
                let (steps, ch, cfg) = l.config();
                if l.step_mode() == Some(StepMode::Single) {
                    return Err(invalid("BNTT needs an explicit sequence on the GPU"));
                }
                (l, steps, ch, cfg, l.step_mode())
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
        let zero = (layout.is_some() && cfg.affine)
            .then(|| gpu.allocate(&[channels]))
            .transpose()?;
        for i in 0..n {
            let mut stats = Vec::new();
            if cfg.track_running_stats {
                let prefix = if layout.is_some() {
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
            layout,
            params,
            running,
        }))
    }

    fn shared(&self, x: &GpuTensor) -> Result<(GpuTensor, GpuTensor)> {
        let s = x.shape();
        let gain = self.params.last().unwrap();
        if !(3..=6).contains(&s.len()) || gain.shape() != [s[1]] || s[2] != self.frames[0].channels
        {
            return Err(invalid(
                "expected [batch,time,channels,...] matching temporal normalization",
            ));
        }
        let flat = x.reshape(&[s[0] * s[1], s[2], s[3..].iter().product()])?;
        let mut dims = vec![1; s.len()];
        dims[1] = s[1];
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
        let Some(mode) = self.layout else {
            let (flat, gain) = self.shared(x)?;
            return self.frames[0]
                .forward(&flat)?
                .reshape(x.shape())?
                .mul(&gain);
        };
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
        let Some(mode) = self.layout else {
            let (flat, gain) = self.shared(x)?;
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
                    .mul(dy)?
                    .reshape(&[x.shape()[0], x.shape()[1], x.shape()[2..].iter().product()])?
                    .sum_dim(2, false)?
                    .sum_dim(0, false)?;
                step.apply(last, &self.params[last], &dscale)?;
            }
            return frame
                .reverse(&flat, &grad, &params[..last], step, need_input)?
                .map(|v| v.reshape(x.shape()))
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
