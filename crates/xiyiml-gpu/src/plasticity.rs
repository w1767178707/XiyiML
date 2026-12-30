use super::*;
use xiyiml::snn::plasticity::{LearningRule, StdpModulation};
mod conv;

/// Each modulation pair [slope, offset] represents slope * weight + offset.
#[derive(Clone, Copy, Debug)]
pub struct GpuStdpConfig {
    pub rule: LearningRule,
    pub tau_pre: f32,
    pub tau_post: f32,
    pub f_pre: [f32; 2],
    pub f_post: [f32; 2],
}
impl Default for GpuStdpConfig {
    fn default() -> Self {
        Self {
            rule: LearningRule::Stdp,
            tau_pre: 2.,
            tau_post: 2.,
            f_pre: [1., 0.],
            f_post: [1., 0.],
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuStdpState {
    pub trace_pre: GpuTensor,
    pub trace_post: GpuTensor,
    pub eligibility: Option<GpuTensor>,
    pub trace_e: Option<GpuTensor>,
}

/// Local F32 learning for dense and convolutional synapses. All device observations must be finite.
/// Updates replace the learner's weight snapshot. Use weight() for subsequent projections.
#[derive(Debug)]
pub struct GpuStdp {
    weight: GpuTensor,
    config: GpuStdpConfig,
    conv: Option<conv::Conv>,
    state: Option<GpuStdpState>,
    modulation: Option<StdpModulation<GpuTensor>>,
}

fn frame(x: &GpuTensor) -> Result<GpuTensor> {
    x.reshape(&[&[1][..], x.shape()].concat())
}

impl GpuStdp {
    pub fn linear(weight: &GpuTensor, config: GpuStdpConfig) -> Result<Self> {
        weight.matrix()?;
        Self::new(weight, config, None)
    }
    fn new(weight: &GpuTensor, config: GpuStdpConfig, conv: Option<conv::Conv>) -> Result<Self> {
        let positive = |v: f32| v > 0. && v.is_finite();
        if !positive(config.tau_pre)
            || !positive(config.tau_post)
            || config.rule == LearningRule::Stdp && config.tau_pre.min(config.tau_post) < 1.
            || matches!(config.rule,LearningRule::Mstdpet{tau_trace} if !positive(tau_trace as f32))
            || !config
                .f_pre
                .into_iter()
                .chain(config.f_post)
                .all(f32::is_finite)
        {
            return Err(invalid("invalid STDP time constant or amplitude"));
        }
        Ok(Self {
            weight: weight.clone(),
            config,
            conv,
            state: None,
            modulation: None,
        })
    }
    /// Override the affine factors with a pair of device operations on the
    /// current weight. Return finite F32 depression and potentiation tensors,
    /// each broadcastable to the weight. No values are copied to the host.
    pub fn with_modulation(
        mut self,
        f: impl Fn(&GpuTensor) -> Result<(GpuTensor, GpuTensor)> + Send + Sync + 'static,
    ) -> Self {
        self.modulation = Some(StdpModulation::new(f));
        self
    }

    pub fn weight(&self) -> &GpuTensor {
        &self.weight
    }
    pub fn state(&self) -> Option<&GpuStdpState> {
        self.state.as_ref()
    }
    pub fn reset(&mut self) {
        self.state = None;
    }

    /// Observations [time,batch,channels,...spatial]. MSTDP and MSTDPET credit the previous pair.
    /// Convolutional trace_pre includes padding. Eligibility has shape [batch,...weight].
    pub fn multi_step_with_state(
        &self,
        pre: &GpuTensor,
        post: &GpuTensor,
        reward: Option<&GpuTensor>,
        state: Option<&GpuStdpState>,
    ) -> Result<(GpuTensor, GpuStdpState)> {
        let gpu = &self.weight.gpu;
        gpu.check(pre)?;
        gpu.check(post)?;
        let &[steps, batch, n, ..] = pre.shape() else {
            return Err(invalid("expected presynaptic [T,B,I,...]"));
        };
        let w = self.weight.shape();
        let groups = self.conv.as_ref().map_or(1, |c| c.groups);
        if pre.shape().len() != w.len() + 1
            || post.shape().len() != pre.shape().len()
            || n != w[1] * groups
            || post.shape()[..3] != [steps, batch, w[0]]
        {
            return Err(invalid("incompatible STDP frames"));
        }
        let mut args = [0; 44];
        let padded = if let Some(c) = &self.conv {
            c.prepare(w, pre, post, &mut args[16..])?
        } else {
            None
        };
        let input = padded.as_ref().unwrap_or(pre);
        let inputs = input.numel() / steps / batch;
        let out = post.numel() / steps / batch;
        let cfg = self.config;
        let (rule, tau) = match cfg.rule {
            LearningRule::Stdp => (0, 1.),
            LearningRule::Mstdp => (1, 1.),
            LearningRule::Mstdpet { tau_trace } => (2, tau_trace as f32),
        };
        let (stride, lane) = match (rule, reward) {
            (0, None) => (0, 0),
            (0, Some(_)) | (_, None) => {
                return Err(invalid("reward required only for modulated STDP"));
            }
            (_, Some(r)) => {
                gpu.check(r)?;
                match r.shape() {
                    [] | [1] => (0, 0),
                    &[b] if b == batch => (0, 1),
                    &[t, b] if t == steps && (b == 1 || b == batch) => {
                        (b as u32, u32::from(b != 1))
                    }
                    _ => return Err(invalid("reward must be scalar, [B], [T,1] or [T,B]")),
                }
            }
        };
        let full = [&[batch][..], w].concat();
        if let Some(s) = state {
            if s.eligibility.is_some() != (rule != 0) || s.trace_e.is_some() != (rule == 2) {
                return Err(invalid("plasticity state does not match rule"));
            }
            for (x, shape) in [
                (Some(&s.trace_pre), &input.shape()[1..]),
                (Some(&s.trace_post), &post.shape()[1..]),
                (s.eligibility.as_ref(), &full[..]),
                (s.trace_e.as_ref(), &full[..]),
            ] {
                if let Some(x) = x {
                    gpu.check(x)?;
                    if x.shape() != shape {
                        return Err(invalid("invalid plasticity state shape"));
                    }
                }
            }
        }
        let decay = |v: f32| if rule == 0 { v } else { (-1. / v).exp() };
        args[..16].copy_from_slice(&[
            steps as u32,
            batch as u32,
            inputs as u32,
            out as u32,
            rule,
            stride,
            lane,
            state.is_some() as u32,
            decay(cfg.tau_pre).to_bits(),
            decay(cfg.tau_post).to_bits(),
            decay(tau).to_bits(),
            tau.to_bits(),
            cfg.f_pre[0].to_bits(),
            cfg.f_pre[1].to_bits(),
            cfg.f_post[0].to_bits(),
            cfg.f_post[1].to_bits(),
        ]);
        let frame = batch * (inputs + out);
        let traces = gpu.allocate(&[steps, frame])?;
        let delta = gpu.allocate(self.weight.shape())?;
        let trace_pre = gpu.allocate(&input.shape()[1..])?;
        let trace_post = gpu.allocate(&post.shape()[1..])?;
        let pairs = gpu.allocate(if rule != 0 { &full[..] } else { &[] })?;
        let history = gpu.allocate(if rule == 2 { &full[..] } else { &[] })?;
        let dummy = &gpu.0.dummy;
        // Reuse the weight binding for the two contiguous modulation planes.
        // This keeps convolution and reward learning within eight storage buffers.
        let packed;
        let factors = if let Some(modulation) = &self.modulation {
            args[7] |= 2;
            packed = gpu.segment(|| {
                let (a, b) = modulation.evaluate(&self.weight)?;
                gpu.check(&a)?;
                gpu.check(&b)?;
                if a.tokens.is_some() || b.tokens.is_some() {
                    return Err(invalid("expected F32 modulation tensors"));
                }
                a.broadcast_to(w)?.concat(&b.broadcast_to(w)?, 0)
            })?;
            &packed
        } else {
            &self.weight
        };
        let uniform = gpu.init(&args, Usage::UNIFORM);
        let pad = padded
            .as_ref()
            .map(|dest| {
                gpu.bind(
                    &gpu.0.plasticity[3],
                    &uniform,
                    &[&pre.buffer, &dest.buffer],
                    grid_128(dest.numel()),
                )
            })
            .transpose()?;
        let trace = gpu.bind(
            &gpu.0.plasticity[0],
            &uniform,
            &[
                &input.buffer,
                &post.buffer,
                state.map_or(dummy, |s| &s.trace_pre.buffer),
                state.map_or(dummy, |s| &s.trace_post.buffer),
                &traces.buffer,
            ],
            grid_128(frame),
        )?;
        let (kernel, dispatch) = if self.conv.is_some() {
            let count = delta.numel() as u32;
            (2, [count.min(65535), count.div_ceil(65535)])
        } else {
            (1, grid_128(delta.numel()))
        };
        let update = gpu.bind(
            &gpu.0.plasticity[kernel],
            &uniform,
            &[
                &input.buffer,
                &post.buffer,
                &factors.buffer,
                reward.map_or(dummy, |r| &r.buffer),
                &traces.buffer,
                &pairs.buffer,
                &history.buffer,
                &delta.buffer,
            ],
            dispatch,
        )?;
        gpu.record(|e| {
            if let Some(s) = state {
                if let Some(v) = &s.eligibility {
                    pairs.copy_from(e, &v.buffer);
                }
                if let Some(v) = &s.trace_e {
                    history.copy_from(e, &v.buffer);
                }
            }
            e.compute(pad.iter().chain([&trace, &update]));
            let offset = (steps - 1) as u64 * frame as u64 * 4;
            e.copy_buffer_to_buffer(
                &traces.buffer,
                offset,
                &trace_pre.buffer,
                0,
                trace_pre.buffer.size(),
            );
            e.copy_buffer_to_buffer(
                &traces.buffer,
                offset + trace_pre.buffer.size(),
                &trace_post.buffer,
                0,
                trace_post.buffer.size(),
            );
            Ok((
                delta,
                GpuStdpState {
                    trace_pre,
                    trace_post,
                    eligibility: (rule != 0).then_some(pairs),
                    trace_e: (rule == 2).then_some(history),
                },
            ))
        })
    }

    /// Process a single [batch,channels,...spatial] frame without changing the learner.
    pub fn single_step_with_state(
        &self,
        pre: &GpuTensor,
        post: &GpuTensor,
        reward: Option<&GpuTensor>,
        state: Option<&GpuStdpState>,
    ) -> Result<(GpuTensor, GpuStdpState)> {
        self.multi_step_with_state(&frame(pre)?, &frame(post)?, reward, state)
    }

    /// Advance traces for one frame, returning the delta without changing weights.
    pub fn single_step(
        &mut self,
        pre: &GpuTensor,
        post: &GpuTensor,
        reward: Option<&GpuTensor>,
    ) -> Result<GpuTensor> {
        self.multi_step(&frame(pre)?, &frame(post)?, reward)
    }

    pub fn multi_step(
        &mut self,
        pre: &GpuTensor,
        post: &GpuTensor,
        reward: Option<&GpuTensor>,
    ) -> Result<GpuTensor> {
        let (delta, next) = self.multi_step_with_state(pre, post, reward, self.state.as_ref())?;
        self.state = Some(next);
        Ok(delta)
    }

    pub fn train_sequence(
        &mut self,
        pre: &GpuTensor,
        post: &GpuTensor,
        reward: Option<&GpuTensor>,
        lr: f32,
    ) -> Result<GpuTensor> {
        if !lr.is_finite() {
            return Err(invalid("expected finite STDP update scale"));
        }
        let gpu = self.weight.gpu.clone();
        let (delta, next, weight) = gpu.segment(|| {
            let (delta, next) =
                self.multi_step_with_state(pre, post, reward, self.state.as_ref())?;
            let weight = self.weight.add(&delta.scale(lr)?)?;
            Ok((delta, next, weight))
        })?;
        self.weight = weight;
        self.state = Some(next);
        Ok(delta)
    }

    pub fn train_step(
        &mut self,
        pre: &GpuTensor,
        post: &GpuTensor,
        reward: Option<&GpuTensor>,
        lr: f32,
    ) -> Result<GpuTensor> {
        self.train_sequence(&frame(pre)?, &frame(post)?, reward, lr)
    }
}
