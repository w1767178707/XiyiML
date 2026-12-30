use super::*;
mod stream;
use std::any::Any;
use xiyiml::{
    DType,
    nn::{Module, StepMode},
    snn::{
        SpikingLayer,
        layer::{Delay, NeuNorm, SynapseFilter, VotingLayer},
        temporal::{Psn, PsnPattern},
    },
};

#[derive(Clone, Debug)]
pub(crate) enum Op {
    Delay(usize),
    Vote(usize),
    Filter(Option<f64>),
    Norm([usize; 3], f64),
    Project(PsnPattern, xiyiml::snn::Surrogate),
}

/// A fresh-sequence temporal layer. The time axis follows the source module's step mode.
#[derive(Clone, Debug)]
pub struct GpuTemporal {
    gpu: Gpu,
    pub(crate) op: Op,
    pub(crate) mode: StepMode,
    pub(crate) params: Vec<GpuTensor>,
    pub(crate) derivatives: crate::accelerate::SpikeDerivatives,
    config: [u32; 20],
}

#[derive(Debug)]
pub struct TemporalVjp {
    pub grad_input: GpuTensor,
    /// In the same order as the original module's parameters.
    pub grad_parameters: Vec<GpuTensor>,
}

struct Layout {
    cfg: [u32; 20],
    output: Vec<usize>,
    axis: usize,
}

fn projection(x: &Psn, cfg: &mut [u32; 20]) -> Result<Op> {
    let pattern = x.pattern();
    let valid = match pattern {
        PsnPattern::Dense(t) | PsnPattern::Masked { steps: t, .. } => {
            x.weight.shape() == [t, t] && x.bias.shape() == [t, 1]
        }
        PsnPattern::Sliding(k) => x.weight.shape() == [k] && x.bias.ndim() == 0,
    };
    if !valid {
        return Err(invalid("invalid PSN weights or bias shape"));
    }
    spikes::set_surrogate(cfg, x.surrogate())?;
    Ok(Op::Project(pattern, x.surrogate()))
}

impl GpuTemporal {
    pub(crate) fn frame_local(&self) -> bool {
        matches!(
            self.op,
            Op::Vote(_) | Op::Delay(0) | Op::Project(PsnPattern::Sliding(1), _)
        )
    }

    /// Supports Delay, VotingLayer, SynapseFilter, NeuNorm, Psn and `SpikingLayer<Psn>`.
    pub fn from_cpu<M: Module + 'static>(gpu: &Gpu, layer: &M) -> Result<Self> {
        Self::layer(gpu, layer)?
            .ok_or_else(|| invalid("unsupported temporal layer or streaming mode"))
    }

    pub(super) fn layer(gpu: &Gpu, layer: &dyn Any) -> Result<Option<Self>> {
        let mut config = [0; 20];
        let (source, op): (&dyn Module, Op) = if let Some(x) = layer.downcast_ref::<Delay>() {
            (x, Op::Delay(x.delay_steps()))
        } else if let Some(x) = layer.downcast_ref::<VotingLayer>() {
            (x, Op::Vote(x.group_size()))
        } else if let Some(x) = layer.downcast_ref::<SynapseFilter>() {
            if x.w().is_some_and(|w| w.ndim() != 0) {
                return Err(invalid("expected scalar synapse weight"));
            }
            (x, Op::Filter(x.fixed_rate()))
        } else if let Some(x) = layer.downcast_ref::<NeuNorm>() {
            let [c, h, w] = x.dimensions();
            if x.w.shape() != [c, h, w] && x.w.shape() != [1, h, w] {
                return Err(invalid("invalid NeuNorm weights"));
            }
            (x, Op::Norm(x.dimensions(), x.decay()))
        } else if let Some(x) = layer.downcast_ref::<Psn>() {
            (x, projection(x, &mut config)?)
        } else if let Some(x) = layer.downcast_ref::<SpikingLayer<Psn>>() {
            config[17] = x.is_rate() as u32;
            (x, projection(x.cell(), &mut config)?)
        } else {
            return Ok(None);
        };
        let mode = source.step_mode().unwrap_or(StepMode::BatchFirst);
        if mode == StepMode::Single
            && matches!(
                op,
                Op::Project(PsnPattern::Dense(_) | PsnPattern::Masked { .. }, _)
            )
        {
            return Ok(None);
        }
        let params = source
            .parameters()
            .iter()
            .map(|p| {
                if p.dtype() != DType::F32
                    || !p.cpu_read(|a| a.iter().all(|v| v.is_finite()), |_| false)?
                {
                    return Err(invalid("GPU temporal layers require finite F32 parameters"));
                }
                gpu.upload(p)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self {
            gpu: gpu.clone(),
            op,
            mode,
            params,
            config,
            derivatives: Default::default(),
        }))
    }

    /// Split a PSN into a time projection and a separate spiking readout.
    /// Stage 3 retains the projected input rather than applying its threshold.
    pub(crate) fn separate_readout(&mut self) -> bool {
        self.config[1] = 3;
        std::mem::take(&mut self.config[17]) != 0
    }

    /// Keep the weight-dependent term of a projection. The synapse-only
    /// learn flag is free for PSN and NeuNorm. Omitting the identity term
    /// in the kernel avoids cancellation when |x| is much larger than |v dw|.
    pub(crate) fn weight_only(&mut self) {
        debug_assert!(matches!(self.op, Op::Project(..) | Op::Norm(..)));
        self.config[7] = 1;
    }

    pub fn parameters(&self) -> &[GpuTensor] {
        &self.params
    }

    fn layout(&self, x: &GpuTensor) -> Result<Layout> {
        self.gpu.check(x)?;
        if x.tokens.is_some() {
            return Err(invalid("temporal inputs must be floating point"));
        }
        let mut cfg = self.config;
        let mut output = x.shape.clone();
        let mut axis = 0;
        cfg[2] = x.numel() as u32;
        if let Op::Vote(size) = self.op {
            let last = output
                .last_mut()
                .filter(|v| **v >= size)
                .ok_or_else(|| invalid("voting needs at least one full group"))?;
            cfg[0] = 1;
            cfg[5] = *last as u32;
            cfg[6] = size as u32;
            *last /= size;
            cfg[2] = output.iter().product::<usize>() as u32;
            return Ok(Layout { cfg, output, axis });
        }
        if output.len() < 2 {
            return Err(invalid("temporal layers need time and batch axes"));
        }
        axis = match self.mode {
            StepMode::TimeMajor => 0,
            StepMode::TimeLast => output.len() - 1,
            StepMode::BatchFirst => 1,
            StepMode::Single => unreachable!(),
        };
        let steps = output[axis];
        let width = x.numel() / steps;
        cfg[3] = steps as u32;
        cfg[4] = output[axis + 1..].iter().product::<usize>() as u32;
        cfg[5] = width as u32;
        match self.op {
            Op::Vote(_) => unreachable!(),
            Op::Delay(k) => cfg[6] = k.min(steps) as u32,
            Op::Filter(rate) => {
                cfg[0] = 2;
                cfg[2] = width as u32;
                cfg[7] = rate.is_none() as u32;
                cfg[8] = (rate.unwrap_or_default() as f32).to_bits();
            }
            Op::Norm(dims, k) => {
                let mut frame = output.clone();
                frame.remove(axis);
                if frame[1..] != dims {
                    return Err(invalid(
                        "NeuNorm expects a matching [batch, channels, height, width] frame",
                    ));
                }
                cfg[0] = 3;
                cfg[2] = (width / dims[0]) as u32;
                cfg[8] = (k as f32).to_bits();
                cfg[11] = dims[0] as u32;
                cfg[12] = (dims[1] * dims[2]) as u32;
                cfg[15] = (self.params[0].shape[0] == 1) as u32;
                cfg[16] = (((1. - k) / (dims[0] as f64).powi(2)) as f32).to_bits();
            }
            Op::Project(pattern, _) => {
                cfg[0] = 4;
                let (rows, order, lambda) = match pattern {
                    PsnPattern::Dense(n) => (n, n, 0.),
                    PsnPattern::Masked {
                        steps: n,
                        order,
                        lambda,
                    } => (n, order, lambda),
                    PsnPattern::Sliding(k) => {
                        cfg[0] = 5;
                        (1, k, 1.)
                    }
                };
                if cfg[0] == 4 && steps != rows && !(steps < rows && lambda == 1.) {
                    return Err(invalid("input duration does not match PSN weights"));
                }
                cfg[6] = order.min(u32::MAX as usize) as u32;
                cfg[8] = ((1. - lambda) as f32).to_bits();
                cfg[18] = rows as u32;
                cfg[19] = self.params[0].numel() as u32;
                if cfg[17] != 0 {
                    output.remove(axis);
                }
            }
        }
        Ok(Layout { cfg, output, axis })
    }

    fn run(
        &self,
        cfg: &[u32; 20],
        x: &GpuTensor,
        seed: &GpuTensor,
        y: &GpuTensor,
        dst: &GpuTensor,
        partial: &Buffer,
    ) -> Result<()> {
        self.dispatch(cfg, [x, seed, y], dst, partial, None)
    }

    fn dispatch(
        &self,
        cfg: &[u32; 20],
        [x, seed, y]: [&GpuTensor; 3],
        dst: &GpuTensor,
        partial: &Buffer,
        initial: Option<&GpuTensor>,
    ) -> Result<()> {
        let buffers = [
            &x.buffer,
            &seed.buffer,
            &dst.buffer,
            partial,
            &self.params.first().unwrap_or(x).buffer,
            &initial.or_else(|| self.params.get(1)).unwrap_or(x).buffer,
            &y.buffer,
        ];
        let groups = cfg[2].div_ceil(128);
        self.gpu.record(|e| {
            self.gpu.dispatch(
                e,
                &self.gpu.0.temporal[0],
                cfg,
                &buffers,
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })
    }

    pub fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        if self.mode == StepMode::Single && !matches!(self.op, Op::Vote(_)) {
            let out = self.time_major().forward(&x.as_single_frame()?)?;
            return out.reshape(x.shape());
        }
        let Layout { cfg, output, axis } = self.layout(x)?;
        if matches!(self.op, Op::Delay(0) | Op::Vote(1)) {
            return Ok(x.clone());
        }
        let dst = self
            .gpu
            .allocate(if cfg[17] == 0 { &output } else { x.shape() })?;
        self.gpu.segment(|| {
            self.run(&cfg, x, x, x, &dst, &self.gpu.0.dummy)?;
            if cfg[17] == 0 {
                Ok(dst)
            } else {
                dst.mean_dim(axis as isize, false)
            }
        })
    }

    /// Input and parameter gradients of a sequence or firing-rate output.
    pub fn vjp(&self, x: &GpuTensor, grad: &GpuTensor) -> Result<TemporalVjp> {
        self.gpu.segment(|| {
            if matches!(self.op, Op::Filter(_)) {
                self.reverse(x, &self.forward(x)?, grad)
            } else {
                self.reverse(x, x, grad)
            }
        })
    }

    pub(super) fn reverse(
        &self,
        x: &GpuTensor,
        y: &GpuTensor,
        grad: &GpuTensor,
    ) -> Result<TemporalVjp> {
        self.gpu.check(grad)?;
        if grad.tokens.is_some() {
            return Err(invalid("temporal gradients must be floating point"));
        }
        if self.mode == StepMode::Single && !matches!(self.op, Op::Vote(_)) {
            let mut v = self.time_major().reverse(
                &x.as_single_frame()?,
                &y.as_single_frame()?,
                &grad.as_single_frame()?,
            )?;
            v.grad_input = v.grad_input.reshape(x.shape())?;
            return Ok(v);
        }
        let Layout {
            mut cfg, output, ..
        } = self.layout(x)?;
        if grad.shape != output {
            return Err(invalid("temporal gradient shape mismatch"));
        }
        let projected = cfg[1] == 3;
        cfg[1] = 1;
        if matches!(self.op, Op::Vote(_)) {
            cfg[2] = x.numel() as u32;
        }
        let dx = self.gpu.allocate(x.shape())?;
        let mut grads = Vec::new();
        if matches!(self.op, Op::Project(..)) {
            let dz = if projected {
                grad.clone()
            } else {
                let dz = self.gpu.allocate(x.shape())?;
                self.run(&cfg, x, grad, y, &dz, &self.gpu.0.dummy)?;
                dz
            };
            cfg[1] = 2;
            self.run(&cfg, x, &dz, y, &dx, &self.gpu.0.dummy)?;
            let dw = self.gpu.allocate(self.params[0].shape())?;
            let db = self.gpu.allocate(self.params[1].shape())?;
            let groups = (dw.numel() + db.numel()) as u32;
            self.gpu.record(|e| {
                self.gpu.dispatch(
                    e,
                    &self.gpu.0.temporal[1],
                    &cfg,
                    &[&x.buffer, &dz.buffer, &dw.buffer, &db.buffer],
                    [groups.min(65535), groups.div_ceil(65535)],
                )
            })?;
            grads.extend([dw, db]);
        } else if let Some(w) = self.params.first() {
            let tmp = self.gpu.allocate(&[cfg[5] as usize])?;
            self.run(&cfg, x, grad, y, &dx, &tmp.buffer)?;
            grads.push(weight_grad(&tmp, w)?);
        } else {
            self.run(&cfg, x, grad, y, &dx, &self.gpu.0.dummy)?;
        }
        Ok(TemporalVjp {
            grad_input: dx,
            grad_parameters: grads,
        })
    }
}

fn weight_grad(tmp: &GpuTensor, w: &GpuTensor) -> Result<GpuTensor> {
    if w.numel() == 1 {
        tmp.sum()?.reshape(w.shape())
    } else {
        tmp.reshape(&[tmp.numel() / w.numel(), w.numel()])?
            .sum_dim(0, false)?
            .reshape(w.shape())
    }
}
