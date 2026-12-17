use super::{training::LayerStep, *};
use xiyiml::{
    DType,
    snn::{
        coding::{DsrNeuron, FewSpikeNode, HgNode, OutlierAwareThresholdNode},
        conversion::ChannelVoltageScaler,
        encoding::{PopulationEncoder, PopulationMode},
        functional::SpikeCoding,
        quantize::AffineKBit,
        timing::GaussianTuning,
    },
};

#[derive(Debug, Clone)]
pub(super) enum Coding {
    Spike(SpikeCoding),
    Few(GpuFewSpike),
    Voltage(GpuTensor, isize),
    Quant(GpuTensor, GpuTensor, f32),
    Tuning(GpuTensor, GpuTensor, f32),
    Population(Population),
    Dsr(Dsr),
}

fn dispatch(gpu: &Gpu, op: usize, p: &[u32; 32], args: &[&Buffer]) -> Result<()> {
    let groups = p[0].div_ceil(128);
    gpu.record(|enc| {
        gpu.dispatch(
            enc,
            &gpu.0.coding[op],
            p,
            args,
            [groups.min(65535), groups.div_ceil(65535)],
        )
    })
}

fn positive(x: f32) -> bool {
    x.is_finite() && x > 0.
}

impl Coding {
    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let layer = if let Some(l) = any.downcast_ref::<SpikeCoding>() {
            Self::Spike(*l)
        } else if let Some(l) = any.downcast_ref::<FewSpikeNode>() {
            Self::Few(GpuFewSpike::from_cpu(gpu, l)?)
        } else if let Some(l) = any.downcast_ref::<HgNode>() {
            Self::Few(GpuFewSpike::from_hg(gpu, l)?)
        } else if let Some(l) = any.downcast_ref::<OutlierAwareThresholdNode>() {
            Self::Few(GpuFewSpike::from_outlier_aware(gpu, l)?)
        } else if let Some(l) = any.downcast_ref::<PopulationEncoder>() {
            if l.mode() == PopulationMode::Poisson {
                return Ok(None);
            }
            if l.mean.shape() != l.std.shape()
                || !matches!(l.mean.shape().as_slice(), [1, _, _])
                || l.steps() > u32::MAX as usize
                || !l.std.data().iter().all(|&x| positive(x as f32))
                || !l.mean.data().iter().all(|&x| (x as f32).is_finite())
            {
                return Err(invalid("invalid population tuning parameters"));
            }
            Self::Population(Population {
                mean: gpu.upload(&l.mean)?,
                std: gpu.upload(&l.std)?,
                steps: l.steps(),
                spikes: l.mode() == PopulationMode::Deterministic,
            })
        } else if let Some(l) = any.downcast_ref::<ChannelVoltageScaler>() {
            let scale = l.scale().to_dtype(DType::F32)?;
            if scale.ndim() > 1 || !scale.data().iter().all(|&v| positive(v as f32)) {
                return Err(invalid("invalid F32 voltage scales"));
            }
            Self::Voltage(gpu.upload(&scale)?, l.channel_dim())
        } else if let Some(l) = any.downcast_ref::<AffineKBit>() {
            if !(1..=24).contains(&l.bits()) || l.weight.shape() != l.bias.shape() {
                return Err(invalid(
                    "quantization requires 1..24 bits and matching affine shapes",
                ));
            }
            Self::Quant(
                gpu.upload(&l.weight)?,
                gpu.upload(&l.bias)?,
                ((1u32 << l.bits()) - 1) as f32,
            )
        } else if let Some(l) = any.downcast_ref::<GaussianTuning>() {
            if l.mu.ndim() != 2
                || l.mu.shape() != l.sigma2.shape()
                || !positive(l.duration as f32)
                || !l.mu.data().iter().all(|v| v.is_finite())
                || !l.sigma2.data().iter().all(|&s| positive(s as f32))
            {
                return Err(invalid("invalid Gaussian tuning table"));
            }
            Self::Tuning(
                gpu.upload(&l.mu)?,
                gpu.upload(&l.sigma2)?,
                l.duration as f32,
            )
        } else if let Some(l) = any.downcast_ref::<DsrNeuron>() {
            Self::Dsr(Dsr::new(gpu, l, None, false)?)
        } else if let Some(l) = any.downcast_ref::<SpikingLayer<DsrNeuron>>() {
            if l.step_mode() == Some(StepMode::Single) {
                return Ok(None);
            }
            Self::Dsr(Dsr::new(gpu, l.cell(), l.step_mode(), l.is_rate())?)
        } else {
            return Ok(None);
        };
        Ok(Some(layer))
    }

    pub(super) fn parameters(&self) -> Vec<&GpuTensor> {
        match self {
            Self::Spike(_) | Self::Few(_) | Self::Voltage(..) | Self::Tuning(..) => vec![],
            Self::Quant(w, b, _) => vec![w, b],
            Self::Population(p) => vec![&p.mean, &p.std],
            Self::Dsr(d) => vec![&d.threshold],
        }
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        match self {
            Self::Few(op) => op.single_step(x),
            Self::Spike(op) => match *op {
                SpikeCoding::MultiLevel { maximum, window } => x.levels(maximum, window, None),
                SpikeCoding::ToBinary { slots } => x.spike_count_to_binary(slots),
                SpikeCoding::BinSum { slots } => x.temporal_bin_sum(slots),
            },
            Self::Voltage(scale, dim) => {
                if scale.shape().is_empty() {
                    return x.mul(scale);
                }
                let rank = x.shape().len();
                let axis = if *dim < 0 { rank as isize + dim } else { *dim } as usize;
                if x.shape().get(axis) != Some(&scale.numel()) {
                    return Err(invalid("voltage channels mismatch"));
                }
                let mut shape = vec![1; rank];
                shape[axis] = scale.numel();
                x.mul(&scale.reshape(&shape)?)
            }
            Self::Quant(w, b, levels) => quant(x, w, b, *levels, false),
            Self::Tuning(mu, sigma, duration) => tune(x, mu, sigma, *duration, None),
            Self::Population(p) => p.forward(x),
            Self::Dsr(d) => d.forward(x),
        }
    }
    pub(super) fn reverse(
        &self,
        x: &GpuTensor,
        dy: &GpuTensor,
        params: &[Tensor],
        step: &mut LayerStep<'_>,
        need_input: bool,
    ) -> Result<Option<GpuTensor>> {
        match self {
            Self::Few(op) => need_input.then(|| op.single_step_vjp(x, dy)).transpose(),
            Self::Spike(op) => need_input
                .then(|| match *op {
                    SpikeCoding::MultiLevel { maximum, window } => {
                        x.multi_level_spike_count_vjp(maximum, window, dy)
                    }
                    SpikeCoding::ToBinary { slots } => x.spike_count_to_binary_vjp(slots, dy),
                    SpikeCoding::BinSum { slots } => x.temporal_bin_sum_vjp(slots, dy),
                })
                .transpose(),
            Self::Voltage(..) => need_input.then(|| self.forward(dy)).transpose(),
            Self::Quant(w, b, levels) => {
                let dx = need_input
                    .then(|| dy.mul(w)?.fold_to(x.shape()))
                    .transpose()?;
                if params[0].requires_grad() {
                    let q = quant(x, w, b, *levels, true)?;
                    step.apply(0, w, &dy.mul(&q)?.fold_to(w.shape())?)?;
                }
                if params[1].requires_grad() {
                    step.apply(1, b, &dy.fold_to(b.shape())?)?;
                }
                Ok(dx)
            }
            Self::Tuning(mu, sigma, duration) => need_input
                .then(|| tune(x, mu, sigma, *duration, Some(dy)))
                .transpose(),
            Self::Population(p) => {
                let (dm, ds) = p.reverse(x, dy)?;
                let dx = if need_input {
                    Some(dm.sum_dim(2, false)?.scale(-1.)?)
                } else {
                    None
                };
                if params[0].requires_grad() {
                    step.apply(0, &p.mean, &dm.sum_dim(0, true)?)?;
                }
                if params[1].requires_grad() {
                    step.apply(1, &p.std, &ds.sum_dim(0, true)?)?;
                }
                Ok(dx)
            }
            Self::Dsr(d) => {
                let (dx, dw) = d.reverse(x, dy)?;
                if params[0].requires_grad() {
                    step.apply(0, &d.threshold, &dw)?;
                }
                Ok(need_input.then_some(dx))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Population {
    mean: GpuTensor,
    std: GpuTensor,
    steps: usize,
    spikes: bool,
}
impl Population {
    fn layout(&self, x: &GpuTensor) -> Result<([usize; 3], [u32; 5], [u32; 2])> {
        let width = self.mean.numel();
        if x.shape.len() != 2 || x.shape[1] != self.mean.shape[1] || x.tokens.is_some() {
            return Err(invalid("population encoder expects [batch, features]"));
        }
        let shape = [x.shape[0], self.steps, width];
        x.gpu.bytes(&shape)?;
        let n = (shape[0] * width) as u32;
        let groups = n.div_ceil(128);
        Ok((
            shape,
            [
                n,
                width as u32,
                self.mean.shape[2] as u32,
                self.steps as u32,
                self.spikes as u32,
            ],
            [groups.min(65535), groups.div_ceil(65535)],
        ))
    }
    fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let gpu = &x.gpu;
        let (shape, params, grid) = self.layout(x)?;
        let y = gpu.allocate(&shape)?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &gpu.0.population[0],
                &params,
                &[&x.buffer, &self.mean.buffer, &self.std.buffer, &y.buffer],
                grid,
            )
        })?;
        Ok(y)
    }
    fn reverse(&self, x: &GpuTensor, dy: &GpuTensor) -> Result<(GpuTensor, GpuTensor)> {
        let gpu = &x.gpu;
        let (shape, params, grid) = self.layout(x)?;
        if dy.shape() != shape {
            return Err(invalid("population gradient shape mismatch"));
        }
        let shape = [shape[0], self.mean.shape[1], self.mean.shape[2]];
        let dm = gpu.allocate(&shape)?;
        let ds = gpu.allocate(&shape)?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &gpu.0.population[1],
                &params,
                &[
                    &x.buffer,
                    &self.mean.buffer,
                    &self.std.buffer,
                    &dm.buffer,
                    &dy.buffer,
                    &ds.buffer,
                ],
                grid,
            )
        })?;
        Ok((dm, ds))
    }
}

fn quant(x: &GpuTensor, w: &GpuTensor, b: &GpuTensor, levels: f32, raw: bool) -> Result<GpuTensor> {
    let (shape, mut p) = x.binary_params(0, w)?;
    let y = x.gpu.allocate(&shape)?;
    p[0] = y.numel() as u32;
    p[3] = u32::from(raw);
    p[4] = levels.to_bits();
    dispatch(&x.gpu, 0, &p, &[&x.buffer, &w.buffer, &y.buffer, &b.buffer])?;
    Ok(y)
}

fn tune(
    x: &GpuTensor,
    mu: &GpuTensor,
    sigma: &GpuTensor,
    duration: f32,
    dy: Option<&GpuTensor>,
) -> Result<GpuTensor> {
    let &[batch, c, sites] = x
        .shape()
        .as_array::<3>()
        .ok_or_else(|| invalid("Gaussian tuning expects [B,C,S]"))?;
    if c != mu.shape()[0] {
        return Err(invalid("Gaussian tuning channel mismatch"));
    }
    let units = mu.shape()[1];
    x.gpu.bytes(&[batch, c, sites, units])?;
    let dims = [batch, c * sites * units];
    let out = x
        .gpu
        .allocate(if dy.is_some() { x.shape() } else { &dims })?;
    let mut p = [0u32; 32];
    p[..5].copy_from_slice(&[
        out.numel() as u32,
        c as u32,
        sites as u32,
        units as u32,
        duration.to_bits(),
    ]);
    let mut args: Vec<&Buffer> = vec![&x.buffer, &mu.buffer, &out.buffer, &sigma.buffer];
    if let Some(g) = dy {
        args.push(&g.buffer);
    }
    dispatch(&x.gpu, 1 + usize::from(dy.is_some()), &p, &args)?;
    Ok(out)
}

#[derive(Debug, Clone)]
pub(super) struct Dsr {
    threshold: GpuTensor,
    weights: GpuTensor,
    mode: Option<StepMode>,
    rate: bool,
    lif: bool,
    coefficients: [f32; 8],
}

impl Dsr {
    fn new(gpu: &Gpu, layer: &DsrNeuron, mode: Option<StepMode>, rate: bool) -> Result<Self> {
        let (cfg, leak) = layer.dynamics();
        let (tau, dt) = leak.unwrap_or((1., 1.));
        let beta = if leak.is_some() {
            (-dt / tau).exp()
        } else {
            0.
        };
        let min = cfg.lower_bound as f32;
        let alpha = cfg.alpha as f32;
        let raw = layer.threshold.item()? as f32;
        let limit = raw.max(min) / (dt as f32) * (tau as f32);
        if layer.threshold.ndim() != 0
            || !raw.is_finite()
            || ![limit, min, alpha * raw.max(min), dt as f32, tau as f32]
                .into_iter()
                .all(positive)
        {
            return Err(invalid("invalid F32 DSR parameters"));
        }
        gpu.bytes(&[cfg.steps])?;
        let weights = (0..cfg.steps)
            .map(|t| {
                if leak.is_some() {
                    (-((cfg.steps - 1 - t) as f64) * (dt / tau)).exp()
                } else {
                    1.
                }
            })
            .collect::<Vec<_>>();
        let sum = weights.iter().sum::<f64>() as f32;
        let high = (cfg.steps as f64 * dt * cfg.threshold_grad_scale) as f32;
        if !high.is_finite() {
            return Err(invalid("invalid F32 DSR threshold scale"));
        }
        Ok(Self {
            threshold: gpu.upload(&layer.threshold)?,
            weights: gpu.upload(&Tensor::new_with_dtype(weights, [cfg.steps], DType::F32)?)?,
            mode,
            rate,
            lif: leak.is_some(),
            coefficients: [
                alpha,
                min,
                tau as f32,
                dt as f32,
                beta as f32,
                (1. - beta) as f32,
                high,
                sum,
            ],
        })
    }
    fn layout(&self, x: &GpuTensor) -> Result<([u32; 32], Vec<usize>)> {
        let mut shape = x.shape().to_vec();
        if shape.is_empty() || self.mode.is_some() && shape.len() < 2 {
            return Err(invalid("missing DSR sequence axes"));
        }
        let axis = match self.mode {
            Some(StepMode::TimeLast) => shape.len() - 1,
            Some(StepMode::BatchFirst) => 1,
            _ => 0,
        };
        let steps = shape[axis];
        if steps != self.weights.numel() {
            return Err(invalid("wrong DSR time dimension"));
        }
        let stride = shape[axis + 1..].iter().product::<usize>();
        let mut p = [0; 32];
        p[..4].copy_from_slice(&[
            (x.numel() / steps) as u32,
            steps as u32,
            stride as u32,
            u32::from(self.rate) + 2 * u32::from(self.lif),
        ]);
        p[4..12].copy_from_slice(&self.coefficients.map(f32::to_bits));
        if self.rate {
            shape.remove(axis);
        }
        Ok((p, shape))
    }
    fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let (p, shape) = self.layout(x)?;
        let y = x.gpu.allocate(&shape)?;
        dispatch(
            &x.gpu,
            3,
            &p,
            &[&x.buffer, &self.threshold.buffer, &y.buffer],
        )?;
        Ok(y)
    }
    fn reverse(&self, x: &GpuTensor, dy: &GpuTensor) -> Result<(GpuTensor, GpuTensor)> {
        let (p, shape) = self.layout(x)?;
        if dy.shape() != shape {
            return Err(invalid("wrong DSR gradient shape"));
        }
        let dx = x.gpu.allocate(x.shape())?;
        let dw = x.gpu.allocate(&[p[0] as usize])?;
        dispatch(
            &x.gpu,
            4,
            &p,
            &[
                &x.buffer,
                &self.threshold.buffer,
                &dx.buffer,
                &self.weights.buffer,
                &dy.buffer,
                &dw.buffer,
            ],
        )?;
        Ok((dx, dw))
    }
}
