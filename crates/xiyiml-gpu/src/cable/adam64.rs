use super::*;
use xiyiml::{optim::AdamConfig, snn::HhParameterTransfer};

/// Double-precision Adam, AdamW and AMSGrad. One optimizer follows one
/// parameter snapshot. Each step replaces the weights, preserving old tapes.
#[derive(Debug)]
pub struct GpuCableAdam64 {
    optimizer: AdamConfig,
    pub(super) step: u64,
    owner: Vec<Buffer>,
    pub(super) moments: Vec<GpuCableTensor64>,
}

fn validate(c: &AdamConfig) -> Result<()> {
    if !(c.learning_rate >= 0.
        && c.learning_rate.is_finite()
        && c.epsilon > 0.
        && c.epsilon.is_finite()
        && (0.0..1.0).contains(&c.beta1)
        && (0.0..1.0).contains(&c.beta2)
        && c.weight_decay >= 0.
        && (c.learning_rate * c.weight_decay).is_finite())
    {
        return Err(invalid("invalid F64 HH Adam configuration"));
    }
    Ok(())
}

impl GpuHhCable64 {
    pub fn adam(&self, config: AdamConfig) -> Result<GpuCableAdam64> {
        GpuCableAdam64::new(&self.gpu, &self.parameters(), config)
    }
}

impl GpuCableAdam64 {
    pub(super) fn new(
        gpu: &Gpu,
        weights: &[&GpuCableTensor64],
        config: AdamConfig,
    ) -> Result<Self> {
        validate(&config)?;
        let rows = if config.amsgrad { 3 } else { 2 };
        let moments = weights
            .iter()
            .map(|w| GpuCableTensor64::allocate(gpu, &[rows, w.numel()]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            optimizer: config,
            step: 0,
            owner: weights.iter().map(|t| t.buffer().clone()).collect(),
            moments,
        })
    }

    pub fn steps(&self) -> u64 {
        self.step
    }
    pub fn config(&self) -> &AdamConfig {
        &self.optimizer
    }
    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        let config = AdamConfig {
            learning_rate: lr,
            ..self.optimizer.clone()
        };
        validate(&config)?;
        self.optimizer = config;
        Ok(())
    }

    /// Update every parameter. The bound layer additionally respects frozen weights.
    pub fn step(
        &mut self,
        model: &mut GpuHhCable64,
        grad: &GpuCableGradients<GpuCableTensor64>,
    ) -> Result<()> {
        self.update(model, grad, &[true; 3], UpdateCheck::Async)
            .map(drop)
    }

    /// Synchronize one status word and reject nonfinite gradients, new
    /// weights or moments before advancing either the model or optimizer.
    pub fn step_checked(
        &mut self,
        model: &mut GpuHhCable64,
        grad: &GpuCableGradients<GpuCableTensor64>,
    ) -> Result<()> {
        self.update(model, grad, &[true; 3], UpdateCheck::Checked)
            .map(drop)
    }

    pub(super) fn update(
        &mut self,
        model: &mut GpuHhCable64,
        grad: &GpuCableGradients<GpuCableTensor64>,
        active: &[bool],
        check: UpdateCheck<'_>,
    ) -> Result<Option<f64>> {
        model.apply_update(grad, active, 0., Some(self), check)
    }

    pub(super) fn apply<'a>(
        &mut self,
        gpu: &Gpu,
        weights: &[&GpuCableTensor64],
        grads: &[Option<&GpuCableTensor64>],
        check: UpdateCheck<'_>,
        validate: impl Iterator<Item = &'a GpuCableTensor64>,
    ) -> Result<(Vec<GpuCableTensor64>, Option<f64>)> {
        if !weights.iter().map(|w| w.buffer()).eq(&self.owner) {
            return Err(invalid("Adam state does not match this F64 model"));
        }
        let next = self
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("HH Adam step overflow"))?;
        let c = &self.optimizer;
        let mut params = [0u32; 16];
        params[1] = u32::from(c.decoupled_weight_decay) | (u32::from(c.amsgrad) << 1);
        params[2..].copy_from_slice(bytemuck::cast_slice(&[
            c.learning_rate,
            c.beta1,
            c.beta2,
            c.epsilon,
            c.weight_decay,
            1. - c.beta1.powf(next as f64),
            1. - c.beta2.powf(next as f64),
        ]));
        let kernel = gpu.cached_program(
            &gpu.0.cable_adam64,
            ["adam64"],
            &[],
            include_str!("../cable_adam64.wgsl"),
        )?;
        let mut updated = weights.iter().copied().cloned().collect::<Vec<_>>();
        let mut moments = self.moments.clone();
        let mut ops = Vec::new();
        for (i, (w, d)) in updated.iter_mut().zip(grads).enumerate() {
            let Some(d) = d else { continue };
            let dst = GpuCableTensor64::allocate(gpu, w.shape())?;
            let m = GpuCableTensor64::allocate(gpu, self.moments[i].shape())?;
            params[0] = w.numel() as u32;
            ops.push(gpu.prepare(
                &kernel[0],
                &params,
                &[
                    w.buffer(),
                    d.buffer(),
                    self.moments[i].buffer(),
                    m.buffer(),
                    dst.buffer(),
                ],
                grid_for_cable(params[0].div_ceil(2)),
            )?);
            moments[i] = m;
            *w = dst;
        }
        gpu.record(|enc| {
            for op in ops {
                op.encode(enc);
            }
            Ok(())
        })?;
        let mut all = validate.collect::<Vec<_>>();
        all.extend(updated.iter().chain(&moments));
        let value = check.finish(gpu, all.into_iter())?;
        self.step = next;
        self.moments = moments;
        self.owner = updated.iter().map(|t| t.buffer().clone()).collect();
        Ok((updated, value))
    }
}

impl GpuCableAdam64 {
    pub(crate) fn restore_edit(
        &mut self,
        gpu: &Gpu,
        transfers: &[HhParameterTransfer],
        old: &Self,
    ) -> Result<()> {
        if self.moments.len() != transfers.len() {
            return Err(invalid("edited HH moment count mismatch"));
        }
        for m in &old.moments {
            m.check(gpu)?;
        }
        let rows = if self.optimizer.amsgrad { 3 } else { 2 };
        gpu.record(|enc| {
            for (transfer, dest) in transfers.iter().zip(&mut self.moments) {
                let (i, coords) = match transfer {
                    HhParameterTransfer::Keep(i) => (*i, None),
                    HhParameterTransfer::Resize { source, indices } => (*source, Some(indices)),
                    HhParameterTransfer::New => continue,
                };
                let source = old
                    .moments
                    .get(i)
                    .ok_or_else(|| invalid("missing original HH moment"))?;
                if let Some(coords) = coords {
                    crate::accelerate::copy_hh_moments(
                        enc,
                        source.buffer(),
                        dest.buffer(),
                        coords,
                        rows,
                        8,
                    )?;
                } else {
                    if source.shape() != dest.shape() {
                        return Err(invalid("HH parameter shape changed without a map"));
                    }
                    // F64 updates are out of place, so intact moments may share storage.
                    *dest = source.clone();
                }
            }
            Ok(())
        })?;
        self.step = old.step;
        Ok(())
    }
}
