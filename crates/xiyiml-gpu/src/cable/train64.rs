//! Loss and optimizer operations for the dedicated F64 cable path.
use super::*;

impl Gpu {
    fn train_kernels(&self) -> Result<&[ComputePipeline; 3]> {
        self.cached_program(
            &self.0.cable_train64,
            ["mse", "finish_mse", "step_sgd"],
            &[],
            include_str!("../cable_train64.wgsl"),
        )
    }
}
impl GpuHhCable64 {
    /// Apply one SGD update on the device. The old weights remain valid for
    /// outstanding forward tapes and other clones. Check convergence first
    /// when using an implicit solver.
    pub fn sgd_step(
        &mut self,
        grad: &GpuCableGradients<GpuCableTensor64>,
        rate: f64,
    ) -> Result<()> {
        self.sgd_active(grad, rate, &[true; 3], UpdateCheck::Async)
            .map(drop)
    }

    /// Reject nonfinite gradients or new weights before replacing this snapshot.
    pub fn sgd_step_checked(
        &mut self,
        grad: &GpuCableGradients<GpuCableTensor64>,
        rate: f64,
    ) -> Result<()> {
        self.sgd_active(grad, rate, &[true; 3], UpdateCheck::Checked)
            .map(drop)
    }
    pub(super) fn sgd_active(
        &mut self,
        grad: &GpuCableGradients<GpuCableTensor64>,
        rate: f64,
        active: &[bool],
        check: UpdateCheck<'_>,
    ) -> Result<Option<f64>> {
        self.apply_update(grad, active, rate, None, check)
    }

    pub(super) fn apply_update(
        &mut self,
        grad: &GpuCableGradients<V>,
        active: &[bool],
        rate: f64,
        adam: Option<&mut GpuCableAdam64>,
        check: UpdateCheck<'_>,
    ) -> Result<Option<f64>> {
        if self.geometry.is_some() != grad.grad_geometry_log_gains.is_some()
            || self.synapses.is_some() != grad.grad_synapse_log_gains.is_some()
        {
            return Err(invalid("gradient does not match HH parameters"));
        }
        let grads = std::iter::once(&grad.grad_channels)
            .chain(&grad.grad_synapse_log_gains)
            .chain(&grad.grad_geometry_log_gains)
            .collect::<Vec<_>>();
        let derivatives = grads
            .iter()
            .zip(active)
            .map(|(&d, &enabled)| enabled.then_some(d))
            .collect::<Vec<_>>();
        let (next, loss) = update64(
            &self.gpu,
            &self.parameters(),
            &derivatives,
            rate,
            adam,
            check,
            [&grad.grad_input, &grad.grad_initial]
                .into_iter()
                .chain(grads),
        )?;
        self.replace_parameters(next.into_iter());
        Ok(loss)
    }

    pub(super) fn replace_parameters(&mut self, mut tensors: impl Iterator<Item = V>) {
        for t in std::iter::once(&mut self.channels)
            .chain(&mut self.synapses)
            .chain(&mut self.geometry)
        {
            *t = tensors.next().expect("validated HH parameter count");
        }
    }
}

type V = GpuCableTensor64;

// Build a candidate snapshot before publishing either weights or moments.
// Both composed graphs and standalone cables use the same update semantics.
pub(super) fn update64<'a>(
    gpu: &Gpu,
    weights: &[&V],
    grads: &[Option<&V>],
    rate: f64,
    adam: Option<&mut GpuCableAdam64>,
    check: UpdateCheck<'_>,
    validate: impl Iterator<Item = &'a V>,
) -> Result<(Vec<V>, Option<f64>)> {
    if weights.len() != grads.len() || grads.iter().all(Option::is_none) {
        return Err(invalid("no connected trainable F64 parameters"));
    }
    for (&w, d) in weights.iter().zip(grads) {
        if let Some(d) = d {
            d.check(gpu)?;
            if w.shape() != d.shape() {
                return Err(invalid("F64 parameter gradient shape mismatch"));
            }
        }
    }
    if let Some(adam) = adam {
        return adam.apply(gpu, weights, grads, check, validate);
    }
    if !rate.is_finite() || rate <= 0. {
        return Err(invalid("F64 learning rate must be finite and positive"));
    }
    let kernel = &gpu.train_kernels()?[2];
    let [lo, hi] = bytemuck::cast(rate);
    let next = gpu.record(|enc| {
        weights
            .iter()
            .zip(grads)
            .map(|(&w, d)| {
                let Some(d) = d else { return Ok(w.clone()) };
                let output = V::allocate(gpu, w.shape())?;
                let count = w.numel() as u32;
                gpu.dispatch(
                    enc,
                    kernel,
                    &[count, 0, lo, hi],
                    &[w.buffer(), output.buffer(), d.buffer()],
                    grid_for_cable(count),
                )?;
                Ok(output)
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let mut all = validate.collect::<Vec<_>>();
    all.extend(&next);
    let loss = check.finish(gpu, all.into_iter())?;
    Ok((next, loss))
}

impl GpuCablePass<GpuCableTensor64> {
    /// Mean squared loss over all readouts and its gradients, entirely in F64.
    pub fn mse_backward(
        &self,
        target: &GpuCableTensor64,
    ) -> Result<(GpuCableTensor64, GpuCableGradients<GpuCableTensor64>)> {
        self.cell.gpu.segment(|| {
            let (loss, seed) = self.mse_seed(self.output(), target)?;
            Ok((loss, self.backward(&seed, None)?))
        })
    }

    pub(super) fn mse_seed(
        &self,
        values: &GpuCableTensor64,
        target: &GpuCableTensor64,
    ) -> Result<(GpuCableTensor64, GpuCableTensor64)> {
        values.mse_seed(target)
    }
}

impl V {
    pub(crate) fn sgd(&mut self, grad: &Self, lr: f64) -> Result<()> {
        let (mut next, _) = update64(
            self.gpu(),
            &[self],
            &[Some(grad)],
            lr,
            None,
            UpdateCheck::Async,
            std::iter::empty(),
        )?;
        *self = next.pop().unwrap();
        Ok(())
    }

    pub(super) fn mse_seed(&self, target: &Self) -> Result<(Self, Self)> {
        let gpu = self.gpu();
        target.check(gpu)?;
        if self.shape() != target.shape() {
            return Err(invalid("F64 MSE shape mismatch"));
        }
        let values = self;
        let kernels = gpu.train_kernels()?;
        let count = values.numel() as u32;
        let groups = count.div_ceil(128).min(1024);
        let params = [count, groups, 0, 0];
        let seed = GpuCableTensor64::allocate(gpu, values.shape())?;
        let sums = GpuCableTensor64::allocate(gpu, &[groups as usize])?;
        let loss = GpuCableTensor64::allocate(gpu, &[])?;
        gpu.segment(|| {
            gpu.record(|enc| {
                gpu.dispatch(
                    enc,
                    &kernels[0],
                    &params,
                    &[
                        values.buffer(),
                        seed.buffer(),
                        target.buffer(),
                        sums.buffer(),
                    ],
                    [groups, 1],
                )?;
                gpu.dispatch(
                    enc,
                    &kernels[1],
                    &params,
                    &[sums.buffer(), loss.buffer()],
                    [1, 1],
                )
            })?;
            Ok((loss, seed))
        })
    }
}
