use super::*;
use xiyiml::{
    DType,
    autograd::{module_vjp, seeded_gradients, with_forward_state},
};

pub(super) fn upload(gpu: &Gpu, inputs: &[&Tensor]) -> Result<Vec<GpuTensor>> {
    inputs
        .iter()
        .map(|x| match x.dtype() {
            DType::I64 => gpu.tokens(x),
            _ => gpu.upload(x),
        })
        .collect()
}

pub(super) fn refs(tensors: &[GpuTensor]) -> Vec<&GpuTensor> {
    tensors.iter().collect()
}

pub(super) fn download_vjp(model: &Accelerated<'_>, g: GraphGradients) -> Result<ModelGradients> {
    let ids = model.parameter_ids();
    if ids.len() != g.parameters.len() {
        return Err(invalid("parameter and gradient counts differ"));
    }
    let all = g
        .outputs
        .iter()
        .chain(g.inputs.iter().flatten())
        .chain(g.parameters.iter().flatten());
    let mut values = model.gpu().download(&all.collect::<Vec<_>>())?.into_iter();
    let outputs = values.by_ref().take(g.outputs.len()).collect();
    let mut unpack = |gradient: Option<GpuTensor>| gradient.and_then(|_| values.next());
    let inputs = g.inputs.into_iter().map(&mut unpack).collect();
    let parameters = ids
        .into_iter()
        .zip(g.parameters.into_iter().map(unpack))
        .collect();
    Ok(ModelGradients {
        outputs,
        inputs,
        parameters,
    })
}

// Training inputs are data. Never accumulate gradients into an upstream host
// graph when using the CPU backend, just as for a device upload.
fn cpu_update(
    model: &dyn Module,
    optimizer: &mut dyn Optimizer,
    inputs: &[&Tensor],
    seeds: Option<&[&Tensor]>,
) -> Result<Option<f64>> {
    with_forward_state(model, seeds, || {
        enable_grad(|| {
            let data: Vec<_> = inputs.iter().map(|x| x.detach()).collect();
            let outputs = model.forward_multi(&data.iter().collect::<Vec<_>>())?;
            let value = if let Some(seeds) = seeds {
                let gradients = seeded_gradients(&outputs, optimizer.parameters(), seeds)?;
                if gradients.iter().all(Option::is_none) {
                    return Err(invalid("graph outputs have no trainable ancestors"));
                }
                optimizer.zero_grad();
                for (p, g) in optimizer.parameters().iter().zip(gradients) {
                    if let Some(g) = g {
                        p.set_grad(g.data())?;
                    }
                }
                None
            } else {
                let [loss] = outputs.as_slice() else {
                    return Err(invalid("expected one scalar graph output"));
                };
                if !loss.requires_grad() || loss.numel() != 1 {
                    return Err(invalid("expected a differentiable scalar loss"));
                }
                let value = loss.item()?;
                optimizer.zero_grad();
                loss.backward()?;
                Some(value)
            };
            optimizer.step()?;
            Ok(value)
        })
    })
}

impl ModelRunner<'_> {
    /// Evaluate all ports without recording a host graph. Vulkan accepts F32
    /// data and I64 tokens, or F64 data for double models.
    pub fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        match &self.0 {
            Backend::Cpu(m, _) => {
                with_forward_state(*m, None, || no_grad(|| m.forward_multi(inputs)))
                    .map(|ys| ys.iter().map(Tensor::detach).collect())
            }
            Backend::Double(m) => m.forward_multi(inputs),
            Backend::Gpu(m) => {
                let outputs = m.forward_multi(&refs(&upload(m.gpu(), inputs)?))?;
                if outputs.iter().any(|x| x.tokens.is_some()) {
                    return Err(invalid("portable GPU outputs must be floating point"));
                }
                m.gpu().download(&refs(&outputs))
            }
        }
    }

    /// One forward pass and one vector-Jacobian product. This leaves existing
    /// gradients untouched. Supply one exact seed per output, including repeats.
    pub fn vjp(&self, inputs: &[&Tensor], seeds: &[&Tensor]) -> Result<ModelGradients> {
        match &self.0 {
            Backend::Double(m) => m.vjp(inputs, seeds),
            Backend::Cpu(m, _) => module_vjp(*m, inputs, seeds),
            Backend::Gpu(m) => {
                let x = upload(m.gpu(), inputs)?;
                let dy = upload(m.gpu(), seeds)?;
                download_vjp(m, m.vjp(&refs(&x), &refs(&dy))?)
            }
        }
    }

    /// SGD on a scalar output. Returns the loss before the update.
    pub fn step_objective(&mut self, inputs: &[&Tensor], lr: f32) -> Result<f64> {
        mlp::Update::sgd(lr)?;
        match &mut self.0 {
            Backend::Double(m) => m.step_objective(inputs, lr as f64, None),
            Backend::Cpu(m, opt) => cpu_update(*m, sgd_for(*m, opt, lr)?, inputs, None)?
                .ok_or_else(|| invalid("missing objective")),
            Backend::Gpu(m) => {
                let x = upload(m.gpu(), inputs)?;
                m.step_objective(&refs(&x), lr)?.to_cpu()?.item()
            }
        }
    }

    /// Apply exact output gradients with SGD, without further averaging.
    pub fn step_gradients(&mut self, inputs: &[&Tensor], seeds: &[&Tensor], lr: f32) -> Result<()> {
        mlp::Update::sgd(lr)?;
        match &mut self.0 {
            Backend::Double(m) => m.step_gradients(inputs, seeds, lr as f64, None),
            Backend::Cpu(m, opt) => {
                cpu_update(*m, sgd_for(*m, opt, lr)?, inputs, Some(seeds)).map(drop)
            }
            Backend::Gpu(m) => {
                let x = upload(m.gpu(), inputs)?;
                let dy = upload(m.gpu(), seeds)?;
                m.step_gradients(&refs(&x), &refs(&dy), lr)
            }
        }
    }
}

impl ModelAdam<'_, '_> {
    /// One scalar objective update. Returns the pre-update loss.
    pub fn step_objective(&mut self, inputs: &[&Tensor]) -> Result<f64> {
        match &mut self.0 {
            AdamBackend::Double(m, opt) => m.step_objective(inputs, 0., Some(opt)),
            AdamBackend::Cpu(m, opt, done) => {
                Self::check_cpu(*m, opt)?;
                let value = cpu_update(*m, opt.as_mut(), inputs, None)?
                    .ok_or_else(|| invalid("missing objective"))?;
                *done += 1;
                Ok(value)
            }
            AdamBackend::Gpu(opt) => {
                let x = upload(opt.model().gpu(), inputs)?;
                opt.step_objective(&refs(&x))?.to_cpu()?.item()
            }
        }
    }

    /// Apply one exact seed per graph output with the current Adam-family optimizer.
    pub fn step_gradients(&mut self, inputs: &[&Tensor], seeds: &[&Tensor]) -> Result<()> {
        match &mut self.0 {
            AdamBackend::Double(m, opt) => m.step_gradients(inputs, seeds, 0., Some(opt)),
            AdamBackend::Cpu(m, opt, done) => {
                Self::check_cpu(*m, opt)?;
                cpu_update(*m, opt.as_mut(), inputs, Some(seeds))?;
                *done += 1;
                Ok(())
            }
            AdamBackend::Gpu(opt) => {
                let x = upload(opt.model().gpu(), inputs)?;
                let dy = upload(opt.model().gpu(), seeds)?;
                opt.step_gradients(&refs(&x), &refs(&dy))
            }
        }
    }
}
