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

pub(super) fn download_vjp(
    model: &Accelerated<'_>,
    compute: impl FnOnce() -> Result<GraphGradients>,
) -> Result<ModelGradients> {
    let (encoder, g) = model.gpu().capture(compute)?;
    let ids = model.parameter_ids();
    if ids.len() != g.parameters.len() {
        return Err(invalid("parameter and gradient counts differ"));
    }
    let all = g
        .outputs
        .iter()
        .chain(g.inputs.iter().flatten())
        .chain(g.parameters.iter().flatten());
    let mut values = model
        .gpu()
        .download_after(Some(encoder), &all.collect::<Vec<_>>())?
        .into_iter();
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
    /// Retain F64 state and history across calls to a model with one stateful spike site.
    pub fn spike_tape_f64(&self) -> Result<crate::SpikeTape64<'_>> {
        self.double_graph()?.spike_tape()
    }
    /// Record a composed F64 graph with independent spike state per invocation site.
    pub fn spike_graph_tape_f64(&self) -> Result<crate::SpikeGraphTape64<'_>> {
        self.double_graph()?.spike_graph_tape()
    }

    /// Apply resident F64 parameter gradients with checked SGD, without averaging.
    pub fn apply_gradients_f64(
        &mut self,
        gradients: &[Option<GpuTensor64>],
        rate: f64,
    ) -> Result<()> {
        self.double_graph_mut()?
            .apply_device_gradients(gradients, rate, None)
    }

    /// Evaluate an F32 graph from device buffers without an implicit download.
    pub fn forward_resident(&self, inputs: &[&GpuTensor]) -> Result<Vec<GpuTensor>> {
        match &self.0 {
            Backend::Gpu(m) => m.forward_multi(inputs),
            _ => Err(invalid("expected an F32 GPU binding")),
        }
    }
    /// Evaluate an F64 graph from device buffers without an implicit download.
    pub fn forward_resident_f64(&self, inputs: &[&GpuTensor64]) -> Result<Vec<GpuTensor64>> {
        self.double_graph()?.resident_forward(inputs)
    }
    /// Return F32 outputs and VJPs in device storage, in parameter_ids order.
    pub fn vjp_resident(
        &self,
        inputs: &[&GpuTensor],
        seeds: &[&GpuTensor],
    ) -> Result<GraphGradients> {
        match &self.0 {
            Backend::Gpu(m) => m.vjp(inputs, seeds),
            _ => Err(invalid("expected an F32 GPU binding")),
        }
    }
    /// Return F64 outputs and VJPs in device storage, in parameter_ids order.
    pub fn vjp_resident_f64(
        &self,
        inputs: &[&GpuTensor64],
        seeds: &[&GpuTensor64],
    ) -> Result<GraphGradients<GpuTensor64>> {
        self.double_graph()?.resident_vjp(inputs, seeds)
    }

    /// Backpropagate through the actual iterations of a resident F32 step graph.
    /// Pass None for an unbounded loop only if the condition eventually stops.
    pub fn while_vjp<P: xiyiml::nn::control_flow::Predicate>(
        &self,
        initial: &[&GpuTensor],
        limit: Option<usize>,
        condition: impl FnMut(usize, &[GpuTensor]) -> Result<P>,
        seeds: impl FnOnce(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<(GraphGradients, usize)> {
        match &self.0 {
            Backend::Gpu(m) => m.while_vjp(initial, limit, condition, seeds),
            _ => Err(invalid("expected an F32 GPU binding")),
        }
    }

    /// Double-precision version of [Self::while_vjp].
    pub fn while_vjp_f64<P: xiyiml::nn::control_flow::Predicate>(
        &self,
        initial: &[&GpuTensor64],
        limit: Option<usize>,
        condition: impl FnMut(usize, &[GpuTensor64]) -> Result<P>,
        seeds: impl FnOnce(&[GpuTensor64]) -> Result<Vec<GpuTensor64>>,
    ) -> Result<(GraphGradients<GpuTensor64>, usize)> {
        self.double_graph()?
            .loop_gradients(initial, crate::control_flow::Eager(limit, condition, seeds))
    }

    /// Differentiate an F32 loop whose predicate runs on the device.
    /// An integer bound records all candidate shapes and seeds in one pass.
    /// Pass `None` or [crate::DeviceLoop::chunked] to record as needed and
    /// build the seed just once at the real terminal state. Keep closures pure.
    pub fn device_while_vjp(
        &self,
        initial: &[&GpuTensor],
        schedule: impl Into<crate::DeviceLoop>,
        condition: impl FnMut(usize, &[GpuTensor]) -> Result<GpuTensor>,
        seeds: impl FnMut(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<(GraphGradients, usize)> {
        match &self.0 {
            Backend::Gpu(m) => m.device_while_vjp(initial, schedule, condition, seeds),
            _ => Err(invalid("expected an F32 GPU binding")),
        }
    }

    /// F64 variant of [Self::device_while_vjp].
    pub fn device_while_vjp_f64(
        &self,
        initial: &[&GpuTensor64],
        schedule: impl Into<crate::DeviceLoop>,
        condition: impl FnMut(usize, &[GpuTensor64]) -> Result<GpuTensor64>,
        seeds: impl FnMut(&[GpuTensor64]) -> Result<Vec<GpuTensor64>>,
    ) -> Result<(GraphGradients<GpuTensor64>, usize)> {
        self.double_graph()?.loop_gradients(
            initial,
            crate::control_flow::Guarded(schedule.into(), condition, seeds),
        )
    }

    /// Apply a one-input, one-output row-wise F32 graph repeatedly and retain
    /// rows with positive scores after each step. Scores and selection decisions
    /// are discrete. The seed has the full padded shape; dropped rows have zero
    /// input gradients. Use [crate::GpuRows::more_than] for device predicates.
    pub fn device_rows_vjp(
        &self,
        initial: &GpuTensor,
        schedule: impl Into<crate::DeviceLoop>,
        condition: impl FnMut(usize, &crate::GpuRows) -> Result<GpuTensor>,
        scores: impl FnMut(&GpuTensor) -> Result<GpuTensor>,
        seeds: impl FnMut(&crate::GpuRows) -> Result<GpuTensor>,
    ) -> Result<(crate::GpuRowGradients, usize)> {
        let Backend::Gpu(m) = &self.0 else {
            return Err(invalid("expected an F32 GPU binding"));
        };
        m.loop_gradients(
            &[initial],
            crate::control_flow::RowDriver(schedule.into(), condition, scores, seeds),
        )
        .map(crate::GpuRowGradients::from_graph)
    }

    /// F64 variant of [Self::device_rows_vjp].
    pub fn device_rows_vjp_f64(
        &self,
        initial: &GpuTensor64,
        schedule: impl Into<crate::DeviceLoop>,
        condition: impl FnMut(usize, &crate::GpuRows<GpuTensor64>) -> Result<GpuTensor64>,
        scores: impl FnMut(&GpuTensor64) -> Result<GpuTensor64>,
        seeds: impl FnMut(&crate::GpuRows<GpuTensor64>) -> Result<GpuTensor64>,
    ) -> Result<(crate::GpuRowGradients<GpuTensor64>, usize)> {
        self.double_graph()?
            .loop_gradients(
                &[initial],
                crate::control_flow::RowDriver(schedule.into(), condition, scores, seeds),
            )
            .map(crate::GpuRowGradients::from_graph)
    }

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
                let inputs = upload(m.gpu(), inputs)?;
                m.gpu()
                    .compute_host_multi(|| m.forward_multi(&refs(&inputs)))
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
                download_vjp(m, || m.vjp(&refs(&x), &refs(&dy)))
            }
        }
    }

    /// SGD on a scalar output. Returns the loss before the update.
    pub fn step_objective(&mut self, inputs: &[&Tensor], lr: impl Into<f64>) -> Result<f64> {
        let lr = self.sgd_rate(lr)?;
        match &mut self.0 {
            Backend::Double(m) => m.step_objective(inputs, lr, None),
            Backend::Cpu(m, opt) => cpu_update(*m, sgd_for(*m, opt, lr)?, inputs, None)?
                .ok_or_else(|| invalid("missing objective")),
            Backend::Gpu(m) => {
                let x = upload(m.gpu(), inputs)?;
                m.step_objective(&refs(&x), lr as f32)?.to_cpu()?.item()
            }
        }
    }

    /// Apply exact output gradients with SGD, without further averaging.
    pub fn step_gradients(
        &mut self,
        inputs: &[&Tensor],
        seeds: &[&Tensor],
        lr: impl Into<f64>,
    ) -> Result<()> {
        let lr = self.sgd_rate(lr)?;
        match &mut self.0 {
            Backend::Double(m) => m.step_gradients(inputs, seeds, lr, None),
            Backend::Cpu(m, opt) => {
                cpu_update(*m, sgd_for(*m, opt, lr)?, inputs, Some(seeds)).map(drop)
            }
            Backend::Gpu(m) => {
                let x = upload(m.gpu(), inputs)?;
                let dy = upload(m.gpu(), seeds)?;
                m.step_gradients(&refs(&x), &refs(&dy), lr as f32)
            }
        }
    }
}

impl ModelAdam<'_, '_> {
    /// Record a fresh F64 sequence using the optimizer's current spiking weights.
    pub fn spike_tape_f64(&self) -> Result<crate::SpikeTape64<'_>> {
        let AdamBackend::Double(m, _) = &self.0 else {
            return Err(invalid("expected an F64 GPU binding"));
        };
        m.spike_tape()
    }
    /// Record a composed F64 graph with independent spike state per invocation site.
    pub fn spike_graph_tape_f64(&self) -> Result<crate::SpikeGraphTape64<'_>> {
        let AdamBackend::Double(m, _) = &self.0 else {
            return Err(invalid("expected an F64 GPU binding"));
        };
        m.spike_graph_tape()
    }
    /// Apply resident F64 parameter gradients with the bound Adam optimizer.
    pub fn apply_gradients_f64(&mut self, gradients: &[Option<GpuTensor64>]) -> Result<()> {
        let AdamBackend::Double(m, adam) = &mut self.0 else {
            return Err(invalid("expected an F64 GPU binding"));
        };
        m.apply_device_gradients(gradients, 0., Some(adam))
    }

    /// One scalar objective update. Returns the pre-update loss.
    pub fn step_objective(&mut self, inputs: &[&Tensor]) -> Result<f64> {
        match &mut self.0 {
            AdamBackend::Double(m, opt) => m.step_objective(inputs, 0., Some(opt)),
            AdamBackend::Cpu(m, opt) => {
                Self::check_cpu(*m, opt)?;
                let value = cpu_update(*m, opt.as_mut(), inputs, None)?
                    .ok_or_else(|| invalid("missing objective"))?;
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
            AdamBackend::Cpu(m, opt) => {
                Self::check_cpu(*m, opt)?;
                cpu_update(*m, opt.as_mut(), inputs, Some(seeds))?;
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
