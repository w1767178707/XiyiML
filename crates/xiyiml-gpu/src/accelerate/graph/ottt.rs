use super::*;
mod optimizer;
mod resume;
use mlp::Update;
pub use optimizer::GpuOtttAdam;
use xiyiml::snn::online::OtttSequential;

/// Online training runner. All frames share one set of device weights.
/// Voltage, trace and dropout masks stay on the device between updates.
#[derive(Debug)]
pub struct GpuOttt<'a> {
    model: Accelerated<'a>,
    first: Routing,
    state: Vec<GpuTensor>,
    shape: Option<Vec<usize>>,
    dynamics: Vec<i64>,
}

impl Gpu {
    /// Compile the first and subsequent frame of an OTTT sequence.
    /// The CPU module must be in training mode with F32 parameters.
    pub fn accelerate_ottt<'a>(&self, net: &'a OtttSequential) -> Result<GpuOttt<'a>> {
        net.validate_initialized()?;
        let mut builder = Builder::default();
        builder.root(self, &net.online_graph(false)?, "initial")?;
        let mut first = std::mem::take(&mut builder.graph);
        builder.graph.reused.resize(builder.layers.len(), false);
        let out = builder.root(self, &net.online_graph(true)?, "next")?;
        first.reused.resize(builder.layers.len(), false);
        for (a, b) in first.reused.iter_mut().zip(&builder.graph.reused) {
            *a |= b;
        }
        first.optimize(&mut builder.layers);
        let mut model = finish(self, net, builder, out)?;
        let Plan::Graph(_, next) = &mut model.plan else {
            unreachable!()
        };
        // State is deliberately detached. It needs no gradient seed.
        first.state_slots = first.outputs.split_off(1);
        next.state_slots = next.outputs.split_off(1);
        if first.state_slots.len() != next.extra_inputs.len()
            || next.state_slots.len() != next.extra_inputs.len()
            || !model.supports_training()
        {
            return Err(invalid("expected a trainable OTTT frame graph"));
        }
        Ok(GpuOttt {
            model,
            first,
            state: Vec::new(),
            shape: None,
            dynamics: resume::dynamics(net)?,
        })
    }
}

impl GpuOttt<'_> {
    /// Begin a new sequence, keeping the current weights and RNG streams.
    pub fn reset(&mut self) {
        self.state.clear();
        self.shape = None;
    }

    /// Copy parameters and advanced dropout streams to their CPU modules.
    pub fn sync_to_cpu(&self) -> Result<()> {
        self.model.sync_to_cpu()
    }

    /// Run one SGD update with mean squared error or cross entropy.
    /// The returned loss and prediction are evaluated before the update.
    pub fn step(
        &mut self,
        frame: &GpuTensor,
        target: Target<'_>,
        lr: f32,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.step_with_loss(frame, lr, |y| {
            y.loss_seed(&mut cache::Labels::direct(target))
        })
    }

    /// Sum the per-frame losses and gradients, then take one SGD step.
    pub fn step_targets(
        &mut self,
        frames: &[&GpuTensor],
        targets: &[Target<'_>],
        lr: f32,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        self.run_targets(frames, targets, Update::sgd(lr)?)
    }

    /// Process one frame [batch, ...] with SGD. The callback returns the
    /// scalar loss and its derivative with respect to the prediction. Both
    /// returned tensors (loss, prediction) precede the update.
    pub fn step_with_loss(
        &mut self,
        frame: &GpuTensor,
        lr: f32,
        loss: impl FnOnce(&GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.run_one(frame, Update::sgd(lr)?, loss)
    }

    fn run_one(
        &mut self,
        frame: &GpuTensor,
        update: Update<'_>,
        loss: impl FnOnce(&GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let mut loss = Some(loss);
        let (value, mut predictions) = self.run(&[frame], update, |_, y| {
            loss.take().expect("exactly one frame")(y)
        })?;
        Ok((value, predictions.remove(0)))
    }

    /// Sum detached per-frame gradients and perform one SGD update. The
    /// callback receives a zero-based frame index and a prediction. It returns
    /// the scalar frame loss and its exact output gradient. No time averaging
    /// is applied. All frames must have identical shapes. A failed callback
    /// discards the whole command buffer, including the pending RNG updates.
    pub fn step_accumulated(
        &mut self,
        frames: &[&GpuTensor],
        lr: f32,
        loss: impl FnMut(usize, &GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        self.run(frames, Update::sgd(lr)?, loss)
    }

    fn run_targets(
        &mut self,
        frames: &[&GpuTensor],
        targets: &[Target<'_>],
        update: Update<'_>,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        if targets.len() != frames.len() {
            return Err(invalid("expected one target per OTTT frame"));
        }
        self.run(frames, update, |i, y| {
            y.loss_seed(&mut cache::Labels::direct(targets[i]))
        })
    }

    fn run(
        &mut self,
        frames: &[&GpuTensor],
        update: Update<'_>,
        mut loss: impl FnMut(usize, &GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let gpu = &self.model.gpu;
        let first = frames
            .first()
            .ok_or_else(|| invalid("expected at least one frame"))?;
        let shape = self.shape.as_deref().unwrap_or_else(|| first.shape());
        for frame in frames {
            gpu.check(frame)?;
            if frame.tokens.is_some() || frame.shape() != shape {
                return Err(invalid(
                    "expected floating frames with unchanged shape until reset",
                ));
            }
        }
        let Plan::Graph(layers, next) = &mut self.model.plan else {
            unreachable!()
        };
        training::first_trainable(layers, &self.model.params)?;
        let (encoder, (value, predictions, state)) = gpu.capture(|| {
            let mut state = self.state.clone();
            let mut predictions = Vec::with_capacity(frames.len());
            let mut total = None::<GpuTensor>;
            let mut sums = Vec::<Option<GpuTensor>>::new();
            for (i, &frame) in frames.iter().enumerate() {
                let route = if i == 0 && self.shape.is_none() {
                    &self.first
                } else {
                    &*next
                };
                if !route.trainable(&self.model.params) {
                    return Err(invalid("OTTT output needs a trainable ancestor"));
                }
                let inputs = std::iter::once(frame).chain(&state).collect::<Vec<_>>();
                let tape = route.evaluate(layers, &inputs)?;
                let output = &tape[route.outputs[0]];
                let (value, dy) = loss(i, &output.isolated_view())?;
                gpu.check(&value)?;
                if value.numel() != 1 || value.tokens.is_some() {
                    return Err(invalid("OTTT loss must be scalar"));
                }
                total = Some(match total {
                    None => value,
                    Some(v) => v.add(&value)?,
                });
                // Upload one bias-correction block only after accepting the
                // final loss, before the first possible optimizer dispatch.
                if i + 1 == frames.len()
                    && let Some(schedule) = update.schedule(gpu, 1)?
                {
                    gpu.record(|enc| {
                        update.set_step(enc, Some(&schedule), 0);
                        Ok(())
                    })?;
                }
                let grads = route.backward(
                    layers,
                    &self.model.params,
                    &tape,
                    &[dy],
                    (frames.len() == 1).then_some(update),
                    false,
                )?;
                if i == 0 {
                    sums = grads.parameters;
                } else {
                    for (sum, grad) in sums.iter_mut().zip(grads.parameters) {
                        if let Some(g) = grad {
                            *sum = Some(match sum.take() {
                                None => g,
                                Some(prev) => prev.add(&g)?,
                            });
                        }
                    }
                }
                state = route.state_slots.iter().map(|&j| tape[j].clone()).collect();
                predictions.push(output.clone());
            }
            if frames.len() > 1 {
                let mut slots = sums.as_slice();
                for (i, (layer, params)) in layers.iter().zip(&self.model.params).enumerate() {
                    let (group, remaining) = slots.split_at(params.len());
                    layer.commit(i, group, update)?;
                    slots = remaining;
                }
            }
            Ok((total.expect("nonempty sequence"), predictions, state))
        })?;
        gpu.submit(encoder);
        self.shape.get_or_insert_with(|| first.shape().to_vec());
        self.state = state;
        Ok((value, predictions))
    }
}
