use super::*;
use mlp::Update;

/// One vector-Jacobian product. Slots follow declared input/output order and
/// parameter order from `Accelerated::parameter_ids`. Unused or frozen leaves
/// and discrete inputs have no gradient.
#[derive(Debug)]
pub struct GraphGradients<T = GpuTensor> {
    pub outputs: Vec<T>,
    pub inputs: Vec<Option<T>>,
    pub parameters: Vec<Option<T>>,
}

impl<T> Default for GraphGradients<T> {
    fn default() -> Self {
        Self {
            outputs: Vec::new(),
            inputs: Vec::new(),
            parameters: Vec::new(),
        }
    }
}

impl Routing {
    fn chain(len: usize) -> Self {
        Self {
            steps: (0..len)
                .map(|i| Step {
                    a: i,
                    b: None,
                    op: Op::Layer(i),
                })
                .collect(),
            outputs: vec![len],
            reused: vec![false; len],
            ..Default::default()
        }
    }
}

impl<'m> Accelerated<'m> {
    // Reuse the same reverse pass for the optimized sequential and MLP plans.
    pub(in crate::accelerate) fn with_routing<R>(
        &self,
        run: impl FnOnce(&Routing, &[Kernel<'m>], &[Vec<Tensor>]) -> Result<R>,
    ) -> Result<R> {
        if !self.fallback.is_empty() {
            return Err(invalid(
                "multi-tensor execution requires a device-only model",
            ));
        }
        match &self.plan {
            Plan::Graph(ops, route) => run(route, ops, &self.params),
            Plan::Chain(ops) => run(&Routing::chain(ops.len()), ops, &self.params),
            Plan::Mlp { layers, model } => {
                let ops: Vec<_> = model
                    .parameter_pairs()
                    .enumerate()
                    .map(|(i, (w, b))| Kernel::Linear(w.clone(), b.cloned(), i + 1 < layers.len()))
                    .collect();
                let params: Vec<_> = layers.iter().map(|l| l.parameters()).collect();
                run(&Routing::chain(ops.len()), &ops, &params)
            }
        }
    }

    /// CPU parameter IDs corresponding to device gradient slots, including frozen leaves.
    pub fn parameter_ids(&self) -> Vec<usize> {
        match &self.plan {
            Plan::Mlp { layers, .. } => layers
                .iter()
                .flat_map(|l| l.parameters())
                .map(|p| p.id())
                .collect(),
            _ => self.params.iter().flatten().map(Tensor::id).collect(),
        }
    }

    /// Apply already reduced device gradients with SGD. No implicit normalization.
    /// An absent gradient skips that parameter, including its update.
    pub fn apply_gradients(&mut self, gradients: &[Option<GpuTensor>], lr: f32) -> Result<()> {
        let encoder = self.prepare_gradients(gradients, lr)?;
        self.gpu.submit(encoder);
        Ok(())
    }

    pub(in crate::accelerate) fn prepare_gradients(
        &self,
        gradients: &[Option<GpuTensor>],
        lr: f32,
    ) -> Result<CommandEncoder> {
        self.prepare_gradient_update(gradients, Update::sgd(lr)?)
    }

    pub(in crate::accelerate) fn prepare_gradient_update(
        &self,
        gradients: &[Option<GpuTensor>],
        update: Update<'_>,
    ) -> Result<CommandEncoder> {
        self.with_routing(|_, ops, params| {
            training::first_trainable(ops, params)?;
            if gradients.len() != params.iter().map(Vec::len).sum::<usize>()
                || gradients.iter().all(Option::is_none)
            {
                return Err(invalid(
                    "expected nonempty gradients matching parameter_ids",
                ));
            }
            for (param, slot) in params.iter().flatten().zip(gradients) {
                let Some(grad) = slot else { continue };
                self.gpu.check(grad)?;
                if !param.requires_grad() || param.shape() != grad.shape() || grad.tokens.is_some()
                {
                    return Err(invalid("incompatible gradient for trainable parameter"));
                }
            }
            let (encoder, ()) = self.gpu.capture(|| {
                if let Some(schedule) = update.schedule(&self.gpu, 1)? {
                    self.gpu.record(|enc| {
                        update.set_step(enc, Some(&schedule), 0);
                        Ok(())
                    })?;
                }
                let mut remaining = gradients;
                for (index, (layer, host)) in ops.iter().zip(params).enumerate() {
                    let (group, rest) = remaining.split_at(host.len());
                    layer.commit(index, group, update)?;
                    remaining = rest;
                }
                Ok(())
            })?;
            Ok(encoder)
        })
    }

    /// Evaluate all outputs once. Inputs must be resident on this device.
    pub fn forward_multi(&self, inputs: &[&GpuTensor]) -> Result<Vec<GpuTensor>> {
        // ModelRunner uses this entry even for a single tensor. Share the
        // ordinary forward binding instead of allocating a routing table and
        // a new tape for every call. Multi-port and stateful graphs still
        // require the complete evaluation below.
        if let [x] = inputs
            && self.fallback.is_empty()
            && match &self.plan {
                // Captures need their own intermediates, not the MLP's cached plan.
                Plan::Mlp { .. } => SEGMENT.with_borrow(Option::is_none),
                Plan::Chain(ops) => ops.iter().all(Kernel::replayable_inference),
                Plan::Graph(ops, route) => {
                    route.replayable_inference() && ops.iter().all(Kernel::replayable_inference)
                }
            }
        {
            return Ok(vec![self.forward(x)?]);
        }
        for x in inputs {
            self.gpu.check(x)?;
        }
        self.with_routing(|route, ops, _| {
            self.gpu.segment(|| {
                let tape = route.evaluate(ops, inputs)?;
                Ok(route.outputs.iter().map(|&i| tape[i].clone()).collect())
            })
        })
    }

    /// Forward and reverse in one submission, without changing parameters.
    /// Seeds are exact output gradients, with no implicit batch reduction.
    pub fn vjp(&self, inputs: &[&GpuTensor], seeds: &[&GpuTensor]) -> Result<GraphGradients> {
        self.differentiate(inputs, None, |_| {
            Ok(((), seeds.iter().copied().cloned().collect()))
        })
        .map(|(_, g)| g)
    }

    /// Construct the gradient seeds from the same evaluation that is differentiated.
    /// This keeps a learned score transform's parameters and random state consistent.
    pub(crate) fn vjp_with<T>(
        &self,
        inputs: &[&GpuTensor],
        seed: impl FnOnce(&[GpuTensor]) -> Result<(T, Vec<GpuTensor>)>,
    ) -> Result<(T, GraphGradients)> {
        self.differentiate(inputs, None, seed)
    }

    /// One SGD update from explicit output gradients. Use step_with_loss for
    /// stochastic models so that the loss sees the exact training forward pass.
    pub fn step_gradients(
        &mut self,
        inputs: &[&GpuTensor],
        seeds: &[&GpuTensor],
        lr: f32,
    ) -> Result<()> {
        self.differentiate(inputs, Some(Update::sgd(lr)?), |_| {
            Ok(((), seeds.iter().copied().cloned().collect()))
        })?;
        Ok(())
    }

    /// Differentiate a single scalar graph output and apply SGD. The target
    /// can be an ordinary graph input. Returns the loss before the update.
    pub fn step_objective(&mut self, inputs: &[&GpuTensor], lr: f32) -> Result<GpuTensor> {
        self.step_with_loss(inputs, lr, Self::scalar_objective)
    }

    pub(in crate::accelerate) fn scalar_objective(
        outputs: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let [loss] = outputs else {
            return Err(invalid("expected one scalar graph output"));
        };
        if loss.numel() != 1 || loss.tokens.is_some() {
            return Err(invalid("expected one floating-point loss value"));
        }
        // A scalar's seed is independent of its value, including an infinite
        // loss with a finite derivative. Reuse one immutable device constant.
        let one = GpuTensor {
            gpu: loss.gpu.clone(),
            buffer: loss.gpu.0.unit_seed.clone().into(),
            shape: loss.shape().to_vec(),
            tokens: None,
        };
        Ok((loss.clone(), vec![one]))
    }

    /// Return the scalar loss before an SGD update. The callback builds a device
    /// expression yielding the loss and one gradient per output. Do not read
    /// back tensors or perform side effects inside it.
    pub fn step_with_loss(
        &mut self,
        inputs: &[&GpuTensor],
        lr: f32,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<GpuTensor> {
        self.custom_loss(inputs, Update::sgd(lr)?, loss)
    }

    pub(in crate::accelerate) fn custom_loss(
        &self,
        inputs: &[&GpuTensor],
        update: Update<'_>,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<GpuTensor> {
        let (value, _) = self.differentiate(inputs, Some(update), |outputs| {
            let (value, seeds) = loss(outputs)?;
            self.gpu.check(&value)?;
            if value.tokens.is_some() || value.numel() != 1 {
                return Err(invalid("custom loss must be scalar"));
            }
            Ok((value, seeds))
        })?;
        Ok(value)
    }

    pub(in crate::accelerate) fn differentiate<T>(
        &self,
        inputs: &[&GpuTensor],
        update: Option<Update<'_>>,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(T, Vec<GpuTensor>)>,
    ) -> Result<(T, GraphGradients)> {
        self.capture_gradients(inputs, update, update.is_none(), loss)
    }

    // AMP delays the update until after overflow detection. In that case
    // collect parameter gradients but skip all input-only gradient branches.
    pub(in crate::accelerate) fn capture_gradients<T>(
        &self,
        inputs: &[&GpuTensor],
        update: Option<Update<'_>>,
        input_gradients: bool,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(T, Vec<GpuTensor>)>,
    ) -> Result<(T, GraphGradients)> {
        for x in inputs {
            self.gpu.check(x)?;
        }
        self.with_routing(|route, ops, params| {
            training::first_trainable(ops, params)?;
            if !input_gradients && !route.trainable(params) {
                return Err(invalid("graph outputs have no trainable ancestors"));
            }
            let mut layers = ops.to_vec();
            training::capture_layers(&mut layers);
            let build = || {
                if let Some(opt @ Update::Adam(_)) = update {
                    let schedule = opt.schedule(&self.gpu, 1)?;
                    self.gpu.record(|enc| {
                        opt.set_step(enc, schedule.as_ref(), 0);
                        Ok(())
                    })?;
                }
                let tape = route.evaluate(&layers, inputs)?;
                let outputs: Vec<_> = route
                    .outputs
                    .iter()
                    .map(|&i| tape[i].isolated_view())
                    .collect();
                let (value, seeds) = loss(&outputs)?;
                let gradients =
                    route.backward(&mut layers, params, &tape, &seeds, update, input_gradients)?;
                Ok((value, gradients))
            };
            if update.is_none() {
                return self.gpu.segment(build);
            }
            let (encoder, result) = self.gpu.capture(build)?;
            self.gpu.submit(encoder);
            Ok(result)
        })
    }
}

impl Accelerated<'_> {
    /// Differentiate repeated applications of this graph through the executed
    /// steps. Outputs become the next inputs. State shapes may change.
    /// A device predicate requires a scalar download on each iteration.
    pub fn while_vjp<P: xiyiml::nn::control_flow::Predicate>(
        &self,
        initial: &[&GpuTensor],
        limit: Option<usize>,
        condition: impl FnMut(usize, &[GpuTensor]) -> Result<P>,
        seeds: impl FnOnce(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<(GraphGradients, usize)> {
        self.loop_gradients(initial, crate::control_flow::Eager(limit, condition, seeds))
    }

    /// Device-scheduled version of [Self::while_vjp]. Pass `None` for an
    /// unbounded, chunked loop, or a step count to trace both passes at once.
    /// See [crate::DeviceLoop] for the recording and synchronization rules.
    pub fn device_while_vjp(
        &self,
        initial: &[&GpuTensor],
        schedule: impl Into<crate::DeviceLoop>,
        condition: impl FnMut(usize, &[GpuTensor]) -> Result<GpuTensor>,
        seeds: impl FnMut(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<(GraphGradients, usize)> {
        self.loop_gradients(
            initial,
            crate::control_flow::Guarded(schedule.into(), condition, seeds),
        )
    }

    pub(crate) fn loop_gradients(
        &self,
        initial: &[&GpuTensor],
        driver: impl crate::control_flow::LoopDriver<GpuTensor>,
    ) -> Result<(GraphGradients, usize)> {
        self.with_routing(|route, ops, params| {
            training::first_trainable(ops, params)?;
            if !driver.routed()
                && (route.outputs.len() != initial.len()
                    || route.extra_inputs.len() + 1 != initial.len())
            {
                return Err(invalid("loop graph requires one output per state input"));
            }
            driver.run(
                &self.gpu,
                initial,
                params.iter().map(Vec::len).sum(),
                |state| {
                    let mut layers = ops.to_vec();
                    training::capture_layers(&mut layers);
                    let tape = route.evaluate(&layers, &state.iter().collect::<Vec<_>>())?;
                    let out = route
                        .outputs
                        .iter()
                        .map(|&i| tape[i].isolated_view())
                        .collect();
                    Ok((out, (layers, tape)))
                },
                |(mut layers, tape), seeds| {
                    route.backward(&mut layers, params, &tape, seeds, None, true)
                },
            )
        })
    }
}
