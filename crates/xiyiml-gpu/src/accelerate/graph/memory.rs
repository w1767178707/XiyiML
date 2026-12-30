use super::*;

mod calibration;
mod profile;
pub use calibration::SpikeCalibration;

/// Logical peak of the device tensors used by a spiking training step. The
/// estimate excludes resident model/optimizer storage, driver allocations,
/// opaque kernel workspaces and extra memory inside the user's loss function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpikeNetworkPlan {
    pub steps: usize,
    pub chunk: usize,
    pub chunks: usize,
    pub nodes: usize,
    pub activation_bytes: u64,
    pub gradient_bytes: u64,
    pub boundary_bytes: u64,
    pub estimated_peak_bytes: u64,
    pub unchunked_bytes: u64,
}

#[derive(Debug)]
struct Profile {
    axis: usize,
    input: Vec<usize>,
    output: Vec<usize>,
    mean: bool,
    nodes: usize,
    activations: u64,
    gradients: u64,
    fixed: u64,
    state: u64,
    parameters: u64,
}

impl Profile {
    fn shape(&self, steps: usize) -> Vec<usize> {
        let mut shape = self.output.clone();
        if !self.mean {
            shape[self.axis] = steps;
        }
        shape
    }

    fn partition(&self, steps: usize, chunk: usize, output: u64) -> SpikeNetworkPlan {
        let chunks = steps.div_ceil(chunk);
        let activation_bytes = self.activations.saturating_mul(chunk as u64);
        let boundary_bytes = self.state.saturating_mul((chunks - 1) as u64);
        let gradient_bytes = self
            .gradients
            .saturating_mul(chunk as u64)
            .saturating_add(self.parameters * if chunks == 1 { 1 } else { 3 });
        // Include the full assembled output, loss seed and scalar objective.
        // While a chunk runs both the initial and terminal adjoints can be live.
        let estimated_peak_bytes = activation_bytes
            .saturating_add(gradient_bytes)
            .saturating_add(boundary_bytes)
            .saturating_add(self.fixed + 3 * self.state + 2 * output + 4);
        SpikeNetworkPlan {
            steps,
            chunk,
            chunks,
            nodes: self.nodes,
            activation_bytes,
            gradient_bytes,
            boundary_bytes,
            estimated_peak_bytes,
            unchunked_bytes: estimated_peak_bytes,
        }
    }
}

/// A reusable, single-input, single-output spiking training graph. Sequence
/// length can change between steps. Each step starts from resting voltage.
#[derive(Debug)]
pub struct SpikeTrainer<'a, 'm> {
    model: &'a mut Accelerated<'m>,
    profile: Profile,
    calibrated: Option<(u64, SpikeNetworkPlan)>,
}

impl<'m> Accelerated<'m> {
    /// Profile the graph on one frame. Only deterministic operations that
    /// preserve independent frames outside the neuron dynamics are supported.
    pub fn spike_trainer(&mut self, sample: &GpuTensor) -> Result<SpikeTrainer<'_, 'm>> {
        let profile = Profile::probe(self, sample)?;
        Ok(SpikeTrainer {
            model: self,
            profile,
            calibrated: None,
        })
    }
}

// The smallest chunk for each distinct partition count minimizes live
// activations without increasing the number of retained boundaries.
fn candidates(steps: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(steps), move |&chunk| {
        (chunk > 1).then(|| steps.div_ceil(steps.div_ceil(chunk - 1)))
    })
}

impl SpikeTrainer<'_, '_> {
    /// Minimize estimated peak with `None`, or use the fewest chunks within
    /// `Some(bytes)`. No tensor data or parameter values are downloaded.
    pub fn plan(&self, x: &GpuTensor, budget: Option<u64>) -> Result<SpikeNetworkPlan> {
        let (steps, output) = self.dimensions(x)?;
        if let Some((limit, plan)) = self.calibrated
            && Some(limit) == budget
            && steps == plan.steps
        {
            return Ok(plan);
        }
        let mut best = self.profile.partition(steps, steps, output);
        if budget.is_some_and(|limit| best.estimated_peak_bytes <= limit) {
            return Ok(best);
        }
        for chunk in candidates(steps).skip(1) {
            let mut next = self.profile.partition(steps, chunk, output);
            if next.estimated_peak_bytes < best.estimated_peak_bytes {
                next.unchunked_bytes = best.unchunked_bytes;
                best = next;
                if budget.is_some_and(|limit| best.estimated_peak_bytes <= limit) {
                    return Ok(best);
                }
            }
        }
        if budget.is_some() {
            return Err(invalid(format!(
                "spike training needs an estimated minimum of {} bytes",
                best.estimated_peak_bytes
            )));
        }
        Ok(best)
    }

    fn dimensions(&self, x: &GpuTensor) -> Result<(usize, u64)> {
        self.model.gpu.check(x)?;
        let p = &self.profile;
        if x.tokens.is_some()
            || x.shape().len() != p.input.len()
            || x.shape()
                .iter()
                .enumerate()
                .any(|(i, &n)| i != p.axis && n != p.input[i])
        {
            return Err(invalid("frame shape differs from spike trainer profile"));
        }
        let steps = x.shape()[p.axis];
        let output = self.model.gpu.bytes(&p.shape(steps))?;
        Ok((steps, output))
    }

    /// Differentiate one global scalar loss. Callbacks receive the entire
    /// sequence (or its time mean) exactly once. Returned parameter gradients
    /// follow `Accelerated::parameter_ids` and are suitable for an optimizer.
    pub fn gradients_with_loss(
        &self,
        x: &GpuTensor,
        budget: Option<u64>,
        loss: impl FnOnce(&GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<(GpuTensor, Vec<Option<GpuTensor>>)> {
        let plan = self.plan(x, budget)?;
        let gpu = &self.model.gpu;
        let p = &self.profile;
        let objective = |output: &GpuTensor| {
            let (value, seed) = loss(output)?;
            gpu.check(&value)?;
            gpu.check(&seed)?;
            if value.tokens.is_some()
                || value.numel() != 1
                || seed.tokens.is_some()
                || seed.shape() != output.shape()
            {
                return Err(invalid(
                    "expected a scalar loss and a matching floating output gradient",
                ));
            }
            Ok((value, seed))
        };
        if plan.chunks == 1 {
            let (value, grad) = self.model.vjp_with(&[x], |outputs| {
                let (value, dy) = objective(&outputs[0])?;
                Ok((value, vec![dy]))
            })?;
            return Ok((value, grad.parameters));
        }

        let mut stream = self.model.spike_stream()?;
        let mut boundaries = Vec::with_capacity(plan.chunks);
        let mut output = if p.mean {
            None
        } else {
            Some(gpu.allocate(&p.shape(plan.steps))?)
        };
        // Keep running statistics private until both the loss and the
        // complete reverse sweep have succeeded. A rejected loss is retryable.
        let mut stats = Vec::new();
        self.model.with_routing(|route, layers, _| {
            let mut layers = layers.to_vec();
            for start in (0..plan.steps).step_by(plan.chunk) {
                let len = plan.chunk.min(plan.steps - start);
                boundaries.push(stream.voltages().to_vec());
                gpu.batch_and_wait(|| {
                    if start == 0 {
                        stats = stage_running_stats(&mut layers)?;
                    }
                    let y =
                        stream.forward_layers(route, &layers, &x.narrow(p.axis, start, len)?)?;
                    if y.shape() != p.shape(len) {
                        return Err(invalid("spike output shape changed during chunking"));
                    }
                    if p.mean {
                        let part = y.scale(len as f32 / plan.steps as f32)?;
                        output = Some(match &output {
                            Some(sum) => sum.add(&part)?,
                            None => part,
                        });
                    } else if let Some(full) = &output {
                        write_frames(full, &y, p.axis, start)?;
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })?;
        drop(stream);
        let output = output.ok_or_else(|| invalid("missing spike output"))?;
        let (value, seed) = gpu.batch_and_wait(|| objective(&output))?;
        drop(output);

        let mut carry = Vec::new();
        let mut parameters = vec![None; self.model.parameter_ids().len()];
        while let Some(initial) = boundaries.pop() {
            let start = boundaries.len() * plan.chunk;
            let len = plan.chunk.min(plan.steps - start);
            carry = gpu.batch_and_wait(|| {
                let mut tape = self.model.spike_tape()?;
                if !initial.is_empty() {
                    tape.set_voltages(&initial)?;
                }
                tape.forward_private(&x.narrow(p.axis, start, len)?)?;
                let dy = if p.mean {
                    seed.scale(len as f32 / plan.steps as f32)?
                } else {
                    seed.narrow(p.axis, start, len)?
                };
                let gradients = tape.backward(&[&dy], &carry)?;
                stream::accumulate(&mut parameters, gradients.parameters)?;
                if start == 0 && !stats.is_empty() {
                    gpu.record(|enc| {
                        for (dst, src) in &stats {
                            dst.copy_from(enc, &src.buffer);
                        }
                        Ok(())
                    })?;
                }
                Ok(gradients.initial)
            })?;
        }
        Ok((value, parameters))
    }

    /// Apply one SGD update after all chunks have contributed their gradients.
    pub fn step_with_loss(
        &mut self,
        x: &GpuTensor,
        budget: Option<u64>,
        lr: f32,
        loss: impl FnOnce(&GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<GpuTensor> {
        mlp::Update::sgd(lr)?;
        let (value, gradients) = self.gradients_with_loss(x, budget, loss)?;
        self.model.apply_gradients(&gradients, lr)?;
        Ok(value)
    }

    /// Apply one optimizer update. Bind the optimizer before creating this trainer.
    pub fn optimize_with_loss(
        &mut self,
        optimizer: &mut GpuOptimizer,
        x: &GpuTensor,
        budget: Option<u64>,
        loss: impl FnOnce(&GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<GpuTensor> {
        self.model.check_optimizer(optimizer)?;
        let (value, gradients) = self.gradients_with_loss(x, budget, loss)?;
        optimizer.step(&gradients)?;
        Ok(value)
    }

    /// Mean squared error over the full output and one SGD update.
    pub fn step_mse(
        &mut self,
        x: &GpuTensor,
        target: &GpuTensor,
        lr: f32,
        budget: Option<u64>,
    ) -> Result<GpuTensor> {
        self.step_with_loss(x, budget, lr, |output| {
            let loss = output.regression_loss(target, nn::RegressionLoss::Mse)?;
            let seed = output.sub(target)?.scale(2. / output.numel() as f32)?;
            Ok((loss, seed))
        })
    }
}

// Copy each outer row once. Concatenating a growing prefix would retain
// quadratic intermediate storage and duplicate previously written frames.
fn stage_running_stats(layers: &mut [Kernel<'_>]) -> Result<Vec<(GpuTensor, GpuTensor)>> {
    let mut changes = Vec::new();
    for layer in layers {
        let Kernel::BatchNorm(bn) = layer else {
            continue;
        };
        if !bn.framewise || bn.mode != 1 {
            continue;
        }
        for (_, buffer) in &mut bn.running {
            let private = monitor::snapshot(buffer)?;
            changes.push((std::mem::replace(buffer, private.clone()), private));
        }
    }
    Ok(changes)
}

fn write_frames(full: &GpuTensor, part: &GpuTensor, axis: usize, start: usize) -> Result<()> {
    let rows = full.shape()[..axis].iter().product::<usize>() as u64;
    let row = full.buffer.size() / rows;
    let bytes = part.buffer.size() / rows;
    let offset = start as u64 * (row / full.shape()[axis] as u64);
    full.gpu.record(|enc| {
        for i in 0..rows {
            enc.copy_buffer_to_buffer(
                &part.buffer,
                i * bytes,
                &full.buffer,
                i * row + offset,
                bytes,
            );
        }
        Ok(())
    })
}
