use super::{GpuNeuron, GpuTensor, Result, SpikeVjp, invalid};

/// Logical additional F32 storage for one neuron backward. Excludes inputs,
/// seeds, weights, uniform buffers, driver allocations and in-flight work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpikeBackwardPlan {
    pub chunk: usize,
    pub chunks: usize,
    pub estimated_peak_bytes: u64,
    pub unchunked_bytes: u64,
}

/// Device gradients without a retained dense output spike raster.
#[derive(Debug)]
pub struct SpikeGradients {
    pub grad_input: GpuTensor,
    pub grad_initial: GpuTensor,
    pub grad_w: Option<GpuTensor>,
    pub plan: SpikeBackwardPlan,
}

fn partition(
    steps: usize,
    frame: u64,
    rate: bool,
    param: bool,
    budget: Option<u64>,
) -> Result<SpikeBackwardPlan> {
    // Tensor storage is bounded by the device's u32 element index range.
    let t = steps as u64;
    let weight = u64::from(param);
    let full = frame * (2 * t + 2 + 2 * weight) + 4 * weight;
    let mut best = SpikeBackwardPlan {
        chunk: steps,
        chunks: 1,
        estimated_peak_bytes: full,
        unchunked_bytes: full,
    };
    if budget.is_some_and(|limit| full <= limit) {
        return Ok(best);
    }
    let mut chunk = steps;
    // For each distinct chunk count the shortest matching chunk minimizes space.
    while chunk > 1 {
        let chunks = steps.div_ceil(chunk - 1);
        chunk = steps.div_ceil(chunks);
        let k = chunk as u64;
        // Final dx, boundary voltages, local x, spikes, dx, seed, voltage,
        // incoming/outgoing state gradients, and parameter reduction workspace.
        let frames = t + (chunks as u64 - 1) + 3 * k + if rate { 1 } else { k } + 3 + 2 * weight;
        let peak = frame * frames + 12 * weight;
        if peak < best.estimated_peak_bytes {
            best.chunk = chunk;
            best.chunks = chunks;
            best.estimated_peak_bytes = peak;
            if budget.is_some_and(|limit| peak <= limit) {
                return Ok(best);
            }
        }
    }
    if budget.is_some() {
        return Err(invalid(format!(
            "spike backward needs an estimated minimum of {} bytes",
            best.estimated_peak_bytes
        )));
    }
    Ok(best)
}

impl GpuNeuron {
    /// Plan a time-major backward. A seed shaped like the input differentiates
    /// the spike sequence, a single-frame seed differentiates its time mean.
    /// Choose the smallest estimated peak with `None` or fewest chunks fitting
    /// `Some(bytes)`. The full input gradient must fit in one device buffer.
    pub fn backward_plan(
        &self,
        input: &GpuTensor,
        seed: &GpuTensor,
        budget_bytes: Option<u64>,
    ) -> Result<SpikeBackwardPlan> {
        let Some((&steps, frame)) = input.shape().split_first() else {
            return Err(invalid("spike backward requires a time axis"));
        };
        input.gpu.check(seed)?;
        let rate = seed.shape() == frame;
        if input.tokens.is_some()
            || seed.tokens.is_some()
            || (!rate && input.shape() != seed.shape())
        {
            return Err(invalid(
                "expected floating spike input with a matching sequence or rate gradient",
            ));
        }
        partition(
            steps,
            input.buffer.size() / steps as u64,
            rate,
            self.w().is_some(),
            budget_bytes,
        )
    }

    /// Differentiate spikes or firing rates under a logical storage budget.
    /// Chunking saves only boundary voltages and recomputes each segment on the
    /// GPU. Completion waits bound temporary lifetimes without host tensor reads.
    /// Run chunked calls outside batch/replay capture. F32 summation order of
    /// scalar parameter gradients and scaling of rate seeds can differ by rounding.
    pub fn backward_with_budget(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        seed: &GpuTensor,
        grad_final: Option<&GpuTensor>,
        budget_bytes: Option<u64>,
    ) -> Result<SpikeGradients> {
        let plan = self.backward_plan(input, seed, budget_bytes)?;
        let gpu = &input.gpu;
        let frame = &input.shape()[1..];
        for v in initial.into_iter().chain(grad_final) {
            gpu.check(v)?;
            if v.tokens.is_some() || v.shape() != frame {
                return Err(invalid("expected one floating voltage frame"));
            }
        }
        let rate = seed.shape() == frame;
        let apply =
            |x: &GpuTensor, v: Option<&GpuTensor>, dy: &GpuTensor, dv: Option<&GpuTensor>| {
                if rate {
                    self.spike_rate_vjp(x, v, dy, dv)
                } else {
                    self.spikes_vjp(x, v, dy, dv)
                }
            };
        if plan.chunks == 1 {
            let SpikeVjp {
                grad_input,
                grad_initial,
                grad_w,
                ..
            } = apply(input, initial, seed, grad_final)?;
            return Ok(SpikeGradients {
                grad_input,
                grad_initial,
                grad_w,
                plan,
            });
        }

        let steps = input.shape()[0];
        let mut boundaries = Vec::with_capacity(plan.chunks - 1);
        for i in 0..plan.chunks - 1 {
            let next = gpu.batch_and_wait(|| {
                let x = input.narrow(0, i * plan.chunk, plan.chunk)?;
                self.spike_rate(&x, boundaries.last().or(initial))
                    .map(|(_, voltage)| voltage)
            })?;
            boundaries.push(next);
        }
        let grad_input = gpu.allocate(input.shape())?;
        let mut carry = grad_final.cloned();
        let mut grad_w: Option<GpuTensor> = None;
        for i in (0..plan.chunks).rev() {
            let start = i * plan.chunk;
            let len = plan.chunk.min(steps - start);
            let (dv, dw) = gpu.batch_and_wait(|| {
                let x = input.narrow(0, start, len)?;
                let dy = if rate {
                    seed.scale(len as f32 / steps as f32)?
                } else {
                    seed.narrow(0, start, len)?
                };
                let grad = apply(&x, boundaries.last().or(initial), &dy, carry.as_ref())?;
                let offset = start as u64 * (input.buffer.size() / steps as u64);
                gpu.record(|enc| {
                    enc.copy_buffer_to_buffer(
                        &grad.grad_input.buffer,
                        0,
                        &grad_input.buffer,
                        offset,
                        grad.grad_input.buffer.size(),
                    );
                    Ok(())
                })?;
                let dw = match (&grad_w, grad.grad_w) {
                    (Some(sum), Some(part)) => Some(sum.add(&part)?),
                    (_, part) => part,
                };
                Ok((grad.grad_initial, dw))
            })?;
            carry = Some(dv);
            grad_w = dw;
            boundaries.pop();
        }
        Ok(SpikeGradients {
            grad_input,
            grad_initial: carry.ok_or_else(|| invalid("missing spike boundary gradient"))?,
            grad_w,
            plan,
        })
    }
}
