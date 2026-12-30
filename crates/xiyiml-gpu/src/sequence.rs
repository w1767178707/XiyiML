//! Vulkan inference for runtime Loop and Scan archives.
use crate::{Accelerated, ComputePipeline, Gpu, GpuTensor, grid_128, invalid};
use std::{cell::Cell, sync::OnceLock};
use xiyiml::{
    DType, Result, Tensor,
    nn::{SequenceArchive, SequenceBackend, SequenceBlock, SequenceChild, SequenceResult},
};

/// Recurrent scheduling counts for the last successful [GpuSequence::forward_multi].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SequenceStats {
    /// Iterations executed by a device loop or replayed device program.
    pub device_steps: usize,
    /// Iterations requiring the portable scheduler, e.g. nested predicates.
    pub host_steps: usize,
    /// Eight-byte status reads. For variable shapes the count includes any
    /// concurrent downloads from the same GPU context.
    pub status_reads: usize,
}

/// An F32 sequence with all elementary graphs bound to one Vulkan device.
/// Supports nonempty floating tensors and host scalar control inputs.
#[derive(Debug)]
pub struct GpuSequence<'a> {
    graph: &'a SequenceArchive,
    backend: Backend<'a>,
}

#[derive(Debug)]
struct Backend<'a> {
    gpu: Gpu,
    stages: Vec<Accelerated<'a>>,
    zero: GpuTensor,
    running: GpuTensor,
    kernels: OnceLock<[ComputePipeline; 2]>,
    child_status: OnceLock<[ComputePipeline; 1]>,
    strict: bool,
    recording: Cell<usize>,
    declined: Cell<bool>,
    stats: Cell<SequenceStats>,
}

impl Gpu {
    /// Bind all sequence stages once. No elementary stage may require CPU fallback.
    pub fn bind_sequence<'a>(&self, graph: &'a SequenceArchive) -> Result<GpuSequence<'a>> {
        if graph.dtype() != DType::F32 {
            return Err(invalid("Vulkan sequence inference requires an F32 archive"));
        }
        let stages = graph
            .all_stages()
            .iter()
            .map(|p| self.accelerate(p))
            .collect::<Result<Vec<_>>>()?;
        if stages.iter().any(|s| !s.cpu_layers().is_empty()) {
            return Err(invalid("sequence contains an unsupported device stage"));
        }
        Ok(GpuSequence {
            graph,
            backend: Backend {
                gpu: self.clone(),
                stages,
                zero: self.upload(&Tensor::full(&[], 0., DType::F32)?)?,
                running: self.upload(&Tensor::full(&[], -1., DType::F32)?)?,
                kernels: OnceLock::new(),
                child_status: OnceLock::new(),
                strict: false,
                recording: Cell::default(),
                declined: Cell::default(),
                stats: Cell::default(),
            },
        })
    }
}

impl GpuSequence<'_> {
    /// Reject a request that needs any host-scheduled iteration. Scalar controls
    /// and reading the final status of a device block are still allowed.
    pub fn require_device_steps(mut self, strict: bool) -> Self {
        self.backend.strict = strict;
        self
    }

    /// Supply inputs in the original ONNX order, including I64 counts and Bool flags.
    /// Final states and histories remain resident on the device.
    pub fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<GpuTensor>> {
        self.backend.stats.set(SequenceStats::default());
        self.graph.forward_with(inputs, &self.backend)
    }

    /// Inspect whether all iterations of this invocation ran on the device.
    pub fn stats(&self) -> SequenceStats {
        self.backend.stats.get()
    }
}

fn join(mut level: Vec<GpuTensor>, axis: usize) -> Result<GpuTensor> {
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|pair| match pair {
                [a, b] => a.concat(b, axis),
                [a] => Ok(a.clone()),
                _ => unreachable!(),
            })
            .collect::<Result<Vec<_>>>()?;
    }
    level
        .pop()
        .ok_or_else(|| invalid("empty GPU sequence history"))
}

impl SequenceBackend for Backend<'_> {
    type Value = GpuTensor;
    fn stage_count(&self) -> usize {
        self.stages.len()
    }
    fn upload(&self, t: &Tensor) -> Result<GpuTensor> {
        self.gpu.upload(t)
    }
    fn evaluate(&self, stage: usize, inputs: &[&GpuTensor]) -> Result<Vec<GpuTensor>> {
        self.stages[stage].forward_multi(inputs)
    }
    fn shape(x: &GpuTensor) -> &[usize] {
        x.shape()
    }
    fn select(x: &GpuTensor, axis: usize, i: usize) -> Result<GpuTensor> {
        x.select(axis as isize, i as isize)
    }
    fn stack(values: &[GpuTensor], axis: usize) -> Result<GpuTensor> {
        join(
            values
                .iter()
                .map(|x| x.unsqueeze(axis as isize))
                .collect::<Result<Vec<_>>>()?,
            axis,
        )
    }
    fn positive(x: &GpuTensor) -> Result<bool> {
        Ok(x.to_cpu()?.item()? > 0.)
    }

    fn host_step(&self) -> Result<()> {
        if self.recording.get() != 0 {
            self.declined.set(true);
            return Err(invalid("nested stage requires the portable scheduler"));
        }
        if self.strict {
            return Err(invalid(
                "sequence requires host scheduling for nested or oversized steps",
            ));
        }
        let mut stats = self.stats.get();
        stats.host_steps += 1;
        self.stats.set(stats);
        Ok(())
    }

    fn run_block(
        &self,
        b: SequenceBlock<'_, GpuTensor>,
    ) -> Result<Option<SequenceResult<GpuTensor>>> {
        self.schedule(&b, false, None, None)
    }

    fn run_nested(
        &self,
        b: SequenceBlock<'_, GpuTensor>,
        indexed: bool,
        record: impl FnOnce(&[&GpuTensor], Option<&GpuTensor>) -> Result<(Vec<GpuTensor>, usize)>,
    ) -> Result<Option<SequenceResult<GpuTensor>>> {
        let mut record = Some(record);
        self.record_nested(&b, indexed, None, &mut |inputs, index, _| {
            record
                .take()
                .ok_or_else(|| invalid("nested stage recorded twice"))?(inputs, index)
        })
    }

    fn run_guarded_nested(
        &self,
        b: SequenceBlock<'_, GpuTensor>,
        budget: Option<usize>,
        mut record: impl FnMut(&[&GpuTensor]) -> Result<(Vec<GpuTensor>, usize)>,
    ) -> Result<Option<SequenceResult<GpuTensor>>> {
        self.record_nested(&b, false, budget, &mut |inputs, _, _| record(inputs))
    }

    fn run_guarded_indexed(
        &self,
        b: SequenceBlock<'_, GpuTensor>,
        child: SequenceChild,
    ) -> Result<Option<SequenceResult<GpuTensor>>> {
        let result = self.record_nested(&b, true, None, &mut |inputs, index, last| {
            let mut values = self.evaluate(b.stage, inputs)?;
            let captures = values.split_off(child.states);
            let maximum = last.min(child.steps);
            if maximum > 0 {
                values = self.run_indexed(
                    child.stage,
                    &values,
                    &captures,
                    index.expect("indexed record"),
                    maximum,
                )?;
            }
            let args = values.iter().chain(&captures).collect::<Vec<_>>();
            Ok((self.evaluate(child.after, &args)?, 0))
        })?;
        if let Some(done) = &result {
            let mut stats = self.stats.get();
            stats.device_steps = stats
                .device_steps
                .checked_add(child.indexed_steps(done.steps)?)
                .ok_or_else(|| invalid("nested step count overflow"))?;
            self.stats.set(stats);
        }
        Ok(result)
    }

    fn run_predicated_child(
        &self,
        b: SequenceBlock<'_, GpuTensor>,
        child: SequenceChild,
    ) -> Result<Option<(SequenceResult<GpuTensor>, usize)>> {
        self.replay_predicated(b, child, false, false)
    }

    fn run_conditional_child(
        &self,
        b: SequenceBlock<'_, GpuTensor>,
        child: SequenceChild,
        indexed: bool,
    ) -> Result<Option<(SequenceResult<GpuTensor>, usize)>> {
        self.replay_predicated(b, child, indexed, true)
    }

    fn run_predicated_indexed(
        &self,
        b: SequenceBlock<'_, GpuTensor>,
        child: SequenceChild,
    ) -> Result<Option<(SequenceResult<GpuTensor>, usize)>> {
        self.replay_predicated(b, child, true, false)
    }

    fn run_indexed(
        &self,
        stage: usize,
        states: &[GpuTensor],
        captures: &[GpuTensor],
        index: &GpuTensor,
        maximum: usize,
    ) -> Result<Vec<GpuTensor>> {
        // Parent indices start at zero. A bounded exact F32 countdown gives
        // the indirect dispatcher a zero predicate after min(i, maximum)
        // executions, including the zero-step first iteration.
        let counter = index.clamp(0., maximum as f32)?.scale(-1.)?;
        let mut args = states.iter().collect::<Vec<_>>();
        args.push(&counter);
        let n = states.len();
        let run = self.gpu.device_while(
            &args,
            maximum,
            |v| v[n].lt_scalar(0.),
            |v| {
                let refs = v[..n].iter().chain(captures).collect::<Vec<_>>();
                let mut out = self.evaluate(stage, &refs)?;
                if states.iter().zip(&out).any(|(a, b)| a.shape() != b.shape()) {
                    self.declined.set(true);
                    return Err(invalid("indexed child changed shape"));
                }
                out.push(v[n].affine(1., 1.)?);
                Ok(out)
            },
        )?;
        // The predicate is constructed solely from the device counter. It
        // always returns 0/1 and is false by the bound, so no status read
        // is needed inside the parent recording.
        // Use the upper bound to size the enclosing command buffer.
        // The completed recording replaces this estimate with the actual
        // triangular count computed by the sequence planner.
        let mut stats = self.stats.get();
        stats.device_steps += maximum;
        self.stats.set(stats);
        Ok(run.pending_outputs()[..n].to_vec())
    }
}

// One nested iteration is itself replayed as part of the parent program.
// Cap the product across levels before materializing their commands.
const MAX_EMBEDDED_STEPS: usize = 8192;

type RecordBody<'a> =
    dyn FnMut(&[&GpuTensor], Option<&GpuTensor>, usize) -> Result<(Vec<GpuTensor>, usize)> + 'a;

impl Backend<'_> {
    fn replay_predicated(
        &self,
        b: SequenceBlock<'_, GpuTensor>,
        child: SequenceChild,
        indexed: bool,
        conditional: bool,
    ) -> Result<Option<(SequenceResult<GpuTensor>, usize)>> {
        let maximum = child.steps.saturating_mul(b.steps);
        if self.recording.get() != 0
            || child.steps > MAX_EMBEDDED_STEPS
            || maximum > u32::MAX as usize
        {
            return Ok(None);
        }
        let total = if child.steps == 0 {
            None
        } else {
            let total = self.gpu.allocate(&[2])?;
            self.gpu.record(|enc| {
                enc.clear_buffer(&total.buffer);
                Ok(())
            })?;
            Some(total)
        };
        let before = b.stage;
        let result = self.record_nested(&b, indexed, None, &mut |inputs, index, last| {
            let mut values = self.evaluate(before, inputs)?;
            let gate = if conditional {
                let gate = values.pop().ok_or_else(|| invalid("missing inner gate"))?;
                if !gate.shape().is_empty() {
                    return Err(invalid("expected scalar inner gate"));
                }
                Some(gate)
            } else {
                None
            };
            let captures = values.split_off(child.states);
            if let Some(status) = &total {
                let mut block = child;
                if indexed {
                    block.steps = block.steps.min(last);
                }
                if block.steps > 0 {
                    values =
                        self.child_loop(&block, &values, &captures, status, index, gate.as_ref())?;
                }
            }
            let args = values.iter().chain(&captures).collect::<Vec<_>>();
            Ok((self.evaluate(child.after, &args)?, 0))
        })?;
        let Some(result) = result else {
            return Ok(None);
        };
        let Some(total) = total else {
            return Ok(Some((result, 0)));
        };
        // A single read checks all exits, including failures before the
        // last replay, without transferring child states or predicates.
        let used = self.gpu.readback(
            8,
            |enc, dst| {
                enc.copy_buffer_to_buffer(&total.buffer, 0, dst, 0, 8);
            },
            |bytes| match bytemuck::try_cast_slice::<u8, u32>(bytes).map_err(crate::backend)? {
                [steps, 0] if (*steps as usize) <= maximum => Ok(*steps as usize),
                _ => Err(invalid("nested child failed or exceeded its step limit")),
            },
        )?;
        let mut stats = self.stats.get();
        stats.status_reads += 1;
        stats.device_steps = stats
            .device_steps
            .checked_add(used)
            .ok_or_else(|| invalid("nested step count overflow"))?;
        self.stats.set(stats);
        Ok(Some((result, used)))
    }

    fn child_loop(
        &self,
        child: &SequenceChild,
        states: &[GpuTensor],
        captures: &[GpuTensor],
        total: &GpuTensor,
        index: Option<&GpuTensor>,
        gate: Option<&GpuTensor>,
    ) -> Result<Vec<GpuTensor>> {
        let mut args = states.iter().collect::<Vec<_>>();
        // A negative counter doubles as the continuation flag. A zero
        // parent index skips the first invocation without a host read.
        let countdown = index.map(|i| i.scale(-1.)).transpose()?;
        let initial = countdown.as_ref().unwrap_or(&self.running);
        let gated = gate
            .map(|g| g.where_positive(initial, &self.zero))
            .transpose()?;
        args.push(gated.as_ref().unwrap_or(initial));
        let n = states.len();
        let run = self.gpu.device_while(
            &args,
            child.steps,
            |v| v[n].lt_scalar(0.),
            |v| {
                let refs = v[..n].iter().chain(captures).collect::<Vec<_>>();
                let mut out = self.evaluate(child.stage, &refs)?;
                if states.iter().zip(&out).any(|(a, b)| a.shape() != b.shape()) {
                    self.declined.set(true);
                    return Err(invalid("predicated child changed shape"));
                }
                if out.len() == n {
                    // A gated child can terminate solely by its trip count.
                    out.push(if index.is_some() {
                        v[n].affine(1., 1.)?
                    } else {
                        self.running.clone()
                    });
                    return Ok(out);
                }
                if !out[n].shape().is_empty() {
                    return Err(invalid("expected scalar inner loop test"));
                }
                out[n] = if index.is_some() {
                    // Stop on either the data predicate or the trip count.
                    out[n].where_positive(&v[n].affine(1., 1.)?, &self.zero)?
                } else {
                    out[n].scale(-1.)?
                };
                Ok(out)
            },
        )?;
        let pipeline = &self.gpu.cached_program(
            &self.child_status,
            ["collect"],
            &[],
            include_str!("sequence_status.wgsl"),
        )?[0];
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                pipeline,
                &[u32::from(child.check_limit)],
                &[run.status_buffer(), &total.buffer],
                [1, 1],
            )
        })?;
        // Size the enclosing command buffer by the worst-case child work.
        // The parent replaces this estimate before publishing statistics.
        let mut stats = self.stats.get();
        stats.device_steps += child.steps;
        self.stats.set(stats);
        Ok(run.pending_outputs()[..n].to_vec())
    }

    fn record_nested(
        &self,
        b: &SequenceBlock<'_, GpuTensor>,
        indexed: bool,
        budget: Option<usize>,
        record: &mut RecordBody<'_>,
    ) -> Result<Option<SequenceResult<GpuTensor>>> {
        // Never submit a partial trace. A guarded parent cannot fall back
        // after its first batch has already executed.
        let depth = self.recording.get();
        self.recording.set(depth + 1);
        let before = self.stats.get();
        let result = self.schedule(b, indexed, Some(record), budget);
        self.recording.set(depth);
        if !matches!(result, Ok(Some(_))) {
            self.stats.set(before);
        }
        if depth == 0 && self.declined.replace(false) {
            self.stats.set(before);
            return Ok(None);
        }
        result
    }

    fn schedule(
        &self,
        b: &SequenceBlock<'_, GpuTensor>,
        index_child: bool,
        mut nested: Option<&mut RecordBody<'_>>,
        budget: Option<usize>,
    ) -> Result<Option<SequenceResult<GpuTensor>>> {
        let inside = self.recording.get() > usize::from(nested.is_some());
        if (inside || index_child) && b.steps > MAX_EMBEDDED_STEPS {
            // Avoid embedding an unbounded number of child dispatches
            // in a single parent command buffer.
            return Ok(None);
        }
        // Guarded blocks read only the final count and active flag. For a
        // known trip count no intermediate status or frame read is needed.
        let indexed = index_child || !b.history.is_empty() || !b.streams.is_empty();
        if !b.predicate && indexed && b.steps > (1 << 24) {
            // The local frame index must be exactly representable in F32.
            return Ok(None);
        }
        let mut state = b.states.to_vec();
        let mut chunks = vec![Vec::new(); b.history.len()];
        let mut steps = 0;
        let mut stats = self.stats.get();
        let mut child_cost = 0usize;
        let mut recorded_cost = 0usize;
        loop {
            let count = if b.predicate && nested.is_some() {
                // Record one parent step to discover the deterministic child
                // cost. Bound all later batches by both command and work limits.
                if steps == 0 {
                    1
                } else {
                    let cost = child_cost + 1;
                    let remaining = (budget.unwrap_or(usize::MAX) / cost).saturating_sub(steps);
                    if remaining == 0 {
                        return Err(invalid("sequence exceeded total step budget"));
                    }
                    (b.steps - steps)
                        .min(remaining)
                        .min((256 / (recorded_cost.max(child_cost) + 1)).clamp(1, 32))
                }
            } else if b.predicate {
                (b.steps - steps).min(32)
            } else {
                b.steps
            };
            if indexed {
                state.push(self.zero.clone());
            }
            if b.predicate {
                state.push(self.running.clone());
            }
            let mut changed = false;
            let mut histories = Vec::new();
            let body = |ports: &[GpuTensor]| {
                let current = &ports[..b.states.len()];
                let frames = b
                    .streams
                    .iter()
                    .zip(b.stream_axes)
                    .map(|(x, &(axis, rev))| {
                        let mut shape = x.shape().to_vec();
                        shape.remove(axis);
                        let frame = self.gpu.allocate(&shape)?;
                        self.frame(&ports[current.len()], x, &frame, axis, rev, false)?;
                        Ok(frame)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let args = current
                    .iter()
                    .chain(&frames)
                    .chain(b.captures)
                    .collect::<Vec<_>>();
                let mut next = match &mut nested {
                    Some(record) => {
                        let before = self.stats.get().device_steps;
                        // History writes use a local index. A child Loop
                        // sees the absolute outer index across all batches.
                        let offset;
                        let index = if !index_child {
                            None
                        } else if steps == 0 {
                            Some(&ports[current.len()])
                        } else {
                            offset = ports[current.len()].affine(1., steps as f32)?;
                            Some(&offset)
                        };
                        let (out, used) = record(&args, index, steps + count - 1)?;
                        child_cost = used;
                        // Predicated children charge actual iterations only
                        // at the final read. Still bound the command buffer
                        // by the size of their worst-case recording.
                        recorded_cost = self.stats.get().device_steps.saturating_sub(before);
                        out
                    }
                    None => self.evaluate(b.stage, &args)?,
                };
                let predicate = if b.predicate {
                    let p = next.pop().expect("validated sequence test");
                    if !p.shape().is_empty() {
                        return Err(invalid("expected scalar loop test"));
                    }
                    Some(p.scale(-1.)?)
                } else {
                    None
                };
                if current
                    .iter()
                    .zip(&next)
                    .any(|(a, b)| a.shape() != b.shape())
                {
                    changed = true;
                    return Err(invalid("recurrent shape changed during recording"));
                }
                if indexed {
                    let index = &ports[current.len()];
                    for (x, &(axis, rev, rank)) in next.drain(current.len()..).zip(b.history) {
                        if x.shape().len() != rank {
                            return Err(invalid("unexpected history rank"));
                        }
                        let mut shape = x.shape().to_vec();
                        shape.insert(axis, count);
                        // Bound speculation when a guarded history frame is large.
                        if self.gpu.bytes(&shape).is_err() && b.predicate {
                            changed = true;
                            return Err(invalid("guarded history exceeds device limit"));
                        }
                        let series = self.gpu.allocate(&shape)?;
                        self.frame(index, &series, &x, axis, rev, true)?;
                        histories.push(series);
                    }
                    next.push(index.affine(1., 1.)?);
                }
                next.extend(predicate);
                Ok(next)
            };
            let run = if b.predicate {
                let args = state.iter().collect::<Vec<_>>();
                self.gpu
                    .device_while(&args, count, |v| v.last().unwrap().lt_scalar(0.), body)
                    .and_then(|run| {
                        let (n, active) = run.read_status(|_| {})?;
                        stats.status_reads += 1;
                        Ok((run.pending_outputs().to_vec(), n, active))
                    })
            } else {
                self.replay(&state, count, inside, body)
                    .map(|out| (out, count, false))
            };
            if changed {
                // The rejected recording did not submit any body work.
                // Scan requires invariant shapes. Only Loop permits growth.
                if !b.streams.is_empty() {
                    return Err(invalid("Scan state shape changed"));
                }
                if self.recording.get() != 0 {
                    return Ok(None);
                }
                return self.changing_shape(b).map(Some);
            }
            let (mut next, n, active) = run?;
            next.truncate(b.states.len());
            state = next;
            steps += n;
            let work = if b.predicate {
                child_cost.checked_mul(n)
            } else {
                Some(child_cost)
            };
            stats.device_steps = work
                .and_then(|k| stats.device_steps.checked_add(k))
                .ok_or_else(|| invalid("nested step count overflow"))?;
            for (series, chunk) in chunks.iter_mut().zip(histories) {
                // Only a predicate Loop can stop early, and Loop stacks on axis 0.
                series.push(if n == count {
                    chunk
                } else {
                    chunk.narrow(0, 0, n)?
                });
            }
            if !active || steps == b.steps {
                if active && b.check_limit {
                    return Err(invalid("sequence exceeds step limit or total budget"));
                }
                break;
            }
        }
        for (series, &(axis, _, _)) in chunks.into_iter().zip(b.history) {
            state.push(join(series, axis)?);
        }
        stats.device_steps += steps;
        self.stats.set(stats);
        Ok(Some(SequenceResult {
            steps,
            values: state,
        }))
    }
}

impl Backend<'_> {
    // A variable shape cannot reuse fixed output slots. Record bounded
    // windows, select the executed prefix on the GPU and keep only its history.
    fn changing_shape(
        &self,
        b: &SequenceBlock<'_, GpuTensor>,
    ) -> Result<SequenceResult<GpuTensor>> {
        let mut initial = b.states.iter().collect::<Vec<_>>();
        initial.push(&self.running);
        let mut histories = vec![vec![]; b.history.len()];
        let before = self.gpu.transfer_stats();
        let (mut state, steps) = self.gpu.device_dynamic_while(
            &initial,
            Some(b.steps),
            |i, values| {
                if i == b.steps && !b.check_limit {
                    Ok(self.zero.clone())
                } else {
                    values.last().unwrap().lt_scalar(0.)
                }
            },
            |_, values| {
                let current = &values[..b.states.len()];
                let args = current.iter().chain(b.captures).collect::<Vec<_>>();
                let mut out = self.evaluate(b.stage, &args)?;
                if current
                    .iter()
                    .zip(&out)
                    .any(|(a, b)| a.shape().len() != b.shape().len())
                {
                    return Err(invalid("incompatible recurrent rank"));
                }
                let test = if b.predicate {
                    let p = out.pop().unwrap();
                    if !p.shape().is_empty() {
                        return Err(invalid("expected scalar loop test"));
                    }
                    p.scale(-1.)?
                } else {
                    self.running.clone()
                };
                for (series, frame) in histories.iter_mut().zip(out.drain(current.len()..)) {
                    series.push(frame);
                }
                out.push(test);
                Ok(out)
            },
        )?;
        let mut stats = self.stats.get();
        stats.status_reads +=
            (self.gpu.transfer_stats().since(before).downloaded_bytes / 8) as usize;
        stats.device_steps += steps;
        self.stats.set(stats);
        state.truncate(b.states.len());
        for frames in histories {
            state.push(self.gpu.batch(|| Self::stack(&frames[..steps], 0))?);
        }
        Ok(SequenceResult {
            steps,
            values: state,
        })
    }

    // Read or write one non-contiguous Scan frame, using the same device
    // counter as the repeated stage. Axis and direction are independent.
    fn frame(
        &self,
        index: &GpuTensor,
        series: &GpuTensor,
        frame: &GpuTensor,
        axis: usize,
        reverse: bool,
        write: bool,
    ) -> Result<()> {
        let kernels = self.gpu.cached_program(
            &self.kernels,
            ["gather_frame", "emit_frame"],
            &[],
            include_str!("sequence.wgsl"),
        )?;
        let inner: usize = series.shape()[axis + 1..].iter().product();
        let params = [
            frame.numel() as u32,
            inner as u32,
            series.shape()[axis] as u32,
            u32::from(reverse),
        ];
        let (src, dst) = if write {
            (frame, series)
        } else {
            (series, frame)
        };
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                &kernels[usize::from(write)],
                &params,
                &[&index.buffer, &src.buffer, &dst.buffer],
                grid_128(frame.numel()),
            )
        })
    }

    // Even long Scans retain one set of intermediate buffers. Only the
    // requested history spans the entire sequence. Stage simultaneous state
    // assignments to handle identities, views and swaps without aliasing.
    fn replay(
        &self,
        initial: &[GpuTensor],
        count: usize,
        inside: bool,
        body: impl FnOnce(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<Vec<GpuTensor>> {
        let state = initial
            .iter()
            .map(|t| self.gpu.allocate(t.shape()))
            .collect::<Result<Vec<_>>>()?;
        let prior = self.stats.get().device_steps;
        let (program, ()) = self.gpu.trace(|| {
            let mut next = body(&state)?;
            for src in &mut next {
                if state.iter().any(|s| s.buffer == src.buffer) {
                    let mut snapshot = self.gpu.allocate(src.shape())?;
                    snapshot.copy_(src)?;
                    *src = snapshot;
                }
            }
            for (mut slot, src) in state.iter().cloned().zip(&next) {
                slot.copy_(src)?;
            }
            Ok(())
        })?;
        // Limit parent batch sizes by the number of nested iterations.
        // Child programs are themselves being recorded, not submitted here.
        let cost = self
            .stats
            .get()
            .device_steps
            .saturating_sub(prior)
            .saturating_add(1);
        if inside && cost.saturating_mul(count) > MAX_EMBEDDED_STEPS {
            self.declined.set(true);
            return Err(invalid("nested recording exceeds replay limit"));
        }
        let batch = (256 / cost).max(1);
        for start in (0..count).step_by(batch) {
            self.gpu.record(|enc| {
                if start == 0 {
                    for (src, dst) in initial.iter().zip(&state) {
                        dst.copy_from(enc, &src.buffer);
                    }
                }
                for _ in 0..(count - start).min(batch) {
                    program.encode(enc);
                }
                Ok(())
            })?;
        }
        Ok(state)
    }
}
