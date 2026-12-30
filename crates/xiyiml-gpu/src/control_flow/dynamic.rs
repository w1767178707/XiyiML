//! Guarded shape-changing loops. A fixed bound can include the reverse
//! sweep in one submission. Streaming records only a window of future states.
use super::*;
use crate::GraphGradients;

/// Recording policy for [Gpu::device_dynamic_while], [Gpu::device_until_with],
/// [Gpu::device_masked_until_with] and device loop VJPs.
///
/// - A plain `usize` traces all steps up to a hard limit. A single submission
///   and status read cover both passes, but every candidate must be valid.
/// - `None` uses bounded lookahead (8 steps by default) without a global limit.
///   `Some(n)` uses the same policy with a hard limit. Each chunk needs one
///   8-byte status read. The terminal seed is built just once and training
///   backpropagates through the entire executed prefix, across chunk boundaries.
/// - [Self::chunked] selects a constant lookahead. [Self::adaptive] starts
///   small and increases it as work completes. A dynamic chunk can finish
///   sooner for rapidly growing or large state. Omit a limit only for
///   terminating loops.
///
/// Recording can call the condition and body on unexecuted states. Keep them
/// free of side effects and host reads. An error from a speculative future
/// shape is returned only if the device actually needs that step. Training
/// still retains saved activations for all executed steps.
#[derive(Clone, Copy, Debug)]
pub struct DeviceLoop {
    limit: Option<usize>,
    // (initial, maximum) lookahead, or None for a single submission.
    chunk: Option<(usize, usize)>,
}

impl DeviceLoop {
    /// Record at most `steps` candidate bodies ahead. Must be in 1..=u32::MAX.
    pub fn chunked(steps: usize) -> Self {
        Self::adaptive(steps, steps)
    }

    /// Start at `initial` steps and add the number of completed iterations,
    /// capped at `maximum`. Full blocks double in size until they reach the
    /// cap. Shorter blocks grow more slowly. Requires
    /// `1 <= initial <= maximum <= u32::MAX`.
    ///
    /// For example, `DeviceLoop::adaptive(4, 32).with_limit(60)` checks
    /// completion after at most 4, 12, 28 and 60 steps. The policy uses the
    /// existing block status and needs no additional synchronization.
    pub fn adaptive(initial: usize, maximum: usize) -> Self {
        Self {
            limit: None,
            chunk: Some((initial, maximum)),
        }
    }

    /// Return an error if the predicate is still true after this many steps.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    pub(super) fn block_size(self, completed: usize) -> Result<usize> {
        let remaining = self.limit.unwrap_or(usize::MAX).saturating_sub(completed);
        if let Some((initial, maximum)) = self.chunk {
            if initial == 0 || initial > maximum || maximum > u32::MAX as usize {
                return Err(invalid(
                    "expected 1 <= initial <= maximum <= u32::MAX for device loop blocks",
                ));
            }
            return Ok(initial
                .saturating_add(completed)
                .min(maximum)
                .min(remaining));
        }
        if remaining > u32::MAX as usize {
            return Err(invalid("step limit exceeds device counter"));
        }
        Ok(remaining)
    }
}

impl Default for DeviceLoop {
    fn default() -> Self {
        Self::chunked(8)
    }
}

impl From<usize> for DeviceLoop {
    fn from(limit: usize) -> Self {
        Self {
            limit: Some(limit),
            chunk: None,
        }
    }
}

impl From<Option<usize>> for DeviceLoop {
    fn from(limit: Option<usize>) -> Self {
        Self {
            limit,
            ..Self::default()
        }
    }
}

struct Path<T> {
    states: Vec<Vec<T>>,
    branches: Vec<Branch>,
    status: GpuTensor,
}

impl<T: CableTensor> Path<T> {
    fn new(gpu: &Gpu, state: Vec<T>) -> Result<Self> {
        validate_state(gpu, state.len(), &state)?;
        Ok(Self {
            states: vec![state],
            status: gpu.allocate(&[2])?,
            branches: Vec::new(),
        })
    }

    fn current(&self) -> &[T] {
        self.states
            .last()
            .expect("a path always has its initial state")
    }

    fn test(&mut self, gpu: &Gpu, run: impl FnOnce(&[T]) -> Result<T>) -> Result<T> {
        let (program, predicate) = gpu.trace(|| run(self.current()))?;
        self.branches.push(gpu.branch(
            program.guarded(gpu)?,
            &predicate,
            &self.status,
            &[],
            (0, 0),
        )?);
        Ok(predicate)
    }

    fn advance(
        &mut self,
        gpu: &Gpu,
        predicate: &T,
        step: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<()> {
        let (ops, next) = gpu.trace(|| step(self.current()))?;
        validate_state(gpu, next.len(), &next)?;
        self.branches
            .push(gpu.branch(ops.guarded(gpu)?, predicate, &self.status, &[], (3, 0))?);
        self.states.push(next);
        Ok(())
    }

    fn finish(&mut self, gpu: &Gpu, predicate: &T) -> Result<()> {
        self.branches
            .push(gpu.branch(Vec::new(), predicate, &self.status, &[], (4, 0))?);
        Ok(())
    }

    fn trace(
        gpu: &Gpu,
        initial: &[&T],
        limit: usize,
        mut condition: impl FnMut(usize, &[T]) -> Result<T>,
        mut step: impl FnMut(usize, &[T]) -> Result<Vec<T>>,
    ) -> Result<(Self, T)> {
        if limit > u32::MAX as usize {
            return Err(invalid("step limit exceeds device counter"));
        }
        let mut path = Self::new(gpu, initial.iter().copied().cloned().collect())?;
        for i in 0..limit {
            let predicate = path.test(gpu, |state| condition(i, state))?;
            path.advance(gpu, &predicate, |state| step(i, state))?;
        }
        let predicate = path.test(gpu, |state| condition(limit, state))?;
        path.finish(gpu, &predicate)?;
        Ok((path, predicate))
    }

    // Reuse the status buffer and the host vectors for successive chunks.
    // read_status waits for this submission, so the next chunk can safely
    // clear the same two words even if the state shapes have changed.
    fn submit(&mut self) -> Result<(Vec<T>, usize, bool)> {
        let status = DeviceRun::<T> {
            outputs: Vec::new(),
            status: self.status.clone(),
        };
        let (steps, active) = status.read_status(|enc| {
            enc.clear_buffer(&status.status.buffer);
            for gate in &self.branches {
                gate.encode(enc);
            }
        })?;
        let out = self.states.swap_remove(steps);
        self.states.clear();
        self.branches.clear();
        Ok((out, steps, active))
    }

    fn execute(mut self) -> Result<(Vec<T>, usize)> {
        let (state, steps, active) = self.submit()?;
        if active {
            return Err(invalid("device loop exceeded the step limit"));
        }
        Ok((state, steps))
    }
}

// Count each buffer once, even when views occupy multiple slots or the
// body permutes its inputs. Typical state lists are small, so no per-step
// hash table or extra buffer handles are needed.
fn state_bytes<T: CableTensor>(state: &[T], previous: &[T]) -> (u64, u64) {
    let mut size = 0u64;
    let mut added = 0u64;
    for (i, value) in state.iter().enumerate() {
        let buffer = value.buffer();
        if state[..i].iter().any(|other| other.buffer() == buffer) {
            continue;
        }
        size = size.saturating_add(buffer.size());
        if !previous.iter().any(|old| old.buffer() == buffer) {
            added = added.saturating_add(buffer.size());
        }
    }
    (size, added)
}

impl Gpu {
    /// Run a shape-changing loop with a device predicate. Pass `None` to
    /// discover shapes in chunks until termination, `Some(n)` to also limit
    /// the total step count, or `n` for one submission. See [DeviceLoop].
    /// For arbitrary host logic use [Self::dynamic_while].
    pub fn device_dynamic_while<T: CableTensor>(
        &self,
        initial: &[&T],
        schedule: impl Into<DeviceLoop>,
        mut condition: impl FnMut(usize, &[T]) -> Result<T>,
        mut body: impl FnMut(usize, &[T]) -> Result<Vec<T>>,
    ) -> Result<(Vec<T>, usize)> {
        let schedule = schedule.into();
        if schedule.chunk.is_none() {
            let limit = schedule.limit.expect("single submission has a bound");
            return Path::trace(self, initial, limit, condition, body)?
                .0
                .execute();
        }
        let mut path = Path::new(self, initial.iter().copied().cloned().collect())?;
        let mut total = 0usize;
        let mut carry = None;
        loop {
            let bound = schedule.block_size(total)?;
            let initial_bytes = state_bytes(path.current(), &[]).0;
            let mut current_bytes = initial_bytes;
            let mut bytes = 0u64;
            let mut pending = None;
            for i in 0..=bound {
                let index = total + i;
                // The previous chunk already evaluated this condition. Reuse
                // its device scalar, including at state-changing boundaries.
                let predicate = if let Some(pred) = carry.take() {
                    pred
                } else {
                    match path.test(self, |s| condition(index, s)) {
                        Ok(pred) => pred,
                        Err(err) => {
                            if i == 0 {
                                return Err(err);
                            }
                            // The prefix ends just before the failed condition.
                            let (out, steps, _) = path.submit()?;
                            if steps == i {
                                return Err(err);
                            }
                            return Ok((out, total + steps));
                        }
                    }
                };
                // Avoid speculative exponential growth. This estimate counts
                // state only, not saved activations or intermediate storage.
                if i == bound
                    || bytes >= 16 << 20
                    || current_bytes >= initial_bytes.saturating_mul(4)
                {
                    path.finish(self, &predicate)?;
                    carry = Some(predicate);
                    break;
                }
                if let Err(err) = path.advance(self, &predicate, |s| body(index, s)) {
                    // A false predicate means the failing body was not needed.
                    path.finish(self, &predicate)?;
                    pending = Some(err);
                    break;
                }
                let (size, added) = state_bytes(path.current(), &path.states[i]);
                current_bytes = size;
                bytes = bytes.saturating_add(added);
            }
            let (out, steps, active) = path.submit()?;
            total += steps;
            if !active {
                return Ok((out, total));
            }
            if let Some(err) = pending {
                return Err(err);
            }
            if schedule.limit == Some(total) || total == usize::MAX {
                return Err(invalid("device loop exceeded the step limit"));
            }
            path.states.push(out);
        }
    }
}

// An adjoint slot is written by exactly one of two mutually exclusive gates:
// either its own terminal seed or the VJP of its successor. Unconnected slots
// remain zero (fresh WebGPU buffers are zero-initialized).
impl<T: LoopTensor, C, S> LoopDriver<T> for Guarded<C, S>
where
    C: FnMut(usize, &[T]) -> Result<T>,
    S: FnMut(&[T]) -> Result<Vec<T>>,
{
    fn run<Frame>(
        self,
        gpu: &Gpu,
        initial: &[&T],
        parameters: usize,
        mut forward: impl FnMut(&[T]) -> Result<(Vec<T>, Frame)>,
        mut backward: impl FnMut(Frame, &[T]) -> Result<GraphGradients<T>>,
    ) -> Result<(GraphGradients<T>, usize)> {
        let Self(schedule, condition, mut seeds) = self;
        if schedule.chunk.is_some() {
            let mut history = Vec::new();
            let (out, steps) =
                gpu.device_dynamic_while(initial, schedule, condition, |_, state| {
                    let (next, frame) = forward(state)?;
                    history.push((state.iter().map(|v| v.shape().to_vec()).collect(), frame));
                    Ok(next)
                })?;
            history.truncate(steps);
            return gpu.segment(|| {
                let dy = seeds(&out)?;
                reverse(gpu, out, parameters, history, dy, backward)
            });
        }
        let limit = schedule.limit.expect("single submission has a bound");
        let mut history = Vec::new();
        let (mut path, predicate) = Path::trace(gpu, initial, limit, condition, |_, state| {
            let (next, frame) = forward(state)?;
            history.push(frame);
            Ok(next)
        })?;
        let mut slots = Vec::new();
        let mut totals: Vec<Option<T>> = vec![None; parameters];
        let mut connected = vec![true; initial.len()];
        for i in (0..=limit).rev() {
            let state = &path.states[i];
            let adjoints = state
                .iter()
                .map(|x| T::allocate(gpu, x.shape()))
                .collect::<Result<Vec<_>>>()?;
            let (program, dy) = gpu.trace(|| seeds(state))?;
            validate_state(gpu, state.len(), &dy)?;
            let copies = dy.iter().zip(&adjoints).collect::<Vec<_>>();
            path.branches.push(gpu.branch(
                program.guarded(gpu)?,
                &predicate,
                &path.status,
                &copies,
                (5, i as u32),
            )?);
            if i < limit {
                let frame = history.pop().expect("one saved frame per possible step");
                let (program, (inputs, updates)) = gpu.trace(|| {
                    let g = backward(frame, &slots)?;
                    if g.inputs.len() != state.len() || g.parameters.len() != parameters {
                        return Err(invalid("loop gradient count changed"));
                    }
                    let mut updates = Vec::new();
                    for (sum, delta) in totals.iter_mut().zip(g.parameters) {
                        if let Some(delta) = delta {
                            if sum.is_none() {
                                *sum = Some(T::allocate(gpu, delta.shape())?);
                            }
                            let dst = sum.as_ref().unwrap();
                            updates.push((dst.sum_with(&delta)?, dst.clone()));
                        }
                    }
                    Ok((g.inputs, updates))
                })?;
                if i == 0 {
                    connected = inputs.iter().map(Option::is_some).collect();
                }
                let copies = inputs
                    .iter()
                    .zip(&adjoints)
                    .filter_map(|(src, dst)| src.as_ref().map(|t| (t, dst)))
                    .chain(updates.iter().map(|(value, dst)| (value, dst)))
                    .collect::<Vec<_>>();
                path.branches.push(gpu.branch(
                    program.guarded(gpu)?,
                    &predicate,
                    &path.status,
                    &copies,
                    (6, i as u32),
                )?);
            }
            slots = adjoints;
        }
        let (outputs, steps) = path.execute()?;
        if steps == 0 {
            totals.fill(None);
        }
        let inputs = slots
            .into_iter()
            .zip(connected)
            .map(|(v, active)| (active || steps == 0).then_some(v))
            .collect();
        Ok((
            GraphGradients {
                outputs,
                inputs,
                parameters: totals,
            },
            steps,
        ))
    }
}
