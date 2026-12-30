//! Lossless spike storage and verified activation recomputation.
pub use crate::autograd::{
    CheckpointModule, CheckpointOptions, CompressedActivation, Compression, checkpoint,
    checkpoint_with_options,
};
use crate::{Error, Result, Tensor, nn::Module, profiler};

use std::{cell::OnceCell, rc::Rc};

mod auto;
pub use auto::{AutoCheckpoint, CheckpointedSequence};

/// Checkpoint a module with explicit state. Replay restores registered buffers and RNG states.
pub fn optimize_memory<M: Module + 'static>(module: M) -> CheckpointModule<M> {
    CheckpointModule::new(module)
}

fn validate_inputs(sequence: &Tensor, initial: &[Tensor]) -> Result<()> {
    let dtype = sequence.dtype();
    if sequence.ndim() == 0
        || sequence.numel() == 0
        || !dtype.is_floating()
        || initial.is_empty()
        || initial.iter().any(|s| s.numel() == 0 || s.dtype() != dtype)
    {
        return Err(Error::InvalidArgument(
            "expected a nonempty floating sequence and one or more nonempty states with its dtype"
                .into(),
        ));
    }
    Ok(())
}

fn validate_step(
    x: &Tensor,
    prev: &[Tensor],
    output: &Tensor,
    next: &[Tensor],
    frame_shape: &OnceCell<Vec<usize>>,
) -> Result<()> {
    let shape = output.shape();
    if output.numel() == 0
        || output.dtype() != x.dtype()
        || shape.first() != x.shape().first()
        || next.len() != prev.len()
        || next
            .iter()
            .zip(prev)
            .any(|(a, b)| a.dtype() != b.dtype() || a.shape() != b.shape())
        || frame_shape.get_or_init(|| shape[1..].to_vec()).as_slice() != &shape[1..]
    {
        return Err(Error::InvalidShape(
            "checkpoint step changed time, state count, shape or dtype".into(),
        ));
    }
    Ok(())
}

/// Single-state version of [`checkpoint_sequence_many`].
pub fn checkpoint_sequence(
    sequence: &Tensor,
    initial: &Tensor,
    parameters: &[Tensor],
    chunk: usize,
    step: impl Fn(&Tensor, &Tensor, &[Tensor]) -> Result<(Tensor, Tensor)> + 'static,
) -> Result<(Tensor, Tensor)> {
    let (y, mut state) = checkpoint_sequence_many(
        sequence,
        std::slice::from_ref(initial),
        parameters,
        chunk,
        move |x, s, p| step(x, &s[0], p).map(|(y, h)| (y, vec![h])),
    )?;
    Ok((y, state.remove(0)))
}

/// Checkpoint a time-major scan without truncating the gradient at chunk boundaries.
/// Each call receives a chunk, ordered states and explicit parameters. A deterministic
/// step must preserve chunk length, each state shape and the sequence's floating
/// dtype. Different states may have different shapes. Replay checks output and all
/// state values, even when the loss uses only the final state.
pub fn checkpoint_sequence_many(
    sequence: &Tensor,
    initial: &[Tensor],
    parameters: &[Tensor],
    chunk: usize,
    step: impl Fn(&Tensor, &[Tensor], &[Tensor]) -> Result<(Tensor, Vec<Tensor>)> + 'static,
) -> Result<(Tensor, Vec<Tensor>)> {
    validate_inputs(sequence, initial)?;
    let step = Rc::new(step);
    let count = initial.len();
    let frame = Rc::new(OnceCell::new());
    super::functional::chunk_forward(
        sequence,
        chunk,
        Some(initial.to_vec()),
        |x, carry| {
            let states = carry.ok_or_else(|| Error::Autograd("missing checkpoint state".into()))?;
            let mut inputs = Vec::with_capacity(1 + count + parameters.len());
            inputs.push(x.clone());
            inputs.extend_from_slice(states);
            inputs.extend_from_slice(parameters);
            let apply = step.clone();
            let expected = frame.clone();
            let flat = checkpoint(&inputs, move |inputs| {
                let (prev, p) = inputs[1..].split_at(count);
                let (output, next) = apply(&inputs[0], prev, p)?;
                validate_step(&inputs[0], prev, &output, &next, &expected)?;
                let packed = std::iter::once(&output)
                    .chain(&next)
                    .map(|t| t.reshape(&[t.numel()]))
                    .collect::<Result<Vec<_>>>()?;
                Tensor::concat(&packed, 0)
            })?;
            let mut output_shape = vec![x.shape()[0]];
            output_shape.extend_from_slice(
                frame
                    .get()
                    .ok_or_else(|| Error::Autograd("missing checkpoint output".into()))?,
            );
            let mut offset = output_shape.iter().product();
            let output = flat.narrow(0, 0, offset)?.reshape(&output_shape)?;
            let mut next = Vec::with_capacity(count);
            for s in states {
                next.push(flat.narrow(0, offset, s.numel())?.reshape(&s.shape())?);
                offset += s.numel();
            }
            Ok((output, next))
        },
        |s| s,
    )
}

/// Logical activation model for a first-order training scan. Excludes existing
/// inputs, gradients, graph metadata, allocator overhead and kernel scratch.
/// Frame costs are extrapolated linearly. The budget is an estimate, not an RSS limit.
#[derive(Clone, Copy, Debug)]
pub struct CheckpointEstimate {
    steps: usize,
    state: usize,
    output: usize,
    item: usize,
    replay_fixed: usize,
    replay_per_step: usize,
}

/// Byte estimates for one temporal partition of a checkpointed sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointPlan {
    pub chunk: usize,
    pub chunks: usize,
    /// Packed outputs and all boundary states, plus the concatenated output.
    pub retained_bytes: usize,
    /// Dense upper bound for exact replay snapshots before automatic compression.
    pub verification_bytes: usize,
    /// One replay, including private inputs, parameters, activations and packed output.
    pub replay_bytes: usize,
    pub estimated_peak_bytes: usize,
}

fn overflow() -> Error {
    Error::InvalidArgument("checkpoint memory estimate overflows usize".into())
}
fn bytes(t: &Tensor) -> Result<usize> {
    t.numel()
        .checked_mul(t.dtype().element_size())
        .ok_or_else(overflow)
}
fn sum(xs: &[usize]) -> Result<usize> {
    xs.iter()
        .try_fold(0usize, |a, &b| a.checked_add(b).ok_or_else(overflow))
}
fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(overflow)
}

impl CheckpointEstimate {
    /// Supply one representative output frame and a measured or analytical cost
    /// for activations inside one step, including its outputs but excluding inputs.
    pub fn new(
        sequence: &Tensor,
        initial: &[Tensor],
        parameters: &[Tensor],
        output_frame: &Tensor,
        activation_bytes_per_step: usize,
    ) -> Result<Self> {
        validate_inputs(sequence, initial)?;
        if output_frame.numel() == 0 || output_frame.dtype() != sequence.dtype() {
            return Err(Error::InvalidArgument(
                "invalid output frame for checkpoint estimate".into(),
            ));
        }
        let steps = sequence.shape()[0];
        let state = initial.iter().try_fold(0, |n, s| sum(&[n, s.numel()]))?;
        let item = sequence.dtype().element_size();
        let replay_fixed = parameters
            .iter()
            .try_fold(product(product(2, state)?, item)?, |n, p| {
                sum(&[n, bytes(p)?])
            })?;
        let replay_per_step = sum(&[
            bytes(sequence)? / steps,
            bytes(output_frame)?,
            activation_bytes_per_step,
        ])?;
        Ok(Self {
            steps,
            state,
            output: output_frame.numel(),
            item,
            replay_fixed,
            replay_per_step,
        })
    }

    /// Profile one time step on private tensor copies, with gradient tracking enabled.
    /// Use a pure step without captured mutable state. Requires no active thread-local
    /// profiler. For variable-cost models use [`Self::new`] with a representative cost.
    pub fn probe(
        sequence: &Tensor,
        initial: &[Tensor],
        parameters: &[Tensor],
        step: impl FnOnce(&Tensor, &[Tensor], &[Tensor]) -> Result<(Tensor, Vec<Tensor>)>,
    ) -> Result<Self> {
        validate_inputs(sequence, initial)?;
        if profiler::is_enabled() {
            return Err(Error::InvalidArgument(
                "checkpoint probe needs an idle thread-local profiler".into(),
            ));
        }
        let copy = |t: &Tensor| -> Result<Tensor> {
            let x = t.detach().copy();
            x.set_requires_grad(t.requires_grad())?;
            Ok(x)
        };
        let x = crate::enable_grad(|| copy(&sequence.narrow(0, 0, 1)?))?;
        let s = initial.iter().map(copy).collect::<Result<Vec<_>>>()?;
        let p = parameters.iter().map(copy).collect::<Result<Vec<_>>>()?;
        let ((y, next), report) = profiler::profile(
            profiler::ProfilerOptions {
                record_shapes: false,
                max_events: 1,
                ..Default::default()
            },
            || crate::enable_grad(|| step(&x, &s, &p)),
        )?;
        validate_step(&x, &s, &y, &next, &OnceCell::new())?;
        if report.memory.counters_saturated {
            return Err(overflow());
        }
        Self::new(
            sequence,
            initial,
            parameters,
            &y,
            usize::try_from(report.memory.peak_live_bytes).map_err(|_| overflow())?,
        )
    }

    pub fn for_chunk(&self, chunk: usize) -> Result<CheckpointPlan> {
        if chunk == 0 {
            return Err(Error::InvalidArgument(
                "checkpoint chunk must be positive".into(),
            ));
        }
        let chunk = chunk.min(self.steps);
        let chunks = self.steps.div_ceil(chunk);
        let output = product(self.output, self.steps)?;
        let packed = sum(&[output, product(self.state, chunks)?])?;
        let retained_bytes = product(sum(&[output, packed])?, self.item)?;
        let verification_bytes = product(packed, self.item.max(4))?;
        let replay_bytes = sum(&[self.replay_fixed, product(chunk, self.replay_per_step)?])?;
        let estimated_peak_bytes = sum(&[retained_bytes, verification_bytes, replay_bytes])?;
        Ok(CheckpointPlan {
            chunk,
            chunks,
            retained_bytes,
            verification_bytes,
            replay_bytes,
            estimated_peak_bytes,
        })
    }

    /// With a byte budget, minimize chunk count then estimated peak. Without
    /// a budget, minimize peak and break ties in favor of fewer chunks.
    pub fn plan(&self, budget_bytes: Option<usize>) -> Result<CheckpointPlan> {
        let mut best: Option<CheckpointPlan> = None;
        let mut count = 1;
        loop {
            // For each distinct ceil(T / chunk), the shortest chunk minimizes peak.
            let chunk = self.steps.div_ceil(count);
            if let Ok(plan) = self.for_chunk(chunk) {
                if budget_bytes.is_some_and(|cap| plan.estimated_peak_bytes <= cap) {
                    return Ok(plan);
                }
                if best.is_none_or(|b| plan.estimated_peak_bytes < b.estimated_peak_bytes) {
                    best = Some(plan);
                }
            }
            if chunk == 1 {
                break;
            }
            count = self.steps.div_ceil(chunk - 1);
        }
        let best = best.ok_or_else(overflow)?;
        if budget_bytes.is_some() {
            return Err(Error::InvalidArgument(format!(
                "checkpoint budget too small; estimated minimum is {} bytes",
                best.estimated_peak_bytes
            )));
        }
        Ok(best)
    }
}
