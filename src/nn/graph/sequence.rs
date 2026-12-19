//! Time-major evaluation with explicit recurrent state.
use super::{ForwardGraph, GraphOp, GraphValue};
use crate::{Error, Result, Tensor};

#[derive(Clone, Debug)]
pub(super) struct Layout {
    steps: usize,
    states: usize,
    slots: Vec<usize>,
    pub(super) first_step_end: usize,
}

impl Layout {
    pub(super) fn check_inputs(&self, inputs: &[&Tensor]) -> Result<()> {
        let steps = sequence_length(&inputs[..inputs.len() - self.states])?;
        if steps != self.steps {
            return Err(Error::InvalidShape(format!(
                "unrolled graph expects {} time steps, got {steps}",
                self.steps
            )));
        }
        Ok(())
    }

    pub(super) fn check_states(&self, inputs: &[&Tensor], tape: &[Tensor]) -> Result<()> {
        let initial = &inputs[inputs.len() - self.states..];
        for slots in self.slots.chunks(self.states.max(1)) {
            check_state(initial, slots.iter().map(|&i| &tape[i]))?;
        }
        Ok(())
    }
}

impl<'a> ForwardGraph<'a> {
    /// A statically unrolled graph reports its step count and number of
    /// trailing state inputs/outputs. Ordinary graphs return `None`.
    pub fn sequence_layout(&self) -> Option<(usize, usize)> {
        self.sequence.as_ref().map(|s| (s.steps, s.states))
    }

    /// State output slots of a static expansion in time-major order, before
    /// detaching any edges. Empty for an ordinary graph or a stateless scan.
    pub fn state_indices(&self) -> &[usize] {
        self.sequence.as_ref().map_or(&[], |s| &s.slots)
    }

    fn sequence_arity(&self, states: usize, truncate: Option<usize>) -> Result<(usize, usize)> {
        if self.sequence.is_some() || states >= self.inputs || states > self.outputs.len() {
            return Err(Error::InvalidArgument(
                "expected a step graph with at least one sequence input and one output per state"
                    .into(),
            ));
        }
        if truncate == Some(0) {
            return Err(Error::InvalidArgument(
                "truncation interval must be positive".into(),
            ));
        }
        Ok((self.inputs - states, self.outputs.len() - states))
    }

    /// Run a step graph over time-major inputs (`[time, ...]`). At each step
    /// the inputs are the current frames followed by the previous states.
    /// Return the stacked readouts and the last states, in declaration order.
    /// States are the last `initial.len()` outputs and keep their shapes and dtypes.
    ///
    /// `None` keeps the full backward graph. `Some(k)` detaches only the
    /// recurrent edges after every k steps. Readouts on both sides and the
    /// final states retain their gradients. A streaming caller can detach the
    /// returned state explicitly when starting a new truncation window.
    pub fn unroll(
        &self,
        sequences: &[&Tensor],
        initial: &[&Tensor],
        truncate: Option<usize>,
    ) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
        let (streams, readouts) = self.sequence_arity(initial.len(), truncate)?;
        if sequences.len() != streams {
            return Err(Error::InvalidArgument(format!(
                "expected {streams} time-major inputs, got {}",
                sequences.len()
            )));
        }
        let steps = sequence_length(sequences)?;
        let uses = self.consumers();
        let mut state: Vec<_> = initial.iter().copied().cloned().collect();
        let mut outputs = vec![Vec::new(); readouts];
        let mut frames = Vec::with_capacity(streams);
        for t in 0..steps {
            frames.clear();
            for x in sequences {
                frames.push(x.select(0, t as isize)?);
            }
            if boundary(t, truncate) {
                for s in &mut state {
                    *s = s.detach();
                }
            }
            let inputs: Vec<_> = frames.iter().chain(&state).collect();
            let mut values = self.run_multi(&inputs, &uses)?;
            check_state(initial, &values[readouts..])?;
            for (series, value) in outputs.iter_mut().zip(values.drain(..readouts)) {
                series.push(value);
            }
            state = values;
        }
        let outputs = outputs
            .iter()
            .map(|series| Tensor::stack(series, 0))
            .collect::<Result<_>>()?;
        Ok((outputs, state))
    }

    /// Expand a step graph into a fixed-length graph for device execution.
    /// Pass the time-major sequences followed by `state_count` initial states
    /// to [`Self::forward_multi`]. Results are stacked readouts followed by
    /// terminal states. Truncation has the same semantics as [`Self::unroll`].
    /// The step layers and their parameter names are shared across time.
    pub fn unrolled(
        &self,
        steps: usize,
        state_count: usize,
        truncate: Option<usize>,
    ) -> Result<Self> {
        let (streams, readouts) = self.sequence_arity(state_count, truncate)?;
        if steps == 0 || steps > isize::MAX as usize {
            return Err(Error::InvalidShape("invalid number of time steps".into()));
        }
        Self::build_multi(self.inputs, |graph, inputs| {
            let mut layout = Layout {
                steps,
                states: state_count,
                slots: Vec::new(),
                first_step_end: 0,
            };
            // Each step selects one frame per stream, replays the cell and
            // contributes one unsqueeze and at most one concat per readout.
            let per_step = streams + self.ops.len() + readouts * 2 + state_count;
            let too_large = || Error::InvalidShape("unrolled graph is too large".into());
            graph
                .ops
                .try_reserve_exact(steps.checked_mul(per_step).ok_or_else(too_large)?)
                .map_err(|_| too_large())?;
            let mut state = inputs[streams..].to_vec();
            let mut series = vec![Vec::new(); readouts];
            let mut slots = Vec::with_capacity(self.inputs + self.ops.len());
            for t in 0..steps {
                slots.clear();
                for &stream in &inputs[..streams] {
                    slots.push(graph.select(stream, 0, t as isize)?);
                }
                for &s in &state {
                    slots.push(if boundary(t, truncate) {
                        graph.detach(s)?
                    } else {
                        s
                    });
                }
                for (i, (a, b, op)) in self.ops.iter().enumerate() {
                    let mut op = op.clone();
                    match &mut op {
                        GraphOp::Attention { value, .. }
                        | GraphOp::MaskedAttention { value, .. }
                        | GraphOp::WherePositive { otherwise: value }
                        | GraphOp::Mamba3Angles { prior: Some(value) }
                        | GraphOp::Mamba3Coefficients { trap: value } => {
                            *value = slots[*value].index
                        }
                        GraphOp::Layer(..) => {
                            let name = self
                                .names
                                .get(&(i + 1))
                                .cloned()
                                .unwrap_or_else(|| (i + 1).to_string());
                            graph.names.insert(graph.ops.len() + 1, name);
                        }
                        GraphOp::Mamba3Angles { prior: None }
                        | GraphOp::Function(_)
                        | GraphOp::Detach => {}
                    }
                    slots.push(graph.push(slots[*a], b.map(|j| slots[j]), op)?);
                }
                if t == 0 {
                    layout.first_step_end = graph.ops.len();
                }
                for (frames, &slot) in series.iter_mut().zip(&self.outputs) {
                    frames.push(graph.unsqueeze(slots[slot], 0)?);
                }
                for (s, &slot) in state.iter_mut().zip(&self.outputs[readouts..]) {
                    *s = slots[slot];
                    layout.slots.push(s.index);
                }
            }
            let mut results = Vec::with_capacity(self.outputs.len());
            for frames in series {
                results.push(concat_frames(graph, &frames)?);
            }
            results.extend(state);
            graph.sequence = Some(layout);
            Ok(results)
        })
    }
}

// A balanced tree avoids copying every earlier frame on each append.
fn concat_frames(graph: &mut ForwardGraph<'_>, frames: &[GraphValue]) -> Result<GraphValue> {
    if let [only] = frames {
        return Ok(*only);
    }
    let (a, b) = frames.split_at(frames.len() / 2);
    let left = concat_frames(graph, a)?;
    let right = concat_frames(graph, b)?;
    graph.concat(left, right, 0)
}

fn boundary(t: usize, truncate: Option<usize>) -> bool {
    t > 0 && truncate.is_some_and(|k| t.is_multiple_of(k))
}

fn sequence_length(inputs: &[&Tensor]) -> Result<usize> {
    let steps = inputs[0].shape_ref().first().copied().unwrap_or(0);
    if steps == 0
        || steps > isize::MAX as usize
        || inputs.iter().any(|x| x.shape_ref().first() != Some(&steps))
    {
        return Err(Error::InvalidShape(
            "sequence inputs must share a nonempty leading time dimension".into(),
        ));
    }
    Ok(steps)
}

fn check_state<'a>(initial: &[&Tensor], state: impl IntoIterator<Item = &'a Tensor>) -> Result<()> {
    for (i, (before, after)) in initial.iter().zip(state).enumerate() {
        if before.shape_ref() != after.shape_ref() || before.dtype() != after.dtype() {
            return Err(Error::InvalidShape(format!(
                "state {i} must preserve shape and dtype, expected {:?} {:?}, got {:?} {:?}",
                before.shape_ref(),
                before.dtype(),
                after.shape_ref(),
                after.dtype()
            )));
        }
    }
    Ok(())
}
