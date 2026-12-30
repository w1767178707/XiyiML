//! Spiking recurrent networks. Explicit recurrence is time-major, Module is batch-first.
use super::{SpikingCell, Surrogate, layer::FeedbackCell};
use crate::{
    Error, Result, Tensor,
    func::FunctionalState,
    nn::{Linear, Module},
    random::Rng,
};
use std::cell::RefCell;
mod gates;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RnnKind {
    Vanilla,
    Gru,
    Lstm,
}

#[derive(Debug, Clone, Copy)]
pub struct RnnConfig {
    pub layers: usize,
    pub bidirectional: bool,
    pub bias: bool,
    pub gates: Surrogate,
    pub candidate: Option<Surrogate>,
}
impl Default for RnnConfig {
    fn default() -> Self {
        Self {
            layers: 1,
            bidirectional: false,
            bias: true,
            gates: Surrogate::Erf { alpha: 2. },
            candidate: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RnnState {
    /// [layers * directions, batch, hidden], forward direction first.
    pub hidden: Tensor,
    pub cell: Option<Tensor>,
}
impl RnnState {
    pub fn detach(&self) -> Self {
        Self {
            hidden: self.hidden.detach(),
            cell: self.cell.as_ref().map(Tensor::detach),
        }
    }
}

#[derive(Debug)]
struct Projection {
    input: Linear,
    hidden: Linear,
}

#[derive(Debug)]
pub struct SpikingRnn {
    mode: crate::nn::StepMode,
    blocks: Vec<Projection>,
    kind: RnnKind,
    config: RnnConfig,
    input: usize,
    hidden: usize,
    memory: RefCell<Option<RnnState>>,
}
fn invalid() -> Error {
    Error::InvalidShape("invalid spiking RNN dimensions or initial state".into())
}

impl SpikingRnn {
    pub fn new(
        kind: RnnKind,
        input: usize,
        hidden: usize,
        config: RnnConfig,
        rng: &mut Rng,
    ) -> Result<Self> {
        config.gates.validate()?;
        if let Some(s) = config.candidate {
            s.validate()?;
        }
        if input == 0 || hidden == 0 || config.layers == 0 {
            return Err(invalid());
        }
        let dirs = 1 + usize::from(config.bidirectional);
        let gate_count = match kind {
            RnnKind::Vanilla => 1,
            RnnKind::Gru => 3,
            RnnKind::Lstm => 4,
        };
        let size = hidden.checked_mul(gate_count).ok_or_else(invalid)?;
        let count = config.layers.checked_mul(dirs).ok_or_else(invalid)?;
        let mut blocks = Vec::new();
        blocks.try_reserve_exact(count).map_err(|_| invalid())?;
        for i in 0..count {
            let features = if i < dirs {
                input
            } else {
                hidden.checked_mul(dirs).ok_or_else(invalid)?
            };
            if size
                .checked_mul(features.max(hidden))
                .is_none_or(|n| n > isize::MAX as usize / 8)
            {
                return Err(invalid());
            }
            blocks.push(Projection {
                input: Linear::new(features, size, config.bias, rng)?,
                hidden: Linear::new(hidden, size, config.bias, rng)?,
            });
        }
        Ok(Self {
            blocks,
            kind,
            config,
            input,
            hidden,
            mode: crate::nn::StepMode::BatchFirst,
            memory: RefCell::new(None),
        })
    }
    pub fn state(&self) -> Option<RnnState> {
        self.memory.borrow().clone()
    }
    pub fn reset(&self) {
        self.memory.replace(None);
    }
    pub fn detach_state(&self) {
        self.memory.replace(self.state().map(|s| s.detach()));
    }

    fn graph_step(
        kind: RnnKind,
        config: RnnConfig,
        hidden: usize,
        x: &Tensor,
        u: &Tensor,
        h: &Tensor,
        c: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let gate = config.gates;
        let candidate = config.candidate.unwrap_or(gate);
        let part = |t: &Tensor, i: usize| t.narrow(1, i * hidden, hidden);
        match kind {
            RnnKind::Vanilla => Ok((gate.spike(&x.add(u)?)?, None)),
            RnnKind::Gru => {
                let rz = gate.spike(&x.narrow(1, 0, 2 * hidden)?.add(&u.narrow(
                    1,
                    0,
                    2 * hidden,
                )?)?)?;
                let r = part(&rz, 0)?;
                let z = part(&rz, 1)?;
                let n = candidate.spike(&part(x, 2)?.add(&r.mul(&part(u, 2)?)?)?)?;
                Ok((z.neg()?.add_scalar(1.)?.mul(&n)?.add(&z.mul(h)?)?, None))
            }
            RnnKind::Lstm => {
                let a = x.add(u)?;
                let (i, f, g, o) = if gate == candidate {
                    let v = gate.spike(&a)?;
                    (part(&v, 0)?, part(&v, 1)?, part(&v, 2)?, part(&v, 3)?)
                } else {
                    (
                        gate.spike(&part(&a, 0)?)?,
                        gate.spike(&part(&a, 1)?)?,
                        candidate.spike(&part(&a, 2)?)?,
                        gate.spike(&part(&a, 3)?)?,
                    )
                };
                let raw = c.ok_or_else(invalid)?.mul(&f)?.add(&i.mul(&g)?)?;
                // Straight-through saturation of the binary cell memory.
                let mut values = raw.data();
                for value in &mut values {
                    if !value.is_finite() {
                        return Err(invalid());
                    }
                    *value = value.min(1.);
                }
                let next = Tensor::operation_with_graph(
                    values,
                    raw.shape(),
                    vec![raw],
                    |g| Ok(vec![g.to_vec()]),
                    |g| Ok(vec![g.clone()]),
                )?;
                Ok((next.mul(&o)?, Some(next)))
            }
        }
    }

    fn scan(
        &self,
        x: &Tensor,
        initial: Option<&RnnState>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, RnnState)> {
        let shape = x.shape();
        if shape.len() != 3
            || shape.contains(&0)
            || shape[2] != self.input
            || !x.dtype().is_floating()
        {
            return Err(invalid());
        }
        let (t, b) = (shape[0], shape[1]);
        let needs_cell = self.kind == RnnKind::Lstm;
        if let Some(s) = initial
            && (s.cell.is_some() != needs_cell
                || std::iter::once(&s.hidden).chain(s.cell.iter()).any(|v| {
                    v.shape() != [self.blocks.len(), b, self.hidden]
                        || v.data().iter().any(|z| !z.is_finite())
                }))
        {
            return Err(invalid());
        }
        let dirs = 1 + usize::from(self.config.bidirectional);
        let mut layer_input = x.clone();
        let mut hidden = Vec::new();
        let mut cells = Vec::new();
        for (level, blocks) in self.blocks.chunks_exact(dirs).enumerate() {
            let mut directions = Vec::new();
            for (direction, p) in blocks.iter().enumerate() {
                let id = level * dirs + direction;
                let project = |linear: &Linear, z: &Tensor, key: &str| match state {
                    None => linear.forward(z),
                    Some(s) => linear.forward_with_state(z, &s.child(&id.to_string()).child(key)),
                };
                // One projection per sequence. The recurrent projection depends on h[t-1].
                let input = project(&p.input, &layer_input, "linear_ih")?;
                let start = |v: Option<&Tensor>| -> Result<Tensor> {
                    match v {
                        Some(v) if v.dtype() == input.dtype() => v.select(0, id as isize),
                        None if initial.is_none() => {
                            Tensor::full(&[b, self.hidden], 0., input.dtype())
                        }
                        _ => Err(invalid()),
                    }
                };
                let mut h = start(initial.map(|s| &s.hidden))?;
                let mut c = if needs_cell {
                    Some(start(initial.and_then(|s| s.cell.as_ref()))?)
                } else {
                    None
                };
                let mut output = Vec::with_capacity(t);
                for j in 0..t {
                    let time = if direction == 0 { j } else { t - 1 - j };
                    let current = input.select(0, time as isize)?;
                    let u = project(&p.hidden, &h, "linear_hh")?;
                    (h, c) = gates::step(self, &current, &u, &h, c.as_ref())?;
                    output.push(h.clone());
                }
                if direction != 0 {
                    output.reverse();
                }
                hidden.push(h);
                if let Some(v) = c {
                    cells.push(v);
                }
                directions.push(Tensor::stack(&output, 0)?);
            }
            layer_input = if dirs == 1 {
                directions.remove(0)
            } else {
                Tensor::concat(&directions, 2)?
            };
        }
        Ok((
            layer_input,
            RnnState {
                hidden: Tensor::stack(&hidden, 0)?,
                cell: if needs_cell {
                    Some(Tensor::stack(&cells, 0)?)
                } else {
                    None
                },
            },
        ))
    }

    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&RnnState>,
    ) -> Result<(Tensor, RnnState)> {
        self.scan(x, initial, None)
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&RnnState>,
    ) -> Result<(Tensor, RnnState)> {
        self.feedback_step(x, initial, None)
    }
    fn require_causal(&self) -> Result<()> {
        if self.config.bidirectional {
            return Err(Error::InvalidArgument("bidirectional recurrence requires a complete sequence via multi_step_with_state or forward".into()));
        }
        Ok(())
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.require_causal()?;
        let (y, s) = self.multi_step_with_state(x, self.state().as_ref())?;
        self.memory.replace(Some(s));
        Ok(y)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(&x.unsqueeze(0)?)?.squeeze(Some(0))
    }
}
impl SpikingCell for SpikingRnn {
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn stream_sequence(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(x)
    }
    fn supports_single_step(&self) -> bool {
        !self.config.bidirectional
    }
    fn forward_sequence(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.scan(x, None, state).map(|p| p.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_parameters()
    }
}
impl FeedbackCell for SpikingRnn {
    type State = RnnState;
    fn feedback_step(
        &self,
        x: &Tensor,
        initial: Option<&Self::State>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, RnnState)> {
        self.require_causal()?;
        let (y, s) = self.scan(&x.unsqueeze(0)?, initial, state)?;
        Ok((y.squeeze(Some(0))?, s))
    }
    fn detach_memory(state: &Self::State) -> Self::State {
        state.detach()
    }
}
impl Module for SpikingRnn {
    fn supports_step_mode(&self, mode: crate::nn::StepMode) -> bool {
        mode != crate::nn::StepMode::Single || !self.config.bidirectional
    }
    sequence_module!(0);

    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|p| p.1).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::new();
        for (i, p) in self.blocks.iter().enumerate() {
            for (prefix, linear) in [("linear_ih", &p.input), ("linear_hh", &p.hidden)] {
                params.extend(
                    linear
                        .named_parameters()
                        .into_iter()
                        .map(|(key, t)| (format!("{i}.{prefix}.{key}"), t)),
                );
            }
        }
        params
    }
}

impl crate::nn::TemporalMemory for SpikingRnn {
    stream_memory!(memory, "state");
}

impl SpikingRnn {
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        Ok(self.scan(x, None, state)?.0)
    }
}
