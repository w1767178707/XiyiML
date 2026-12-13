//! Extensible charge rules and stateful CPU neuron families.
use super::{Neuron, NeuronConfig, Reset, functional, interaction::Decode};
use crate::{
    DType, Error, Result, Tensor,
    func::FunctionalState,
    nn::{Module, StepMode, TemporalMemory},
};
use std::{cell::RefCell, fmt::Debug};
mod memory;
mod specialized;
pub use super::functional::{
    Memories, MemorySlot, MemoryValue, extract_memories, load_memories, memories, named_memories,
    to_functional_forward, with_memories,
};
pub use memory::MemoryModule;
pub use specialized::{MpbnBaseNode, PopulationNode};

fn invalid() -> Error {
    Error::InvalidArgument("invalid neuron state, threshold, dynamics or layout".into())
}
fn validate(t: &Tensor, shape: &[usize], dtype: DType) -> Result<()> {
    if t.dtype() != dtype || t.shape() != shape || t.data().iter().any(|v| !v.is_finite()) {
        return Err(invalid());
    }
    Ok(())
}

/// A charge rule returns the membrane potential before thresholding. In adaptive
/// cells, recovery is the previous adaptation variable. Parameters are scoped to `charge`.
pub trait Charge: Debug {
    fn charge(
        &self,
        x: &Tensor,
        v: &Tensor,
        recovery: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor>;
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![]
    }
    fn fire(&self, h: &Tensor, threshold: &Tensor, config: NeuronConfig) -> Result<Tensor> {
        config.surrogate.spike(&h.sub(threshold)?)
    }
    fn reset_voltage(
        &self,
        h: &Tensor,
        spike: &Tensor,
        threshold: &Tensor,
        config: NeuronConfig,
    ) -> Result<Tensor> {
        let gate = if config.detach_reset {
            spike.detach()
        } else {
            spike.clone()
        };
        match config.reset {
            Reset::Soft => h.sub(&gate.mul(threshold)?),
            Reset::Hard(r) => gate.neg()?.add_scalar(1.)?.mul(h)?.add(&gate.scale(r)?),
        }
    }
    fn adapt(&self, h: &Tensor, spike: &Tensor, w: &Tensor, c: AdaptiveConfig) -> Result<Tensor> {
        let drift = h
            .add_scalar(-c.v_rest)?
            .scale(c.a)?
            .sub(w)?
            .scale(1. / c.tau_w)?;
        w.add(&drift)?.add(&spike.scale(c.b)?)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Integrate;
impl Charge for Integrate {
    fn charge(
        &self,
        x: &Tensor,
        v: &Tensor,
        w: Option<&Tensor>,
        _: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        let h = v.add(x)?;
        if let Some(w) = w { h.sub(w) } else { Ok(h) }
    }
}

#[derive(Debug)]
pub struct LeakyCharge {
    pub logit: Tensor,
    pub decay_input: bool,
    pub rest: f64,
}
impl LeakyCharge {
    pub fn new(tau: f64, decay_input: bool, rest: f64, dtype: DType) -> Result<Self> {
        super::validate_tau(tau)?;
        if !dtype.is_floating() || !rest.is_finite() || !dtype.can_represent_finite(rest) {
            return Err(invalid());
        }
        let logit = Tensor::full(&[], -(tau - 1.).ln(), dtype)?;
        logit.set_requires_grad(true)?;
        Ok(Self {
            logit,
            decay_input,
            rest,
        })
    }
}
impl Charge for LeakyCharge {
    fn charge(
        &self,
        x: &Tensor,
        v: &Tensor,
        w: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        let logit = if let Some(s) = state {
            s.get("logit")?
        } else {
            &self.logit
        };
        validate(logit, &[], v.dtype())?;
        let rate = logit.sigmoid()?;
        let leak = v.add_scalar(-self.rest)?;
        let drive = if let Some(w) = w {
            x.sub(w)?
        } else {
            x.clone()
        };
        if self.decay_input {
            v.add(&drive.sub(&leak)?.mul(&rate)?)
        } else {
            v.sub(&leak.mul(&rate)?)?.add(&drive)
        }
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("logit".into(), self.logit.clone())]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveConfig {
    pub v_rest: f64,
    pub w_rest: f64,
    pub tau_w: f64,
    pub a: f64,
    pub b: f64,
}
impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            v_rest: 0.,
            w_rest: 0.,
            tau_w: 2.,
            a: 0.,
            b: 0.,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NodeState {
    pub voltage: Tensor,
    pub recovery: Option<Tensor>,
}
impl NodeState {
    pub fn detached(&self) -> Self {
        Self {
            voltage: self.voltage.detach(),
            recovery: self.recovery.as_ref().map(Tensor::detach),
        }
    }
}

#[derive(Debug)]
pub struct NodeOutput {
    pub output: Tensor,
    pub state: NodeState,
    pub voltage_sequence: Option<Tensor>,
    pub recovery_sequence: Option<Tensor>,
}

#[derive(Debug, Default, Clone)]
struct Memory {
    state: Option<NodeState>,
    trace: Vec<Tensor>,
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    Standard,
    Simple,
    Adaptive(AdaptiveConfig),
    Analog(Decode),
}

#[derive(Debug)]
pub struct BaseNode<C> {
    pub charge: C,
    kind: Kind,
    config: NeuronConfig,
    threshold: Option<Tensor>,
    memory: RefCell<Memory>,
    trace: bool,
    mode: StepMode,
    training: bool,
}

pub(super) fn charge_values<C: Charge>(charge: &C, buffers: bool) -> Vec<(String, Tensor)> {
    let values = if buffers {
        charge.named_buffers()
    } else {
        charge.named_parameters()
    };
    values
        .into_iter()
        .map(|(k, v)| (format!("charge.{k}"), v))
        .collect()
}

pub(super) fn layout(x: &Tensor, mode: StepMode) -> Result<Tensor> {
    if x.numel() == 0 || !x.dtype().is_floating() {
        return Err(invalid());
    }
    match mode {
        StepMode::Single => x.unsqueeze(0),
        StepMode::TimeMajor => Ok(x.clone()),
        StepMode::BatchFirst => x.transpose(0, 1),
        StepMode::TimeLast => x.movedim(&[-1], &[0]),
    }
}
pub(super) fn restore(y: Tensor, mode: StepMode) -> Result<Tensor> {
    match mode {
        StepMode::Single => y.squeeze(Some(0)),
        StepMode::TimeMajor => Ok(y),
        StepMode::BatchFirst => y.transpose(0, 1),
        StepMode::TimeLast => y.movedim(&[0], &[-1]),
    }
}
impl<C: Charge> BaseNode<C> {
    pub fn new(charge: C, config: NeuronConfig) -> Result<Self> {
        Neuron::integrate_and_fire(config)?;
        Ok(Self {
            charge,
            kind: Kind::Standard,
            config,
            threshold: None,
            memory: RefCell::default(),
            trace: false,
            mode: StepMode::BatchFirst,
            training: true,
        })
    }
    /// Simple nodes start at zero even with a nonzero hard reset.
    pub fn simple(charge: C, config: NeuronConfig) -> Result<Self> {
        let mut node = Self::new(charge, config)?;
        node.kind = Kind::Simple;
        Ok(node)
    }
    pub fn adaptive(charge: C, config: NeuronConfig, adaptation: AdaptiveConfig) -> Result<Self> {
        let c = adaptation;
        if ![c.a, c.b, c.v_rest, c.w_rest, c.tau_w, 1. / c.tau_w]
            .iter()
            .all(|v| v.is_finite())
            || c.tau_w <= 0.
        {
            return Err(invalid());
        }
        let mut node = Self::new(charge, config)?;
        node.kind = Kind::Adaptive(c);
        Ok(node)
    }
    pub fn non_spiking(charge: C, decode: Decode) -> Result<Self> {
        let mut node = Self::new(charge, NeuronConfig::default())?;
        node.kind = Kind::Analog(decode);
        Ok(node)
    }
    pub fn reset(&self) {
        self.memory.replace(Memory::default());
    }
    pub fn detach_state(&self) {
        let mut mem = self.memory.borrow_mut();
        mem.state = mem.state.as_ref().map(NodeState::detached);
        for t in &mut mem.trace {
            *t = t.detach();
        }
    }
    pub fn state(&self) -> Option<NodeState> {
        self.memory.borrow().state.clone()
    }
    pub fn store_v_seq(&mut self, store: bool) {
        self.trace = store;
        self.memory.borrow_mut().trace.clear();
    }
    pub fn v_seq(&self) -> Result<Option<Tensor>> {
        let mem = self.memory.borrow();
        match &mem.trace[..] {
            [] => Ok(None),
            [t] => Ok(Some(t.clone())),
            history => Tensor::concat(history, 0).map(Some),
        }
    }
    pub fn clear_threshold(&mut self) {
        self.threshold = None;
    }
    fn adaptation(&self) -> Option<AdaptiveConfig> {
        if let Kind::Adaptive(c) = self.kind {
            Some(c)
        } else {
            None
        }
    }
    fn materialize(
        &self,
        initial: Option<&NodeState>,
        shape: &[usize],
        dtype: DType,
    ) -> Result<NodeState> {
        let adapt = self.adaptation();
        if let Some(s) = initial {
            if s.recovery.is_some() != adapt.is_some() {
                return Err(invalid());
            }
            let cast = |t: &Tensor| -> Result<Tensor> {
                if !t.dtype().is_floating() {
                    return Err(invalid());
                }
                let y = t.to_dtype(dtype)?;
                validate(&y, shape, dtype)?;
                Ok(y)
            };
            return Ok(NodeState {
                voltage: cast(&s.voltage)?,
                recovery: s.recovery.as_ref().map(cast).transpose()?,
            });
        }
        let rest = if matches!(self.kind, Kind::Simple | Kind::Analog(_)) {
            0.
        } else {
            self.config.reset.resting()
        };
        if !dtype.can_represent_finite(rest)
            || adapt.is_some_and(|a| !dtype.can_represent_finite(a.w_rest))
        {
            return Err(invalid());
        }
        Ok(NodeState {
            voltage: Tensor::full(shape, rest, dtype)?,
            recovery: adapt
                .map(|c| Tensor::full(shape, c.w_rest, dtype))
                .transpose()?,
        })
    }
    fn run(
        &self,
        x: &Tensor,
        initial: Option<&NodeState>,
        params: Option<&FunctionalState<'_>>,
    ) -> Result<NodeOutput> {
        let dims = x.shape();
        if dims.is_empty() || x.numel() == 0 || !x.dtype().is_floating() {
            return Err(invalid());
        }
        let dtype = x.dtype();
        let config = self.config.for_dtype(dtype);
        let shape = &dims[1..];
        let mut state = self.materialize(initial, shape, dtype)?;
        let mut vs = Vec::new();
        let mut ws = Vec::new();
        let threshold = match &self.threshold {
            Some(t) if self.training || t.ndim() == 0 => t.to_dtype(dtype)?,
            _ => Tensor::full(&[], config.threshold, dtype)?,
        };
        if !threshold.data().iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        let charge = params.map(|s| s.child("charge"));
        let y = functional::multi_step_forward(x, |frame| {
            let h = self.charge.charge(
                frame,
                &state.voltage,
                state.recovery.as_ref(),
                charge.as_ref(),
            )?;
            validate(&h, shape, dtype)?;
            let output = if matches!(self.kind, Kind::Analog(_)) {
                state.voltage = h.clone();
                h
            } else {
                let spike = self.charge.fire(&h, &threshold, config)?;
                validate(&spike, shape, dtype)?;
                if let Some(c) = self.adaptation() {
                    let w = self.charge.adapt(
                        &h,
                        &spike,
                        state.recovery.as_ref().ok_or_else(invalid)?,
                        c,
                    )?;
                    validate(&w, shape, dtype)?;
                    if self.trace {
                        ws.push(w.clone());
                    }
                    state.recovery = Some(w);
                }
                state.voltage = self.charge.reset_voltage(&h, &spike, &threshold, config)?;
                validate(&state.voltage, shape, dtype)?;
                spike
            };
            if self.trace {
                vs.push(state.voltage.clone());
            }
            Ok(output)
        })?;
        let output = if let Kind::Analog(decode) = self.kind {
            super::interaction::decode(y, decode)?
        } else {
            y
        };
        Ok(NodeOutput {
            output,
            state,
            voltage_sequence: self.trace.then(|| Tensor::stack(&vs, 0)).transpose()?,
            recovery_sequence: (!ws.is_empty())
                .then(|| Tensor::stack(&ws, 0))
                .transpose()?,
        })
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        state: Option<&NodeState>,
    ) -> Result<NodeOutput> {
        self.run(x, state, None)
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        state: Option<&NodeState>,
    ) -> Result<NodeOutput> {
        let mut result = self.run(&x.unsqueeze(0)?, state, None)?;
        if self.sequence() {
            result.output = result.output.squeeze(Some(0))?;
        }
        Ok(result)
    }
    fn stream(&self, x: &Tensor, single: bool) -> Result<Tensor> {
        let initial = self.state();
        let out = if single {
            self.single_step_with_state(x, initial.as_ref())?
        } else {
            self.multi_step_with_state(x, initial.as_ref())?
        };
        let mut mem = self.memory.borrow_mut();
        if !single
            || mem
                .state
                .as_ref()
                .is_some_and(|prev| prev.voltage.dtype() != x.dtype())
        {
            mem.trace.clear();
        }
        if let Some(trace) = out.voltage_sequence {
            mem.trace.push(trace);
        }
        mem.state = Some(out.state);
        Ok(out.output)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.stream(x, true)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.stream(x, false)
    }
    fn sequence(&self) -> bool {
        matches!(self.kind, Kind::Analog(Decode::Sequence)) || !matches!(self.kind, Kind::Analog(_))
    }
    fn fresh(&self, x: &Tensor, s: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let y = self.run(&layout(x, self.mode)?, None, s)?.output;
        if self.sequence() {
            restore(y, self.mode)
        } else {
            Ok(y)
        }
    }
}

impl<C: Charge> functional::ThresholdTarget for BaseNode<C> {
    fn set_threshold(&mut self, value: Tensor) -> Result<()> {
        if matches!(self.kind, Kind::Analog(_))
            || !value.dtype().is_floating()
            || value.numel() == 0
            || value.data().iter().any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        self.threshold = Some(value);
        Ok(())
    }
}
impl<C: Charge> TemporalMemory for BaseNode<C> {
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        let memory = self.memory.borrow();
        let mut slots = vec![crate::nn::MemorySlot::new(
            "state",
            memory.state.clone(),
            |v| self.memory.borrow_mut().state = v,
        )];
        if self.trace {
            slots.push(crate::nn::MemorySlot::new(
                "v_seq",
                memory.trace.clone(),
                |v| self.memory.borrow_mut().trace = v,
            ));
        }
        Ok(slots)
    }
    fn reset_memory(&self) {
        self.reset();
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach_state();
        Ok(())
    }
}
impl<C: Charge> Module for BaseNode<C> {
    fn forward_frames_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        Ok(self.run(x, None, Some(s))?.output)
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.mode == StepMode::Single {
            return self.single_step(x);
        }
        self.fresh(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.fresh(x, Some(s))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|t| t.1).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        charge_values(&self.charge, false)
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        charge_values(&self.charge, true)
    }
    fn temporal_memory(&self) -> Option<&dyn TemporalMemory> {
        Some(self)
    }
    fn step_mode(&self) -> Option<StepMode> {
        Some(self.mode)
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        if self.mode != mode {
            self.reset();
        }
        self.mode = mode;
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
