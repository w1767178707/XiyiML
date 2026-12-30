use super::{
    Neuron, NeuronConfig, QifConfig, Reset, SpikingCell, Surrogate,
    charge::{Charge, Factor},
    flex::{Expression, FlexSn, PortableFlex},
    functional::multi_level_spike_count,
    layer::FeedbackCell,
};
use crate::{DType, Error, Result, Tensor, func::FunctionalState};
use std::cell::RefCell;

#[derive(Debug)]
enum Dynamics {
    Ternary,
    Integer(usize, Option<(f64, f64)>),
    Half,
    Analog,
    Aware {
        threshold: Tensor,
        offset: Tensor,
        axis: isize,
    },
    Cuba(f64, f64),
    Resonate(f64, f64, f64),
    Complementary(f64),
    Adaptive(f64, f64),
    Izhikevich {
        qif: QifConfig,
        tau_w: f64,
        w_rest: f64,
        a: f64,
        b: f64,
    },
}

/// Time-major discrete transitions. State slot 0 always holds membrane voltage.
#[derive(Debug)]
pub struct DiscreteNeuron<const N: usize> {
    base: Neuron,
    rule: Dynamics,
    state: RefCell<Option<[Tensor; N]>>,
    training: bool,
}

fn invalid() -> Error {
    Error::InvalidArgument("invalid discrete neuron coefficients, input or state".into())
}
fn finite(x: &Tensor) -> bool {
    x.data().iter().all(|v| v.is_finite())
}
fn make<const N: usize>(base: Neuron, rule: Dynamics) -> Result<DiscreteNeuron<N>> {
    if base.config.threshold <= 0. {
        return Err(invalid());
    }
    Ok(DiscreteNeuron {
        base,
        rule,
        state: RefCell::default(),
        training: true,
    })
}

impl Neuron {
    /// Adaptive QIF with the defaults of SpikingJelly 2.1's IzhikevichNode.
    /// This is the normalized, discrete model with state [voltage, recovery].
    pub fn izhikevich_node() -> Result<DiscreteNeuron<2>> {
        Self::adaptive_qif(
            QifConfig {
                v_rest: -0.1,
                neuron: NeuronConfig::default(),
                ..QifConfig::default()
            },
            2.,
            0.,
            0.,
            0.,
        )
    }

    /// Update recovery from the charged voltage before resetting it. The
    /// recovery increment b*spike stays differentiable even with detach_reset.
    pub fn adaptive_qif(
        qif: QifConfig,
        tau_w: f64,
        w_rest: f64,
        a: f64,
        b: f64,
    ) -> Result<DiscreteNeuron<2>> {
        super::validate_tau(qif.tau)?;
        if tau_w <= 0.
            || qif.a0 <= 0.
            || ![qif.v_rest, qif.v_c, qif.a0, tau_w, w_rest, a, b]
                .iter()
                .all(|x| x.is_finite())
        {
            return Err(invalid());
        }
        make(
            Self::integrate_and_fire(qif.neuron)?,
            Dynamics::Izhikevich {
                qif,
                tau_w,
                w_rest,
                a,
                b,
            },
        )
    }

    pub fn ternary_if(config: NeuronConfig) -> Result<DiscreteNeuron<1>> {
        make(Self::integrate_and_fire(config)?, Dynamics::Ternary)
    }
    pub fn ternary_lif(
        tau: f64,
        decay_input: bool,
        config: NeuronConfig,
    ) -> Result<DiscreteNeuron<1>> {
        make(Self::lif(tau, decay_input, config)?, Dynamics::Ternary)
    }
    pub fn half_threshold_if(
        threshold: f64,
        surrogate: Surrogate,
        detach_reset: bool,
    ) -> Result<DiscreteNeuron<1>> {
        make(
            Self::integrate_and_fire(NeuronConfig {
                threshold,
                surrogate,
                reset: Reset::Soft,
                detach_reset,
            })?,
            Dynamics::Half,
        )
    }
    /// Multi-bit LIF. The optional gradient window is in units of the threshold.
    pub fn ilif(
        tau: f64,
        threshold: f64,
        maximum: usize,
        window: Option<(f64, f64)>,
        detach_reset: bool,
    ) -> Result<DiscreteNeuron<1>> {
        if maximum == 0
            || maximum as u64 > 1u64 << 53
            || window.is_some_and(|(l, h)| !l.is_finite() || !h.is_finite() || l > h)
        {
            return Err(invalid());
        }
        make(
            Self::lif(
                tau,
                false,
                NeuronConfig {
                    threshold,
                    reset: Reset::Soft,
                    detach_reset,
                    ..Default::default()
                },
            )?,
            Dynamics::Integer(maximum, window),
        )
    }
    pub fn non_spiking_if() -> Result<DiscreteNeuron<1>> {
        make(
            Self::integrate_and_fire(Default::default())?,
            Dynamics::Analog,
        )
    }
    pub fn non_spiking_lif(tau: f64) -> Result<DiscreteNeuron<1>> {
        make(Self::lif(tau, true, Default::default())?, Dynamics::Analog)
    }
    /// The channel axis is relative to a single frame. Threshold and offset can be parameters.
    pub fn activation_aware_if(
        threshold: Tensor,
        offset: Tensor,
        axis: isize,
        reset: Reset,
        surrogate: Surrogate,
        detach_reset: bool,
    ) -> Result<DiscreteNeuron<1>> {
        if !threshold.dtype().is_floating()
            || !offset.dtype().is_floating()
            || [&threshold, &offset]
                .iter()
                .any(|t| t.ndim() > 1 || t.numel() == 0 || !finite(t))
            || threshold.data().iter().any(|v| *v <= 0.)
        {
            return Err(invalid());
        }
        make(
            Self::integrate_and_fire(NeuronConfig {
                reset,
                surrogate,
                detach_reset,
                ..Default::default()
            })?,
            Dynamics::Aware {
                threshold,
                offset,
                axis,
            },
        )
    }
    /// Current-based synapse. State order [voltage, current].
    pub fn cuba_lif(
        current_decay: f64,
        voltage_decay: f64,
        config: NeuronConfig,
    ) -> Result<DiscreteNeuron<2>> {
        if ![current_decay, voltage_decay]
            .iter()
            .all(|d| (0.0..=1.0).contains(d))
        {
            return Err(invalid());
        }
        make(
            Self::integrate_and_fire(config)?,
            Dynamics::Cuba(current_decay, voltage_decay),
        )
    }
    /// Exact damped rotation followed by an impulse on the real component. State `[v,u]`.
    pub fn raf(b: f64, omega: f64, dt: f64, config: NeuronConfig) -> Result<DiscreteNeuron<2>> {
        if !b.is_finite() || b >= 0. || omega <= 0. || dt <= 0. || !(omega * dt).is_finite() {
            return Err(invalid());
        }
        let (s, c) = (omega * dt).sin_cos();
        make(
            Self::integrate_and_fire(config)?,
            Dynamics::Resonate((b * dt).exp(), s, c),
        )
    }
    pub fn clif(tau: f64, threshold: f64, surrogate: Surrogate) -> Result<DiscreteNeuron<2>> {
        super::validate_tau(tau)?;
        make(
            Self::integrate_and_fire(NeuronConfig {
                threshold,
                surrogate,
                reset: Reset::Soft,
                detach_reset: false,
            })?,
            Dynamics::Complementary(tau),
        )
    }
    /// Adaptive LIF. The adaptation trace raises the next threshold by beta * trace.
    pub fn alif(
        tau: f64,
        decay_input: bool,
        trace_decay: f64,
        beta: f64,
        config: NeuronConfig,
    ) -> Result<DiscreteNeuron<2>> {
        if !(0.0..=1.0).contains(&trace_decay) || !beta.is_finite() || beta < 0. {
            return Err(invalid());
        }
        make(
            Self::lif(tau, decay_input, config)?,
            Dynamics::Adaptive(trace_decay, beta),
        )
    }
}

struct Transition {
    charge: Charge,
    divisors: Option<[Factor; 2]>,
    cfg: NeuronConfig,
    threshold: Tensor,
    offset: Option<Tensor>,
}

/// Explicit-state calls never write to the streaming trace.
#[derive(Clone, Copy)]
pub(super) enum TraceMode<'a> {
    Last,
    Sequence,
    Record(&'a RefCell<Vec<Tensor>>),
}

impl Neuron {
    pub(super) fn trace_mode(&self) -> TraceMode<'_> {
        self.trace
            .as_ref()
            .map_or(TraceMode::Last, TraceMode::Record)
    }

    pub(super) fn append_voltage(&self, voltage: &Tensor) -> Result<()> {
        if let Some(history) = &self.trace {
            history.borrow_mut().push(voltage.unsqueeze(0)?);
        }
        Ok(())
    }
}

impl<const N: usize> DiscreteNeuron<N> {
    pub fn train(&mut self) {
        self.training = true;
    }
    pub fn eval(&mut self) {
        self.training = false;
    }
    pub fn is_training(&self) -> bool {
        self.training
    }
    pub(super) fn cuba_config(&self) -> Option<(f64, f64, NeuronConfig)> {
        if let Dynamics::Cuba(c, v) = self.rule {
            Some((c, v, self.base.config))
        } else {
            None
        }
    }

    pub(super) fn emits_spikes(&self) -> bool {
        !matches!(self.rule, Dynamics::Analog)
    }
    pub fn state(&self) -> Option<[Tensor; N]> {
        self.state.borrow().clone()
    }
    pub fn voltage(&self) -> Option<Tensor> {
        self.state.borrow().as_ref().map(|s| s[0].clone())
    }
    pub fn store_v_seq(&mut self, enabled: bool) {
        self.base.store_v_seq(enabled);
    }
    pub fn v_seq(&self) -> Result<Option<Tensor>> {
        self.base.v_seq()
    }
    pub fn reset(&self) {
        self.state.replace(None);
        self.base.reset();
    }
    pub fn detach_state(&self) {
        let old = self.state();
        self.state.replace(old.map(|s| Self::detach_memory(&s)));
        self.base.detach_state();
    }
    pub fn parameters(&self) -> Vec<Tensor> {
        self.cell_parameters().into_iter().map(|(_, t)| t).collect()
    }
    fn prepare(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
        params: Option<&FunctionalState<'_>>,
    ) -> Result<(Transition, [Tensor; N])> {
        let shape = x.shape();
        if shape.is_empty() || shape.contains(&0) || !x.dtype().is_floating() || !finite(x) {
            return Err(invalid());
        }
        let dtype = x.dtype();
        let frame = &shape[1..];
        let cfg = self.base.config.for_dtype(dtype);
        if !cfg.threshold.is_finite() || cfg.threshold <= 0. || !cfg.reset.resting().is_finite() {
            return Err(invalid());
        }
        let state = if let Some(s) = initial {
            if s.iter()
                .any(|t| t.shape() != frame || t.dtype() != dtype || !finite(t))
            {
                return Err(invalid());
            }
            s.clone()
        } else {
            let rest = if matches!(self.rule, Dynamics::Half) {
                cfg.threshold * 0.5
            } else {
                cfg.reset.resting()
            };
            let v = Tensor::full(frame, rest, dtype)?;
            let mut s = std::array::from_fn(|_| v.clone());
            if N == 2 {
                let initial = match self.rule {
                    Dynamics::Izhikevich { w_rest, .. } => w_rest,
                    _ => 0.,
                };
                s[1] = Tensor::full(frame, initial, dtype)?;
                if !finite(&s[1]) {
                    return Err(invalid());
                }
            }
            s
        };
        let (threshold, offset) = if let Dynamics::Aware {
            threshold,
            offset,
            axis,
        } = &self.rule
        {
            let align = |key: &str, t: &Tensor| -> Result<Tensor> {
                let v = match params {
                    Some(p) => p.get(key)?,
                    None => t,
                };
                if v.shape() != t.shape() || !v.dtype().is_floating() {
                    return Err(invalid());
                }
                let v = v.to_dtype(dtype)?;
                if !finite(&v) {
                    return Err(invalid());
                }
                if v.ndim() == 0 {
                    return Ok(v);
                }
                let n = frame.len() as isize;
                if !(-n..n).contains(axis) {
                    return Err(invalid());
                }
                let dim = axis.rem_euclid(n) as usize;
                if frame[dim] != v.numel() {
                    return Err(invalid());
                }
                let mut dims = vec![1; frame.len()];
                dims[dim] = v.numel();
                v.reshape(&dims)
            };
            let th = align("threshold", threshold)?;
            if th.data().iter().any(|&z| z <= 0.) {
                return Err(invalid());
            }
            (th, Some(align("offset", offset)?))
        } else {
            (Tensor::full(&[], cfg.threshold, dtype)?, None)
        };
        let divisors = match self.rule {
            Dynamics::Izhikevich { qif, tau_w, .. } => {
                Some([divisor(qif.tau, dtype)?, divisor(tau_w, dtype)?])
            }
            _ => None,
        };
        Ok((
            Transition {
                charge: self.base.charge(dtype, None)?,
                divisors,
                cfg,
                threshold,
                offset,
            },
            state,
        ))
    }

    fn advance(
        &self,
        x: &Tensor,
        s: &[Tensor; N],
        p: &Transition,
    ) -> Result<(Tensor, [Tensor; N])> {
        let cfg = p.cfg;
        let v = &s[0];
        let mut next = s.clone();
        let mut th = p.threshold.clone();
        let h = match self.rule {
            Dynamics::Cuba(dc, dv) => {
                next[1] = s[1].scale(dc)?.add(x)?;
                v.scale(dv)?.add(&next[1])?
            }
            Dynamics::Resonate(a, sin, cos) => {
                next[1] = s[1].scale(cos)?.sub(&v.scale(sin)?)?.scale(a)?.add(x)?;
                s[1].scale(sin)?.add(&v.scale(cos)?)?.scale(a)?
            }
            Dynamics::Complementary(tau) => {
                let divisor = Tensor::full(&[], tau, x.dtype())?;
                if !finite(&divisor) {
                    return Err(invalid());
                }
                let h = v.sub(&v.div(&divisor)?)?.add(x)?;
                next[1] = s[1].mul(&h.div(&divisor)?.sigmoid()?)?;
                h
            }
            Dynamics::Izhikevich { qif, a, .. } => {
                let [tau, tau_w] = p.divisors.as_ref().ok_or_else(invalid)?;
                let drift = v
                    .add_scalar(-qif.v_rest)?
                    .scale(qif.a0)?
                    .mul(&v.add_scalar(-qif.v_c)?)?;
                let h = v.add(&tau.apply(&x.add(&drift)?.sub(&s[1])?)?)?;
                let dw = h.add_scalar(-qif.v_rest)?.scale(a)?.sub(&s[1])?;
                next[1] = s[1].add(&tau_w.apply(&dw)?)?;
                h
            }
            _ => p.charge.apply(x, v, cfg.reset.resting())?,
        };
        if let Dynamics::Adaptive(_, beta) = self.rule {
            th = th.add(&s[1].scale(beta)?)?;
        }
        let (spike, gate) = match self.rule {
            Dynamics::Ternary => {
                let pos = cfg.surrogate.spike(&h.sub(&th)?)?;
                let neg = cfg.surrogate.spike(&h.neg()?.sub(&th)?)?;
                let signed = pos.sub(&neg)?;
                let event = if cfg.reset == Reset::Soft {
                    signed.clone()
                } else {
                    pos.add(&neg)?
                };
                (signed, event)
            }
            Dynamics::Integer(max, window) => {
                let n = multi_level_spike_count(&h.div(&th)?, max, window)?;
                (n.clone(), n)
            }
            Dynamics::Analog => {
                if !finite(&h) {
                    return Err(invalid());
                }
                next[0] = h.clone();
                return Ok((h, next));
            }
            _ => {
                let voltage = if let Some(offset) = &p.offset {
                    h.add(offset)?
                } else {
                    h.clone()
                };
                let over = voltage.sub(&th)?;
                let sp = if !self.training && matches!(self.rule, Dynamics::Complementary(_)) {
                    crate::no_grad(|| cfg.surrogate.spike(&over))?
                } else {
                    cfg.surrogate.spike(&over)?
                };
                (sp.clone(), sp)
            }
        };
        let gate = if cfg.detach_reset {
            gate.detach()
        } else {
            gate
        };
        match self.rule {
            Dynamics::Complementary(_) => {
                next[1] = next[1].add(&spike)?;
                th = th.add(&next[1].sigmoid()?)?;
            }
            Dynamics::Adaptive(decay, _) => next[1] = s[1].scale(decay)?.add(&spike)?,
            Dynamics::Izhikevich { b, .. } => next[1] = next[1].add(&spike.scale(b)?)?,
            _ => {}
        }
        next[0] = match cfg.reset {
            Reset::Soft => h.sub(&gate.mul(&th)?)?,
            Reset::Hard(r) => h.mul(&gate.neg()?.add_scalar(1.)?)?.add(&gate.scale(r)?)?,
        };
        if next.iter().any(|a| !finite(a)) {
            return Err(invalid());
        }
        Ok((spike, next))
    }

    fn scan(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
        params: Option<&FunctionalState<'_>>,
        trace: TraceMode<'_>,
    ) -> Result<(Tensor, [Tensor; N])> {
        let (op, mut s) = self.prepare(x, initial, params)?;
        let steps = x.shape()[0];
        let mut ys = Vec::with_capacity(steps);
        let mut traces: [Vec<Tensor>; N] = std::array::from_fn(|_| Vec::new());
        for t in 0..steps {
            let (y, next) = self.advance(&x.select(0, t as isize)?, &s, &op)?;
            ys.push(y);
            s = next;
            match trace {
                TraceMode::Last => {}
                TraceMode::Record(_) => traces[0].push(s[0].clone()),
                TraceMode::Sequence => {
                    for (v, z) in traces.iter_mut().zip(&s) {
                        v.push(z.clone())
                    }
                }
            }
        }
        let output = Tensor::stack(&ys, 0)?;
        match trace {
            TraceMode::Last => {}
            TraceMode::Record(history) => {
                history.replace(vec![Tensor::stack(&traces[0], 0)?]);
            }
            TraceMode::Sequence => {
                for (z, v) in s.iter_mut().zip(traces) {
                    *z = Tensor::stack(&v, 0)?;
                }
            }
        }
        Ok((output, s))
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.scan(x, initial, None, TraceMode::Last)
    }
    pub fn multi_step_trace(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.scan(x, initial, None, TraceMode::Sequence)
    }
    /// Decode a fresh membrane trajectory without changing streaming state.
    /// For non-spiking IF/LIF this matches the corresponding SpikingJelly readout.
    pub fn multi_step_decode(
        &self,
        x: &Tensor,
        decode: super::interaction::Decode,
    ) -> Result<Tensor> {
        let voltage = if matches!(self.rule, Dynamics::Analog) {
            self.multi_step_with_state(x, None)?.0
        } else {
            let (_, trace) = self.multi_step_trace(x, None)?;
            trace[0].clone()
        };
        super::interaction::decode(voltage, decode)
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.feedback_step(x, initial, None)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, s) = self.single_step_with_state(x, self.state().as_ref())?;
        self.base.append_voltage(&s[0])?;
        self.state.replace(Some(s));
        Ok(y)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, s) = self.scan(x, self.state().as_ref(), None, self.base.trace_mode())?;
        self.state.replace(Some(s));
        Ok(y)
    }
}
impl<const N: usize> SpikingCell for DiscreteNeuron<N> {
    fn cell_training(&self) -> bool {
        self.training
    }
    fn set_cell_training(&mut self, training: bool) {
        self.training = training;
    }
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn stream_sequence(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(x)
    }
    fn forward_sequence(&self, x: &Tensor, params: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let mode = if params.is_none() {
            self.base.trace_mode()
        } else {
            TraceMode::Last
        };
        self.scan(x, None, params, mode).map(|p| p.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        if let Dynamics::Aware {
            threshold, offset, ..
        } = &self.rule
        {
            vec![
                ("threshold".into(), threshold.clone()),
                ("offset".into(), offset.clone()),
            ]
        } else {
            Vec::new()
        }
    }
}
impl<const N: usize> FeedbackCell for DiscreteNeuron<N> {
    type State = [Tensor; N];
    fn feedback_step(
        &self,
        x: &Tensor,
        initial: Option<&Self::State>,
        params: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Self::State)> {
        let (op, s) = self.prepare(&x.unsqueeze(0)?, initial, params)?;
        self.advance(x, &s, &op)
    }
    fn detach_memory(s: &Self::State) -> Self::State {
        s.each_ref().map(Tensor::detach)
    }
}

impl<const N: usize> crate::nn::TemporalMemory for DiscreteNeuron<N> {
    fn reset_memory(&self) {
        self.reset();
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach_state();
        Ok(())
    }
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        use crate::nn::MemorySlot;
        let mut slots = vec![MemorySlot::from_cell("state", &self.state)];
        if let Some(trace) = &self.base.trace {
            slots.push(MemorySlot::from_cell("v_seq", trace));
        }
        Ok(slots)
    }
}

fn divisor(value: f64, dtype: DType) -> Result<Factor> {
    let op = if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    if !op.can_represent_finite(value) || super::storage_scalar(value, op) <= 0. {
        return Err(invalid());
    }
    Ok(Factor::Divide(Tensor::full(&[], value, op)?))
}

// Lower only the local transition. The portable runtime handles time layouts,
// parameter bindings, saved states and reverse-mode differentiation.
impl Neuron {
    pub(super) fn pointwise_charge<'a>(
        &self,
        x: Expression<'a>,
        v: Expression<'a>,
    ) -> Expression<'a> {
        let rest = self.config.reset.resting();
        match *self.dynamics() {
            super::NeuronDynamics::Integrate => v + x,
            super::NeuronDynamics::Leaky { tau, decay_input } => {
                if decay_input {
                    v + (x - (v - rest)) / tau
                } else {
                    v - (v - rest) / tau + x
                }
            }
            _ => unreachable!("discrete and extended cells only use IF and LIF charge"),
        }
    }
}

impl NeuronConfig {
    pub(super) fn reset_gate(self, spike: Expression<'_>) -> Expression<'_> {
        if self.detach_reset {
            spike.detach()
        } else {
            spike
        }
    }
}

impl<const N: usize> DiscreteNeuron<N> {
    /// Backend description and optional channel axis relative to one frame.
    #[doc(hidden)]
    pub fn pointwise_cell(&self) -> Result<(PortableFlex, Option<isize>)> {
        self.pointwise_cell_for_mode(self.training)
    }

    /// A runtime-switchable backend can compile the training expression once
    /// and disable the CLIF spike derivative at evaluation time.
    pub fn eval_detaches_spike(&self) -> bool {
        matches!(self.rule, Dynamics::Complementary(_))
    }

    pub fn pointwise_cell_for_mode(&self, training: bool) -> Result<(PortableFlex, Option<isize>)> {
        let cfg = self.base.config;
        let rest = cfg.reset.resting();
        if let Dynamics::Aware {
            threshold,
            offset,
            axis,
        } = &self.rule
        {
            if threshold.data().iter().any(|v| *v <= 0. || !v.is_finite()) || !finite(offset) {
                return Err(invalid());
            }
            let cell = FlexSn::<1, 2>::record(
                [rest],
                [("threshold", threshold.clone()), ("offset", offset.clone())],
                [true, true],
                |[x], [v], [th, bias]| {
                    let h = v + x;
                    let spike = (h + bias - th).spike(cfg.surrogate);
                    let gate = cfg.reset_gate(spike);
                    let next = match cfg.reset {
                        Reset::Soft => h - gate * th,
                        Reset::Hard(r) => h * (-gate + 1.) + gate * r,
                    };
                    ([spike], [next])
                },
            )?;
            return Ok((cell, Some(*axis)));
        }

        let mut initial = [0.; N];
        if let Dynamics::Izhikevich { w_rest, .. } = self.rule {
            initial[1] = w_rest;
        }
        initial[0] = if matches!(self.rule, Dynamics::Half) {
            cfg.threshold * 0.5
        } else {
            rest
        };
        let cell = FlexSn::<N, 0>::portable(initial, [], |x, state, []| {
            let mut next = state;
            let v = state[0];
            let h = match self.rule {
                Dynamics::Cuba(dc, dv) => {
                    next[1] = state[1] * dc + x;
                    v * dv + next[1]
                }
                Dynamics::Resonate(a, sin, cos) => {
                    next[1] = (state[1] * cos - v * sin) * a + x;
                    (state[1] * sin + v * cos) * a
                }
                Dynamics::Complementary(tau) => {
                    let h = v - v / tau + x;
                    next[1] = state[1] * (h / tau).sigmoid();
                    h
                }
                Dynamics::Izhikevich { qif, tau_w, a, .. } => {
                    let drift = (v - qif.v_rest) * qif.a0 * (v - qif.v_c);
                    let h = v + (x + drift - state[1]) / qif.tau;
                    next[1] = state[1] + ((h - qif.v_rest) * a - state[1]) / tau_w;
                    h
                }
                _ => self.base.pointwise_charge(x, v),
            };
            let th = cfg.threshold;
            let mut dynamic_threshold = None;
            let (spike, event) = match self.rule {
                Dynamics::Analog => {
                    next[0] = h;
                    return (h, next);
                }
                Dynamics::Ternary => {
                    let pos = (h - th).spike(cfg.surrogate);
                    let neg = (-h - th).spike(cfg.surrogate);
                    let signed = pos - neg;
                    (
                        signed,
                        if cfg.reset == Reset::Soft {
                            signed
                        } else {
                            pos + neg
                        },
                    )
                }
                Dynamics::Integer(max, window) => {
                    let count = (h / th).multi_level(max, window);
                    (count, count)
                }
                Dynamics::Adaptive(decay, beta) => {
                    let threshold = state[1] * beta + th;
                    let spike = (h - threshold).spike(cfg.surrogate);
                    next[1] = state[1] * decay + spike;
                    dynamic_threshold = Some(threshold);
                    (spike, spike)
                }
                _ => {
                    let spike = (h - th).spike(cfg.surrogate);
                    let spike = if !training && self.eval_detaches_spike() {
                        spike.detach()
                    } else {
                        spike
                    };
                    match self.rule {
                        Dynamics::Complementary(_) => {
                            next[1] = next[1] + spike;
                            dynamic_threshold = Some(next[1].sigmoid() + th);
                        }
                        Dynamics::Izhikevich { b, .. } => next[1] = next[1] + spike * b,
                        _ => {}
                    }
                    (spike, spike)
                }
            };
            let gate = cfg.reset_gate(event);
            next[0] = match cfg.reset {
                Reset::Soft => {
                    h - match dynamic_threshold {
                        Some(value) => gate * value,
                        None => gate * th,
                    }
                }
                Reset::Hard(r) => h * (-gate + 1.) + gate * r,
            };
            (spike, next)
        })?;
        Ok((cell, None))
    }
}
