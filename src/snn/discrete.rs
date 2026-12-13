use super::{
    Neuron, NeuronConfig, Reset, SpikingCell, Surrogate, charge::Charge,
    functional::multi_level_spike_count, layer::FeedbackCell,
};
use crate::{Error, Result, Tensor, func::FunctionalState};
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
}

/// Time-major discrete transitions. State slot 0 always holds membrane voltage.
#[derive(Debug)]
pub struct DiscreteNeuron<const N: usize> {
    base: Neuron,
    rule: Dynamics,
    state: RefCell<Option<[Tensor; N]>>,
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
    })
}

impl Neuron {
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
            || threshold.dtype() != offset.dtype()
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
    cfg: NeuronConfig,
    threshold: Tensor,
    offset: Option<Tensor>,
}
impl<const N: usize> DiscreteNeuron<N> {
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
    pub fn reset(&self) {
        self.state.replace(None);
    }
    pub fn detach_state(&self) {
        let old = self.state();
        self.state.replace(old.map(|s| Self::detach_memory(&s)));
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
                s[1] = Tensor::full(frame, 0., dtype)?;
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
                if v.shape() != t.shape() || v.dtype() != dtype || !finite(v) {
                    return Err(invalid());
                }
                if v.numel() == 1 {
                    return v.reshape(&[]);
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
        Ok((
            Transition {
                charge: self.base.charge(dtype, None)?,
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
                let sp = cfg.surrogate.spike(&voltage.sub(&th)?)?;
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
        trace: bool,
    ) -> Result<(Tensor, [Tensor; N])> {
        let (op, mut s) = self.prepare(x, initial, params)?;
        let mut ys = Vec::with_capacity(x.shape()[0]);
        let mut traces: [Vec<Tensor>; N] = std::array::from_fn(|_| Vec::new());
        for t in 0..x.shape()[0] {
            let (y, next) = self.advance(&x.select(0, t as isize)?, &s, &op)?;
            ys.push(y);
            s = next;
            if trace {
                for (v, z) in traces.iter_mut().zip(&s) {
                    v.push(z.clone())
                }
            }
        }
        if trace {
            for (z, v) in s.iter_mut().zip(traces) {
                *z = Tensor::stack(&v, 0)?;
            }
        }
        Ok((Tensor::stack(&ys, 0)?, s))
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.scan(x, initial, None, false)
    }
    pub fn multi_step_trace(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.scan(x, initial, None, true)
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
        self.state.replace(Some(s));
        Ok(y)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, s) = self.multi_step_with_state(x, self.state().as_ref())?;
        self.state.replace(Some(s));
        Ok(y)
    }
}
impl<const N: usize> SpikingCell for DiscreteNeuron<N> {
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn forward_sequence(&self, x: &Tensor, params: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.scan(x, None, params, false).map(|p| p.0)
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
    stream_memory!(state, "state");
}
