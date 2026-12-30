//! Spiking neurons, conductance dynamics and surrogate-gradient BPTT on CPU.
use crate::{DType, Error, Result, Tensor};
use std::cell::RefCell;

macro_rules! stream_memory {
    ($field:ident, $name:literal) => {
        fn reset_memory(&self) {
            self.reset();
        }
        fn detach_memory(&self) -> crate::Result<()> {
            self.detach_state();
            Ok(())
        }
        fn memory_slots(&self) -> crate::Result<Vec<crate::nn::MemorySlot<'_>>> {
            Ok(vec![crate::nn::MemorySlot::from_cell($name, &self.$field)])
        }
    };
}

macro_rules! sequence_module {
    ($axis:literal) => {
        fn temporal_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
            Some(self)
        }
        fn step_mode(&self) -> Option<crate::nn::StepMode> {
            Some(self.mode)
        }
        fn set_step_mode(&mut self, mode: crate::nn::StepMode) {
            if self.mode != mode {
                self.reset();
                self.mode = mode;
            }
        }
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            if self.mode == crate::nn::StepMode::Single {
                return self.single_step(x);
            }
            crate::snn::layer::with_time_axis(self.mode, $axis, x, |v| self.fresh(v, None))
        }
        fn forward_with_state(
            &self,
            x: &Tensor,
            s: &crate::func::FunctionalState<'_>,
        ) -> Result<Tensor> {
            crate::snn::layer::with_time_axis(self.mode, $axis, x, |v| self.fresh(v, Some(s)))
        }
        fn forward_frames_with_state(
            &self,
            x: &Tensor,
            s: &crate::func::FunctionalState<'_>,
        ) -> Result<Tensor> {
            crate::snn::layer::with_time_axis(crate::nn::StepMode::TimeMajor, $axis, x, |v| {
                self.fresh(v, Some(s))
            })
        }
    };
}

pub mod base;
mod bptt;
mod charge;
pub mod coding;
pub mod conversion;
pub mod difference;
mod discrete;
pub use discrete::DiscreteNeuron;
pub mod distributed;
mod dynamics;
pub mod encoding;
pub mod events;
pub mod exchange;
mod extended;
pub mod flex;
pub mod temporal;
pub mod timing;
pub mod visualizing;
pub use extended::{AnalogActivation, ExtendedLif};
pub mod functional;
mod hybrid;
pub mod interaction;
mod ionic;
pub mod layer;
pub mod memopt;
pub mod models;
pub mod monitor;
pub mod online;
mod pif;
pub mod plasticity;
pub mod precision;
pub mod quantize;
mod response;
pub mod rnn;
pub mod spike_ops;
pub mod stats;
pub use dynamics::{Model, Scalar, Solver, StatefulNeuron};
mod cable;
pub use cable::{
    HhCable, HhCableEditor, HhCableMap, HhCompartment, HhGatedTree, HhMembrane, HhModelEdit,
    HhMorphology, HhParameterTransfer, HhRefinement, HhRefinementReport, HhSolver, HhSynapse,
    HhTopology,
};
pub use hybrid::{AdExConfig, ConductanceConfig, IfbConfig, IzhikevichConfig};
pub use ionic::{
    HhConfig, HindmarshRoseConfig, MorrisLecarConfig, MorrisLecarFullConfig, WangBuzsakiConfig,
};
pub use pif::PifConfig;
pub use response::{Srm, SrmConfig, SrmState};
mod nonlinear;
pub mod normalization;
pub use nonlinear::{EifConfig, QifConfig};
mod custom;
#[cfg(test)]
mod inference_tests;
mod readout;
pub use custom::SurrogateNeuron;
mod trainable_hh;
use charge::{Charge, Factor};
pub use trainable_hh::{HhReadout, TrainableHh};
mod surrogate;
mod training;
pub use readout::{SpikingCell, SpikingLayer};
pub use surrogate::{
    Surrogate, SurrogateCheck, SurrogateFunction, SurrogateFunctionBase, check_manual_grad,
};
pub use training::TemporalCrossEntropy;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reset {
    /// Initialize to this voltage and return to it after each spike.
    Hard(f64),
    /// Initialize to zero and subtract the threshold after each spike.
    Soft,
}

impl Reset {
    fn resting(self) -> f64 {
        match self {
            Self::Hard(v) => v,
            Self::Soft => 0.,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeuronConfig {
    pub threshold: f64,
    pub reset: Reset,
    pub detach_reset: bool,
    pub surrogate: Surrogate,
}

impl NeuronConfig {
    fn for_dtype(mut self, dtype: DType) -> Self {
        self.threshold = storage_scalar(self.threshold, dtype);
        if let Reset::Hard(v) = self.reset {
            self.reset = Reset::Hard(storage_scalar(v, dtype));
        }
        self
    }
}

fn storage_scalar(value: f64, dtype: DType) -> f64 {
    match dtype {
        DType::F32 => f64::from(value as f32),
        DType::F16 | DType::BF16 => {
            let bfloat = dtype == DType::BF16;
            crate::dtype::half::decode(crate::dtype::half::encode(value, bfloat), bfloat)
        }
        _ => value,
    }
}

impl Default for NeuronConfig {
    fn default() -> Self {
        Self {
            threshold: 1.,
            reset: Reset::Hard(0.),
            detach_reset: false,
            surrogate: Surrogate::Sigmoid { alpha: 4. },
        }
    }
}

use NeuronDynamics as Dynamics;

#[derive(Debug, Clone)]
pub enum NeuronDynamics {
    Integrate,
    ParametricIf {
        w: Tensor,
    },
    Leaky {
        tau: f64,
        decay_input: bool,
    },
    Parametric {
        w: Tensor,
        decay_input: bool,
    },
    Quadratic {
        tau: f64,
        v_rest: f64,
        v_c: f64,
        a0: f64,
    },
    Exponential {
        tau: f64,
        v_rest: f64,
        theta_rh: f64,
        delta_t: f64,
    },
}

/// A streaming neuron. Explicit-state calls leave its streaming state untouched.
#[derive(Debug)]
pub struct Neuron {
    config: NeuronConfig,
    dynamics: Dynamics,
    voltage: RefCell<Option<Tensor>>,
    trace: Option<RefCell<Vec<Tensor>>>,
}

impl Neuron {
    pub fn config(&self) -> NeuronConfig {
        self.config
    }

    pub fn dynamics(&self) -> &NeuronDynamics {
        &self.dynamics
    }

    fn new(config: NeuronConfig, dynamics: Dynamics) -> Result<Self> {
        config.surrogate.validate()?;
        if !config.threshold.is_finite() || !config.reset.resting().is_finite() {
            return Err(Error::InvalidArgument(
                "neuron threshold and reset voltage must be finite".into(),
            ));
        }
        Ok(Self {
            config,
            dynamics,
            voltage: RefCell::default(),
            trace: None,
        })
    }

    pub fn integrate_and_fire(config: NeuronConfig) -> Result<Self> {
        Self::new(config, Dynamics::Integrate)
    }

    pub fn lif(tau: f64, decay_input: bool, config: NeuronConfig) -> Result<Self> {
        validate_tau(tau)?;
        Self::new(config, Dynamics::Leaky { tau, decay_input })
    }

    /// Nonleaky IF with a positive trainable input gain exp(w).
    pub fn parametric_if(gain: f64, config: NeuronConfig, dtype: DType) -> Result<Self> {
        if !dtype.is_floating()
            || !gain.is_finite()
            || gain <= 0.
            || !dtype.can_represent_finite(gain)
            || storage_scalar(gain, dtype) == 0.
        {
            return Err(Error::InvalidArgument(
                "IF gain must be positive and representable".into(),
            ));
        }
        let w = Tensor::full(&[], gain.ln(), dtype)?;
        let stored = storage_scalar(w.item()?.exp(), dtype);
        if !stored.is_finite() || stored == 0. {
            return Err(Error::InvalidArgument(
                "IF gain cannot be reconstructed from the stored log-gain".into(),
            ));
        }
        w.set_requires_grad(true)?;
        Self::new(config, Dynamics::ParametricIf { w })
    }

    /// Learnable inverse time constant expressed as sigmoid(w).
    pub fn parametric_lif(
        init_tau: f64,
        decay_input: bool,
        config: NeuronConfig,
        dtype: DType,
    ) -> Result<Self> {
        validate_tau(init_tau)?;
        if !dtype.is_floating() {
            return Err(Error::InvalidArgument(
                "PLIF parameter dtype must be floating point".into(),
            ));
        }
        let w = Tensor::full(&[], -(init_tau - 1.).ln(), dtype)?;
        w.set_requires_grad(true)?;
        Self::new(config, Dynamics::Parametric { w, decay_input })
    }

    /// Trainable log-gain for parametric IF or decay logit for PLIF.
    pub fn w(&self) -> Option<&Tensor> {
        match &self.dynamics {
            Dynamics::Parametric { w, .. } | Dynamics::ParametricIf { w } => Some(w),
            _ => None,
        }
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.w().cloned().into_iter().collect()
    }
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.w()
            .map(|w| ("w".to_string(), w.clone()))
            .into_iter()
            .collect()
    }
    pub fn voltage(&self) -> Option<Tensor> {
        self.voltage.borrow().clone()
    }
    /// Enable recording of post-reset voltages. Changing this setting clears
    /// the trace without disturbing the current membrane potential.
    pub fn store_v_seq(&mut self, enabled: bool) {
        self.trace = enabled.then(RefCell::default);
    }

    /// Single steps append to the history. A new multi-step call replaces it.
    pub fn v_seq(&self) -> Result<Option<Tensor>> {
        let Some(trace) = &self.trace else {
            return Ok(None);
        };
        match &trace.borrow()[..] {
            [] => Ok(None),
            [t] => Ok(Some(t.clone())),
            history => Tensor::concat(history, 0).map(Some),
        }
    }

    pub fn reset(&self) {
        self.voltage.replace(None);
        if let Some(trace) = &self.trace {
            trace.borrow_mut().clear();
        }
    }

    /// Preserve the voltage value and start a new BPTT segment.
    pub fn detach_state(&self) {
        let state = self.voltage().map(|v| v.detach());
        self.voltage.replace(state);
        if let Some(trace) = &self.trace {
            for v in trace.borrow_mut().iter_mut() {
                *v = v.detach();
            }
        }
    }

    pub fn single_step(&self, input: &Tensor) -> Result<Tensor> {
        let (spikes, voltage) = self.single_step_with_state(input, self.voltage().as_ref())?;
        if let Some(trace) = &self.trace {
            trace.borrow_mut().push(voltage.unsqueeze(0)?);
        }
        self.voltage.replace(Some(voltage));
        Ok(spikes)
    }

    /// Consume a sequence shaped [T, ...] and retain the final voltage.
    pub fn multi_step(&self, input: &Tensor) -> Result<Tensor> {
        let (spikes, voltage) = if let Some(history) = &self.trace {
            let (s, trace) = self.multi_step_trace(input, self.voltage().as_ref())?;
            let v = trace.select(0, (trace.shape()[0] - 1) as isize)?;
            history.replace(vec![trace]);
            (s, v)
        } else {
            self.multi_step_with_state(input, self.voltage().as_ref())?
        };
        self.voltage.replace(Some(voltage));
        Ok(spikes)
    }

    pub fn single_step_with_state(
        &self,
        input: &Tensor,
        voltage: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let shape = input.shape();
        let config = self.config.for_dtype(input.dtype());
        let charge = self.charge(input.dtype(), None)?;
        if charge.can_fuse(input, voltage) {
            self.validate_voltage(&shape, input.dtype(), voltage)?;
            return charge.inference(input, voltage, shape, 1, config);
        }
        let initial = self.initial_voltage(&shape, input.dtype(), voltage)?;
        Self::advance(input, &initial, &charge, config)
    }

    /// Return all spikes and the final voltage. None initializes from the reset policy.
    pub fn multi_step_with_state(
        &self,
        input: &Tensor,
        voltage: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.multi_step_with_weight(input, voltage, None)
    }

    /// Pure time-major scan returning spikes and differentiable post-reset
    /// voltages with the same shape. Leaves streaming memory untouched.
    pub fn multi_step_trace(
        &self,
        input: &Tensor,
        voltage: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.scan_sequence(input, voltage, None, true)
    }

    fn validate_voltage(
        &self,
        shape: &[usize],
        dtype: DType,
        voltage: Option<&Tensor>,
    ) -> Result<()> {
        if !dtype.is_floating() {
            return Err(Error::InvalidArgument(
                "neuron input must be floating point".into(),
            ));
        }
        let rest = self.config.reset.resting();
        if !dtype.can_represent_finite(self.config.threshold) {
            return Err(Error::InvalidArgument(
                "spike threshold cannot be represented in the input dtype".into(),
            ));
        }
        if !dtype.can_represent_finite(rest)
            || (dtype != DType::F64 && rest.abs() > f64::from(f32::MAX))
        {
            return Err(Error::InvalidArgument(
                "reset voltage cannot be represented in the input dtype".into(),
            ));
        }
        match voltage {
            Some(v) if v.shape() != shape || v.dtype() != dtype => Err(Error::InvalidArgument(
                "membrane shape and dtype must match one input step".into(),
            )),
            _ => Ok(()),
        }
    }

    fn initial_voltage(
        &self,
        shape: &[usize],
        dtype: DType,
        voltage: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.validate_voltage(shape, dtype, voltage)?;
        match voltage {
            Some(v) => Ok(v.clone()),
            None => Tensor::full(shape, self.config.reset.resting(), dtype),
        }
    }

    fn charge(&self, dtype: DType, replacement: Option<&Tensor>) -> Result<Charge> {
        match &self.dynamics {
            Dynamics::Parametric { w, decay_input } => {
                let w = replacement.unwrap_or(w);
                if w.ndim() != 0 || w.dtype() != dtype || !w.item()?.is_finite() {
                    return Err(Error::InvalidArgument(
                        "PLIF w must be a finite scalar matching input dtype".into(),
                    ));
                }
                let inv = w.sigmoid()?;
                Ok(if *decay_input {
                    Charge::DecayInput(Factor::Multiply(inv))
                } else {
                    Charge::Leak(Factor::Multiply(inv))
                })
            }
            Dynamics::ParametricIf { w } => {
                let w = replacement.unwrap_or(w);
                if w.ndim() != 0 || w.dtype() != dtype {
                    return Err(Error::InvalidArgument(
                        "parametric IF w must be a scalar matching input dtype".into(),
                    ));
                }
                let gain = w.exp()?;
                let value = gain.item()?;
                if !value.is_finite() || value == 0. {
                    return Err(Error::InvalidArgument(
                        "parametric IF gain is out of range".into(),
                    ));
                }
                Ok(Charge::ScaledInput(Factor::Multiply(gain)))
            }
            _ if replacement.is_some() => Err(Error::InvalidArgument(
                "this neuron has no trainable parameter".into(),
            )),
            Dynamics::Integrate => Ok(Charge::Integrate),
            Dynamics::Quadratic {
                tau,
                v_rest,
                v_c,
                a0,
            } => Ok(Charge::Nonlinear(nonlinear::Nonlinear::quadratic(
                *tau, *v_rest, *v_c, *a0, dtype,
            )?)),
            Dynamics::Exponential {
                tau,
                v_rest,
                theta_rh,
                delta_t,
            } => Ok(Charge::Nonlinear(nonlinear::Nonlinear::exponential(
                *tau, *v_rest, *theta_rh, *delta_t, dtype,
            )?)),
            Dynamics::Leaky { tau, decay_input } => {
                let op_dtype = if dtype == DType::F64 {
                    DType::F64
                } else {
                    DType::F32
                };
                if !op_dtype.can_represent_finite(*tau) {
                    return Err(Error::InvalidArgument(
                        "LIF time constant exceeds the computation dtype".into(),
                    ));
                }
                let constant = |value| Tensor::full(&[], value, op_dtype);
                Ok(if *decay_input {
                    Charge::DecayInput(Factor::Divide(constant(*tau)?))
                } else {
                    Charge::Leak(Factor::Divide(constant(*tau)?))
                })
            }
        }
    }

    fn multi_step_with_weight(
        &self,
        input: &Tensor,
        voltage: Option<&Tensor>,
        w: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.scan_sequence(input, voltage, w, false)
    }

    fn scan_sequence(
        &self,
        input: &Tensor,
        voltage: Option<&Tensor>,
        w: Option<&Tensor>,
        trace: bool,
    ) -> Result<(Tensor, Tensor)> {
        let shape = input.shape();
        let Some((&steps, frame)) = shape.split_first() else {
            return Err(Error::InvalidShape(
                "multi-step input needs a time axis".into(),
            ));
        };
        if steps == 0 || (trace && frame.contains(&0)) {
            return Err(Error::InvalidShape(
                "multi-step input needs at least one time step".into(),
            ));
        }
        let config = self.config.for_dtype(input.dtype());
        let charge = self.charge(input.dtype(), w)?;
        if !trace && charge.can_fuse(input, voltage) {
            self.validate_voltage(frame, input.dtype(), voltage)?;
            return charge.inference(input, voltage, frame.to_vec(), steps, config);
        }
        let mut v = self.initial_voltage(frame, input.dtype(), voltage)?;
        if !trace && let Some(result) = bptt::sequence(input, &v, &charge, config)? {
            return Ok(result);
        }
        let mut spikes = Vec::with_capacity(steps);
        let mut history = trace.then(|| Vec::with_capacity(steps));
        for t in 0..steps {
            let (s, next) = Self::advance(&input.select(0, t as isize)?, &v, &charge, config)?;
            spikes.push(s);
            v = next;
            if let Some(history) = &mut history {
                history.push(v.clone());
            }
        }
        let state = match history {
            Some(history) => Tensor::stack(&history, 0)?,
            None => v,
        };
        Ok((Tensor::stack(&spikes, 0)?, state))
    }

    fn advance(
        input: &Tensor,
        v: &Tensor,
        charge: &Charge,
        config: NeuronConfig,
    ) -> Result<(Tensor, Tensor)> {
        Self::advance_with(input, v, charge, config, |x| config.surrogate.spike(x))
    }

    fn advance_with(
        input: &Tensor,
        v: &Tensor,
        charge: &Charge,
        config: NeuronConfig,
        fire: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let h = charge.apply(input, v, config.reset.resting())?;
        let spike = fire(&h.add_scalar(-config.threshold)?)?;
        let gate = if config.detach_reset {
            spike.detach()
        } else {
            spike.clone()
        };
        let v = match config.reset {
            Reset::Soft => h.sub(&gate.scale(config.threshold)?)?,
            Reset::Hard(rest) => {
                let hold = h.mul(&gate.neg()?.add_scalar(1.)?)?;
                if rest == 0. {
                    hold
                } else {
                    hold.add(&gate.scale(rest)?)?
                }
            }
        };
        if v.data().iter().any(|value| !value.is_finite()) {
            return Err(charge::invalid_voltage());
        }
        Ok((spike, v))
    }
}

fn validate_tau(tau: f64) -> Result<()> {
    if tau.is_finite() && tau > 1. {
        Ok(())
    } else {
        Err(Error::InvalidArgument(
            "membrane time constant must be finite and greater than one".into(),
        ))
    }
}

impl crate::nn::TemporalMemory for Neuron {
    fn reset_memory(&self) {
        self.reset();
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach_state();
        Ok(())
    }
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        use crate::nn::MemorySlot;
        let mut slots = vec![MemorySlot::from_cell("v", &self.voltage)];
        if let Some(trace) = &self.trace {
            slots.push(MemorySlot::from_cell("v_seq", trace));
        }
        Ok(slots)
    }
}
