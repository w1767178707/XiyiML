use super::discrete::TraceMode;
use super::flex::{FlexSn, PortableFlex};
use super::{Neuron, NeuronConfig, Reset, SpikingCell, charge::Charge, layer::FeedbackCell};
use crate::{DType, Error, Result, Tensor, func::FunctionalState};

#[derive(Clone, Copy, Debug)]
pub enum AnalogActivation {
    Identity,
    Relu,
    Sigmoid,
    Tanh,
    Custom(fn(&Tensor) -> Result<Tensor>),
}

#[derive(Debug)]
enum Mode {
    Klif {
        k: Tensor,
        scale_reset: bool,
    },
    Liaf {
        activation: AnalogActivation,
        threshold_related: bool,
    },
}

/// KLIF uses a learned post-charge gain. LIAF emits a continuous activation
/// while its binary spike still controls the membrane reset.
#[derive(Debug)]
pub struct ExtendedLif {
    base: Neuron,
    mode: Mode,
}

impl Neuron {
    pub fn klif(
        tau: f64,
        decay_input: bool,
        scale_reset: bool,
        config: NeuronConfig,
        dtype: DType,
    ) -> Result<ExtendedLif> {
        if !dtype.is_floating() {
            return Err(Error::InvalidArgument(
                "KLIF requires floating weights".into(),
            ));
        }
        let k = Tensor::full(&[], 1., dtype)?;
        k.set_requires_grad(true)?;
        Ok(ExtendedLif {
            base: Self::lif(tau, decay_input, config)?,
            mode: Mode::Klif { k, scale_reset },
        })
    }
    pub fn liaf(
        tau: f64,
        decay_input: bool,
        threshold_related: bool,
        activation: AnalogActivation,
        config: NeuronConfig,
    ) -> Result<ExtendedLif> {
        Ok(ExtendedLif {
            base: Self::lif(tau, decay_input, config)?,
            mode: Mode::Liaf {
                activation,
                threshold_related,
            },
        })
    }
}

impl ExtendedLif {
    pub fn k(&self) -> Option<&Tensor> {
        match &self.mode {
            Mode::Klif { k, .. } => Some(k),
            _ => None,
        }
    }
    pub fn parameters(&self) -> Vec<Tensor> {
        self.k().cloned().into_iter().collect()
    }
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.cell_parameters()
    }
    pub fn reset(&self) {
        self.base.reset()
    }
    pub fn detach_state(&self) {
        self.base.detach_state()
    }
    pub fn voltage(&self) -> Option<Tensor> {
        self.base.voltage()
    }
    pub fn store_v_seq(&mut self, enabled: bool) {
        self.base.store_v_seq(enabled);
    }
    pub fn v_seq(&self) -> Result<Option<Tensor>> {
        self.base.v_seq()
    }
    fn update(
        &self,
        x: &Tensor,
        v: &Tensor,
        charge: &Charge,
        cfg: NeuronConfig,
        k: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let h = charge.apply(x, v, cfg.reset.resting())?;
        let h = match k {
            Some(k) => k.mul(&h)?.relu()?,
            None => h,
        };
        let over = h.add_scalar(-cfg.threshold)?;
        let spike = cfg.surrogate.spike(&over)?;
        let output = if let Mode::Liaf {
            activation,
            threshold_related,
        } = self.mode
        {
            let z = if threshold_related { &over } else { &h };
            let value = match activation {
                AnalogActivation::Identity => z.clone(),
                AnalogActivation::Relu => z.relu()?,
                AnalogActivation::Sigmoid => z.sigmoid()?,
                AnalogActivation::Tanh => z.tanh()?,
                AnalogActivation::Custom(f) => f(z)?,
            };
            if value.shape() != x.shape() || value.dtype() != x.dtype() {
                return Err(Error::InvalidShape(
                    "LIAF activation must preserve shape and dtype".into(),
                ));
            }
            value
        } else {
            spike.clone()
        };
        let gate = if cfg.detach_reset {
            spike.detach()
        } else {
            spike
        };
        let scaled = match (&self.mode, k) {
            (
                Mode::Klif {
                    scale_reset: true, ..
                },
                Some(w),
            ) => Some(w),
            _ => None,
        };
        // KLIF normalizes the voltage and the threshold before reset. Moving
        // the division past the subtraction can change the next firing step.
        let voltage = if let Some(w) = scaled { h.div(w)? } else { h };
        let voltage = match cfg.reset {
            Reset::Soft => {
                let shift = gate.scale(cfg.threshold)?;
                if let Some(w) = scaled {
                    voltage.sub(&shift.div(w)?)?
                } else {
                    voltage.sub(&shift)?
                }
            }
            Reset::Hard(rest) => voltage
                .mul(&gate.neg()?.add_scalar(1.)?)?
                .add(&gate.scale(rest)?)?,
        };
        if voltage
            .data()
            .iter()
            .chain(output.data().iter())
            .any(|v| !v.is_finite())
        {
            return Err(Error::InvalidArgument(
                "nonfinite extended LIF response".into(),
            ));
        }
        Ok((output, voltage))
    }
    fn scan(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
        trace: TraceMode<'_>,
    ) -> Result<(Tensor, Tensor)> {
        let shape = x.shape();
        if shape.is_empty() || shape.contains(&0) {
            return Err(Error::InvalidShape("empty extended LIF sequence".into()));
        }
        let mut v = self.base.initial_voltage(&shape[1..], x.dtype(), initial)?;
        let charge = self.base.charge(x.dtype(), None)?;
        let cfg = self.base.config.for_dtype(x.dtype());
        let k = if let Mode::Klif { k, scale_reset } = &self.mode {
            let w = match state {
                Some(s) => s.get("k")?,
                None => k,
            };
            if w.dtype() != x.dtype()
                || w.ndim() != 0
                || !w.item()?.is_finite()
                || *scale_reset && w.item()? == 0.
            {
                return Err(Error::InvalidArgument(
                    "KLIF gain must match input dtype and be finite and nonzero for scaled reset"
                        .into(),
                ));
            }
            Some(w)
        } else {
            None
        };
        let mut output = Vec::with_capacity(shape[0]);
        let mut voltages = Vec::new();
        for i in 0..shape[0] {
            let (y, next) = self.update(&x.select(0, i as isize)?, &v, &charge, cfg, k)?;
            v = next;
            output.push(y);
            if !matches!(trace, TraceMode::Last) {
                voltages.push(v.clone());
            }
        }
        let output = Tensor::stack(&output, 0)?;
        match trace {
            TraceMode::Last => {}
            TraceMode::Sequence => v = Tensor::stack(&voltages, 0)?,
            TraceMode::Record(history) => {
                history.replace(vec![Tensor::stack(&voltages, 0)?]);
            }
        }
        Ok((output, v))
    }
    pub fn multi_step_trace(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.scan(x, initial, None, TraceMode::Sequence)
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.scan(x, initial, None, TraceMode::Last)
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.feedback_step(x, initial, None)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, v) = self.single_step_with_state(x, self.voltage().as_ref())?;
        self.base.append_voltage(&v)?;
        self.base.voltage.replace(Some(v));
        Ok(y)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, v) = self.scan(x, self.voltage().as_ref(), None, self.base.trace_mode())?;
        self.base.voltage.replace(Some(v));
        Ok(y)
    }
}
impl SpikingCell for ExtendedLif {
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn stream_sequence(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(x)
    }
    fn forward_sequence(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let mode = if state.is_none() {
            self.base.trace_mode()
        } else {
            TraceMode::Last
        };
        self.scan(x, None, state, mode).map(|s| s.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        self.k()
            .map(|w| ("k".to_owned(), w.clone()))
            .into_iter()
            .collect()
    }
}
impl FeedbackCell for ExtendedLif {
    type State = Tensor;
    fn feedback_step(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let (y, v) = self.scan(&x.unsqueeze(0)?, initial, state, TraceMode::Last)?;
        Ok((y.squeeze(Some(0))?, v))
    }
    fn detach_memory(s: &Tensor) -> Tensor {
        s.detach()
    }
}

impl crate::nn::TemporalMemory for ExtendedLif {
    fn reset_memory(&self) {
        self.reset();
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach_state();
        Ok(())
    }
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        self.base.memory_slots()
    }
}

impl ExtendedLif {
    /// Local transition for backends which compile typed pointwise programs.
    /// Arbitrary tensor callbacks are handled through the ordinary CPU path.
    #[doc(hidden)]
    pub fn pointwise_cell(&self) -> Result<Option<PortableFlex>> {
        let cfg = self.base.config;
        let initial = [cfg.reset.resting()];
        match self.mode {
            Mode::Klif { ref k, scale_reset } => {
                let gain = k.item()?;
                if !gain.is_finite() || scale_reset && gain == 0. {
                    return Err(Error::InvalidArgument("invalid KLIF gain for reset".into()));
                }
                FlexSn::<1, 1>::record(initial, [("k", k.clone())], [true], |[x], [v], [w]| {
                    let h = (w * self.base.pointwise_charge(x, v)).relu();
                    let spike = (h - cfg.threshold).spike(cfg.surrogate);
                    let gate = cfg.reset_gate(spike);
                    let unscale = |z| if scale_reset { z / w } else { z };
                    let next = match cfg.reset {
                        Reset::Soft => unscale(h) - unscale(gate * cfg.threshold),
                        Reset::Hard(r) => unscale(h) * (-gate + 1.) + gate * r,
                    };
                    ([spike], [next])
                })
                .map(Some)
            }
            Mode::Liaf {
                activation: AnalogActivation::Custom(_),
                ..
            } => Ok(None),
            Mode::Liaf {
                activation,
                threshold_related,
            } => FlexSn::<1, 0>::portable(initial, [], |x, [v], []| {
                let h = self.base.pointwise_charge(x, v);
                let over = h - cfg.threshold;
                let z = if threshold_related { over } else { h };
                let output = match activation {
                    AnalogActivation::Identity => z,
                    AnalogActivation::Relu => z.relu(),
                    AnalogActivation::Sigmoid => z.sigmoid(),
                    AnalogActivation::Tanh => z.tanh(),
                    AnalogActivation::Custom(_) => unreachable!(),
                };
                let gate = cfg.reset_gate(over.spike(cfg.surrogate));
                let next = match cfg.reset {
                    Reset::Soft => h - gate * cfg.threshold,
                    Reset::Hard(r) => h * (-gate + 1.) + gate * r,
                };
                (output, [next])
            })
            .map(Some),
        }
    }
}
