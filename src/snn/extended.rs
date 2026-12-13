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

    /// Time-major output and post-reset membrane voltage for each input frame.
    pub fn multi_step_trace(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let shape = x.shape();
        if shape.is_empty() || shape.contains(&0) {
            return Err(Error::InvalidShape("expected a nonempty time axis".into()));
        }
        let mut v = self.initial_voltage(&shape[1..], x.dtype(), initial)?;
        let charge = self.charge(x.dtype(), None)?;
        let config = self.config.for_dtype(x.dtype());
        let mut output = Vec::with_capacity(shape[0]);
        let mut trace = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let (s, next) = Self::advance(&x.select(0, i as isize)?, &v, &charge, config)?;
            output.push(s);
            trace.push(next.clone());
            v = next;
        }
        Ok((Tensor::stack(&output, 0)?, Tensor::stack(&trace, 0)?))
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
        let unscale = |u: Tensor| match (&self.mode, k) {
            (
                Mode::Klif {
                    scale_reset: true, ..
                },
                Some(w),
            ) => u.div(w),
            _ => Ok(u),
        };
        let voltage = match cfg.reset {
            Reset::Soft => unscale(h.sub(&gate.scale(cfg.threshold)?)?)?,
            Reset::Hard(rest) => unscale(h)?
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
        trace: bool,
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
            if trace {
                voltages.push(v.clone());
            }
        }
        Ok((
            Tensor::stack(&output, 0)?,
            if trace {
                Tensor::stack(&voltages, 0)?
            } else {
                v
            },
        ))
    }
    pub fn multi_step_trace(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.scan(x, initial, None, true)
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.scan(x, initial, None, false)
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
        self.base.voltage.replace(Some(v));
        Ok(y)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, v) = self.multi_step_with_state(x, self.voltage().as_ref())?;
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
    fn forward_sequence(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.scan(x, None, state, false).map(|s| s.0)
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
        let (y, v) = self.scan(&x.unsqueeze(0)?, initial, state, false)?;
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
