use super::*;
use crate::{
    nn::{Linear, Module},
    random::Rng,
};
use std::collections::BTreeMap;

const ACTIVATION: &str = "activation_fake_quant";
const WEIGHT: &str = "weight_fake_quant";

#[derive(Debug)]
pub(super) struct QatState {
    pub(super) activation: FakeQuantize,
    pub(super) weight: FakeQuantize,
    pub(super) training: bool,
}

impl QatState {
    pub(super) fn new(channels: usize) -> Result<Self> {
        Ok(Self {
            activation: FakeQuantize::new(MinMaxObserver::new(
                QuantizedDType::U8,
                QuantizationScheme::Affine,
            )?)?,
            weight: FakeQuantize::new(MinMaxObserver::per_channel(
                QuantizedDType::I8,
                QuantizationScheme::Symmetric,
                0,
                channels,
            )?)?,
            training: true,
        })
    }

    fn quantizers(&self) -> [(&'static str, &FakeQuantize); 2] {
        [(ACTIVATION, &self.activation), (WEIGHT, &self.weight)]
    }

    pub(super) fn named_buffers(&self) -> impl Iterator<Item = (String, Tensor)> {
        self.quantizers().into_iter().flat_map(|(prefix, m)| {
            m.named_buffers()
                .into_iter()
                .map(move |(name, t)| (format!("{prefix}.{name}"), t))
        })
    }

    pub(super) fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        for (prefix, quantizer) in self.quantizers() {
            quantizer.validate_state_dict(&crate::nn::state_children(state, prefix))?;
        }
        Ok(())
    }

    pub(super) fn set_training(&mut self, training: bool) {
        self.training = training;
        self.activation.set_training(training);
        self.weight.set_training(training);
    }

    pub(super) fn named_mode_states(&self) -> Vec<(String, bool)> {
        vec![
            (String::new(), self.training),
            (ACTIVATION.into(), self.activation.is_training()),
            (WEIGHT.into(), self.weight.is_training()),
        ]
    }

    pub(super) fn restore_validated_modes(&mut self, states: &[(String, bool)]) {
        for (name, training) in states {
            let child = match name.as_str() {
                "" => {
                    self.training = *training;
                    continue;
                }
                ACTIVATION => &mut self.activation,
                WEIGHT => &mut self.weight,
                _ => unreachable!("validated QAT mode schema"),
            };
            if *training != child.is_training() {
                child.set_training(*training);
            }
        }
    }
}

/// Floating trainable Linear with fake-quantized activations and channel weights.
/// Conversion creates independent frozen INT8 weights and static input qparams.
#[derive(Debug)]
pub struct QatLinear {
    linear: Linear,
    qat: QatState,
}
impl QatLinear {
    pub fn new(input: usize, output: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        Self::from_linear(Linear::new(input, output, bias, rng)?)
    }
    pub fn from_linear(linear: Linear) -> Result<Self> {
        let shape = linear.weight.shape();
        if shape.len() != 2 || shape.contains(&0) {
            return Err(Error::InvalidShape(
                "QAT Linear needs nonempty matrix weights".into(),
            ));
        }
        Ok(Self {
            linear,
            qat: QatState::new(shape[0])?,
        })
    }
    pub fn float_layer(&self) -> &Linear {
        &self.linear
    }
    pub fn activation_fake_quant(&self) -> &FakeQuantize {
        &self.qat.activation
    }
    pub fn weight_fake_quant(&self) -> &FakeQuantize {
        &self.qat.weight
    }
    pub fn freeze_observers(&self) -> Result<()> {
        self.qat.activation.enable_observer(false)?;
        self.qat.weight.enable_observer(false)
    }
    pub fn enable_fake_quant(&self, enabled: bool) -> Result<()> {
        self.qat.activation.enable_fake_quant(enabled)?;
        self.qat.weight.enable_fake_quant(enabled)
    }
    pub fn convert(&self) -> Result<QuantizedLinear> {
        if !self.qat.activation.observer().is_initialized()?
            || !self.qat.weight.observer().is_initialized()?
        {
            return Err(Error::InvalidArgument(
                "calibrate QAT activations and weights before conversion".into(),
            ));
        }
        let weight =
            QuantizedTensor::quantize(&self.linear.weight, self.qat.weight.calculate_qparams()?)?;
        QuantizedLinear::from_quantized(
            weight,
            self.linear.bias.as_ref(),
            ActivationQuantization::Static(self.qat.activation.calculate_qparams()?),
        )
    }
}
impl Module for QatLinear {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let shape = self.linear.weight.shape();
        if shape.len() != 2
            || input.shape().last() != Some(&shape[1])
            || input.dtype() != self.linear.weight.dtype()
            || self
                .linear
                .bias
                .as_ref()
                .is_some_and(|b| b.shape() != [shape[0]] || b.dtype() != input.dtype())
            || self.linear.weight.data().iter().any(|v| !v.is_finite())
            || self
                .linear
                .bias
                .as_ref()
                .is_some_and(|b| b.data().iter().any(|v| !v.is_finite()))
        {
            return Err(Error::InvalidShape(
                "QAT Linear input or parameter shape/dtype mismatch".into(),
            ));
        }
        let activation = self.qat.activation.forward(input)?;
        let weight = self.qat.weight.forward(&self.linear.weight)?;
        let mut output = activation.matmul(&weight.transpose(0, 1)?)?;
        if let Some(bias) = &self.linear.bias {
            output = output.add(bias)?;
        }
        Ok(output)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.linear.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.linear
            .named_parameters()
            .into_iter()
            .map(|(n, t)| (format!("linear.{n}"), t))
            .collect()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.qat.named_buffers().collect()
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.linear
            .validate_state_dict(&crate::nn::state_children(state, "linear"))?;
        self.qat.validate_state_dict(state)
    }
    fn train(&mut self) {
        self.qat.set_training(true);
    }
    fn eval(&mut self) {
        self.qat.set_training(false);
    }
    fn is_training(&self) -> bool {
        self.qat.training
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.qat.named_mode_states()
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        self.qat.restore_validated_modes(states);
        Ok(())
    }
}
