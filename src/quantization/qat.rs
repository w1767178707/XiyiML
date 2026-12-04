use super::*;
use crate::{
    nn::{Linear, Module},
    random::Rng,
};

/// Floating trainable Linear with fake-quantized activations and channel weights.
/// Conversion creates independent frozen INT8 weights and static input qparams.
#[derive(Debug)]
pub struct QatLinear {
    linear: Linear,
    activation_fake_quant: FakeQuantize,
    weight_fake_quant: FakeQuantize,
    training: bool,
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
            activation_fake_quant: FakeQuantize::new(MinMaxObserver::new(
                QuantizedDType::U8,
                QuantizationScheme::Affine,
            )?)?,
            weight_fake_quant: FakeQuantize::new(MinMaxObserver::per_channel(
                QuantizedDType::I8,
                QuantizationScheme::Symmetric,
                0,
                shape[0],
            )?)?,
            training: true,
        })
    }
    pub fn float_layer(&self) -> &Linear {
        &self.linear
    }
    pub fn activation_fake_quant(&self) -> &FakeQuantize {
        &self.activation_fake_quant
    }
    pub fn weight_fake_quant(&self) -> &FakeQuantize {
        &self.weight_fake_quant
    }
    pub fn freeze_observers(&self) -> Result<()> {
        self.activation_fake_quant.enable_observer(false)?;
        self.weight_fake_quant.enable_observer(false)
    }
    pub fn enable_fake_quant(&self, enabled: bool) -> Result<()> {
        self.activation_fake_quant.enable_fake_quant(enabled)?;
        self.weight_fake_quant.enable_fake_quant(enabled)
    }
    pub fn convert(&self) -> Result<QuantizedLinear> {
        if !self.activation_fake_quant.observer().is_initialized()?
            || !self.weight_fake_quant.observer().is_initialized()?
        {
            return Err(Error::InvalidArgument(
                "calibrate QAT activations and weights before conversion".into(),
            ));
        }
        let weight = QuantizedTensor::quantize(
            &self.linear.weight,
            self.weight_fake_quant.calculate_qparams()?,
        )?;
        QuantizedLinear::from_quantized(
            weight,
            self.linear.bias.as_ref(),
            ActivationQuantization::Static(self.activation_fake_quant.calculate_qparams()?),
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
        let activation = self.activation_fake_quant.forward(input)?;
        let weight = self.weight_fake_quant.forward(&self.linear.weight)?;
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
        [
            ("activation_fake_quant", &self.activation_fake_quant),
            ("weight_fake_quant", &self.weight_fake_quant),
        ]
        .into_iter()
        .flat_map(|(prefix, m)| {
            m.named_buffers()
                .into_iter()
                .map(move |(n, t)| (format!("{prefix}.{n}"), t))
        })
        .collect()
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        self.linear
            .validate_state_dict(&crate::nn::state_children(state, "linear"))?;
        self.activation_fake_quant
            .validate_state_dict(&crate::nn::state_children(state, "activation_fake_quant"))?;
        self.weight_fake_quant
            .validate_state_dict(&crate::nn::state_children(state, "weight_fake_quant"))
    }
    fn train(&mut self) {
        self.training = true;
        self.activation_fake_quant.train();
        self.weight_fake_quant.train();
    }
    fn eval(&mut self) {
        self.training = false;
        self.activation_fake_quant.eval();
        self.weight_fake_quant.eval();
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        vec![
            (String::new(), self.training),
            (
                "activation_fake_quant".into(),
                self.activation_fake_quant.is_training(),
            ),
            (
                "weight_fake_quant".into(),
                self.weight_fake_quant.is_training(),
            ),
        ]
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        let mode = |name: &str| {
            states
                .iter()
                .find(|(n, _)| n == name)
                .expect("validated mode schema")
                .1
        };
        self.training = mode("");
        self.activation_fake_quant
            .load_mode_states(&[(String::new(), mode("activation_fake_quant"))])?;
        self.weight_fake_quant
            .load_mode_states(&[(String::new(), mode("weight_fake_quant"))])
    }
}
