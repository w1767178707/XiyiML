//! A registered linear classifier with a two-input criterion interface.
use super::{Linear, Module, checked_elements};
use crate::{
    Error, Result, Tensor,
    loss::{self, LinearCrossEntropyOptions},
    random::Rng,
};

#[derive(Clone, Debug)]
pub struct LinearCrossEntropyConfig {
    pub in_features: usize,
    pub num_classes: usize,
    /// Optional positive spatial output axes after the class dimension.
    pub out_features: Vec<usize>,
    pub bias: bool,
    pub options: LinearCrossEntropyOptions,
}

/// Registered linear parameters plus optional constant class-weight buffer.
/// `forward_with_target` computes the criterion; the unary Module interface
/// returns logits for inference, since Module has no target argument.
#[derive(Debug)]
pub struct LinearCrossEntropyLoss {
    pub linear: Linear,
    pub weight: Option<Tensor>,
    config: LinearCrossEntropyConfig,
    training: bool,
}
impl LinearCrossEntropyLoss {
    pub fn new(in_features: usize, num_classes: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        Self::with_config(
            LinearCrossEntropyConfig {
                in_features,
                num_classes,
                bias,
                out_features: Vec::new(),
                options: LinearCrossEntropyOptions::default(),
            },
            rng,
        )
    }
    pub fn with_config(config: LinearCrossEntropyConfig, rng: &mut Rng) -> Result<Self> {
        config.options.validate(config.num_classes)?;
        if config.in_features == 0 || config.out_features.contains(&0) {
            return Err(Error::InvalidArgument(
                "linear CE requires positive input and spatial dimensions".into(),
            ));
        }
        let mut shape = vec![config.num_classes];
        shape.extend_from_slice(&config.out_features);
        let units = checked_elements(&shape)?;
        checked_elements(&[units, config.in_features])?;
        let weight = config
            .options
            .loss
            .weight
            .as_ref()
            .map(|w| Tensor::new(w.clone(), vec![config.num_classes]))
            .transpose()?;
        let linear = Linear::new(config.in_features, units, config.bias, rng)?;
        Ok(Self {
            linear,
            weight,
            config,
            training: true,
        })
    }
    pub fn config(&self) -> &LinearCrossEntropyConfig {
        &self.config
    }
    pub fn forward_with_target(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        let mut shape = vec![self.config.num_classes];
        shape.extend_from_slice(&self.config.out_features);
        let bias = self
            .linear
            .bias
            .as_ref()
            .map(|b| b.reshape(&shape))
            .transpose()?;
        shape.push(self.config.in_features);
        let mut options = self.config.options.clone();
        options.loss.weight = self.weight.as_ref().map(Tensor::data);
        loss::linear_cross_entropy(
            input,
            &self.linear.weight.reshape(&shape)?,
            bias.as_ref(),
            target,
            &options,
        )
    }
}
impl Module for LinearCrossEntropyLoss {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let input_shape = input.shape();
        if !(1..=2).contains(&input_shape.len()) {
            return Err(Error::InvalidShape(
                "linear CE inference expects [F] or [N,F]".into(),
            ));
        }
        let mut shape = if input_shape.len() == 1 {
            vec![]
        } else {
            vec![input_shape[0]]
        };
        shape.push(self.config.num_classes);
        shape.extend_from_slice(&self.config.out_features);
        self.linear.forward(input)?.reshape(&shape)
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
        self.weight
            .as_ref()
            .map(|w| vec![("weight".into(), w.clone())])
            .unwrap_or_default()
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        if self.weight.is_some() {
            let weight = state
                .get("weight")
                .ok_or_else(|| Error::InvalidArgument("missing class weight buffer".into()))?;
            if weight.shape() != [self.config.num_classes]
                || weight.data().iter().any(|v| !v.is_finite() || *v < 0.0)
            {
                return Err(Error::InvalidArgument(
                    "class weight buffer must be finite nonnegative [C]".into(),
                ));
            }
        }
        Ok(())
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
