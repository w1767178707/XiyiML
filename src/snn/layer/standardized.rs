use super::{FunctionalState, Module, Result, Rng, Tensor, invalid, nn};
use std::collections::BTreeMap;

#[derive(Debug)]
pub struct WeightStandardized<M> {
    pub module: M,
    pub gain: Option<Tensor>,
    eps: f64,
}

pub type WsLinear = WeightStandardized<nn::Linear>;
pub type WsConv2d = WeightStandardized<nn::Conv2d>;

impl WsLinear {
    pub fn new(
        input: usize,
        output: usize,
        bias: bool,
        gain: bool,
        eps: f64,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::build(nn::Linear::new(input, output, bias, rng)?, gain, eps)
    }
}

impl WsConv2d {
    pub fn new(config: nn::Conv2dConfig, gain: bool, eps: f64, rng: &mut Rng) -> Result<Self> {
        Self::build(nn::Conv2d::new(config, rng)?, gain, eps)
    }
}

impl<M: Module> WeightStandardized<M> {
    pub fn eps(&self) -> f64 {
        self.eps
    }

    fn build(module: M, gain: bool, eps: f64) -> Result<Self> {
        let w = module
            .named_parameters()
            .into_iter()
            .find(|(name, _)| name == "weight")
            .ok_or_else(|| invalid("weight not registered"))?
            .1;
        let mut dims = w.shape();
        let out = dims[0];
        if w.numel() / out <= 1 || !eps.is_finite() || eps <= 0. {
            return Err(invalid(
                "weight standardization needs fan-in > 1 and finite positive epsilon",
            ));
        }
        dims[1..].fill(1);
        let gain = gain
            .then(|| Tensor::parameter(vec![1.; out], dims))
            .transpose()?;
        Ok(Self { module, gain, eps })
    }

    fn standardize(&self, weight: &Tensor, gain: Option<&Tensor>) -> Result<Tensor> {
        let dims = weight.shape();
        let fan = weight.numel() / dims[0];
        let w = weight.reshape(&[dims[0], fan])?;
        let centered = w.sub(&w.mean_dim(1, true)?)?;
        let norm = centered
            .powf(2.)?
            .sum_dim(1, true)?
            .scale(fan as f64 / (fan - 1) as f64)?
            .add_scalar(self.eps)?
            .sqrt()?;
        let standardized = centered.div(&norm)?.reshape(&dims)?;
        if let Some(g) = gain {
            standardized.mul(g)
        } else {
            Ok(standardized)
        }
    }

    pub fn get_weight(&self) -> Result<Tensor> {
        let mut parameters = BTreeMap::from_iter(self.module.named_parameters());
        self.standardize(
            &parameters
                .remove("weight")
                .ok_or_else(|| invalid("missing weight"))?,
            self.gain.as_ref(),
        )
    }

    fn run(&self, input: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let mut parameters = BTreeMap::from_iter(self.module.named_parameters());
        let gain = if let Some(state) = state {
            for (name, tensor) in &mut parameters {
                *tensor = state.get(name)?.clone();
            }
            self.gain.as_ref().map(|_| state.get("gain")).transpose()?
        } else {
            self.gain.as_ref()
        };
        let weight = parameters
            .get_mut("weight")
            .ok_or_else(|| invalid("missing weight"))?;
        *weight = self.standardize(weight, gain)?;
        crate::func::functional_call(&self.module, &parameters, input, true)
    }
}

impl<M: Module> Module for WeightStandardized<M> {
    fn parameters(&self) -> Vec<Tensor> {
        self.module
            .parameters()
            .into_iter()
            .chain(self.gain.iter().cloned())
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = self.module.named_parameters();
        if let Some(g) = &self.gain {
            p.push(("gain".into(), g.clone()));
        }
        p
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(state))
    }
}
