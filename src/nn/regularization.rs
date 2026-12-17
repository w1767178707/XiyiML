use super::Module;
use crate::{
    Error, Result, Tensor,
    random::{Rng, RngState},
};
use std::cell::RefCell;

/// SELU-compatible dropout with affine mean/variance correction.
#[derive(Debug)]
pub struct AlphaDropout {
    probability: f64,
    rng: RefCell<Rng>,
    training: bool,
    feature: bool,
}
impl AlphaDropout {
    pub fn probability(&self) -> f64 {
        self.probability
    }
    pub fn new(probability: f64, seed: u64) -> Result<Self> {
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(Error::InvalidArgument(
                "alpha dropout probability must be in [0,1]".into(),
            ));
        }
        Ok(Self {
            probability,
            rng: RefCell::new(Rng::new(seed)),
            training: true,
            feature: false,
        })
    }
    fn apply(&self, input: &Tensor, rng: &mut Rng) -> Result<Tensor> {
        if self.feature {
            super::functional::feature_alpha_dropout(input, self.probability, self.training, rng)
        } else {
            super::functional::alpha_dropout(input, self.probability, self.training, rng)
        }
    }
}
impl Module for AlphaDropout {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.apply(input, &mut self.rng.borrow_mut())
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        let draws =
            self.training && self.probability > 0.0 && self.probability < 1.0 && input.numel() > 0;
        super::functional::with_layer_rng(state, draws, |rng| self.apply(input, rng))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        vec![("rng".into(), self.rng.borrow().state_dict())]
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        self.rng.borrow_mut().load_state_dict(&states[0].1)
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
#[derive(Debug)]
pub struct FeatureAlphaDropout {
    inner: AlphaDropout,
}
impl FeatureAlphaDropout {
    pub fn probability(&self) -> f64 {
        self.inner.probability()
    }
    pub fn new(probability: f64, seed: u64) -> Result<Self> {
        let mut inner = AlphaDropout::new(probability, seed)?;
        inner.feature = true;
        Ok(Self { inner })
    }
}
impl Module for FeatureAlphaDropout {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.inner.forward(input)
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.inner.forward_with_state(input, state)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.inner.rng_states()
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.inner.validate_rng_states(states)
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.inner.load_rng_states(states)
    }
    fn train(&mut self) {
        self.inner.train();
    }
    fn eval(&mut self) {
        self.inner.eval();
    }
    fn is_training(&self) -> bool {
        self.inner.is_training()
    }
}
