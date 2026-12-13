use super::Surrogate;
use crate::{Error, Result, Tensor, func::FunctionalState, nn::Module};

/// A differentiable primitive can supply the backward of a hard threshold.
/// Override spiking_function to provide an independent analytic backward.
pub trait SurrogateFunction: std::fmt::Debug {
    fn primitive_function(&self, x: &Tensor, state: Option<&FunctionalState<'_>>)
    -> Result<Tensor>;
    fn spiking_function(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        if !x.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "expected floating surrogate input".into(),
            ));
        }
        let hard = crate::no_grad(|| Surrogate::DeterministicPass.spike(x))?;
        if !crate::is_grad_enabled() {
            return Ok(hard);
        }
        super::super::online::replace_for_grad(&self.primitive_function(x, state)?, &hard)
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}
impl SurrogateFunction for Surrogate {
    fn primitive_function(&self, x: &Tensor, _: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.primitive(x)
    }
    fn spiking_function(&self, x: &Tensor, _: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.spike(x)
    }
}

#[derive(Debug)]
pub struct SurrogateFunctionBase<F> {
    pub function: F,
    spiking: bool,
}
impl<F: SurrogateFunction> SurrogateFunctionBase<F> {
    pub fn new(function: F) -> Self {
        Self {
            function,
            spiking: true,
        }
    }
    pub fn set_spiking_mode(&mut self, spiking: bool) {
        self.spiking = spiking;
    }
    pub fn is_spiking(&self) -> bool {
        self.spiking
    }
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let out = if self.spiking {
            self.function.spiking_function(x, state)?
        } else {
            self.function.primitive_function(x, state)?
        };
        if out.shape() != x.shape() || out.dtype() != x.dtype() {
            return Err(Error::InvalidShape(
                "surrogate must preserve shape and dtype".into(),
            ));
        }
        Ok(out)
    }
}
impl<F: SurrogateFunction> Module for SurrogateFunctionBase<F> {
    fn parameters(&self) -> Vec<Tensor> {
        self.function
            .named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.function.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.function.named_buffers()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(state))
    }
}
