use super::{Neuron, SpikingCell, SurrogateFunction, layer::FeedbackCell};
use crate::{Error, Result, Tensor, func::FunctionalState, nn::TemporalMemory};

/// A standard neuron with a user-defined spike rule. The membrane, reset policy,
/// and trainable time constant are shared with the built-in dynamics.
#[derive(Debug)]
pub struct SurrogateNeuron<F> {
    base: Neuron,
    pub surrogate: F,
}

impl Neuron {
    /// Replace the configured spike rule, retaining parameters and stream state.
    /// Custom derivatives use the tensor graph instead of a built-in fused VJP.
    pub fn with_surrogate<F: SurrogateFunction>(self, surrogate: F) -> SurrogateNeuron<F> {
        SurrogateNeuron {
            base: self,
            surrogate,
        }
    }
}

impl<F: SurrogateFunction> SurrogateNeuron<F> {
    pub fn w(&self) -> Option<&Tensor> {
        self.base.w()
    }

    pub fn voltage(&self) -> Option<Tensor> {
        self.base.voltage()
    }

    pub fn reset(&self) {
        self.base.reset();
    }

    pub fn detach_state(&self) {
        self.base.detach_state();
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = self.base.named_parameters();
        params.extend(surrogate_names(self.surrogate.named_parameters()));
        params
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }

    pub fn single_step_with_state(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.feedback_step(input, initial, None)
    }

    pub fn multi_step_with_state(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.scan(input, initial, None)
    }

    pub fn single_step(&self, input: &Tensor) -> Result<Tensor> {
        let (spike, voltage) = self.single_step_with_state(input, self.voltage().as_ref())?;
        self.base.voltage.replace(Some(voltage));
        Ok(spike)
    }

    pub fn multi_step(&self, input: &Tensor) -> Result<Tensor> {
        let (spikes, voltage) = self.multi_step_with_state(input, self.voltage().as_ref())?;
        self.base.voltage.replace(Some(voltage));
        Ok(spikes)
    }

    fn scan(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let shape = input.shape();
        let Some((&steps, frame)) = shape.split_first() else {
            return Err(Error::InvalidShape(
                "multi-step input needs a time axis".into(),
            ));
        };
        if steps == 0 {
            return Err(Error::InvalidShape(
                "expected at least one time step".into(),
            ));
        }
        let mut v = self.base.initial_voltage(frame, input.dtype(), initial)?;
        let weight = match (self.w(), state) {
            (Some(_), Some(s)) => Some(s.get("w")?),
            _ => None,
        };
        let charge = self.base.charge(input.dtype(), weight)?;
        let config = self.base.config.for_dtype(input.dtype());
        let child = state.map(|s| s.child("surrogate"));
        let spikes = super::functional::multi_step_forward(input, |x| {
            let (spike, next) = Neuron::advance_with(x, &v, &charge, config, |delta| {
                let y = self.surrogate.spiking_function(delta, child.as_ref())?;
                if y.dtype() != delta.dtype() || y.shape() != frame {
                    return Err(Error::InvalidArgument(
                        "custom spike rule must preserve shape and dtype".into(),
                    ));
                }
                Ok(y)
            })?;
            v = next;
            Ok(spike)
        })?;
        Ok((spikes, v))
    }
}

fn surrogate_names(items: Vec<(String, Tensor)>) -> impl Iterator<Item = (String, Tensor)> {
    items
        .into_iter()
        .map(|(name, t)| (format!("surrogate.{name}"), t))
}

impl<F: SurrogateFunction> SpikingCell for SurrogateNeuron<F> {
    fn stream_memory(&self) -> Option<&dyn TemporalMemory> {
        Some(&self.base)
    }
    fn stream_step(&self, input: &Tensor) -> Result<Tensor> {
        self.single_step(input)
    }
    fn stream_sequence(&self, input: &Tensor) -> Result<Tensor> {
        self.multi_step(input)
    }
    fn forward_sequence(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        self.scan(input, None, state).map(|v| v.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_parameters()
    }
    fn cell_buffers(&self) -> Vec<(String, Tensor)> {
        surrogate_names(self.surrogate.named_buffers()).collect()
    }
}

impl<F: SurrogateFunction> FeedbackCell for SurrogateNeuron<F> {
    type State = Tensor;
    fn feedback_step(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let (spikes, v) = self.scan(&input.unsqueeze(0)?, initial, state)?;
        Ok((spikes.squeeze(Some(0))?, v))
    }
    fn detach_memory(state: &Tensor) -> Tensor {
        state.detach()
    }
}
