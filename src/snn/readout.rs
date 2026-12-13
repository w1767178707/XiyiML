use super::{Model, Neuron, StatefulNeuron};
use crate::{Error, Result, Tensor, func::FunctionalState, nn::Module};

#[derive(Debug)]
enum Output {
    Sequence,
    Rate,
}

/// Batch-first spiking layer for `Sequential` and the minibatch trainer.
/// Sequence modes start fresh. Single-step mode carries state until reset.
#[derive(Debug)]
pub struct SpikingLayer<C = Neuron> {
    pub(super) neuron: C,
    output: Output,
    mode: crate::nn::StepMode,
}

/// A fresh, time-major sequence for each call from a minibatch layer.
pub trait SpikingCell: std::fmt::Debug {
    /// Optional direct path for independent batch-first sequences.
    fn batch_first(&self, _: &Tensor, _: Option<&FunctionalState<'_>>) -> Result<Option<Tensor>> {
        Ok(None)
    }
    fn supports_single_step(&self) -> bool {
        self.stream_memory().is_some()
    }
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        None
    }
    fn stream_step(&self, _: &Tensor) -> Result<Tensor> {
        Err(Error::InvalidArgument(
            "cell requires a full temporal sequence".into(),
        ))
    }
    fn forward_sequence(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor>;
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn cell_buffers(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl SpikingCell for Neuron {
    fn batch_first(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Option<Tensor>> {
        if input.ndim() < 2
            || input.numel() == 0
            || !matches!(input.dtype(), crate::DType::F32 | crate::DType::F64)
        {
            return Ok(None);
        }
        let weight = match (state, self.w()) {
            (Some(s), Some(_)) => Some(s.get("w")?),
            _ => None,
        };
        let charge = self.charge(input.dtype(), weight)?;
        self.validate_voltage(&input.shape()[2..], input.dtype(), None)?;
        let config = self.config.for_dtype(input.dtype());
        let shape = input.shape();
        if !charge.can_fuse(input, None) {
            // The scaled IF rule reduces the gain over all time-major values in order.
            if shape[0] == 1 || matches!(charge, super::Charge::ScaledInput(_)) {
                return Ok(None);
            }
            let mut frame = shape.clone();
            frame.remove(1);
            let voltage = Tensor::full(&frame, config.reset.resting(), input.dtype())?;
            return Ok(
                super::bptt::scan_layout(input, &voltage, &charge, config, shape[0])?
                    .map(|pair| pair.0),
            );
        }
        let kernel = charge.values()?;
        let sample = input.numel() / shape[0];
        let width = sample / shape[1];
        macro_rules! run {
            ($spikes:ident,$scalar:ty) => {{
                let rest = config.reset.resting() as $scalar;
                let mut voltage = vec![rest; width];
                for sequence in $spikes.chunks_exact_mut(sample) {
                    voltage.fill(rest);
                    kernel.scan(sequence, &mut voltage, config, |a| a, |_, _, _| {});
                    if voltage.iter().fold(false, |bad, v| bad | !v.is_finite()) {
                        return Err(super::charge::invalid_voltage());
                    }
                }
                Ok(())
            }};
        }
        let y = input.cpu_map_detached(|spikes| run!(spikes, f32), |spikes| run!(spikes, f64))?;
        Ok(Some(y))
    }
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn forward_sequence(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        let weight = match (state, self.w()) {
            (Some(state), Some(_)) => Some(state.get("w")?),
            _ => None,
        };
        self.multi_step_with_weight(input, None, weight)
            .map(|v| v.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_parameters()
    }
}

impl<M: Model<N>, const N: usize> SpikingCell for StatefulNeuron<M, N> {
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn forward_sequence(&self, input: &Tensor, _: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        if M::CHANNELS > 1 && input.ndim() < 3 {
            return Err(Error::InvalidShape(
                "spiking layer needs an explicit channel axis after batch and time".into(),
            ));
        }
        self.multi_step_with_state(input, None).map(|v| v.0)
    }
}

impl<C: SpikingCell> SpikingLayer<C> {
    pub fn is_rate(&self) -> bool {
        matches!(self.output, Output::Rate)
    }

    /// Preserve the input layout `[batch, time, ...]` for the next layer.
    pub fn sequence(neuron: C) -> Self {
        Self {
            neuron,
            output: Output::Sequence,
            mode: crate::nn::StepMode::BatchFirst,
        }
    }

    /// Return mean firing rates over time with shape `[batch, ...]`.
    pub fn rate(neuron: C) -> Self {
        Self {
            neuron,
            output: Output::Rate,
            mode: crate::nn::StepMode::BatchFirst,
        }
    }

    fn run(&self, input: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        use crate::nn::StepMode;
        if self.mode == StepMode::Single {
            if state.is_none() {
                return self.neuron.stream_step(input);
            }
            return self
                .neuron
                .forward_sequence(&input.unsqueeze(0)?, state)?
                .squeeze(Some(0));
        }
        if input.ndim() < 2 || input.numel() == 0 {
            return Err(Error::InvalidShape(
                "spiking layer expects time and batch axes".into(),
            ));
        }
        if self.mode == StepMode::BatchFirst
            && let Some(y) = self.neuron.batch_first(input, state)?
        {
            return match self.output {
                Output::Rate => y.mean_dim(1, false),
                Output::Sequence => Ok(y),
            };
        }
        let x = match self.mode {
            StepMode::BatchFirst => input.transpose(0, 1)?,
            StepMode::TimeLast => input.movedim(&[-1], &[0])?,
            _ => input.clone(),
        };
        let spikes = self.neuron.forward_sequence(&x, state)?;
        match self.output {
            Output::Sequence => match self.mode {
                StepMode::BatchFirst => spikes.transpose(0, 1),
                StepMode::TimeLast => spikes.movedim(&[0], &[-1]),
                _ => Ok(spikes),
            },
            Output::Rate => spikes.mean_dim(0, false),
        }
    }
}

impl<C: SpikingCell> Module for SpikingLayer<C> {
    fn supports_step_mode(&self, mode: crate::nn::StepMode) -> bool {
        mode != crate::nn::StepMode::Single || self.neuron.supports_single_step()
    }
    fn forward_frames_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.neuron.forward_sequence(x, Some(state))
    }
    fn temporal_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        self.neuron.stream_memory()
    }
    fn step_mode(&self) -> Option<crate::nn::StepMode> {
        Some(self.mode)
    }
    fn set_step_mode(&mut self, mode: crate::nn::StepMode) {
        if self.mode != mode
            && let Some(m) = self.neuron.stream_memory()
        {
            m.reset_memory();
        }
        self.mode = mode;
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.run(input, None)
    }

    fn forward_with_state(&self, input: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(input, Some(state))
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.neuron
            .cell_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.neuron.cell_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.neuron.cell_buffers()
    }

    fn reusable_inference_replica(&self) -> bool {
        self.mode != crate::nn::StepMode::Single
    }
}
