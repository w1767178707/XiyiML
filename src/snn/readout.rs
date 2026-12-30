use super::{Model, Neuron, StatefulNeuron};
use crate::{Error, Result, Tensor, func::FunctionalState, nn::Module};

#[derive(Debug)]
enum Output {
    Sequence,
    Rate,
}

/// Batch-first spiking layer for `Sequential` and the minibatch trainer.
/// Sequence modes start fresh unless [`streaming`](SpikingLayer::streaming)
/// is selected. Single-step mode carries state until reset.
#[derive(Debug)]
pub struct SpikingLayer<C = Neuron, const STREAM: bool = false> {
    pub(super) neuron: C,
    output: Output,
    mode: crate::nn::StepMode,
    training: bool,
}

/// A fresh, time-major sequence for each call from a minibatch layer.
pub trait SpikingCell: std::fmt::Debug {
    /// Initial mode of a newly wrapped cell. Evaluation and disabling autograd
    /// are independent, e.g. ordinary IF and LIF still support gradients in eval.
    fn cell_training(&self) -> bool {
        true
    }
    /// Forward mode changes without clearing temporal memory.
    fn set_cell_training(&mut self, _training: bool) {}

    /// Optional direct path for independent batch-first sequences.
    fn batch_first(&self, _: &Tensor, _: Option<&FunctionalState<'_>>) -> Result<Option<Tensor>> {
        Ok(None)
    }
    /// Reduce time while scanning when a cell does not need to return its spikes.
    fn batch_first_rate(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Option<Tensor>> {
        self.batch_first(input, state)?
            .map(|spikes| spikes.mean_dim(1, false))
            .transpose()
    }
    /// Optional fused reduction of a time-major sequence.
    fn time_major_rate(
        &self,
        _: &Tensor,
        _: Option<&FunctionalState<'_>>,
    ) -> Result<Option<Tensor>> {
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
    /// Continue a time-major stream. Restore the original memory on a failed frame.
    fn stream_sequence(&self, input: &Tensor) -> Result<Tensor> {
        let memory = self
            .stream_memory()
            .ok_or_else(|| Error::InvalidArgument("cell does not expose stream memory".into()))?;
        let saved = memory.memory_slots()?;
        let result = super::functional::multi_step_forward(input, |x| self.stream_step(x));
        if result.is_err() {
            for slot in saved {
                slot.restore();
            }
        }
        result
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

impl Neuron {
    fn scan_layer(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
        rate: bool,
        time_axis: usize,
    ) -> Result<Option<Tensor>> {
        if (self.trace.is_some() && state.is_none())
            || input.ndim() < 2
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
        let mut frame = input.shape();
        let steps = frame.remove(time_axis);
        let batch_first = (time_axis == 1).then_some(frame[0]);
        self.validate_voltage(&frame, input.dtype(), None)?;
        let config = self.config.for_dtype(input.dtype());
        // Binary counts remain exact up to 2^24 in F32. Longer sequences use
        // the general time-major reduction with its F64 accumulator.
        if rate && input.dtype() == crate::DType::F32 && steps > 1 << 24 {
            return Ok(None);
        }
        if !charge.can_fuse(input, None) {
            // The scaled IF rule reduces the gain over all time-major values in order.
            if batch_first.is_some() && matches!(charge, super::Charge::ScaledInput(_)) {
                return Ok(None);
            }
            let voltage = Tensor::full(&frame, config.reset.resting(), input.dtype())?;
            return Ok(super::bptt::scan_layout(
                input,
                &voltage,
                &charge,
                config,
                batch_first,
                rate,
            )?
            .map(|pair| pair.0));
        }
        let kernel = charge.values()?;
        let sample = input.numel() / batch_first.unwrap_or(1);
        let width = sample / steps;
        if rate {
            return input
                .cpu_read(
                    |x| {
                        Tensor::from_f32_values(
                            kernel.rates(x, sample, width, config)?,
                            frame.clone(),
                        )
                    },
                    |x| Tensor::new(kernel.rates(x, sample, width, config)?, frame.clone()),
                )?
                .map(Some);
        }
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
}

impl SpikingCell for Neuron {
    fn batch_first(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Option<Tensor>> {
        self.scan_layer(input, state, false, 1)
    }
    fn batch_first_rate(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Option<Tensor>> {
        self.scan_layer(input, state, true, 1)
    }
    fn time_major_rate(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Option<Tensor>> {
        self.scan_layer(input, state, true, 0)
    }
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn stream_sequence(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(x)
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
        if state.is_none()
            && let Some(history) = &self.trace
        {
            let (y, v) = self.multi_step_trace(input, None)?;
            history.replace(vec![v]);
            return Ok(y);
        }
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
    fn stream_sequence(&self, input: &Tensor) -> Result<Tensor> {
        if M::CHANNELS > 1 && input.ndim() < 3 {
            return Err(Error::InvalidShape(
                "spiking layer needs an explicit channel axis after batch and time".into(),
            ));
        }
        self.multi_step(input)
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
    /// Preserve the input layout `[batch, time, ...]` for the next layer.
    pub fn sequence(neuron: C) -> Self {
        Self {
            training: neuron.cell_training(),
            neuron,
            output: Output::Sequence,
            mode: crate::nn::StepMode::BatchFirst,
        }
    }

    /// Return mean firing rates over time with shape `[batch, ...]`.
    pub fn rate(neuron: C) -> Self {
        Self {
            training: neuron.cell_training(),
            neuron,
            output: Output::Rate,
            mode: crate::nn::StepMode::BatchFirst,
        }
    }

    /// Keep the membrane and its gradient history across ordinary `forward` calls.
    /// Use `functional::detach_net` to truncate BPTT or `functional::reset_net`
    /// to start independent streams. Functional parameter overrides stay stateless.
    pub fn streaming(self) -> Result<SpikingLayer<C, true>> {
        if !self.neuron.supports_single_step() || self.neuron.stream_memory().is_none() {
            return Err(Error::InvalidArgument(
                "streaming requires a cell with single-step support and temporal memory".into(),
            ));
        }
        Ok(SpikingLayer {
            training: self.training,
            neuron: self.neuron,
            output: self.output,
            mode: self.mode,
        })
    }
}

impl<C: SpikingCell, const STREAM: bool> SpikingLayer<C, STREAM> {
    pub fn cell(&self) -> &C {
        &self.neuron
    }

    pub fn is_rate(&self) -> bool {
        matches!(self.output, Output::Rate)
    }

    fn run(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
        output: &Output,
    ) -> Result<Tensor> {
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
        let carry = STREAM && state.is_none();
        if !carry && self.mode == StepMode::BatchFirst {
            let y = match output {
                Output::Rate => self.neuron.batch_first_rate(input, state)?,
                Output::Sequence => self.neuron.batch_first(input, state)?,
            };
            if let Some(y) = y {
                return Ok(y);
            }
        }
        let x = match self.mode {
            StepMode::BatchFirst => input.transpose(0, 1)?,
            StepMode::TimeLast => input.movedim(&[-1], &[0])?,
            _ => input.clone(),
        };
        if !carry
            && matches!(output, Output::Rate)
            && let Some(y) = self.neuron.time_major_rate(&x, state)?
        {
            return Ok(y);
        }
        let spikes = if carry {
            self.neuron.stream_sequence(&x)?
        } else {
            self.neuron.forward_sequence(&x, state)?
        };
        match output {
            Output::Sequence => match self.mode {
                StepMode::BatchFirst => spikes.transpose(0, 1),
                StepMode::TimeLast => spikes.movedim(&[0], &[-1]),
                _ => Ok(spikes),
            },
            Output::Rate => spikes.mean_dim(0, false),
        }
    }
}

impl<C: SpikingCell, const STREAM: bool> Module for SpikingLayer<C, STREAM> {
    fn is_training(&self) -> bool {
        self.training
    }
    fn train(&mut self) {
        self.training = true;
        self.neuron.set_cell_training(true);
    }
    fn eval(&mut self) {
        self.training = false;
        self.neuron.set_cell_training(false);
    }

    fn try_forward_mean(&self, input: &Tensor, axis: isize) -> Option<Result<Tensor>> {
        use crate::nn::StepMode;
        if self.is_rate() || input.ndim() < 2 {
            return None;
        }
        let time = match self.mode {
            StepMode::TimeMajor => 0,
            StepMode::BatchFirst => 1,
            StepMode::TimeLast => input.ndim() - 1,
            StepMode::Single => return None,
        } as isize;
        (axis == time || axis == time - input.ndim() as isize)
            .then(|| self.run(input, None, &Output::Rate))
    }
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
        self.run(input, None, &self.output)
    }

    fn forward_with_state(&self, input: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(input, Some(state), &self.output)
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
        !STREAM && self.mode != crate::nn::StepMode::Single
    }
}
