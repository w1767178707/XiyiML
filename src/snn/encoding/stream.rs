use super::{Latency, invalid, weighted_phase};
use crate::{
    Result, Tensor,
    func::FunctionalState,
    nn::{Module, StepMode, TemporalMemory},
    random::RngState,
};
use std::cell::RefCell;

/// A custom period generator returns a time-major tensor from one sample.
pub trait Period: std::fmt::Debug {
    fn encode_period(&self, sample: &Tensor, steps: usize) -> Result<Tensor>;
}

/// The first sample supplies the complete [period,...] spike sequence.
/// StatefulEncoder caches and cycles it until reset_net clears the stream.
#[derive(Debug, Clone, Copy)]
pub struct Periodic;
impl Period for Periodic {
    fn encode_period(&self, period: &Tensor, steps: usize) -> Result<Tensor> {
        if period.shape().first() != Some(&steps) || period.numel() == 0 {
            return Err(invalid());
        }
        Ok(period.clone())
    }
}

impl Period for Latency {
    fn encode_period(&self, x: &Tensor, steps: usize) -> Result<Tensor> {
        self.encode(x, steps)
    }
}
#[derive(Debug, Clone, Copy)]
pub struct WeightedPhase;
impl Period for WeightedPhase {
    fn encode_period(&self, x: &Tensor, steps: usize) -> Result<Tensor> {
        weighted_phase(x, steps)
    }
}

#[derive(Debug, Clone)]
pub struct EncoderState {
    pub period: Tensor,
    pub position: usize,
}

#[derive(Debug)]
pub struct StatefulEncoder<E> {
    pub encoder: E,
    steps: usize,
    mode: StepMode,
    memory: RefCell<Option<EncoderState>>,
}
impl<E: Period> StatefulEncoder<E> {
    pub fn new(encoder: E, steps: usize) -> Result<Self> {
        if steps == 0 {
            return Err(invalid());
        }
        Ok(Self {
            encoder,
            steps,
            mode: StepMode::Single,
            memory: RefCell::new(None),
        })
    }
    pub fn state(&self) -> Option<EncoderState> {
        self.memory.borrow().clone()
    }
    pub fn reset(&self) {
        self.memory.replace(None);
    }
    pub fn detach_state(&self) {
        if let Some(state) = self.memory.borrow_mut().as_mut() {
            state.period = state.period.detach();
        }
    }
    /// The first sample fixes the period until reset. Later calls may omit the sample.
    pub fn encode_with_state(
        &self,
        sample: Option<&Tensor>,
        frames: usize,
        prior: Option<&EncoderState>,
    ) -> Result<(Tensor, EncoderState)> {
        if frames == 0 {
            return Err(invalid());
        }
        let (period, pos) = match prior {
            Some(s) => (s.period.clone(), s.position),
            None => (
                self.encoder
                    .encode_period(sample.ok_or_else(invalid)?, self.steps)?,
                0,
            ),
        };
        if period.shape().first() != Some(&self.steps)
            || pos >= self.steps
            || period.numel() == 0
            || frames
                .checked_mul(period.numel() / self.steps)
                .is_none_or(|n| n > isize::MAX as usize / 8)
        {
            return Err(invalid());
        }
        let y = if frames <= self.steps - pos {
            period.narrow(0, pos, frames)?
        } else {
            let mut index = Vec::new();
            index.try_reserve_exact(frames).map_err(|_| invalid())?;
            index.extend((0..frames).map(|i| (pos + i) % self.steps));
            period.index_select(0, &index)?
        };
        Ok((
            y,
            EncoderState {
                period,
                position: (pos + frames) % self.steps,
            },
        ))
    }
    pub fn single_step(&self, sample: Option<&Tensor>) -> Result<Tensor> {
        self.multi_step(sample, 1)?.squeeze(Some(0))
    }
    pub fn multi_step(&self, sample: Option<&Tensor>, frames: usize) -> Result<Tensor> {
        let (y, state) = self.encode_with_state(sample, frames, self.state().as_ref())?;
        self.memory.replace(Some(state));
        Ok(y)
    }
    fn run(&self, x: &Tensor, stream: bool) -> Result<Tensor> {
        let axis = match self.mode {
            StepMode::Single => None,
            StepMode::TimeMajor => Some(0),
            StepMode::BatchFirst => Some(1),
            StepMode::TimeLast => Some(x.ndim().checked_sub(1).ok_or_else(invalid)?),
        };
        let frames = match axis {
            Some(axis) => *x
                .shape()
                .get(axis)
                .filter(|&&n| n > 0)
                .ok_or_else(invalid)?,
            None => 1,
        };
        let prior = if stream { self.state() } else { None };
        let first = match axis {
            Some(a) if prior.is_none() => x.select(a as isize, 0)?,
            _ => x.clone(),
        };
        let (y, carry) = self.encode_with_state(Some(&first), frames, prior.as_ref())?;
        let output = match self.mode {
            StepMode::Single => y.squeeze(Some(0))?,
            StepMode::TimeMajor => y,
            StepMode::TimeLast => y.movedim(&[0], &[-1])?,
            StepMode::BatchFirst => y.transpose(0, 1)?,
        };
        if stream {
            self.memory.replace(Some(carry));
        }
        Ok(output)
    }
}
impl<E: Period> TemporalMemory for StatefulEncoder<E> {
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        Ok(vec![crate::nn::MemorySlot::from_cell(
            "period",
            &self.memory,
        )])
    }
    fn reset_memory(&self) {
        self.reset();
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach_state();
        Ok(())
    }
}
impl<E: Period> Module for StatefulEncoder<E> {
    fn forward_frames_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        let first = x.select(0, 0)?;
        Ok(self.encode_with_state(Some(&first), x.shape()[0], None)?.0)
    }
    fn temporal_memory(&self) -> Option<&dyn TemporalMemory> {
        Some(self)
    }
    fn step_mode(&self) -> Option<StepMode> {
        Some(self.mode)
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        self.mode = mode;
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, true)
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, false)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

/// Stateless mappings operate on all input elements, with no cached encoding.
#[derive(Debug)]
pub struct StatelessEncoder<M> {
    pub encoder: M,
    mode: StepMode,
}
impl<M: Module> StatelessEncoder<M> {
    pub fn new(encoder: M) -> Self {
        Self {
            encoder,
            mode: StepMode::Single,
        }
    }
}
impl<M: Module> Module for StatelessEncoder<M> {
    fn temporal_memory(&self) -> Option<&dyn TemporalMemory> {
        self.encoder.temporal_memory()
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.encoder.named_children()
    }
    fn step_mode(&self) -> Option<StepMode> {
        Some(self.mode)
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        self.mode = mode;
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.encoder.forward(x)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.encoder.forward_with_state(x, s)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.encoder.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.encoder.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.encoder.named_buffers()
    }
    fn train(&mut self) {
        self.encoder.train();
    }
    fn eval(&mut self) {
        self.encoder.eval();
    }
    fn is_training(&self) -> bool {
        self.encoder.is_training()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.encoder.rng_states()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.encoder.load_rng_states(s)
    }
}
