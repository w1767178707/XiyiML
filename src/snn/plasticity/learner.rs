use super::super::monitor::{Capture, Monitor, Monitored};
use super::{LearningRule, Stdp, StdpState, invalid, shape};
use crate::{Result, Tensor, nn::Module};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepMode {
    /// One frame per call, usually batch by channel.
    Single,
    /// Time before batch.
    TimeMajor,
    /// Batch before time, as in SpikingLayer.
    BatchFirst,
}

/// Collect presynaptic inputs and postsynaptic outputs until step succeeds.
/// Dropping this handle also disables its wrappers.
#[derive(Debug)]
pub struct StdpLearner {
    rule: Stdp,
    mode: StepMode,
    input: Monitor,
    output: Monitor,
    closed: bool,
}
impl StdpLearner {
    pub fn new(rule: Stdp, mode: StepMode) -> Result<Self> {
        let input = Monitor::with_capture(
            usize::MAX,
            Capture {
                inputs: true,
                ..Capture::STATISTICS_ONLY
            },
        )?;
        let output = Monitor::with_capture(
            usize::MAX,
            Capture {
                outputs: true,
                ..Capture::STATISTICS_ONLY
            },
        )?;
        Ok(Self {
            rule,
            mode,
            input,
            output,
            closed: false,
        })
    }
    fn check_open(&self) -> Result<()> {
        if self.closed {
            return Err(invalid("plasticity learner is closed"));
        }
        Ok(())
    }
    pub fn wrap_input<M: Module>(&self, synapse: M) -> Result<Monitored<M>> {
        self.check_open()?;
        if !synapse
            .parameters()
            .iter()
            .any(|p| p.id() == self.rule.weight().id())
        {
            return Err(invalid(
                "monitored synapse does not own the selected weight",
            ));
        }
        Ok(self.input.wrap("pre", synapse))
    }
    pub fn wrap_output<M: Module>(&self, neuron: M) -> Result<Monitored<M>> {
        self.check_open()?;
        Ok(self.output.wrap("post", neuron))
    }
    /// Record detached copies when the observed layers cannot be wrapped.
    pub fn observe(&self, pre: &Tensor, post: &Tensor) -> Result<()> {
        self.check_open()?;
        if self.is_enabled() {
            self.input.capture("pre", pre, |x| Ok((x.clone(), None)))?;
            self.output
                .capture("post", post, |x| Ok((x.clone(), None)))?;
        }
        Ok(())
    }
    pub fn pending(&self) -> (usize, usize) {
        (self.input.len(), self.output.len())
    }
    pub fn weight(&self) -> &Tensor {
        self.rule.weight()
    }
    pub fn state(&self) -> Option<StdpState> {
        self.rule.state()
    }
    pub fn is_enabled(&self) -> bool {
        self.input.is_enabled()
    }
    pub fn enable(&self) -> Result<()> {
        self.check_open()?;
        self.input.enable();
        self.output.enable();
        Ok(())
    }
    pub fn disable(&self) {
        self.input.disable();
        self.output.disable();
    }
    pub fn clear_records(&self) {
        self.input.clear();
        self.output.clear();
    }
    pub fn reset(&mut self) {
        self.clear_records();
        self.rule.reset();
    }
    pub fn close(&mut self) {
        self.disable();
        self.reset();
        self.closed = true;
    }
    fn sequence(&self, x: Tensor) -> Result<Tensor> {
        match self.mode {
            StepMode::Single
                if x.ndim() == 1
                    && self.rule.weight.ndim() == 2
                    && matches!(self.rule.config.rule, LearningRule::Mstdpet { .. }) =>
            {
                x.unsqueeze(0)?.unsqueeze(0)
            }
            StepMode::Single => x.unsqueeze(0),
            StepMode::TimeMajor => Ok(x),
            StepMode::BatchFirst => x.transpose(0, 1),
        }
    }
    /// Consume recorded pairs in order. With on_grad, subtract the scaled update
    /// from the existing gradient. Otherwise return the scaled update.
    /// A recorded zero-length STDP sequence contributes zero without
    /// initializing or advancing traces.
    pub fn step(
        &mut self,
        reward: Option<&Tensor>,
        on_grad: bool,
        scale: f64,
    ) -> Result<Option<Tensor>> {
        self.check_open()?;
        let (a, b) = self.pending();
        if a != b {
            return Err(shape("pre/post monitor counts differ"));
        }
        if a == 0 {
            return Ok(None);
        }
        if !scale.is_finite() {
            return Err(invalid("nonfinite plasticity scale"));
        }
        if self.rule.config.rule != LearningRule::Stdp && a != 1 {
            return Err(invalid(
                "reward requires one recorded frame or sequence per step",
            ));
        }
        let mut carry = self.rule.state();
        let mut total = None::<Tensor>;
        for (input, output) in self.input.records().into_iter().zip(self.output.records()) {
            let pre = self.sequence(input.input.ok_or_else(|| invalid("missing input"))?)?;
            let post = self.sequence(output.output.ok_or_else(|| invalid("missing output"))?)?;
            let delta = if self.mode != StepMode::Single
                && self.rule.config.rule == LearningRule::Stdp
                && pre.shape().first() == Some(&0)
            {
                let w = self.rule.weight();
                if reward.is_some()
                    || !pre.dtype().is_floating()
                    || !post.dtype().is_floating()
                    || !self
                        .rule
                        .layout
                        .matching_axes(&w.shape(), &pre.shape(), &post.shape())
                {
                    return Err(invalid("invalid empty STDP sequence"));
                }
                Tensor::full(&w.shape(), 0., w.dtype())?
            } else {
                let (delta, next) =
                    self.rule
                        .multi_step_with_state(&pre, &post, reward, carry.as_ref())?;
                carry = Some(next);
                delta
            };
            let delta = if scale == 1. {
                delta
            } else {
                delta.scale(scale)?
            };
            total = Some(if let Some(previous) = total {
                previous.add(&delta)?
            } else {
                delta
            });
        }
        let total = total.ok_or_else(|| invalid("missing spike pair"))?;
        if on_grad {
            self.rule.accumulate_grad(&total, 1.)?;
        } else {
            super::finite(&total.data())?;
        }
        self.rule.state = carry;
        self.clear_records();
        Ok((!on_grad).then_some(total))
    }
}
impl Drop for StdpLearner {
    fn drop(&mut self) {
        self.close();
    }
}
