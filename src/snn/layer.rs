//! Default module forwards start fresh with [batch, time, ...]. Streaming methods take [time, batch, ...].
use crate::{
    DType, Error, Result, Tensor,
    func::FunctionalState,
    nn::{self, Module},
    random::{Rng, RngState},
};
use std::{cell::RefCell, collections::BTreeMap};

/// Mode-aware conversion between counts and binary event slots. Use
/// [SpikeCountToBinary] and [TemporalBinSum] to select a direction.
#[derive(Clone, Copy, Debug)]
pub struct SlotCoding<const EXPAND: bool> {
    slots: usize,
    layout: StepMode,
    training: bool,
    always: bool,
}

/// Expand [time, batch, ...] integer counts to consecutive binary slots in evaluation.
pub type SpikeCountToBinary = SlotCoding<true>;
/// Sum consecutive slots back into counts in evaluation. A partial bin is zero padded.
pub type TemporalBinSum = SlotCoding<false>;

impl<const EXPAND: bool> SlotCoding<EXPAND> {
    /// Training defaults to an identity, matching SpikingJelly's module API.
    pub fn new(slots: usize) -> Result<Self> {
        if slots == 0 {
            return Err(invalid("expected a positive number of event slots"));
        }
        Ok(Self {
            slots,
            layout: StepMode::TimeMajor,
            training: true,
            always: false,
        })
    }

    /// Enable conversion during training as well as evaluation.
    pub fn always_convert(mut self, enabled: bool) -> Self {
        self.always = enabled;
        self
    }

    pub fn num_slots(&self) -> usize {
        self.slots
    }

    fn convert(&self, x: &Tensor, mode: StepMode) -> Result<Tensor> {
        let Some(op) = self.operation() else {
            return Ok(x.clone());
        };
        with_time_axis(mode, 0, x, |t| op.forward(t))
    }

    /// The stateless operation selected by the current module mode.
    pub fn operation(&self) -> Option<super::functional::SpikeCoding> {
        use super::functional::SpikeCoding;
        (self.always || !self.training).then_some(if EXPAND {
            SpikeCoding::ToBinary { slots: self.slots }
        } else {
            SpikeCoding::BinSum { slots: self.slots }
        })
    }
}

impl<const EXPAND: bool> Module for SlotCoding<EXPAND> {
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn step_mode(&self) -> Option<StepMode> {
        Some(self.layout)
    }
    fn supports_step_mode(&self, mode: StepMode) -> bool {
        mode != StepMode::Single
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        if self.supports_step_mode(mode) {
            self.layout = mode;
        }
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.convert(x, self.layout)
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn forward_frames_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.convert(x, StepMode::TimeMajor)
    }
}

fn invalid(why: &str) -> Error {
    Error::InvalidArgument(why.into())
}
fn shape(why: &str) -> Error {
    Error::InvalidShape(why.into())
}
fn sequence(x: &Tensor) -> Result<Vec<usize>> {
    let s = x.shape();
    if s.len() < 2 || s.contains(&0) {
        return Err(shape("expected nonempty sequence with time and batch axes"));
    }
    Ok(s)
}
fn same_frame(value: &Tensor, expected: &[usize], dtype: DType) -> Result<()> {
    if value.shape() != expected || value.dtype() != dtype {
        return Err(shape("state shape or dtype differs from a sequence frame"));
    }
    Ok(())
}
fn apply(m: &dyn Module, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
    match state {
        Some(s) => m.forward_with_state(x, s),
        None => m.forward(x),
    }
}
macro_rules! tensor_stream {
    () => {
        pub fn state(&self) -> Option<Tensor> {
            self.memory.borrow().clone()
        }
        pub fn reset(&self) {
            self.memory.replace(None);
        }
        pub fn detach_state(&self) {
            self.memory.replace(self.state().map(|s| s.detach()));
        }
        pub fn single_step_with_state(
            &self,
            input: &Tensor,
            state: Option<&Tensor>,
        ) -> Result<(Tensor, Tensor)> {
            let (x, final_state) = self.multi_step_with_state(&input.unsqueeze(0)?, state)?;
            Ok((x.squeeze(Some(0))?, final_state))
        }
        pub fn multi_step(&self, input: &Tensor) -> Result<Tensor> {
            let (y, state) = self.multi_step_with_state(input, self.state().as_ref())?;
            self.memory.replace(Some(state));
            Ok(y)
        }
        pub fn single_step(&self, input: &Tensor) -> Result<Tensor> {
            self.multi_step(&input.unsqueeze(0)?)?.squeeze(Some(0))
        }
    };
}
pub(super) fn with_time_axis(
    mode: StepMode,
    axis: isize,
    x: &Tensor,
    apply: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let source = match mode {
        StepMode::Single => return apply(&x.unsqueeze(axis)?)?.squeeze(Some(axis)),
        StepMode::BatchFirst => 1,
        StepMode::TimeMajor => 0,
        StepMode::TimeLast => -1,
    };
    sequence(x)?;
    if source == axis {
        return apply(x);
    }
    apply(&x.movedim(&[source], &[axis])?)?.movedim(&[axis], &[source])
}

mod attention;
mod cross_attention;
mod feedback;
mod regularization;
mod standardized;
mod step_graph;
pub use step_graph::{FrameBatchNorm2d, SequenceSteps};
pub(super) use step_graph::{LifStep, stack_frames};
mod synapse;
pub use attention::{MultiDimensionalAttention, TemporalWiseAttention};
pub use cross_attention::{SpikingCrossAttention, SpikingCrossAttentionConfig};
pub use feedback::{FeedbackCell, Recurrent, RecurrentState};
pub use regularization::{DropConnectLinear, Dropout};
pub use standardized::{WeightStandardized, WsConv2d, WsLinear};
pub use synapse::{NeuNorm, SynapseFilter};

/// Print the shape without materializing tensor data or inserting a graph node.
#[derive(Debug)]
pub struct PrintShapeModule(pub String);
impl Default for PrintShapeModule {
    fn default() -> Self {
        Self("PrintShapeModule".into())
    }
}
impl Module for PrintShapeModule {
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        eprintln!("{} shape={:?}", self.0, x.shape());
        Ok(x.clone())
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
}

/// Fold independent frames into a single batch or call the same module in order.
#[derive(Debug)]
pub struct FrameMap<M, const FOLD: bool, const LAST: bool = false> {
    pub module: M,
}
pub type SeqToAnn<M> = FrameMap<M, true>;
pub type MultiStep<M> = FrameMap<M, false>;
pub type TLastMultiStep<M> = FrameMap<M, false, true>;
pub type TLastSeqToAnn<M> = FrameMap<M, true, true>;

impl<M: Module, const FOLD: bool, const LAST: bool> FrameMap<M, FOLD, LAST> {
    pub fn new(mut module: M) -> Self {
        if !FOLD {
            module.set_step_mode(StepMode::Single);
        }
        Self { module }
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.module.forward(x)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None, true)
    }
    fn run(
        &self,
        x: &Tensor,
        state: Option<&FunctionalState<'_>>,
        time_first: bool,
    ) -> Result<Tensor> {
        let mode = if LAST {
            StepMode::TimeLast
        } else if time_first {
            StepMode::TimeMajor
        } else {
            StepMode::BatchFirst
        };
        run_frames(&self.module, x, state, mode, FOLD)
    }
}

pub use nn::StepMode;

/// Select a sequence layout at runtime. Ordered execution preserves dependencies between frames.
#[derive(Debug)]
pub struct StepModeContainer<M> {
    pub module: M,
    pub stateful: bool,
    pub step_mode: StepMode,
}

impl<M: Module> StepModeContainer<M> {
    pub fn new(mut module: M, stateful: bool, step_mode: StepMode) -> Self {
        if stateful {
            module.set_step_mode(StepMode::Single);
        }
        Self {
            module,
            stateful,
            step_mode,
        }
    }
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        run_frames(&self.module, x, state, self.step_mode, !self.stateful)
    }
}

fn run_frames(
    module: &dyn Module,
    x: &Tensor,
    state: Option<&FunctionalState<'_>>,
    mode: StepMode,
    fold: bool,
) -> Result<Tensor> {
    if mode == StepMode::Single {
        return apply(module, x, state);
    }
    let last = mode == StepMode::TimeLast;
    let time_first = mode == StepMode::TimeMajor;
    let s = sequence(x)?;
    if !fold && let Some(state) = state {
        return with_time_axis(mode, 0, x, |t| {
            let y = module.forward_frames_with_state(t, state)?;
            if y.shape().get(..2) != t.shape().get(..2) {
                return Err(shape("frame module must preserve time and batch axes"));
            }
            Ok(y)
        });
    }
    let forward = |frame: &Tensor| apply(module, frame, state);
    if last && fold {
        super::functional::t_last_seq_to_ann_forward(x, forward)
    } else if fold {
        super::functional::seq_to_ann_forward(x, forward)
    } else {
        let axis = if last {
            s.len() - 1
        } else {
            usize::from(!time_first)
        };
        let batch = s[usize::from(axis == 0)];
        super::functional::map_frames(x, axis, last, |frame| {
            let y = forward(frame)?;
            if y.shape().first() != Some(&batch) {
                return Err(shape("frame module must preserve the batch axis"));
            }
            Ok(y)
        })
    }
}

macro_rules! delegate_module_state {
    () => {
        fn temporal_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
            self.module.temporal_memory()
        }
        fn parameters(&self) -> Vec<Tensor> {
            self.module.parameters()
        }
        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            self.module.named_parameters()
        }
        fn named_buffers(&self) -> Vec<(String, Tensor)> {
            self.module.named_buffers()
        }
        fn named_children(&self) -> Vec<(String, &dyn Module)> {
            self.module.named_children()
        }
        fn validate_initialized(&self) -> Result<()> {
            self.module.validate_initialized()
        }
        fn apply_dtype_preference(&self, d: DType) -> Result<()> {
            self.module.apply_dtype_preference(d)
        }
        fn validate_state_dict(&self, s: &BTreeMap<String, Tensor>) -> Result<()> {
            self.module.validate_state_dict(s)
        }
        fn rng_states(&self) -> Vec<(String, RngState)> {
            self.module.rng_states()
        }
        fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
            self.module.load_rng_states(s)
        }
        fn named_mode_states(&self) -> Vec<(String, bool)> {
            self.module.named_mode_states()
        }
        fn load_mode_states(&mut self, s: &[(String, bool)]) -> Result<()> {
            self.module.load_mode_states(s)
        }
        fn train(&mut self) {
            self.module.train()
        }
        fn eval(&mut self) {
            self.module.eval()
        }
        fn is_training(&self) -> bool {
            self.module.is_training()
        }
        fn training_process_group(&self) -> Option<&nn::CpuProcessGroup> {
            self.module.training_process_group()
        }
        fn synchronize_training_gradients(&self) -> Result<()> {
            self.module.synchronize_training_gradients()
        }
    };
}
pub(super) use delegate_module_state;

impl<M: Module, const FOLD: bool, const LAST: bool> Module for FrameMap<M, FOLD, LAST> {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None, false)
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(state), false)
    }

    fn reusable_inference_replica(&self) -> bool {
        self.module.reusable_inference_replica()
    }
    delegate_module_state!();
}

impl<M: Module> Module for StepModeContainer<M> {
    fn forward_frames_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        run_frames(
            &self.module,
            x,
            Some(s),
            StepMode::TimeMajor,
            !self.stateful,
        )
    }
    fn step_mode(&self) -> Option<StepMode> {
        Some(self.step_mode)
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        self.step_mode = mode;
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(state))
    }
    fn reusable_inference_replica(&self) -> bool {
        self.module.reusable_inference_replica()
    }
    delegate_module_state!();
}

macro_rules! threshold_batch_norm {
    ($ctor:ident,$norm:ident) => {
        /// Normalize over time and batch with affine scale initialized to alpha * threshold.
        pub fn $ctor(
            channels: usize,
            alpha: f64,
            v_threshold: f64,
            eps: f64,
            momentum: Option<f64>,
        ) -> Result<SeqToAnn<nn::$norm>> {
            let scale = alpha * v_threshold;
            if !scale.is_finite() {
                return Err(invalid("nonfinite threshold-dependent scale"));
            }
            let norm = nn::$norm::with_momentum(channels, eps, momentum)?;
            norm.weight.assign(&vec![scale; channels])?;
            Ok(SeqToAnn::new(norm))
        }
    };
}
threshold_batch_norm!(threshold_batch_norm1d, BatchNorm1d);
threshold_batch_norm!(threshold_batch_norm2d, BatchNorm2d);
threshold_batch_norm!(threshold_batch_norm3d, BatchNorm3d);

/// Non-overlapping groups along the last dimension. An incomplete trailing group is dropped.
#[derive(Debug)]
pub struct VotingLayer(usize);
impl VotingLayer {
    pub fn group_size(&self) -> usize {
        self.0
    }

    pub fn new(size: usize) -> Result<Self> {
        if size == 0 {
            return Err(invalid("voting group must be positive"));
        }
        Ok(Self(size))
    }
}
impl Module for VotingLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut dims = x.shape();
        let n = dims
            .pop()
            .ok_or_else(|| shape("voting requires a feature axis"))?;
        if n < self.0 || !x.dtype().is_floating() {
            return Err(shape("voting requires at least one floating group"));
        }
        let groups = n / self.0;
        let x = x.narrow(dims.len(), 0, groups * self.0)?;
        dims.extend([groups, self.0]);
        x.reshape(&dims)?.mean_dim(-1, false)
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

/// Causal zero-padded shift on axis zero.
pub fn delay(x: &Tensor, steps: usize) -> Result<Tensor> {
    let mut s = x.shape();
    if s.is_empty() || s.contains(&0) {
        return Err(shape("delay requires a nonempty time axis"));
    }
    if steps == 0 {
        return Ok(x.clone());
    }
    let n = s[0];
    s[0] = steps.min(n);
    let pad = Tensor::full(&s, 0., x.dtype())?;
    Tensor::concat(&[pad, x.narrow(0, 0, n - s[0])?], 0)
}

#[derive(Debug)]
pub struct Delay {
    mode: StepMode,
    steps: usize,
    memory: RefCell<Option<Tensor>>,
}
impl Delay {
    pub fn new(steps: usize) -> Self {
        Self {
            steps,
            mode: StepMode::BatchFirst,
            memory: RefCell::new(None),
        }
    }
    pub fn delay_steps(&self) -> usize {
        self.steps
    }
    tensor_stream!();
    /// State contains at most delay_steps past frames, oldest first.
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        state: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let s = x.shape();
        if s.is_empty() || s.contains(&0) {
            return Err(shape("delay requires a nonempty time axis"));
        }
        let (joined, prior) = if let Some(h) = state {
            let sh = h.shape();
            if sh.len() != s.len()
                || sh[0] > self.steps
                || sh[1..] != s[1..]
                || x.dtype() != h.dtype()
            {
                return Err(shape(
                    "delay history must match frame shape, dtype and queue length",
                ));
            }
            (Tensor::concat(&[h.clone(), x.clone()], 0)?, sh[0])
        } else {
            (x.clone(), 0)
        };
        let missing = (self.steps - prior).min(s[0]);
        let actual = joined.narrow(0, 0, s[0] - missing)?;
        let output = if missing == 0 {
            actual
        } else {
            let mut pad = s.clone();
            pad[0] = missing;
            Tensor::concat(&[Tensor::full(&pad, 0., x.dtype())?, actual], 0)?
        };
        let len = joined.shape()[0];
        let keep = len.min(self.steps);
        let last = joined.narrow(0, len - keep, keep)?.copy();
        Ok((output, last))
    }
    fn fresh(&self, x: &Tensor, _: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        delay(x, self.steps)
    }
}
impl Module for Delay {
    sequence_module!(0);
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

impl nn::TemporalMemory for Delay {
    stream_memory!(memory, "queue");
}
