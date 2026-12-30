//! Pure tensor step functions with explicit or managed recurrent state.
mod portable;
use super::{SpikingCell, functional::chunk_forward, layer::FeedbackCell, storage_scalar};
pub use crate::flex_callback;
use crate::{DType, Error, Result, Tensor, func::FunctionalState, is_grad_enabled, nn::Module};
pub use portable::{
    Expression, FlexExpression, FlexProgram, FlexTensor, FlexValue, PortableFlex, TensorPredicate,
    TensorSymbol, flex_if, flex_read, flex_repeat, flex_while, flex_write,
};
use std::{array, cell::RefCell, fmt};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

pub type Step<const N: usize, const P: usize> =
    fn(&Tensor, [&Tensor; N], [&Tensor; P]) -> Result<(Tensor, [Tensor; N])>;

pub type Core<const N: usize, const P: usize, const I: usize, const O: usize> =
    fn([&Tensor; I], [&Tensor; N], [&Tensor; P]) -> Result<([Tensor; O], [Tensor; N])>;

type Kernel<const N: usize, const P: usize, const I: usize, const O: usize> =
    dyn Fn([&Tensor; I], [&Tensor; N], [&Tensor; P]) -> Result<([Tensor; O], [Tensor; N])>;

#[derive(Debug)]
struct Static {
    name: String,
    tensor: Tensor,
    parameter: bool,
}

/// N states, P registered tensors, I input channels and O output channels.
/// Extra channels occupy the last axis only when their count exceeds one.
/// A step must be pure. It receives the current frame, prior state and static
/// tensors in registration order, and returns outputs followed by next state.
pub struct FlexSn<const N: usize, const P: usize, const I: usize = 1, const O: usize = 1> {
    mode: crate::nn::StepMode,
    initial: [f64; N],
    statics: [Static; P],
    step: Box<Kernel<N, P, I, O>>,
    memory: RefCell<Option<[Tensor; N]>>,
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> fmt::Debug
    for FlexSn<N, P, I, O>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FlexSn")
            .field("initial", &self.initial)
            .field("statics", &self.statics)
            .field("inputs", &I)
            .field("outputs", &O)
            .finish_non_exhaustive()
    }
}

fn assemble<T, const N: usize>(f: impl FnMut(usize) -> Result<T>) -> Result<[T; N]> {
    (0..N)
        .map(f)
        .collect::<Result<Vec<T>>>()?
        .try_into()
        .map_err(|_| invalid("invalid FlexSn arity"))
}

const WINDOW: usize = 8;

// A select VJP scatters into its entire parent. Balanced subviews reduce the
// total scatter volume from quadratic to O(T log T) without cutting gradients.
fn partition<const I: usize>(
    inputs: &[Tensor; I],
    steps: usize,
    windows: &mut Vec<[Tensor; I]>,
) -> Result<()> {
    let left = steps.div_ceil(WINDOW) / 2 * WINDOW;
    for (start, len) in [(0, left), (left, steps - left)] {
        let part = assemble(|i| inputs[i].narrow(0, start, len))?;
        if len > WINDOW {
            partition(&part, len, windows)?;
        } else {
            windows.push(part);
        }
    }
    Ok(())
}

impl<const N: usize, const P: usize> FlexSn<N, P> {
    /// Registered leaves requiring gradients become parameters. Other leaves are persistent buffers.
    pub fn new(initial: [f64; N], statics: [(&str, Tensor); P], step: Step<N, P>) -> Result<Self> {
        Self::build(
            initial,
            statics,
            Box::new(move |[x], state, params| {
                let (y, next) = step(x, state, params)?;
                Ok(([y], next))
            }),
        )
    }
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> FlexSn<N, P, I, O> {
    pub fn from_core(
        initial: [f64; N],
        statics: [(&str, Tensor); P],
        core: Core<N, P, I, O>,
    ) -> Result<Self> {
        Self::build(initial, statics, Box::new(core))
    }

    fn build(
        initial: [f64; N],
        statics: [(&str, Tensor); P],
        step: Box<Kernel<N, P, I, O>>,
    ) -> Result<Self> {
        if I == 0 || O == 0 || initial.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "FlexSn requires inputs, outputs and finite initial values",
            ));
        }
        for (i, (name, tensor)) in statics.iter().enumerate() {
            if name.trim().is_empty()
                || name.contains(['.', '\0'])
                || *name == "__metadata__"
                || statics[..i].iter().any(|(other, _)| other == name)
                || !tensor.is_leaf()
                || tensor.numel() == 0
            {
                return Err(invalid(
                    "FlexSn static tensors need unique names and nonempty leaves",
                ));
            }
        }
        Ok(Self {
            initial,
            statics: statics.map(|(name, tensor)| Static {
                name: name.into(),
                parameter: tensor.requires_grad(),
                tensor,
            }),
            step,
            mode: crate::nn::StepMode::BatchFirst,
            memory: RefCell::new(None),
        })
    }

    pub fn state(&self) -> Option<[Tensor; N]> {
        self.memory.borrow().clone()
    }

    pub fn reset(&self) {
        self.memory.take();
    }

    pub fn detach_state(&self) {
        if let Some(state) = self.memory.borrow_mut().as_mut() {
            for t in state {
                *t = t.detach();
            }
        }
    }

    fn registered(&self, parameter: bool) -> Vec<(String, Tensor)> {
        self.statics
            .iter()
            .filter(|s| s.parameter == parameter)
            .map(|s| (s.name.clone(), s.tensor.clone()))
            .collect()
    }

    fn resolve(&self, state: Option<&FunctionalState<'_>>) -> Result<[Tensor; P]> {
        match state {
            Some(state) => assemble(|i| state.get(&self.statics[i].name).cloned()),
            None => Ok(self.statics.each_ref().map(|s| s.tensor.clone())),
        }
    }

    fn split(input: &Tensor) -> Result<[Tensor; I]> {
        if I == 1 {
            return Ok(array::from_fn(|_| input.clone()));
        }
        if input.shape().last() != Some(&I) {
            return Err(invalid("FlexSn expected input channels on the final axis"));
        }
        assemble(|i| input.select(-1, i as isize))
    }

    fn combine(outputs: [Tensor; O]) -> Result<Tensor> {
        if O == 1 {
            Ok(outputs[0].clone())
        } else {
            Tensor::stack(&outputs, outputs[0].ndim())
        }
    }

    fn start(
        &self,
        shape: &[usize],
        dtype: DType,
        initial: Option<&[Tensor; N]>,
    ) -> Result<[Tensor; N]> {
        if !dtype.is_floating() || shape.contains(&0) {
            return Err(invalid("FlexSn expects a nonempty floating frame"));
        }
        if let Some(state) = initial {
            if state
                .iter()
                .any(|t| t.dtype() != dtype || t.shape() != shape)
            {
                return Err(invalid("FlexSn state shape or dtype differs from frame"));
            }
            return Ok(state.clone());
        }
        assemble(|i| {
            if !storage_scalar(self.initial[i], dtype).is_finite() {
                return Err(invalid("initial state overflows input dtype"));
            }
            Tensor::full(shape, self.initial[i], dtype)
        })
    }

    fn advance(
        &self,
        input: [&Tensor; I],
        prior: &[Tensor; N],
        statics: &[Tensor; P],
    ) -> Result<([Tensor; O], [Tensor; N])> {
        let (out, next) = (self.step)(input, prior.each_ref(), statics.each_ref())?;
        let shape = input[0].shape();
        if out
            .iter()
            .chain(&next)
            .any(|t| t.dtype() != input[0].dtype() || t.shape() != shape)
        {
            return Err(invalid(
                "FlexSn step outputs and states must preserve frame shape and dtype",
            ));
        }
        Ok((out, next))
    }

    fn step_with(
        &self,
        input: &Tensor,
        initial: Option<&[Tensor; N]>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, [Tensor; N])> {
        let x = Self::split(input)?;
        let prior = self.start(&x[0].shape(), input.dtype(), initial)?;
        let (out, next) = self.advance(x.each_ref(), &prior, &self.resolve(state)?)?;
        Ok((Self::combine(out)?, next))
    }

    fn scan(
        &self,
        input: &Tensor,
        initial: Option<&[Tensor; N]>,
        state: Option<&FunctionalState<'_>>,
        trace: bool,
    ) -> Result<(Tensor, [Tensor; N])> {
        let inputs = Self::split(input)?;
        let shape = inputs[0].shape();
        let Some((&steps, frame)) = shape.split_first() else {
            return Err(invalid("FlexSn sequence needs a time axis"));
        };
        if steps == 0 {
            return Err(invalid("FlexSn sequence cannot be empty"));
        }
        let mut prior = self.start(frame, input.dtype(), initial)?;
        let constants = self.resolve(state)?;
        let mut out: [Vec<Tensor>; O] = array::from_fn(|_| Vec::with_capacity(steps));
        let mut traces: Option<[Vec<Tensor>; N]> =
            trace.then(|| array::from_fn(|_| Vec::with_capacity(steps)));
        let mut windows = Vec::new();
        if steps > WINDOW && input.requires_grad() && is_grad_enabled() {
            partition(&inputs, steps, &mut windows)?;
        }
        let mut x = inputs.clone();
        for t in 0..steps {
            let (series, index) = if windows.is_empty() {
                (&inputs, t)
            } else {
                (&windows[t / WINDOW], t % WINDOW)
            };
            for (frame, sequence) in x.iter_mut().zip(series) {
                *frame = sequence.select(0, index as isize)?;
            }
            let (values, next) = self.advance(x.each_ref(), &prior, &constants)?;
            for (seq, y) in out.iter_mut().zip(values) {
                seq.push(y);
            }
            if let Some(traces) = &mut traces {
                for (seq, s) in traces.iter_mut().zip(&next) {
                    seq.push(s.clone());
                }
            }
            prior = next;
        }
        let output = Self::combine(assemble(|i| Tensor::stack(&out[i], 0))?)?;
        let states = if let Some(seqs) = traces {
            assemble(|i| Tensor::stack(&seqs[i], 0))?
        } else {
            prior
        };
        Ok((output, states))
    }

    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.step_with(x, initial, None)
    }

    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.scan(x, initial, None, false)
    }

    /// Return time-major outputs and post-step state trajectories without mutating the stream.
    pub fn multi_step_trace(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.scan(x, initial, None, true)
    }

    /// Carry state across chunks, optionally truncating its gradient only at internal boundaries.
    pub fn chunked(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; N]>,
        chunk: usize,
        truncate: bool,
    ) -> Result<(Tensor, [Tensor; N])> {
        chunk_forward(
            x,
            chunk,
            initial.cloned(),
            |input, h| self.multi_step_with_state(input, h),
            |h| {
                if truncate {
                    h.each_ref().map(Tensor::detach)
                } else {
                    h
                }
            },
        )
    }

    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        let (out, next) = self.single_step_with_state(x, self.state().as_ref())?;
        self.memory.replace(Some(next));
        Ok(out)
    }

    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (out, next) = self.multi_step_with_state(x, self.state().as_ref())?;
        self.memory.replace(Some(next));
        Ok(out)
    }
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> SpikingCell
    for FlexSn<N, P, I, O>
{
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn stream_sequence(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(x)
    }
    fn forward_sequence(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        if x.ndim() < 2 + usize::from(I > 1) {
            return Err(invalid(
                "FlexSn layer expects time, batch, and optional channels",
            ));
        }
        self.scan(x, None, state, false).map(|v| v.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        self.registered(true)
    }
    fn cell_buffers(&self) -> Vec<(String, Tensor)> {
        self.registered(false)
    }
}

impl<const N: usize, const P: usize, const I: usize> FeedbackCell for FlexSn<N, P, I> {
    const CHANNELS: usize = I;
    type State = [Tensor; N];
    fn feedback_step(
        &self,
        input: &Tensor,
        initial: Option<&Self::State>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Self::State)> {
        self.step_with(input, initial, state)
    }
    fn detach_memory(state: &Self::State) -> Self::State {
        state.each_ref().map(Tensor::detach)
    }
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> Module for FlexSn<N, P, I, O> {
    sequence_module!(0);

    fn parameters(&self) -> Vec<Tensor> {
        self.statics
            .iter()
            .filter(|s| s.parameter)
            .map(|s| s.tensor.clone())
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.cell_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.cell_buffers()
    }
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> crate::nn::TemporalMemory
    for FlexSn<N, P, I, O>
{
    stream_memory!(memory, "state");
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> FlexSn<N, P, I, O> {
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.forward_sequence(x, state)
    }
}
