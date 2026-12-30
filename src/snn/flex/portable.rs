//! Portable pointwise recurrence. The CPU evaluator and device compiler consume
//! exactly the same expression DAG. No sample execution or data-dependent trace.
use super::*;
use crate::snn::Surrogate;
mod callback;
mod signal;
pub use callback::{
    FlexTensor, TensorPredicate, TensorSymbol, flex_if, flex_read, flex_repeat, flex_while,
    flex_write,
};
pub use signal::FlexValue;
use std::{
    ops::{Add, Div, Mul, Neg, Sub},
    rc::Rc,
};

/// An operation in topological order. The first slots are frame channels,
/// previous states, then registered tensors in declaration order.
#[derive(Clone, Copy, Debug)]
pub enum FlexExpression {
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Scale(usize, f64),
    DivideScalar(usize, f64),
    MultiLevel(usize, usize, Option<(f64, f64)>),
    Offset(usize, f64),
    Relu(usize),
    Tanh(usize),
    Sigmoid(usize),
    Exp(usize),
    Abs(usize),
    Ln(usize),
    Sqrt(usize),
    Atan(usize),
    Sin(usize),
    Cos(usize),
    Softplus(usize),
    Clamp(usize, f64, f64),
    Minimum(usize, usize),
    Maximum(usize, usize),
    WherePositive(usize, usize, usize),
    Detach(usize),
    Spike(usize, Surrogate),
    /// Hard threshold of the first slot with the VJP of the second slot.
    CustomSpike(usize, usize),
}

#[derive(Default)]
struct Builder {
    start: usize,
    ops: Vec<FlexExpression>,
    mixed: bool,
}

/// One pointwise signal in a portable FlexSn step. Capture scalar constants
/// by value. Register trainable or mutable quantities as tensors instead.
#[derive(Clone, Copy)]
pub struct Expression<'a> {
    slot: usize,
    builder: &'a RefCell<Builder>,
}

impl std::fmt::Debug for Expression<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Expression")
            .field("slot", &self.slot)
            .finish_non_exhaustive()
    }
}

impl Expression<'_> {
    fn emit(self, op: FlexExpression) -> Self {
        let mut b = self.builder.borrow_mut();
        let slot = b.start + b.ops.len();
        b.ops.push(op);
        Self { slot, ..self }
    }
    fn pair(self, rhs: Self, op: fn(usize, usize) -> FlexExpression) -> Self {
        if !std::ptr::eq(self.builder, rhs.builder) {
            self.builder.borrow_mut().mixed = true;
        }
        self.emit(op(self.slot, rhs.slot))
    }
    pub fn square(self) -> Self {
        self * self
    }
    pub fn minimum(self, rhs: Self) -> Self {
        self.pair(rhs, FlexExpression::Minimum)
    }
    pub fn maximum(self, rhs: Self) -> Self {
        self.pair(rhs, FlexExpression::Maximum)
    }
    pub fn clamp(self, lo: f64, hi: f64) -> Self {
        self.emit(FlexExpression::Clamp(self.slot, lo, hi))
    }
    /// Elementwise selection. Both branches are evaluated, and the predicate
    /// is treated as a non-differentiable mask.
    pub fn where_positive(self, yes: Self, no: Self) -> Self {
        if !std::ptr::eq(self.builder, yes.builder) || !std::ptr::eq(self.builder, no.builder) {
            self.builder.borrow_mut().mixed = true;
        }
        self.emit(FlexExpression::WherePositive(self.slot, yes.slot, no.slot))
    }
    /// Hard forward, differentiable primitive in reverse. The primitive
    /// must preserve the input shape and may capture trainable expressions.
    pub fn spike_with(self, primitive: impl FnOnce(Self) -> Self) -> Self {
        self.pair(primitive(self), FlexExpression::CustomSpike)
    }
    /// Round ties to even, saturate at the specified count, and propagate
    /// gradients inside an inclusive window (default 0..=maximum).
    pub fn multi_level(self, maximum: usize, window: Option<(f64, f64)>) -> Self {
        self.emit(FlexExpression::MultiLevel(self.slot, maximum, window))
    }
    pub fn spike(self, surrogate: Surrogate) -> Self {
        self.emit(FlexExpression::Spike(self.slot, surrogate))
    }
}

macro_rules! binary {
    ($trait:ident, $op:ident) => {
        impl $trait for Expression<'_> {
            type Output = Self;
            fn $op(self, rhs: Self) -> Self {
                self.pair(rhs, FlexExpression::$trait)
            }
        }
    };
}
binary!(Add, add);
binary!(Sub, sub);
binary!(Mul, mul);
binary!(Div, div);
impl Add<f64> for Expression<'_> {
    type Output = Self;
    fn add(self, x: f64) -> Self {
        self.emit(FlexExpression::Offset(self.slot, x))
    }
}
impl Sub<f64> for Expression<'_> {
    type Output = Self;
    fn sub(self, x: f64) -> Self {
        self.emit(FlexExpression::Offset(self.slot, -x))
    }
}
impl Mul<f64> for Expression<'_> {
    type Output = Self;
    fn mul(self, x: f64) -> Self {
        self.emit(FlexExpression::Scale(self.slot, x))
    }
}
impl Div<f64> for Expression<'_> {
    type Output = Self;
    fn div(self, x: f64) -> Self {
        self.emit(FlexExpression::DivideScalar(self.slot, x))
    }
}
impl Neg for Expression<'_> {
    type Output = Self;
    fn neg(self) -> Self {
        self * -1.
    }
}

/// Immutable step description used by device backends.
#[derive(Clone, Debug)]
pub struct FlexProgram {
    pub inputs: usize,
    pub initial: Vec<f64>,
    pub ops: Vec<FlexExpression>,
    pub outputs: Vec<usize>,
    pub next: Vec<usize>,
    /// Which static slots are parameters, in the original declaration order.
    pub trainable: Vec<bool>,
}
impl FlexProgram {
    fn evaluate<const N: usize, const P: usize, const I: usize, const O: usize>(
        &self,
        input: [&Tensor; I],
        state: [&Tensor; N],
        statics: [&Tensor; P],
    ) -> Result<([Tensor; O], [Tensor; N])> {
        use FlexExpression::*;
        let mut slots = Vec::with_capacity(I + N + P + self.ops.len());
        slots.extend(input.into_iter().chain(state).chain(statics).cloned());
        // A multi-state branch emits adjacent selections with the same mask.
        let mut predicate = None;
        for &op in &self.ops {
            let y = match op {
                Add(a, b) => slots[a].add(&slots[b])?,
                Sub(a, b) => slots[a].sub(&slots[b])?,
                Mul(a, b) => slots[a].mul(&slots[b])?,
                Div(a, b) => slots[a].div(&slots[b])?,
                Scale(a, k) => slots[a].scale(k)?,
                DivideScalar(a, k) => slots[a].div(&Tensor::full(&[], k, slots[a].dtype())?)?,
                MultiLevel(a, max, window) => {
                    crate::snn::functional::multi_level_spike_count(&slots[a], max, window)?
                }
                Offset(a, k) => slots[a].add_scalar(k)?,
                Relu(a) => slots[a].relu()?,
                Tanh(a) => slots[a].tanh()?,
                Sigmoid(a) => slots[a].sigmoid()?,
                Exp(a) => slots[a].exp()?,
                Abs(a) => slots[a].abs()?,
                Ln(a) => slots[a].log()?,
                Sqrt(a) => slots[a].sqrt()?,
                Atan(a) => slots[a].atan()?,
                Sin(a) => slots[a].sin()?,
                Cos(a) => slots[a].cos()?,
                Softplus(a) => slots[a].softplus(1., 20.)?,
                Clamp(a, lo, hi) => slots[a].clamp(lo, hi)?,
                Minimum(a, b) => slots[a].minimum(&slots[b])?,
                Maximum(a, b) => slots[a].maximum(&slots[b])?,
                WherePositive(mask, a, b) => {
                    let condition = match &predicate {
                        Some((slot, test)) if *slot == mask => test,
                        _ => {
                            let test =
                                slots[mask].gt(&Tensor::full(&[], 0., slots[mask].dtype())?)?;
                            &predicate.insert((mask, test)).1
                        }
                    };
                    Tensor::where_cond(condition, &slots[a], &slots[b])?
                }
                Detach(a) => slots[a].detach(),
                Spike(a, s) => s.spike(&slots[a])?,
                CustomSpike(a, b) => {
                    let hard = crate::no_grad(|| Surrogate::DeterministicPass.spike(&slots[a]))?;
                    crate::snn::online::replace_for_grad(&slots[b], &hard)?
                }
            };
            slots.push(y);
        }
        Ok((
            array::from_fn(|i| slots[self.outputs[i]].clone()),
            array::from_fn(|i| slots[self.next[i]].clone()),
        ))
    }
}

/// A CPU FlexSn and its device-independent step expression. Accelerators can
/// lower it by type without specializing their registry for every arity.
#[derive(Debug)]
pub struct PortableFlex {
    cell: Box<dyn CpuCell>,
    program: Rc<FlexProgram>,
}

trait CpuCell: Module + SpikingCell {
    fn sequence(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor]>,
        trace: bool,
    ) -> Result<(Tensor, Vec<Tensor>)>;
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> CpuCell
    for FlexSn<N, P, I, O>
{
    fn sequence(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor]>,
        trace: bool,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let state = initial
            .map(|s| {
                s.try_into()
                    .map_err(|_| invalid("wrong number of FlexSn states"))
            })
            .transpose()?;
        self.scan(x, state, None, trace).map(|(y, h)| (y, h.into()))
    }
}

impl PortableFlex {
    pub fn program(&self) -> &FlexProgram {
        &self.program
    }
    /// Explicit time-major scan. Does not mutate the managed stream.
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor]>,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        self.cell.sequence(x, initial, false)
    }
    pub fn multi_step_trace(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor]>,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        self.cell.sequence(x, initial, true)
    }
}

impl Module for PortableFlex {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.cell.forward(x)
    }
    fn step_mode(&self) -> Option<crate::nn::StepMode> {
        self.cell.step_mode()
    }
    fn set_step_mode(&mut self, mode: crate::nn::StepMode) {
        self.cell.set_step_mode(mode)
    }
    fn temporal_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        self.cell.temporal_memory()
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.cell.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.cell.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.cell.named_buffers()
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.cell.forward_with_state(x, state)
    }
    fn forward_frames_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.cell.forward_frames_with_state(x, state)
    }
}

impl SpikingCell for PortableFlex {
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        self.cell.stream_memory()
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.cell.stream_step(x)
    }
    fn stream_sequence(&self, x: &Tensor) -> Result<Tensor> {
        self.cell.stream_sequence(x)
    }
    fn forward_sequence(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.cell.forward_sequence(x, state)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        self.cell.cell_parameters()
    }
    fn cell_buffers(&self) -> Vec<(String, Tensor)> {
        self.cell.cell_buffers()
    }
}

impl<const N: usize, const P: usize> FlexSn<N, P> {
    /// Define a portable single-input, single-output recurrence once.
    /// The expression closure runs only at construction.
    pub fn portable(
        initial: [f64; N],
        statics: [(&str, Tensor); P],
        define: impl for<'a> FnOnce(
            Expression<'a>,
            [Expression<'a>; N],
            [Expression<'a>; P],
        ) -> (Expression<'a>, [Expression<'a>; N]),
    ) -> Result<PortableFlex> {
        Self::portable_core(initial, statics, |[x], h, p| {
            let (y, state) = define(x, h, p);
            ([y], state)
        })
    }
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> FlexSn<N, P, I, O> {
    /// Multiple input/output channels share the last-axis convention of
    /// FlexSn::from_core. Each expression describes one frame before stacking.
    pub fn portable_core(
        initial: [f64; N],
        statics: [(&str, Tensor); P],
        define: impl for<'a> FnOnce(
            [Expression<'a>; I],
            [Expression<'a>; N],
            [Expression<'a>; P],
        ) -> ([Expression<'a>; O], [Expression<'a>; N]),
    ) -> Result<PortableFlex> {
        let parameters = statics.each_ref().map(|(_, t)| t.requires_grad());
        Self::record(initial, statics, parameters, define)
    }

    // Adapters for built-in cells preserve their registered parameter slots,
    // even if the user has frozen one of them with set_requires_grad(false).
    pub(in crate::snn) fn record(
        initial: [f64; N],
        statics: [(&str, Tensor); P],
        parameters: [bool; P],
        define: impl for<'a> FnOnce(
            [Expression<'a>; I],
            [Expression<'a>; N],
            [Expression<'a>; P],
        ) -> ([Expression<'a>; O], [Expression<'a>; N]),
    ) -> Result<PortableFlex> {
        let builder = RefCell::new(Builder {
            start: I + N + P,
            ..Default::default()
        });
        let slot = |slot| Expression {
            slot,
            builder: &builder,
        };
        let (outputs, next) = define(
            array::from_fn(slot),
            array::from_fn(|i| slot(I + i)),
            array::from_fn(|i| slot(I + N + i)),
        );
        if builder.borrow().mixed
            || outputs
                .iter()
                .chain(&next)
                .any(|e| !std::ptr::eq(e.builder, &builder))
        {
            return Err(invalid("cannot combine different FlexSn programs"));
        }
        let outputs = outputs.map(|v| v.slot).to_vec();
        let next = next.map(|v| v.slot).to_vec();
        let ops = builder.into_inner().ops;
        Self::finish(initial, statics, parameters, outputs, next, ops)
    }

    fn finish(
        initial: [f64; N],
        statics: [(&str, Tensor); P],
        parameters: [bool; P],
        outputs: Vec<usize>,
        next: Vec<usize>,
        ops: Vec<FlexExpression>,
    ) -> Result<PortableFlex> {
        for op in &ops {
            match *op {
                FlexExpression::Spike(_, s) => s.validate()?,
                FlexExpression::MultiLevel(_, maximum, window)
                    if maximum == 0
                        || maximum as u64 > (1 << 53)
                        || window.is_some_and(|(lo, hi)| {
                            !lo.is_finite() || !hi.is_finite() || lo > hi
                        }) =>
                {
                    return Err(invalid("invalid multilevel spike count or gradient window"));
                }
                FlexExpression::DivideScalar(_, d) if !d.is_finite() || d == 0. => {
                    return Err(invalid("expected a finite nonzero FlexSn divisor"));
                }
                FlexExpression::Clamp(_, lo, hi)
                    if !lo.is_finite() || !hi.is_finite() || lo > hi =>
                {
                    return Err(invalid("FlexSn clamp requires finite ordered bounds"));
                }
                FlexExpression::Scale(_, x) | FlexExpression::Offset(_, x) if !x.is_finite() => {
                    return Err(invalid("nonfinite FlexSn coefficient"));
                }
                _ => {}
            }
        }
        let program = Rc::new(FlexProgram {
            inputs: I,
            initial: initial.to_vec(),
            outputs,
            next,
            ops,
            trainable: parameters.to_vec(),
        });
        let evaluator = Rc::clone(&program);
        let mut cell = Self::build(
            initial,
            statics,
            Box::new(move |x, h, p| evaluator.evaluate(x, h, p)),
        )?;
        for (slot, parameter) in cell.statics.iter_mut().zip(parameters) {
            slot.parameter = parameter;
        }
        Ok(PortableFlex {
            cell: Box::new(cell),
            program,
        })
    }
}
