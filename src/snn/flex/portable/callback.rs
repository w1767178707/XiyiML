//! Symbolic execution of pointwise Tensor callbacks. Construction does not
//! inspect example data or compile arbitrary Rust machine code.
use super::*;

/// A pointwise Tensor value during callback construction. A symbol has no
/// concrete dimensions, storage or host-readable value.
#[derive(Clone)]
pub struct TensorSymbol {
    slot: usize,
    builder: Rc<RefCell<Builder>>,
}

/// A comparison can select a branch but cannot be read as a Rust bool or
/// returned as a numeric channel. This keeps predicate gradients out of VJPs.
#[derive(Debug, Clone)]
pub struct TensorPredicate(TensorSymbol);
impl fmt::Debug for TensorSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("TensorSymbol").field(&self.slot).finish()
    }
}

impl TensorSymbol {
    fn expression(&self) -> Expression<'_> {
        Expression {
            slot: self.slot,
            builder: &self.builder,
        }
    }
    fn symbol(&self, value: Expression<'_>) -> Self {
        Self {
            slot: value.slot,
            builder: self.builder.clone(),
        }
    }
    pub fn detach(&self) -> Self {
        self.symbol(self.expression().detach())
    }
    pub fn gt(&self, rhs: &Self) -> Result<TensorPredicate> {
        Ok(TensorPredicate(self.sub(rhs)?))
    }
    pub fn lt(&self, rhs: &Self) -> Result<TensorPredicate> {
        rhs.gt(self)
    }
    pub fn where_cond(mask: &TensorPredicate, yes: &Self, no: &Self) -> Result<Self> {
        mask.0.where_positive(yes, no)
    }
    pub fn where_positive(&self, yes: &Self, no: &Self) -> Result<Self> {
        Ok(self.symbol(
            self.expression()
                .where_positive(yes.expression(), no.expression()),
        ))
    }
    pub fn spike_with(&self, primitive: impl FnOnce(&Self) -> Result<Self>) -> Result<Self> {
        let value = primitive(self)?;
        Ok(self.symbol(self.expression().spike_with(|_| value.expression())))
    }
    pub fn multi_level(&self, maximum: usize, window: Option<(f64, f64)>) -> Result<Self> {
        Ok(self.symbol(self.expression().multi_level(maximum, window)))
    }
}

// Keep the ordinary Tensor signatures on both the generic function and inline
// closures. Only construction uses TensorSymbol. Execution reuses FlexProgram.
macro_rules! tensor_ops {
    ($($method:ident($this:ident $(, $arg:ident: $ty:ty)*) => $body:expr;)+) => {
        /// Operations shared by a CPU Tensor and a symbolic step argument.
        /// Use this bound for reusable helpers or wrap a function in
        /// [`flex_callback!`](crate::flex_callback) to add it automatically.
        pub trait FlexTensor: Clone {
            type Predicate;
            $(fn $method(&self, $($arg:$ty),*) -> Result<Self>;)+
            fn detach(&self) -> Self;
            fn gt(&self, rhs: &Self) -> Result<Self::Predicate>;
            fn lt(&self, rhs: &Self) -> Result<Self::Predicate> { rhs.gt(self) }
            fn where_cond(mask: &Self::Predicate, yes: &Self, no: &Self) -> Result<Self>;
            /// Per-element conjunction used to keep exited lanes inactive in
            /// [`flex_while`]. Implement this when adding a custom backend.
            fn mask_and(_a:&Self::Predicate, _b:&Self::Predicate) -> Result<Self::Predicate> {
                Err(invalid("this FlexTensor backend does not support mask_and for bounded loops"))
            }
            /// Choose the first argument where the receiver is strictly positive.
            fn where_positive(&self, yes:&Self, no:&Self) -> Result<Self>;
            /// Hard spike with the derivative of a custom pointwise expression.
            fn spike_with(&self, primitive: impl FnOnce(&Self)->Result<Self>) -> Result<Self>;
            fn multi_level(&self, maximum:usize, window:Option<(f64,f64)>) -> Result<Self>;
            #[doc(hidden)]
            fn apply_spike(&self, rule:Surrogate)->Result<Self>;
        }
        impl FlexTensor for Tensor {
            type Predicate = Tensor;
            $(fn $method(&self, $($arg:$ty),*) -> Result<Self> {
                Tensor::$method(self, $($arg),*)
            })+
            fn detach(&self) -> Self { Tensor::detach(self) }
            fn gt(&self, rhs: &Self) -> Result<Self::Predicate> { Tensor::gt(self, rhs) }
            fn where_cond(mask: &Self::Predicate, yes: &Self, no: &Self) -> Result<Self> {
                Tensor::where_cond(mask, yes, no)
            }
            fn mask_and(a:&Self::Predicate,b:&Self::Predicate) -> Result<Self::Predicate> {
                Tensor::where_cond(a, b, a)
            }
            fn where_positive(&self, yes:&Self, no:&Self) -> Result<Self> {
                let mask = self.gt(&Tensor::full(&[],0.,self.dtype())?)?;
                Tensor::where_cond(&mask, yes, no)
            }
            fn spike_with(&self, primitive: impl FnOnce(&Self)->Result<Self>) -> Result<Self> {
                let hard = crate::no_grad(|| Surrogate::DeterministicPass.spike_tensor(self))?;
                crate::snn::online::replace_for_grad(&primitive(self)?, &hard)
            }
            fn multi_level(&self, maximum:usize, window:Option<(f64,f64)>) -> Result<Self> {
                crate::snn::functional::multi_level_spike_count(self, maximum, window)
            }
            fn apply_spike(&self, rule:Surrogate) -> Result<Self> { rule.spike_tensor(self) }
        }
        impl TensorSymbol {
            $(pub fn $method(&$this, $($arg:$ty),*) -> Result<Self> {
                Ok($this.symbol($body))
            })+
        }
        impl FlexTensor for TensorSymbol {
            type Predicate = TensorPredicate;
            $(fn $method(&self, $($arg:$ty),*) -> Result<Self> {
                TensorSymbol::$method(self, $($arg),*)
            })+
            fn detach(&self) -> Self { self.detach() }
            fn gt(&self, rhs: &Self) -> Result<Self::Predicate> { TensorSymbol::gt(self, rhs) }
            fn where_cond(mask: &Self::Predicate, yes: &Self, no: &Self) -> Result<Self> {
                TensorSymbol::where_cond(mask, yes, no)
            }
            fn mask_and(a:&Self::Predicate,b:&Self::Predicate) -> Result<Self::Predicate> {
                Ok(TensorPredicate(a.0.where_positive(&b.0, &a.0)?))
            }
            fn where_positive(&self, yes:&Self, no:&Self) -> Result<Self> {
                self.where_positive(yes,no)
            }
            fn spike_with(&self, primitive: impl FnOnce(&Self)->Result<Self>) -> Result<Self> {
                self.spike_with(primitive)
            }
            fn multi_level(&self, maximum:usize, window:Option<(f64,f64)>) -> Result<Self> {
                self.multi_level(maximum,window)
            }
            fn apply_spike(&self, rule:Surrogate) -> Result<Self> {
                Ok(self.symbol(self.expression().spike(rule)))
            }
        }
    }
}

tensor_ops! {
    add(self, rhs:&Self) => self.expression() + rhs.expression();
    sub(self, rhs:&Self) => self.expression() - rhs.expression();
    mul(self, rhs:&Self) => self.expression() * rhs.expression();
    div(self, rhs:&Self) => self.expression() / rhs.expression();
    scale(self, factor:f64) => self.expression() * factor;
    add_scalar(self, offset:f64) => self.expression() + offset;
    neg(self) => -self.expression();
    square(self) => self.expression().square();
    relu(self) => self.expression().relu();
    tanh(self) => self.expression().tanh();
    sigmoid(self) => self.expression().sigmoid();
    exp(self) => self.expression().exp();
    abs(self) => self.expression().abs();
    log(self) => self.expression().ln();
    sqrt(self) => self.expression().sqrt();
    atan(self) => self.expression().atan();
    sin(self) => self.expression().sin();
    cos(self) => self.expression().cos();
    minimum(self, rhs:&Self) => self.expression().minimum(rhs.expression());
    maximum(self, rhs:&Self) => self.expression().maximum(rhs.expression());
    clamp(self, lo:f64, hi:f64) => self.expression().clamp(lo,hi);
    softplus(self, beta:f64, threshold:f64) => {
        if beta != 1. || threshold != 20. {
            return Err(invalid("portable softplus requires beta=1 and threshold=20"));
        }
        self.expression().softplus()
    };
}

/// Select several outputs or states with one elementwise condition. Both
/// alternatives are evaluated. Only selected values receive gradients.
pub fn flex_if<T: FlexTensor, const N: usize>(
    mask: &T::Predicate,
    yes: [T; N],
    mut no: [T; N],
) -> Result<[T; N]> {
    for (dst, src) in no.iter_mut().zip(yes) {
        *dst = T::where_cond(mask, &src, dst)?;
    }
    Ok(no)
}

/// Pointwise while loop with a fixed unroll bound. The predicate sees the
/// zero-based iteration index and the current states before each update.
/// A lane stops permanently when its predicate first becomes false.
///
/// The closures are invoked `limit` times during recording. Each candidate
/// must be defined even on inactive lanes. Keep the bound small for GPU use.
pub fn flex_while<T: FlexTensor, const N: usize>(
    mut state: [T; N],
    limit: usize,
    mut condition: impl FnMut(usize, [&T; N]) -> Result<T::Predicate>,
    mut update: impl FnMut(usize, [&T; N]) -> Result<[T; N]>,
) -> Result<[T; N]> {
    check_loop::<N>(limit)?;
    let mut active = None;
    for i in 0..limit {
        let test = condition(i, state.each_ref())?;
        let mask = match active {
            None => test,
            Some(previous) => T::mask_and(&previous, &test)?,
        };
        let next = update(i, state.each_ref())?;
        state = flex_if(&mask, next, state)?;
        active = Some(mask);
    }
    Ok(state)
}

/// Repeat a transition where the zero-based index is less than `steps`.
/// Supply nonnegative integer-valued counts per element, capped at `limit`.
/// The count is a control value, with no gradient through the comparison.
/// Like [`flex_while`], all candidate updates are evaluated.
pub fn flex_repeat<T: FlexTensor, const N: usize>(
    mut state: [T; N],
    steps: &T,
    limit: usize,
    mut update: impl FnMut(usize, [&T; N]) -> Result<[T; N]>,
) -> Result<[T; N]> {
    check_loop::<N>(limit)?;
    for i in 0..limit {
        let remaining = if i == 0 {
            steps.clone()
        } else {
            steps.add_scalar(-(i as f64))?
        };
        let next = update(i, state.each_ref())?;
        for (dst, src) in state.iter_mut().zip(next) {
            *dst = remaining.where_positive(&src, dst)?;
        }
    }
    Ok(state)
}

fn check_loop<const N: usize>(limit: usize) -> Result<()> {
    if N == 0 {
        return Err(invalid("a FlexSn loop needs at least one state"));
    }
    // Each unrolled step emits at least one selection per state.
    if limit > isize::MAX as usize / size_of::<FlexExpression>() / N {
        return Err(invalid("FlexSn loop expression size overflows"));
    }
    Ok(())
}

// The IR has a strict positive test. Test both distance from the exact slot
// and the lower bound, so NaNs also select the fallback. Neither predicate
// contributes a derivative with respect to the index.
fn indexed<T: FlexTensor>(slot: usize, index: &T, value: &T, fallback: &T) -> Result<T> {
    let offset = index.add_scalar(-(slot as f64))?;
    let candidate = offset.abs()?.where_positive(fallback, value)?;
    offset.add_scalar(1.)?.where_positive(&candidate, fallback)
}

/// Read a small, fixed-capacity array of signals at a different index in each
/// lane. Non-integral, nonfinite and out-of-bounds indices return `fallback`.
/// All slots are examined. No data-dependent storage allocation is required.
pub fn flex_read<T: FlexTensor, const N: usize>(
    state: [&T; N],
    index: &T,
    fallback: &T,
) -> Result<T> {
    let mut result = fallback.clone();
    for (i, value) in state.into_iter().enumerate() {
        result = indexed(i, index, value, &result)?;
    }
    Ok(result)
}

/// Return the updated signals for a pointwise indexed write. Invalid indices
/// leave the corresponding lane unchanged. Costs one selection per slot plus
/// bounds handling, so use this for short local buffers or delay lines.
pub fn flex_write<T: FlexTensor, const N: usize>(
    state: [&T; N],
    index: &T,
    value: &T,
) -> Result<[T; N]> {
    assemble(|i| indexed(i, index, value, state[i]))
}

/// Make one pointwise function usable by both `FlexSn::new` and `FlexSn::callback`.
/// The macro makes the input Tensor type a generic parameter. It accepts ordinary
/// functions whose first argument is `&Tensor` or an array of Tensor references.
/// Unsupported operations such as `item()` fail at compile time.
#[macro_export]
macro_rules! flex_callback {
    ($(#[$attr:meta])* $vis:vis fn $name:ident($x:tt: &$tensor:ident $($args:tt)*) -> $result:ty $body:block) => {
        $(#[$attr])* $vis fn $name<$tensor: $crate::flex::FlexTensor>($x: &$tensor $($args)*) -> $result $body
    };
    ($(#[$attr:meta])* $vis:vis fn $name:ident($x:tt: [&$tensor:ident; $n:expr] $($args:tt)*) -> $result:ty $body:block) => {
        $(#[$attr])* $vis fn $name<$tensor: $crate::flex::FlexTensor>($x: [&$tensor; $n] $($args)*) -> $result $body
    };
}

impl<const N: usize, const P: usize> FlexSn<N, P> {
    /// Record a Tensor-style closure once and run the resulting recurrence on
    /// CPU or GPU. Register trainable tensors and buffers via `statics`.
    pub fn callback(
        initial: [f64; N],
        statics: [(&str, Tensor); P],
        step: impl FnOnce(
            &TensorSymbol,
            [&TensorSymbol; N],
            [&TensorSymbol; P],
        ) -> Result<(TensorSymbol, [TensorSymbol; N])>,
    ) -> Result<PortableFlex> {
        Self::callback_core(initial, statics, |[x], state, params| {
            let (y, next) = step(x, state, params)?;
            Ok(([y], next))
        })
    }
}

impl<const N: usize, const P: usize, const I: usize, const O: usize> FlexSn<N, P, I, O> {
    /// Multiple input/output channels follow `FlexSn::from_core` conventions.
    pub fn callback_core(
        initial: [f64; N],
        statics: [(&str, Tensor); P],
        step: impl FnOnce(
            [&TensorSymbol; I],
            [&TensorSymbol; N],
            [&TensorSymbol; P],
        ) -> Result<([TensorSymbol; O], [TensorSymbol; N])>,
    ) -> Result<PortableFlex> {
        let builder = Rc::new(RefCell::new(Builder {
            start: I + N + P,
            ..Default::default()
        }));
        let slot = |slot| TensorSymbol {
            slot,
            builder: builder.clone(),
        };
        let inputs: [_; I] = array::from_fn(slot);
        let states: [_; N] = array::from_fn(|i| slot(I + i));
        let params: [_; P] = array::from_fn(|i| slot(I + N + i));
        let (outputs, next) = step(inputs.each_ref(), states.each_ref(), params.each_ref())?;
        if builder.borrow().mixed
            || outputs
                .iter()
                .chain(&next)
                .any(|v| !Rc::ptr_eq(&v.builder, &builder))
        {
            return Err(invalid("cannot combine different FlexSn programs"));
        }
        let ops = std::mem::take(&mut builder.borrow_mut().ops);
        let parameters = statics.each_ref().map(|(_, t)| t.requires_grad());
        Self::finish(
            initial,
            statics,
            parameters,
            outputs.map(|v| v.slot).to_vec(),
            next.map(|v| v.slot).to_vec(),
            ops,
        )
    }
}
