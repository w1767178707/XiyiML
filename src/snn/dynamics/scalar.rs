use super::Surrogate;
use crate::{Error, Result, Tensor};
use std::{
    cell::RefCell,
    ops::{Add, Div, Mul, Neg, Sub},
};

/// Arithmetic used by the numeric solver, local Jacobians and differentiable replay.
pub trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
    + Neg<Output = Self>
{
    fn constant(x: f64) -> Self;
    fn value(self) -> f64;
    fn exp(self) -> Self;
    fn exp_m1(self) -> Self;
    fn tanh(self) -> Self;
    fn cosh(self) -> Self;
    fn sqrt(self) -> Self;
    fn powi(self, p: i32) -> Self {
        let mut power = p.unsigned_abs();
        let mut base = self;
        let mut result = Self::constant(1.);
        while power != 0 {
            if power & 1 != 0 {
                result = result * base;
            }
            power >>= 1;
            if power != 0 {
                base = base * base;
            }
        }
        if p < 0 {
            Self::constant(1.) / result
        } else {
            result
        }
    }
    fn spike(self, surrogate: Surrogate) -> Self;
}

impl Scalar for f64 {
    fn constant(x: f64) -> Self {
        x
    }
    fn value(self) -> f64 {
        self
    }
    fn exp(self) -> Self {
        self.exp()
    }
    fn exp_m1(self) -> Self {
        self.exp_m1()
    }
    fn tanh(self) -> Self {
        self.tanh()
    }
    fn cosh(self) -> Self {
        self.cosh()
    }
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    fn spike(self, _: Surrogate) -> Self {
        f64::from(self >= 0.)
    }
}

// Four state variables plus at most three input channels. Derivatives are
// local to one frame; the time dimension is traversed in reverse.
#[derive(Clone, Copy)]
pub(in crate::snn) struct Dual<const P: usize = 7> {
    pub value: f64,
    pub partials: [f64; P],
}
impl<const P: usize> Dual<P> {
    pub fn variable(value: f64, index: usize) -> Self {
        let mut s = Self::constant(value);
        s.partials[index] = 1.;
        s
    }
    fn unary(self, value: f64, slope: f64) -> Self {
        Self {
            value,
            partials: self.partials.map(|p| p * slope),
        }
    }
    fn binary(self, rhs: Self, value: f64, left: f64, right: f64) -> Self {
        Self {
            value,
            partials: std::array::from_fn(|j| self.partials[j] * left + rhs.partials[j] * right),
        }
    }
}
impl<const P: usize> Scalar for Dual<P> {
    fn constant(value: f64) -> Self {
        Self {
            value,
            partials: [0.; P],
        }
    }
    fn value(self) -> f64 {
        self.value
    }
    fn exp(self) -> Self {
        let y = self.value.exp();
        self.unary(y, y)
    }
    fn exp_m1(self) -> Self {
        self.unary(self.value.exp_m1(), self.value.exp())
    }
    fn tanh(self) -> Self {
        let y = self.value.tanh();
        self.unary(y, 1. - y * y)
    }
    fn cosh(self) -> Self {
        self.unary(self.value.cosh(), self.value.sinh())
    }
    fn sqrt(self) -> Self {
        let y = self.value.sqrt();
        self.unary(y, 0.5 / y)
    }
    fn spike(self, s: Surrogate) -> Self {
        self.unary(f64::from(self.value >= 0.), s.slope(self.value))
    }
}
impl<const P: usize> Add for Dual<P> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        self.binary(b, self.value + b.value, 1., 1.)
    }
}
impl<const P: usize> Sub for Dual<P> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self.binary(b, self.value - b.value, 1., -1.)
    }
}
impl<const P: usize> Mul for Dual<P> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        self.binary(b, self.value * b.value, b.value, self.value)
    }
}
impl<const P: usize> Div for Dual<P> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let y = self.value / b.value;
        self.binary(b, y, b.value.recip(), -y / b.value)
    }
}
impl<const P: usize> Neg for Dual<P> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(-self.value, -1.)
    }
}

// Only differentiable VJPs build tensor nodes. Borrow the replay's arena so
// scalar expressions can use the same Copy-based equations as the CPU loop.
#[derive(Default)]
pub(in crate::snn) struct Arena {
    tensors: RefCell<Vec<Tensor>>,
    error: RefCell<Option<Error>>,
}

#[derive(Clone, Copy)]
pub(in crate::snn) enum Symbol<'a> {
    Constant(f64),
    Node(&'a Arena, usize, f64),
}
impl Arena {
    pub fn insert(&self, result: Result<Tensor>) -> Symbol<'_> {
        match result.and_then(|t| Ok((t.item()?, t))) {
            Ok((value, t)) => {
                let mut tensors = self.tensors.borrow_mut();
                let index = tensors.len();
                tensors.push(t);
                Symbol::Node(self, index, value)
            }
            Err(error) => {
                self.error.borrow_mut().get_or_insert(error);
                Symbol::Constant(f64::NAN)
            }
        }
    }
    pub fn check(&self) -> Result<()> {
        self.error.borrow_mut().take().map_or(Ok(()), Err)
    }
}
impl Symbol<'_> {
    pub fn tensor(self) -> Tensor {
        match self {
            Self::Constant(x) => Tensor::scalar(x),
            Self::Node(a, i, _) => a.tensors.borrow()[i].clone(),
        }
    }
    fn unary(
        self,
        numeric: impl FnOnce(f64) -> f64,
        graph: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Self {
        match self {
            Self::Constant(x) => Self::Constant(numeric(x)),
            Self::Node(a, ..) => a.insert(graph(&self.tensor())),
        }
    }
}
impl Scalar for Symbol<'_> {
    fn constant(x: f64) -> Self {
        Self::Constant(x)
    }
    fn value(self) -> f64 {
        match self {
            Self::Constant(v) | Self::Node(_, _, v) => v,
        }
    }
    fn exp(self) -> Self {
        self.unary(f64::exp, Tensor::exp)
    }
    fn exp_m1(self) -> Self {
        self.unary(f64::exp_m1, Tensor::expm1)
    }
    fn tanh(self) -> Self {
        self.unary(f64::tanh, Tensor::tanh)
    }
    fn cosh(self) -> Self {
        self.unary(f64::cosh, Tensor::cosh)
    }
    fn sqrt(self) -> Self {
        self.unary(f64::sqrt, Tensor::sqrt)
    }
    fn spike(self, s: Surrogate) -> Self {
        self.unary(|x| f64::from(x >= 0.), |x| s.spike(x))
    }
}
impl Neg for Symbol<'_> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(|x| -x, Tensor::neg)
    }
}
macro_rules! binary {
    ($trait:ident, $method:ident, $op:tt)=>{
        impl $trait for Symbol<'_> {
            type Output=Self;
            fn $method(self,b:Self)->Self {
                match (self,b) {
                    (Self::Constant(x),Self::Constant(y))=>Self::Constant(x $op y),
                    (Self::Node(a,..),_)|(_,Self::Node(a,..))=>a.insert(self.tensor().$method(&b.tensor())),
                }
            }
        }
        impl $trait<f64> for Symbol<'_> {
            type Output=Self;
            fn $method(self,b:f64)->Self { self $op Self::Constant(b) }
        }
        impl<const P: usize> $trait<f64> for Dual<P> {
            type Output=Self;
            fn $method(self,b:f64)->Self { self $op Self::constant(b) }
        }
    };
}
binary!(Add, add, +);
binary!(Sub, sub, -);
binary!(Mul, mul, *);
binary!(Div, div, /);
