//! Scalar execution and typed recording share a small Rust arithmetic interface.
use super::*;

macro_rules! signals {
    ($($method:ident: $variant:ident => $scalar:expr),+ $(,)?) => {
        impl Expression<'_> {
            $(pub fn $method(self)->Self {
                self.emit(FlexExpression::$variant(self.slot))
            })+
        }

        /// Generic step functions can use `f64` for a scalar reference
        /// and `Expression` for the portable, trainable tensor version.
        /// Use `where_positive` for per-element choices. The expression
        /// recorder does not inspect a Rust function's compiled code.
        pub trait FlexValue: Copy + Add<Output=Self> + Sub<Output=Self>
            + Mul<Output=Self> + Div<Output=Self> + Neg<Output=Self>
            + Add<f64,Output=Self> + Sub<f64,Output=Self> + Mul<f64,Output=Self>
            + Div<f64,Output=Self> {
            $(fn $method(self)->Self;)+
            fn square(self)->Self {self*self}
            fn minimum(self,rhs:Self)->Self;
            fn maximum(self,rhs:Self)->Self;
            fn clamp(self,lo:f64,hi:f64)->Self;
            fn where_positive(self,yes:Self,no:Self)->Self;
            fn spike(self,surrogate:Surrogate)->Self;
            fn spike_with(self,primitive:impl FnOnce(Self)->Self)->Self;
        }
        impl FlexValue for Expression<'_> {
            $(fn $method(self)->Self {Expression::$method(self)})+
            fn minimum(self,rhs:Self)->Self{self.minimum(rhs)}
            fn maximum(self,rhs:Self)->Self{self.maximum(rhs)}
            fn clamp(self,lo:f64,hi:f64)->Self{self.clamp(lo,hi)}
            fn where_positive(self,yes:Self,no:Self)->Self{self.where_positive(yes,no)}
            fn spike(self,surrogate:Surrogate)->Self{self.spike(surrogate)}
            fn spike_with(self,primitive:impl FnOnce(Self)->Self)->Self{self.spike_with(primitive)}
        }
        impl FlexValue for f64 {
            $(fn $method(self)->Self {($scalar)(self)})+
            fn minimum(self,rhs:Self)->Self{self.min(rhs)}
            fn maximum(self,rhs:Self)->Self{self.max(rhs)}
            fn clamp(self,lo:f64,hi:f64)->Self{self.clamp(lo,hi)}
            fn where_positive(self,yes:Self,no:Self)->Self{if self>0.{yes}else{no}}
            fn spike(self,_:Surrogate)->Self{f64::from(self>=0.)}
            fn spike_with(self,_:impl FnOnce(Self)->Self)->Self{f64::from(self>=0.)}
        }
    }
}
signals! {
    relu:Relu=>|x:f64|x.max(0.),
    tanh:Tanh=>f64::tanh,
    sigmoid:Sigmoid=>|x:f64|1./(1.+(-x).exp()),
    exp:Exp=>f64::exp,
    abs:Abs=>f64::abs,
    ln:Ln=>f64::ln,
    sqrt:Sqrt=>f64::sqrt,
    atan:Atan=>f64::atan,
    sin:Sin=>f64::sin,
    cos:Cos=>f64::cos,
    softplus:Softplus=>|x:f64|if x>20. {x}else{x.max(0.)+(-x.abs()).exp().ln_1p()},
    detach:Detach=>std::convert::identity,
}
