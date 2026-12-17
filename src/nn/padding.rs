use super::{ForwardGraph, Module, PaddingMode, pad};
use crate::{Error, Result, Tensor};

macro_rules! padding {
    ($kind:ident, $mode:expr $(, $value:ident)?) => {
        #[derive(Clone, Copy, Debug)]
        pub struct $kind<const N: usize> {
            padding: [isize; N],
            $($value: f64,)?
        }
        impl<const N: usize> $kind<N> {
            /// Supply pairs from the last dimension inward.
            pub fn new(padding: [isize; N] $(, $value: f64)?) -> Self {
                Self { padding, $($value,)? }
            }
            /// Trailing-axis pairs and boundary behavior of this layer.
            pub fn config(&self) -> (&[isize; N], PaddingMode) {
                (&self.padding, $mode $( (self.$value) )?)
            }
        }
        impl<const N: usize> Module for $kind<N> {
            fn forward(&self, input: &Tensor) -> Result<Tensor> {
                let (padding, mode) = self.config();
                if !matches!(mode, PaddingMode::Constant(_)) &&
                    ![N / 2 + 1, N / 2 + 2].contains(&input.ndim()) {
                    return Err(Error::InvalidShape("expected channel-first input with optional batch".into()));
                }
                pad(input, padding, mode)
            }
            fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
                let (padding, mode) = self.config();
                // Nonconstant layers also enforce channel-first rank with an optional batch.
                if !matches!(mode, PaddingMode::Constant(_)) {
                    return Ok(None);
                }
                let mut g = ForwardGraph::new();
                g.pad(g.input(), padding, mode)?;
                Ok(Some(g))
            }
            fn parameters(&self) -> Vec<Tensor> { Vec::new() }
            fn forward_with_state(&self, input: &Tensor, _: &crate::func::FunctionalState<'_>) -> Result<Tensor> {
                self.forward(input)
            }
        }
    }
}
padding!(ReflectionPad, PaddingMode::Reflect);
padding!(ReplicationPad, PaddingMode::Replicate);
padding!(CircularPad, PaddingMode::Circular);
padding!(ZeroPad, PaddingMode::Constant(0.0));
padding!(ConstantPad, PaddingMode::Constant, value);

pub type ReflectionPad1d = ReflectionPad<2>;
pub type ReflectionPad2d = ReflectionPad<4>;
pub type ReflectionPad3d = ReflectionPad<6>;
pub type ReplicationPad1d = ReplicationPad<2>;
pub type ReplicationPad2d = ReplicationPad<4>;
pub type ReplicationPad3d = ReplicationPad<6>;
pub type CircularPad1d = CircularPad<2>;
pub type CircularPad2d = CircularPad<4>;
pub type CircularPad3d = CircularPad<6>;
pub type ZeroPad1d = ZeroPad<2>;
pub type ZeroPad2d = ZeroPad<4>;
pub type ZeroPad3d = ZeroPad<6>;
pub type ConstantPad1d = ConstantPad<2>;
pub type ConstantPad2d = ConstantPad<4>;
pub type ConstantPad3d = ConstantPad<6>;
