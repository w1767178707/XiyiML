#![doc = concat!("希夷（XiyiML）v", env!("CARGO_PKG_VERSION"), " 是使用安全 Rust 构建的人工智能研究框架。")]
//!
//! ```
//! use xiyiml::{Result, Tensor, loss, nn::{Linear, Module},
//!     optim::{Adam, Optimizer}, random::Rng};
//! # fn main() -> Result<()> {
//! let layer = Linear::new(2, 1, true, &mut Rng::new(42))?;
//! let mut optimizer = Adam::new(layer.parameters(), 0.01)?;
//! let x = Tensor::new(vec![1.0, 2.0], vec![1, 2])?;
//! let target = Tensor::new(vec![3.0], vec![1, 1])?;
//! optimizer.zero_grad();
//! loss::mse(&layer.forward(&x)?, &target)?.backward()?;
//! optimizer.step()?;
//! # Ok(()) }
//! ```
#![forbid(unsafe_code)]

pub mod amp;
pub mod autograd;
pub mod checkpoint;
pub mod cpu;
pub mod data;
pub mod datasets;
pub mod distributions;
pub mod error;
pub mod fft;
pub mod func;
pub mod linalg;
pub mod loss;
pub mod nn;
pub mod optim;
pub mod profiler;
pub mod quantization;
pub mod random;
pub mod safetensors;
pub mod tensor;
pub mod train;

pub use error::{Error, Result};
pub use tensor::{
    DType, Tensor, TensorIndex, enable_grad, is_grad_enabled, no_grad, set_grad_enabled,
};
pub mod scheduler;
pub mod signal;
pub mod sparse;
pub mod special;

/// Frequently used items for defining and training a model.
pub mod prelude {
    pub use crate::distributions::{Distribution, KlDivergence};
    pub use crate::error::{Error, Result};
    pub use crate::nn::{Criterion, Module, ModuleExt, Sequential};
    pub use crate::optim::Optimizer;
    pub use crate::tensor::{Tensor, TensorIndex, enable_grad, no_grad, set_grad_enabled};
}
