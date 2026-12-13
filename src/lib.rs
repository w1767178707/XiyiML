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

pub use xiyiml_cpu_ann::*;
pub use xiyiml_cpu_snn as snn;
pub use xiyiml_datasets as datasets;
