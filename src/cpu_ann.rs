//! CPU tensors, automatic differentiation, neural networks and training.
#![forbid(unsafe_code)]
pub use xiyiml_core::{Error, Result, dtype, error, random};
include!("ann_modules.rs");
