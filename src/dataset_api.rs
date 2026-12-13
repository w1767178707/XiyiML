//! Dataset readers for XiyiML.
#![forbid(unsafe_code)]

use xiyiml_cpu_ann::{DType, Error, Result, Tensor, data, random};
mod datasets;
pub use datasets::*;
