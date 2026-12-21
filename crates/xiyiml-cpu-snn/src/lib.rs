//! CPU spiking neurons using XiyiML tensors and automatic differentiation.
#![forbid(unsafe_code)]

use xiyiml_cpu_ann::{
    DType, Error, Result, Tensor, amp, autograd, cpu, dtype, enable_grad, fft, func,
    is_grad_enabled, linalg, loss, nn, no_grad, optim, profiler, quantization, random,
};
#[path = "../../../src/snn/mod.rs"]
mod snn;
pub use snn::*;
