//! Straight-through quantization and learnable affine output levels.
pub use super::functional::multi_level_spike_count;
pub use super::spike_ops::{ceil, clamp, floor, k_bit_quantize, round, step_quantize};
use crate::{DType, Error, Result, Tensor, func::FunctionalState, nn::Module};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Min-max normalization with epsilon added to the maximum before subtraction.
pub fn clamp_by_linear(x: &Tensor, eps: f64) -> Result<Tensor> {
    if !x.dtype().is_floating() || x.numel() == 0 || !eps.is_finite() || eps <= 0. {
        return Err(invalid(
            "min-max scaling requires floating data and positive finite epsilon",
        ));
    }
    let (lo, hi) = x.aminmax(None, false)?;
    let range = hi.add_scalar(eps)?.sub(&lo)?;
    let denom = range.item()?;
    if !denom.is_finite() || denom <= 0. {
        return Err(invalid(
            "min-max denominator out of range at input precision",
        ));
    }
    x.sub(&lo)?.div(&range)
}

/// Broadcastable scale and offset are applied after straight-through rounding.
pub fn affine_k_bit_quantize(x: &Tensor, bits: u8, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    if !w.dtype().is_floating() || !b.dtype().is_floating() {
        return Err(invalid(
            "affine quantization requires floating scale and offset",
        ));
    }
    w.mul(&k_bit_quantize(x, bits)?)?.add(b)
}

#[derive(Debug)]
pub struct AffineKBit {
    pub weight: Tensor,
    pub bias: Tensor,
    bits: u8,
}
impl AffineKBit {
    /// Pass an empty shape for a shared scale or a broadcast shape for per-channel levels.
    pub fn new(bits: u8, shape: &[usize], dtype: DType) -> Result<Self> {
        if !dtype.is_floating() || shape.contains(&0) {
            return Err(invalid(
                "expected nonempty floating quantization parameters",
            ));
        }
        k_bit_quantize(&Tensor::full(&[], 0., dtype)?, bits)?;
        let weight = Tensor::full(shape, 1., dtype)?;
        let bias = Tensor::full(shape, 0., dtype)?;
        weight.set_requires_grad(true)?;
        bias.set_requires_grad(true)?;
        Ok(Self { weight, bias, bits })
    }
    pub fn bits(&self) -> u8 {
        self.bits
    }
}
impl Module for AffineKBit {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        affine_k_bit_quantize(x, self.bits, &self.weight, &self.bias)
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        affine_k_bit_quantize(x, self.bits, state.get("weight")?, state.get("bias")?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight".into(), self.weight.clone()),
            ("bias".into(), self.bias.clone()),
        ]
    }
    fn reusable_inference_replica(&self) -> bool {
        true
    }
}
