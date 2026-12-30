use super::{Buffer, Tensor};
use crate::{Error, Result};

/// Same-dtype candidates stay private until every parameter in a step passes.
pub(crate) enum ContiguousUpdate {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl Tensor {
    pub(crate) fn can_swap_update(&self) -> bool {
        self.0.offset == 0
            && self.is_contiguous()
            && match &*self.0.storage.data.borrow() {
                Buffer::F32(v) => v.len() == self.numel(),
                Buffer::F64(v) => v.len() == self.numel(),
                _ => false,
            }
    }

    /// Stage a plain SGD update directly from contiguous storage and its gradient.
    /// The optimizer has checked that the dtype is F32 or F64.
    pub(crate) fn stage_contiguous_sgd(
        &self,
        rate: f64,
        decay: f64,
        candidate: &mut ContiguousUpdate,
    ) -> Result<bool> {
        if !self.is_leaf() || !self.requires_grad() {
            return Err(Error::InvalidArgument(
                "parameter is not a finite trainable leaf".into(),
            ));
        }
        let gradient = self.0.grad.borrow();
        let Some(gradient) = gradient.as_deref() else {
            return if self.all_finite() {
                Ok(false)
            } else {
                Err(Error::InvalidArgument(
                    "parameter is not a finite trainable leaf".into(),
                ))
            };
        };
        self.validate_assignment(gradient.len())?;
        let start = if gradient.is_empty() {
            0
        } else {
            self.0.offset
        };
        let span = start..start + gradient.len();
        let storage = self.0.storage.data.borrow();
        // Positive zero decay can skip the extra multiply and add. Keep the
        // literal formula for negative zero to preserve the sign of zero.
        let update = |v: f64, g: f64| {
            if decay.to_bits() == 0 {
                v - rate * g
            } else {
                v - rate * (g + decay * v)
            }
        };
        let finite = match &*storage {
            Buffer::F32(values) => {
                let out = candidate.f32_buffer(gradient.len());
                let mut valid = true;
                for ((dst, &v), &g) in out.iter_mut().zip(&values[span]).zip(gradient) {
                    *dst = update(f64::from(v), g) as f32;
                    valid &= dst.is_finite();
                }
                valid
            }
            Buffer::F64(values) => {
                let out = candidate.f64_buffer(gradient.len());
                let mut valid = true;
                for ((dst, &v), &g) in out.iter_mut().zip(&values[span]).zip(gradient) {
                    *dst = update(v, g);
                    valid &= dst.is_finite();
                }
                valid
            }
            _ => unreachable!("contiguous SGD requires F32 or F64"),
        };
        // Both scalars are finite. A nonfinite input propagates through this
        // expression, even when a scalar is zero. The typed result also checks
        // storage overflow. Diagnose the offending input on the failure path.
        if !finite {
            let message = if !self.all_finite() {
                "parameter is not a finite trainable leaf"
            } else if gradient.iter().any(|g| !g.is_finite()) {
                "invalid or nonfinite gradient"
            } else {
                "optimizer update is nonfinite or exceeds the parameter dtype range"
            };
            return Err(Error::InvalidArgument(message.into()));
        }
        Ok(true)
    }
}

impl Default for ContiguousUpdate {
    fn default() -> Self {
        Self::F64(Vec::new())
    }
}

impl ContiguousUpdate {
    pub(crate) fn f32_buffer(&mut self, len: usize) -> &mut [f32] {
        if !matches!(self, Self::F32(_)) {
            *self = Self::F32(Vec::new());
        }
        let Self::F32(values) = self else {
            unreachable!()
        };
        values.resize(len, 0.);
        values
    }

    pub(crate) fn f64_buffer(&mut self, len: usize) -> &mut [f64] {
        if !matches!(self, Self::F64(_)) {
            *self = Self::F64(Vec::new());
        }
        let Self::F64(values) = self else {
            unreachable!()
        };
        values.resize(len, 0.);
        values
    }

    /// The caller commits in parameter order, including overlapping aliases.
    pub(crate) fn commit(&mut self, tensor: &Tensor) {
        fn write<T: Copy>(target: &mut Vec<T>, start: usize, values: &mut Vec<T>) {
            if start == 0 && target.len() == values.len() {
                std::mem::swap(target, values);
            } else if !values.is_empty() {
                target[start..start + values.len()].copy_from_slice(values);
            }
        }
        let mut target = tensor.0.storage.data.borrow_mut();
        match (self, &mut *target) {
            (Self::F32(values), Buffer::F32(dst)) => write(dst, tensor.0.offset, values),
            (Self::F64(values), Buffer::F64(dst)) => write(dst, tensor.0.offset, values),
            _ => unreachable!("the parameter dtype cannot change during an optimizer step"),
        }
        tensor
            .0
            .storage
            .version
            .set(tensor.version().wrapping_add(1));
    }
}
