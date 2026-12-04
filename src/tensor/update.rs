use super::{Buffer, Tensor};
use crate::{Error, Result};

/// Same-dtype candidates stay private until every parameter in a step passes.
pub(crate) enum ContiguousUpdate {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl Tensor {
    /// Stage a plain SGD update directly from contiguous storage and its gradient.
    /// The optimizer has checked that the dtype is F32 or F64.
    pub(crate) fn stage_contiguous_sgd(
        &self,
        rate: f64,
        decay: f64,
    ) -> Result<Option<ContiguousUpdate>> {
        if !self.is_leaf() || !self.requires_grad() {
            return Err(Error::InvalidArgument(
                "parameter is not a finite trainable leaf".into(),
            ));
        }
        let gradient = self.0.grad.borrow();
        let Some(gradient) = gradient.as_deref() else {
            return if self.all_finite() {
                Ok(None)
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
        let update = |v: f64, g: f64| v - rate * (g + decay * v);
        let (candidate, finite) = match &*storage {
            Buffer::F32(values) => {
                let out: Vec<f32> = values[span]
                    .iter()
                    .zip(gradient)
                    .map(|(&v, &g)| update(f64::from(v), g) as f32)
                    .collect();
                let finite = out.iter().fold(true, |valid, x| valid & x.is_finite());
                (ContiguousUpdate::F32(out), finite)
            }
            Buffer::F64(values) => {
                let out: Vec<f64> = values[span]
                    .iter()
                    .zip(gradient)
                    .map(|(&v, &g)| update(v, g))
                    .collect();
                let finite = out.iter().fold(true, |valid, x| valid & x.is_finite());
                (ContiguousUpdate::F64(out), finite)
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
        Ok(Some(candidate))
    }
}

impl ContiguousUpdate {
    /// The caller commits in parameter order, including overlapping aliases.
    pub(crate) fn commit(self, tensor: &Tensor) {
        fn write<T: Copy>(target: &mut Vec<T>, start: usize, values: Vec<T>) {
            if start == 0 && target.len() == values.len() {
                *target = values;
            } else if !values.is_empty() {
                target[start..start + values.len()].copy_from_slice(&values);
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
