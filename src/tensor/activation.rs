use super::{Buffer, Result, Tensor, half, is_grad_enabled};

pub(crate) fn positive_part(x: f64) -> f64 {
    if x.is_nan() { x } else { x.max(0.0) }
}

pub(crate) fn positive_part_f32(x: f32) -> f32 {
    if x.is_nan() {
        // Match the signaling-NaN quieting and payload of the F64 reference.
        f32::from_bits(x.to_bits() | 0x0040_0000)
    } else {
        x.max(0.0)
    }
}

impl Tensor {
    /// Apply ReLU to a freshly computed affine output before exposing it to
    /// the caller. Shared storage, views and tracked execution use the usual
    /// operation, including its differentiable backward rule.
    pub(crate) fn relu_linear_output(self) -> Result<Self> {
        if !is_grad_enabled()
            && !self.requires_grad()
            && matches!(self.dtype(), super::DType::F32 | super::DType::F64)
            && self.0.offset == 0
            && self.is_contiguous()
            && std::rc::Rc::strong_count(&self.0) == 1
            && std::rc::Rc::strong_count(&self.0.storage) == 1
        {
            let _profile = crate::profiler::record_operation("tensor::relu", &[&self]);
            let n = self.numel();
            match &mut *self.0.storage.data.borrow_mut() {
                Buffer::F32(v) => v[..n].iter_mut().for_each(|v| *v = positive_part_f32(*v)),
                Buffer::F64(v) => v[..n].iter_mut().for_each(|v| *v = positive_part(*v)),
                _ => unreachable!("checked affine dtype"),
            }
            return Ok(self);
        }
        self.relu()
    }

    /// Rectified linear activation with a zero derivative at zero.
    pub fn relu(&self) -> Result<Self> {
        let _profile = crate::profiler::record_operation("tensor::relu", &[self]);
        let output = {
            let storage = self.0.storage.data.borrow();
            match &*storage {
                Buffer::F64(v) => Buffer::F64(self.collect_values(v, positive_part)),
                Buffer::F32(v) => Buffer::F32(self.collect_values(v, positive_part_f32)),
                Buffer::F16(v) | Buffer::BF16(v) => {
                    let bf = matches!(*storage, Buffer::BF16(_));
                    let out = self.collect_values(v, |x| {
                        half::encode(positive_part(half::decode(x, bf)), bf)
                    });
                    if bf {
                        Buffer::BF16(out)
                    } else {
                        Buffer::F16(out)
                    }
                }
                // unary() historically promotes integer and Bool activations to F64.
                Buffer::I64(v) => Buffer::F64(self.collect_values(v, |x| x.max(0) as f64)),
                Buffer::Bool(v) => Buffer::F64(self.collect_values(v, f64::from)),
            }
        };
        let out = Self::from_buffer(output, self.shape())?;
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(out);
        }
        let source = self.clone();
        let graph_source = self.clone();
        Ok(out
            .with_backward(vec![self.clone()], move |g| {
                let storage = source.0.storage.data.borrow();
                let dx = match &*storage {
                    Buffer::F32(v) => source.relu_vjp(v, g, |x| x > 0.0),
                    Buffer::F64(v) => source.relu_vjp(v, g, |x| x > 0.0),
                    Buffer::F16(v) => source.relu_vjp(v, g, |x| half::decode(x, false) > 0.0),
                    Buffer::BF16(v) => source.relu_vjp(v, g, |x| half::decode(x, true) > 0.0),
                    _ => unreachable!("only floating tensors require gradients"),
                };
                Ok(vec![dx])
            })
            .with_graph_backward(move |g| {
                // The parent version is checked by autograd before either VJP.
                // Build a constant mask only for a differentiable backward.
                let mask = Self::new_with_dtype(
                    graph_source
                        .data()
                        .into_iter()
                        .map(|x| f64::from(x > 0.0))
                        .collect(),
                    graph_source.shape(),
                    graph_source.dtype(),
                )?;
                Ok(vec![g.mul(&mask)?])
            }))
    }

    fn relu_vjp<T: Copy>(
        &self,
        values: &[T],
        grad: &[f64],
        active: impl Fn(T) -> bool,
    ) -> Vec<f64> {
        if grad.is_empty() {
            return Vec::new();
        }
        // Multiplication preserves the existing IEEE result for infinite or NaN
        // upstream gradients, including at inactive inputs.
        if self.is_contiguous() {
            let start = self.0.offset;
            values[start..start + grad.len()]
                .iter()
                .zip(grad)
                .map(|(&x, &g)| g * f64::from(active(x)))
                .collect()
        } else {
            grad.iter()
                .enumerate()
                .map(|(i, &g)| g * f64::from(active(values[self.physical_index(i)])))
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, no_grad};

    #[test]
    fn owned_relu_preserves_strided_outputs_and_shared_storage() -> Result<()> {
        for dtype in [DType::F32, DType::F64] {
            let x = Tensor::new_with_dtype(
                vec![-0., -1., f64::NAN, 2., -3., f64::NEG_INFINITY],
                [2, 3],
                dtype,
            )?;
            let bits = |x: &Tensor| x.data().into_iter().map(f64::to_bits).collect::<Vec<_>>();
            let original = bits(&x);
            let expected = bits(&no_grad(|| x.relu())?);
            assert_eq!(bits(&no_grad(|| x.clone().relu_linear_output())?), expected);
            assert_eq!(bits(&x), original);
            let view = x.transpose(0, 1)?;
            drop(x);
            let expected = bits(&no_grad(|| view.relu())?);
            assert_eq!(bits(&no_grad(|| view.relu_linear_output())?), expected);
        }
        Ok(())
    }
}
