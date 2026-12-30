use super::{Buffer, Result, Tensor, half, is_grad_enabled};

pub(super) fn sigmoid(x: f64) -> f64 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}

// For F32 activations, evaluate tanh(z) as the odd/even ratio of the
// [13/13] Padé polynomials for exp(2z). Both polynomials in z² have
// positive coefficients and |z| <= 2. Keep the unrounded slope for backward.
#[inline]
pub(crate) fn gate_block<const SIGMOID: bool, const N: usize>(input: [f64; N]) -> [f64; N] {
    let scalar = if SIGMOID { sigmoid } else { f64::tanh };
    let bound = if SIGMOID { 4. } else { 2. };
    if N == 1 || !input.iter().fold(true, |ok, x| ok & (x.abs() <= bound)) {
        return input.map(scalar);
    }
    let values = input.map(|x| {
        let z = if SIGMOID { 0.5 * x } else { x };
        let u = z * z;
        let v = u * u;
        let p = (7905853580625. + 1159525191825. * u)
            + v * (41247931725. + 523783260. * u)
            + v * v * (2552550. + 4095. * u + v);
        let q = (7905853580625. + 3794809718700. * u)
            + v * (252070693875. + 5237832600. * u)
            + v * v * (41351310. + 120120. * u + 91. * v);
        let y = z * p / q;
        if SIGMOID { 0.5 + 0.5 * y } else { y }
    });
    // F32 rounding discards 29 bits of a normal double's significand.
    // Re-evaluate a block near a rounding midpoint with the scalar kernel.
    if values.iter().fold(false, |near, y| {
        near | ((y.to_bits() & ((1 << 29) - 1)).abs_diff(1 << 28) < 1024)
    }) {
        return input.map(scalar);
    }
    values
}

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
    pub(super) fn gate<const SIGMOID: bool>(&self) -> Result<Self> {
        let name = if SIGMOID {
            "tensor::sigmoid"
        } else {
            "tensor::tanh"
        };
        let scalar = if SIGMOID { sigmoid } else { f64::tanh };
        let slope = |y: f64| if SIGMOID { y * (1. - y) } else { 1. - y * y };
        if self.dtype() != super::DType::F32 || self.numel() < 8 {
            return self.unary(name, scalar, move |_, y| slope(y));
        }
        let _profile = crate::profiler::record_operation(name, &[self]);
        let track = is_grad_enabled() && self.requires_grad();
        let mut saved = Vec::with_capacity(if track { self.numel() } else { 0 });
        let mut out = Vec::with_capacity(self.numel());
        self.with_f32_data(|x| {
            let (blocks, tail) = x.as_chunks::<8>();
            for block in blocks {
                let y = gate_block::<SIGMOID, 8>(block.map(f64::from));
                out.extend(y.map(|v| v as f32));
                if track {
                    saved.extend(y);
                }
            }
            for &v in tail {
                let y = scalar(v.into());
                out.push(y as f32);
                if track {
                    saved.push(y);
                }
            }
        });
        let out = Self::from_f32_values(out, self.shape())?;
        if !track {
            return Ok(out);
        }
        Ok(out.with_backward(vec![self.clone()], move |grad| {
            Ok(vec![
                grad.iter()
                    .zip(&saved)
                    .map(|(&g, &y)| g * slope(y))
                    .collect(),
            ])
        }))
    }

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
        let out = out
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
            });
        if self.dtype() != super::DType::F32 {
            return Ok(out);
        }
        Ok(out.with_tensor_vjp(|parents, seed| {
            let dx = Self::cpu_collect_f32(seed.shape(), |out| {
                parents[0].0.with_f32_data(|values| {
                    seed.with_f32_data(|g| {
                        // Multiplication keeps inactive NaN, infinity and signed
                        // zero seeds consistent with the wide backward rule.
                        out.extend(values.iter().zip(g).map(|(&x, &v)| v * f32::from(x > 0.)));
                    })
                })
            })?;
            Ok(vec![Some(dx)])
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

// Central normal CDF: Phi(x) = 1/2 + x P(x²). Interpolate
// erf(sqrt(t/2))/(2 sqrt(t)) on [0, 6.25] at the 16 Chebyshev nodes.
// Coefficients in ascending powers of t. Differentiating x Phi(x)
// multiplies coefficient i by 2i+2. Tails use the original erf series.
const CDF: [f64; 16] = [
    0.39894228040143265,
    -0.06649038006690497,
    0.009973557010029386,
    -0.0011873282154457702,
    0.00011543468751775447,
    -9.444656090399606e-6,
    6.659691604839962e-7,
    -4.122652447981191e-8,
    2.273445897197654e-9,
    -1.1297730820322299e-10,
    5.1020075375787936e-12,
    -2.0983459051994958e-13,
    7.746074198482044e-15,
    -2.4316164965464783e-16,
    5.685648139048188e-18,
    -7.171405098191551e-20,
];

#[inline]
fn gelu_poly<const SLOPE: bool>(x: f64) -> f64 {
    let z = x * x;
    let c = |i: usize| {
        if SLOPE {
            CDF[i] * (2 * i + 2) as f64
        } else {
            CDF[i]
        }
    };
    // Independent low-degree chains reduce the dependence depth.
    let q = z * z;
    let group = |i| (c(i) + z * c(i + 1)) + q * (c(i + 2) + z * c(i + 3));
    let r = q * q;
    let p = (group(0) + r * group(4)) + r * r * (group(8) + r * group(12));
    0.5 + x * p
}

// A shorter Chebyshev interpolation for the common |x| <= 1.25
// interval. As above, the argument is x² and the coefficients are in
// ascending order. Keep f64 intermediates even for the f32 output.
#[inline]
fn gelu_center<const SLOPE: bool>(x: f64) -> f64 {
    const C: [f64; 11] = [
        0.39894228040143265,
        -0.06649038006690391,
        0.009973557009996532,
        -0.0011873282150872916,
        0.00011543468559563177,
        -9.444650191702358e-6,
        6.659579641655996e-7,
        -4.12128975206384e-8,
        2.2627527671718223e-9,
        -1.0770844069487526e-10,
        3.5900529451291144e-12,
    ];
    let c = |i: usize| {
        if SLOPE {
            C[i] * (2 * i + 2) as f64
        } else {
            C[i]
        }
    };
    let z = x * x;
    let q = z * z;
    let pair = |i| c(i) + z * c(i + 1);
    let p = pair(0) + q * (pair(2) + q * (pair(4) + q * (pair(6) + q * (pair(8) + q * c(10)))));
    0.5 + x * p
}

#[inline]
fn near_midpoint(v: f64) -> bool {
    // The low 29 fraction bits are discarded on a normal f32 write.
    // Only these bits participate in the test, so use 32-bit arithmetic.
    ((v.to_bits() as u32) & ((1 << 29) - 1)).wrapping_sub((1 << 28) - 8192) <= 16384
}

const GELU_C: f64 = 0.7978845608028654;
#[inline]
fn gelu_scalar<const TANH: bool, const GRAD: bool>(x: f64) -> (f64, f64) {
    if TANH {
        let t = (GELU_C * (x + 0.044715 * x.powi(3))).tanh();
        let slope = if GRAD {
            0.5 * (1. + t) + 0.5 * x * (1. - t * t) * GELU_C * (1. + 3. * 0.044715 * x * x)
        } else {
            0.
        };
        return (0.5 * x * (1. + t), slope);
    }
    let cdf = 0.5 * (1. + super::erf(x / std::f64::consts::SQRT_2));
    let slope = if GRAD {
        cdf + x * (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt()
    } else {
        0.
    };
    (x * cdf, slope)
}

fn gelu_rows<T: Copy + Into<f64>, const TANH: bool, const GRAD: bool, const N: usize>(
    x: &[T],
    out: &mut [T],
    saved: &mut Vec<f64>,
    cast: impl Fn(f64) -> T,
) {
    let (blocks, tail) = x.as_chunks::<N>();
    let (dst, rest) = out.as_chunks_mut::<N>();
    for (block, chunk) in blocks.iter().zip(dst) {
        let a = block.map(Into::into);
        if !TANH && a.iter().fold(true, |ok, v| ok & (v.abs() <= 2.5)) {
            // Keep the eight-lane F64 path branch-free in the polynomial range.
            let center = size_of::<T>() == 4 && a.iter().fold(true, |ok, v| ok & (v.abs() <= 1.25));
            let y = if center {
                a.map(|v| v * gelu_center::<false>(v))
            } else {
                a.map(|v| v * gelu_poly::<false>(v))
            };
            if size_of::<T>() == 8 || !y.iter().fold(false, |near, &v| near | near_midpoint(v)) {
                *chunk = y.map(&cast);
                if GRAD {
                    saved.extend(if center {
                        a.map(gelu_center::<true>)
                    } else {
                        a.map(gelu_poly::<true>)
                    });
                }
                continue;
            }
        }
        // Outliers should not force neighbouring values through the erf series.
        for (&v, dst) in a.iter().zip(chunk) {
            if size_of::<T>() == 4 && !TANH && v.abs() <= 2.5 {
                let y = v * gelu_poly::<false>(v);
                if size_of::<T>() == 8 || !near_midpoint(y) {
                    *dst = cast(y);
                    if GRAD {
                        saved.push(gelu_poly::<true>(v));
                    }
                    continue;
                }
            }
            let (y, slope) = gelu_scalar::<TANH, GRAD>(v);
            *dst = cast(y);
            if GRAD {
                saved.push(slope);
            }
        }
    }
    for (&v, dst) in tail.iter().zip(rest) {
        let (y, slope) = gelu_scalar::<TANH, GRAD>(v.into());
        *dst = cast(y);
        if GRAD {
            saved.push(slope);
        }
    }
}

// Validate each tile independently. A single outlier must not force the rest
// of a tensor through the short-block path. The polynomials share powers
// of x. Publish the slopes only once rounding has been resolved.
fn gelu_f32<const TANH: bool, const GRAD: bool>(x: &[f32], out: &mut [f32], saved: &mut Vec<f64>) {
    const W: usize = 32;
    if TANH {
        return gelu_rows::<_, true, GRAD, 4>(x, out, saved, |y| y as f32);
    }
    let (blocks, tail) = x.as_chunks::<W>();
    let (dst, rest) = out.as_chunks_mut::<W>();
    for (block, chunk) in blocks.iter().zip(dst) {
        if block.iter().fold(true, |ok, v| ok & (v.abs() <= 1.25)) {
            let mut slopes = [0.; W];
            let mut retry = false;
            for i in 0..W {
                let v = f64::from(block[i]);
                let y = v * gelu_center::<false>(v);
                chunk[i] = y as f32;
                retry |= near_midpoint(y);
                if GRAD {
                    slopes[i] = gelu_center::<true>(v);
                }
            }
            if !retry {
                if GRAD {
                    saved.extend_from_slice(&slopes);
                }
                continue;
            }
        }
        gelu_rows::<_, false, GRAD, 4>(block, chunk, saved, |y| y as f32);
    }
    gelu_rows::<_, false, GRAD, 4>(tail, rest, saved, |y| y as f32);
}

impl Tensor {
    pub(super) fn gelu_values<const TANH: bool>(&self) -> Result<Self> {
        let name = if TANH {
            "tensor::gelu_tanh"
        } else {
            "tensor::gelu"
        };
        if !matches!(self.dtype(), super::DType::F32 | super::DType::F64) {
            return self.unary(
                name,
                |x| gelu_scalar::<TANH, false>(x).0,
                |x, _| gelu_scalar::<TANH, true>(x).1,
            );
        }
        let _profile = crate::profiler::record_operation(name, &[self]);
        let track = is_grad_enabled() && self.requires_grad();
        let mut slopes = Vec::with_capacity(if track { self.numel() } else { 0 });
        let y = if self.dtype() == super::DType::F32 {
            Self::cpu_f32_destination(self.shape(), |out| {
                self.with_f32_data(|x| {
                    if track {
                        gelu_f32::<TANH, true>(x, out, &mut slopes)
                    } else {
                        gelu_f32::<TANH, false>(x, out, &mut slopes)
                    }
                })
            })?
        } else {
            let mut out = vec![0.; self.numel()];
            self.with_f64_data(|x| {
                if track {
                    gelu_rows::<_, TANH, true, 8>(x, &mut out, &mut slopes, std::convert::identity)
                } else {
                    gelu_rows::<_, TANH, false, 8>(x, &mut out, &mut slopes, std::convert::identity)
                }
            });
            Self::new(out, self.shape())?
        };
        if !track {
            return Ok(y);
        }
        // Share the exact derivatives with the slice rule used for leaf
        // accumulation. A typed seed can be consumed in its original storage.
        let slopes = std::rc::Rc::new(slopes);
        let wide = slopes.clone();
        let y = y.with_backward(vec![self.clone()], move |seed| {
            let values = seed.iter().zip(wide.iter()).map(|(v, d)| v * d);
            let grad = if super::REUSE_BYTES.contains(&std::mem::size_of_val(seed)) {
                Self::collect_gradient(values)
            } else {
                values.collect()
            };
            Ok(vec![grad])
        });
        if self.dtype() != super::DType::F32 {
            return Ok(y);
        }
        Ok(y.with_tensor_vjp(move |_, seed| {
            let dx = Self::cpu_collect_f32(seed.shape(), |out| {
                seed.with_f32_data(|g| {
                    out.extend(
                        g.iter()
                            .zip(slopes.iter())
                            .map(|(&v, &d)| (f64::from(v) * d) as f32),
                    );
                });
            })?;
            Ok(vec![Some(dx)])
        }))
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
