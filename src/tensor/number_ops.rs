//! Exact integer division and floating representation operations.
use super::*;

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn floating(x: &Tensor) -> Result<()> {
    if x.dtype().is_floating() {
        Ok(())
    } else {
        Err(invalid("this operation requires floating input"))
    }
}
fn round_dtype(x: f64, dtype: DType) -> f64 {
    match dtype {
        DType::F16 => half::decode(half::encode(x, false), false),
        DType::BF16 => half::decode(half::encode(x, true), true),
        DType::F32 => f64::from(x as f32),
        _ => x,
    }
}
fn floor_quotient(a: f64, b: f64) -> f64 {
    if b == 0. {
        return a / b;
    }
    let remainder = a % b;
    let mut quotient = (a - remainder) / b;
    if remainder != 0. && (remainder < 0.) != (b < 0.) {
        quotient -= 1.;
    }
    if quotient == 0. {
        return 0_f64.copysign(a / b);
    }
    let floor = quotient.floor();
    floor + f64::from(quotient - floor > 0.5)
}
fn unsupported(
    data: Vec<f64>,
    shape: Vec<usize>,
    dtype: DType,
    parents: Vec<Tensor>,
    name: &'static str,
) -> Result<Tensor> {
    Tensor::operation_with_dtype(data, shape, dtype, parents, move |_| {
        Err(Error::Autograd(format!(
            "{name} backward is not implemented"
        )))
    })
    .map(|out| {
        out.with_graph_backward(move |_| {
            Err(Error::Autograd(format!(
                "{name} backward is not implemented"
            )))
        })
    })
}
fn division(a: &Tensor, b: &Tensor, mode: u8) -> Result<Tensor> {
    let dtype = a.dtype().promote(b.dtype());
    if dtype == DType::Bool {
        return Err(invalid(
            "division/remainder does not support all-Bool operands",
        ));
    }
    let a = a.to_dtype(dtype)?;
    let b = b.to_dtype(dtype)?;
    let shape = broadcast_shape(&a.shape(), &b.shape())?;
    let am = broadcast_map(&shape, &a.shape());
    let bm = broadcast_map(&shape, &b.shape());
    if dtype == DType::I64 {
        let av = a.data_i64()?;
        let bv = b.data_i64()?;
        let data = am
            .iter()
            .zip(&bm)
            .map(|(&i, &j)| {
                let (x, y) = (av[i], bv[j]);
                if y == 0 {
                    return Err(invalid("integer division/remainder by zero"));
                }
                if mode == 2 {
                    let quotient = x
                        .checked_div(y)
                        .ok_or_else(|| invalid("integer floor quotient overflow"))?;
                    let remainder = x.checked_rem(y).expect("nonoverflowing quotient");
                    Ok(quotient - i64::from(remainder != 0 && (remainder < 0) != (y < 0)))
                } else {
                    let remainder = if x == i64::MIN && y == -1 { 0 } else { x % y };
                    Ok(
                        if mode == 0 && remainder != 0 && (remainder < 0) != (y < 0) {
                            remainder + y
                        } else {
                            remainder
                        },
                    )
                }
            })
            .collect::<Result<Vec<_>>>()?;
        return Tensor::from_i64(data, shape);
    }
    let av = a.data();
    let bv = b.data();
    let data = am
        .iter()
        .zip(&bm)
        .map(|(&i, &j)| {
            let (x, y) = (av[i], bv[j]);
            if mode == 2 {
                floor_quotient(x, y)
            } else {
                let mut r = x % y;
                if mode == 0 && r != 0. && (r < 0.) != (y < 0.) {
                    r += y;
                }
                r
            }
        })
        .collect();
    if mode == 2 {
        return unsupported(data, shape, dtype, vec![a, b], "floor_divide");
    }
    let q = am
        .iter()
        .zip(&bm)
        .map(|(&i, &j)| {
            let quotient = round_dtype(av[i] / bv[j], dtype);
            if mode == 0 {
                quotient.floor()
            } else {
                quotient.trunc()
            }
        })
        .collect::<Vec<_>>();
    let coefficients = Tensor::new_with_dtype(q.clone(), shape.clone(), dtype)?;
    let ashape = a.shape();
    let bshape = b.shape();
    Tensor::operation_with_dtype(data, shape, dtype, vec![a, b], move |g| {
        let mut da = vec![0.; av.len()];
        let mut db = vec![0.; bv.len()];
        for (((&i, &j), &q), &g) in am.iter().zip(&bm).zip(&q).zip(g) {
            da[i] += g;
            db[j] -= g * q;
        }
        Ok(vec![da, db])
    })
    .map(|out| {
        out.with_graph_backward(move |g| {
            Ok(vec![
                g.unbroadcast(&ashape)?,
                g.mul(&coefficients)?.neg()?.unbroadcast(&bshape)?,
            ])
        })
    })
}

fn split_float(x: f64) -> (f64, i64) {
    if x == 0. || !x.is_finite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    if exponent == 0 {
        let (mantissa, exponent) = split_float(x * 18_014_398_509_481_984.); // 2^54
        return (mantissa, exponent - 54);
    }
    (
        f64::from_bits((bits & (0x800f_ffff_ffff_ffff)) | (1022_u64 << 52)),
        exponent - 1022,
    )
}
fn scale_float(x: f64, exponent: i64) -> f64 {
    if x == 0. || !x.is_finite() {
        return x;
    }
    let (mantissa, current) = split_float(x);
    let total = i128::from(current) + i128::from(exponent);
    if total > 1024 {
        return f64::INFINITY.copysign(x);
    }
    if total < -1074 {
        return 0_f64.copysign(x);
    }
    if total == 1024 {
        return (mantissa * 2_f64.powi(1023)) * 2.;
    }
    if total < -1022 {
        return (mantissa * 2_f64.powi((total + 1074) as i32)) * f64::from_bits(1);
    }
    mantissa * 2_f64.powi(total as i32)
}
fn zero_derivative(input: &Tensor, data: Vec<f64>) -> Result<Tensor> {
    let count = input.numel();
    Tensor::operation_with_dtype(
        data,
        input.shape(),
        input.dtype(),
        vec![input.clone()],
        move |_| Ok(vec![vec![0.; count]]),
    )
    .map(|out| out.with_graph_backward(|g| Ok(vec![g.zeros_like()?])))
}

impl Tensor {
    /// Remainder with the sign of the divisor (away from exact signed zero).
    /// I64 remains exact; floating derivatives use the selected floor quotient.
    pub fn remainder(&self, other: &Tensor) -> Result<Tensor> {
        let _profile = crate::profiler::record_operation("tensor::remainder", &[self, other]);
        division(self, other, 0)
    }
    /// Truncating remainder, with the sign of the dividend.
    pub fn fmod(&self, other: &Tensor) -> Result<Tensor> {
        let _profile = crate::profiler::record_operation("tensor::fmod", &[self, other]);
        division(self, other, 1)
    }
    /// Floor quotient. Integer zero division and MIN/-1 overflow return errors;
    /// floating backward is explicitly unsupported, following the CPU baseline.
    pub fn floor_divide(&self, other: &Tensor) -> Result<Tensor> {
        let _profile = crate::profiler::record_operation("tensor::floor_divide", &[self, other]);
        division(self, other, 2)
    }
    pub fn trunc(&self) -> Result<Tensor> {
        if self.dtype() == DType::I64 {
            return Ok(self.copy());
        }
        floating(self)?;
        let _profile = crate::profiler::record_operation("tensor::trunc", &[self]);
        zero_derivative(self, self.data().iter().map(|x| x.trunc()).collect())
    }
    /// Signed fractional part; derivatives are identity, including negative x.
    pub fn frac(&self) -> Result<Tensor> {
        floating(self)?;
        let _profile = crate::profiler::record_operation("tensor::frac", &[self]);
        Tensor::operation_with_dtype(
            self.data().iter().map(|x| x.fract()).collect(),
            self.shape(),
            self.dtype(),
            vec![self.clone()],
            |g| Ok(vec![g.to_vec()]),
        )
        .map(|out| out.with_graph_backward(|g| Ok(vec![g.clone()])))
    }
    /// Ties-to-even decimal rounding of floating input. Extremely large positive
    /// decimals retain finite x, negative decimals produce signed zero. Finite
    /// intermediate overflow is avoided; native overflow artifacts are not copied.
    pub fn round_decimals(&self, decimals: i32) -> Result<Tensor> {
        floating(self)?;
        let _profile = crate::profiler::record_operation("tensor::round_decimals", &[self]);
        let data = self
            .data()
            .iter()
            .map(|&x| {
                if !x.is_finite() || x == 0. || decimals > 323 {
                    x
                } else if decimals > 308 {
                    // A direct 10^decimals would overflow, although tiny x can
                    // still need rounding. Both multipliers remain finite.
                    let tail = 10_f64.powi(decimals - 308);
                    let product = (x * 1e308) * tail;
                    if product.is_infinite() {
                        x
                    } else {
                        (product.round_ties_even() / tail) / 1e308
                    }
                } else if decimals < -308 {
                    0_f64.copysign(x)
                } else if decimals >= 0 {
                    let scale = 10_f64.powi(decimals);
                    let product = x * scale;
                    if product.is_infinite() {
                        x
                    } else {
                        product.round_ties_even() / scale
                    }
                } else {
                    let scale = 10_f64.powi(-decimals);
                    (x / scale).round_ties_even() * scale
                }
            })
            .collect();
        zero_derivative(self, data)
    }
    /// Copy the sign bit of another floating tensor, with broadcast/promotion.
    /// The sign source has zero gradient; zero magnitudes have zero derivative.
    pub fn copysign(&self, other: &Tensor) -> Result<Tensor> {
        floating(self)?;
        floating(other)?;
        let _profile = crate::profiler::record_operation("tensor::copysign", &[self, other]);
        let dtype = self.dtype().promote(other.dtype());
        let a = self.to_dtype(dtype)?;
        let b = other.to_dtype(dtype)?;
        let shape = broadcast_shape(&a.shape(), &b.shape())?;
        let am = broadcast_map(&shape, &a.shape());
        let bm = broadcast_map(&shape, &b.shape());
        let av = a.data();
        let bv = b.data();
        let data = am
            .iter()
            .zip(&bm)
            .map(|(&i, &j)| av[i].copysign(bv[j]))
            .collect::<Vec<_>>();
        let factors = am
            .iter()
            .zip(&data)
            .map(|(&i, &y)| if av[i] == 0. { 0. } else { y / av[i] })
            .collect::<Vec<_>>();
        let mask = Tensor::from_bool(am.iter().map(|&i| av[i] == 0.).collect(), shape.clone())?;
        let coefficients = Tensor::new_with_dtype(factors.clone(), shape.clone(), dtype)?;
        let ashape = a.shape();
        let bshape = b.shape();
        Tensor::operation_with_dtype(data, shape, dtype, vec![a, b], move |g| {
            let mut da = vec![0.; av.len()];
            for ((&i, &factor), &g) in am.iter().zip(&factors).zip(g) {
                if av[i] != 0. {
                    da[i] += g * factor;
                }
            }
            Ok(vec![da, vec![0.; bv.len()]])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                Ok(vec![
                    Tensor::where_cond(&mask, &g.zeros_like()?, &g.mul(&coefficients)?)?
                        .unbroadcast(&ashape)?,
                    Tensor::full(&bshape, 0., dtype)?,
                ])
            })
        })
    }
    /// Read sign bits without creating a gradient graph, including signed NaNs.
    pub fn signbit(&self) -> Result<Tensor> {
        let values = match self.dtype() {
            DType::I64 => self.data_i64()?.iter().map(|&x| x < 0).collect(),
            DType::Bool => vec![false; self.numel()],
            _ => self.data().iter().map(|x| x.is_sign_negative()).collect(),
        };
        Tensor::from_bool(values, self.shape())
    }
    /// Adjacent representable floating values toward another tensor. Dtypes must
    /// match; backward explicitly errors rather than silently detaching inputs.
    pub fn nextafter(&self, other: &Tensor) -> Result<Tensor> {
        floating(self)?;
        if self.dtype() != other.dtype() {
            return Err(invalid("nextafter requires matching floating dtypes"));
        }
        let _profile = crate::profiler::record_operation("tensor::nextafter", &[self, other]);
        let shape = broadcast_shape(&self.shape(), &other.shape())?;
        let am = broadcast_map(&shape, &self.shape());
        let bm = broadcast_map(&shape, &other.shape());
        let av = self.data();
        let bv = other.data();
        let dtype = self.dtype();
        let mut raw = Vec::new();
        let mut data = Vec::with_capacity(am.len());
        for (&i, &j) in am.iter().zip(&bm) {
            let (x, y) = (av[i], bv[j]);
            let value = if matches!(dtype, DType::F16 | DType::BF16) {
                let bits = if x.is_nan() || y.is_nan() {
                    half::encode(x + y, dtype == DType::BF16)
                } else if x == y {
                    other.value_half_bits(j)?
                } else if x == 0. {
                    1 | if y.is_sign_negative() { 0x8000 } else { 0 }
                } else {
                    let bits = self.value_half_bits(i)?;
                    if (x > 0.) == (y > x) {
                        bits + 1
                    } else {
                        bits - 1
                    }
                };
                raw.push(bits);
                half::decode(bits, dtype == DType::BF16)
            } else if x.is_nan() || y.is_nan() {
                x + y
            } else if x == y {
                y
            } else if dtype == DType::F32 {
                f64::from(if y > x {
                    (x as f32).next_up()
                } else {
                    (x as f32).next_down()
                })
            } else if y > x {
                x.next_up()
            } else {
                x.next_down()
            };
            data.push(value);
        }
        unsupported(
            data,
            shape,
            dtype,
            vec![self.clone(), other.clone()],
            "nextafter",
        )
        .map(|out| {
            out.with_preserved_half_storage(
                matches!(dtype, DType::F16 | DType::BF16).then_some(raw),
            )
        })
    }
    /// Binary mantissa and I64 exponent: input = mantissa * 2^exponent.
    /// The exponent is discrete; the mantissa retains its local linear VJP.
    pub fn frexp(&self) -> Result<(Tensor, Tensor)> {
        floating(self)?;
        let _profile = crate::profiler::record_operation("tensor::frexp", &[self]);
        let (data, exponents): (Vec<_>, Vec<_>) = self.data().into_iter().map(split_float).unzip();
        let inverse = Tensor::from_i64(exponents.iter().map(|&e| -e).collect(), self.shape())?;
        let numerical = inverse.clone();
        let shape = self.shape();
        let dtype = self.dtype();
        let mantissa = Tensor::operation_with_dtype(
            data,
            shape.clone(),
            dtype,
            vec![self.clone()],
            move |g| {
                no_grad(|| {
                    Ok(vec![
                        Tensor::new_with_dtype(g.to_vec(), shape.clone(), dtype)?
                            .ldexp(&numerical)?
                            .data(),
                    ])
                })
            },
        )?
        .with_graph_backward(move |g| Ok(vec![g.ldexp(&inverse)?]));
        Ok((mantissa, Tensor::from_i64(exponents, self.shape())?))
    }
    /// Scale by integer binary exponents, with broadcasting and analytic VJP.
    /// Scaling avoids materializing an overflowing or underflowing 2^exponent.
    pub fn ldexp(&self, exponent: &Tensor) -> Result<Tensor> {
        floating(self)?;
        if exponent.dtype() != DType::I64 {
            return Err(invalid("ldexp exponent must be I64"));
        }
        let _profile = crate::profiler::record_operation("tensor::ldexp", &[self, exponent]);
        let shape = broadcast_shape(&self.shape(), &exponent.shape())?;
        let am = broadcast_map(&shape, &self.shape());
        let em = broadcast_map(&shape, &exponent.shape());
        let a = self.data();
        let e = exponent.data_i64()?;
        let data = am
            .iter()
            .zip(&em)
            .map(|(&i, &j)| scale_float(a[i], e[j]))
            .collect();
        let saved = Tensor::from_i64(em.iter().map(|&i| e[i]).collect(), shape.clone())?;
        let numerical = saved.clone();
        let original = self.shape();
        let backshape = original.clone();
        let dtype = self.dtype();
        Tensor::operation_with_dtype(data, shape.clone(), dtype, vec![self.clone()], move |g| {
            no_grad(|| {
                Ok(vec![
                    Tensor::new_with_dtype(g.to_vec(), shape.clone(), dtype)?
                        .ldexp(&numerical)?
                        .unbroadcast(&backshape)?
                        .data(),
                ])
            })
        })
        .map(|out| {
            out.with_graph_backward(move |g| Ok(vec![g.ldexp(&saved)?.unbroadcast(&original)?]))
        })
    }
}
