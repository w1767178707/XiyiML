//! Stable log-domain arithmetic and differentiable tensor-product features.
use super::*;

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

fn floating_pair(a: &Tensor, b: &Tensor) -> Result<()> {
    if !a.dtype().is_floating() || !b.dtype().is_floating() {
        return Err(invalid("this operation requires floating tensors"));
    }
    Ok(())
}

fn log_add(a: &Tensor, b: &Tensor, base2: bool) -> Result<Tensor> {
    floating_pair(a, b)?;
    let dtype = a.dtype().promote(b.dtype());
    let a = a.to_dtype(dtype)?;
    let b = b.to_dtype(dtype)?;
    let shape = broadcast_shape(&a.shape(), &b.shape())?;
    let am = broadcast_map(&shape, &a.shape());
    let bm = broadcast_map(&shape, &b.shape());
    let av = a.data();
    let bv = b.data();
    let factor = if base2 { std::f64::consts::LN_2 } else { 1. };
    let data = am
        .iter()
        .zip(&bm)
        .map(|(&i, &j)| {
            let (x, y) = (av[i], bv[j]);
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if x == y {
                x + std::f64::consts::LN_2 / factor
            } else {
                x.max(y) + (-(x - y).abs() * factor).exp().ln_1p() / factor
            }
        })
        .collect();
    let ga = a.clone();
    let gb = b.clone();
    Tensor::operation_with_dtype(data, shape, dtype, vec![a, b], move |g| {
        let mut da = vec![0.; av.len()];
        let mut db = vec![0.; bv.len()];
        for ((&i, &j), &seed) in am.iter().zip(&bm).zip(g) {
            da[i] += seed / (1. + ((bv[j] - av[i]) * factor).exp());
            db[j] += seed / (1. + ((av[i] - bv[j]) * factor).exp());
        }
        Ok(vec![da, db])
    })
    .map(|out| {
        out.with_graph_backward(move |g| {
            Ok(vec![
                g.mul(&ga.sub(&gb)?.scale(factor)?.sigmoid()?)?
                    .unbroadcast(&ga.shape())?,
                g.mul(&gb.sub(&ga)?.scale(factor)?.sigmoid()?)?
                    .unbroadcast(&gb.shape())?,
            ])
        })
    })
}

impl Tensor {
    /// Stable log(exp(self) + exp(other)), with broadcasting and float promotion.
    /// Equal +/-infinities preserve the forward limit and have NaN gradients,
    /// following the CPU reference. Finite smooth paths support graph VJPs.
    pub fn logaddexp(&self, other: &Tensor) -> Result<Tensor> {
        let _profile = crate::profiler::record_operation("tensor::logaddexp", &[self, other]);
        log_add(self, other, false)
    }

    /// Base-two counterpart of logaddexp: log2(2^self + 2^other).
    pub fn logaddexp2(&self, other: &Tensor) -> Result<Tensor> {
        let _profile = crate::profiler::record_operation("tensor::logaddexp2", &[self, other]);
        log_add(self, other, true)
    }

    /// N-dimensional Kronecker product, padding smaller rank with leading ones.
    /// Index maps avoid a temporary tensor with twice the input rank. Integer
    /// products use exact wrapping I64 arithmetic; Bool uses logical AND.
    pub fn kron(&self, other: &Tensor) -> Result<Tensor> {
        let _profile = crate::profiler::record_operation("tensor::kron", &[self, other]);
        let rank = self.ndim().max(other.ndim());
        let padded = |x: &Tensor| {
            let mut s = vec![1; rank - x.ndim()];
            s.extend(x.shape());
            s
        };
        let a = padded(self);
        let b = padded(other);
        let shape = a
            .iter()
            .zip(&b)
            .map(|(&a, &b)| {
                a.checked_mul(b)
                    .ok_or_else(|| Error::InvalidShape("kron axis size overflow".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let count = elements(&shape)?;
        let output_stride = strides(&shape);
        let mut am = Vec::with_capacity(count);
        let mut bm = Vec::with_capacity(count);
        for i in 0..count {
            let (mut ai, mut bi) = (0, 0);
            for d in 0..rank {
                let coordinate = i / output_stride[d] % shape[d];
                ai = ai * a[d] + coordinate / b[d];
                bi = bi * b[d] + coordinate % b[d];
            }
            am.push(ai);
            bm.push(bi);
        }
        let dtype = self.dtype().promote(other.dtype());
        self.to_dtype(dtype)?
            .take_map(am, shape.clone())?
            .mul(&other.to_dtype(dtype)?.take_map(bm, shape)?)
    }

    /// Vandermonde matrix of a vector. None selects the vector length as the
    /// number of columns; increasing=true orders powers from zero upwards.
    /// Multiplication-based powers preserve I64 and polynomial high derivatives
    /// at zero. Bool is promoted to I64. Empty outputs retain their graph.
    pub fn vander(&self, columns: Option<usize>, increasing: bool) -> Result<Tensor> {
        let _profile = crate::profiler::record_operation("tensor::vander", &[self]);
        if self.ndim() != 1 {
            return Err(invalid("vander requires a one-dimensional input"));
        }
        let input = if self.dtype() == DType::Bool {
            self.to_dtype(DType::I64)?
        } else {
            self.clone()
        };
        let columns = columns.unwrap_or(self.numel());
        let shape = vec![self.numel(), columns];
        if elements(&shape)? == 0 {
            return input.take_map(vec![], shape);
        }
        let one = if input.dtype().is_floating() {
            input.powf(0.)?
        } else {
            Self::from_i64(vec![1; input.numel()], input.shape())?
        };
        let mut powers = Vec::with_capacity(columns);
        powers.push(one);
        if columns > 1 {
            powers.push(input.clone());
        }
        while powers.len() < columns {
            powers.push(powers.last().expect("one power").mul(&input)?);
        }
        if !increasing {
            powers.reverse();
        }
        Self::stack(&powers, 1)
    }

    /// Broadcasted interpolation/extrapolation with differentiable tensor weight.
    /// All three tensors must have one matching floating dtype. The forward
    /// expression switches around |weight|=0.5 to reduce endpoint roundoff.
    pub fn lerp(&self, end: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let _profile = crate::profiler::record_operation("tensor::lerp", &[self, end, weight]);
        floating_pair(self, end)?;
        if self.dtype() != end.dtype() || self.dtype() != weight.dtype() {
            return Err(invalid(
                "lerp inputs and tensor weight need one floating dtype",
            ));
        }
        let difference = end.sub(self)?;
        let small = weight.abs()?.lt(&Self::full(&[], 0.5, weight.dtype())?)?;
        let start_expression = self.add(&weight.mul(&difference)?)?;
        let end_expression = end.sub(&weight.neg()?.add_scalar(1.)?.mul(&difference)?)?;
        Self::where_cond(&small, &start_expression, &end_expression)
    }

    /// Scalar-weight interpolation. The weight is represented in the input dtype.
    pub fn lerp_scalar(&self, end: &Tensor, weight: f64) -> Result<Tensor> {
        self.lerp(end, &Self::full(&[], weight, self.dtype())?)
    }

    /// self + value*tensor1*tensor2 with broadcasting. This is a compositional
    /// CPU reference, not a hardware fused multiply-add kernel. Bool is rejected;
    /// an all-I64 call requires an exactly representable integral value.
    pub fn addcmul(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> Result<Tensor> {
        let _profile =
            crate::profiler::record_operation("tensor::addcmul", &[self, tensor1, tensor2]);
        if [self, tensor1, tensor2]
            .iter()
            .any(|x| x.dtype() == DType::Bool)
        {
            return Err(invalid("addcmul does not support Bool"));
        }
        let dtype = self
            .dtype()
            .promote(tensor1.dtype())
            .promote(tensor2.dtype());
        let input = self.to_dtype(dtype)?;
        let product = tensor1.to_dtype(dtype)?.mul(&tensor2.to_dtype(dtype)?)?;
        if dtype == DType::I64 {
            if !value.is_finite()
                || value.fract() != 0.
                || value < i64::MIN as f64
                || value >= -(i64::MIN as f64)
            {
                return Err(invalid("I64 addcmul value must fit an integral I64 scalar"));
            }
            input.add(&product.mul(&Self::from_i64(vec![value as i64], vec![])?)?)
        } else {
            input.add(&product.scale(value)?)
        }
    }

    /// self + value*tensor1/tensor2 with broadcasting. The divided tensors must
    /// be floating; division by zero retains IEEE NaN/Inf behavior.
    pub fn addcdiv(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> Result<Tensor> {
        let _profile =
            crate::profiler::record_operation("tensor::addcdiv", &[self, tensor1, tensor2]);
        floating_pair(tensor1, tensor2)?;
        if self.dtype() == DType::Bool {
            return Err(invalid("addcdiv does not support Bool input"));
        }
        let dtype = self
            .dtype()
            .promote(tensor1.dtype())
            .promote(tensor2.dtype());
        self.to_dtype(dtype)?.add(
            &tensor1
                .to_dtype(dtype)?
                .div(&tensor2.to_dtype(dtype)?)?
                .scale(value)?,
        )
    }
}
