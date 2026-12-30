//! Shrinkage functions, continuous ELU and shape-aware layers.
use super::Module;
use crate::{DType, Error, Result, Tensor};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn floating(input: &Tensor) -> Result<()> {
    if !input.dtype().is_floating() {
        return Err(invalid("this activation requires a floating tensor"));
    }
    Ok(())
}
fn positive_alpha(alpha: f64) -> Result<()> {
    if !alpha.is_finite() || alpha <= 0. {
        return Err(invalid("CELU alpha must be finite and positive"));
    }
    Ok(())
}
fn shrink_lambda(lambda: f64) -> Result<()> {
    if !lambda.is_finite() || lambda < 0. {
        return Err(invalid("shrink lambda must be finite and nonnegative"));
    }
    Ok(())
}

// Preserve a scalar's F64 value without quantizing it to half storage or taking
// an overflowing reciprocal. The graph rule is the same constant division.
fn divide_scalar(input: &Tensor, divisor: f64) -> Result<Tensor> {
    Tensor::operation_with_dtype(
        input.data().iter().map(|v| v / divisor).collect(),
        input.shape(),
        input.dtype(),
        vec![input.clone()],
        move |g| Ok(vec![g.iter().map(|v| v / divisor).collect()]),
    )
    .map(|out| out.with_graph_backward(move |g| Ok(vec![divide_scalar(g, divisor)?])))
}

/// Continuous ELU: x for x>0, otherwise alpha*expm1(x/alpha).
/// Alpha is a fixed positive scalar; all floating storage dtypes are supported.
/// At zero the first derivative is one and the second derivative is zero,
/// following PyTorch's fixed boundary convention.
pub fn celu(input: &Tensor, alpha: f64) -> Result<Tensor> {
    let _profile = crate::profiler::record_operation("nn::celu", &[input]);
    floating(input)?;
    positive_alpha(alpha)?;
    let values = input.data();
    let coefficients = values
        .iter()
        .map(|&v| if v > 0. { 1. } else { (v / alpha).exp() })
        .collect::<Vec<_>>();
    let negative = Tensor::from_bool(
        values.iter().map(|&v| v < 0. || v.is_nan()).collect(),
        input.shape(),
    )?;
    let saved = input.clone();
    Tensor::operation_with_dtype(
        values
            .iter()
            .map(|&v| {
                if v <= 0. {
                    alpha * (v / alpha).exp_m1()
                } else {
                    v
                }
            })
            .collect(),
        input.shape(),
        input.dtype(),
        vec![input.clone()],
        move |g| {
            Ok(vec![
                g.iter().zip(&coefficients).map(|(g, c)| g * c).collect(),
            ])
        },
    )
    .map(|out| {
        out.with_graph_backward(move |g| {
            // Sanitize the inactive positive branch before exp so large positive
            // values never introduce Inf*0 into a finite high-order derivative.
            let work = saved.to_dtype(DType::F64)?;
            let safe = Tensor::where_cond(&negative, &work, &work.zeros_like()?)?;
            let slope = Tensor::where_cond(
                &negative,
                &divide_scalar(&safe, alpha)?.exp()?,
                &Tensor::full(&[], 1., DType::F64)?,
            )?;
            Ok(vec![
                g.to_dtype(DType::F64)?.mul(&slope)?.to_dtype(g.dtype())?,
            ])
        })
    })
}

/// Replace x<=threshold with value, retaining every other value (including NaN).
/// At the threshold, backward is zero. Both scalar options must be finite.
/// Comparisons use F32 opmath for F16/BF16/F32 and F64 for F64.
pub fn threshold(input: &Tensor, threshold: f64, value: f64) -> Result<Tensor> {
    let _profile = crate::profiler::record_operation("nn::threshold", &[input]);
    floating(input)?;
    if !threshold.is_finite() || !value.is_finite() {
        return Err(invalid("threshold and replacement must be finite"));
    }
    let compare_dtype = if input.dtype() == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    if threshold.abs() > compare_dtype.max_finite().expect("floating")
        || value.abs() > input.dtype().max_finite().expect("floating")
    {
        return Err(invalid(
            "threshold/replacement exceeds its comparison/storage scalar range",
        ));
    }
    // Native threshold compares in opmath precision (F32 for half storage).
    let threshold = if input.dtype() == DType::F64 {
        threshold
    } else {
        f64::from(threshold as f32)
    };
    let replaced = Tensor::from_bool(
        input.data().iter().map(|&x| x <= threshold).collect(),
        input.shape(),
    )?;
    Tensor::where_cond(&replaced, &Tensor::full(&[], value, input.dtype())?, input)
}

/// Soft shrinkage. The closed interval maps to positive zero. The derivative
/// vanishes at both endpoints and on NaN inputs.
/// Lambda is represented in the input storage dtype before comparison.
pub fn softshrink(input: &Tensor, lambda: f64) -> Result<Tensor> {
    let _profile = crate::profiler::record_operation("nn::softshrink", &[input]);
    floating(input)?;
    shrink_lambda(lambda)?;
    if lambda > input.dtype().max_finite().expect("floating") {
        return Err(invalid(
            "shrink lambda exceeds the input storage scalar range",
        ));
    }
    // Shrink kernels quantize lambda to the scalar storage dtype before the
    // comparison; this differs from threshold's half opmath convention.
    let lambda = Tensor::full(&[], lambda, input.dtype())?.item()?;
    let values = input.data();
    let inactive = values
        .iter()
        .map(|&x| x.is_nan() || (x >= -lambda && x <= lambda))
        .collect::<Vec<_>>();
    let mask = Tensor::from_bool(inactive.clone(), input.shape())?;
    Tensor::operation_with_dtype(
        values
            .iter()
            .map(|&x| {
                if x > lambda {
                    x - lambda
                } else if x < -lambda {
                    x + lambda
                } else if x.is_nan() {
                    x
                } else {
                    0.
                }
            })
            .collect(),
        input.shape(),
        input.dtype(),
        vec![input.clone()],
        move |g| {
            Ok(vec![
                g.iter()
                    .zip(&inactive)
                    .map(|(&g, &off)| if off { 0. } else { g })
                    .collect(),
            ])
        },
    )
    .map(|out| {
        out.with_graph_backward(move |g| Ok(vec![Tensor::where_cond(&mask, &g.zeros_like()?, g)?]))
    })
}

/// Keep values strictly outside [-lambda,lambda], replacing the closed interval
/// with positive zero. Preserve NaN payloads while blocking their gradient.
/// Lambda is represented in the input storage dtype before comparison.
pub fn hardshrink(input: &Tensor, lambda: f64) -> Result<Tensor> {
    let _profile = crate::profiler::record_operation("nn::hardshrink", &[input]);
    floating(input)?;
    shrink_lambda(lambda)?;
    if lambda > input.dtype().max_finite().expect("floating") {
        return Err(invalid(
            "shrink lambda exceeds the input storage scalar range",
        ));
    }
    let lambda = Tensor::full(&[], lambda, input.dtype())?.item()?;
    let values = input.data();
    let inactive = Tensor::from_bool(
        values
            .iter()
            .map(|&x| x >= -lambda && x <= lambda)
            .collect(),
        input.shape(),
    )?;
    let result = Tensor::where_cond(&inactive, &input.zeros_like()?, input)?;
    if result.requires_grad() && values.iter().any(|x| x.is_nan()) {
        let nan = Tensor::from_bool(values.iter().map(|x| x.is_nan()).collect(), input.shape())?;
        return Tensor::where_cond(&nan, &input.detach(), &result);
    }
    Ok(result)
}

/// Continuous ELU with a fixed positive alpha.
#[derive(Clone, Copy, Debug)]
pub struct Celu {
    pub alpha: f64,
}
impl Celu {
    pub fn new(alpha: f64) -> Result<Self> {
        positive_alpha(alpha)?;
        Ok(Self { alpha })
    }
}
impl Default for Celu {
    fn default() -> Self {
        Self { alpha: 1. }
    }
}
impl Module for Celu {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        celu(input, self.alpha)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

/// Fixed scalar threshold and replacement value.
#[derive(Clone, Copy, Debug)]
pub struct Threshold {
    pub threshold: f64,
    pub value: f64,
}
impl Threshold {
    pub fn new(threshold: f64, value: f64) -> Result<Self> {
        if !threshold.is_finite() || !value.is_finite() {
            return Err(invalid("threshold and replacement must be finite"));
        }
        Ok(Self { threshold, value })
    }
}
impl Module for Threshold {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        threshold(input, self.threshold, self.value)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

/// Soft shrinkage with a nonnegative threshold, default 0.5.
#[derive(Clone, Copy, Debug)]
pub struct Softshrink {
    pub lambda: f64,
}
impl Softshrink {
    pub fn new(lambda: f64) -> Result<Self> {
        shrink_lambda(lambda)?;
        Ok(Self { lambda })
    }
}
impl Default for Softshrink {
    fn default() -> Self {
        Self { lambda: 0.5 }
    }
}
impl Module for Softshrink {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        softshrink(input, self.lambda)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

/// Hard shrinkage with a nonnegative threshold, default 0.5.
#[derive(Clone, Copy, Debug)]
pub struct Hardshrink {
    pub lambda: f64,
}
impl Hardshrink {
    pub fn new(lambda: f64) -> Result<Self> {
        shrink_lambda(lambda)?;
        Ok(Self { lambda })
    }
}
impl Default for Hardshrink {
    fn default() -> Self {
        Self { lambda: 0.5 }
    }
}
impl Module for Hardshrink {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        hardshrink(input, self.lambda)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

/// Channel softmax of an unbatched CHW or batched NCHW tensor.
#[derive(Clone, Copy, Debug, Default)]
pub struct Softmax2d;
impl Module for Softmax2d {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        match input.ndim() {
            3 => input.softmax(0),
            4 => input.softmax(1),
            _ => Err(invalid("Softmax2d requires rank 3 (CHW) or 4 (NCHW)")),
        }
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

/// Split one selected axis into a nonempty shape, preserving strided storage.
#[derive(Clone, Debug)]
pub struct Unflatten {
    dim: isize,
    sizes: Vec<isize>,
}
impl Unflatten {
    pub fn new(dim: isize, sizes: Vec<isize>) -> Result<Self> {
        if sizes.is_empty()
            || sizes.len() > 32
            || sizes.iter().filter(|&&n| n == -1).count() > 1
            || sizes.iter().any(|&n| n < -1)
        {
            return Err(invalid(
                "Unflatten sizes must be nonempty with at most one inferred -1",
            ));
        }
        Ok(Self { dim, sizes })
    }
    pub fn dim(&self) -> isize {
        self.dim
    }
    pub fn sizes(&self) -> &[isize] {
        &self.sizes
    }
}
impl Module for Unflatten {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.unflatten(self.dim, &self.sizes)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}
