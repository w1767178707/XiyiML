//! Additional scalar continuous families for F32/F64 CPU research.
//!
//! Densities and inverse CDFs are differentiable on the interior of their
//! supports. Unverified/singular endpoint derivatives explicitly reject backward;
//! extreme-parameter overflow is not regularized. Cauchy inverse endpoints use exact mathematical infinities,
//! rather than the finite artifact produced by a rounded tangent argument.
use super::*;
use std::f64::consts::{EULER_GAMMA as EULER, PI};

fn real(x: &Tensor) -> Result<()> {
    if !matches!(x.dtype(), DType::F32 | DType::F64) {
        return Err(invalid("these continuous families require F32 or F64"));
    }
    floating(x)
}
fn real_pair(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    real(a)?;
    real(b)?;
    pair(a, b)
}
fn open_noise(shape: &[usize], dtype: DType, rng: &mut Rng) -> Result<Tensor> {
    Tensor::new_with_dtype(
        (0..shape_size(shape)?)
            .map(|_| {
                let u = open_uniform(rng);
                if dtype == DType::F32 {
                    (u as f32).clamp(f32::MIN_POSITIVE, 1. - f32::EPSILON) as f64
                } else {
                    u
                }
            })
            .collect(),
        shape.to_vec(),
        dtype,
    )
}
fn atan(x: &Tensor) -> Result<Tensor> {
    let saved = x.clone();
    let factors = x
        .data()
        .iter()
        .map(|v| 1. / (1. + v * v))
        .collect::<Vec<_>>();
    Tensor::operation_with_dtype(
        x.data().iter().map(|v| v.atan()).collect(),
        x.shape(),
        x.dtype(),
        vec![x.clone()],
        move |g| Ok(vec![g.iter().zip(&factors).map(|(g, d)| g * d).collect()]),
    )
    .map(|out| out.with_graph_backward(move |g| Ok(vec![g.div(&saved.square()?.add_scalar(1.)?)?])))
}
fn tan(x: &Tensor) -> Result<Tensor> {
    let saved = x.clone();
    let factors = x
        .data()
        .iter()
        .map(|v| 1. / v.cos().powi(2))
        .collect::<Vec<_>>();
    Tensor::operation_with_dtype(
        x.data().iter().map(|v| v.tan()).collect(),
        x.shape(),
        x.dtype(),
        vec![x.clone()],
        move |g| Ok(vec![g.iter().zip(&factors).map(|(g, d)| g * d).collect()]),
    )
    .map(|out| out.with_graph_backward(move |g| Ok(vec![g.div(&saved.cos()?.square()?)?])))
}
fn power(x: &Tensor, exponent: &Tensor) -> Result<Tensor> {
    x.log()?.mul(exponent)?.exp()
}
fn inverse_endpoint(p: &Tensor, result: &Tensor, low: f64, high: f64) -> Result<Tensor> {
    let result = Tensor::where_cond(&p.eq_tensor(&scalar(p, 0.)?)?, &scalar(p, low)?, result)?;
    Tensor::where_cond(&p.eq_tensor(&scalar(p, 1.)?)?, &scalar(p, high)?, &result)
}
fn derivative_domain(
    result: Tensor,
    input: &Tensor,
    boundary: impl Fn(f64) -> bool,
) -> Result<Tensor> {
    if !result.requires_grad() || !input.data().into_iter().any(boundary) {
        return Ok(result);
    }
    Tensor::operation_with_dtype(result.data(), result.shape(), result.dtype(), vec![result], |_| {
        Err(Error::Autograd("distribution derivative at this support endpoint/nonfinite observation is not supported; use an interior value or no_grad".into()))
    }).map(|out|out.with_graph_backward(|_|Err(Error::Autograd("distribution derivative at this support endpoint/nonfinite observation is not supported".into()))))
}
fn cdf_endpoint_domain(
    result: Tensor,
    input: &Tensor,
    boundary: impl Fn(f64) -> bool,
) -> Result<Tensor> {
    // CDF endpoint values are constant with respect to distribution parameters.
    // Only derivatives with respect to a boundary observation need rejection.
    if input.requires_grad() {
        derivative_domain(result, input, boundary)
    } else {
        Ok(result)
    }
}

/// Cauchy location/scale distribution. Its mean is undefined and variance infinite.
#[derive(Clone, Debug)]
pub struct Cauchy {
    loc: Tensor,
    scale: Tensor,
}
impl Cauchy {
    pub fn new(loc: &Tensor, scale: &Tensor) -> Result<Self> {
        positive(scale)?;
        let (loc, scale) = real_pair(loc, scale)?;
        Ok(Self { loc, scale })
    }
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}
impl ExpandableDistribution for Cauchy {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.loc.expand(b)?, &self.scale.expand(b)?)
    }
}
impl Distribution for Cauchy {
    fn batch_shape(&self) -> Vec<usize> {
        self.loc.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        Tensor::full(&self.batch_shape(), f64::NAN, self.loc.dtype())
    }
    fn variance(&self) -> Result<Tensor> {
        Tensor::full(&self.batch_shape(), f64::INFINITY, self.loc.dtype())
    }
    fn entropy(&self) -> Result<Tensor> {
        self.scale.log()?.add_scalar((4. * PI).ln())
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc.dtype(), |v| !v.is_nan())?;
        derivative_domain(
            x.sub(&self.loc)?
                .div(&self.scale)?
                .square()?
                .log1p()?
                .neg()?
                .sub(&self.scale.log()?)?
                .add_scalar(-PI.ln())?,
            x,
            |v| !v.is_finite(),
        )
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc.dtype(), |v| !v.is_nan())?;
        let finite = x.isfinite()?;
        let safe = Tensor::where_cond(&finite, x, &self.loc)?;
        let interior = atan(&safe.sub(&self.loc)?.div(&self.scale)?)?
            .scale(1. / PI)?
            .add_scalar(0.5)?;
        let limit = x.gt(&scalar(x, 0.)?)?.to_dtype(x.dtype())?;
        cdf_endpoint_domain(Tensor::where_cond(&finite, &interior, &limit)?, x, |v| {
            !v.is_finite()
        })
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.loc.dtype())?;
        // Sanitize endpoints before tan, whose rounded +/-pi/2 is not a pole.
        let interior = p
            .gt(&scalar(p, 0.)?)?
            .to_dtype(p.dtype())?
            .mul(&p.lt(&scalar(p, 1.)?)?.to_dtype(p.dtype())?)?
            .gt(&scalar(p, 0.)?)?;
        let safe = Tensor::where_cond(&interior, p, &scalar(p, 0.5)?)?;
        let out = tan(&safe.add_scalar(-0.5)?.scale(PI)?)?
            .mul(&self.scale)?
            .add(&self.loc)?;
        derivative_domain(
            inverse_endpoint(p, &out, f64::NEG_INFINITY, f64::INFINITY)?,
            p,
            |v| v == 0. || v == 1.,
        )
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        Self::new(&self.loc, &self.scale)?;
        self.icdf(&open_noise(
            &extended(sample, &self.batch_shape(), &[])?,
            self.loc.dtype(),
            rng,
        )?)
    }
}
impl KlDivergence for Cauchy {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        self.scale
            .add(&q.scale)?
            .square()?
            .add(&self.loc.sub(&q.loc)?.square()?)?
            .log()?
            .sub(&self.scale.mul(&q.scale)?.scale(4.)?.log()?)
    }
}

/// Absolute Cauchy with nonnegative support and infinite mean and variance.
#[derive(Clone, Debug)]
pub struct HalfCauchy {
    scale: Tensor,
}
impl HalfCauchy {
    pub fn new(scale: &Tensor) -> Result<Self> {
        real(scale)?;
        positive(scale)?;
        Ok(Self {
            scale: scale.clone(),
        })
    }
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}
impl ExpandableDistribution for HalfCauchy {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.scale.expand(b)?)
    }
}
impl Distribution for HalfCauchy {
    fn batch_shape(&self) -> Vec<usize> {
        self.scale.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        Tensor::full(&self.batch_shape(), f64::INFINITY, self.scale.dtype())
    }
    fn variance(&self) -> Result<Tensor> {
        self.mean()
    }
    fn entropy(&self) -> Result<Tensor> {
        self.scale.log()?.add_scalar((2. * PI).ln())
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.scale.dtype(), |v| v >= 0.)?;
        derivative_domain(
            x.div(&self.scale)?
                .square()?
                .log1p()?
                .neg()?
                .sub(&self.scale.log()?)?
                .add_scalar((2. / PI).ln())?,
            x,
            |v| !v.is_finite(),
        )
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.scale.dtype(), |v| v >= 0.)?;
        let finite = x.isfinite()?;
        let safe = Tensor::where_cond(&finite, x, &scalar(x, 0.)?)?;
        cdf_endpoint_domain(
            Tensor::where_cond(
                &finite,
                &atan(&safe.div(&self.scale)?)?.scale(2. / PI)?,
                &scalar(x, 1.)?,
            )?,
            x,
            |v| !v.is_finite(),
        )
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.scale.dtype())?;
        let safe = Tensor::where_cond(&p.lt(&scalar(p, 1.)?)?, p, &scalar(p, 0.5)?)?;
        let out = Tensor::where_cond(
            &p.eq_tensor(&scalar(p, 1.)?)?,
            &scalar(p, f64::INFINITY)?,
            &tan(&safe.scale(PI / 2.)?)?.mul(&self.scale)?,
        )?;
        derivative_domain(out, p, |v| v == 1.)
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        Self::new(&self.scale)?;
        self.icdf(&open_noise(
            &extended(sample, &self.batch_shape(), &[])?,
            self.scale.dtype(),
            rng,
        )?)
    }
}
impl KlDivergence for HalfCauchy {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        self.scale
            .add(&q.scale)?
            .square()?
            .log()?
            .sub(&self.scale.mul(&q.scale)?.scale(4.)?.log()?)
    }
}

/// Absolute zero-mean Normal with a positive scale.
#[derive(Clone, Debug)]
pub struct HalfNormal {
    scale: Tensor,
}
impl HalfNormal {
    pub fn new(scale: &Tensor) -> Result<Self> {
        real(scale)?;
        positive(scale)?;
        Ok(Self {
            scale: scale.clone(),
        })
    }
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}
impl ExpandableDistribution for HalfNormal {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.scale.expand(b)?)
    }
}
impl Distribution for HalfNormal {
    fn batch_shape(&self) -> Vec<usize> {
        self.scale.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        self.scale.scale((2. / PI).sqrt())
    }
    fn variance(&self) -> Result<Tensor> {
        self.scale.square()?.scale(1. - 2. / PI)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.scale.log()?.add_scalar(0.5 * (PI / 2.).ln() + 0.5)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.scale.dtype(), |v| v >= 0.)?;
        derivative_domain(
            x.div(&self.scale)?
                .square()?
                .scale(-0.5)?
                .sub(&self.scale.log()?)?
                .add_scalar(0.5 * (2. / PI).ln())?,
            x,
            |v| !v.is_finite(),
        )
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.scale.dtype(), |v| v >= 0.)?;
        let finite = x.isfinite()?;
        let safe = Tensor::where_cond(&finite, x, &scalar(x, 0.)?)?;
        cdf_endpoint_domain(
            Tensor::where_cond(
                &finite,
                &special::erf(&safe.div(&self.scale)?.scale(1. / SQRT_2)?)?,
                &scalar(x, 1.)?,
            )?,
            x,
            |v| !v.is_finite(),
        )
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.scale.dtype())?;
        derivative_domain(
            special::erfinv(p)?.scale(SQRT_2)?.mul(&self.scale)?,
            p,
            |v| v == 1.,
        )
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        Self::new(&self.scale)?;
        noise(
            &extended(sample, &self.batch_shape(), &[])?,
            self.scale.dtype(),
            rng,
            true,
        )?
        .abs()?
        .mul(&self.scale)
    }
}
impl KlDivergence for HalfNormal {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let ratio = self.scale.div(&q.scale)?;
        ratio
            .square()?
            .add_scalar(-1.)?
            .scale(0.5)?
            .sub(&ratio.log()?)
    }
}

/// Gumbel distribution for maxima, with location and positive scale.
#[derive(Clone, Debug)]
pub struct Gumbel {
    loc: Tensor,
    scale: Tensor,
}
impl Gumbel {
    pub fn new(loc: &Tensor, scale: &Tensor) -> Result<Self> {
        positive(scale)?;
        let (loc, scale) = real_pair(loc, scale)?;
        Ok(Self { loc, scale })
    }
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}
impl ExpandableDistribution for Gumbel {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.loc.expand(b)?, &self.scale.expand(b)?)
    }
}
impl Distribution for Gumbel {
    fn batch_shape(&self) -> Vec<usize> {
        self.loc.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        self.loc.add(&self.scale.scale(EULER)?)
    }
    fn variance(&self) -> Result<Tensor> {
        self.scale.square()?.scale(PI * PI / 6.)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.scale.log()?.add_scalar(1. + EULER)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc.dtype(), |v| !v.is_nan())?;
        let finite = x.isfinite()?;
        let safe = Tensor::where_cond(&finite, x, &self.loc)?;
        let y = self.loc.sub(&safe)?.div(&self.scale)?;
        derivative_domain(
            Tensor::where_cond(
                &finite,
                &y.sub(&y.exp()?)?.sub(&self.scale.log()?)?,
                &scalar(x, f64::NEG_INFINITY)?,
            )?,
            x,
            |v| !v.is_finite(),
        )
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc.dtype(), |v| !v.is_nan())?;
        let finite = x.isfinite()?;
        let safe = Tensor::where_cond(&finite, x, &self.loc)?;
        let out = self.loc.sub(&safe)?.div(&self.scale)?.exp()?.neg()?.exp()?;
        let limit = x.gt(&scalar(x, 0.)?)?.to_dtype(x.dtype())?;
        cdf_endpoint_domain(Tensor::where_cond(&finite, &out, &limit)?, x, |v| {
            !v.is_finite()
        })
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.loc.dtype())?;
        derivative_domain(
            self.loc.sub(&p.log()?.neg()?.log()?.mul(&self.scale)?)?,
            p,
            |v| v == 0. || v == 1.,
        )
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        Self::new(&self.loc, &self.scale)?;
        self.icdf(&open_noise(
            &extended(sample, &self.batch_shape(), &[])?,
            self.loc.dtype(),
            rng,
        )?)
    }
}
impl KlDivergence for Gumbel {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let ratio = self.scale.div(&q.scale)?;
        let delta = self.loc.sub(&q.loc)?.div(&q.scale)?;
        ratio
            .log()?
            .neg()?
            .add(&delta)?
            .add(&ratio.scale(EULER)?)?
            .add(
                &special::lgamma(&ratio.add_scalar(1.)?)?
                    .sub(&delta)?
                    .exp()?,
            )?
            .add_scalar(-(1. + EULER))
    }
}

/// Weibull scale/concentration family. Density observations must be strictly positive.
#[derive(Clone, Debug)]
pub struct Weibull {
    scale: Tensor,
    concentration: Tensor,
}
impl Weibull {
    pub fn new(scale: &Tensor, concentration: &Tensor) -> Result<Self> {
        positive(scale)?;
        positive(concentration)?;
        let (scale, concentration) = real_pair(scale, concentration)?;
        Ok(Self {
            scale,
            concentration,
        })
    }
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
}
impl ExpandableDistribution for Weibull {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.scale.expand(b)?, &self.concentration.expand(b)?)
    }
}
impl Distribution for Weibull {
    fn batch_shape(&self) -> Vec<usize> {
        self.scale.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        self.scale
            .mul(&special::lgamma(&self.concentration.reciprocal()?.add_scalar(1.)?)?.exp()?)
    }
    fn variance(&self) -> Result<Tensor> {
        let r = self.concentration.reciprocal()?;
        self.scale.square()?.mul(
            &special::lgamma(&r.scale(2.)?.add_scalar(1.)?)?
                .exp()?
                .sub(&special::lgamma(&r.add_scalar(1.)?)?.scale(2.)?.exp()?)?,
        )
    }
    fn entropy(&self) -> Result<Tensor> {
        self.concentration
            .reciprocal()?
            .scale(-EULER)?
            .add_scalar(1. + EULER)?
            .add(&self.scale.log()?)?
            .sub(&self.concentration.log()?)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.scale.dtype(), |v| v > 0.)?;
        let safe = Tensor::where_cond(&x.isfinite()?, x, &self.scale)?;
        let log_ratio = safe.div(&self.scale)?.log()?;
        let out = self
            .concentration
            .log()?
            .sub(&self.scale.log()?)?
            .add(&self.concentration.add_scalar(-1.)?.mul(&log_ratio)?)?
            .sub(&log_ratio.mul(&self.concentration)?.exp()?)?;
        derivative_domain(
            Tensor::where_cond(&x.isfinite()?, &out, &scalar(x, f64::NEG_INFINITY)?)?,
            x,
            |v| !v.is_finite(),
        )
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.scale.dtype(), |v| v >= 0.)?;
        let interior = x
            .gt(&scalar(x, 0.)?)?
            .to_dtype(x.dtype())?
            .mul(&x.isfinite()?.to_dtype(x.dtype())?)?
            .gt(&scalar(x, 0.)?)?;
        let safe = Tensor::where_cond(&interior, x, &self.scale)?;
        let out = power(&safe.div(&self.scale)?, &self.concentration)?
            .neg()?
            .expm1()?
            .neg()?;
        let limit = x.gt(&scalar(x, 0.)?)?.to_dtype(x.dtype())?;
        cdf_endpoint_domain(Tensor::where_cond(&interior, &out, &limit)?, x, |v| {
            v == 0. || !v.is_finite()
        })
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.scale.dtype())?;
        let interior = p
            .gt(&scalar(p, 0.)?)?
            .to_dtype(p.dtype())?
            .mul(&p.lt(&scalar(p, 1.)?)?.to_dtype(p.dtype())?)?
            .gt(&scalar(p, 0.)?)?;
        let safe = Tensor::where_cond(&interior, p, &scalar(p, 0.5)?)?;
        let out = power(
            &safe.neg()?.log1p()?.neg()?,
            &self.concentration.reciprocal()?,
        )?
        .mul(&self.scale)?;
        derivative_domain(inverse_endpoint(p, &out, 0., f64::INFINITY)?, p, |v| {
            v == 1. || (p.requires_grad() && v == 0.)
        })
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        Self::new(&self.scale, &self.concentration)?;
        self.icdf(&open_noise(
            &extended(sample, &self.batch_shape(), &[])?,
            self.scale.dtype(),
            rng,
        )?)
    }
}
impl KlDivergence for Weibull {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        // Analytic expectation under P; unlike native Torch 2.14 this pair is
        // explicitly provided even when scale and concentration both differ.
        let ratio = q.concentration.div(&self.concentration)?;
        let log_scale = self.scale.log()?.sub(&q.scale.log()?)?;
        self.concentration
            .log()?
            .sub(&q.concentration.log()?)?
            .sub(&q.concentration.mul(&log_scale)?)?
            .add(&ratio.add_scalar(-1.)?.scale(EULER)?)?
            .add(
                &q.concentration
                    .mul(&log_scale)?
                    .add(&special::lgamma(&ratio.add_scalar(1.)?)?)?
                    .exp()?,
            )?
            .add_scalar(-1.)
    }
}

/// Kumaraswamy distribution on the closed unit interval. Boundary density
/// values use analytic limits; derivatives are validated only in the interior.
#[derive(Clone, Debug)]
pub struct Kumaraswamy {
    concentration1: Tensor,
    concentration0: Tensor,
}
impl Kumaraswamy {
    pub fn new(concentration1: &Tensor, concentration0: &Tensor) -> Result<Self> {
        positive(concentration1)?;
        positive(concentration0)?;
        let (concentration1, concentration0) = real_pair(concentration1, concentration0)?;
        Ok(Self {
            concentration1,
            concentration0,
        })
    }
    pub fn concentration1(&self) -> &Tensor {
        &self.concentration1
    }
    pub fn concentration0(&self) -> &Tensor {
        &self.concentration0
    }
    fn moment(&self, n: f64) -> Result<Tensor> {
        let a = self.concentration1.reciprocal()?.scale(n)?.add_scalar(1.)?;
        self.concentration0
            .log()?
            .add(&special::lgamma(&a)?)?
            .add(&special::lgamma(&self.concentration0)?)?
            .sub(&special::lgamma(&a.add(&self.concentration0)?)?)?
            .exp()
    }
}
impl ExpandableDistribution for Kumaraswamy {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(
            &self.concentration1.expand(b)?,
            &self.concentration0.expand(b)?,
        )
    }
}
impl Distribution for Kumaraswamy {
    fn batch_shape(&self) -> Vec<usize> {
        self.concentration1.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        self.moment(1.)
    }
    fn variance(&self) -> Result<Tensor> {
        self.moment(2.)?.sub(&self.moment(1.)?.square()?)
    }
    fn entropy(&self) -> Result<Tensor> {
        let a = self.concentration1.reciprocal()?.neg()?.add_scalar(1.)?;
        self.concentration0
            .reciprocal()?
            .neg()?
            .add_scalar(1.)?
            .add(&a.mul(
                &special::digamma(&self.concentration0.add_scalar(1.)?)?.add_scalar(EULER)?,
            )?)?
            .sub(&self.concentration1.log()?)?
            .sub(&self.concentration0.log()?)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        probability(x, self.concentration1.dtype())?;
        let a = &self.concentration1;
        let b = &self.concentration0;
        let xa = power(x, a)?;
        derivative_domain(
            a.log()?
                .add(&b.log()?)?
                .add(&special::xlogy(&a.add_scalar(-1.)?, x)?)?
                .add(&special::xlog1py(&b.add_scalar(-1.)?, &xa.neg()?)?)?,
            x,
            |v| v == 0. || v == 1.,
        )
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        probability(x, self.concentration1.dtype())?;
        let interior = x
            .gt(&scalar(x, 0.)?)?
            .to_dtype(x.dtype())?
            .mul(&x.lt(&scalar(x, 1.)?)?.to_dtype(x.dtype())?)?
            .gt(&scalar(x, 0.)?)?;
        let safe = Tensor::where_cond(&interior, x, &scalar(x, 0.5)?)?;
        let out = power(&safe, &self.concentration1)?
            .neg()?
            .log1p()?
            .mul(&self.concentration0)?
            .expm1()?
            .neg()?;
        cdf_endpoint_domain(Tensor::where_cond(&interior, &out, x)?, x, |v| {
            v == 0. || v == 1.
        })
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.concentration1.dtype())?;
        let interior = p
            .gt(&scalar(p, 0.)?)?
            .to_dtype(p.dtype())?
            .mul(&p.lt(&scalar(p, 1.)?)?.to_dtype(p.dtype())?)?
            .gt(&scalar(p, 0.)?)?;
        let safe = Tensor::where_cond(&interior, p, &scalar(p, 0.5)?)?;
        let inner = safe
            .neg()?
            .log1p()?
            .div(&self.concentration0)?
            .expm1()?
            .neg()?;
        cdf_endpoint_domain(
            Tensor::where_cond(
                &interior,
                &power(&inner, &self.concentration1.reciprocal()?)?,
                p,
            )?,
            p,
            |v| v == 0. || v == 1.,
        )
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        Self::new(&self.concentration1, &self.concentration0)?;
        self.icdf(&open_noise(
            &extended(sample, &self.batch_shape(), &[])?,
            self.concentration1.dtype(),
            rng,
        )?)
    }
}
impl KlDivergence for Kumaraswamy {
    fn kl_divergence(&self, _q: &Self) -> Result<Tensor> {
        Err(invalid(
            "Kumaraswamy analytic KL is not implemented; use a declared numerical or Monte Carlo estimator",
        ))
    }
}
