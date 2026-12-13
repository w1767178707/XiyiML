//! Probability distributions with explicit randomness and differentiable densities.
//!
//! Shapes follow `sample_shape + batch_shape + event_shape`. Constructors always
//! validate parameters; densities validate sample support. Floating parameters
//! have one matching dtype. Reconstruct a distribution after changing parameters:
//! the normalized parameters and their autograd graphs belong to that forward.
//! Sampling streams are portable Rust streams, not PyTorch's random streams.
//! Categorical logits additionally accept negative infinity to mask categories;
//! every batch row must still contain a finite logit.
use crate::{DType, Error, Result, Tensor, no_grad, random::Rng, special};
use std::f64::consts::{E, LN_2, SQRT_2, TAU};
mod concentration;
mod counts;
mod expand;
mod mixture;
mod multivariate;
mod real_families;
mod transforms;
pub use concentration::{Beta, Dirichlet, Gamma};
pub use counts::{Binomial, Geometric, NegativeBinomial, Poisson};
pub use expand::ExpandableDistribution;
pub use mixture::MixtureSameFamily;
pub use multivariate::{LowRankMultivariateNormal, MultivariateNormal};
pub use real_families::{Cauchy, Gumbel, HalfCauchy, HalfNormal, Kumaraswamy, Weibull};
pub use transforms::{
    AffineTransform, ComposeTransform, ExpTransform, PowerTransform, SigmoidTransform,
    SoftplusTransform, TanhTransform, Transform, TransformedDistribution,
};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn floating(x: &Tensor) -> Result<()> {
    if !x.dtype().is_floating() || x.data().iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            "distribution parameters must be finite floating tensors",
        ));
    }
    Ok(())
}
fn positive(x: &Tensor) -> Result<()> {
    floating(x)?;
    if x.data().iter().any(|&v| v <= 0.) {
        return Err(invalid(
            "distribution scale/rate/concentration must be positive",
        ));
    }
    Ok(())
}
fn shape_size(shape: &[usize]) -> Result<usize> {
    if shape.len() > 32 {
        return Err(Error::InvalidShape("distribution rank exceeds 32".into()));
    }
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("distribution shape overflows".into()))
    })
}
fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut shape = vec![1; n];
    for (i, out) in shape.iter_mut().enumerate() {
        let x = i.checked_sub(n - a.len()).map_or(1, |j| a[j]);
        let y = i.checked_sub(n - b.len()).map_or(1, |j| b[j]);
        if x != y && x != 1 && y != 1 {
            return Err(Error::InvalidShape(
                "distribution dimensions do not broadcast".into(),
            ));
        }
        *out = if x == 1 { y } else { x };
    }
    shape_size(&shape)?;
    Ok(shape)
}
fn pair(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    floating(a)?;
    floating(b)?;
    if a.dtype() != b.dtype() {
        return Err(invalid(
            "distribution parameters need matching floating dtypes",
        ));
    }
    let shape = broadcast(&a.shape(), &b.shape())?;
    Ok((a.expand(&shape)?, b.expand(&shape)?))
}
fn value(x: &Tensor, dtype: DType, predicate: impl Fn(f64) -> bool) -> Result<()> {
    if x.dtype() != dtype || x.data().iter().any(|&v| !predicate(v)) {
        return Err(invalid(
            "distribution value has invalid dtype or lies outside support",
        ));
    }
    Ok(())
}
fn probability(x: &Tensor, dtype: DType) -> Result<()> {
    value(x, dtype, |v| (0. ..=1.).contains(&v))
}
fn probability_kl(p: &Tensor, q: &Tensor) -> Result<Tensor> {
    let zero = p.eq_tensor(&scalar(p, 0.)?)?;
    // Sanitize before the logarithm. Masking a 0/0 result afterwards would
    // still introduce NaNs into a valid masked-logit backward graph.
    let psafe = Tensor::where_cond(&zero, &scalar(p, 1.)?, p)?;
    let qsafe = Tensor::where_cond(&zero, &scalar(q, 1.)?, q)?;
    let terms = psafe.mul(&psafe.log()?.sub(&qsafe.log()?)?)?;
    Tensor::where_cond(&zero, &scalar(p, 0.)?, &terms)
}
fn scalar(x: &Tensor, v: f64) -> Result<Tensor> {
    Tensor::full(&[], v, x.dtype())
}
fn add(x: &Tensor, v: f64) -> Result<Tensor> {
    x.add(&scalar(x, v)?)
}
fn extended(sample: &[usize], batch: &[usize], event: &[usize]) -> Result<Vec<usize>> {
    let shape: Vec<_> = sample.iter().chain(batch).chain(event).copied().collect();
    shape_size(&shape)?;
    Ok(shape)
}
fn noise(shape: &[usize], dtype: DType, rng: &mut Rng, normal: bool) -> Result<Tensor> {
    let n = shape_size(shape)?;
    Tensor::new_with_dtype(
        (0..n)
            .map(|_| {
                if normal {
                    rng.normal()
                } else {
                    // Draw on the dtype's uniform grid. Casting a double uniform
                    // can round to one frequently in half storage, violating [0,1).
                    let bins = 2. / dtype.epsilon().expect("floating dtype");
                    (rng.uniform() * bins).floor() / bins
                }
            })
            .collect(),
        shape.to_vec(),
        dtype,
    )
}
fn open_uniform(rng: &mut Rng) -> f64 {
    // Half-unit offset: neither endpoint, including before an inverse logarithm.
    ((rng.next_u64() >> 12) as f64 + 0.5) / 4503599627370496.0
}
fn reduce_event(x: &Tensor, n: usize) -> Result<Tensor> {
    if n == 0 {
        return Ok(x.clone());
    }
    let rank = x.shape().len();
    if n > rank {
        return Err(Error::InvalidShape("event reduction exceeds rank".into()));
    }
    x.sum_dims(
        &(rank - n..rank).map(|i| i as isize).collect::<Vec<_>>(),
        false,
    )
}

/// A probability distribution. `sample` never records a graph; `rsample` does
/// for continuous location/scale families. Unsupported operations return errors.
pub trait Distribution: std::fmt::Debug {
    fn batch_shape(&self) -> Vec<usize>;
    fn event_shape(&self) -> Vec<usize> {
        vec![]
    }
    fn has_rsample(&self) -> bool {
        false
    }
    fn mean(&self) -> Result<Tensor>;
    fn variance(&self) -> Result<Tensor>;
    fn stddev(&self) -> Result<Tensor> {
        self.variance()?.sqrt()
    }
    fn entropy(&self) -> Result<Tensor>;
    fn log_prob(&self, value: &Tensor) -> Result<Tensor>;
    fn sample(&self, sample_shape: &[usize], rng: &mut Rng) -> Result<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }
    fn rsample(&self, _sample_shape: &[usize], _rng: &mut Rng) -> Result<Tensor> {
        Err(invalid(
            "this distribution does not implement reparameterized sampling",
        ))
    }
    fn cdf(&self, _value: &Tensor) -> Result<Tensor> {
        Err(invalid("CDF is not implemented for this distribution"))
    }
    fn icdf(&self, _probability: &Tensor) -> Result<Tensor> {
        Err(invalid(
            "inverse CDF is not implemented for this distribution",
        ))
    }
    fn enumerate_support(&self, _expand: bool) -> Result<Tensor> {
        Err(invalid(
            "this distribution does not have finite enumerable support",
        ))
    }
}

/// Analytic KL divergence for supported ordered distribution pairs.
pub trait KlDivergence<Rhs: ?Sized = Self> {
    fn kl_divergence(&self, other: &Rhs) -> Result<Tensor>;
}
pub fn kl_divergence<P: KlDivergence<Q>, Q: ?Sized>(p: &P, q: &Q) -> Result<Tensor> {
    p.kl_divergence(q)
}

#[derive(Clone, Debug)]
pub struct Normal {
    loc: Tensor,
    scale: Tensor,
}
impl Normal {
    pub fn new(loc: &Tensor, scale: &Tensor) -> Result<Self> {
        positive(scale)?;
        let (loc, scale) = pair(loc, scale)?;
        Ok(Self { loc, scale })
    }
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
    pub fn expand(&self, batch: &[usize]) -> Result<Self> {
        Self::new(&self.loc.expand(batch)?, &self.scale.expand(batch)?)
    }
}
impl Distribution for Normal {
    fn batch_shape(&self) -> Vec<usize> {
        self.loc.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        Ok(self.loc.clone())
    }
    fn variance(&self) -> Result<Tensor> {
        self.scale.square()
    }
    fn entropy(&self) -> Result<Tensor> {
        add(&self.scale.log()?, 0.5 * (TAU * E).ln())
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc.dtype(), |v| !v.is_nan())?;
        x.sub(&self.loc)?
            .div(&self.scale)?
            .square()?
            .scale(-0.5)?
            .sub(&self.scale.log()?)?
            .add(&scalar(x, -0.5 * TAU.ln())?)
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        positive(&self.scale)?;
        floating(&self.loc)?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        noise(&shape, self.loc.dtype(), rng, true)?
            .mul(&self.scale)?
            .add(&self.loc)
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc.dtype(), |v| !v.is_nan())?;
        add(
            &special::erf(&x.sub(&self.loc)?.div(&self.scale)?.scale(1. / SQRT_2)?)?,
            1.,
        )?
        .scale(0.5)
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.loc.dtype())?;
        special::erfinv(&add(&p.scale(2.)?, -1.)?)?
            .scale(SQRT_2)?
            .mul(&self.scale)?
            .add(&self.loc)
    }
}
impl KlDivergence for Normal {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let log_variance_ratio = self.scale.log()?.sub(&q.scale.log()?)?.scale(2.)?;
        let d = self.loc.sub(&q.loc)?.div(&q.scale)?.square()?;
        log_variance_ratio
            .expm1()?
            .sub(&log_variance_ratio)?
            .add(&d)?
            .scale(0.5)
    }
}

#[derive(Clone, Debug)]
pub struct Uniform {
    low: Tensor,
    high: Tensor,
}
impl Uniform {
    pub fn new(low: &Tensor, high: &Tensor) -> Result<Self> {
        let (low, high) = pair(low, high)?;
        if low.data().iter().zip(high.data()).any(|(&a, b)| {
            a >= b || !(b - a).is_finite() || !low.dtype().can_represent_finite(b - a)
        }) {
            return Err(invalid(
                "Uniform needs finite low < high with representable width",
            ));
        }
        Ok(Self { low, high })
    }
    pub fn low(&self) -> &Tensor {
        &self.low
    }
    pub fn high(&self) -> &Tensor {
        &self.high
    }
    fn width(&self) -> Result<Tensor> {
        self.high.sub(&self.low)
    }
}
impl Distribution for Uniform {
    fn batch_shape(&self) -> Vec<usize> {
        self.low.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        self.low.scale(0.5)?.add(&self.high.scale(0.5)?)
    }
    fn variance(&self) -> Result<Tensor> {
        self.width()?.square()?.scale(1. / 12.)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.width()?.log()
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.low.dtype(), |v| !v.is_nan())?;
        let shape = broadcast(&x.shape(), &self.batch_shape())?;
        let x = x.expand(&shape)?;
        if x.data()
            .iter()
            .zip(self.low.expand(&shape)?.data())
            .zip(self.high.expand(&shape)?.data())
            .any(|((&x, l), h)| x < l || x > h)
        {
            return Err(invalid("Uniform value lies outside [low,high]"));
        }
        Tensor::where_cond(
            &x.lt(&self.high)?,
            &self.width()?.log()?.neg()?,
            &scalar(&x, f64::NEG_INFINITY)?,
        )
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        let checked = Self::new(&self.low, &self.high)?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        noise(&shape, self.low.dtype(), rng, false)?
            .mul(&checked.width()?)?
            .add(&self.low)
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.low.dtype(), |v| !v.is_nan())?;
        x.sub(&self.low)?.div(&self.width()?)?.clamp(0., 1.)
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.low.dtype())?;
        p.mul(&self.width()?)?.add(&self.low)
    }
}
impl KlDivergence for Uniform {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let valid = self
            .low
            .ge(&q.low)?
            .to_dtype(self.low.dtype())?
            .mul(&self.high.le(&q.high)?.to_dtype(self.low.dtype())?)?
            .gt(&scalar(&self.low, 0.)?)?;
        Tensor::where_cond(
            &valid,
            &q.width()?.div(&self.width()?)?.log()?,
            &scalar(&self.low, f64::INFINITY)?,
        )
    }
}

#[derive(Clone, Debug)]
pub struct Bernoulli {
    probs: Tensor,
    logits: Tensor,
}
impl Bernoulli {
    pub fn from_probs(probs: &Tensor) -> Result<Self> {
        floating(probs)?;
        probability(probs, probs.dtype())?;
        let eps = probs.dtype().epsilon().expect("floating dtype");
        let p = probs.clamp(eps, 1. - eps)?;
        Ok(Self {
            probs: probs.clone(),
            logits: p.log()?.sub(&add(&p.neg()?, 1.)?.log()?)?,
        })
    }
    pub fn from_logits(logits: &Tensor) -> Result<Self> {
        floating(logits)?;
        Ok(Self {
            probs: logits.sigmoid()?,
            logits: logits.clone(),
        })
    }
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
    fn density(&self, x: &Tensor) -> Result<Tensor> {
        let a = self.logits.neg()?.softplus(1., 20.)?.mul(x)?;
        let b = self.logits.softplus(1., 20.)?.mul(&add(&x.neg()?, 1.)?)?;
        a.add(&b)?.neg()
    }
}
impl Distribution for Bernoulli {
    fn batch_shape(&self) -> Vec<usize> {
        self.probs.shape()
    }
    fn mean(&self) -> Result<Tensor> {
        Ok(self.probs.clone())
    }
    fn variance(&self) -> Result<Tensor> {
        self.probs.mul(&add(&self.probs.neg()?, 1.)?)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.density(&self.probs)?.neg()
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.probs.dtype(), |v| v == 0. || v == 1.)?;
        self.density(x)
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        probability(&self.probs, self.probs.dtype())?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let p = self.probs.expand(&shape)?.data();
        Tensor::new_with_dtype(
            p.into_iter()
                .map(|p| f64::from(rng.uniform() < p))
                .collect(),
            shape,
            self.probs.dtype(),
        )
    }
    fn enumerate_support(&self, expand: bool) -> Result<Tensor> {
        let batch = self.batch_shape();
        let mut shape = vec![2];
        shape.extend(vec![1; batch.len()]);
        let support = Tensor::new_with_dtype(vec![0., 1.], shape, self.probs.dtype())?;
        if expand {
            support.expand(&extended(&[2], &batch, &[])?)
        } else {
            Ok(support)
        }
    }
}
impl KlDivergence for Bernoulli {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let p0 = add(&self.probs.neg()?, 1.)?;
        let q0 = add(&q.probs.neg()?, 1.)?;
        probability_kl(&self.probs, &q.probs)?.add(&probability_kl(&p0, &q0)?)
    }
}

#[derive(Clone, Debug)]
pub struct Categorical {
    probs: Tensor,
    logits: Tensor,
}
impl Categorical {
    pub fn from_probs(probs: &Tensor) -> Result<Self> {
        floating(probs)?;
        if probs.shape().last().is_none_or(|&k| k == 0) || probs.data().iter().any(|&p| p < 0.) {
            return Err(invalid(
                "Categorical needs a nonempty category axis and nonnegative probabilities",
            ));
        }
        let total = probs.sum_dim(-1, true)?;
        if total.data().iter().any(|&p| p <= 0. || !p.is_finite()) {
            return Err(invalid(
                "Categorical probability row needs a positive finite sum",
            ));
        }
        let probs = probs.div(&total)?;
        let eps = probs.dtype().epsilon().expect("floating dtype");
        let logits = probs.clamp(eps, 1. - eps)?.log()?;
        Ok(Self { probs, logits })
    }
    pub fn from_logits(logits: &Tensor) -> Result<Self> {
        if logits.shape().last().is_none_or(|&k| k == 0) {
            return Err(invalid("Categorical needs a nonempty category axis"));
        }
        if !logits.dtype().is_floating()
            || logits
                .data()
                .chunks_exact(*logits.shape().last().unwrap())
                .any(|row| {
                    row.iter().any(|x| x.is_nan() || *x == f64::INFINITY)
                        || row.iter().all(|&x| x == f64::NEG_INFINITY)
                })
        {
            return Err(invalid(
                "Categorical logits may contain negative infinity masks but need one finite entry per row",
            ));
        }
        let logits = logits.log_softmax_dim(-1)?;
        let probs = logits.exp()?;
        Ok(Self { probs, logits })
    }
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
    pub fn num_categories(&self) -> usize {
        *self.probs.shape().last().unwrap()
    }
}
impl Distribution for Categorical {
    fn batch_shape(&self) -> Vec<usize> {
        let mut s = self.probs.shape();
        s.pop();
        s
    }
    fn mean(&self) -> Result<Tensor> {
        Tensor::full(&self.batch_shape(), f64::NAN, self.probs.dtype())
    }
    fn variance(&self) -> Result<Tensor> {
        self.mean()
    }
    fn entropy(&self) -> Result<Tensor> {
        let min = -self.logits.dtype().max_finite().expect("floating dtype");
        self.probs
            .mul(&self.logits.clamp(min, f64::INFINITY)?)?
            .sum_dim(-1, false)?
            .neg()
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let categories = self.num_categories();
        let indices = if x.dtype() == DType::I64 {
            x.clone()
        } else {
            if !x.dtype().is_floating()
                || x.data().iter().any(|v| !v.is_finite() || v.fract() != 0.)
            {
                return Err(invalid("Categorical values must be integer indices"));
            }
            x.to_dtype(DType::I64)?
        };
        if indices
            .data_i64()?
            .iter()
            .any(|&i| i < 0 || i as usize >= categories)
        {
            return Err(invalid("Categorical index out of support"));
        }
        let shape = broadcast(&indices.shape(), &self.batch_shape())?;
        let indices = indices.expand(&shape)?.unsqueeze(-1)?;
        let mut logits_shape = shape.clone();
        logits_shape.push(categories);
        self.logits
            .expand(&logits_shape)?
            .gather(-1, &indices)?
            .squeeze(Some(-1))
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let k = self.num_categories();
        let mut full = shape.clone();
        full.push(k);
        shape_size(&full)?;
        let p = self.probs.expand(&full)?.data();
        if p.iter().any(|v| !v.is_finite() || *v < 0.) {
            return Err(invalid("Categorical probabilities changed outside support"));
        }
        let mut out = Vec::with_capacity(shape_size(&shape)?);
        for row in p.chunks_exact(k) {
            let u = rng.uniform();
            let mut c = 0.;
            let mut chosen = row
                .iter()
                .rposition(|&p| p > 0.)
                .ok_or_else(|| invalid("empty probability row"))?;
            for (i, &p) in row.iter().enumerate() {
                c += p;
                if u < c {
                    chosen = i;
                    break;
                }
            }
            out.push(chosen as i64);
        }
        Tensor::from_i64(out, shape)
    }
    fn enumerate_support(&self, expand: bool) -> Result<Tensor> {
        let mut shape = vec![self.num_categories()];
        shape.extend(vec![1; self.batch_shape().len()]);
        let out = Tensor::from_i64((0..self.num_categories() as i64).collect(), shape)?;
        if expand {
            out.expand(&extended(
                &[self.num_categories()],
                &self.batch_shape(),
                &[],
            )?)
        } else {
            Ok(out)
        }
    }
}
impl KlDivergence for Categorical {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        if self.num_categories() != q.num_categories() {
            return Err(invalid("Categorical KL needs equal category counts"));
        }
        // Exact zero probabilities, unlike clamped log_prob, determine KL support.
        let terms = probability_kl(&self.probs, &q.probs)?;
        terms.sum_dim(-1, false)
    }
}

#[derive(Clone, Debug)]
pub struct OneHotCategorical {
    categorical: Categorical,
}
impl OneHotCategorical {
    pub fn from_probs(p: &Tensor) -> Result<Self> {
        Ok(Self {
            categorical: Categorical::from_probs(p)?,
        })
    }
    pub fn from_logits(p: &Tensor) -> Result<Self> {
        Ok(Self {
            categorical: Categorical::from_logits(p)?,
        })
    }
    pub fn probs(&self) -> &Tensor {
        self.categorical.probs()
    }
    pub fn logits(&self) -> &Tensor {
        self.categorical.logits()
    }
    fn one_hot(&self, indices: &Tensor) -> Result<Tensor> {
        let k = self.categorical.num_categories();
        let mut shape = indices.shape();
        shape.push(k);
        shape_size(&shape)?;
        let mut out = vec![0.; shape_size(&shape)?];
        for (row, i) in indices.data_i64()?.into_iter().enumerate() {
            out[row * k + i as usize] = 1.;
        }
        Tensor::new_with_dtype(out, shape, self.probs().dtype())
    }
}
impl Distribution for OneHotCategorical {
    fn batch_shape(&self) -> Vec<usize> {
        self.categorical.batch_shape()
    }
    fn event_shape(&self) -> Vec<usize> {
        vec![self.categorical.num_categories()]
    }
    fn mean(&self) -> Result<Tensor> {
        Ok(self.probs().clone())
    }
    fn variance(&self) -> Result<Tensor> {
        self.probs().mul(&add(&self.probs().neg()?, 1.)?)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.categorical.entropy()
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.probs().dtype(), |v| v == 0. || v == 1.)?;
        if x.shape().last() != Some(&self.categorical.num_categories())
            || x.sum_dim(-1, false)?.data().iter().any(|&s| s != 1.)
        {
            return Err(invalid("OneHotCategorical needs one-hot events"));
        }
        let mut shape = x.shape();
        let axis = shape.len() - 1;
        shape.pop();
        let indices = Tensor::from_i64(
            x.argmax(axis)?.into_iter().map(|i| i as i64).collect(),
            shape,
        )?;
        self.categorical.log_prob(&indices)
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        self.one_hot(&self.categorical.sample(sample, rng)?)
    }
    fn enumerate_support(&self, expand: bool) -> Result<Tensor> {
        self.one_hot(&self.categorical.enumerate_support(expand)?)
    }
}
impl KlDivergence for OneHotCategorical {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        self.categorical.kl_divergence(&q.categorical)
    }
}

#[derive(Clone, Debug)]
pub struct Exponential {
    rate: Tensor,
}
impl Exponential {
    pub fn new(rate: &Tensor) -> Result<Self> {
        positive(rate)?;
        Ok(Self { rate: rate.clone() })
    }
    pub fn rate(&self) -> &Tensor {
        &self.rate
    }
}
impl Distribution for Exponential {
    fn batch_shape(&self) -> Vec<usize> {
        self.rate.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        self.rate.powf(-1.)
    }
    fn variance(&self) -> Result<Tensor> {
        self.rate.powf(-2.)
    }
    fn entropy(&self) -> Result<Tensor> {
        add(&self.rate.log()?.neg()?, 1.)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.rate.dtype(), |v| v >= 0.)?;
        self.rate.log()?.sub(&self.rate.mul(x)?)
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        positive(&self.rate)?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let n = shape_size(&shape)?;
        Tensor::new_with_dtype(
            (0..n).map(|_| -open_uniform(rng).ln()).collect(),
            shape,
            self.rate.dtype(),
        )?
        .div(&self.rate)
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.rate.dtype(), |v| v >= 0.)?;
        self.rate.mul(x)?.neg()?.expm1()?.neg()
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.rate.dtype())?;
        p.neg()?.log1p()?.neg()?.div(&self.rate)
    }
}
impl KlDivergence for Exponential {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let ratio = q.rate.div(&self.rate)?;
        add(&ratio.sub(&ratio.log()?)?, -1.)
    }
}

#[derive(Clone, Debug)]
pub struct Laplace {
    loc: Tensor,
    scale: Tensor,
}
impl Laplace {
    pub fn new(loc: &Tensor, scale: &Tensor) -> Result<Self> {
        positive(scale)?;
        let (loc, scale) = pair(loc, scale)?;
        Ok(Self { loc, scale })
    }
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}
impl Distribution for Laplace {
    fn batch_shape(&self) -> Vec<usize> {
        self.loc.shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        Ok(self.loc.clone())
    }
    fn variance(&self) -> Result<Tensor> {
        self.scale.square()?.scale(2.)
    }
    fn entropy(&self) -> Result<Tensor> {
        add(&self.scale.log()?, 1. + LN_2)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc.dtype(), |v| !v.is_nan())?;
        x.sub(&self.loc)?
            .abs()?
            .div(&self.scale)?
            .neg()?
            .sub(&add(&self.scale.log()?, LN_2)?)
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        positive(&self.scale)?;
        floating(&self.loc)?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let n = shape_size(&shape)?;
        let z = Tensor::new_with_dtype(
            (0..n)
                .map(|_| {
                    let u = open_uniform(rng) - 0.5;
                    -u.signum() * (-2. * u.abs()).ln_1p()
                })
                .collect(),
            shape,
            self.loc.dtype(),
        )?;
        z.mul(&self.scale)?.add(&self.loc)
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc.dtype(), |v| !v.is_nan())?;
        let z = x.sub(&self.loc)?.div(&self.scale)?;
        let sign = Tensor::new_with_dtype(
            z.data().iter().map(|&v| v.signum()).collect(),
            z.shape(),
            z.dtype(),
        )?;
        add(&sign.mul(&z.abs()?.neg()?.expm1()?)?.scale(-0.5)?, 0.5)
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        probability(p, self.loc.dtype())?;
        let u = add(p, -0.5)?;
        let sign = Tensor::new_with_dtype(
            u.data()
                .iter()
                .map(|&v| if v == 0. { 0. } else { v.signum() })
                .collect(),
            u.shape(),
            u.dtype(),
        )?;
        self.loc
            .sub(&self.scale.mul(&sign)?.mul(&u.abs()?.scale(-2.)?.log1p()?)?)
    }
}
impl KlDivergence for Laplace {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let d = self.loc.sub(&q.loc)?.abs()?;
        let expected = d.add(&self.scale.mul(&d.div(&self.scale)?.neg()?.exp()?)?)?;
        add(
            &q.scale
                .div(&self.scale)?
                .log()?
                .add(&expected.div(&q.scale)?)?,
            -1.,
        )
    }
}

#[derive(Clone, Debug)]
pub struct LogNormal {
    normal: Normal,
}
impl LogNormal {
    pub fn new(loc: &Tensor, scale: &Tensor) -> Result<Self> {
        Ok(Self {
            normal: Normal::new(loc, scale)?,
        })
    }
    pub fn loc(&self) -> &Tensor {
        self.normal.loc()
    }
    pub fn scale(&self) -> &Tensor {
        self.normal.scale()
    }
}
impl Distribution for LogNormal {
    fn batch_shape(&self) -> Vec<usize> {
        self.normal.batch_shape()
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        self.loc().add(&self.scale().square()?.scale(0.5)?)?.exp()
    }
    fn variance(&self) -> Result<Tensor> {
        let v = self.scale().square()?;
        v.expm1()?.mul(&self.loc().scale(2.)?.add(&v)?.exp()?)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.normal.entropy()?.add(self.loc())
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc().dtype(), |v| v > 0.)?;
        let log = x.log()?;
        self.normal.log_prob(&log)?.sub(&log)
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        self.normal.rsample(sample, rng)?.exp()
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.loc().dtype(), |v| v > 0.)?;
        self.normal.cdf(&x.log()?)
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        self.normal.icdf(p)?.exp()
    }
}
impl KlDivergence for LogNormal {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        self.normal.kl_divergence(&q.normal)
    }
}

/// Reinterpret trailing batch axes as one event; log_prob, entropy and KL sum
/// over those axes. This also works around vector-valued base distributions.
#[derive(Clone, Debug)]
pub struct Independent<D> {
    base: D,
    reinterpreted_batch_ndims: usize,
}
impl<D: Distribution> Independent<D> {
    pub fn new(base: D, reinterpreted_batch_ndims: usize) -> Result<Self> {
        if reinterpreted_batch_ndims > base.batch_shape().len() {
            return Err(invalid("Independent event rank exceeds base batch rank"));
        }
        Ok(Self {
            base,
            reinterpreted_batch_ndims,
        })
    }
    pub fn base_distribution(&self) -> &D {
        &self.base
    }
    pub fn reinterpreted_batch_ndims(&self) -> usize {
        self.reinterpreted_batch_ndims
    }
}
impl<D: Distribution> Distribution for Independent<D> {
    fn batch_shape(&self) -> Vec<usize> {
        let mut b = self.base.batch_shape();
        b.truncate(b.len() - self.reinterpreted_batch_ndims);
        b
    }
    fn event_shape(&self) -> Vec<usize> {
        let b = self.base.batch_shape();
        b[b.len() - self.reinterpreted_batch_ndims..]
            .iter()
            .chain(&self.base.event_shape())
            .copied()
            .collect()
    }
    fn has_rsample(&self) -> bool {
        self.base.has_rsample()
    }
    fn mean(&self) -> Result<Tensor> {
        self.base.mean()
    }
    fn variance(&self) -> Result<Tensor> {
        self.base.variance()
    }
    fn entropy(&self) -> Result<Tensor> {
        reduce_event(&self.base.entropy()?, self.reinterpreted_batch_ndims)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let event = self.event_shape();
        let shape = x.shape();
        if shape.len() < event.len() || shape[shape.len() - event.len()..] != event {
            return Err(Error::InvalidShape(
                "Independent value event shape mismatch".into(),
            ));
        }
        reduce_event(&self.base.log_prob(x)?, self.reinterpreted_batch_ndims)
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        self.base.sample(sample, rng)
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        self.base.rsample(sample, rng)
    }
}
impl<P: Distribution + KlDivergence<Q>, Q: Distribution> KlDivergence<Independent<Q>>
    for Independent<P>
{
    fn kl_divergence(&self, q: &Independent<Q>) -> Result<Tensor> {
        if self.reinterpreted_batch_ndims != q.reinterpreted_batch_ndims
            || self.event_shape() != q.event_shape()
        {
            return Err(invalid(
                "Independent KL requires matching event reinterpretations",
            ));
        }
        reduce_event(
            &self.base.kl_divergence(&q.base)?,
            self.reinterpreted_batch_ndims,
        )
    }
}
