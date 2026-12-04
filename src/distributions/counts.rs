//! F32/F64 discrete count families with differentiable likelihoods.
//!
//! Samples are floating tensors containing exact integers, without a gradient
//! graph. Sampling uses bounded rejection/decomposition, not a loop proportional
//! to a large mean or trial count. Poisson rates and Binomial trial counts are
//! limited to 1e8 during sampling; emitted counts must not exceed 2^24 (F32) or
//! 2^53 (F64). NegativeBinomial applies the same rate budget to its Gamma mixture.
//! A rejected draw/budget error may advance the explicit RNG.
//!
//! Poisson/NegativeBinomial entropy and all four CDF/ICDF paths are unsupported.
//! Binomial entropy uses homogeneous-trial support enumeration with a one-million
//! element budget, and its KL requires matching trial counts. Geometric entropy
//! and same-family KL are analytic. Exact probability endpoint masses deliberately
//! avoid native clipped-logit artifacts; undefined endpoint gradients reject AD.
//! Statistics at extreme parameters retain IEEE overflow, including the native
//! NegativeBinomial zero-count times infinite odds NaN. Rebuild distributions
//! after parameter updates, as for the existing cached-parameter families.
use super::*;

const SAMPLE_LIMIT: f64 = 100_000_000.;
const REJECTION_LIMIT: usize = 100_000;
const ENUMERATION_LIMIT: usize = 1_000_000;

fn real(x: &Tensor) -> Result<()> {
    if !matches!(x.dtype(), DType::F32 | DType::F64) {
        return Err(invalid("count distributions require F32 or F64"));
    }
    floating(x)
}
fn nonnegative(x: &Tensor, integer: bool) -> Result<()> {
    real(x)?;
    if x.data()
        .iter()
        .any(|&v| v < 0. || (integer && v.fract() != 0.))
    {
        return Err(invalid(
            "count/rate must be nonnegative; Binomial trials must be integral",
        ));
    }
    Ok(())
}
fn observation(x: &Tensor, dtype: DType) -> Result<()> {
    value(x, dtype, |v| v.is_finite() && v >= 0. && v.fract() == 0.)
}
fn exact_limit(dtype: DType) -> f64 {
    if dtype == DType::F32 {
        16_777_216.
    } else {
        9_007_199_254_740_992.
    }
}
fn checked_draw(value: f64, dtype: DType) -> Result<f64> {
    if !value.is_finite() || value < 0. || value.fract() != 0. || value > exact_limit(dtype) {
        return Err(invalid("sample exceeds the dtype's exact integer range"));
    }
    Ok(value)
}
fn guard(out: Tensor, reject: bool, message: &'static str) -> Result<Tensor> {
    if !reject {
        return Ok(out);
    }
    Tensor::operation_with_dtype(out.data(), out.shape(), out.dtype(), vec![out], move |_| {
        Err(Error::Autograd(message.into()))
    })
    .map(|out| out.with_graph_backward(move |_| Err(Error::Autograd(message.into()))))
}
// Sanitize the logarithm's input before evaluation. For a fixed zero count this
// retains a zero probability derivative at p=0 instead of creating 0/0 in AD.
fn weighted_log(coefficient: &Tensor, probability: &Tensor) -> Result<Tensor> {
    let shape = broadcast(&coefficient.shape(), &probability.shape())?;
    let c = coefficient.expand(&shape)?;
    let p = probability.expand(&shape)?;
    let safe = Tensor::where_cond(&c.eq_tensor(&scalar(&c, 0.)?)?, &scalar(&p, 1.)?, &p)?;
    c.mul(&safe.log()?)
}

#[derive(Clone, Debug)]
struct Probability {
    probs: Tensor,
    logits: Tensor,
    from_logits: bool,
}
impl Probability {
    fn from_probs(p: &Tensor, lower_open: bool, upper_open: bool) -> Result<Self> {
        real(p)?;
        if p.data()
            .iter()
            .any(|&p| p < 0. || p > 1. || (lower_open && p == 0.) || (upper_open && p == 1.))
        {
            return Err(invalid(
                "probability is outside this count family's parameter domain",
            ));
        }
        Ok(Self {
            probs: p.clone(),
            logits: p.log()?.sub(&p.neg()?.log1p()?)?,
            from_logits: false,
        })
    }
    fn from_logits(logits: &Tensor) -> Result<Self> {
        real(logits)?;
        Ok(Self {
            probs: logits.sigmoid()?,
            logits: logits.clone(),
            from_logits: true,
        })
    }
    fn expand(&self, batch: &[usize]) -> Result<Self> {
        Ok(Self {
            probs: self.probs.expand(batch)?,
            logits: self.logits.expand(batch)?,
            from_logits: self.from_logits,
        })
    }
    fn successes(&self, count: &Tensor) -> Result<Tensor> {
        if self.from_logits {
            count.mul(&self.logits.neg()?.softplus(1., 20.)?.neg()?)
        } else {
            weighted_log(count, &self.probs)
        }
    }
    fn failures(&self, count: &Tensor) -> Result<Tensor> {
        if self.from_logits {
            count.mul(&self.logits.softplus(1., 20.)?.neg()?)
        } else {
            weighted_log(count, &self.probs.neg()?.add_scalar(1.)?)
        }
    }
    fn log_p(&self) -> Result<Tensor> {
        if self.from_logits {
            self.logits.neg()?.softplus(1., 20.)?.neg()
        } else {
            self.probs.log()
        }
    }
    fn log_q(&self) -> Result<Tensor> {
        if self.from_logits {
            self.logits.softplus(1., 20.)?.neg()
        } else {
            self.probs.neg()?.log1p()
        }
    }
    fn odds(&self) -> Result<Tensor> {
        if self.from_logits {
            self.logits.exp()
        } else {
            self.probs.div(&self.probs.neg()?.add_scalar(1.)?)
        }
    }
    fn boundary_grad(&self) -> bool {
        !self.from_logits
            && self.probs.requires_grad()
            && self.probs.data().iter().any(|&p| p == 0. || p == 1.)
    }
}

fn poisson_draw(rate: f64, rng: &mut Rng) -> Result<f64> {
    if !rate.is_finite() || !(0. ..=SAMPLE_LIMIT).contains(&rate) {
        return Err(invalid(
            "Poisson sampler rate must be finite and at most 1e8",
        ));
    }
    if rate == 0. {
        return Ok(0.);
    }
    if rate < 10. {
        let threshold = (-rate).exp();
        let mut product = 1.;
        for count in 0..REJECTION_LIMIT {
            product *= open_uniform(rng);
            if product <= threshold {
                return Ok(count as f64);
            }
        }
    } else {
        // Hoermann's PTRS transformed rejection (constants for rate >= 10).
        let b = 0.931 + 2.53 * rate.sqrt();
        let a = -0.059 + 0.02483 * b;
        let inverse_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.);
        for _ in 0..REJECTION_LIMIT {
            let u = open_uniform(rng) - 0.5;
            let v = open_uniform(rng);
            let us = 0.5 - u.abs();
            let k = ((2. * a / us + b) * u + rate + 0.43).floor();
            if us >= 0.07 && v <= vr {
                return Ok(k);
            }
            if k < 0. || (us < 0.013 && v > us) {
                continue;
            }
            let factorial = special::lgamma(&Tensor::new(vec![k + 1.], vec![])?)?.item()?;
            if (v * inverse_alpha / (a / (us * us) + b)).ln() <= -rate + k * rate.ln() - factorial {
                return Ok(k);
            }
        }
    }
    Err(invalid(
        "Poisson rejection sampler exhausted its proposal budget",
    ))
}
fn log_gamma_draw(shape: f64, rng: &mut Rng) -> Result<f64> {
    if !shape.is_finite() || shape <= 0. {
        return Err(invalid("Gamma mixing shape must be finite and positive"));
    }
    let base = if shape < 1. { shape + 1. } else { shape };
    let d = base - 1. / 3.;
    let c = (9. * d).sqrt().recip();
    for _ in 0..REJECTION_LIMIT {
        let z = rng.normal();
        let v = 1. + c * z;
        if v <= 0. {
            continue;
        }
        let v = v * v * v;
        let u = open_uniform(rng);
        if u < 1. - 0.0331 * z.powi(4) || u.ln() < 0.5 * z * z + d * (1. - v + v.ln()) {
            let log = d.ln() + v.ln();
            return Ok(if shape < 1. {
                log + open_uniform(rng).ln() / shape
            } else {
                log
            });
        }
    }
    Err(invalid(
        "Gamma mixing rejection exhausted its proposal budget",
    ))
}
fn binomial_draw(mut n: u64, mut p: f64, rng: &mut Rng) -> Result<f64> {
    let mut successes = 0_u64;
    // The beta order-statistic decomposition cuts the number of trials at
    // least in half each iteration. Small residuals use ordinary Bernoullis.
    for _ in 0..64 {
        if p == 0. {
            return Ok(successes as f64);
        }
        if p == 1. {
            return Ok((successes + n) as f64);
        }
        if n <= 32 {
            for _ in 0..n {
                successes += u64::from(rng.uniform() < p);
            }
            return Ok(successes as f64);
        }
        let a = 1 + n / 2;
        let b = n + 1 - a;
        let lg_a = log_gamma_draw(a as f64, rng)?;
        let lg_b = log_gamma_draw(b as f64, rng)?;
        let x = 1. / (1. + (lg_b - lg_a).exp());
        if x >= p {
            n = a - 1;
            p /= x;
        } else {
            successes += a;
            n = b - 1;
            p = (p - x) / (1. - x);
        }
        p = p.clamp(0., 1.);
    }
    Err(invalid("Binomial decomposition exhausted its depth budget"))
}

/// Poisson counts. Density has the exact rate=0 limit; for count=0 its rate
/// derivative is -1, avoiding the native xlogy(0,0) backward artifact.
#[derive(Clone, Debug)]
pub struct Poisson {
    rate: Tensor,
}
impl Poisson {
    pub fn new(rate: &Tensor) -> Result<Self> {
        nonnegative(rate, false)?;
        Ok(Self { rate: rate.clone() })
    }
    pub fn rate(&self) -> &Tensor {
        &self.rate
    }
}
impl ExpandableDistribution for Poisson {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.rate.expand(b)?)
    }
}
impl Distribution for Poisson {
    fn batch_shape(&self) -> Vec<usize> {
        self.rate.shape()
    }
    fn mean(&self) -> Result<Tensor> {
        Ok(self.rate.clone())
    }
    fn variance(&self) -> Result<Tensor> {
        self.mean()
    }
    fn entropy(&self) -> Result<Tensor> {
        Err(invalid(
            "Poisson entropy has no implemented convergent summation",
        ))
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        observation(x, self.rate.dtype())?;
        weighted_log(x, &self.rate)?
            .sub(&self.rate)?
            .sub(&special::lgamma(&x.add_scalar(1.)?)?)
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        Self::new(&self.rate)?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let rates = self.rate.expand(&shape)?.data();
        if rates.iter().any(|&x| x > SAMPLE_LIMIT) {
            return Err(invalid("Poisson sampling rate exceeds 1e8"));
        }
        let values = rates
            .into_iter()
            .map(|r| checked_draw(poisson_draw(r, rng)?, self.rate.dtype()))
            .collect::<Result<Vec<_>>>()?;
        Tensor::new_with_dtype(values, shape, self.rate.dtype())
    }
}
impl KlDivergence for Poisson {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let out = weighted_log(&self.rate, &self.rate)?
            .sub(&weighted_log(&self.rate, &q.rate)?)?
            .add(&q.rate)?
            .sub(&self.rate)?;
        guard(
            out,
            self.rate.requires_grad() && self.rate.data().contains(&0.),
            "Poisson KL rate derivative at zero is undefined",
        )
    }
}

/// Binomial trials. Counts must be integral and within the dtype's exact integer
/// range. Density permits the usual smooth Gamma extension in total_count, but
/// its boundary-probability count derivative is explicitly unsupported.
#[derive(Clone, Debug)]
pub struct Binomial {
    total_count: Tensor,
    probability: Probability,
}
impl Binomial {
    fn build(n: &Tensor, p: Probability) -> Result<Self> {
        nonnegative(n, true)?;
        if n.dtype() != p.probs.dtype() || n.data().iter().any(|&v| v > exact_limit(n.dtype())) {
            return Err(invalid("Binomial trial dtype/range mismatch"));
        }
        let shape = broadcast(&n.shape(), &p.probs.shape())?;
        Ok(Self {
            total_count: n.expand(&shape)?,
            probability: p.expand(&shape)?,
        })
    }
    pub fn from_probs(n: &Tensor, p: &Tensor) -> Result<Self> {
        Self::build(n, Probability::from_probs(p, false, false)?)
    }
    pub fn from_logits(n: &Tensor, l: &Tensor) -> Result<Self> {
        Self::build(n, Probability::from_logits(l)?)
    }
    pub fn total_count(&self) -> &Tensor {
        &self.total_count
    }
    pub fn probs(&self) -> &Tensor {
        &self.probability.probs
    }
    pub fn logits(&self) -> &Tensor {
        &self.probability.logits
    }
}
impl ExpandableDistribution for Binomial {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::build(&self.total_count.expand(b)?, self.probability.expand(b)?)
    }
}
impl Distribution for Binomial {
    fn batch_shape(&self) -> Vec<usize> {
        self.total_count.shape()
    }
    fn mean(&self) -> Result<Tensor> {
        self.total_count.mul(self.probs())
    }
    fn variance(&self) -> Result<Tensor> {
        self.mean()?.mul(&self.probs().neg()?.add_scalar(1.)?)
    }
    fn entropy(&self) -> Result<Tensor> {
        if self.total_count.numel() == 0 {
            return self.mean()?.scale(0.);
        }
        let support = self.enumerate_support(true)?;
        let logp = self.log_prob(&support)?;
        let safe = Tensor::where_cond(&logp.isfinite()?, &logp, &scalar(&logp, 0.)?)?;
        let out = logp.exp()?.mul(&safe)?.sum_axis(0, false)?.neg()?;
        guard(
            out,
            self.probability.boundary_grad()
                && self
                    .total_count
                    .data()
                    .iter()
                    .zip(self.probs().data())
                    .any(|(&n, p)| n > 0. && (p == 0. || p == 1.)),
            "Binomial entropy probability derivative at an endpoint is unsupported",
        )
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        observation(x, self.total_count.dtype())?;
        let shape = broadcast(&x.shape(), &self.batch_shape())?;
        if x.expand(&shape)?
            .data()
            .iter()
            .zip(self.total_count.expand(&shape)?.data())
            .any(|(&x, n)| x > n)
        {
            return Err(invalid("Binomial observation exceeds total_count"));
        }
        let remaining = self.total_count.sub(x)?;
        let out = special::lgamma(&self.total_count.add_scalar(1.)?)?
            .sub(&special::lgamma(&x.add_scalar(1.)?)?)?
            .sub(&special::lgamma(&remaining.add_scalar(1.)?)?)?
            .add(&self.probability.successes(x)?)?
            .add(&self.probability.failures(&remaining)?)?;
        guard(
            out,
            self.total_count.requires_grad()
                && !self.probability.from_logits
                && self.probs().data().iter().any(|&p| p == 0. || p == 1.),
            "Binomial total_count derivative at probability endpoints is unsupported",
        )
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        nonnegative(&self.total_count, true)?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let n = self.total_count.expand(&shape)?.data();
        let p = self.probs().expand(&shape)?.data();
        if n.iter().any(|&n| n > SAMPLE_LIMIT) {
            return Err(invalid("Binomial sampling trial count exceeds 1e8"));
        }
        let values = n
            .into_iter()
            .zip(p)
            .map(|(n, p)| checked_draw(binomial_draw(n as u64, p, rng)?, self.probs().dtype()))
            .collect::<Result<Vec<_>>>()?;
        Tensor::new_with_dtype(values, shape, self.probs().dtype())
    }
    fn enumerate_support(&self, expand: bool) -> Result<Tensor> {
        let n = self.total_count.data();
        let Some(&first) = n.first() else {
            return Err(invalid(
                "Binomial empty batch has no common enumerable trial count",
            ));
        };
        if n.iter().any(|&n| n != first) {
            return Err(invalid(
                "Binomial support enumeration requires homogeneous trial counts",
            ));
        }
        if first >= ENUMERATION_LIMIT as f64 {
            return Err(invalid("Binomial support enumeration budget exceeded"));
        }
        let length = first as usize + 1;
        let mut shape = vec![length];
        shape.extend(vec![1; self.batch_shape().len()]);
        let out = Tensor::new_with_dtype(
            (0..length).map(|n| n as f64).collect(),
            shape,
            self.probs().dtype(),
        )?;
        if expand {
            let shape = extended(&[length], &self.batch_shape(), &[])?;
            if shape_size(&shape)? > ENUMERATION_LIMIT {
                return Err(invalid("Binomial expanded support budget exceeded"));
            }
            out.expand(&shape)
        } else {
            Ok(out)
        }
    }
}
impl KlDivergence for Binomial {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let shape = broadcast(&self.batch_shape(), &q.batch_shape())?;
        if self.total_count.expand(&shape)?.data() != q.total_count.expand(&shape)?.data() {
            return Err(invalid("Binomial KL currently requires equal total_count"));
        }
        let zero_n = self
            .total_count
            .eq_tensor(&scalar(&self.total_count, 0.)?)?;
        let p = Tensor::where_cond(&zero_n, &scalar(self.probs(), 0.5)?, self.probs())?;
        let q_p = Tensor::where_cond(&zero_n, &scalar(q.probs(), 0.5)?, q.probs())?;
        let out = probability_kl(&p, &q_p)?
            .add(&probability_kl(
                &p.neg()?.add_scalar(1.)?,
                &q_p.neg()?.add_scalar(1.)?,
            )?)?
            .mul(&self.total_count)?;
        guard(
            out,
            self.probability.boundary_grad()
                && self
                    .total_count
                    .data()
                    .iter()
                    .zip(self.probs().data())
                    .any(|(&n, p)| n > 0. && (p == 0. || p == 1.)),
            "Binomial KL first-probability endpoint derivative is undefined",
        )
    }
}

/// Success counts before total_count failures, following torch.distributions.
/// total_count may be real and nonnegative. Entropy/CDF/ICDF/KL are unsupported.
#[derive(Clone, Debug)]
pub struct NegativeBinomial {
    total_count: Tensor,
    probability: Probability,
}
impl NegativeBinomial {
    fn build(n: &Tensor, p: Probability) -> Result<Self> {
        nonnegative(n, false)?;
        if n.dtype() != p.probs.dtype() {
            return Err(invalid("NegativeBinomial parameter dtypes differ"));
        }
        let shape = broadcast(&n.shape(), &p.probs.shape())?;
        Ok(Self {
            total_count: n.expand(&shape)?,
            probability: p.expand(&shape)?,
        })
    }
    pub fn from_probs(n: &Tensor, p: &Tensor) -> Result<Self> {
        Self::build(n, Probability::from_probs(p, false, true)?)
    }
    pub fn from_logits(n: &Tensor, l: &Tensor) -> Result<Self> {
        Self::build(n, Probability::from_logits(l)?)
    }
    pub fn total_count(&self) -> &Tensor {
        &self.total_count
    }
    pub fn probs(&self) -> &Tensor {
        &self.probability.probs
    }
    pub fn logits(&self) -> &Tensor {
        &self.probability.logits
    }
}
impl ExpandableDistribution for NegativeBinomial {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::build(&self.total_count.expand(b)?, self.probability.expand(b)?)
    }
}
impl Distribution for NegativeBinomial {
    fn batch_shape(&self) -> Vec<usize> {
        self.total_count.shape()
    }
    fn mean(&self) -> Result<Tensor> {
        self.total_count.mul(&self.probability.odds()?)
    }
    fn variance(&self) -> Result<Tensor> {
        self.mean()?.mul(&self.probability.odds()?.add_scalar(1.)?)
    }
    fn entropy(&self) -> Result<Tensor> {
        Err(invalid("NegativeBinomial entropy is not implemented"))
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        observation(x, self.total_count.dtype())?;
        let zero_r = self
            .total_count
            .eq_tensor(&scalar(&self.total_count, 0.)?)?;
        let safe_r =
            Tensor::where_cond(&zero_r, &scalar(&self.total_count, 1.)?, &self.total_count)?;
        let normalizer = special::lgamma(&x.add(&safe_r)?)?
            .sub(&special::lgamma(&safe_r)?)?
            .sub(&special::lgamma(&x.add_scalar(1.)?)?)?;
        let normalizer =
            Tensor::where_cond(&x.eq_tensor(&scalar(x, 0.)?)?, &scalar(x, 0.)?, &normalizer)?;
        // r log(1-p) remains unsanitized in r: at r=0,k=0 its derivative is log(1-p).
        let out = normalizer
            .add(&self.probability.successes(x)?)?
            .add(&self.total_count.mul(&self.probability.log_q()?)?)?;
        let out = Tensor::where_cond(
            &zero_r,
            &Tensor::where_cond(
                &x.eq_tensor(&scalar(x, 0.)?)?,
                &scalar(x, 0.)?,
                &scalar(x, f64::NEG_INFINITY)?,
            )?,
            &out,
        )?;
        // Restore the finite r derivative on the k=0 branch.
        let out = Tensor::where_cond(
            &x.eq_tensor(&scalar(x, 0.)?)?,
            &self.total_count.mul(&self.probability.log_q()?)?,
            &out,
        )?;
        let shape = broadcast(&x.shape(), &self.batch_shape())?;
        let impossible = self
            .total_count
            .expand(&shape)?
            .data()
            .iter()
            .zip(x.expand(&shape)?.data())
            .any(|(&r, k)| r == 0. && k > 0.);
        guard(
            out,
            impossible && (self.total_count.requires_grad() || self.probs().requires_grad()),
            "NegativeBinomial zero-count positive-observation log-density derivative is undefined",
        )
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let counts = self.total_count.expand(&shape)?.data();
        let log_odds = self.logits().expand(&shape)?.data();
        let mut draws = Vec::with_capacity(counts.len());
        for (count, log_odds) in counts.into_iter().zip(log_odds) {
            let rate = if count == 0. || log_odds == f64::NEG_INFINITY {
                0.
            } else {
                (log_gamma_draw(count, rng)? + log_odds).exp()
            };
            draws.push(checked_draw(
                poisson_draw(rate, rng)?,
                self.probs().dtype(),
            )?);
        }
        Tensor::new_with_dtype(draws, shape, self.probs().dtype())
    }
}
impl KlDivergence for NegativeBinomial {
    fn kl_divergence(&self, _q: &Self) -> Result<Tensor> {
        Err(invalid("NegativeBinomial KL is not implemented"))
    }
}

/// Number of failures before the first success (support starts at zero).
#[derive(Clone, Debug)]
pub struct Geometric {
    probability: Probability,
}
impl Geometric {
    pub fn from_probs(p: &Tensor) -> Result<Self> {
        Ok(Self {
            probability: Probability::from_probs(p, true, false)?,
        })
    }
    pub fn from_logits(l: &Tensor) -> Result<Self> {
        Ok(Self {
            probability: Probability::from_logits(l)?,
        })
    }
    pub fn probs(&self) -> &Tensor {
        &self.probability.probs
    }
    pub fn logits(&self) -> &Tensor {
        &self.probability.logits
    }
}
impl ExpandableDistribution for Geometric {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Ok(Self {
            probability: self.probability.expand(b)?,
        })
    }
}
impl Distribution for Geometric {
    fn batch_shape(&self) -> Vec<usize> {
        self.probs().shape()
    }
    fn mean(&self) -> Result<Tensor> {
        if self.probability.from_logits {
            self.logits().neg()?.exp()
        } else {
            self.probs().reciprocal()?.add_scalar(-1.)
        }
    }
    fn variance(&self) -> Result<Tensor> {
        let mean = self.mean()?;
        mean.mul(&mean.add_scalar(1.)?)
    }
    fn entropy(&self) -> Result<Tensor> {
        let mean = self.mean()?;
        let out = self
            .probability
            .log_p()?
            .neg()?
            .sub(&self.probability.failures(&mean)?)?;
        guard(
            out,
            self.probability.boundary_grad(),
            "Geometric entropy probability derivative at one is undefined",
        )
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        observation(x, self.probs().dtype())?;
        self.probability
            .failures(x)?
            .add(&self.probability.log_p()?)
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let logq = self.probability.log_q()?.expand(&shape)?.data();
        let draws = logq
            .into_iter()
            .map(|logq| {
                checked_draw(
                    (open_uniform(rng).ln() / logq).floor(),
                    self.probs().dtype(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::new_with_dtype(draws, shape, self.probs().dtype())
    }
}
impl KlDivergence for Geometric {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let mean = self.mean()?;
        let out = self
            .probability
            .log_p()?
            .sub(&q.probability.log_p()?)?
            .add(
                &self
                    .probability
                    .failures(&mean)?
                    .sub(&q.probability.failures(&mean)?)?,
            )?;
        guard(
            out,
            self.probability.boundary_grad(),
            "Geometric KL first-probability endpoint derivative is undefined",
        )
    }
}
