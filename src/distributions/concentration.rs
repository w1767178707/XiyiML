//! Concentration families: differentiable statistics/densities and ordinary
//! rejection sampling. Implicit reparameterization gradients are not provided.
use super::*;

fn log_beta(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    special::lgamma(a)?
        .add(&special::lgamma(b)?)?
        .sub(&special::lgamma(&a.add(b)?)?)
}
fn concentration_pair(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    positive(a)?;
    positive(b)?;
    let (a, b) = pair(a, b)?;
    if a.add(&b)?.data().iter().any(|x| !x.is_finite()) {
        return Err(invalid(
            "sum of concentration parameters is not representable",
        ));
    }
    Ok((a, b))
}
fn log_gamma_sample(a: f64, rng: &mut Rng) -> Result<f64> {
    // Marsaglia and Tsang rejection sampler; shape augmentation for a<1.
    let base = if a < 1. { a + 1. } else { a };
    let d = base - 1. / 3.;
    let c = (9. * d).sqrt().recip();
    for _ in 0..100_000 {
        let z = rng.normal();
        let v = 1. + c * z;
        if v <= 0. {
            continue;
        }
        let v = v * v * v;
        let u = open_uniform(rng);
        if u < 1. - 0.0331 * z.powi(4) || u.ln() < 0.5 * z * z + d * (1. - v + v.ln()) {
            let log = d.ln() + v.ln();
            return Ok(if a < 1. {
                log + open_uniform(rng).ln() / a
            } else {
                log
            });
        }
    }
    Err(invalid("Gamma rejection sampler did not converge"))
}
fn smallest(dtype: DType) -> f64 {
    dtype.min_positive().expect("floating dtype")
}

#[derive(Clone, Debug)]
pub struct Gamma {
    concentration: Tensor,
    rate: Tensor,
}
impl Gamma {
    pub fn new(concentration: &Tensor, rate: &Tensor) -> Result<Self> {
        positive(concentration)?;
        positive(rate)?;
        let (concentration, rate) = pair(concentration, rate)?;
        Ok(Self {
            concentration,
            rate,
        })
    }
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
    pub fn rate(&self) -> &Tensor {
        &self.rate
    }
}
impl Distribution for Gamma {
    fn batch_shape(&self) -> Vec<usize> {
        self.concentration.shape()
    }
    fn mean(&self) -> Result<Tensor> {
        self.concentration.div(&self.rate)
    }
    fn variance(&self) -> Result<Tensor> {
        self.concentration.div(&self.rate.square()?)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.concentration
            .sub(&self.rate.log()?)?
            .add(&special::lgamma(&self.concentration)?)?
            .add(
                &add(&self.concentration.neg()?, 1.)?
                    .mul(&special::digamma(&self.concentration)?)?,
            )
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.rate.dtype(), |v| v >= 0.)?;
        self.concentration
            .mul(&self.rate.log()?)?
            .add(&special::xlogy(&add(&self.concentration, -1.)?, x)?)?
            .sub(&self.rate.mul(x)?)?
            .sub(&special::lgamma(&self.concentration)?)
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        positive(&self.concentration)?;
        positive(&self.rate)?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let a = self.concentration.expand(&shape)?.data();
        let b = self.rate.expand(&shape)?.data();
        let mut out = Vec::with_capacity(a.len());
        for (a, b) in a.into_iter().zip(b) {
            // PyTorch also floors ordinary Gamma draws at the normal dtype minimum.
            let log_standard = log_gamma_sample(a, rng)?.max(smallest(self.rate.dtype()).ln());
            let draw = (log_standard - b.ln())
                .exp()
                .max(smallest(self.rate.dtype()));
            if !self.rate.dtype().can_represent_finite(draw) {
                return Err(invalid("Gamma sample is not representable in its dtype"));
            }
            out.push(draw);
        }
        Tensor::new_with_dtype(out, shape, self.rate.dtype())
    }
}
impl KlDivergence for Gamma {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        self.concentration
            .sub(&q.concentration)?
            .mul(&special::digamma(&self.concentration)?)?
            .sub(&special::lgamma(&self.concentration)?)?
            .add(&special::lgamma(&q.concentration)?)?
            .add(
                &q.concentration
                    .mul(&self.rate.log()?.sub(&q.rate.log()?)?)?,
            )?
            .add(
                &self
                    .concentration
                    .mul(&add(&q.rate.div(&self.rate)?, -1.)?)?,
            )
    }
}

#[derive(Clone, Debug)]
pub struct Beta {
    concentration1: Tensor,
    concentration0: Tensor,
}
impl Beta {
    pub fn new(concentration1: &Tensor, concentration0: &Tensor) -> Result<Self> {
        let (concentration1, concentration0) = concentration_pair(concentration1, concentration0)?;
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
}
impl Distribution for Beta {
    fn batch_shape(&self) -> Vec<usize> {
        self.concentration1.shape()
    }
    fn mean(&self) -> Result<Tensor> {
        self.concentration1
            .div(&self.concentration1.add(&self.concentration0)?)
    }
    fn variance(&self) -> Result<Tensor> {
        let sum = self.concentration1.add(&self.concentration0)?;
        self.concentration1
            .div(&sum)?
            .mul(&self.concentration0.div(&sum)?)?
            .div(&add(&sum, 1.)?)
    }
    fn entropy(&self) -> Result<Tensor> {
        let (a, b) = (&self.concentration1, &self.concentration0);
        let sum = a.add(b)?;
        log_beta(a, b)?
            .sub(&add(a, -1.)?.mul(&special::digamma(a)?)?)?
            .sub(&add(b, -1.)?.mul(&special::digamma(b)?)?)?
            .add(&add(&sum, -2.)?.mul(&special::digamma(&sum)?)?)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        probability(x, self.concentration1.dtype())?;
        special::xlogy(&add(&self.concentration1, -1.)?, x)?
            .add(&special::xlogy(
                &add(&self.concentration0, -1.)?,
                &add(&x.neg()?, 1.)?,
            )?)?
            .sub(&log_beta(&self.concentration1, &self.concentration0)?)
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        concentration_pair(&self.concentration1, &self.concentration0)?;
        let shape = extended(sample, &self.batch_shape(), &[])?;
        let a = self.concentration1.expand(&shape)?.data();
        let b = self.concentration0.expand(&shape)?.data();
        let mut out = Vec::with_capacity(a.len());
        for (a, b) in a.into_iter().zip(b) {
            let x = log_gamma_sample(a, rng)?;
            let y = log_gamma_sample(b, rng)?;
            if x == f64::NEG_INFINITY && y == f64::NEG_INFINITY {
                return Err(invalid(
                    "Beta concentration is too small for the reference sampler",
                ));
            }
            let z = x - y;
            let p = if z >= 0. {
                1. / (1. + (-z).exp())
            } else {
                z.exp() / (1. + z.exp())
            };
            let eps = self
                .concentration1
                .dtype()
                .epsilon()
                .expect("floating dtype");
            out.push(p.clamp(smallest(self.concentration1.dtype()), 1. - eps));
        }
        Tensor::new_with_dtype(out, shape, self.concentration1.dtype())
    }
}
impl KlDivergence for Beta {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        let (a, b, c, d) = (
            &self.concentration1,
            &self.concentration0,
            &q.concentration1,
            &q.concentration0,
        );
        let sum = a.add(b)?;
        let psi = special::digamma(&sum)?;
        log_beta(c, d)?
            .sub(&log_beta(a, b)?)?
            .add(&a.sub(c)?.mul(&special::digamma(a)?.sub(&psi)?)?)?
            .add(&b.sub(d)?.mul(&special::digamma(b)?.sub(&psi)?)?)
    }
}

#[derive(Clone, Debug)]
pub struct Dirichlet {
    concentration: Tensor,
}
impl Dirichlet {
    pub fn new(concentration: &Tensor) -> Result<Self> {
        positive(concentration)?;
        if concentration.shape().last().is_none_or(|&k| k == 0) {
            return Err(invalid("Dirichlet needs a nonempty event axis"));
        }
        if concentration
            .sum_dim(-1, false)?
            .data()
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("Dirichlet concentration sum is not representable"));
        }
        Ok(Self {
            concentration: concentration.clone(),
        })
    }
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
    fn total(&self) -> Result<Tensor> {
        self.concentration.sum_dim(-1, true)
    }
    fn log_beta(&self) -> Result<Tensor> {
        special::lgamma(&self.concentration)?
            .sum_dim(-1, false)?
            .sub(&special::lgamma(&self.total()?.squeeze(Some(-1))?)?)
    }
}
impl Distribution for Dirichlet {
    fn batch_shape(&self) -> Vec<usize> {
        let mut shape = self.concentration.shape();
        shape.pop();
        shape
    }
    fn event_shape(&self) -> Vec<usize> {
        vec![*self.concentration.shape().last().unwrap()]
    }
    fn mean(&self) -> Result<Tensor> {
        self.concentration.div(&self.total()?)
    }
    fn variance(&self) -> Result<Tensor> {
        let p = self.mean()?;
        p.mul(&add(&p.neg()?, 1.)?)?.div(&add(&self.total()?, 1.)?)
    }
    fn entropy(&self) -> Result<Tensor> {
        let k = self.event_shape()[0] as f64;
        let a = &self.concentration;
        let total = self.total()?;
        self.log_beta()?
            .add(
                &add(&total, -k)?
                    .mul(&special::digamma(&total)?)?
                    .squeeze(Some(-1))?,
            )?
            .sub(
                &add(a, -1.)?
                    .mul(&special::digamma(a)?)?
                    .sum_dim(-1, false)?,
            )
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        value(x, self.concentration.dtype(), |v| (0. ..=1.).contains(&v))?;
        let tolerance = match x.dtype() {
            DType::F64 => 1e-12,
            DType::F32 => 1e-6,
            _ => 8. * x.dtype().epsilon().expect("floating"),
        };
        if x.shape().last() != self.concentration.shape().last()
            || x.sum_dim(-1, false)?
                .data()
                .iter()
                .any(|&s| (s - 1.).abs() > tolerance)
        {
            return Err(invalid(
                "Dirichlet value must lie on the probability simplex",
            ));
        }
        special::xlogy(&add(&self.concentration, -1.)?, x)?
            .sum_dim(-1, false)?
            .sub(&self.log_beta()?)
    }
    fn sample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        Self::new(&self.concentration)?;
        let shape = extended(sample, &self.batch_shape(), &self.event_shape())?;
        let a = self.concentration.expand(&shape)?.data();
        let k = self.event_shape()[0];
        let mut out = Vec::with_capacity(a.len());
        for row in a.chunks_exact(k) {
            let mut logs = Vec::with_capacity(k);
            for &a in row {
                logs.push(log_gamma_sample(a, rng)?);
            }
            let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !max.is_finite() {
                return Err(invalid(
                    "Dirichlet concentration is too small for the reference sampler",
                ));
            }
            let total = logs.iter().map(|l| (l - max).exp()).sum::<f64>();
            out.extend(
                logs.iter()
                    .map(|l| ((l - max).exp() / total).max(smallest(self.concentration.dtype()))),
            );
        }
        let dtype = self.concentration.dtype();
        let result = Tensor::new_with_dtype(out, shape, dtype)?;
        if matches!(dtype, DType::F16 | DType::BF16)
            && result.data().chunks_exact(k).any(|row| {
                (row.iter().sum::<f64>() - 1.).abs() > 8. * dtype.epsilon().expect("floating")
            })
        {
            return Err(invalid(
                "Dirichlet sample simplex is not representable in half storage",
            ));
        }
        Ok(result)
    }
}
impl KlDivergence for Dirichlet {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        if self.event_shape() != q.event_shape() {
            return Err(invalid("Dirichlet KL requires equal event shapes"));
        }
        q.log_beta()?.sub(&self.log_beta()?)?.add(
            &self
                .concentration
                .sub(&q.concentration)?
                .mul(
                    &special::digamma(&self.concentration)?
                        .sub(&special::digamma(&self.total()?)?)?,
                )?
                .sum_dim(-1, false)?,
        )
    }
}
