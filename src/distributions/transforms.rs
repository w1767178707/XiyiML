//! Elementwise bijections and density changes with explicit event reductions.
use super::*;
use std::rc::Rc;

fn real(x: &Tensor) -> Result<()> {
    if !matches!(x.dtype(), DType::F32 | DType::F64) || x.data().iter().any(|v| !v.is_finite()) {
        return Err(invalid("transforms require finite F32/F64 inputs"));
    }
    Ok(())
}
fn support(x: &Tensor, p: impl Fn(f64) -> bool) -> Result<()> {
    real(x)?;
    if x.data().iter().any(|&v| !p(v)) {
        return Err(invalid("value outside transform inverse domain"));
    }
    Ok(())
}

/// Pure elementwise bijection. Jacobians have the broadcasted element shape;
/// TransformedDistribution performs event reductions. No inverse cache is kept.
pub trait Transform: std::fmt::Debug {
    fn forward(&self, x: &Tensor) -> Result<Tensor>;
    fn inverse(&self, y: &Tensor) -> Result<Tensor>;
    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> Result<Tensor>;
    fn forward_shape(&self, shape: &[usize]) -> Result<Vec<usize>> {
        shape_size(shape)?;
        Ok(shape.to_vec())
    }
    /// A uniform monotonic sign, or None when it differs across parameters.
    fn sign(&self) -> Option<i8> {
        Some(1)
    }
}

#[derive(Clone, Debug)]
pub struct AffineTransform {
    loc: Tensor,
    scale: Tensor,
}
impl AffineTransform {
    pub fn new(loc: &Tensor, scale: &Tensor) -> Result<Self> {
        real(loc)?;
        real(scale)?;
        let (loc, scale) = pair(loc, scale)?;
        if scale.data().contains(&0.) {
            return Err(invalid("Affine scale must be nonzero"));
        }
        Ok(Self { loc, scale })
    }
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
    fn check(&self, x: &Tensor) -> Result<()> {
        real(x)?;
        real(&self.loc)?;
        real(&self.scale)?;
        if x.dtype() != self.loc.dtype() || self.scale.data().contains(&0.) {
            return Err(invalid("Affine dtype/scale mismatch"));
        }
        Ok(())
    }
}
impl Transform for AffineTransform {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.check(x)?;
        x.mul(&self.scale)?.add(&self.loc)
    }
    fn inverse(&self, y: &Tensor) -> Result<Tensor> {
        self.check(y)?;
        y.sub(&self.loc)?.div(&self.scale)
    }
    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> Result<Tensor> {
        self.check(x)?;
        self.scale
            .abs()?
            .log()?
            .expand(&self.forward_shape(&x.shape())?)
    }
    fn forward_shape(&self, s: &[usize]) -> Result<Vec<usize>> {
        broadcast(s, &self.loc.shape())
    }
    fn sign(&self) -> Option<i8> {
        let v = self.scale.data();
        if v.iter().all(|&v| v > 0.) {
            Some(1)
        } else if v.iter().all(|&v| v < 0.) {
            Some(-1)
        } else {
            None
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpTransform;
impl Transform for ExpTransform {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        real(x)?;
        let y = x.exp()?;
        real(&y)?;
        Ok(y)
    }
    fn inverse(&self, y: &Tensor) -> Result<Tensor> {
        support(y, |v| v > 0.)?;
        y.log()
    }
    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> Result<Tensor> {
        real(x)?;
        Ok(x.clone())
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct SigmoidTransform;
impl Transform for SigmoidTransform {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        real(x)?;
        x.sigmoid()?.clamp(
            x.dtype().min_positive().unwrap(),
            1. - x.dtype().epsilon().unwrap(),
        )
    }
    fn inverse(&self, y: &Tensor) -> Result<Tensor> {
        support(y, |v| v > 0. && v < 1.)?;
        y.log()?.sub(&y.neg()?.log1p()?)
    }
    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> Result<Tensor> {
        real(x)?;
        x.neg()?
            .softplus(1., 20.)?
            .add(&x.softplus(1., 20.)?)?
            .neg()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct TanhTransform;
impl Transform for TanhTransform {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        real(x)?;
        x.tanh()
    }
    fn inverse(&self, y: &Tensor) -> Result<Tensor> {
        support(y, |v| v.abs() < 1.)?;
        y.log1p()?.sub(&y.neg()?.log1p()?)?.scale(0.5)
    }
    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> Result<Tensor> {
        real(x)?;
        x.neg()?
            .add_scalar(LN_2)?
            .sub(&x.scale(-2.)?.softplus(1., 20.)?)?
            .scale(2.)
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct SoftplusTransform;
impl Transform for SoftplusTransform {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        real(x)?;
        x.softplus(1., 20.)
    }
    fn inverse(&self, y: &Tensor) -> Result<Tensor> {
        support(y, |v| v > 0.)?;
        y.neg()?.expm1()?.neg()?.log()?.add(y)
    }
    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> Result<Tensor> {
        real(x)?;
        x.neg()?.softplus(1., 20.)?.neg()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct PowerTransform {
    exponent: f64,
}
impl PowerTransform {
    pub fn new(exponent: f64) -> Result<Self> {
        if !exponent.is_finite() || exponent == 0. {
            return Err(invalid("Power exponent must be finite and nonzero"));
        }
        Ok(Self { exponent })
    }
    pub fn exponent(&self) -> f64 {
        self.exponent
    }
}
impl Transform for PowerTransform {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        support(x, |v| v > 0.)?;
        let y = x.powf(self.exponent)?;
        real(&y)?;
        Ok(y)
    }
    fn inverse(&self, y: &Tensor) -> Result<Tensor> {
        support(y, |v| v > 0.)?;
        y.powf(1. / self.exponent)
    }
    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> Result<Tensor> {
        support(x, |v| v > 0.)?;
        x.log()?
            .scale(self.exponent - 1.)?
            .add_scalar(self.exponent.abs().ln())
    }
    fn sign(&self) -> Option<i8> {
        Some(if self.exponent > 0. { 1 } else { -1 })
    }
}

#[derive(Clone, Debug, Default)]
pub struct ComposeTransform {
    parts: Vec<Rc<dyn Transform>>,
}
impl ComposeTransform {
    pub fn new(parts: Vec<Rc<dyn Transform>>) -> Self {
        Self { parts }
    }
    pub fn parts(&self) -> &[Rc<dyn Transform>] {
        &self.parts
    }
}
impl Transform for ComposeTransform {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for t in &self.parts {
            x = t.forward(&x)?;
        }
        Ok(x)
    }
    fn inverse(&self, y: &Tensor) -> Result<Tensor> {
        let mut y = y.clone();
        for t in self.parts.iter().rev() {
            y = t.inverse(&y)?;
        }
        Ok(y)
    }
    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        let mut jac = x.zeros_like()?;
        for t in &self.parts {
            let y = t.forward(&x)?;
            jac = jac.add(&t.log_abs_det_jacobian(&x, &y)?)?;
            x = y;
        }
        Ok(jac)
    }
    fn forward_shape(&self, s: &[usize]) -> Result<Vec<usize>> {
        self.parts
            .iter()
            .try_fold(s.to_vec(), |s, t| t.forward_shape(&s))
    }
    fn sign(&self) -> Option<i8> {
        self.parts.iter().try_fold(1, |s, t| Some(s * t.sign()?))
    }
}

/// Event-preserving elementwise transformation of an expandable distribution.
/// Mean, variance and entropy are not generally analytic and return errors.
/// No inverse cache: log_prob requires interior outputs. For saturated tanh
/// samples, rsample_with_log_prob retains the finite preimage density instead.
#[derive(Clone, Debug)]
pub struct TransformedDistribution<D> {
    base: D,
    transforms: Vec<Rc<dyn Transform>>,
    batch: Vec<usize>,
    event: Vec<usize>,
}
impl<D: ExpandableDistribution> TransformedDistribution<D> {
    pub fn new(base: D, transforms: Vec<Rc<dyn Transform>>) -> Result<Self> {
        let event = base.event_shape();
        let mut shape = extended(&[], &base.batch_shape(), &event)?;
        for t in &transforms {
            shape = t.forward_shape(&shape)?;
        }
        if shape.len() < event.len() || shape[shape.len() - event.len()..] != event {
            return Err(invalid("transforms cannot expand event dimensions"));
        }
        let batch = shape[..shape.len() - event.len()].to_vec();
        let base = base.expand_batch(&batch)?;
        Ok(Self {
            base,
            transforms,
            batch,
            event,
        })
    }
    pub fn base_distribution(&self) -> &D {
        &self.base
    }
    pub fn transforms(&self) -> &[Rc<dyn Transform>] {
        &self.transforms
    }
    fn forward(&self, mut x: Tensor) -> Result<Tensor> {
        for t in &self.transforms {
            x = t.forward(&x)?;
        }
        Ok(x)
    }
    /// Joint pathwise sample and density using forward preimages. Useful when
    /// finite precision tanh outputs equal +/-1 and cannot be inverted reliably.
    pub fn rsample_with_log_prob(
        &self,
        sample: &[usize],
        rng: &mut Rng,
    ) -> Result<(Tensor, Tensor)> {
        let mut x = self.base.rsample(sample, rng)?;
        let mut log = self.base.log_prob(&x)?;
        for t in &self.transforms {
            let y = t.forward(&x)?;
            log = log.sub(&reduce_event(
                &t.log_abs_det_jacobian(&x, &y)?,
                self.event.len(),
            )?)?;
            x = y;
        }
        Ok((x, log))
    }
}
impl<D: ExpandableDistribution> Distribution for TransformedDistribution<D> {
    fn batch_shape(&self) -> Vec<usize> {
        self.batch.clone()
    }
    fn event_shape(&self) -> Vec<usize> {
        self.event.clone()
    }
    fn has_rsample(&self) -> bool {
        self.base.has_rsample()
    }
    fn mean(&self) -> Result<Tensor> {
        Err(invalid(
            "general transformed mean has no analytic implementation",
        ))
    }
    fn variance(&self) -> Result<Tensor> {
        Err(invalid(
            "general transformed variance has no analytic implementation",
        ))
    }
    fn entropy(&self) -> Result<Tensor> {
        Err(invalid(
            "general transformed entropy has no analytic implementation",
        ))
    }
    fn log_prob(&self, y: &Tensor) -> Result<Tensor> {
        if y.ndim() < self.event.len() || y.shape()[y.ndim() - self.event.len()..] != self.event {
            return Err(invalid("transformed value event shape mismatch"));
        }
        let mut x = y.clone();
        let mut jac = y.zeros_like()?;
        for t in self.transforms.iter().rev() {
            let previous = t.inverse(&x)?;
            jac = jac.add(&t.log_abs_det_jacobian(&previous, &x)?)?;
            x = previous;
        }
        self.base
            .log_prob(&x)?
            .sub(&reduce_event(&jac, self.event.len())?)
    }
    fn sample(&self, s: &[usize], rng: &mut Rng) -> Result<Tensor> {
        no_grad(|| self.forward(self.base.sample(s, rng)?))
    }
    fn rsample(&self, s: &[usize], rng: &mut Rng) -> Result<Tensor> {
        self.forward(self.base.rsample(s, rng)?)
    }
    fn cdf(&self, y: &Tensor) -> Result<Tensor> {
        if !self.event.is_empty() {
            return Err(invalid("transformed CDF requires scalar events"));
        }
        let mut x = y.clone();
        let mut sign = 1;
        for t in self.transforms.iter().rev() {
            sign *= t
                .sign()
                .ok_or_else(|| invalid("CDF needs a uniform monotonic transform sign"))?;
            x = t.inverse(&x)?;
        }
        let p = self.base.cdf(&x)?;
        if sign > 0 {
            Ok(p)
        } else {
            p.neg()?.add_scalar(1.)
        }
    }
    fn icdf(&self, p: &Tensor) -> Result<Tensor> {
        if !self.event.is_empty() {
            return Err(invalid("transformed inverse CDF requires scalar events"));
        }
        let sign = self.transforms.iter().try_fold(1, |s, t| {
            Ok::<_, Error>(
                s * t
                    .sign()
                    .ok_or_else(|| invalid("inverse CDF needs uniform sign"))?,
            )
        })?;
        let p = if sign > 0 {
            p.clone()
        } else {
            p.neg()?.add_scalar(1.)?
        };
        self.forward(self.base.icdf(&p)?)
    }
}
impl<D: ExpandableDistribution> ExpandableDistribution for TransformedDistribution<D> {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(self.base.expand_batch(b)?, self.transforms.clone())
    }
}
