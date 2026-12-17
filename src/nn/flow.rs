use crate::{DType, Error, Result, Tensor};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FlowMethod {
    Update,
    Euler,
    Midpoint,
    Heun,
    Rk4,
}

/// Expressions use the current scalar state, its fixed input and the local time.
#[derive(Debug, Clone)]
pub enum FlowExpr {
    State,
    Drive,
    Time,
    Constant(f32),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Div(Box<Self>, Box<Self>),
    Tanh(Box<Self>),
    Exp(Box<Self>),
    Sin(Box<Self>),
    Cos(Box<Self>),
    Positive(Box<Self>, Box<Self>, Box<Self>),
}

impl From<f32> for FlowExpr {
    fn from(x: f32) -> Self {
        Self::Constant(x)
    }
}
macro_rules! operator {
    ($name:ident,$method:ident) => {
        impl<T: Into<Self>> std::ops::$name<T> for FlowExpr {
            type Output = Self;
            fn $method(self, rhs: T) -> Self {
                Self::$name(Box::new(self), Box::new(rhs.into()))
            }
        }
    };
}
operator!(Add, add);
operator!(Sub, sub);
operator!(Mul, mul);
operator!(Div, div);
impl std::ops::Neg for FlowExpr {
    type Output = Self;
    fn neg(self) -> Self {
        Self::Constant(0.) - self
    }
}

impl FlowExpr {
    pub fn tanh(self) -> Self {
        Self::Tanh(Box::new(self))
    }
    pub fn exp(self) -> Self {
        Self::Exp(Box::new(self))
    }
    pub fn sin(self) -> Self {
        Self::Sin(Box::new(self))
    }
    pub fn cos(self) -> Self {
        Self::Cos(Box::new(self))
    }
    pub fn if_positive(self, yes: impl Into<Self>, no: impl Into<Self>) -> Self {
        Self::Positive(Box::new(self), Box::new(yes.into()), Box::new(no.into()))
    }
    fn validate(&self, budget: &mut usize) -> Result<()> {
        use FlowExpr::*;
        *budget = budget
            .checked_sub(1)
            .ok_or_else(|| Error::InvalidArgument("flow expression exceeds 128 nodes".into()))?;
        match self {
            Constant(v) if !v.is_finite() => {
                Err(Error::InvalidArgument("nonfinite flow constant".into()))
            }
            Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) => {
                a.validate(budget)?;
                b.validate(budget)
            }
            Sin(x) | Cos(x) | Tanh(x) | Exp(x) => x.validate(budget),
            Positive(c, a, b) => {
                c.validate(budget)?;
                a.validate(budget)?;
                b.validate(budget)
            }
            _ => Ok(()),
        }
    }
    fn literal(&self) -> f64 {
        let Self::Constant(x) = self else {
            unreachable!()
        };
        f64::from(*x)
    }
    fn eval(&self, state: &Tensor, drive: &Tensor, t: f64) -> Result<Tensor> {
        use FlowExpr::*;
        let e = |v: &Self| v.eval(state, drive, t);
        match self {
            State => Ok(state.clone()),
            Drive => Ok(drive.clone()),
            Time => Tensor::full(&[], t, state.dtype()),
            Constant(v) => Tensor::full(&[], f64::from(*v), state.dtype()),
            Add(x, y) if matches!(**y, Constant(_)) => e(x)?.add_scalar(y.literal()),
            Add(x, y) if matches!(**x, Constant(_)) => e(y)?.add_scalar(x.literal()),
            Sub(x, y) if matches!(**y, Constant(_)) => e(x)?.add_scalar(-y.literal()),
            Sub(x, y)
                if matches!(**x, Constant(_))
                    && !crate::is_grad_enabled()
                    && state.dtype() == DType::F32 =>
            {
                let rhs = e(y)?;
                let value = x.literal();
                let data = rhs
                    .with_f32_data(|v| v.iter().map(|&r| (value - f64::from(r)) as f32).collect());
                Tensor::from_f32_values(data, rhs.shape())
            }
            Mul(x, y) if matches!(**y, Constant(_)) => e(x)?.scale(y.literal()),
            Mul(x, y) if matches!(**x, Constant(_)) => e(y)?.scale(x.literal()),
            Add(x, y) | Sub(x, y) => {
                let left = e(x)?;
                let subtract = matches!(self, Sub(..));
                if let Mul(value, factor) = &**y
                    && let Constant(scale) = &**factor
                {
                    return advance(&left, &e(value)?, f64::from(*scale), subtract);
                }
                let right = e(y)?;
                if right.ndim() == 0
                    && !right.requires_grad()
                    && !subtract
                    && !crate::is_grad_enabled()
                {
                    left.add_scalar(right.item()?)
                } else if subtract {
                    left.sub(&right)
                } else {
                    left.add(&right)
                }
            }
            Mul(x, y) => e(x)?.mul(&e(y)?),
            Div(x, y) => e(x)?.div(&e(y)?),
            Sin(x) => e(x)?.sin(),
            Cos(x) => e(x)?.cos(),
            Exp(x) => e(x)?.exp(),
            Tanh(x) => e(x)?.tanh(),
            Positive(c, a, b) => where_positive(&e(c)?, &e(a)?, &e(b)?),
        }
    }
}

// Preserve the scale's storage rounding before the addition, including h / 6 in RK4.
fn advance(x: &Tensor, k: &Tensor, scale: f64, subtract: bool) -> Result<Tensor> {
    if x.dtype() != DType::F32 || x.shape_ref() != k.shape_ref() {
        let delta = k.scale(scale)?;
        return if subtract {
            x.sub(&delta)
        } else {
            x.add(&delta)
        };
    }
    let values = x.with_f32_data(|a| {
        k.with_f32_data(|b| {
            a.iter()
                .zip(b)
                .map(|(&v, &d)| {
                    let delta = f64::from((f64::from(d) * scale) as f32);
                    let v = f64::from(v);
                    (if subtract { v - delta } else { v + delta }) as f32
                })
                .collect()
        })
    });
    let out = Tensor::from_f32_values(values, x.shape())?;
    let (dx, dk) = (x.requires_grad(), k.requires_grad());
    if !crate::is_grad_enabled() || !(dx || dk) {
        return Ok(out);
    }
    Ok(out.with_optional_vjp(
        vec![x.clone(), k.clone()],
        move |g| {
            let a = dx.then(|| g.iter().map(|&v| 0. + v).collect());
            let b = dk.then(|| {
                g.iter()
                    .map(|&v| {
                        let upstream = if subtract { 0. - v } else { 0. + v };
                        upstream * scale
                    })
                    .collect()
            });
            Ok(vec![a, b])
        },
        move |g| {
            let upstream = if subtract { g.neg()? } else { g.clone() };
            Ok(vec![Some(g.clone()), Some(upstream.scale(scale)?)])
        },
    ))
}

pub(super) fn where_positive(mask: &Tensor, yes: &Tensor, no: &Tensor) -> Result<Tensor> {
    if yes.dtype() == DType::F32
        && no.dtype() == DType::F32
        && mask.dtype() == DType::F32
        && mask.shape_ref() == yes.shape_ref()
        && yes.shape_ref() == no.shape_ref()
    {
        return choose(positive(mask), yes, no);
    }
    let condition = mask.gt(&Tensor::full(&[], 0., mask.dtype())?)?;
    Tensor::where_cond(&condition, yes, no)
}

fn positive(mask: &Tensor) -> Vec<bool> {
    if mask.dtype() == DType::F32 {
        mask.with_f32_data(|v| v.iter().map(|&x| x > 0.).collect())
    } else {
        mask.with_f64_data(|v| v.iter().map(|&x| x > 0.).collect())
    }
}

// Matching shapes need just the branch mask, with no per-input gather maps.
fn choose(mask: Vec<bool>, yes: &Tensor, no: &Tensor) -> Result<Tensor> {
    let shape = yes.shape();
    let y = if yes.dtype() == DType::F32 {
        let raw = yes.with_f32_data(|a| {
            no.with_f32_data(|b| {
                a.iter()
                    .zip(b)
                    .zip(&mask)
                    .map(|((&x, &y), &m)| if m { x } else { y })
                    .collect()
            })
        });
        Tensor::from_f32_values(raw, shape)?
    } else {
        let raw = yes.with_f64_data(|a| {
            no.with_f64_data(|b| {
                a.iter()
                    .zip(b)
                    .zip(&mask)
                    .map(|((&x, &y), &m)| if m { x } else { y })
                    .collect()
            })
        });
        Tensor::new(raw, shape)?
    };
    if !crate::is_grad_enabled() || !(yes.requires_grad() || no.requires_grad()) {
        return Ok(y);
    }
    let mask = Arc::new(mask);
    let (dy, dn) = (yes.requires_grad(), no.requires_grad());
    let saved = mask.clone();
    Ok(y.with_optional_vjp(
        vec![yes.clone(), no.clone()],
        move |g| {
            let branch = |take| {
                g.iter()
                    .zip(mask.iter())
                    .map(|(&v, &m)| if m == take { v } else { 0. })
                    .collect()
            };
            Ok(vec![dy.then(|| branch(true)), dn.then(|| branch(false))])
        },
        move |g| {
            let m = Tensor::from_bool(saved.to_vec(), g.shape())?;
            let z = g.zeros_like()?;
            Ok(vec![
                Some(Tensor::where_cond(&m, g, &z)?),
                Some(Tensor::where_cond(&m, &z, g)?),
            ])
        },
    ))
}

/// Bounded independent scalar recurrences. Update returns a new state, other methods take a derivative.
#[derive(Debug, Clone)]
pub struct ScalarFlow {
    method: FlowMethod,
    dt: f32,
    steps: u32,
    body: Arc<FlowExpr>,
    guard: Option<Arc<FlowExpr>>,
}

impl ScalarFlow {
    pub fn new(
        method: FlowMethod,
        dt: f32,
        steps: u32,
        build: impl FnOnce(FlowExpr, FlowExpr, FlowExpr) -> FlowExpr,
    ) -> Result<Self> {
        if !dt.is_finite() || dt == 0. || !(1..=4096).contains(&steps) {
            return Err(Error::InvalidArgument(
                "flow needs finite nonzero dt and 1..=4096 steps".into(),
            ));
        }
        let expr = build(FlowExpr::State, FlowExpr::Drive, FlowExpr::Time);
        expr.validate(&mut 128)?;
        Ok(Self {
            method,
            dt,
            steps,
            body: Arc::new(expr),
            guard: None,
        })
    }
    /// Test before each step. A stopped element keeps its last state.
    pub fn while_positive(
        mut self,
        build: impl FnOnce(FlowExpr, FlowExpr, FlowExpr) -> FlowExpr,
    ) -> Result<Self> {
        let expr = build(FlowExpr::State, FlowExpr::Drive, FlowExpr::Time);
        expr.validate(&mut 128)?;
        self.guard = Some(Arc::new(expr));
        Ok(self)
    }
    pub fn method(&self) -> FlowMethod {
        self.method
    }
    pub fn steps(&self) -> u32 {
        self.steps
    }
    pub fn dt(&self) -> f32 {
        self.dt
    }
    pub fn expression(&self) -> &FlowExpr {
        &self.body
    }
    pub fn guard(&self) -> Option<&FlowExpr> {
        self.guard.as_deref()
    }

    pub fn forward(&self, initial: &Tensor, drive: &Tensor) -> Result<Tensor> {
        if !matches!(initial.dtype(), DType::F32 | DType::F64) || drive.dtype() != initial.dtype() {
            return Err(Error::InvalidArgument(
                "flow expects matching floating tensors".into(),
            ));
        }
        let shape = initial.shape();
        let drive = if drive.shape() == shape {
            drive.clone()
        } else {
            drive.expand(&shape)?
        };
        let mut y = initial.clone();
        let h = f64::from(self.dt);
        let mut active: Option<Vec<bool>> = None;
        for i in 0..self.steps {
            let t = f64::from(i) * h;
            if let Some(test) = &self.guard {
                let next = crate::no_grad(|| test.eval(&y, &drive, t))?;
                let mut keep = positive(&next);
                if next.ndim() == 0 {
                    keep.resize(initial.numel(), keep[0]);
                }
                if let Some(prev) = &active {
                    for (k, &was_active) in keep.iter_mut().zip(prev) {
                        *k &= was_active;
                    }
                }
                active = Some(keep);
            }
            let f = |v: &Tensor, s: f64| self.body.eval(v, &drive, s);
            let advance = |k: &Tensor, dt: f64| self::advance(&y, k, dt, false);
            let a = f(&y, t)?;
            let next = match self.method {
                FlowMethod::Update if a.shape() == shape => a,
                FlowMethod::Update => a.expand(&shape)?,
                FlowMethod::Euler => advance(&a, h)?,
                FlowMethod::Midpoint => advance(&f(&advance(&a, h * 0.5)?, t + h * 0.5)?, h)?,
                FlowMethod::Heun => {
                    let b = f(&advance(&a, h)?, t + h)?;
                    advance(&a.add(&b)?, h * 0.5)?
                }
                FlowMethod::Rk4 => {
                    let b = f(&advance(&a, h * 0.5)?, t + h * 0.5)?;
                    let c = f(&advance(&b, h * 0.5)?, t + h * 0.5)?;
                    let d = f(&advance(&c, h)?, t + h)?;
                    let sum = self::advance(&a, &b, 2., false)?;
                    let sum = self::advance(&sum, &c, 2., false)?;
                    advance(&sum.add(&d)?, h / 6.)?
                }
            };
            y = if let Some(mask) = &active {
                choose(mask.clone(), &next, &y)?
            } else {
                next
            };
        }
        Ok(y)
    }
}
