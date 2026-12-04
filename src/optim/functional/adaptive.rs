//! Differentiable adaptive updates for dense F32/F64 parameters.
use super::{HyperParameter, Range, invalid, matching, one_minus, parameter};
use crate::{Result, Tensor};

fn gradient_with_decay(p: &Tensor, g: &Tensor, decay: &Tensor, maximize: bool) -> Result<Tensor> {
    matching(g, p, false)?;
    let direction = if maximize { g.neg()? } else { g.clone() };
    direction.add(&p.mul(decay)?)
}

fn next_step(step: u64) -> Result<u64> {
    step.checked_add(1)
        .filter(|&s| s <= 1u64 << 53)
        .ok_or_else(|| invalid("adaptive optimizer step exceeds exact F64 integer range"))
}

fn square_average(
    old: &Tensor,
    sample: &Tensor,
    retention: &Tensor,
    incoming: &Tensor,
) -> Result<Tensor> {
    // Match the multiplication order of addcmul_(sample, sample, value=incoming).
    // Scaling first keeps the weighted square finite when the raw square overflows.
    old.mul(retention)?.add(&sample.mul(incoming)?.mul(sample)?)
}

#[derive(Clone, Debug)]
pub struct AdagradOptions {
    pub learning_rate: HyperParameter,
    pub learning_rate_decay: HyperParameter,
    pub weight_decay: HyperParameter,
    pub epsilon: HyperParameter,
    pub maximize: bool,
}
impl Default for AdagradOptions {
    fn default() -> Self {
        Self {
            learning_rate: 0.01.into(),
            learning_rate_decay: 0.0.into(),
            weight_decay: 0.0.into(),
            epsilon: 1e-10.into(),
            maximize: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AdagradState {
    pub step: u64,
    pub sum: Tensor,
}
impl AdagradState {
    /// A scalar initial accumulator can itself carry a hypergradient.
    pub fn new(p: &Tensor, initial: impl Into<HyperParameter>) -> Result<Self> {
        parameter(p)?;
        let initial =
            initial
                .into()
                .tensor(p.dtype(), Range::Nonnegative, "initial accumulator")?;
        Ok(Self {
            step: 0,
            sum: p.zeros_like()?.add(&initial)?,
        })
    }
    pub fn detached(&self) -> Self {
        Self {
            step: self.step,
            sum: self.sum.detach(),
        }
    }
}

/// Pure Adagrad. A missing gradient also skips learning-rate decay and state evolution.
pub fn adagrad(
    p: &Tensor,
    gradient: Option<&Tensor>,
    state: &AdagradState,
    options: &AdagradOptions,
) -> Result<(Tensor, AdagradState)> {
    parameter(p)?;
    matching(&state.sum, p, true)?;
    let dtype = p.dtype();
    let lr = options
        .learning_rate
        .tensor(dtype, Range::Nonnegative, "learning rate")?;
    let lr_decay =
        options
            .learning_rate_decay
            .tensor(dtype, Range::Nonnegative, "learning rate decay")?;
    let decay = options
        .weight_decay
        .tensor(dtype, Range::Nonnegative, "weight decay")?;
    let eps = options
        .epsilon
        .tensor(dtype, Range::Nonnegative, "epsilon")?;
    let Some(raw) = gradient else {
        return Ok((p.clone(), state.clone()));
    };
    let step = next_step(state.step)?;
    let g = gradient_with_decay(p, raw, &decay, options.maximize)?;
    let rate = lr.div(&lr_decay.scale(state.step as f64)?.add_scalar(1.0)?)?;
    let sum = state.sum.add(&g.square()?)?;
    let next = p.sub(&g.div(&sum.sqrt()?.add(&eps)?)?.mul(&rate)?)?;
    Ok((next, AdagradState { step, sum }))
}

#[derive(Clone, Debug)]
pub struct AdadeltaOptions {
    pub learning_rate: HyperParameter,
    pub rho: HyperParameter,
    pub weight_decay: HyperParameter,
    pub epsilon: HyperParameter,
    pub maximize: bool,
}
impl Default for AdadeltaOptions {
    fn default() -> Self {
        Self {
            learning_rate: 1.0.into(),
            rho: 0.9.into(),
            weight_decay: 0.0.into(),
            epsilon: 1e-6.into(),
            maximize: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AdadeltaState {
    pub step: u64,
    pub square_avg: Tensor,
    pub acc_delta: Tensor,
}
impl AdadeltaState {
    pub fn new(p: &Tensor) -> Result<Self> {
        parameter(p)?;
        Ok(Self {
            step: 0,
            square_avg: p.zeros_like()?,
            acc_delta: p.zeros_like()?,
        })
    }
    pub fn detached(&self) -> Self {
        Self {
            step: self.step,
            square_avg: self.square_avg.detach(),
            acc_delta: self.acc_delta.detach(),
        }
    }
}

/// Pure Adadelta with differentiable accumulator and update averages.
pub fn adadelta(
    p: &Tensor,
    gradient: Option<&Tensor>,
    state: &AdadeltaState,
    options: &AdadeltaOptions,
) -> Result<(Tensor, AdadeltaState)> {
    parameter(p)?;
    matching(&state.square_avg, p, true)?;
    matching(&state.acc_delta, p, true)?;
    let dtype = p.dtype();
    let lr = options
        .learning_rate
        .tensor(dtype, Range::Nonnegative, "learning rate")?;
    let rho = options.rho.tensor(dtype, Range::Nonnegative, "rho")?;
    if rho.item()? > 1.0 {
        return Err(invalid("rho must lie in [0,1]"));
    }
    let decay = options
        .weight_decay
        .tensor(dtype, Range::Nonnegative, "weight decay")?;
    let eps = options
        .epsilon
        .tensor(dtype, Range::Nonnegative, "epsilon")?;
    let Some(raw) = gradient else {
        return Ok((p.clone(), state.clone()));
    };
    let step = next_step(state.step)?;
    let g = gradient_with_decay(p, raw, &decay, options.maximize)?;
    let incoming = one_minus(&rho)?;
    let square_avg = square_average(&state.square_avg, &g, &rho, &incoming)?;
    let delta = state
        .acc_delta
        .add(&eps)?
        .sqrt()?
        .div(&square_avg.add(&eps)?.sqrt()?)?
        .mul(&g)?;
    let acc_delta = square_average(&state.acc_delta, &delta, &rho, &incoming)?;
    Ok((
        p.sub(&lr.mul(&delta)?)?,
        AdadeltaState {
            step,
            square_avg,
            acc_delta,
        },
    ))
}

#[derive(Clone, Debug)]
pub struct RmspropOptions {
    pub learning_rate: HyperParameter,
    pub alpha: HyperParameter,
    pub epsilon: HyperParameter,
    pub weight_decay: HyperParameter,
    /// Set Some to track a momentum buffer and its coefficient's derivative.
    pub momentum: Option<HyperParameter>,
    pub centered: bool,
    pub maximize: bool,
}
impl Default for RmspropOptions {
    fn default() -> Self {
        Self {
            learning_rate: 0.01.into(),
            alpha: 0.99.into(),
            epsilon: 1e-8.into(),
            weight_decay: 0.0.into(),
            momentum: None,
            centered: false,
            maximize: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RmspropState {
    pub step: u64,
    pub square_avg: Tensor,
    pub grad_avg: Option<Tensor>,
    pub momentum_buffer: Option<Tensor>,
}
impl RmspropState {
    pub fn new(p: &Tensor, options: &RmspropOptions) -> Result<Self> {
        parameter(p)?;
        Ok(Self {
            step: 0,
            square_avg: p.zeros_like()?,
            grad_avg: options.centered.then(|| p.zeros_like()).transpose()?,
            momentum_buffer: options
                .momentum
                .as_ref()
                .map(|_| p.zeros_like())
                .transpose()?,
        })
    }
    pub fn detached(&self) -> Self {
        Self {
            step: self.step,
            square_avg: self.square_avg.detach(),
            grad_avg: self.grad_avg.as_ref().map(Tensor::detach),
            momentum_buffer: self.momentum_buffer.as_ref().map(Tensor::detach),
        }
    }
}

/// Pure RMSprop, optionally centered and with momentum. Epsilon is added after sqrt.
pub fn rmsprop(
    p: &Tensor,
    gradient: Option<&Tensor>,
    state: &RmspropState,
    options: &RmspropOptions,
) -> Result<(Tensor, RmspropState)> {
    parameter(p)?;
    matching(&state.square_avg, p, true)?;
    if state.grad_avg.is_some() != options.centered
        || state.momentum_buffer.is_some() != options.momentum.is_some()
    {
        return Err(invalid(
            "RMSprop state and centered/momentum options disagree",
        ));
    }
    for t in state.grad_avg.iter().chain(&state.momentum_buffer) {
        matching(t, p, false)?;
    }
    let dtype = p.dtype();
    let lr = options
        .learning_rate
        .tensor(dtype, Range::Nonnegative, "learning rate")?;
    let alpha = options.alpha.tensor(dtype, Range::Nonnegative, "alpha")?;
    let eps = options
        .epsilon
        .tensor(dtype, Range::Nonnegative, "epsilon")?;
    let decay = options
        .weight_decay
        .tensor(dtype, Range::Nonnegative, "weight decay")?;
    let momentum = options
        .momentum
        .as_ref()
        .map(|m| m.tensor(dtype, Range::Nonnegative, "momentum"))
        .transpose()?;
    let Some(raw) = gradient else {
        return Ok((p.clone(), state.clone()));
    };
    let step = next_step(state.step)?;
    let g = gradient_with_decay(p, raw, &decay, options.maximize)?;
    let incoming = one_minus(&alpha)?;
    let square_avg = square_average(&state.square_avg, &g, &alpha, &incoming)?;
    let grad_avg = state
        .grad_avg
        .as_ref()
        .map(|old| old.mul(&alpha)?.add(&g.mul(&incoming)?))
        .transpose()?;
    let variance = match &grad_avg {
        Some(mean) => square_avg.sub(&mean.square()?)?,
        None => square_avg.clone(),
    };
    let direction = g.div(&variance.sqrt()?.add(&eps)?)?;
    let momentum_buffer = state
        .momentum_buffer
        .as_ref()
        .zip(momentum)
        .map(|(old, m)| old.mul(&m)?.add(&direction))
        .transpose()?;
    let next = p.sub(&lr.mul(momentum_buffer.as_ref().unwrap_or(&direction))?)?;
    Ok((
        next,
        RmspropState {
            step,
            square_avg,
            grad_avg,
            momentum_buffer,
        },
    ))
}
