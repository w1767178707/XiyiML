//! Pure, graph-preserving optimizer updates for unrolled learning and hypergradients.
//!
//! Inputs are never assigned, detached or implicitly rebound. These functions do
//! not implement the in-place Optimizer trait or silently serialize a graph into
//! its value-only state format. F32/F64 parameters, gradients and moment tensors
//! must have matching dtype/shape. Scalar hyperparameters use the parameter dtype.
//! Outputs may be nonfinite at IEEE singularities; notably Adam's sqrt at a zero
//! second moment has a singular derivative even when epsilon makes forward finite.
use crate::{DType, Error, Result, Tensor};
mod adaptive;
pub use adaptive::{
    AdadeltaOptions, AdadeltaState, AdagradOptions, AdagradState, RmspropOptions, RmspropState,
    adadelta, adagrad, rmsprop,
};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// A constant or a differentiable rank-zero tensor. Tensor values must match the
/// parameter dtype. Value constants are rounded to that dtype before arithmetic.
#[derive(Clone, Debug)]
pub enum HyperParameter {
    Value(f64),
    Tensor(Tensor),
}
impl From<f64> for HyperParameter {
    fn from(value: f64) -> Self {
        Self::Value(value)
    }
}
impl From<Tensor> for HyperParameter {
    fn from(value: Tensor) -> Self {
        Self::Tensor(value)
    }
}
impl HyperParameter {
    fn tensor(&self, dtype: DType, range: Range, name: &str) -> Result<Tensor> {
        let value = match self {
            Self::Value(value) => Tensor::full(&[], *value, dtype)?,
            Self::Tensor(value) => {
                if !value.shape().is_empty() || value.dtype() != dtype {
                    return Err(invalid(&format!(
                        "{name} tensor must be scalar and match the parameter dtype"
                    )));
                }
                value.clone()
            }
        };
        let number = value.item()?;
        if !number.is_finite() || number < 0.0 || matches!(range, Range::Unit) && number >= 1.0 {
            return Err(invalid(&format!(
                "{name} must be finite and {} after dtype rounding",
                if matches!(range, Range::Unit) {
                    "in [0,1)"
                } else {
                    "nonnegative"
                }
            )));
        }
        Ok(value)
    }
}
#[derive(Clone, Copy)]
enum Range {
    Nonnegative,
    Unit,
}
fn parameter(value: &Tensor) -> Result<()> {
    if !matches!(value.dtype(), DType::F32 | DType::F64) || !value.all_finite() {
        return Err(invalid(
            "functional optimizers require finite F32/F64 parameters",
        ));
    }
    Ok(())
}
fn matching(value: &Tensor, parameter: &Tensor, nonnegative: bool) -> Result<()> {
    if value.shape() != parameter.shape()
        || value.dtype() != parameter.dtype()
        || value
            .data()
            .iter()
            .any(|v| !v.is_finite() || nonnegative && *v < 0.0)
    {
        return Err(invalid(
            "gradient/moment must match the parameter shape/dtype and be finite; second moments must be nonnegative",
        ));
    }
    Ok(())
}
fn one_minus(value: &Tensor) -> Result<Tensor> {
    value.neg()?.add_scalar(1.0)
}

#[derive(Clone, Debug)]
pub struct SgdMomentum {
    pub momentum: HyperParameter,
    pub dampening: HyperParameter,
    pub nesterov: bool,
}
impl Default for SgdMomentum {
    fn default() -> Self {
        Self {
            momentum: 0.9.into(),
            dampening: 0.0.into(),
            nesterov: false,
        }
    }
}
#[derive(Clone, Debug)]
pub struct SgdOptions {
    pub learning_rate: HyperParameter,
    pub weight_decay: HyperParameter,
    /// Explicitly choose the momentum branch. Some(coefficient=0) retains its
    /// state and coefficient derivative; None performs ordinary SGD.
    pub momentum: Option<SgdMomentum>,
    pub maximize: bool,
}
impl Default for SgdOptions {
    fn default() -> Self {
        Self {
            learning_rate: 0.001.into(),
            weight_decay: 0.0.into(),
            momentum: None,
            maximize: false,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct SgdState {
    /// Number of calls with a gradient, not the number of function invocations.
    pub step: u64,
    pub momentum_buffer: Option<Tensor>,
}
impl SgdState {
    /// Explicitly truncate history. Detached handles share their original storage.
    pub fn detached(&self) -> Self {
        Self {
            step: self.step,
            momentum_buffer: self.momentum_buffer.as_ref().map(Tensor::detach),
        }
    }
}

/// One pure SGD update. The first momentum buffer equals the effective gradient
/// without dampening, as in native SGD. Its graph is deliberately retained here;
/// native SGD detaches this first buffer even in its differentiable path.
pub fn sgd(
    parameter_value: &Tensor,
    gradient: Option<&Tensor>,
    state: &SgdState,
    options: &SgdOptions,
) -> Result<(Tensor, SgdState)> {
    parameter(parameter_value)?;
    if let Some(buffer) = &state.momentum_buffer {
        matching(buffer, parameter_value, false)?;
    }
    let dtype = parameter_value.dtype();
    let lr = options
        .learning_rate
        .tensor(dtype, Range::Nonnegative, "learning rate")?;
    let decay = options
        .weight_decay
        .tensor(dtype, Range::Nonnegative, "weight decay")?;
    let momentum = options
        .momentum
        .as_ref()
        .map(|m| -> Result<_> {
            let coefficient = m.momentum.tensor(dtype, Range::Nonnegative, "momentum")?;
            let dampening = m.dampening.tensor(dtype, Range::Nonnegative, "dampening")?;
            if m.nesterov && (coefficient.item()? <= 0.0 || dampening.item()? != 0.0) {
                return Err(invalid(
                    "Nesterov requires positive momentum and zero dampening",
                ));
            }
            Ok((coefficient, dampening, m.nesterov))
        })
        .transpose()?;
    let Some(gradient) = gradient else {
        return Ok((parameter_value.clone(), state.clone()));
    };
    matching(gradient, parameter_value, false)?;
    let step = state
        .step
        .checked_add(1)
        .ok_or_else(|| invalid("SGD step overflow"))?;
    let gradient = if options.maximize {
        gradient.neg()?
    } else {
        gradient.clone()
    };
    let mut direction = gradient.add(&parameter_value.mul(&decay)?)?;
    let mut buffer = state.momentum_buffer.clone();
    if let Some((coefficient, dampening, nesterov)) = momentum {
        let next = if let Some(previous) = &state.momentum_buffer {
            previous
                .mul(&coefficient)?
                .add(&direction.mul(&one_minus(&dampening)?)?)?
        } else {
            direction.clone()
        };
        direction = if nesterov {
            direction.add(&next.mul(&coefficient)?)?
        } else {
            next.clone()
        };
        buffer = Some(next);
    }
    Ok((
        parameter_value.sub(&direction.mul(&lr)?)?,
        SgdState {
            step,
            momentum_buffer: buffer,
        },
    ))
}

#[derive(Clone, Debug)]
pub struct AdamOptions {
    pub learning_rate: HyperParameter,
    pub beta1: HyperParameter,
    pub beta2: HyperParameter,
    pub epsilon: HyperParameter,
    pub weight_decay: HyperParameter,
    pub amsgrad: bool,
    pub maximize: bool,
}
impl Default for AdamOptions {
    fn default() -> Self {
        Self {
            learning_rate: 0.001.into(),
            beta1: 0.9.into(),
            beta2: 0.999.into(),
            epsilon: 1e-8.into(),
            weight_decay: 0.0.into(),
            amsgrad: false,
            maximize: false,
        }
    }
}
impl AdamOptions {
    /// Native AdamW's usual decay is 0.01; ordinary Default uses Adam's zero decay.
    pub fn adamw() -> Self {
        Self {
            weight_decay: 0.01.into(),
            ..Self::default()
        }
    }
}
#[derive(Clone, Debug)]
pub struct AdamState {
    pub step: u64,
    pub first_moment: Tensor,
    pub second_moment: Tensor,
    pub max_second_moment: Option<Tensor>,
}
impl AdamState {
    pub fn new(parameter_value: &Tensor, amsgrad: bool) -> Result<Self> {
        parameter(parameter_value)?;
        Ok(Self {
            step: 0,
            first_moment: parameter_value.zeros_like()?,
            second_moment: parameter_value.zeros_like()?,
            max_second_moment: amsgrad.then(|| parameter_value.zeros_like()).transpose()?,
        })
    }
    /// Explicitly truncate history. Detached handles share their original storage.
    pub fn detached(&self) -> Self {
        Self {
            step: self.step,
            first_moment: self.first_moment.detach(),
            second_moment: self.second_moment.detach(),
            max_second_moment: self.max_second_moment.as_ref().map(Tensor::detach),
        }
    }
    fn validate(&self, parameter_value: &Tensor, amsgrad: bool) -> Result<()> {
        matching(&self.first_moment, parameter_value, false)?;
        matching(&self.second_moment, parameter_value, true)?;
        if self.max_second_moment.is_some() != amsgrad {
            return Err(invalid("Adam state AMSGrad layout differs from options"));
        }
        if let Some(value) = &self.max_second_moment {
            matching(value, parameter_value, true)?;
        }
        if self.step > 1u64 << 53 {
            return Err(invalid("Adam step exceeds exact F64 integer range"));
        }
        Ok(())
    }
}
fn maximum(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    // Both moments are nonnegative: this midpoint is stable even when a+b would
    // overflow, and gives native maximum's half/half subgradient at equal values.
    let midpoint = a.add(&b.sub(a)?.scale(0.5)?)?;
    Tensor::where_cond(
        &a.eq_tensor(b)?,
        &midpoint,
        &Tensor::where_cond(&a.gt(b)?, a, b)?,
    )
}

/// Pure Adam with coupled L2 decay. See [`adamw`] for decoupled decay.
pub fn adam(
    parameter_value: &Tensor,
    gradient: Option<&Tensor>,
    state: &AdamState,
    options: &AdamOptions,
) -> Result<(Tensor, AdamState)> {
    adam_impl(parameter_value, gradient, state, options, false)
}
/// Pure AdamW. A missing gradient skips decay and the local step/state update.
pub fn adamw(
    parameter_value: &Tensor,
    gradient: Option<&Tensor>,
    state: &AdamState,
    options: &AdamOptions,
) -> Result<(Tensor, AdamState)> {
    adam_impl(parameter_value, gradient, state, options, true)
}
fn adam_impl(
    parameter_value: &Tensor,
    gradient: Option<&Tensor>,
    state: &AdamState,
    options: &AdamOptions,
    decoupled: bool,
) -> Result<(Tensor, AdamState)> {
    parameter(parameter_value)?;
    state.validate(parameter_value, options.amsgrad)?;
    let dtype = parameter_value.dtype();
    let lr = options
        .learning_rate
        .tensor(dtype, Range::Nonnegative, "learning rate")?;
    let beta1 = options.beta1.tensor(dtype, Range::Unit, "beta1")?;
    let beta2 = options.beta2.tensor(dtype, Range::Unit, "beta2")?;
    let epsilon = options
        .epsilon
        .tensor(dtype, Range::Nonnegative, "epsilon")?;
    let decay = options
        .weight_decay
        .tensor(dtype, Range::Nonnegative, "weight decay")?;
    let Some(gradient) = gradient else {
        return Ok((parameter_value.clone(), state.clone()));
    };
    matching(gradient, parameter_value, false)?;
    let step = state
        .step
        .checked_add(1)
        .filter(|&s| s <= 1u64 << 53)
        .ok_or_else(|| invalid("Adam step exceeds exact F64 integer range"))?;
    let gradient = if options.maximize {
        gradient.neg()?
    } else {
        gradient.clone()
    };
    let gradient = if decoupled {
        gradient
    } else {
        gradient.add(&parameter_value.mul(&decay)?)?
    };
    let first = state
        .first_moment
        .mul(&beta1)?
        .add(&gradient.mul(&one_minus(&beta1)?)?)?;
    let second = state
        .second_moment
        .mul(&beta2)?
        .add(&gradient.square()?.mul(&one_minus(&beta2)?)?)?;
    let maximum = state
        .max_second_moment
        .as_ref()
        .map(|m| maximum(m, &second))
        .transpose()?;
    let variance = maximum.as_ref().unwrap_or(&second);
    let correction1 = one_minus(&beta1.powf(step as f64)?)?;
    let correction2 = one_minus(&beta2.powf(step as f64)?)?;
    let denominator = variance.sqrt()?.div(&correction2.sqrt()?)?.add(&epsilon)?;
    let base = if decoupled {
        parameter_value.mul(&one_minus(&lr.mul(&decay)?)?)?
    } else {
        parameter_value.clone()
    };
    let output = base.sub(&first.div(&denominator)?.mul(&lr.div(&correction1)?)?)?;
    Ok((
        output,
        AdamState {
            step,
            first_moment: first,
            second_moment: second,
            max_second_moment: maximum,
        },
    ))
}
