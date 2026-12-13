use super::{Dynamics, Neuron, NeuronConfig, Reset, charge::Factor, storage_scalar, validate_tau};
use crate::{DType, Error, Result, Tensor};

/// Quadratic integrate-and-fire dynamics. The initial voltage is set by `neuron.reset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QifConfig {
    pub tau: f64,
    pub v_rest: f64,
    pub v_c: f64,
    pub a0: f64,
    pub neuron: NeuronConfig,
}

impl Default for QifConfig {
    fn default() -> Self {
        Self {
            tau: 2.,
            v_rest: 0.,
            v_c: 0.8,
            a0: 1.,
            neuron: nonlinear_default(),
        }
    }
}

/// Exponential integrate-and-fire dynamics with rheobase voltage `theta_rh`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EifConfig {
    pub tau: f64,
    pub v_rest: f64,
    pub theta_rh: f64,
    pub delta_t: f64,
    pub neuron: NeuronConfig,
}

impl Default for EifConfig {
    fn default() -> Self {
        Self {
            tau: 2.,
            v_rest: 0.,
            theta_rh: 0.8,
            delta_t: 1.,
            neuron: nonlinear_default(),
        }
    }
}

fn nonlinear_default() -> NeuronConfig {
    NeuronConfig {
        reset: Reset::Hard(-0.1),
        ..Default::default()
    }
}

fn validate(tau: f64, rest: f64, critical: f64, scale: f64, n: NeuronConfig) -> Result<()> {
    validate_tau(tau)?;
    if !rest.is_finite() || !critical.is_finite() || !scale.is_finite() || scale <= 0. {
        return Err(Error::InvalidArgument(
            "QIF/EIF voltages must be finite and the slope parameter positive and finite".into(),
        ));
    }
    if let Reset::Hard(reset) = n.reset
        && (reset >= n.threshold || reset > rest)
    {
        return Err(Error::InvalidArgument(
            "QIF/EIF hard reset must lie below threshold and at or below the resting voltage"
                .into(),
        ));
    }
    Ok(())
}

impl Neuron {
    /// Charge using the quadratic interaction between resting and critical voltages.
    pub fn qif(config: QifConfig) -> Result<Self> {
        let QifConfig {
            tau,
            v_rest,
            v_c,
            a0,
            neuron,
        } = config;
        validate(tau, v_rest, v_c, a0, neuron)?;
        Self::new(
            neuron,
            Dynamics::Quadratic {
                tau,
                v_rest,
                v_c,
                a0,
            },
        )
    }

    /// Charge using an exponential current above the rheobase voltage.
    pub fn eif(config: EifConfig) -> Result<Self> {
        let EifConfig {
            tau,
            v_rest,
            theta_rh,
            delta_t,
            neuron,
        } = config;
        validate(tau, v_rest, theta_rh, delta_t, neuron)?;
        Self::new(
            neuron,
            Dynamics::Exponential {
                tau,
                v_rest,
                theta_rh,
                delta_t,
            },
        )
    }
}

pub(super) enum Nonlinear<F> {
    Quadratic {
        tau: F,
        rest: f64,
        critical: f64,
        a0: F,
    },
    Exponential {
        tau: F,
        rest: f64,
        rheobase: f64,
        divide_delta: F,
        multiply_delta: F,
    },
}

fn coefficient(value: f64, dtype: DType) -> Result<Tensor> {
    let op_dtype = if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let scalar = storage_scalar(value, op_dtype);
    if !scalar.is_finite() || scalar == 0. {
        return Err(Error::InvalidArgument("QIF/EIF time and slope parameters must remain positive finite values in the computation dtype".into()));
    }
    Tensor::full(&[], scalar, op_dtype)
}

fn voltage(value: f64, dtype: DType) -> Result<f64> {
    let v = storage_scalar(value, dtype);
    if !v.is_finite() {
        return Err(Error::InvalidArgument(
            "QIF/EIF voltage parameter cannot be represented in the activation dtype".into(),
        ));
    }
    Ok(v)
}

impl Nonlinear<Factor> {
    pub(super) fn quadratic(
        tau: f64,
        rest: f64,
        critical: f64,
        a0: f64,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self::Quadratic {
            tau: Factor::Divide(coefficient(tau, dtype)?),
            rest: voltage(rest, dtype)?,
            critical: voltage(critical, dtype)?,
            a0: Factor::Multiply(coefficient(a0, dtype)?),
        })
    }

    pub(super) fn exponential(
        tau: f64,
        rest: f64,
        rheobase: f64,
        delta: f64,
        dtype: DType,
    ) -> Result<Self> {
        let delta = coefficient(delta, dtype)?;
        Ok(Self::Exponential {
            tau: Factor::Divide(coefficient(tau, dtype)?),
            rest: voltage(rest, dtype)?,
            rheobase: voltage(rheobase, dtype)?,
            divide_delta: Factor::Divide(delta.clone()),
            multiply_delta: Factor::Multiply(delta),
        })
    }

    pub(super) fn apply(&self, x: &Tensor, v: &Tensor) -> Result<Tensor> {
        match self {
            Self::Quadratic {
                tau,
                rest,
                critical,
                a0,
            } => {
                let drift = a0
                    .apply(&v.add_scalar(-rest)?)?
                    .mul(&v.add_scalar(-critical)?)?;
                v.add(&tau.apply(&x.add(&drift)?)?)
            }
            Self::Exponential {
                tau,
                rest,
                rheobase,
                divide_delta,
                multiply_delta,
            } => {
                let exponent = divide_delta.apply(&v.add_scalar(-rheobase)?)?;
                let current = multiply_delta.apply(&exponent.exp()?)?;
                let drive = x.add_scalar(*rest)?.sub(v)?.add(&current)?;
                v.add(&tau.apply(&drive)?)
            }
        }
    }

    pub(super) fn values(&self) -> Result<Nonlinear<Factor<f64>>> {
        Ok(match self {
            Self::Quadratic {
                tau,
                rest,
                critical,
                a0,
            } => Nonlinear::Quadratic {
                tau: tau.value()?,
                rest: *rest,
                critical: *critical,
                a0: a0.value()?,
            },
            Self::Exponential {
                tau,
                rest,
                rheobase,
                divide_delta,
                multiply_delta,
            } => Nonlinear::Exponential {
                tau: tau.value()?,
                rest: *rest,
                rheobase: *rheobase,
                divide_delta: divide_delta.value()?,
                multiply_delta: multiply_delta.value()?,
            },
        })
    }
}
