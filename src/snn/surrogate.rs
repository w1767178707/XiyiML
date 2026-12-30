use crate::{DType, Error, Result, Tensor, is_grad_enabled};
use std::f64::consts::{FRAC_PI_2, PI, TAU};
mod function;
pub use function::{SurrogateFunction, SurrogateFunctionBase};

/// Binary threshold in the forward pass, smooth derivative in the backward pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Surrogate {
    DeterministicPass,
    SuperSpike {
        alpha: f64,
    },
    Rect {
        alpha: f64,
    },
    Sigmoid {
        alpha: f64,
    },
    ATan {
        alpha: f64,
    },
    /// SpikeDHS normalized tanh derivative on the closed interval `[-0.5,0.5]`.
    DSpike {
        alpha: f64,
    },
    PiecewiseQuadratic {
        alpha: f64,
    },
    PiecewiseExp {
        alpha: f64,
    },
    SoftSign {
        alpha: f64,
    },
    NonzeroSignLogAbs {
        alpha: f64,
    },
    Erf {
        alpha: f64,
    },
    /// Legacy SpikingJelly 0.0.0.0.14 gradient (1 / width inside the window).
    /// For a slope consistent with the continuous primitive use
    /// [Self::NormalizedPiecewiseLeakyRelu].
    PiecewiseLeakyRelu {
        width: f64,
        leak: f64,
    },
    /// SpikingJelly 2.1 gradient (0.5 / width for |x| < width, leak elsewhere).
    NormalizedPiecewiseLeakyRelu {
        width: f64,
        leak: f64,
    },
    /// Odd harmonics 1, 3, ..., 2 * terms - 1.
    SquarewaveFourier {
        terms: usize,
        period: f64,
    },
    S2nn {
        alpha: f64,
        beta: f64,
    },
    QPseudoSpike {
        alpha: f64,
    },
    LeakyKRelu {
        leak: f64,
        k: f64,
    },
    FakeNumericalGradient {
        alpha: f64,
    },
    LogTailedRelu {
        alpha: f64,
    },
}

impl Surrogate {
    /// Convert the exclusive upper bound in SpikingJelly's
    /// `SquarewaveFourierSeries(n, T_period)` to an actual harmonic count.
    pub fn squarewave_fourier_series(n: usize, period: f64) -> Result<Self> {
        let rule = Self::SquarewaveFourier {
            terms: n.saturating_sub(1),
            period,
        };
        rule.validate()?;
        Ok(rule)
    }

    pub(super) fn validate(self) -> Result<()> {
        let positive = |a: f64| a > 0. && a.is_finite();
        let valid = match self {
            Self::DeterministicPass => true,
            Self::SuperSpike { alpha } | Self::Rect { alpha } => positive(alpha),
            Self::Sigmoid { alpha }
            | Self::DSpike { alpha }
            | Self::ATan { alpha }
            | Self::PiecewiseQuadratic { alpha }
            | Self::PiecewiseExp { alpha }
            | Self::SoftSign { alpha }
            | Self::NonzeroSignLogAbs { alpha }
            | Self::Erf { alpha }
            | Self::FakeNumericalGradient { alpha } => positive(alpha),
            Self::LogTailedRelu { alpha } => alpha.is_finite() && alpha >= 0.,
            Self::PiecewiseLeakyRelu { width, leak }
            | Self::NormalizedPiecewiseLeakyRelu { width, leak } => {
                positive(width) && leak.is_finite()
            }
            Self::LeakyKRelu { leak, k } => k.is_finite() && leak.is_finite(),
            Self::S2nn { alpha, beta } => positive(alpha) && positive(beta),
            Self::QPseudoSpike { alpha } => alpha > 1. && alpha.is_finite(),
            Self::SquarewaveFourier { terms, period } => {
                terms > 0 && positive(period) && (TAU / period).is_finite()
            }
        };
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "invalid surrogate parameters".into(),
            ))
        }
    }

    #[inline]
    pub(super) fn slope(self, value: f64) -> f64 {
        match self {
            Self::DeterministicPass => 1.,
            Self::SuperSpike { alpha } => alpha / (1. + value.abs()).powi(2),
            Self::Rect { alpha } => {
                if value.abs() < 0.5 / alpha {
                    alpha
                } else {
                    0.
                }
            }
            Self::Sigmoid { alpha } => {
                let s = 1. / (1. + (-alpha * value).exp());
                alpha * s * (1. - s)
            }
            Self::ATan { alpha } => {
                let a = value * alpha * FRAC_PI_2;
                (alpha * 0.5) / (1. + a * a)
            }
            Self::DSpike { alpha } => {
                if value.abs() > 0.5 {
                    0.
                } else if alpha < 1e-8 {
                    1.
                } else {
                    (alpha * 0.5) / (alpha * 0.5).tanh() / (alpha * value).cosh().powi(2)
                }
            }
            Self::PiecewiseQuadratic { alpha } => alpha * (1. - alpha * value.abs()).max(0.),
            Self::PiecewiseExp { alpha } => 0.5 * alpha * (-alpha * value.abs()).exp(),
            Self::SoftSign { alpha } => 0.5 * alpha / (1. + alpha * value.abs()).powi(2),
            Self::NonzeroSignLogAbs { alpha } => alpha / (1. + alpha * value.abs()),
            Self::Erf { alpha } => alpha / PI.sqrt() * (-(alpha * value).powi(2)).exp(),
            Self::PiecewiseLeakyRelu { width, leak }
            | Self::NormalizedPiecewiseLeakyRelu { width, leak } => {
                if value.abs() < width {
                    if matches!(self, Self::NormalizedPiecewiseLeakyRelu { .. }) {
                        0.5 / width
                    } else {
                        width.recip()
                    }
                } else {
                    leak
                }
            }
            Self::LeakyKRelu { leak, k } => {
                if value >= 0. {
                    k
                } else {
                    leak
                }
            }
            Self::S2nn { alpha, beta } => {
                if value < 0. {
                    Self::Sigmoid { alpha }.slope(value)
                } else {
                    beta / (1. + value)
                }
            }
            Self::QPseudoSpike { alpha } => (1. + 2. * value.abs() / (alpha - 1.)).powf(-alpha),
            Self::FakeNumericalGradient { alpha } => value.abs().recip().min(alpha),
            Self::LogTailedRelu { alpha } => {
                if value <= 0. {
                    alpha
                } else if value > 1. {
                    value.recip()
                } else {
                    1.
                }
            }
            Self::SquarewaveFourier { terms, period } => {
                (0..terms)
                    .map(|k| ((2. * k as f64 + 1.) * (TAU / period) * value).cos())
                    .sum::<f64>()
                    * (4. / period)
            }
        }
    }

    /// Tensor comparisons to scalar bounds round the bounds to the input
    /// dtype. In particular a stored 0.7f32 is slightly less than 0.7f64.
    #[inline]
    pub(super) fn slope_for(self, value: f64, dtype: DType) -> f64 {
        let scalar = |v| super::storage_scalar(v, dtype);
        match self {
            Self::Rect { alpha } => {
                if value.abs() < scalar(0.5 / alpha) {
                    alpha
                } else {
                    0.
                }
            }
            Self::NormalizedPiecewiseLeakyRelu { width, leak } => {
                if value.abs() < scalar(width) {
                    0.5 / width
                } else {
                    leak
                }
            }
            _ => self.slope(value),
        }
    }

    fn select(x: &Tensor, f: impl Fn(f64) -> bool, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let mask = Tensor::from_bool(x.data().into_iter().map(f).collect(), x.shape())?;
        Tensor::where_cond(&mask, a, b)
    }

    /// The derivative used by the hard spike, as a differentiable tensor.
    pub fn derivative(self, x: &Tensor) -> Result<Tensor> {
        self.validate()?;
        if !x.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "surrogate requires floating input".into(),
            ));
        }
        let scaled_abs = |a| x.abs()?.scale(a)?.add_scalar(1.);
        match self {
            Self::SuperSpike { alpha } => scaled_abs(1.)?.square()?.reciprocal()?.scale(alpha),
            Self::DSpike { alpha } => {
                let scale = if alpha < 1e-8 {
                    1.
                } else {
                    (alpha * 0.5) / (alpha * 0.5).tanh()
                };
                let derivative = x
                    .clamp(-0.5, 0.5)?
                    .scale(alpha)?
                    .cosh()?
                    .square()?
                    .reciprocal()?
                    .scale(scale)?;
                Self::select(x, |v| v.abs() <= 0.5, &derivative, &x.scale(0.)?)
            }
            Self::Sigmoid { alpha } => {
                let s = x.scale(alpha)?.sigmoid()?;
                s.mul(&s.neg()?.add_scalar(1.)?)?.scale(alpha)
            }
            Self::ATan { alpha } => x
                .scale(alpha)?
                .scale(FRAC_PI_2)?
                .square()?
                .add_scalar(1.)?
                .reciprocal()?
                .scale(0.5 * alpha),
            Self::PiecewiseQuadratic { alpha } => x
                .abs()?
                .scale(-alpha)?
                .add_scalar(1.)?
                .clamp(0., 1.)?
                .scale(alpha),
            Self::PiecewiseExp { alpha } => x.abs()?.scale(-alpha)?.exp()?.scale(alpha * 0.5),
            Self::SoftSign { alpha } => scaled_abs(alpha)?
                .square()?
                .reciprocal()?
                .scale(alpha * 0.5),
            Self::NonzeroSignLogAbs { alpha } => scaled_abs(alpha)?.reciprocal()?.scale(alpha),
            Self::Erf { alpha } => x
                .scale(alpha)?
                .square()?
                .neg()?
                .exp()?
                .scale(alpha / PI.sqrt()),
            Self::Rect { .. }
            | Self::DeterministicPass
            | Self::PiecewiseLeakyRelu { .. }
            | Self::NormalizedPiecewiseLeakyRelu { .. }
            | Self::LeakyKRelu { .. } => {
                let dtype = x.dtype();
                let values = x
                    .data()
                    .into_iter()
                    .map(|v| self.slope_for(v, dtype))
                    .collect();
                x.scale(0.)?
                    .add(&Tensor::new_with_dtype(values, x.shape(), x.dtype())?)
            }
            Self::S2nn { alpha, beta } => Self::select(
                x,
                |v| v < 0.,
                &Self::Sigmoid { alpha }.derivative(x)?,
                &x.clamp(0., f64::INFINITY)?
                    .add_scalar(1.)?
                    .reciprocal()?
                    .scale(beta)?,
            ),
            Self::QPseudoSpike { alpha } => scaled_abs(2. / (alpha - 1.))?.powf(-alpha),
            Self::FakeNumericalGradient { alpha } => {
                x.abs()?.clamp(alpha.recip(), f64::INFINITY)?.reciprocal()
            }
            Self::LogTailedRelu { alpha } => {
                let one = x.scale(0.)?.add_scalar(1.)?;
                let flat = Self::select(x, |v| v <= 0., &one.scale(alpha)?, &one)?;
                Self::select(
                    x,
                    |v| v > 1.,
                    &x.clamp(1., f64::INFINITY)?.reciprocal()?,
                    &flat,
                )
            }
            Self::SquarewaveFourier { terms, period } => {
                let mut v = x.scale(TAU / period)?.cos()?;
                for k in 1..terms {
                    v = v.add(&x.scale((2. * k as f64 + 1.) * (TAU / period))?.cos()?)?;
                }
                v.scale(4. / period)
            }
        }
    }

    /// A continuous response for non-spiking pretraining.
    pub fn primitive(self, x: &Tensor) -> Result<Tensor> {
        self.validate()?;
        if !x.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "surrogate requires floating input".into(),
            ));
        }
        let sign = || {
            Tensor::new_with_dtype(
                x.data()
                    .into_iter()
                    .map(|v| if v < 0. { -1. } else { 1. })
                    .collect(),
                x.shape(),
                x.dtype(),
            )
        };
        match self {
            Self::DeterministicPass => Ok(x.clone()),
            Self::SuperSpike { alpha } => x
                .div(&x.abs()?.add_scalar(1.)?)?
                .scale(alpha)?
                .add_scalar(0.5),
            Self::Rect { alpha } => {
                let y = x.scale(alpha)?.add_scalar(0.5)?.clamp(0., 1.)?;
                if !y.requires_grad() {
                    return Ok(y);
                }
                // SJ's continuous Rect uses the same open backward window as
                // its binary spike. Tensor::clamp alone includes both endpoints.
                let bound = super::storage_scalar(0.5 / alpha, x.dtype());
                Self::select(x, |v| v.abs() < bound, &y, &y.detach())
            }
            Self::Sigmoid { alpha } => x.scale(alpha)?.sigmoid(),
            Self::DSpike { alpha } => {
                let u = x.clamp(-0.5, 0.5)?;
                if alpha < 1e-8 {
                    u.add_scalar(0.5)
                } else {
                    u.scale(alpha)?
                        .tanh()?
                        .scale(0.5 / (alpha * 0.5).tanh())?
                        .add_scalar(0.5)
                }
            }
            Self::ATan { alpha } => x
                .scale(FRAC_PI_2 * alpha)?
                .atan()?
                .scale(1. / PI)?
                .add_scalar(0.5),
            Self::PiecewiseQuadratic { alpha } => {
                let u = x.scale(alpha)?.clamp(-1., 1.)?;
                u.sub(&u.square()?.mul(&x.sign()?)?.scale(0.5)?)?
                    .add_scalar(0.5)
            }
            Self::SoftSign { alpha } => {
                let u = x.scale(alpha)?;
                u.div(&u.abs()?.add_scalar(1.)?)?
                    .scale(0.5)?
                    .add_scalar(0.5)
            }
            Self::PiecewiseExp { alpha }
            | Self::QPseudoSpike { alpha }
            | Self::NonzeroSignLogAbs { alpha } => {
                let sign = sign()?;
                let u = x.mul(&sign)?;
                let y = match self {
                    Self::NonzeroSignLogAbs { .. } => return u.scale(alpha)?.log1p()?.mul(&sign),
                    Self::QPseudoSpike { .. } => u
                        .scale(2. / (alpha - 1.))?
                        .add_scalar(1.)?
                        .powf(1. - alpha)?,
                    _ => u.scale(-alpha)?.exp()?,
                };
                sign.mul(&y.neg()?.add_scalar(1.)?)?
                    .scale(0.5)?
                    .add_scalar(0.5)
            }
            Self::Erf { alpha } => xiyiml_cpu_ann::special::erfc(&x.scale(-alpha)?)?.scale(0.5),
            Self::PiecewiseLeakyRelu { width, leak }
            | Self::NormalizedPiecewiseLeakyRelu { width, leak } => {
                let u = x.clamp(-width, width)?;
                u.scale(0.5 / width)?
                    .add_scalar(0.5)?
                    .add(&x.sub(&u)?.scale(leak)?)
            }
            Self::LeakyKRelu { leak, k } => {
                Self::select(x, |v| v < 0., &x.scale(leak)?, &x.scale(k)?)
            }
            Self::S2nn { alpha, beta } => Self::select(
                x,
                |v| v < 0.,
                &x.scale(alpha)?.sigmoid()?,
                &x.clamp(0., f64::INFINITY)?
                    // SJ 2.1 adds epsilon only to the continuous logarithmic branch.
                    .add_scalar(1.)?
                    .add_scalar(1e-5)?
                    .log()?
                    .scale(beta)?
                    .add_scalar(0.5)?,
            ),
            Self::LogTailedRelu { alpha } => {
                let u = x.clamp(1., f64::INFINITY)?;
                Self::select(
                    x,
                    |v| v > 1.,
                    &u.log()?.add_scalar(1.)?,
                    &x.leaky_relu(alpha)?,
                )
            }
            Self::FakeNumericalGradient { alpha } => {
                let u = x.clamp(-alpha.recip(), alpha.recip())?.scale(alpha)?;
                u.add(
                    &x.abs()?
                        .scale(alpha)?
                        .clamp(1., f64::INFINITY)?
                        .log()?
                        .mul(&sign()?)?,
                )
            }
            Self::SquarewaveFourier { terms, period } => {
                let mut v = x.scale(TAU / period)?.sin()?;
                for k in 1..terms {
                    let c = 2. * k as f64 + 1.;
                    v = v.add(&x.scale(c * (TAU / period))?.sin()?.scale(1. / c)?)?;
                }
                v.scale(2. / PI)?.add_scalar(0.5)
            }
        }
    }

    /// Return one for inputs greater than or equal to zero. The result preserves dtype.
    pub fn spike<T: super::flex::FlexTensor>(&self, input: &T) -> Result<T> {
        input.apply_spike(*self)
    }

    pub(super) fn spike_tensor(&self, input: &Tensor) -> Result<Tensor> {
        self.validate()?;
        if !input.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "spike input must be floating point".into(),
            ));
        }
        let values = input.data();
        let output = values.iter().map(|&x| f64::from(x >= 0.)).collect();
        if !is_grad_enabled() || !input.requires_grad() {
            return Tensor::new_with_dtype(output, input.shape(), input.dtype());
        }
        let surrogate = *self;
        let dtype = input.dtype();
        let x = input.clone();
        Tensor::operation_with_graph(
            output,
            input.shape(),
            vec![input.clone()],
            move |g| {
                Ok(vec![
                    g.iter()
                        .zip(&values)
                        .map(|(&g, &v)| g * surrogate.slope_for(v, dtype))
                        .collect(),
                ])
            },
            move |g| {
                let slope = surrogate.derivative(&x)?;
                Ok(vec![g.mul(&slope)?])
            },
        )
    }
}

#[derive(Debug, Clone)]
pub struct SurrogateCheck {
    pub auto: Tensor,
    pub manual: Tensor,
    pub max_abs: f64,
    pub at: f64,
}

/// Compare the primitive's derivative to a spike operator's custom backward on [-2, 2).
pub fn check_manual_grad(
    primitive: impl FnOnce(&Tensor) -> Result<Tensor>,
    spike: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<SurrogateCheck> {
    crate::enable_grad(|| {
        let x = Tensor::parameter((0..1024).map(|i| i as f64 / 256. - 2.).collect(), [1024])?;
        let grad = |out: Tensor| -> Result<Tensor> {
            if out.shape() != x.shape() {
                return Err(Error::InvalidShape("surrogate must preserve shape".into()));
            }
            Ok(out
                .sum()?
                .gradients(std::slice::from_ref(&x), None, false)?
                .remove(0))
        };
        let auto = grad(primitive(&x)?)?;
        let manual = grad(spike(&x)?)?;
        let mut max_abs = 0.;
        let mut at = -2.;
        for (i, (a, b)) in auto.data().into_iter().zip(manual.data()).enumerate() {
            let delta = (a - b).abs();
            if !delta.is_finite() {
                return Err(Error::InvalidArgument(
                    "nonfinite surrogate gradient".into(),
                ));
            }
            if delta > max_abs {
                max_abs = delta;
                at = i as f64 / 256. - 2.;
            }
        }
        Ok(SurrogateCheck {
            auto,
            manual,
            max_abs,
            at,
        })
    })
}
