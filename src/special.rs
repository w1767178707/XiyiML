//! Real floating special functions and analytic differentiable VJPs.
//!
//! Inputs are real floating tensors (binary functions broadcast and promote).
//! Half storage rounds the reference intermediates; there are no native half kernels.
//! Domain errors follow IEEE NaN/Inf conventions rather than returning an error.
//! Gamma functions use Lanczos/recurrence and Euler--Maclaurin reference kernels;
//! inverse Gaussian tails use a rational initial approximation and Halley steps.
use crate::{Error, Result, Tensor};
use std::f64::consts::{PI, SQRT_2};
mod orthogonal;
pub use orthogonal::{
    chebyshev_polynomial_t, chebyshev_polynomial_u, chebyshev_polynomial_v, chebyshev_polynomial_w,
    hermite_polynomial_h, hermite_polynomial_he, i0, i0e, i1, i1e, laguerre_polynomial_l,
    legendre_polynomial_p,
};

fn floating(x: &Tensor) -> Result<()> {
    if !x.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "special functions require floating tensors".into(),
        ));
    }
    Ok(())
}
fn unary(
    x: &Tensor,
    value: impl Fn(f64) -> f64,
    derivative: impl Fn(f64) -> f64 + 'static,
    graph_derivative: impl Fn(&Tensor) -> Result<Tensor> + 'static,
) -> Result<Tensor> {
    floating(x)?;
    let data = x.data();
    let values = data.iter().copied().map(value).collect();
    let parent = x.clone();
    Tensor::operation_with_graph(
        values,
        x.shape(),
        vec![x.clone()],
        move |g| {
            Ok(vec![
                data.iter()
                    .zip(g)
                    .map(|(&x, &g)| g * derivative(x))
                    .collect(),
            ])
        },
        move |g| Ok(vec![g.mul(&graph_derivative(&parent)?)?]),
    )
}

// Regularized Gamma(1/2, x^2): an alternating series near zero, and a
// modified-Lentz continued fraction in the complementary tail.
fn erf_small(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    for n in 1..100 {
        term *= -x * x / n as f64;
        let delta = term / (2 * n + 1) as f64;
        sum += delta;
        if delta.abs() <= sum.abs() * 1e-17 {
            break;
        }
    }
    sum * (2.0 / PI.sqrt())
}
fn erfc_positive(x: f64) -> f64 {
    if x < 1.5 {
        return 1.0 - erf_small(x);
    }
    if x > 27.3 {
        return 0.0;
    }
    let mut b = x * x + 0.5;
    let mut c = 1e300;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..400 {
        let an = -(i as f64) * (i as f64 - 0.5);
        b += 2.0;
        d = an * d + b;
        if d.abs() < 1e-300 {
            d = 1e-300;
        }
        c = b + an / c;
        if c.abs() < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 3e-16 {
            break;
        }
    }
    (-x * x).exp() * x / PI.sqrt() * h
}
fn erf_scalar(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.abs() < 1.5 {
        return erf_small(x);
    }
    (1.0 - erfc_positive(x.abs())).copysign(x)
}
fn erfc_scalar(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < 0.0 {
        2.0 - erfc_positive(-x)
    } else {
        erfc_positive(x)
    }
}
fn ndtr_scalar(x: f64) -> f64 {
    0.5 * erfc_scalar(-x / SQRT_2)
}
fn ndtri_scalar(p: f64) -> f64 {
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p > 0.5 {
        return -ndtri_scalar(1.0 - p);
    }
    let mut z = if p < 0.02425 {
        let q = (-2.0 * p.ln()).sqrt();
        (((((-0.007784894002430293 * q - 0.3223964580411365) * q - 2.400758277161838) * q
            - 2.549732539343734)
            * q
            + 4.374664141464968)
            * q
            + 2.938163982698783)
            / ((((0.007784695709041462 * q + 0.3224671290700398) * q + 2.445134137142996) * q
                + 3.754408661907416)
                * q
                + 1.0)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((-39.69683028665376 * r + 220.9460984245205) * r - 275.9285104469687) * r
            + 138.357_751_867_269)
            * r
            - 30.66479806614716)
            * r
            + 2.506628277459239)
            * q
            / (((((-54.47609879822406 * r + 161.5858368580409) * r - 155.6989798598866) * r
                + 66.80131188771972)
                * r
                - 13.28068155288572)
                * r
                + 1.0)
    };
    for _ in 0..2 {
        let density = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
        // In the deepest subnormal tail the initial approximation is already
        // preferable to dividing by an underflowed normal density.
        if density == 0.0 {
            break;
        }
        let e = (ndtr_scalar(z) - p) / density;
        z -= e / (1.0 + 0.5 * z * e);
    }
    z
}
fn erfinv_scalar(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    if x.abs() > 1.0 || x.is_nan() {
        return f64::NAN;
    }
    (-ndtri_scalar((1.0 - x.abs()) * 0.5) / SQRT_2).copysign(x)
}

pub fn erf(x: &Tensor) -> Result<Tensor> {
    unary(
        x,
        erf_scalar,
        |x| 2.0 / PI.sqrt() * (-x * x).exp(),
        |x| x.square()?.neg()?.exp()?.scale(2.0 / PI.sqrt()),
    )
}
pub fn erfc(x: &Tensor) -> Result<Tensor> {
    unary(
        x,
        erfc_scalar,
        |x| -2.0 / PI.sqrt() * (-x * x).exp(),
        |x| x.square()?.neg()?.exp()?.scale(-2.0 / PI.sqrt()),
    )
}
pub fn erfinv(x: &Tensor) -> Result<Tensor> {
    unary(
        x,
        erfinv_scalar,
        |x| (PI.sqrt() / 2.0) * erfinv_scalar(x).powi(2).exp(),
        |x| erfinv(x)?.square()?.exp()?.scale(PI.sqrt() / 2.0),
    )
}
/// Standard normal CDF, preserving small lower-tail probabilities.
pub fn ndtr(x: &Tensor) -> Result<Tensor> {
    unary(
        x,
        ndtr_scalar,
        |x| (-0.5 * x * x).exp() / (2.0 * PI).sqrt(),
        |x| {
            x.square()?
                .scale(-0.5)?
                .exp()?
                .scale(1.0 / (2.0 * PI).sqrt())
        },
    )
}
pub fn ndtri(x: &Tensor) -> Result<Tensor> {
    unary(
        x,
        ndtri_scalar,
        |x| (2.0 * PI).sqrt() * (0.5 * ndtri_scalar(x).powi(2)).exp(),
        |x| {
            ndtri(x)?
                .square()?
                .scale(0.5)?
                .exp()?
                .scale((2.0 * PI).sqrt())
        },
    )
}
fn mills_series(x: f64) -> f64 {
    let inverse_square = 1.0 / (x * x);
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..100 {
        let next = term * -((2 * k - 1) as f64) * inverse_square;
        if next.abs() >= term.abs() {
            break;
        }
        sum += next;
        term = next;
        if term.abs() < sum.abs() * 1e-17 {
            break;
        }
    }
    sum
}
fn log_ndtr_scalar(x: f64) -> f64 {
    if x < -10.0 {
        -0.5 * x * x - (-x).ln() - 0.5 * (2.0 * PI).ln() + mills_series(-x).ln()
    } else if x >= 0.0 {
        (-0.5 * erfc_scalar(x / SQRT_2)).ln_1p()
    } else {
        ndtr_scalar(x).ln()
    }
}
fn log_ndtr_derivative(x: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x < -32.0 {
        -x / mills_series(-x)
    } else {
        (-0.5 * x * x - 0.5 * (2.0 * PI).ln() - log_ndtr_scalar(x)).exp()
    }
}
/// Log normal CDF without underflow in the negative tail.
pub fn log_ndtr(x: &Tensor) -> Result<Tensor> {
    unary(x, log_ndtr_scalar, log_ndtr_derivative, |x| {
        let tail = x.lt(&Tensor::full(&[], -32.0, x.dtype())?)?;
        let one = x.ones_like()?;
        let safe = Tensor::where_cond(&tail, &x.neg()?, &one)?;
        let inverse_square = safe.square()?.reciprocal()?;
        let mut term = one.clone();
        let mut sum = one;
        for k in 1..=12 {
            term = term.mul(&inverse_square)?.scale(-((2 * k - 1) as f64))?;
            sum = sum.add(&term)?;
        }
        let regular_x = Tensor::where_cond(&tail, &x.zeros_like()?, x)?;
        let regular = regular_x
            .square()?
            .scale(-0.5)?
            .add_scalar(-0.5 * (2.0 * PI).ln())?
            .sub(&log_ndtr(&regular_x)?)?
            .exp()?;
        let result = Tensor::where_cond(&tail, &safe.div(&sum)?, &regular)?;
        let negative_infinity = x.eq_tensor(&Tensor::full(&[], f64::NEG_INFINITY, x.dtype())?)?;
        Tensor::where_cond(
            &negative_infinity,
            &Tensor::full(&[], f64::NAN, x.dtype())?,
            &result,
        )
    })
}

fn lgamma_scalar(x: f64) -> f64 {
    // Gamma(1)=Gamma(2)=1 exactly. Preserve exact zero log-masses for
    // degenerate count distributions; analytic VJPs still use digamma.
    if x == 1. || x == 2. {
        return 0.;
    }
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() || x <= 0.0 && x.fract() == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.5 {
        return PI.ln() - (PI * x).sin().abs().ln() - lgamma_scalar(1.0 - x);
    }
    if x > 1e8 {
        return (x - 0.5) * x.ln() - x + 0.5 * (2.0 * PI).ln() + 1.0 / (12.0 * x);
    }
    const COEFFICIENTS: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    let z = x - 1.0;
    let mut a = COEFFICIENTS[0];
    for (i, c) in COEFFICIENTS.iter().enumerate().skip(1) {
        a += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + a.ln()
}
fn digamma_scalar(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return -1.0 / x;
    }
    if x < 0.0 {
        if x.fract() == 0.0 {
            return f64::NAN;
        }
        return digamma_scalar(1.0 - x) - PI / (PI * x).tan();
    }
    let mut z = x;
    let mut result = 0.0;
    while z < 16.0 {
        result -= 1.0 / z;
        z += 1.0;
    }
    let r = 1.0 / (z * z);
    result + z.ln()
        - 0.5 / z
        - r * (1.0 / 12.0
            - r * (1.0 / 120.0
                - r * (1.0 / 252.0
                    - r * (1.0 / 240.0 - r * (1.0 / 132.0 - r * (691.0 / 32760.0 - r / 12.0))))))
}
fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |a, i| a * i as f64)
}
fn polygamma_scalar(n: usize, x: f64) -> f64 {
    if n == 0 {
        return digamma_scalar(x);
    }
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if n == 1 && x > 0.0 {
            0.0
        } else if n.is_multiple_of(2) && x < 0.0 {
            f64::NEG_INFINITY
        } else if n % 2 == 1 && n > 1 && x < 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }
    let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
    if x == 0.0 || x < 0.0 && x.fract() == 0.0 && n > 1 {
        return sign * f64::INFINITY;
    }
    if x < 0.0 {
        // Reflection polynomial P_n(t), P_0=t, P_(n+1)=-(1+t^2)P_n'.
        let t = 1.0 / (PI * x).tan();
        let mut coefficients = vec![0.0, 1.0];
        for _ in 0..n {
            let mut next = vec![0.0; coefficients.len() + 1];
            for i in 1..coefficients.len() {
                next[i - 1] -= i as f64 * coefficients[i];
                next[i + 1] -= i as f64 * coefficients[i];
            }
            coefficients = next;
        }
        let polynomial = coefficients.iter().rev().fold(0.0, |a, c| a * t + c);
        let reflected = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        return reflected * polygamma_scalar(n, 1.0 - x) - PI.powi((n + 1) as i32) * polynomial;
    }
    let p = (n + 1) as f64;
    let mut z = x;
    let mut sum = 0.0;
    while z < 16.0_f64.max(2.0 * p) {
        sum += z.powf(-p);
        z += 1.0;
    }
    sum += z.powf(1.0 - p) / (p - 1.0) + 0.5 * z.powf(-p);
    const B: [f64; 8] = [
        1.0 / 12.0,
        -1.0 / 720.0,
        1.0 / 30240.0,
        -1.0 / 1209600.0,
        1.0 / 47900160.0,
        -691.0 / 1307674368000.0,
        7.0 / 523069747200.0,
        -3617.0 / 10670622842880000.0,
    ];
    let mut rising = p;
    for (k, c) in B.into_iter().enumerate() {
        if k > 0 {
            rising *= (p + (2 * k - 1) as f64) * (p + (2 * k) as f64);
        }
        sum += c * rising * z.powf(-(p + (2 * k + 1) as f64));
    }
    sign * factorial(n) * sum
}
/// Log absolute Gamma; its derivative is digamma away from poles.
pub fn lgamma(x: &Tensor) -> Result<Tensor> {
    unary(x, lgamma_scalar, digamma_scalar, digamma)
}
pub fn digamma(x: &Tensor) -> Result<Tensor> {
    unary(
        x,
        digamma_scalar,
        |x| polygamma_scalar(1, x),
        |x| polygamma(1, x),
    )
}
/// Polygamma of order 0..=32. Higher requested orders are explicitly rejected.
/// Differentiating order 32 with create_graph requires an unsupported next order.
pub fn polygamma(order: usize, x: &Tensor) -> Result<Tensor> {
    if order > 32 {
        return Err(Error::InvalidArgument(
            "polygamma supports orders 0..=32".into(),
        ));
    }
    unary(
        x,
        move |x| polygamma_scalar(order, x),
        move |x| polygamma_scalar(order + 1, x),
        move |x| polygamma(order + 1, x),
    )
}

/// Accurate exp(x)-1 near zero, including analytic graph VJPs.
pub fn expm1(x: &Tensor) -> Result<Tensor> {
    floating(x)?;
    x.expm1()
}
pub fn log1p(x: &Tensor) -> Result<Tensor> {
    floating(x)?;
    x.log1p()
}
pub fn expit(x: &Tensor) -> Result<Tensor> {
    floating(x)?;
    x.sigmoid()
}
pub fn logit(x: &Tensor, eps: Option<f64>) -> Result<Tensor> {
    floating(x)?;
    let x = match eps {
        Some(e) if e.is_finite() && (0.0..=0.5).contains(&e) => x.clamp(e, 1.0 - e)?,
        Some(_) => {
            return Err(Error::InvalidArgument(
                "logit eps must be finite in [0, 0.5]".into(),
            ));
        }
        None => x.clone(),
    };
    x.log()?.sub(&x.neg()?.log1p()?)
}
fn xlog(x: &Tensor, y: &Tensor, plus_one: bool) -> Result<Tensor> {
    floating(x)?;
    floating(y)?;
    let shape = x.mul(y)?.shape();
    let a = x.expand(&shape)?;
    let b = y.expand(&shape)?;
    let av = a.data();
    let bv = b.data();
    let log = move |v: f64| if plus_one { v.ln_1p() } else { v.ln() };
    let values = av
        .iter()
        .zip(&bv)
        .map(|(&x, &y)| {
            if y.is_nan() {
                f64::NAN
            } else if x == 0.0 {
                0.0
            } else {
                x * log(y)
            }
        })
        .collect();
    let ga = a.clone();
    let gb = b.clone();
    Tensor::operation_with_graph(
        values,
        shape,
        vec![a, b],
        move |g| {
            Ok(vec![
                av.iter()
                    .zip(&bv)
                    .zip(g)
                    .map(|((&x, &y), &g)| g * if x == 0.0 && !y.is_nan() { 0.0 } else { log(y) })
                    .collect(),
                av.iter()
                    .zip(&bv)
                    .zip(g)
                    .map(|((&x, &y), &g)| g * x / (if plus_one { y + 1.0 } else { y }))
                    .collect(),
            ])
        },
        move |g| {
            let mask = Tensor::from_bool(
                ga.data()
                    .iter()
                    .zip(gb.data())
                    .map(|(&x, y)| x == 0.0 && !y.is_nan())
                    .collect(),
                ga.shape(),
            )?;
            let log = if plus_one { gb.log1p()? } else { gb.log()? };
            let dx = Tensor::where_cond(&mask, &ga.zeros_like()?, &log)?;
            let denominator = if plus_one {
                gb.add_scalar(1.0)?
            } else {
                gb.clone()
            };
            Ok(vec![g.mul(&dx)?, g.mul(&ga)?.div(&denominator)?])
        },
    )
}
/// x*log(y), with zero output and masked x-gradient when x=0 (unless y is NaN).
pub fn xlogy(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    xlog(x, y, false)
}
pub fn xlog1py(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    xlog(x, y, true)
}
fn sinc_scalar(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}
fn sinc_derivative_scalar(x: f64) -> f64 {
    let t = PI * x;
    if t.abs() < 0.01 {
        PI * t
            * (-1.0 / 3.0
                + t * t
                    * (1.0 / 30.0
                        + t * t * (-1.0 / 840.0 + t * t * (1.0 / 45360.0 - t * t / 3991680.0))))
    } else {
        ((PI * x).cos() - sinc_scalar(x)) / x
    }
}
/// Normalized sin(pi*x)/(pi*x), with the removable singularity and analytic VJP.
pub fn sinc(x: &Tensor) -> Result<Tensor> {
    unary(x, sinc_scalar, sinc_derivative_scalar, |x| {
        let small = x.abs()?.lt(&Tensor::full(&[], 0.01 / PI, x.dtype())?)?;
        let t = x.scale(PI)?;
        let r = t.square()?;
        let poly = r
            .scale(-1.0 / 3991680.0)?
            .add_scalar(1.0 / 45360.0)?
            .mul(&r)?
            .add_scalar(-1.0 / 840.0)?
            .mul(&r)?
            .add_scalar(1.0 / 30.0)?
            .mul(&r)?
            .add_scalar(-1.0 / 3.0)?
            .mul(&t)?
            .scale(PI)?;
        let safe = Tensor::where_cond(&small, &x.ones_like()?, x)?;
        let regular = safe.scale(PI)?.cos()?.sub(&sinc(&safe)?)?.div(&safe)?;
        Tensor::where_cond(&small, &poly, &regular)
    })
}
