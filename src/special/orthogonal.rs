//! Orthogonal polynomial bases and modified Bessel I functions.
//!
//! F32/F64 only. Polynomial degree is a single nonnegative integer per call,
//! at most 256; tensor-valued/broadcast degrees are not provided. Recurrences
//! preserve analytic high derivatives, including polynomial limits at zero.
use crate::{DType, Error, Result, Tensor, no_grad};

fn real(x: &Tensor) -> Result<()> {
    if !matches!(x.dtype(), DType::F32 | DType::F64) {
        return Err(Error::InvalidArgument(
            "orthogonal/Bessel functions require F32 or F64".into(),
        ));
    }
    Ok(())
}
fn constant(x: &Tensor, value: f64) -> Result<Tensor> {
    let count = x.numel();
    let graph_input = x.clone();
    Tensor::operation_with_dtype(
        vec![value; count],
        x.shape(),
        x.dtype(),
        vec![x.clone()],
        move |_| Ok(vec![vec![0.; count]]),
    )
    .map(|out| out.with_graph_backward(move |_| Ok(vec![constant(&graph_input, 0.)?])))
}

#[derive(Clone, Copy)]
enum Family {
    T,
    U,
    V,
    W,
    H,
    He,
    L,
    P,
}
fn polynomial(x: &Tensor, degree: usize, family: Family) -> Result<Tensor> {
    real(x)?;
    if degree > 256 {
        return Err(Error::InvalidArgument(
            "polynomial degree exceeds 256".into(),
        ));
    }
    let mut previous = constant(x, 1.)?;
    if degree == 0 || x.numel() == 0 {
        return Ok(previous);
    }
    let mut current = match family {
        Family::T | Family::He | Family::P => x.clone(),
        Family::U | Family::H => x.scale(2.)?,
        Family::V => x.scale(2.)?.add_scalar(-1.)?,
        Family::W => x.scale(2.)?.add_scalar(1.)?,
        Family::L => x.neg()?.add_scalar(1.)?,
    };
    for n in 1..degree {
        let nf = n as f64;
        let next = match family {
            Family::T | Family::U | Family::V | Family::W => {
                x.mul(&current)?.scale(2.)?.sub(&previous)?
            }
            Family::H => x.mul(&current)?.scale(2.)?.sub(&previous.scale(2. * nf)?)?,
            Family::He => x.mul(&current)?.sub(&previous.scale(nf)?)?,
            Family::L => x
                .neg()?
                .add_scalar(2. * nf + 1.)?
                .mul(&current)?
                .sub(&previous.scale(nf)?)?
                .scale(1. / (nf + 1.))?,
            Family::P => x
                .mul(&current)?
                .scale(2. * nf + 1.)?
                .sub(&previous.scale(nf)?)?
                .scale(1. / (nf + 1.))?,
        };
        previous = current;
        current = next;
    }
    Ok(current)
}

/// Chebyshev first-kind T_n, with integer degree in 0..=256.
pub fn chebyshev_polynomial_t(x: &Tensor, degree: usize) -> Result<Tensor> {
    polynomial(x, degree, Family::T)
}
/// Chebyshev second-kind U_n.
pub fn chebyshev_polynomial_u(x: &Tensor, degree: usize) -> Result<Tensor> {
    polynomial(x, degree, Family::U)
}
/// Chebyshev third-kind V_n, initialized by V_1=2*x-1.
pub fn chebyshev_polynomial_v(x: &Tensor, degree: usize) -> Result<Tensor> {
    polynomial(x, degree, Family::V)
}
/// Chebyshev fourth-kind W_n, initialized by W_1=2*x+1.
pub fn chebyshev_polynomial_w(x: &Tensor, degree: usize) -> Result<Tensor> {
    polynomial(x, degree, Family::W)
}
/// Physicists' Hermite H_n.
pub fn hermite_polynomial_h(x: &Tensor, degree: usize) -> Result<Tensor> {
    polynomial(x, degree, Family::H)
}
/// Probabilists' Hermite He_n.
pub fn hermite_polynomial_he(x: &Tensor, degree: usize) -> Result<Tensor> {
    polynomial(x, degree, Family::He)
}
/// Ordinary Laguerre L_n (alpha=0).
pub fn laguerre_polynomial_l(x: &Tensor, degree: usize) -> Result<Tensor> {
    polynomial(x, degree, Family::L)
}
/// Legendre P_n.
pub fn legendre_polynomial_p(x: &Tensor, degree: usize) -> Result<Tensor> {
    polynomial(x, degree, Family::P)
}

// Positive power series below 32, optimally truncated large-x asymptotics above.
// All coefficients follow the defining series, without external numeric crates.
fn scaled_bessel_positive(a: f64, order: usize) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    if a == f64::INFINITY {
        return 0.;
    }
    if a <= 32. {
        let mut term = if order == 0 { 1. } else { a * 0.5 };
        let mut sum = term;
        let quarter = a * a * 0.25;
        for k in 1..256 {
            term *= quarter / (k as f64 * (k + order) as f64);
            sum += term;
            if term.abs() <= sum.abs() * 2e-17 {
                break;
            }
        }
        return sum * (-a).exp();
    }
    let mut term: f64 = 1.;
    let mut sum = 1.;
    let mu = 4. * (order * order) as f64;
    for k in 1..256 {
        let odd = (2 * k - 1) as f64;
        let next = term * (odd * odd - mu) / (8. * a * k as f64);
        if next.abs() >= term.abs() {
            break;
        }
        sum += next;
        term = next;
        if term.abs() <= sum.abs() * 2e-17 {
            break;
        }
    }
    // Log normalization avoids overflowing 2*pi*a at the largest finite inputs.
    sum * (-0.5 * (std::f64::consts::TAU.ln() + a.ln())).exp()
}
fn bessel_scalar(x: f64, order: usize, scaled: bool, dtype: DType) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let a = x.abs();
    let scaled_value = scaled_bessel_positive(a, order);
    let magnitude = if scaled {
        scaled_value
    } else if dtype == DType::F32 {
        // Native F32 exponent overflow remains visible in unscaled I_n.
        f64::from((a as f32).exp()) * scaled_value
    } else {
        a.exp() * scaled_value
    };
    if order == 1 {
        magnitude.copysign(x)
    } else {
        magnitude
    }
}
fn scalar(x: &Tensor, value: f64) -> Result<Tensor> {
    Tensor::full(&[], value, x.dtype())
}
fn sign(x: &Tensor) -> Result<Tensor> {
    Tensor::new_with_dtype(
        x.data()
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    f64::NAN
                } else if v > 0. {
                    1.
                } else if v < 0. {
                    -1.
                } else {
                    0.
                }
            })
            .collect(),
        x.shape(),
        x.dtype(),
    )
}
// Taylor series of I_1'(x), used on |x|<=0.5. It is analytic at x=0,
// so I_1'''(0)=3/8 is retained instead of freezing the 1/2 first derivative.
fn i1_prime_series(x: &Tensor) -> Result<Tensor> {
    let mut coefficients = vec![0.5];
    for k in 1..=8 {
        let kf = k as f64;
        coefficients
            .push(coefficients[k - 1] * (2. * kf + 1.) / (2. * kf - 1.) / (4. * kf * (kf + 1.)));
    }
    let square = x.square()?;
    let mut result = constant(x, coefficients[8])?;
    for &c in coefficients[..8].iter().rev() {
        result = result.mul(&square)?.add_scalar(c)?;
    }
    Ok(result)
}
fn bessel_derivative(x: &Tensor, order: usize, scaled: bool) -> Result<Tensor> {
    if order == 0 {
        return if scaled {
            i1e(x)?.sub(&sign(x)?.mul(&i0e(x)?)?)
        } else {
            i1(x)
        };
    }
    let small = x.abs()?.le(&scalar(x, 0.5)?)?;
    let local = Tensor::where_cond(&small, x, &scalar(x, 0.)?)?;
    let safe = Tensor::where_cond(&small, &scalar(x, 1.)?, x)?;
    let series = i1_prime_series(&local)?;
    let (near, regular) = if scaled {
        let near = series
            .mul(&local.abs()?.neg()?.exp()?)?
            .sub(&sign(&local)?.mul(&i1e(&local)?)?)?;
        let regular = i0e(&safe)?
            .sub(&i1e(&safe)?.div(&safe)?)?
            .sub(&sign(&safe)?.mul(&i1e(&safe)?)?)?;
        // Scaled I1 is C1 but not C2 at zero. Keep native's fixed boundary
        // convention; unscaled I1 instead retains its analytic Taylor extension.
        (
            Tensor::where_cond(&x.eq_tensor(&scalar(x, 0.)?)?, &scalar(x, 0.5)?, &near)?,
            regular,
        )
    } else {
        (series, i0(&safe)?.sub(&i1(&safe)?.div(&safe)?)?)
    };
    Tensor::where_cond(&small, &near, &regular)
}
fn bessel(x: &Tensor, order: usize, scaled: bool) -> Result<Tensor> {
    real(x)?;
    let input = x.clone();
    let numerical_input = x.clone();
    let dtype = x.dtype();
    let shape = x.shape();
    let name = match (order, scaled) {
        (0, false) => "special::i0",
        (1, false) => "special::i1",
        (0, true) => "special::i0e",
        _ => "special::i1e",
    };
    let _profile = crate::profiler::record_operation(name, &[x]);
    Tensor::operation_with_dtype(
        x.data()
            .iter()
            .map(|&v| bessel_scalar(v, order, scaled, dtype))
            .collect(),
        shape.clone(),
        dtype,
        vec![x.clone()],
        move |g| {
            no_grad(|| {
                let seed = Tensor::new_with_dtype(g.to_vec(), shape.clone(), dtype)?;
                Ok(vec![
                    seed.mul(&bessel_derivative(&numerical_input, order, scaled)?)?
                        .data(),
                ])
            })
        },
    )
    .map(|out| {
        out.with_graph_backward(move |g| {
            Ok(vec![g.mul(&bessel_derivative(&input, order, scaled)?)?])
        })
    })
}
/// Modified Bessel I_0. Uses a real CPU series/asymptotic reference kernel.
pub fn i0(x: &Tensor) -> Result<Tensor> {
    bessel(x, 0, false)
}
/// Modified Bessel I_1, with an analytic zero-point higher-order extension.
pub fn i1(x: &Tensor) -> Result<Tensor> {
    bessel(x, 1, false)
}
/// exp(-abs(x))*I_0(x), stable for large finite x and zero at +/-infinity.
pub fn i0e(x: &Tensor) -> Result<Tensor> {
    bessel(x, 0, true)
}
/// exp(-abs(x))*I_1(x). The zero-point cusp follows a fixed derivative choice.
pub fn i1e(x: &Tensor) -> Result<Tensor> {
    bessel(x, 1, true)
}
