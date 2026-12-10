use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor};
fn rows() -> BTreeMap<&'static str, &'static str> {
    include_str!("fixtures/number_ops_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split_once('|').unwrap())
        .collect()
}
fn values(key: &str) -> Vec<f64> {
    rows()[key]
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}
fn integers(key: &str) -> Vec<i64> {
    rows()[key]
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * (1. + b.abs()),
            "index{i}: {a}!={b}"
        );
    }
}
fn check(name: &str, y: Tensor, xs: &[Tensor]) -> Result<()> {
    let tol = if y.dtype() == DType::F64 { 2e-10 } else { 2e-5 };
    close(&y.data(), &values(&format!("{name}.out")), tol);
    let gs = y.square()?.sum()?.gradients(xs, None, true)?;
    let mut dot = Tensor::full(&[], 0., y.dtype())?;
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &values(&format!("{name}.g{i}")), tol);
        let v = Tensor::new_with_dtype(
            (0..g.numel()).map(|i| i as f64 * 0.03 + 0.2).collect(),
            g.shape(),
            g.dtype(),
        )?;
        dot = dot.add(&g.mul(&v)?.sum()?)?;
    }
    let products = if dot.requires_grad() {
        dot.gradients_with_zeros(xs, None, false)?
    } else {
        xs.iter()
            .map(Tensor::zeros_like)
            .collect::<Result<Vec<_>>>()?
    };
    for (i, h) in products.iter().enumerate() {
        close(&h.data(), &values(&format!("{name}.h{i}")), tol * 4.);
    }
    Ok(())
}
#[test]
fn floating_remainder_copy_sign_and_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = Tensor::new_with_dtype(vec![-2.3, 1.7], vec![2, 1], dtype)?;
        a.set_requires_grad(true)?;
        let b = Tensor::new_with_dtype(vec![-0.7, 1.2, 2.8], vec![1, 3], dtype)?;
        b.set_requires_grad(true)?;
        for (name, y) in [
            ("remainder", a.remainder(&b)?),
            ("fmod", a.fmod(&b)?),
            ("copysign", a.copysign(&b)?),
        ] {
            check(&format!("{name}{suffix}"), y, &[a.clone(), b.clone()])?;
        }
        close(
            &a.floor_divide(&b)?.data(),
            &values(&format!("floor{suffix}")),
            1e-6,
        );
        assert!(
            a.floor_divide(&b)?
                .sum()?
                .gradients(&[a, b], None, false)
                .is_err()
        );
    }
    Ok(())
}
#[test]
fn decomposition_rounding_and_scaling_mixed_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = Tensor::new_with_dtype(vec![-2.3, 1.7], vec![2, 1], dtype)?;
        a.set_requires_grad(true)?;
        for (name, y) in [
            ("trunc", a.transpose(0, 1)?.trunc()?),
            ("frac", a.transpose(0, 1)?.frac()?),
            ("round", a.transpose(0, 1)?.round_decimals(1)?),
        ] {
            check(&format!("{name}{suffix}"), y, std::slice::from_ref(&a))?;
        }
        let (m, e) = a.transpose(0, 1)?.frexp()?;
        assert_eq!(e.data_i64()?, integers(&format!("frexp{suffix}.e")));
        check(&format!("frexp{suffix}"), m, std::slice::from_ref(&a))?;
        check(
            &format!("ldexp{suffix}"),
            a.ldexp(&Tensor::from_i64(vec![-2, 0, 3], vec![1, 3])?)?,
            &[a],
        )?;
    }
    Ok(())
}
#[test]
fn exact_large_integer_division_signs_and_overflow_errors() -> Result<()> {
    let big = (1_i64 << 60) + 1;
    let a = Tensor::from_i64(vec![i64::MIN, i64::MAX, big, -big], vec![2, 2])?;
    let b = Tensor::from_i64(vec![3, -3, 7, -7], vec![2, 2])?;
    for (name, y) in [
        ("remainder", a.remainder(&b)?),
        ("fmod", a.fmod(&b)?),
        ("floor_divide", a.floor_divide(&b)?),
    ] {
        assert_eq!(y.data_i64()?, integers(&format!("integer.{name}")));
    }
    let min = Tensor::from_i64(vec![i64::MIN], vec![])?;
    let minus = Tensor::from_i64(vec![-1], vec![])?;
    assert!(min.floor_divide(&minus).is_err());
    assert_eq!(min.remainder(&minus)?.data_i64()?, vec![0]);
    assert_eq!(min.fmod(&minus)?.data_i64()?, vec![0]);
    assert!(a.remainder(&Tensor::from_i64(vec![0], vec![])?).is_err());
    Ok(())
}
#[test]
fn floating_limits_signed_zero_nextafter_and_discrete_gradients() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let tiny = dtype.min_positive().unwrap();
        let x = Tensor::new_with_dtype(
            vec![
                -0.,
                0.,
                -1.,
                1.,
                -tiny,
                tiny,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NAN,
            ],
            vec![9],
            dtype,
        )?;
        assert_eq!(
            x.signbit()?.data_bool()?,
            integers(&format!("signbit{suffix}"))
                .iter()
                .map(|&v| v != 0)
                .collect::<Vec<_>>()
        );
        close(
            &x.nextafter(&Tensor::full(&[], f64::INFINITY, dtype)?)?
                .data(),
            &values(&format!("nextup{suffix}")),
            0.,
        );
        close(
            &x.nextafter(&Tensor::full(&[], f64::NEG_INFINITY, dtype)?)?
                .data(),
            &values(&format!("nextdown{suffix}")),
            0.,
        );
    }
    let a = Tensor::new(
        vec![-0., -1., 1., f64::INFINITY, f64::NEG_INFINITY, f64::NAN],
        vec![6],
    )?;
    let b = Tensor::new(vec![2., f64::INFINITY, 0., 2., -2., 1.], vec![6])?;
    for (name, y) in [
        ("remainder", a.remainder(&b)?),
        ("fmod", a.fmod(&b)?),
        ("floor_divide", a.floor_divide(&b)?),
    ] {
        close(&y.data(), &values(&format!("limits.{name}")), 0.);
    }
    assert!(a.remainder(&b)?.data()[0].is_sign_negative());
    let p = Tensor::parameter(vec![1.], vec![])?;
    assert!(
        p.nextafter(&Tensor::new(vec![2.], vec![])?)?
            .backward()
            .is_err()
    );
    assert!(!p.signbit()?.requires_grad());
    Ok(())
}
#[test]
fn half_nextafter_bits_and_all_dtype_frexp_reconstruction() -> Result<()> {
    for (dtype, name) in [(DType::F16, "f16"), (DType::BF16, "bf16")] {
        let max = dtype.max_finite().unwrap();
        let x = Tensor::new_with_dtype(
            vec![
                f64::NEG_INFINITY,
                -max,
                -1.,
                -0.,
                0.,
                1.,
                max,
                f64::INFINITY,
            ],
            vec![8],
            dtype,
        )?;
        for (direction, suffix) in [(f64::INFINITY, "up"), (f64::NEG_INFINITY, "down")] {
            let y = x.nextafter(&Tensor::full(&[], direction, dtype)?)?;
            let bits = if dtype == DType::F16 {
                y.data_f16_bits()?
            } else {
                y.data_bf16_bits()?
            };
            assert_eq!(
                bits,
                integers(&format!("{name}.next{suffix}.bits"))
                    .iter()
                    .map(|&x| x as u16)
                    .collect::<Vec<_>>()
            );
        }
    }
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(vec![-0., 0., 0.125, -1., 3.5, 123.], vec![2, 3], dtype)?
            .transpose(0, 1)?;
        let (m, e) = x.frexp()?;
        let reconstructed = m.ldexp(&e)?;
        assert_eq!(reconstructed.data(), x.data());
        assert!(reconstructed.data()[0].is_sign_negative());
    }
    Ok(())
}
#[test]
fn subnormal_scaling_large_exponents_and_math_vjp() -> Result<()> {
    let min = f64::from_bits(1);
    let x = Tensor::parameter(
        vec![f64::MIN_POSITIVE, min, 0., -0., 1e300, 1e-300],
        vec![6],
    )?;
    let (m, e) = x.frexp()?;
    assert_eq!(m.ldexp(&e)?.data(), x.data());
    let g = m
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    assert!(g.data()[0].is_finite());
    assert_eq!(g.data()[0], 2_f64.powi(1021));
    assert_eq!(g.data()[1], f64::INFINITY);
    let exponents = Tensor::from_i64(vec![1, -1, i64::MAX, i64::MIN, -1200, 1200], vec![6])?;
    let out = x.ldexp(&exponents)?.data();
    assert_eq!(out[0], f64::MIN_POSITIVE * 2.);
    assert_eq!(out[1], 0.);
    assert!(out[3].is_sign_negative());
    close(
        &out[4..],
        &[5.8077137562175035e-62, 1.721847945638575e61],
        1e-14,
    );
    Ok(())
}
#[test]
fn zero_derivative_seed_handling_metadata_snapshots_and_errors() -> Result<()> {
    let x = Tensor::parameter(vec![f64::NAN, f64::INFINITY, -0.2], vec![3])?;
    let nan_seed = Tensor::full(&[3], f64::NAN, DType::F64)?;
    for y in [x.trunc()?, x.round_decimals(2)?] {
        for graph in [false, true] {
            assert_eq!(
                y.gradients(std::slice::from_ref(&x), Some(&nan_seed), graph)?[0].data(),
                vec![0.; 3]
            );
        }
    }
    let a = Tensor::parameter(vec![2.], vec![1])?;
    let exponent = Tensor::from_i64(vec![2], vec![1])?;
    let out = a.ldexp(&exponent)?;
    exponent.assign(&[10.])?;
    assert_eq!(
        out.gradients(std::slice::from_ref(&a), None, false)?[0].data(),
        vec![4.]
    );
    assert_eq!(a.round_decimals(i32::MAX)?.data(), a.data());
    assert_eq!(a.round_decimals(i32::MIN)?.data(), vec![0.]);
    assert!(a.ldexp(&a).is_err());
    assert!(a.nextafter(&a.to_dtype(DType::F32)?).is_err());
    let empty = Tensor::new(vec![], vec![0, 2])?;
    assert_eq!(empty.frexp()?.0.shape(), [0, 2]);
    assert_eq!(empty.remainder(&a)?.shape(), [0, 2]);
    Ok(())
}

#[test]
fn decimal_rounding_tiny_values_without_overflowing_the_scale() -> Result<()> {
    let x = Tensor::new(
        vec![
            1.234567891234e-300,
            -1.234567891234e-300,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits(2),
        ],
        vec![5],
    )?;
    for decimals in [309, 318, 323, 324] {
        let y = x.round_decimals(decimals)?.data();
        let expected = values(&format!("round_decimal_math.{decimals}"));
        for (&a, &b) in y.iter().zip(&expected) {
            if b == 0. || b.abs() < 1e-308 {
                assert_eq!(a, b);
            } else {
                assert!((a / b - 1.).abs() < 5e-15, "decimal{decimals}: {a}!={b}");
            }
        }
        assert!(y[3].is_sign_negative());
    }
    Ok(())
}
