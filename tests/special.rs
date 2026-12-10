use std::collections::HashMap;
use xiyiml::{DType, Result, Tensor, special};

fn fixtures() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/special_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('=').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a.is_nan() && b.is_nan() || a == b || (a - b).abs() <= tolerance * (1. + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn leaf(values: &[f64], shape: &[usize]) -> Result<Tensor> {
    Tensor::parameter(values.to_vec(), shape.to_vec())
}
fn check(name: &str, inputs: &[Tensor], output: Tensor) -> Result<()> {
    let fixtures = fixtures();
    // Native PyTorch's trigamma approximation differs by ~1e-9 at x=0.8.
    // This kernel agrees with the independent 50-digit constant below.
    let trigamma_path = matches!(name, "digamma" | "polygamma0" | "polygamma1");
    close(
        &output.data(),
        &fixtures[&*format!("{name}.value")],
        if trigamma_path { 2e-9 } else { 2e-11 },
    );
    let grads = output
        .tanh()?
        .square()?
        .sum()?
        .gradients(inputs, None, true)?;
    let mut dot = Tensor::scalar(0.);
    for (i, g) in grads.iter().enumerate() {
        close(
            &g.data(),
            &fixtures[&*format!("{name}.grad{i}")],
            if trigamma_path { 2e-9 } else { 2e-10 },
        );
        let direction = Tensor::new(
            (0..g.numel()).map(|i| i as f64 * 0.03 + 0.2).collect(),
            g.shape(),
        )?;
        dot = dot.add(&g.mul(&direction)?.sum()?)?;
    }
    let hs = dot.gradients_with_zeros(inputs, None, true)?;
    let mut dot = Tensor::scalar(0.);
    for (i, h) in hs.iter().enumerate() {
        close(&h.data(), &fixtures[&*format!("{name}.hvp{i}")], 3e-9);
        dot = dot.add(&h.sum()?.scale(0.1)?)?;
    }
    let ts = dot.gradients_with_zeros(inputs, None, false)?;
    for (i, t) in ts.iter().enumerate() {
        close(&t.data(), &fixtures[&*format!("{name}.third{i}")], 2e-8);
    }
    assert!(inputs.iter().all(|t| t.grad().is_none()));
    Ok(())
}

#[test]
fn error_gaussian_and_elementary_functions_match_values_through_third_derivatives() -> Result<()> {
    let base = [-2.3, -0.8, -0.01, 0., 0.02, 0.7, 1.4, 2.8];
    type Unary = fn(&Tensor) -> Result<Tensor>;
    for (name, op) in [
        ("erf", special::erf as Unary),
        ("erfc", special::erfc),
        ("ndtr", special::ndtr),
        ("log_ndtr", special::log_ndtr),
        ("sinc", special::sinc),
        ("expit", special::expit),
        ("expm1", special::expm1),
    ] {
        let x = leaf(&base, &[2, 4])?.transpose(0, 1)?;
        check(name, std::slice::from_ref(&x), op(&x)?)?;
    }
    for (name, op) in [
        ("erfinv", special::erfinv as Unary),
        ("ndtri", special::ndtri),
        ("log1p", special::log1p),
    ] {
        let values = if name == "erfinv" {
            vec![-0.9, -0.4, 0., 0.2, 0.8, 0.99]
        } else {
            vec![0.01, 0.1, 0.2, 0.6, 0.9, 0.99]
        };
        let x = leaf(&values, &[6])?;
        check(name, std::slice::from_ref(&x), op(&x)?)?;
    }
    let x = leaf(&[0.01, 0.1, 0.2, 0.6, 0.9, 0.99], &[6])?;
    check("logit", std::slice::from_ref(&x), special::logit(&x, None)?)?;
    let x = leaf(&[-0.4, 0.05, 0.25, 0.6, 0.95, 1.4], &[6])?;
    check(
        "logit_clamp",
        std::slice::from_ref(&x),
        special::logit(&x, Some(0.1))?,
    )?;
    Ok(())
}
#[test]
fn gamma_family_supports_negative_nonpoles_and_higher_polygamma_orders() -> Result<()> {
    let x = leaf(&[-3.7, -2.3, -0.6, 0.1, 0.8, 1.5, 4., 12., 20.], &[9])?;
    check("lgamma", std::slice::from_ref(&x), special::lgamma(&x)?)?;
    check("digamma", std::slice::from_ref(&x), special::digamma(&x)?)?;
    for n in [0, 1, 2, 3, 7] {
        let x = leaf(&[-2.3, -0.6, 0.2, 1.5, 4., 20.], &[6])?;
        check(
            &format!("polygamma{n}"),
            std::slice::from_ref(&x),
            special::polygamma(n, &x)?,
        )?;
    }
    let f = fixtures();
    let x = Tensor::new(vec![0.1, 0.8, 1., 4., 32., 100.], vec![6])?;
    for n in [1, 2, 3, 7, 16, 32] {
        close(
            &special::polygamma(n, &x)?.data(),
            &f[&*format!("polygamma{n}.positive")],
            if n == 1 { 2e-9 } else { 2e-11 },
        );
    }
    close(
        &special::polygamma(1, &Tensor::scalar(0.8))?.data(),
        &[2.299_474_137_501_7],
        2e-15,
    );
    assert!(special::polygamma(usize::MAX, &x).is_err());
    Ok(())
}
#[test]
fn xlog_functions_broadcast_promote_and_preserve_native_zero_nan_conventions() -> Result<()> {
    let a = leaf(&[0.2, 0.8], &[2, 1])?;
    let b = leaf(&[0.1, 0.7, 2.], &[1, 3])?;
    check("xlogy", &[a.clone(), b.clone()], special::xlogy(&a, &b)?)?;
    let a = leaf(&[0.2, 0.8], &[2, 1])?;
    let b = leaf(&[0.1, 0.7, 2.], &[1, 3])?;
    check(
        "xlog1py",
        &[a.clone(), b.clone()],
        special::xlog1py(&a, &b)?,
    )?;
    let f = fixtures();
    let a = leaf(&[0., 1., 0., 2., 0.], &[5])?;
    let b = leaf(&[0., 0., -1., -1., f64::NAN], &[5])?;
    for (name, out) in [
        ("xlogy", special::xlogy(&a, &b)?),
        ("xlog1py", special::xlog1py(&a, &b)?),
    ] {
        close(&out.data(), &f[&*format!("{name}.edge")], 0.);
        for (i, g) in out
            .sum()?
            .gradients(&[a.clone(), b.clone()], None, false)?
            .iter()
            .enumerate()
        {
            close(&g.data(), &f[&*format!("{name}.edge_grad{i}")], 0.);
        }
    }
    let a = Tensor::new_with_dtype(vec![0.2, 0.8], vec![2, 1], DType::F32)?;
    let b = Tensor::new(vec![0.1, 0.7, 2.], vec![1, 3])?;
    assert_eq!(special::xlogy(&a, &b)?.dtype(), DType::F64);
    Ok(())
}
#[test]
fn gaussian_tails_inverse_endpoints_gamma_poles_and_nonfinite_values_match_oracle() -> Result<()> {
    let f = fixtures();
    let x = Tensor::new(
        vec![
            -100.,
            -40.,
            -20.,
            -10.,
            -3.,
            -1.5,
            -1.,
            -1e-8,
            0.,
            1e-8,
            1.,
            1.5,
            3.,
            10.,
            20.,
            40.,
            100.,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ],
        vec![20],
    )?;
    for (name, out) in [
        ("erf", special::erf(&x)?),
        ("erfc", special::erfc(&x)?),
        ("ndtr", special::ndtr(&x)?),
        ("log_ndtr", special::log_ndtr(&x)?),
    ] {
        close(&out.data(), &f[&*format!("{name}.tail")], 2e-12);
    }
    let x = leaf(
        &[
            -100.,
            -40.,
            -20.,
            -10.,
            -3.,
            -1.5,
            -1.,
            -1e-8,
            0.,
            1e-8,
            1.,
            1.5,
            3.,
            10.,
            20.,
            40.,
            100.,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ],
        &[20],
    )?;
    close(
        &special::log_ndtr(&x)?.sum()?.gradients(&[x], None, false)?[0].data(),
        &f["log_ndtr.tail_grad"],
        2e-10,
    );
    let x = Tensor::new(
        vec![
            1e-250,
            1e-50,
            1e-12,
            1e-4,
            0.5,
            1. - 1e-12,
            0.,
            1.,
            -1.,
            2.,
            f64::NAN,
        ],
        vec![11],
    )?;
    close(&special::ndtri(&x)?.data(), &f["ndtri.tail"], 2e-12);
    let x = Tensor::new(
        vec![
            -1.,
            -1. + 1e-12,
            -0.9999,
            -0.5,
            -1e-8,
            0.,
            1e-8,
            0.5,
            0.9999,
            1. - 1e-12,
            1.,
            2.,
            f64::NAN,
        ],
        vec![13],
    )?;
    close(&special::erfinv(&x)?.data(), &f["erfinv.tail"], 2e-12);
    let x = Tensor::new(
        vec![
            0.01,
            0.2,
            1.,
            10.,
            100.,
            1e8,
            1e12,
            -3.7,
            -0.3,
            0.,
            -0.,
            -1.,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ],
        vec![15],
    )?;
    close(&special::lgamma(&x)?.data(), &f["lgamma.edge"], 2e-12);
    close(&special::digamma(&x)?.data(), &f["digamma.edge"], 2e-12);
    Ok(())
}
#[test]
fn floating_dtype_empty_and_stale_graph_contracts_are_preserved() -> Result<()> {
    let x = Tensor::new_with_dtype(vec![0.1, 0.2, 0.7, 1.2], vec![2, 2], DType::F32)?;
    x.set_requires_grad(true)?;
    for out in [
        special::lgamma(&x)?,
        special::erf(&x)?,
        special::ndtr(&x)?,
        special::sinc(&x)?,
    ] {
        assert_eq!(out.dtype(), DType::F32);
        let g = out.sum()?.gradients(std::slice::from_ref(&x), None, true)?;
        assert_eq!(g[0].dtype(), DType::F32);
        assert!(
            g[0].sum()?
                .gradients(std::slice::from_ref(&x), None, false)?[0]
                .data()
                .iter()
                .all(|x| x.is_finite())
        );
    }
    let empty = Tensor::new_with_dtype(vec![], vec![2, 0], DType::F32)?;
    empty.set_requires_grad(true)?;
    assert_eq!(special::erf(&empty)?.shape(), vec![2, 0]);
    assert_eq!(special::xlogy(&empty, &Tensor::scalar(1.))?.numel(), 0);
    assert_eq!(
        special::lgamma(&empty)?
            .sum()?
            .gradients(&[empty], None, false)?[0]
            .numel(),
        0
    );
    assert!(special::erf(&Tensor::from_i64(vec![1], vec![1])?).is_err());
    assert!(special::logit(&x, Some(-0.1)).is_err());
    let out = special::lgamma(&x)?.sum()?;
    x.assign(&[0.2, 0.3, 0.7, 1.2])?;
    assert!(out.backward().is_err());
    Ok(())
}

#[test]
fn tail_relative_accuracy_and_unsaturated_gaussian_curvature_are_preserved() -> Result<()> {
    let fixtures = fixtures();
    let x = Tensor::new(
        vec![
            -27., -20., -8., -3., -1.5, -1.49, -0.1, 0., 0.1, 1.49, 1.5, 3., 8., 20., 27.,
        ],
        vec![15],
    )?;
    for (name, out) in [
        ("erfc.relative_tail", special::erfc(&x)?),
        ("ndtr.stable_tail", special::ndtr(&x)?),
    ] {
        for (&a, &b) in out.data().iter().zip(&fixtures[name]) {
            assert!(
                (a - b).abs() <= 4e-12 * b.abs() + 1e-323,
                "{name}: {a} != {b}"
            );
        }
    }
    let x = leaf(
        &[-100., -40., -33., -32.1, -31.9, -20., -10., 0.1, 8.],
        &[9],
    )?;
    let g = special::log_ndtr(&x)?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    close(&g.data(), &fixtures["log_ndtr.unsaturated_grad"], 2e-10);
    let h = g.sum()?.gradients(&[x], None, false)?.remove(0);
    close(&h.data(), &fixtures["log_ndtr.unsaturated_hvp"], 2e-8);
    Ok(())
}

#[test]
fn sinc_has_finite_analytic_derivatives_at_its_removable_singularity() -> Result<()> {
    let x = Tensor::parameter(vec![0.], vec![1])?;
    let mut out = special::sinc(&x)?;
    for expected in [
        1.,
        0.,
        -std::f64::consts::PI.powi(2) / 3.,
        0.,
        std::f64::consts::PI.powi(4) / 5.,
    ] {
        close(&out.data(), &[expected], 2e-14);
        out = out
            .sum()?
            .gradients(std::slice::from_ref(&x), None, true)?
            .remove(0);
    }
    Ok(())
}
