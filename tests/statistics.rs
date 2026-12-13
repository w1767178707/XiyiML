use std::collections::HashMap;
use xiyiml::{DType, Result, Tensor, tensor::QuantileInterpolation as Q};

#[test]
fn global_f32_reductions_accumulate_in_f64_in_logical_order() -> Result<()> {
    let x = Tensor::from_f32_values(
        vec![
            2.0_f32.powi(27),
            1.,
            -2.0_f32.powi(27),
            0.,
            -0.,
            f32::from_bits(1),
        ],
        vec![2, 3],
    )?;
    x.set_requires_grad(true)?;
    for view in [
        x.clone(),
        x.transpose(0, 1)?,
        x.narrow(1, 1, 2)?,
        x.narrow(0, 0, 1)?.expand(&[4, 3])?,
    ] {
        let sum: f64 = view.data().iter().sum();
        let count = view.numel() as f64;
        assert_eq!(
            view.sum()?.item()?.to_bits(),
            f64::from(sum as f32).to_bits()
        );
        assert_eq!(
            view.mean()?.item()?.to_bits(),
            f64::from((sum / count) as f32).to_bits()
        );
    }
    x.mean()?.backward()?;
    for g in x.grad().unwrap() {
        assert_eq!(g, 1. / 6.);
    }
    Ok(())
}

#[test]
fn time_axis_mean_preserves_overflow_fallback_signed_zero_and_view_gradients() -> Result<()> {
    let tiny = f64::from_bits(1);
    let x = Tensor::parameter(vec![f64::MAX, -0., tiny, f64::MAX, -0., tiny], [2, 3])?;
    let mean = x.mean_dim(0, false)?;
    assert_eq!(
        mean.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [f64::MAX.to_bits(), (-0.0_f64).to_bits(), tiny.to_bits()]
    );
    assert_eq!(mean.data(), x.transpose(0, 1)?.mean_dim(1, false)?.data());
    mean.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0.5; 6]);
    let empty = Tensor::zeros(&[0, 3])?;
    assert!(empty.mean_dim(0, false)?.data().iter().all(|x| x.is_nan()));
    assert_eq!(empty.sum_dim(0, false)?.data(), [0.; 3]);
    Ok(())
}
fn fixtures() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/statistics_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (n, v) = l.split_once('=').unwrap();
            (
                n,
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a.is_nan() && b.is_nan() || a == b || (a - b).abs() < tol * (1. + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn leaf(shape: &[usize], offset: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i as f64 * 0.19 + offset).sin() * 0.7 + i as f64 * 0.03)
            .collect(),
        shape.to_vec(),
    )
}
fn check(name: &str, inputs: &[Tensor], output: Tensor) -> Result<()> {
    let f = fixtures();
    close(&output.data(), &f[&*format!("{name}.value")], 2e-11);
    let loss = output.tanh()?.square()?.sum()?;
    let gs = loss.gradients(inputs, None, true)?;
    let mut dot = Tensor::scalar(0.);
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &f[&*format!("{name}.grad{i}")], 2e-9);
        dot = dot.add(&g.sum()?.scale(0.2)?)?;
    }
    let hs = dot.gradients_with_zeros(inputs, None, false)?;
    for (i, h) in hs.iter().enumerate() {
        close(&h.data(), &f[&*format!("{name}.hvp{i}")], 3e-8);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
#[test]
fn multi_axis_reductions_match_pytorch_values_gradients_and_hvps() -> Result<()> {
    let x = leaf(&[2, 3, 4], 0.2)?;
    check(
        "mean",
        std::slice::from_ref(&x),
        x.mean_dims(&[0, -1], false)?,
    )?;
    check(
        "variance",
        std::slice::from_ref(&x),
        x.var_dims(&[0, 2], 1, false)?,
    )?;
    check(
        "std",
        std::slice::from_ref(&x),
        x.std_dims(&[0, 2], 0, true)?,
    )?;
    let (v, m) = x.var_mean(&[0, 2], 1, false)?;
    close(&v.data(), &x.var_dims(&[0, 2], 1, false)?.data(), 0.);
    close(&m.data(), &x.mean_dims(&[0, 2], false)?.data(), 0.);
    assert!(x.sum_dims(&[0, 0], false).is_err());
    Ok(())
}
#[test]
fn cumulative_operations_support_zero_products_and_higher_derivatives() -> Result<()> {
    let x = leaf(&[2, 4], 0.2)?;
    check("cumsum", std::slice::from_ref(&x), x.cumsum(1)?)?;
    check("logcumsumexp", std::slice::from_ref(&x), x.logcumsumexp(1)?)?;
    let x = Tensor::parameter(vec![0.2, 0., 0.5, -0.4, 0.3, 0.7, 0., 0.2], vec![2, 4])?;
    check("cumprod", std::slice::from_ref(&x), x.cumprod(1)?)?;
    let large = Tensor::new(vec![1000., 1001., -1000.], vec![3])?.logcumsumexp(0)?;
    close(
        &large.data(),
        &[
            1000.,
            1001. + (-1.0f64).exp().ln_1p(),
            1001. + (-1.0f64).exp().ln_1p(),
        ],
        1e-12,
    );
    Ok(())
}
#[test]
fn sorting_quantiles_and_medians_preserve_selection_derivatives() -> Result<()> {
    let x = leaf(&[2, 5], 0.4)?;
    check("sort", std::slice::from_ref(&x), x.sort(-1, true)?.0)?;
    check(
        "median",
        std::slice::from_ref(&x),
        x.median_dim(1, false)?.0,
    )?;
    for (name, mode) in [
        ("linear", Q::Linear),
        ("lower", Q::Lower),
        ("higher", Q::Higher),
        ("midpoint", Q::Midpoint),
        ("nearest", Q::Nearest),
    ] {
        check(
            &format!("quantile_{name}"),
            std::slice::from_ref(&x),
            x.quantiles(&[0.1, 0.5, 0.8], Some(1), false, mode, false)?,
        )?;
    }
    let f = fixtures();
    for nan in [false, true] {
        let x = Tensor::parameter(vec![f64::NAN, 2., 1., 1., 3., 4., f64::NAN, 6.], vec![2, 4])?;
        let (y, i) = if nan {
            x.nanmedian_dim(1, false)?
        } else {
            x.median_dim(1, false)?
        };
        let name = if nan { "nanmedian_nan" } else { "median_nan" };
        close(&y.data(), &f[&*format!("{name}.value")], 1e-12);
        close(&i.data(), &f[&*format!("{name}.indices")], 0.);
        y.sum()?.backward()?;
        close(&x.grad().unwrap(), &f[&*format!("{name}.grad")], 1e-12);
    }
    for (name, mode) in [
        ("linear", Q::Linear),
        ("nearest", Q::Nearest),
        ("midpoint", Q::Midpoint),
    ] {
        let x = Tensor::parameter(vec![f64::NAN, 2., 1., 1., 3., 4., f64::NAN, 6.], vec![2, 4])?;
        let y = x.nanquantile(0.6, Some(1), false, mode)?;
        close(&y.data(), &f[&*format!("nanquantile_{name}.value")], 1e-12);
        y.sum()?.backward()?;
        close(
            &x.grad().unwrap(),
            &f[&*format!("nanquantile_{name}.grad")],
            1e-12,
        );
    }
    Ok(())
}
#[test]
fn covariance_correlation_and_trainable_weights_match_pytorch() -> Result<()> {
    let x = leaf(&[3, 6], 0.4)?;
    let a = Tensor::parameter(vec![0.4, 0.8, 1.2, 0.7, 1.8, 0.9], vec![6])?;
    let f = Tensor::from_i64(vec![1, 2, 1, 3, 2, 1], vec![6])?;
    check("cov", std::slice::from_ref(&x), x.cov(1, None, None)?)?;
    check(
        "weighted_cov",
        &[x.clone(), a.clone()],
        x.cov(1, Some(&f), Some(&a))?,
    )?;
    check("corrcoef", std::slice::from_ref(&x), x.corrcoef()?)?;
    assert!(x.cov(1, None, Some(&Tensor::zeros(&[6])?)).is_err());
    Ok(())
}
#[test]
fn unique_logical_counts_and_weighted_bincount_have_explicit_contracts() -> Result<()> {
    let x = Tensor::from_i64(vec![3, 1, 3, 2, 2, 1, 4], vec![7])?;
    let f = fixtures();
    for consecutive in [false, true] {
        let r = if consecutive {
            x.unique_consecutive()?
        } else {
            x.unique()?
        };
        let p = if consecutive { "consecutive" } else { "unique" };
        close(&r.values.data(), &f[&*format!("{p}.values")], 0.);
        close(&r.inverse.data(), &f[&*format!("{p}.inverse")], 0.);
        close(&r.counts.data(), &f[&*format!("{p}.counts")], 0.);
    }
    let weights = Tensor::parameter(vec![0.5; 7], vec![7])?;
    let counts = x.bincount(Some(&weights), 6)?;
    counts.square()?.sum()?.backward()?;
    assert_eq!(weights.grad().unwrap(), [2., 2., 2., 2., 2., 2., 1.]);
    let grad = Tensor::parameter(vec![1., 2., 1.], vec![3])?;
    assert!(grad.unique()?.values.sum()?.backward().is_err());
    let mask = Tensor::new(vec![0., 1., f64::NAN, 0., 2., 3.], vec![2, 3])?;
    assert_eq!(mask.count_nonzero(&[1], false)?.data_i64()?, [2, 2]);
    assert_eq!(
        mask.all_dims(&[0], false)?.data_bool()?,
        [false, true, true]
    );
    assert_eq!(mask.any()?.data_bool()?, [true]);
    Ok(())
}
#[test]
fn integer_precision_float32_empty_scalar_nan_and_error_edges() -> Result<()> {
    let x = Tensor::from_i64(
        vec![(1_i64 << 53) + 3, 1_i64 << 53, (1_i64 << 53) + 1],
        vec![3],
    )?;
    assert_eq!(
        x.sort(0, false)?.0.data_i64()?,
        [1_i64 << 53, (1_i64 << 53) + 1, (1_i64 << 53) + 3]
    );
    assert_eq!(x.argmin(0, false)?.data_i64()?, [1]);
    assert_eq!(x.median()?.data_i64()?, [(1_i64 << 53) + 1]);
    let f = Tensor::new_with_dtype(vec![1., 1., 1., 1.], vec![2, 2], DType::F32)?;
    f.set_requires_grad(true)?;
    let std = f.std_dims(&[0, 1], 0, false)?;
    assert_eq!(std.dtype(), DType::F32);
    assert_eq!(std.hessian(&f)?.data(), vec![0.; 16]);
    let empty = Tensor::new(vec![], vec![0, 1, usize::MAX, 2])?;
    assert_eq!(empty.sort(1, false)?.0.shape(), empty.shape());
    assert_eq!(empty.argmin(1, false)?.shape(), [0, usize::MAX, 2]);
    assert_eq!(empty.median_dim(1, false)?.0.shape(), [0, usize::MAX, 2]);
    assert_eq!(empty.sum_dims(&[1], false)?.shape(), [0, usize::MAX, 2]);
    assert_eq!(empty.cumprod(1)?.shape(), empty.shape());
    let scalar = Tensor::scalar(3.);
    assert!(
        scalar
            .quantile(0.5, None, true, Q::Linear)?
            .shape()
            .is_empty()
    );
    assert_eq!(scalar.sum_dims(&[], false)?.item()?, 3.);
    let nan = Tensor::parameter(vec![f64::NAN, f64::NAN], vec![2])?;
    nan.median()?.backward()?;
    assert_eq!(nan.grad().unwrap(), [0.5, 0.5]);
    assert!(f.quantile(1.1, None, false, Q::Linear).is_err());
    assert!(
        Tensor::zeros(&[0])?
            .quantile(0.5, None, false, Q::Linear)
            .is_err()
    );
    Ok(())
}

#[test]
fn cumulative_extrema_and_tied_extrema_have_registered_graph_rules() -> Result<()> {
    let x = leaf(&[2, 5], 0.4)?;
    check("cummax", std::slice::from_ref(&x), x.cummax(1)?.0)?;
    check("cummin", std::slice::from_ref(&x), x.cummin(1)?.0)?;
    check("amax", std::slice::from_ref(&x), x.amax(1, false)?)?;
    check("amin", std::slice::from_ref(&x), x.amin(1, false)?)?;
    let tied = Tensor::parameter(vec![2., 2., 1., 2.], vec![4])?;
    assert_eq!(tied.cummax(0)?.1.data_i64()?, [0, 1, 1, 3]);
    tied.amax(0, false)?.backward()?;
    close(
        &tied.grad().unwrap(),
        &[1.0 / 3., 1.0 / 3., 0., 1.0 / 3.],
        1e-13,
    );
    let (lo, hi) = tied.aminmax(None, true)?;
    assert_eq!(lo.shape(), [1]);
    assert_eq!(lo.item()?, 1.);
    assert_eq!(hi.item()?, 2.);
    let inf = Tensor::new(vec![1., f64::INFINITY], vec![2])?;
    assert_eq!(
        inf.quantile(1., None, false, Q::Lower)?.item()?,
        f64::INFINITY
    );
    assert!(inf.quantile(0.5, None, false, Q::Linear)?.item()?.is_nan());
    Ok(())
}
