use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, OptimizerKey, StepOutcome},
    optim::{
        GradientStats, Optimizer, Sgd, clip_grad_norm, clip_grad_value, clip_grads_with_norm,
        get_total_norm, gradient_stats, gradients_are_finite, total_grad_norm,
    },
};

fn reference(key: &str) -> Vec<f64> {
    include_str!("fixtures/gradient_utils_cpu.txt")
        .lines()
        .filter_map(|line| line.split_once('|'))
        .find(|(name, _)| *name == key)
        .unwrap()
        .1
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}

fn close(x: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(x.len(), expected.len());
    for (&a, &b) in x.iter().zip(expected) {
        assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{a} != {b}");
    }
}

#[test]
fn torch_ordered_norm_and_clipping_match_for_two_float_types() -> Result<()> {
    for (dtype, name, tol) in [
        (DType::F64, "float64", 2e-14),
        (DType::F32, "float32", 2e-6),
    ] {
        let a = Tensor::parameter(vec![0.; 2], [2])?;
        let b = Tensor::parameter(vec![0.; 3], [3])?;
        a.to_dtype_in_place(dtype)?;
        b.to_dtype_in_place(dtype)?;
        let unused = Tensor::parameter(vec![0.], [1])?;
        let params = [a.clone(), unused.clone(), b.clone(), a.clone()];
        let (av, bv) = (vec![1.5, -2.75], vec![0.25, -0.875, 3.125]);
        let values = [
            Tensor::new_with_dtype(av.clone(), [2], dtype)?,
            Tensor::new_with_dtype(bv.clone(), [3], dtype)?,
        ];
        let gradients = || [a.grad().unwrap(), b.grad().unwrap()].concat();
        for (label, order) in [
            ("zero", 0.),
            ("one", 1.),
            ("two", 2.),
            ("fraction", 0.5),
            ("negative", -2.),
            ("max", f64::INFINITY),
            ("min", f64::NEG_INFINITY),
        ] {
            a.set_grad(av.clone())?;
            b.set_grad(bv.clone())?;
            let expected = reference(&format!("{name}.{label}"));
            close(
                &[get_total_norm(&values, order, true)?],
                &expected[..1],
                tol,
            );
            close(
                &[total_grad_norm(&params, order, true)?],
                &expected[..1],
                tol,
            );
            close(
                &[clip_grad_norm(&params, 0.125, order, true)?],
                &expected[..1],
                tol,
            );
            close(&gradients(), &expected[1..], tol);
        }
        clip_grads_with_norm(&params, 0.25, 1.5)?;
        close(&gradients(), &reference(&format!("{name}.prescaled")), tol);
        clip_grad_value(&params, 0.015625)?;
        close(&gradients(), &reference(&format!("{name}.value")), tol);
        assert!(unused.grad().is_none());
    }
    Ok(())
}

#[test]
fn norm_treats_missing_empty_and_zero_order_separately() -> Result<()> {
    let a = Tensor::parameter(vec![], [0])?;
    let b = Tensor::parameter(vec![1.; 2], [2])?;
    let ps = [a.clone(), b.clone()];
    for order in [0., f64::INFINITY, -0.5] {
        assert_eq!(total_grad_norm(&ps, order, true)?, 0.);
    }
    a.set_grad(vec![])?;
    assert_eq!(total_grad_norm(&ps, 2., true)?, 0.);
    for order in [f64::INFINITY, f64::NEG_INFINITY, -0.5] {
        assert!(total_grad_norm(&ps, order, true).is_err());
    }
    b.set_grad(vec![-0., 0.])?;
    assert_eq!(total_grad_norm(&ps, 0., true)?, 0.);
    b.set_grad(vec![f64::NAN, 0.])?;
    assert_eq!(total_grad_norm(&ps, 0., true)?, 1.);
    assert_eq!(get_total_norm(&[b.clone(), b], 0., true)?, 2.);
    assert!(get_total_norm(&[], f64::NAN, false).is_err());
    assert!(get_total_norm(&[Tensor::from_i64(vec![1], [1])?], 2., false).is_err());
    Ok(())
}

#[test]
fn norm_handles_strided_inputs_and_extreme_magnitudes() -> Result<()> {
    let noncontiguous = Tensor::new(vec![100., 3., 90., 4.], [2, 2])?.narrow(1, 1, 1)?;
    assert_eq!(get_total_norm(&[noncontiguous], 2., true)?, 5.);
    for magnitude in [1e-300, 1e300] {
        let p = Tensor::parameter(vec![0., 0.], [2])?;
        p.set_grad(vec![magnitude, magnitude])?;
        close(
            &[total_grad_norm(std::slice::from_ref(&p), 2., true)? / magnitude],
            &[2f64.sqrt()],
            1e-15,
        );
        close(
            &[total_grad_norm(&[p], -2., true)? / magnitude],
            &[1. / 2f64.sqrt()],
            1e-15,
        );
    }
    Ok(())
}

#[test]
fn nonfinite_policy_and_stats_preserve_missing_gradients_and_versions() -> Result<()> {
    let a = Tensor::parameter(vec![1.; 2], [2])?;
    let b = Tensor::parameter(vec![2.; 3], [3])?;
    let missing = Tensor::parameter(vec![0.], [1])?;
    let ps = [a.clone(), b.clone(), missing, a.clone()];
    a.set_grad(vec![1., -0.])?;
    b.set_grad(vec![f64::NAN, f64::INFINITY, -2.])?;
    let version = a.version();
    assert_eq!(
        gradient_stats(&ps),
        GradientStats {
            tensors_with_grad: 2,
            tensors_without_grad: 1,
            elements: 5,
            zeros: 1,
            nonfinite: 2,
            max_abs_finite: 2.
        }
    );
    assert!(!gradients_are_finite(&ps));
    assert!(clip_grad_norm(&ps, 0.2, 2., true).is_err());
    assert_eq!(a.grad().unwrap(), [1., 0.]);
    assert!(clip_grads_with_norm(&ps, 1., -1.).is_err());
    assert!(clip_grad_norm(&ps, -1., 2., false).is_err());
    assert!(clip_grad_value(&ps, f64::NAN).is_err());
    assert_eq!(a.grad().unwrap(), [1., 0.]);
    clip_grad_value(&ps, 1.5)?;
    assert!(b.grad().unwrap()[0].is_nan());
    assert_eq!(&b.grad().unwrap()[1..], &[1.5, -1.5]);
    assert!(clip_grad_norm(&ps, 1., 2., false)?.is_nan());
    assert!(a.grad().unwrap().iter().all(|v| v.is_nan()));
    assert_eq!(a.version(), version);
    b.set_grad(vec![0., f64::INFINITY, 3.])?;
    a.zero_grad();
    assert_eq!(clip_grad_norm(&ps, 1., 1., false)?, f64::INFINITY);
    let g = b.grad().unwrap();
    assert!(g[1].is_nan());
    assert_eq!([g[0], g[2]], [0., 0.]);
    Ok(())
}

#[test]
fn optimizer_clipping_keeps_its_exact_legacy_coefficient_and_atomic_errors() -> Result<()> {
    let a = Tensor::parameter(vec![1.], [1])?;
    let b = Tensor::parameter(vec![0.], [1])?;
    let mut opt = Sgd::new(vec![a.clone(), b.clone()], 0.1)?;
    a.set_grad(vec![3.])?;
    b.set_grad(vec![4.])?;
    assert_eq!(opt.clip_grad_norm(2.5)?, 5.);
    assert_eq!(a.grad().unwrap(), [1.5]);
    assert_eq!(b.grad().unwrap(), [2.]);
    b.set_grad(vec![f64::NAN])?;
    assert!(opt.clip_grad_value(0.1).is_err());
    assert_eq!(a.grad().unwrap(), [1.5]);
    b.zero_grad();
    b.set_requires_grad(false)?;
    assert!(opt.clip_grad_norm(0.1).is_err());
    assert_eq!(a.grad().unwrap(), [1.5]);
    Ok(())
}

#[test]
fn scaler_unscale_is_atomic_and_rechecks_manual_edits_before_step() -> Result<()> {
    let a = Tensor::parameter(vec![0.], [1])?;
    let b = Tensor::parameter(vec![0.], [1])?;
    a.to_dtype_in_place(DType::F32)?;
    b.to_dtype_in_place(DType::F16)?;
    let mut opt = Sgd::new(vec![a.clone(), b.clone()], 0.1)?;
    let key = OptimizerKey::new();
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 5.,
        ..Default::default()
    })?;
    a.set_grad(vec![2.25])?;
    b.set_grad(vec![7.])?;
    assert!(scaler.unscale(&mut opt, key).is_err());
    assert_eq!(a.grad().unwrap(), [2.25]);
    assert_eq!(scaler.found_nonfinite(key), None);
    b.zero_grad();
    scaler.unscale(&mut opt, key)?;
    assert_eq!(a.grad().unwrap(), [2.25 / 5.]);
    assert_eq!(scaler.found_nonfinite(key), Some(false));
    a.set_grad(vec![f64::NAN])?;
    assert_eq!(scaler.step(&mut opt, key)?, StepOutcome::SkippedNonFinite);
    assert_eq!(scaler.found_nonfinite(key), Some(true));
    assert_eq!(a.data(), [0.]);
    scaler.update()?;
    assert_eq!(scaler.found_nonfinite(key), None);
    assert_eq!(scaler.get_scale(), 2.5);
    let bytes = scaler.to_bytes()?;
    assert_eq!(
        GradScaler::from_bytes(&bytes)?.state_dict()?,
        scaler.state_dict()?
    );
    Ok(())
}
