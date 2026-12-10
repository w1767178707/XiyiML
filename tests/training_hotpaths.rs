use xiyiml::{
    DType, Result, Tensor, loss,
    optim::{Optimizer, Sgd},
};

#[test]
fn scalar_affine_and_untracked_unary_preserve_strided_rounding_and_gradients() -> Result<()> {
    for dtype in [
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
        DType::I64,
        DType::Bool,
    ] {
        let values = if dtype == DType::Bool {
            vec![0., 1., 0., 1., 0., 1.]
        } else {
            vec![-3., 2., 5., -7., 0., 1.]
        };
        let base = Tensor::new_with_dtype(values, [2, 3], dtype)?;
        let view = base.transpose(0, 1)?.detach();
        let result_dtype = if dtype.is_floating() {
            dtype
        } else {
            DType::F64
        };
        let eval = |f: fn(f64) -> f64| {
            Tensor::new_with_dtype(
                view.data().into_iter().map(f).collect(),
                view.shape(),
                result_dtype,
            )
        };
        assert_eq!(view.scale(-0.37)?.data(), eval(|x| x * -0.37)?.data());
        assert_eq!(view.add_scalar(0.13)?.data(), eval(|x| x + 0.13)?.data());
        assert_eq!(view.tanh()?.data(), eval(f64::tanh)?.data());
        if dtype.is_floating() {
            view.set_requires_grad(true)?;
            let y = view.scale(-0.37)?.add_scalar(0.13)?;
            y.backward_with_grad(&[1.; 6])?;
            assert_eq!(view.grad().unwrap(), vec![-0.37; 6]);
            view.assign(&view.data())?;
            assert!(y.backward_with_grad(&[1.; 6]).is_err());
        }
    }
    Ok(())
}

#[test]
fn typed_writes_update_shared_offsets_and_strides_exactly_once() -> Result<()> {
    for dtype in [
        DType::F64,
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::I64,
        DType::Bool,
    ] {
        let buf = Tensor::full(&[4, 3], 0.0, dtype)?;
        let slice = buf.narrow(0, 1, 2)?.detach();
        let version = buf.version();
        slice.assign(&[0., 1., 0., 1., 0., 1.])?;
        assert_eq!(buf.version(), version + 1);
        assert_eq!(buf.data(), [0., 0., 0., 0., 1., 0., 1., 0., 1., 0., 0., 0.]);
        slice
            .transpose(0, 1)?
            .detach()
            .assign(&[1., 0., 0., 1., 1., 0.])?;
        assert_eq!(buf.data(), [0., 0., 0., 1., 0., 1., 0., 1., 0., 0., 0., 0.]);
        assert_eq!(buf.version(), version + 2);
    }
    let i = Tensor::from_i64(vec![i64::MAX, i64::MIN], vec![2])?;
    let version = i.version();
    assert!(i.assign(&[0.0, f64::INFINITY]).is_err());
    assert_eq!(i.data_i64()?, [i64::MAX, i64::MIN]);
    assert_eq!(i.version(), version);
    Ok(())
}

#[test]
fn late_overlapping_parameter_rejects_whole_optimizer_update() -> Result<()> {
    let a = Tensor::parameter(vec![4.], vec![1])?;
    let root = Tensor::scalar(2.);
    let overlap = root.expand(&[3])?.detach();
    overlap.set_requires_grad(true)?;
    let mut opt = Sgd::new(vec![a.clone(), overlap.clone()], 0.5)?;
    let state = opt.state_dict();
    let versions = (a.version(), root.version());
    a.set_grad(vec![1.])?;
    overlap.set_grad(vec![1., 2., 3.])?;
    assert!(opt.step().is_err());
    assert_eq!((a.version(), root.version()), versions);
    assert_eq!(a.data(), [4.]);
    assert_eq!(opt.state_dict(), state);
    Ok(())
}

#[test]
fn finite_validation_checks_logical_view_and_skips_inactive_weights() -> Result<()> {
    for dtype in [DType::F64, DType::F32, DType::BF16, DType::F16] {
        let x = Tensor::new_with_dtype(vec![f64::NAN, 1., 3., f64::INFINITY], vec![2, 2], dtype)?;
        let valid = x.flatten()?.narrow(0, 1, 2)?.detach();
        let target = Tensor::full(&[2], 0., dtype)?;
        assert_eq!(loss::mse(&valid, &target)?.item()?, 5.);
        assert!(loss::mse(&x, &x).is_err());
        let strided = Tensor::new_with_dtype(
            vec![3., 2., f64::NAN, f64::INFINITY, 1., 4.],
            vec![3, 2],
            dtype,
        )?
        .transpose(0, 1)?
        .narrow(1, 2, 1)?
        .detach();
        strided.set_requires_grad(true)?;
        let mut opt = Sgd::new(vec![strided.clone()], 0.25)?;
        opt.step()?;
        assert_eq!(opt.state_dict().parameter_steps, [0]);
        strided.set_grad(vec![4., 4.])?;
        opt.step()?;
        assert_eq!(strided.data(), [0., 3.]);
    }
    Ok(())
}

#[test]
fn elementwise_index_plans_preserve_integer_values_and_broadcast_adjoints() -> Result<()> {
    let n = (1i64 << 60) + 7;
    let x = Tensor::from_i64(vec![n, n + 1, n + 2, n + 3], vec![2, 2])?;
    let row = Tensor::from_i64(vec![3, -7], vec![1, 2])?;
    assert_eq!(x.sub(&row)?.data_i64()?, [n - 3, n + 8, n - 1, n + 10]);
    let a = Tensor::parameter(vec![1., 2., 3., 4., 5., 6.], vec![2, 1, 3])?;
    let b = Tensor::parameter(vec![2., 3., 4., 5., 6., 7.], vec![1, 2, 3])?;
    let c = Tensor::parameter(vec![0.5, 1., 1.5], vec![3])?;
    let y = a.mul(&b)?.add(&c)?.sum()?;
    let g = y.gradients(&[a.clone(), b.clone(), c.clone()], None, true)?;
    assert_eq!(g[0].data(), [7., 9., 11., 7., 9., 11.]);
    assert_eq!(g[1].data(), [5., 7., 9., 5., 7., 9.]);
    assert_eq!(g[2].data(), [4., 4., 4.]);
    assert_eq!(
        g[0].sum()?
            .gradients(std::slice::from_ref(&b), None, false)?[0]
            .data(),
        [2.; 6]
    );
    Ok(())
}

#[test]
fn plain_sgd_stages_aliases_before_committing_in_parameter_order() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let whole = Tensor::new_with_dtype(vec![4., 8., 16.], vec![3], dtype)?;
        let tail = whole.narrow(0, 1, 2)?.detach();
        let empty = whole.narrow(0, 3, 0)?.detach();
        for p in [&whole, &tail, &empty] {
            p.set_requires_grad(true)?;
        }
        let mut opt = Sgd::new(vec![whole.clone(), tail.clone(), empty.clone()], 0.5)?;
        let mut state = opt.state_dict();
        state.param_groups[0].parameter_indices.reverse();
        opt.load_state_dict(&state)?;
        whole.set_grad(vec![1., 2., 3.])?;
        tail.set_grad(vec![4., 8.])?;
        empty.set_grad(vec![])?;
        let version = whole.version();
        opt.step()?;
        assert_eq!(whole.data(), [3.5, 6., 12.]);
        assert_eq!(tail.data(), [6., 12.]);
        assert_eq!(whole.version(), version + 3);
        assert_eq!(opt.state_dict().parameter_steps, [1; 3]);
        assert_eq!(tail.grad().unwrap(), [4., 8.]);
    }
    Ok(())
}

#[test]
fn plain_sgd_rolls_back_failed_steps_and_rounds_once_to_storage() -> Result<()> {
    let a = Tensor::parameter(vec![3.], vec![1])?;
    let b = Tensor::new_with_dtype(vec![1.], vec![1], DType::F32)?;
    b.set_requires_grad(true)?;
    let mut opt = Sgd::new(vec![a.clone(), b.clone()], 1.)?;
    a.set_grad(vec![1.])?;
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        b.set_grad(vec![bad])?;
        let versions = (a.version(), b.version());
        let state = opt.state_dict();
        assert!(opt.step().is_err());
        assert_eq!(a.data(), [3.]);
        assert_eq!(b.data(), [1.]);
        assert_eq!(versions, (a.version(), b.version()));
        assert_eq!(opt.state_dict(), state);
    }
    let tiny = 2.0f64.powi(-40);
    b.set_grad(vec![1. + tiny])?;
    opt.step()?;
    assert_eq!(b.data(), [-tiny]);
    opt.apply_group_hyperparameters(&[0.5], Some(&[0.8]))?;
    opt.step()?;
    let moments = opt.state_dict().first_moments;
    b.zero_grad();
    opt.apply_group_hyperparameters(&[0.25], Some(&[0.]))?;
    opt.step()?;
    assert_eq!(opt.state_dict().first_moments, moments);
    assert_eq!(opt.state_dict().parameter_steps, [3, 2]);
    b.assign(&[f64::INFINITY])?;
    let state = opt.state_dict();
    let a_version = a.version();
    assert!(opt.step().is_err());
    assert_eq!(a.version(), a_version);
    assert_eq!(opt.state_dict(), state);
    Ok(())
}

#[test]
fn first_gradient_transfer_keeps_fan_in_accumulation_and_signed_zero() -> Result<()> {
    let p = Tensor::parameter(vec![1., 2.], vec![2])?;
    p.backward_with_grad(&[-0., -0.])?;
    assert!(p.grad().unwrap().iter().all(|v| v.to_bits() == 0));
    p.zero_grad();
    let middle = Tensor::operation(vec![0., 0.], vec![2], vec![p.clone()], |g| {
        Ok(vec![g.to_vec()])
    })?;
    middle.retain_grad();
    let total = Tensor::operation(
        vec![0.],
        vec![],
        vec![middle.clone(), middle.clone()],
        |_| Ok(vec![vec![-0., 3.], vec![-0., -2.]]),
    )?;
    for expected in [1., 2.] {
        total.backward()?;
        let g = p.grad().unwrap();
        assert_eq!(g[0].to_bits(), 0);
        assert_eq!(g[1], expected);
        assert_eq!(middle.grad().unwrap(), [0., 1.]);
    }
    Ok(())
}
