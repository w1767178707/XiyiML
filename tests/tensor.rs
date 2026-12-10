use xiyiml::{Result, Tensor, no_grad};

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
            "index {i}: {a} != {b}"
        );
    }
}

fn gradcheck(x: &Tensor, f: impl Fn() -> Result<Tensor>) -> Result<()> {
    x.zero_grad();
    f()?.backward()?;
    let analytic = x.grad().unwrap();
    let original = x.data();
    let mut numeric = vec![0.0; original.len()];
    for i in 0..original.len() {
        let mut plus = original.clone();
        plus[i] += 1e-5;
        x.assign(&plus)?;
        let yp = no_grad(&f)?.item()?;
        plus[i] -= 2e-5;
        x.assign(&plus)?;
        let ym = no_grad(&f)?.item()?;
        numeric[i] = (yp - ym) / 2e-5;
    }
    x.assign(&original)?;
    close(&analytic, &numeric, 1e-6);
    Ok(())
}

#[test]
fn shapes_and_errors() -> Result<()> {
    assert!(Tensor::new(vec![1.0], vec![2]).is_err());
    assert_eq!(Tensor::zeros(&[0])?.numel(), 0);
    assert!(Tensor::zeros(&[usize::MAX, 2]).is_err());
    assert_eq!(Tensor::scalar(3.0).shape(), Vec::<usize>::new());
    assert!(Tensor::ones(&[2, 3])?.reshape(&[5]).is_err());
    assert!(Tensor::ones(&[2])?.add(&Tensor::ones(&[3])?).is_err());
    assert!(Tensor::ones(&[2, 3])?.permute(&[0, 0]).is_err());
    assert!(Tensor::ones(&[2, 3])?.narrow(1, usize::MAX, 2).is_err());
    assert!(
        Tensor::ones(&[2, 3])?
            .matmul(&Tensor::ones(&[2, 3])?)
            .is_err()
    );
    Ok(())
}

#[test]
fn shared_graph_and_repeated_backward() -> Result<()> {
    let x = Tensor::parameter(vec![2.0, 3.0], vec![2])?;
    let a = x.mul(&x)?;
    let y = a.add(&a)?.sum()?;
    y.backward()?;
    close(&x.grad().unwrap(), &[8.0, 12.0], 1e-12);
    y.backward()?;
    close(&x.grad().unwrap(), &[16.0, 24.0], 1e-12);
    x.zero_grad();
    y.backward()?;
    close(&x.grad().unwrap(), &[8.0, 12.0], 1e-12);
    Ok(())
}

#[test]
fn diamond_graph_and_vector_jacobian() -> Result<()> {
    let x = Tensor::parameter(vec![2.0, 3.0], vec![2])?;
    let a = x.powf(2.0)?;
    let b = a.scale(3.0)?;
    let c = a.mul(&x)?;
    b.add(&c)?.backward_with_grad(&[1.0, 2.0])?;
    close(&x.grad().unwrap(), &[24.0, 90.0], 1e-12);
    Ok(())
}

#[test]
fn versioning_prevents_stale_backward() -> Result<()> {
    let x = Tensor::parameter(vec![2.0], vec![1])?;
    let c = Tensor::scalar(3.0);
    let y = x.mul(&c)?.sum()?;
    c.assign(&[4.0])?;
    assert!(y.backward().is_err());
    assert!(x.grad().is_none());
    let y = x.powf(2.0)?.sum()?;
    x.assign(&[1.0])?;
    assert!(y.backward().is_err());
    assert!(y.assign(&[1.0]).is_err());
    Ok(())
}

#[test]
fn inference_and_detach() -> Result<()> {
    let x = Tensor::parameter(vec![2.0], vec![1])?;
    let y = no_grad(|| x.powf(2.0))?;
    assert!(!y.requires_grad());
    assert!(y.backward().is_err());
    let z = no_grad(|| no_grad(|| x.scale(2.0)))?;
    assert!(!z.requires_grad());
    assert!(x.scale(3.0)?.requires_grad());
    let d = x.detach();
    d.assign(&[7.0])?;
    assert_eq!(x.data(), vec![7.0]);
    let _ = std::panic::catch_unwind(|| no_grad(|| panic!("restore tracking")));
    assert!(x.powf(2.0)?.requires_grad());
    Ok(())
}

#[test]
fn broadcast_gradients_and_reductions() -> Result<()> {
    let x = Tensor::parameter(vec![0.3, 0.7, 1.1, 1.3, 1.7, 2.1], vec![2, 1, 3])?;
    let b = Tensor::parameter(vec![0.9, 1.2, 1.5, 1.8], vec![1, 4, 1])?;
    let f = || {
        x.mul(&b)?
            .div(&b.add_scalar(0.5)?)?
            .sub(&b)?
            .powf(2.0)?
            .mean()
    };
    gradcheck(&x, f)?;
    gradcheck(&b, f)?;
    let a = Tensor::parameter((1..=24).map(f64::from).collect(), vec![2, 3, 4])?;
    gradcheck(&a, || a.mean_axis(1, false)?.powf(2.0)?.sum())?;
    gradcheck(&a, || a.sum_axis(2, true)?.mean_axis(0, false)?.sum())?;
    Ok(())
}

#[test]
fn unary_derivatives() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, 0.7, 1.2, 1.9], vec![2, 2])?;
    gradcheck(&x, || x.exp()?.log()?.sqrt()?.mean())?;
    gradcheck(&x, || x.tanh()?.sigmoid()?.relu()?.gelu()?.silu()?.sum())?;
    gradcheck(&x, || x.powf(-1.5)?.mean())?;
    gradcheck(&x, || x.abs()?.neg()?.sum())?;
    Tensor::parameter(vec![0.0], vec![1])?
        .powf(0.0)?
        .backward()?;
    Ok(())
}

#[test]
fn batched_matmul_broadcast_gradients() -> Result<()> {
    let a = Tensor::parameter(
        (0..12).map(|i| f64::from(i) * 0.1 - 0.4).collect(),
        vec![2, 1, 2, 3],
    )?;
    let b = Tensor::parameter(
        (0..24).map(|i| f64::from(i) * 0.03 - 0.2).collect(),
        vec![1, 4, 3, 2],
    )?;
    assert_eq!(a.matmul(&b)?.shape(), vec![2, 4, 2, 2]);
    let f = || a.matmul(&b)?.powf(2.0)?.mean();
    gradcheck(&a, f)?;
    gradcheck(&b, f)?;
    let out = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3])?
        .matmul(&Tensor::new(vec![7., 8., 9., 10., 11., 12.], vec![3, 2])?)?;
    close(&out.data(), &[58., 64., 139., 154.], 1e-12);
    Ok(())
}

#[test]
fn transforms_concat_and_gather() -> Result<()> {
    let x = Tensor::parameter((1..=12).map(|v| f64::from(v) * 0.1).collect(), vec![3, 4])?;
    gradcheck(&x, || {
        x.transpose(0, 1)?
            .reshape(&[2, 2, 3])?
            .permute(&[2, 0, 1])?
            .powf(2.0)?
            .mean()
    })?;
    gradcheck(&x, || {
        x.gather_rows(&[2, 0, 2])?.narrow(1, 1, 2)?.powf(2.0)?.sum()
    })?;
    gradcheck(&x, || {
        Tensor::concat(&[x.clone(), x.scale(2.0)?], 1)?
            .powf(2.0)?
            .sum()
    })?;
    gradcheck(&x, || Tensor::stack(&[x.clone(), x.clone()], 1)?.sum())?;
    Ok(())
}

#[test]
fn stable_softmax_all_axes() -> Result<()> {
    let x = Tensor::parameter(
        vec![0.2, 0.3, -0.4, 0.5, 1.2, -0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
        vec![2, 3, 2],
    )?;
    for axis in 0..3 {
        gradcheck(&x, || x.softmax(axis)?.powf(2.0)?.sum())?;
        gradcheck(&x, || x.log_softmax(axis)?.powf(2.0)?.sum())?;
        close(
            &x.softmax(axis)?.sum_axis(axis, false)?.data(),
            &vec![1.0; x.numel() / x.shape()[axis]],
            1e-12,
        );
    }
    let z = Tensor::new(vec![1000., 1001., 999., -1000., -999., -1001.], vec![2, 3])?;
    assert!(z.softmax(1)?.data().iter().all(|v| v.is_finite()));
    assert!(z.log_softmax(1)?.data().iter().all(|v| v.is_finite()));
    assert_eq!(z.argmax(1)?, vec![1, 1]);
    Ok(())
}

#[test]
fn bad_custom_kernel_is_transactional() -> Result<()> {
    let x = Tensor::parameter(vec![1., 2.], vec![2])?;
    let y = Tensor::operation(vec![3.], vec![], vec![x.clone()], |_| Ok(vec![vec![1.]]))?;
    assert!(y.backward().is_err());
    assert!(x.grad().is_none());
    assert!(y.grad().is_none());
    Ok(())
}

#[test]
fn finite_means_do_not_overflow_when_sums_do() -> Result<()> {
    let x = Tensor::parameter(vec![1e308; 4], vec![2, 2])?;
    assert!(!x.sum()?.item()?.is_finite());
    let mean = x.mean()?;
    close(&mean.data(), &[1e308], 1e-14);
    assert!(mean.item()?.is_finite());
    for axis in 0..2 {
        let values = x.mean_axis(axis, false)?.data();
        assert!(values.iter().all(|v| v.is_finite()));
        close(&values, &[1e308, 1e308], 1e-14);
    }
    mean.backward()?;
    close(&x.grad().unwrap(), &[0.25; 4], 1e-14);
    let tiny = f64::from_bits(2);
    let subnormal = Tensor::new(vec![tiny; 4], vec![2, 2])?;
    assert_eq!(subnormal.mean()?.item()?.to_bits(), tiny.to_bits());
    assert_eq!(subnormal.mean_axis(0, false)?.data(), vec![tiny; 2]);
    Ok(())
}

#[test]
fn deep_graph_uses_iterative_backward() -> Result<()> {
    let x = Tensor::parameter(vec![1.0], vec![])?;
    let mut out = x.clone();
    for _ in 0..20_000 {
        out = out.add_scalar(0.001)?;
    }
    out.backward()?;
    close(&x.grad().unwrap(), &[1.0], 1e-12);
    drop(out); // Graph destruction must also avoid recursive stack growth.
    Ok(())
}
