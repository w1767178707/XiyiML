use xiyiml::{
    DType, Result, Tensor,
    autograd::{module_vjp, seeded_gradients},
    nn::{BatchNorm1d, Dropout, ForwardGraph, Module, RegressionLoss},
    no_grad,
};

fn squared_graph(residual_output: bool) -> Result<ForwardGraph<'static>> {
    ForwardGraph::build_multi(2, |g, x| {
        let d = g.sub(x[0], x[1])?;
        let s = g.square(d)?;
        let flat = g.reshape(s, &[-1])?;
        let loss = g.mean_dim(flat, -1, false)?;
        Ok(if residual_output {
            vec![loss, d]
        } else {
            vec![loss]
        })
    })
}

#[test]
fn rejected_vjp_preserves_registered_buffers_and_dropout_stream() -> Result<()> {
    let bn = BatchNorm1d::new(2, 1e-5, 0.1)?;
    let drop = Dropout::new(0.25, 87)?;
    let graph = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &bn)?;
        g.apply(y, &drop)
    })?;
    let x = Tensor::new(vec![1., 2., 3., 4.], [2, 2])?;
    let rng = drop.rng_states();
    let version = bn.num_batches_tracked.version();
    let discrete = Tensor::from_i64(vec![1; 4], vec![2, 2])?;
    assert!(module_vjp(&graph, &[&x], &[]).is_err());
    assert!(module_vjp(&graph, &[&x], &[&discrete]).is_err());
    // Obvious seed errors are rejected before even running BatchNorm.
    assert_eq!(bn.num_batches_tracked.version(), version);
    let wrong = Tensor::ones(&[4])?;
    assert!(module_vjp(&graph, &[&x], &[&wrong]).is_err());
    let broken = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &bn)?;
        let z = g.apply(y, &drop)?;
        g.reshape(z, &[3])
    })?;
    assert!(module_vjp(&broken, &[&x], &[&x]).is_err());
    assert_eq!(bn.running_mean.data(), [0., 0.]);
    assert_eq!(bn.running_var.data(), [1., 1.]);
    assert_eq!(bn.num_batches_tracked.data_i64()?, [0]);
    assert_eq!(drop.rng_states(), rng);
    module_vjp(&graph, &[&x], &[&x])?;
    assert_eq!(bn.num_batches_tracked.data_i64()?, [1]);
    assert_ne!(drop.rng_states(), rng);
    Ok(())
}

#[test]
fn shared_ports_multiple_roots_unused_and_detached() -> Result<()> {
    let g = ForwardGraph::build_multi(3, |g, x| {
        let product = g.mul(x[0], x[1])?;
        let stopped = g.detach(product)?;
        Ok(vec![product, x[1], product, stopped])
    })?;
    let x = Tensor::full(&[2], 2., DType::F32)?;
    let y = Tensor::full(&[2], 3., DType::F32)?;
    let z = Tensor::from_i64(vec![0, 1], vec![2])?;
    x.set_requires_grad(true)?;
    x.set_grad(vec![4., 5.])?;
    let earlier = x.mul(&y)?.sum()?;
    let out = no_grad(|| module_vjp(&g, &[&x, &y, &z], &[&x, &x, &y, &x]))?;
    assert_eq!(out.inputs[0].as_ref().unwrap().data(), [15.; 2]);
    assert_eq!(out.inputs[1].as_ref().unwrap().data(), [12.; 2]);
    assert!(out.inputs[2].is_none());
    assert!(!y.requires_grad());
    assert_eq!(x.grad().unwrap(), [4., 5.]);
    assert!(out.outputs.iter().all(|v| !v.requires_grad()));
    let same = module_vjp(&g, &[&x, &x, &y], &[&x; 4])?;
    assert_eq!(same.inputs[0].as_ref().unwrap().data(), [8.; 2]);
    assert_eq!(same.inputs[1].as_ref().unwrap().data(), [10.; 2]);
    assert!(same.inputs[2].is_none());
    earlier.backward()?;
    assert_eq!(x.grad().unwrap(), [7., 8.]);
    assert!(seeded_gradients(&out.outputs, &[], &[&x, &x, &x, &z]).is_err());
    assert!(module_vjp(&g, &[&x, &y, &z], &[&y]).is_err());
    Ok(())
}

#[test]
fn squared_error_preserves_exports_broadcast_nonfinite_and_hessian() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::full(&[2, 3], 3., dtype)?;
        let y = Tensor::full(&[2, 3], 1., dtype)?;
        x.set_requires_grad(true)?;
        let plain = squared_graph(false)?;
        let exported = squared_graph(true)?;
        let scalar = plain.forward_multi(&[&x, &y])?.remove(0);
        assert_eq!(scalar.item()?, 4.);
        let first = scalar.gradients(std::slice::from_ref(&x), None, true)?;
        let second = first[0]
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?;
        assert!(second[0].data().iter().all(|v| (v - 1. / 3.).abs() < 1e-6));
        let both = exported.forward_multi(&[&x, &y])?;
        assert_eq!(both[0].item()?, 4.);
        assert_eq!(both[1].data(), [2.; 6]);
        let row = Tensor::full(&[3], 1., dtype)?;
        let s = Tensor::full(&[], 1., dtype)?;
        let grads = module_vjp(&plain, &[&x, &row], &[&s])?;
        assert!(
            grads.inputs[1]
                .as_ref()
                .unwrap()
                .data()
                .iter()
                .all(|v| (v + 4. / 3.).abs() < 1e-6)
        );
        let nan = Tensor::full(&[2, 3], f64::NAN, dtype)?;
        assert!(plain.forward_multi(&[&nan, &y])?[0].item()?.is_nan());
    }
    Ok(())
}

#[test]
fn explicit_regression_checks_hyperparameters_shapes_and_signed_seeds() -> Result<()> {
    use RegressionLoss::*;
    let graph =
        |kind| ForwardGraph::build_multi(2, |g, x| Ok(vec![g.regression_loss(x[0], x[1], kind)?]));
    for bad in [
        Huber(0.),
        Huber(f64::NAN),
        SmoothL1(-1.),
        SmoothL1(f64::INFINITY),
    ] {
        assert!(graph(bad).is_err());
    }
    let x = Tensor::new(vec![-2., 0., 0.25, 2.], vec![4])?;
    let y = Tensor::full(&[4], 0., DType::F64)?;
    let seed = Tensor::full(&[], -2., DType::F64)?;
    for (kind, gradient) in [
        (Mse, [2., 0., -0.25, -2.]),
        (Mae, [0.5, 0., -0.5, -0.5]),
        (Huber(0.5), [0.25, 0., -0.125, -0.25]),
        (SmoothL1(0.5), [0.5, 0., -0.25, -0.5]),
        (SmoothL1(0.), [0.5, 0., -0.5, -0.5]),
    ] {
        let g = graph(kind)?;
        assert!(g.forward_multi(&[&x, &seed]).is_err());
        let result = module_vjp(&g, &[&x, &y], &[&seed])?;
        assert_eq!(result.inputs[0].as_ref().unwrap().data(), gradient);
        assert_eq!(
            result.inputs[1].as_ref().unwrap().data(),
            gradient.map(|v| -v)
        );
    }
    Ok(())
}
