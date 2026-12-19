use xiyiml::{
    DType, Result, Tensor,
    loss::{self, BinaryCrossEntropyOptions, Reduction},
    no_grad,
};

fn parameter(data: &[f32], shape: &[usize]) -> Result<Tensor> {
    let t = Tensor::from_f32_values(data.to_vec(), shape.to_vec())?;
    t.set_requires_grad(true)?;
    Ok(t)
}

#[test]
fn f32_regression_matches_broadcast_path_and_its_rounding() -> Result<()> {
    let x = parameter(
        &[-1., 1., 0., -0., 2.25, -6.87, 0.375, 0.35],
        [1, 2, 4].as_slice(),
    )?;
    let y = parameter(&[0., 0., 0., 0., 2., 0.25, 0.91, -0.8], &[1, 2, 4])?;
    let inputs = [x.clone(), y.clone()];
    for reduction in [
        Reduction::None,
        Reduction::Sum,
        Reduction::Mean,
        Reduction::BatchMean,
    ] {
        for index in 0..5 {
            let loss = |target: &Tensor| match index {
                0 => loss::mae_with_reduction(&x, target, reduction),
                1 => loss::smooth_l1_loss(&x, target, 0., reduction),
                2 => loss::smooth_l1_loss(&x, target, 0.71, reduction),
                3 => loss::huber_loss(&x, target, 0.71, reduction),
                _ => loss::huber_loss(&x, target, 1., reduction),
            };
            let direct = loss(&y)?;
            let broadcast = loss(&y.reshape(&[2, 4])?)?;
            assert_eq!(direct.data(), broadcast.data());
            assert_eq!(direct.shape(), broadcast.shape());
            assert_eq!(direct.dtype(), DType::F32);
            let seed = Tensor::full(&direct.shape(), 0.731, DType::F32)?;
            for graph in [false, true] {
                let a = direct.gradients(&inputs, Some(&seed), graph)?;
                let b = broadcast.gradients(&inputs, Some(&seed), graph)?;
                for i in 0..2 {
                    assert_eq!(a[i].data(), b[i].data(), "{index} {reduction:?} {graph}");
                }
                if graph && index >= 2 {
                    let h = a[0].sum()?.gradients(&inputs, None, false)?;
                    let reference = b[0].sum()?.gradients(&inputs, None, false)?;
                    for i in 0..2 {
                        assert_eq!(h[i].data(), reference[i].data());
                    }
                }
            }
            direct.backward_with_grad(&seed.data())?;
            let actual = [x.grad(), y.grad()];
            x.zero_grad();
            y.zero_grad();
            broadcast.backward_with_grad(&seed.data())?;
            assert_eq!(actual, [x.grad(), y.grad()]);
            x.zero_grad();
            y.zero_grad();
        }
    }
    Ok(())
}

#[test]
fn f32_boundaries_noncontiguous_and_stale_targets() -> Result<()> {
    let x = parameter(&[-1., 0., 1., 0.5], &[2, 2])?;
    let y = Tensor::full(&[2, 2], 0., DType::F32)?;
    let loss = loss::huber_loss(&x.transpose(0, 1)?, &y, 1., Reduction::Sum)?;
    let args = std::slice::from_ref(&x);
    let dx = loss.gradients(args, None, true)?;
    assert_eq!(dx[0].data(), [-1., 0., 1., 0.5]);
    assert_eq!(
        dx[0].sum()?.gradients(args, None, false)?[0].data(),
        [0., 1., 0., 1.]
    );
    assert!(!no_grad(|| loss::mae(&x, &y))?.requires_grad());
    y.assign(&[0.; 4])?;
    assert!(loss.backward().is_err());
    let empty = parameter(&[], &[0, 4])?;
    let v = loss::huber_loss(&empty, &empty, 1., Reduction::Mean)?;
    assert!(v.item()?.is_nan());
    v.backward()?;
    assert_eq!(empty.grad(), Some(vec![]));
    let bad = Tensor::full(&[2, 2], f64::INFINITY, DType::F32)?;
    assert!(loss::smooth_l1_loss(&x, &bad, 1., Reduction::Mean).is_err());
    let extreme = parameter(&[f32::MAX], &[1])?;
    let scalar = loss::huber_loss(&extreme, &extreme.neg()?, 1., Reduction::Mean)?;
    assert!(scalar.item()?.is_infinite());
    scalar.backward()?;
    assert_eq!(extreme.grad(), Some(vec![2.]));
    Ok(())
}

#[test]
fn binary_logits_support_target_cross_derivatives_and_stable_tails() -> Result<()> {
    let x = Tensor::parameter(vec![-0.3, 0., 0.8, 40.], [2, 2])?;
    let y = Tensor::parameter(vec![0., 0.7, 0.2, 1.], [2, 2])?;
    let inputs = [x.clone(), y.clone()];
    let opts = BinaryCrossEntropyOptions {
        weight: Some(Tensor::new(vec![0.5, 2.], [2, 1])?),
        pos_weight: Some(Tensor::new(vec![2., 3.], [2])?),
        ..Default::default()
    };
    for weighted in [false, true] {
        let v = if weighted {
            loss::binary_cross_entropy_with_logits_options(&x, &y, &opts)?
        } else {
            loss::binary_cross_entropy_with_logits(&x, &y)?
        };
        let g = v.gradients(&inputs, None, true)?;
        let h = g[0].sum()?.gradients(&inputs, None, false)?;
        let target = g[1].sum()?.gradients_with_zeros(&inputs, None, false)?;
        v.backward()?;
        assert!(x.grad().unwrap()[3] < 0.);
        for i in 0..4 {
            let w = if weighted { [0.5, 2.][i / 2] } else { 1. };
            let pos = if weighted { [2., 3.][i % 2] } else { 1. };
            let a = 1. / (1. + (-x.data()[i]).exp());
            let b = 1. / (1. + x.data()[i].exp());
            let label = y.data()[i];
            let curvature = w * ((1. - label) + pos * label) * a * b / 4.;
            let mixed = -w * (a + pos * b) / 4.;
            assert!((h[0].data()[i] - curvature).abs() < 1e-13);
            assert!((h[1].data()[i] - mixed).abs() < 1e-13);
            assert!((target[0].data()[i] - mixed).abs() < 1e-13);
            assert_eq!(target[1].data()[i], 0.);
        }
        x.zero_grad();
        y.zero_grad();
    }
    Ok(())
}

#[test]
fn f32_bce_options_mean_matches_unreduced_forward_and_both_gradients() -> Result<()> {
    let x = parameter(&[-0.72, -0.3, 0.5, 1.4, 2.7, -2.2], &[2, 3])?;
    let y = parameter(&[0.2, 1., 0., 1., 0.5, 0.8], &[2, 3])?;
    let mut options = BinaryCrossEntropyOptions::default();
    let mean = loss::binary_cross_entropy_with_logits_options(&x, &y, &options)?;
    options.reduction = Reduction::None;
    let raw = loss::binary_cross_entropy_with_logits_options(&x, &y, &options)?.mean()?;
    assert_eq!(mean.data(), raw.data());
    for graph in [false, true] {
        let inputs = [x.clone(), y.clone()];
        for (a, b) in mean
            .gradients(&inputs, None, graph)?
            .iter()
            .zip(raw.gradients(&inputs, None, graph)?)
        {
            assert_eq!(a.data(), b.data());
        }
    }
    Ok(())
}
