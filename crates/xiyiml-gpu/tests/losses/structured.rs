#[test]
#[ignore = "requires hardware Vulkan compute"]
fn pairwise_distance_extreme_orders_share_ties_and_reduce_broadcast_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = upload(&gpu, vec![1., -2., 2., 1., 1., 0.], vec![2, 3])?;
    let y = upload(&gpu, vec![0.; 3], vec![3])?;
    let r = (2_f64 / 3.).sqrt();
    let c = r.powi(3);
    for (p, values, gradients) in [
        (0., [3., 2.], [0.; 6]),
        (Real::INFINITY, [2., 1.], [0., -0.5, 0.5, 0.5, 0.5, 0.]),
        (Real::NEG_INFINITY, [1., 0.], [1., 0., 0., 0., 0., 0.]),
        (-2., [r, 0.], [c, -c / 8., c / 8., 0., 0., 0.]),
    ] {
        let (out, dx, dy) = pairwise_distance(&x, &y, p, 0.)?;
        assert_eq!(out.shape(), [2]);
        assert_eq!(dx.shape(), [2, 3]);
        assert_eq!(dy.shape(), [3]);
        let sum = (0..3).map(|i| -(gradients[i] + gradients[i + 3]));
        let expected = values.into_iter().chain(gradients).chain(sum);
        let result = out
            .to_cpu()?
            .data()
            .into_iter()
            .chain(dx.to_cpu()?.data())
            .chain(dy.to_cpu()?.data());
        for (a, b) in result.zip(expected) {
            assert!((a - b).abs() < TOL, "order {p}, {a} vs {b}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn grouped_mm_matches_cuda_sliced_products_and_vjp() -> Result<()> {
    let gpu = Gpu::new()?;
    let input = |key: &str| {
        let (shape, data) = reference(key);
        upload(&gpu, data, shape)
    };
    for key in ["rows", "cols", "inner", "batch"] {
        let ends = (key != "batch").then_some([2, 2, 5].as_slice());
        let a = input(&format!("{key}_a"))?;
        let b = input(&format!("{key}_b"))?;
        let seed = input(&format!("{key}_dy"))?;
        let before = gpu.transfer_stats();
        let y = a.grouped_mm(&b, ends)?;
        let (da, db) = a.grouped_mm_vjp(&b, ends, &seed)?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                stats.downloaded_bytes,
                stats.uploaded_bytes,
                stats.waits,
                stats.submissions
            ),
            (0, 0, 0, 2)
        );
        check(key, &y)?;
        check(&format!("{key}.0"), &da)?;
        check(&format!("{key}.1"), &db)?;
        assert!(a.grouped_mm(&b, Some(&[2, 1, 4])).is_err());
        assert!(a.grouped_mm(&b, Some(&[2, 3, 20])).is_err());
        assert!(a.grouped_mm(&b, Some(&[])).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn adaptive_log_softmax_routes_rows_and_updates_selected_tails() -> Result<()> {
    use xiyiml::{
        DType,
        nn::{AdaptiveLogSoftmaxConfig, AdaptiveLogSoftmaxWithLoss, Module},
        random::Rng,
    };
    let gpu = Gpu::new()?;
    let config = AdaptiveLogSoftmaxConfig {
        in_features: 4,
        n_classes: 9,
        cutoffs: vec![3, 6],
        div_value: 2.,
        head_bias: true,
    };
    let model = AdaptiveLogSoftmaxWithLoss::with_config(config.clone(), &mut Rng::new(3))?;
    let dtype = if std::mem::size_of::<Real>() == 8 {
        DType::F64
    } else {
        DType::F32
    };
    model.to_dtype(dtype)?;
    for (i, w) in model.parameters().iter().enumerate() {
        let (shape, values) = reference(&format!("param{i}"));
        assert_eq!(w.shape(), shape);
        w.assign(&values.iter().copied().map(widen).collect::<Vec<_>>())?;
    }
    let mut layer = GpuAdaptiveLogSoftmax::new(&gpu, &model)?;
    let (shape, values) = reference("features");
    let x = upload(&gpu, values, shape)?;
    check("adaptive_full", &layer.log_prob(&x)?)?;
    let before = gpu.transfer_stats();
    let y = layer.step_with_target(&x, &[6, 0, 3, 8, 3], 0.05)?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.downloaded_bytes, stats.waits, stats.submissions),
        (0, 0, 1)
    );
    check("adaptive_target", &y.output)?;
    check("adaptive", &y.loss)?;
    check("adaptive.0", &y.input_grad)?;
    assert_eq!(y.parameter_grads.len(), model.parameters().len());
    for (i, g) in y.parameter_grads.iter().enumerate() {
        check(&format!("adaptive.{}", i + 1), g.as_ref().unwrap())?;
    }
    layer.sync_to_cpu()?;
    for (i, w) in model.parameters().iter().enumerate() {
        let (_, v) = reference(&format!("param{i}"));
        let (_, g) = reference(&format!("adaptive.{}", i + 1));
        for ((a, b), d) in w.data().into_iter().zip(v).zip(g) {
            assert!((a - widen(b - 0.05 * d)).abs() < TOL);
        }
    }
    let one = x.select(0, 0)?;
    let unused = layer.forward_with_target(&one, &[0])?;
    assert!(unused.parameter_grads[2..].iter().all(Option::is_none));
    assert!(unused.output.shape().is_empty());
    assert_eq!(unused.input_grad.shape(), &[4]);
    assert!(layer.forward_with_target(&one, &[9]).is_err());

    // Zero-width projections imply a uniform distribution over the tail.
    let zero = AdaptiveLogSoftmaxWithLoss::with_config(
        AdaptiveLogSoftmaxConfig {
            div_value: 4.,
            head_bias: false,
            ..config
        },
        &mut Rng::new(5),
    )?;
    zero.to_dtype(dtype)?;
    let layer = GpuAdaptiveLogSoftmax::new(&gpu, &zero)?;
    let y = layer.forward_with_target(&one, &[7])?;
    let logp = layer.log_prob(&one)?.to_cpu()?.data();
    assert!((logp[7] + y.loss.to_cpu()?.data()[0]).abs() < TOL);
    assert!(y.parameter_grads[1..].iter().all(Option::is_none));
    Ok(())
}
