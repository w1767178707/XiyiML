use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, RegressionLoss as Loss},
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuTensor, Target};

fn values(data: &[f32], shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(data.to_vec(), shape.to_vec())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn finite_means_survive_overflow_in_a_term_tile_or_final_sum() -> Result<()> {
    let gpu = Gpu::new()?;
    let zeros = gpu.upload(&values(&[0.; 4], &[4])?)?;
    for (kind, data, expected) in [
        (Loss::Mse, [1e19; 4], 1e38),
        (Loss::Mse, [3e19, 0., 0., 0.], 2.25e38),
        (Loss::Huber(1e20), [2e19; 4], 2e38),
        (Loss::Mae, [2e38; 4], 2e38),
        (Loss::SmoothL1(0.75), [2e38; 4], 2e38),
    ] {
        let x = gpu.upload(&values(&data, &[4])?)?;
        close(&x.regression_loss(&zeros, kind)?, &[expected])?;
    }
    for (rows, cols, residual) in [(1, 4, 1e19f32), (1, 4096, 1e19), (512, 256, 9e17)] {
        let layer = Linear::new(1, cols, false, &mut Rng::new(1))?;
        layer.to_dtype(DType::F32)?;
        let mut model = gpu.accelerate(&layer)?;
        let x = gpu.upload(&values(&vec![0.; rows], &[rows, 1])?)?;
        let target = gpu.upload(&values(&vec![residual; rows * cols], &[rows, cols])?)?;
        let y = model.forward(&x)?;
        let expected = [f64::from(residual).powi(2)];
        close(&y.regression_loss(&target, Loss::Mse)?, &expected)?;
        close(&model.step(&x, Target::Mse(&target), 0.01)?, &expected)?;
    }
    Ok(())
}

fn close(t: &GpuTensor, reference: &[f64]) -> Result<()> {
    assert_eq!(t.numel(), reference.len());
    for (i, (actual, &expected)) in t.to_cpu()?.data().into_iter().zip(reference).enumerate() {
        assert!(
            (actual - expected).abs() < 2e-6 * (1. + expected.abs()),
            "element {i}: {actual} vs {expected}"
        );
    }
    Ok(())
}

fn compare(gpu: &Gpu, g: &ForwardGraph<'_>, x: &Tensor, y: &Tensor) -> Result<()> {
    x.set_requires_grad(true)?;
    y.set_requires_grad(true)?;
    x.zero_grad();
    y.zero_grad();
    let cost = g.forward_multi(&[x, y])?.remove(0);
    cost.scale(-2.75)?.backward()?;
    let (a, b) = (gpu.upload(x)?, gpu.upload(y)?);
    let seed = gpu.upload(&values(&[-2.75], &[])?)?;
    let model = gpu.accelerate_graph(g)?;
    let start = gpu.transfer_stats();
    let grad = model.vjp(&[&a, &b], &[&seed])?;
    let transfer = gpu.transfer_stats().since(start);
    assert_eq!(
        (
            transfer.submissions,
            transfer.waits,
            transfer.uploaded_bytes,
            transfer.downloaded_bytes
        ),
        (1, 0, 0, 0)
    );
    assert!(grad.outputs[0].shape().is_empty());
    close(&grad.outputs[0], &cost.data())?;
    for (input, dx) in [x, y].iter().zip(grad.inputs) {
        let dx = dx.unwrap();
        assert_eq!(input.shape(), dx.shape());
        close(&dx, &input.grad().unwrap())?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn penalties_match_cpu_on_thresholds_zero_rank_and_partial_tiles() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = values(
        &(0..1029)
            .map(|i| (i % 17) as f32 * 0.25 - 2.)
            .collect::<Vec<_>>(),
        &[3, 7, 49],
    )?;
    let y = values(&[0.25; 1029], &[3, 7, 49])?;
    let a = values(&[2.], &[])?;
    let b = values(&[0.5], &[])?;
    for kind in [
        Loss::Mse,
        Loss::Mae,
        Loss::Huber(0.5),
        Loss::SmoothL1(0.75),
        Loss::SmoothL1(0.),
    ] {
        let graph =
            ForwardGraph::build_multi(2, |g, v| Ok(vec![g.regression_loss(v[0], v[1], kind)?]))?;
        compare(&gpu, &graph, &x, &y)?;
        compare(&gpu, &graph, &a, &b)?;
        let net = gpu.accelerate_graph(&graph)?;
        let (gx, gy) = (gpu.upload(&x)?, gpu.upload(&a)?);
        assert!(net.forward_multi(&[&gx, &gy]).is_err());
    }
    let a = gpu.upload(&a)?;
    for bad in [Loss::Huber(0.), Loss::SmoothL1(-1.), Loss::Huber(f64::NAN)] {
        assert!(a.regression_loss(&a, bad).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn legacy_mse_fusion_preserves_broadcast_and_skips_shared_outputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = values(&[1., -2., 3., 5., 2., 4.], &[2, 3])?;
    let y = values(&[2., 1., 3., 4., 0., 1.], &[2, 3])?;
    let graph = ForwardGraph::build_multi(2, |g, inputs| {
        let d = g.sub(inputs[0], inputs[1])?;
        let d2 = g.square(d)?;
        let flat = g.reshape(d2, &[-1])?;
        Ok(vec![g.mean_dim(flat, 0, false)?])
    })?;
    assert_eq!(
        gpu.accelerate_graph(&graph)?.fusion_report().mse_candidates,
        1
    );
    compare(&gpu, &graph, &x, &y)?;
    compare(&gpu, &graph, &x, &values(&[2., 1., 3.], &[3])?)?;
    compare(&gpu, &graph, &values(&[0.5], &[])?, &y)?;
    for shared in 0..3 {
        let g = ForwardGraph::build_multi(2, |g, inputs| {
            let d = g.sub(inputs[0], inputs[1])?;
            let d2 = g.square(d)?;
            let flat = g.reshape(d2, &[-1])?;
            Ok(vec![g.mean_dim(flat, 0, false)?, [d, d2, flat][shared]])
        })?;
        let net = gpu.accelerate_graph(&g)?;
        assert_eq!(net.fusion_report().mse_candidates, 0);
        let out = net.forward_multi(&[&gpu.upload(&x)?, &gpu.upload(&y)?])?;
        let reference = g.forward_multi(&[&x, &y])?;
        for (a, b) in out.iter().zip(reference) {
            assert_eq!(a.shape(), b.shape());
            close(a, &b.data())?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn objective_updates_a_parameter_on_either_input() -> Result<()> {
    let gpu = Gpu::new()?;
    for reverse in [false, true] {
        let layer = Linear::new(1, 1, false, &mut Rng::new(13))?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&[1.])?;
        let graph = ForwardGraph::build_multi(2, |g, inputs| {
            let p = g.apply(inputs[0], &layer)?;
            let (a, b) = if reverse {
                (inputs[1], p)
            } else {
                (p, inputs[1])
            };
            Ok(vec![g.regression_loss(a, b, Loss::Huber(0.5))?])
        })?;
        let mut net = gpu.accelerate_graph(&graph)?;
        let x = gpu.upload(&values(&[1., 2.], &[2, 1])?)?;
        let y = gpu.upload(&values(&[0., 2.25], &[2, 1])?)?;
        let loss = net.step_objective(&[&x, &y], 0.2)?;
        close(&loss, &[(0.375 + 0.03125) / 2.])?;
        net.sync_to_cpu()?;
        assert_eq!(layer.weight.data(), vec![1.]);
        let seed = gpu.upload(&values(&[-3.], &[])?)?;
        net.step_gradients(&[&x, &x.scale(0.)?], &[&seed], 0.2)?;
        net.sync_to_cpu()?;
        assert!((layer.weight.item()? - 1.45).abs() < 1e-6);
    }
    Ok(())
}
