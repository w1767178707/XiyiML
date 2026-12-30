use xiyiml::{
    DType, Result, Tensor,
    nn::{Criterion, Linear, Module},
    random::Rng,
    snn::TemporalCrossEntropy::{self, BatchFirst, TimeFirst},
};
use xiyiml_gpu::{
    Gpu,
    losses::{self, ClassTargets},
};

fn data(layout: TemporalCrossEntropy, dtype: DType) -> Result<(Tensor, Tensor)> {
    let shape = match layout {
        BatchFirst => [2, 3, 4, 2],
        TimeFirst => [3, 2, 4, 2],
    };
    let logits = Tensor::new_with_dtype(
        (0..48)
            .map(|i| ((i * 17 + 3) % 23) as f64 / 8. - 1.)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    let targets = Tensor::new_with_dtype(
        vec![
            0.75, 0.25, 0.25, 0., 0., 0.75, 0., 0., 0., 0., 0.25, 0.5, 0.5, 0., 0.25, 0.5,
        ],
        vec![2, 4, 2],
        dtype,
    )?;
    logits.set_requires_grad(true)?;
    targets.set_requires_grad(true)?;
    Ok((logits, targets))
}

fn close(actual: &Tensor, expected: &[f64], tol: f64) {
    let data = actual.data();
    assert_eq!(data.len(), expected.len());
    for (i, (x, y)) in data.iter().zip(expected).enumerate() {
        assert!(
            (x - y).abs() < tol * (1. + y.abs()),
            "index {i}: {x} != {y}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn temporal_hard_and_soft_gradients_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    let ids = [0, -100, 2, 1];
    let hard = Tensor::from_i64(ids.to_vec(), [2, 2])?;
    let labels = ClassTargets::new(&gpu, &ids, 4, Some(-100))?;
    let ignored = ClassTargets::new(&gpu, &[-100; 4], 4, Some(-100))?;
    for layout in [BatchFirst, TimeFirst] {
        let (x, y) = data(layout, DType::F32)?;
        let gx = gpu.upload(&x)?;
        let gy = gpu.upload(&y)?;
        let before = gpu.transfer_stats();
        let (a, g) = losses::temporal_cross_entropy(&gx, &labels, layout)?;
        let (b, h) = losses::temporal_cross_entropy_soft_targets_vjp(&gx, &gy, layout)?;
        let (blank, zero) = losses::temporal_cross_entropy(&gx, &ignored, layout)?;
        let delta = gpu.transfer_stats().since(before);
        assert_eq!(
            (delta.uploaded_bytes, delta.downloaded_bytes, delta.waits),
            (0, 0, 0)
        );
        assert_eq!(g.len(), 1);
        assert_eq!(h.len(), 2);
        let hard_value = layout.forward(&x, &hard)?;
        hard_value.backward()?;
        close(&a.to_cpu()?, &hard_value.data(), 1e-5);
        close(&g[0].to_cpu()?, &x.grad().unwrap(), 1e-5);
        x.zero_grad();
        let soft_value = layout.forward(&x, &y)?;
        soft_value.backward()?;
        close(&b.to_cpu()?, &soft_value.data(), 1e-5);
        close(&h[0].to_cpu()?, &x.grad().unwrap(), 1e-5);
        assert_eq!(h[1].shape(), y.shape());
        close(&h[1].to_cpu()?, &y.grad().unwrap(), 1e-5);
        assert!(blank.to_cpu()?.item()?.is_nan());
        assert!(zero[0].to_cpu()?.data().iter().all(|v| *v == 0.));
        assert!(losses::temporal_cross_entropy_soft_targets(&gx, &gx, layout).is_err());
        assert!(losses::temporal_cross_entropy(&gy, &labels, layout).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn temporal_soft_double_gradients_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    for layout in [BatchFirst, TimeFirst] {
        let (x, y) = data(layout, DType::F64)?;
        let value = layout.forward(&x, &y)?;
        value.backward()?;
        let (actual, grads) = losses::double::temporal_cross_entropy_soft_targets_vjp(
            &gpu.upload_f64(&x)?,
            &gpu.upload_f64(&y)?,
            layout,
        )?;
        close(&actual.to_cpu()?, &value.data(), 1e-11);
        close(&grads[0].to_cpu()?, &x.grad().unwrap(), 1e-11);
        close(&grads[1].to_cpu()?, &y.grad().unwrap(), 1e-11);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn temporal_soft_targets_seed_a_single_graph_output() -> Result<()> {
    let gpu = Gpu::new()?;
    let net = Linear::new(2, 3, false, &mut Rng::new(7))?;
    net.to_dtype(DType::F32)?;
    net.weight.assign(&[0.; 6])?;
    let mut model = gpu.accelerate(&net)?;
    let x = gpu.upload(&Tensor::from_f32_slice(
        &[1., 0., 0., 1., 1., 0., 0., 1.],
        &[2, 2, 2],
    )?)?;
    let target = gpu.upload(&Tensor::from_f32_slice(
        &[0.75, 0.25, 0., 0., 0.25, 0.75],
        &[2, 3],
    )?)?;
    let loss = model.step_with_loss(&[&x], 0.3, |out| {
        losses::temporal_cross_entropy_soft_targets(&out[0], &target, TimeFirst)
    })?;
    assert!((loss.to_cpu()?.item()? - 3_f64.ln()).abs() < 1e-5);
    model.sync_to_cpu()?;
    close(
        &net.weight,
        &[0.0625, -0.05, -0.0125, -0.0125, -0.05, 0.0625],
        1e-5,
    );
    Ok(())
}
