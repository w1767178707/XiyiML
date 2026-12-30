use xiyiml::{
    DType, Result, Tensor,
    nn::{Embedding, EmbeddingBag, EmbeddingBagMode, Module},
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu, GpuEmbedding64, ModelDirection};

#[track_caller]
fn close(a: &Tensor, b: &Tensor, tol: f64) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(b.dtype(), DType::F64);
    for (i, (x, y)) in a.data().iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() < tol * (1. + x.abs()),
            "entry {i}: {x} vs {y}"
        );
    }
}

fn signal(shape: &[usize]) -> Result<Tensor> {
    Tensor::new(
        (0..shape.iter().product())
            .map(|i| (0.37 * i as f64).cos() + 0.123456789012)
            .collect(),
        shape.to_vec(),
    )
}

fn check<M: Module + 'static>(gpu: &Gpu, layer: M) -> Result<()> {
    let ids = Tensor::from_i64(vec![1, 0, 3, 1, 3, 2, 2, 4, 0, 0, 0, 0], [3, 4])?;
    let runner = Device::Gpu(gpu).bind_f64(&layer)?;
    assert!(runner.is_gpu_f64());
    let y = layer.forward(&ids)?;
    let mut stream = runner.bind_inference(&ids)?;
    let stacked = stream.predict_many(&[ids.clone(), ids.clone()])?;
    close(&Tensor::stack(&[y.clone(), y.clone()], 0)?, &stacked, 1e-12);
    assert!(stream.write_input(&ids.to_dtype(DType::F64)?).is_err());
    let dy = signal(&y.shape())?;
    y.backward_with_grad(&dy.data())?;
    let weight = &layer.parameters()[0];
    let actual = runner.vjp(&[&ids], &[&dy])?;
    close(&y, &actual.outputs[0], 1e-12);
    assert!(actual.inputs[0].is_none());
    close(
        &Tensor::new(weight.grad().unwrap(), weight.shape())?,
        actual.parameters[&weight.id()].as_ref().unwrap(),
        1e-12,
    );
    let dw = signal(&weight.shape())?;
    let d = ModelDirection {
        inputs: &[None],
        parameters: &[Some(&dw)],
    };
    let j = runner.jvp(&[&ids], &d)?;
    let w = weight.data();
    let at = |a: f64| -> Result<Tensor> {
        weight.assign(
            &w.iter()
                .zip(dw.data())
                .map(|(x, y)| x + a * y)
                .collect::<Vec<_>>(),
        )?;
        layer.forward(&ids)
    };
    let h = 1e-5;
    let directional = at(h)?.sub(&at(-h)?)?.scale(0.5 / h)?;
    weight.assign(&w)?;
    close(&directional, &j[0], 1e-9);
    let hv = runner.mse_hessian_vector_product(&[&ids], &d, &dy)?;
    assert!(hv.inputs[0].is_none());
    let seed = j[0].scale(2.0 / y.numel() as f64)?;
    let expected = runner.vjp(&[&ids], &[&seed])?;
    close(
        expected.parameters[&weight.id()].as_ref().unwrap(),
        hv.parameters[&weight.id()].as_ref().unwrap(),
        1e-12,
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn table_and_bags_joint_derivatives() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    check(
        &gpu,
        Embedding::new(6, 5, &mut Rng::new(11))?.scale_grad_by_freq(true),
    )?;
    for mode in [
        EmbeddingBagMode::Sum,
        EmbeddingBagMode::Mean,
        EmbeddingBagMode::Max,
    ] {
        check(
            &gpu,
            EmbeddingBag::new(6, 5, mode, &mut Rng::new(11))?.padding_idx(0)?,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn packed_bag_offsets_samples_and_large_exact_ids() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let layer = EmbeddingBag::new(5, 3, EmbeddingBagMode::Sum, &mut Rng::new(5))?
        .include_last_offset(true)
        .padding_idx(0)?;
    let ids = Tensor::from_i64(vec![3, 3, 2, 0, 1, 1], [6])?;
    let samples = signal(&[6])?;
    samples.set_requires_grad(true)?;
    let boundaries = Tensor::from_i64(vec![0, 0, 2, 5, 6], [5])?;
    let expected = layer.forward_bags(&ids, Some(&boundaries), Some(&samples))?;
    let dy = signal(&expected.shape())?;
    expected.backward_with_grad(&dy.data())?;

    let table = GpuEmbedding64::from_bag(&gpu, &layer)?;
    let input = gpu.tokens_f64(&ids)?;
    let matrix = input.reshape(&[2, 3])?.transpose(0, 1)?;
    let view = matrix.narrow(0, 1, 2)?;
    let joined = view.concat(&view, 0)?;
    assert_eq!(table.forward(&joined)?.shape(), [4, 3]);
    let weights = gpu.upload_f64(&samples)?;
    let offsets = table.bag_offsets(&[0, 0, 2, 5, 6], ids.numel())?;
    let y = table.forward_bags(&input, Some(&offsets), Some(&weights))?;
    close(&expected, &y.to_cpu()?, 1e-12);
    let (dw, ds) = table.bag_grad(
        &input,
        Some(&offsets),
        Some(&weights),
        &gpu.upload_f64(&dy)?,
    )?;
    for (p, d) in [(&layer.weight, dw), (&samples, ds.unwrap())] {
        close(
            &Tensor::new(p.grad().unwrap(), p.shape())?,
            &d.to_cpu()?,
            1e-12,
        );
    }
    assert!(table.bag_offsets(&[0, 1, 5, 4, 6], 6).is_err());
    let large = gpu.tokens_f64(&Tensor::from_i64(vec![16_777_217], [1, 1])?)?;
    assert_eq!(large.to_cpu()?.data(), [16_777_217.]);
    assert!(table.forward(&large).is_err());
    assert!(gpu.tokens_f64(&Tensor::new(vec![0.1], [1])?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn failed_update_restores_renormalized_weight() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let layer = Embedding::new(5, 4, &mut Rng::new(18))?.max_norm(0.12, 2.)?;
    let mut model = Device::Gpu(&gpu).bind_f64(&layer)?;
    let ids = Tensor::from_i64(vec![1, 2, 2, 3], [4])?;
    let w = layer.weight.copy();
    let target = Tensor::full(&[4, 4], f64::NAN, DType::F64)?;
    assert!(model.train_mse_batch(&ids, &target, 0.01).is_err());
    model.sync_to_cpu()?;
    close(&w, &layer.weight, 1e-14);
    let batch = model.prepare_mse(&ids, &signal(&[4, 4])?)?;
    let loss = model.train_prepared(&batch, 0.01, 2)?;
    assert_eq!(loss.len(), 2);
    assert!(loss[1] < loss[0]);
    model.sync_to_cpu()?;
    assert_ne!(w.data(), layer.weight.data());
    Ok(())
}
