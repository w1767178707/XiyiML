use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{Dropout, ForwardGraph, Linear, Module, Sequential},
    random::Rng,
};
use xiyiml_gpu::{DataParallel, Gpu, GpuTensor, Target};

fn column(x: &[f32]) -> Result<Tensor> {
    Tensor::from_f32_values(x.to_vec(), vec![x.len(), 1])
}

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 3e-5 * (1. + y.abs()), "{x} vs {y}");
}

fn resident_mse(devices: &[Gpu; 2]) -> Result<()> {
    let layer = Linear::new(1, 1, true, &mut Rng::new(42))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[2.])?;
    let bias = layer.bias.as_ref().unwrap();
    bias.assign(&[0.])?;
    let [a, b] = devices;
    assert!(DataParallel::new(&layer, &[]).is_err());
    assert!(DataParallel::new(&layer, &[a.clone(), a.clone()]).is_err());
    let mut model = DataParallel::new(&layer, devices)?;
    let x = a.upload(&column(&[1., 2., 3.])?)?;
    let y = a.upload(&column(&[1., 2., 3.])?)?;
    let z = b.upload(&column(&[4.])?)?;
    let t = b.upload(&column(&[0.])?)?;
    let before = devices.each_ref().map(Gpu::transfer_stats);
    assert!(model.forward_shards(&[&x]).is_err());
    assert!(model.forward_shards(&[&x, &x]).is_err());
    let ys = model.forward_shards(&[&x, &z])?;
    for (device, old) in devices.iter().zip(before) {
        let stats = device.transfer_stats().since(old);
        assert_eq!((stats.submissions, stats.downloaded_bytes), (1, 0));
    }
    assert_eq!(ys[0].to_cpu()?.data(), [2., 4., 6.]);
    assert_eq!(ys[1].to_cpu()?.item()?, 8.);
    let shards = [(&x, Target::Mse(&y)), (&z, Target::Mse(&t))];
    assert!(model.step(&shards[..1], 0.05).is_err());
    assert!(model.step(&shards, f32::NAN).is_err());
    assert!(
        model
            .step(&[shards[0], (&z, Target::Mse(&y))], 0.05)
            .is_err()
    );
    let nan = b.upload(&column(&[f32::NAN])?)?;
    assert!(
        model
            .step(&[shards[0], (&z, Target::Mse(&nan))], 0.05)
            .is_err()
    );
    // A failed second shard must not have updated the first replica.
    let before = devices.each_ref().map(Gpu::transfer_stats);
    close(model.step(&shards, 0.05)?, 19.5);
    for (rank, replica) in model.replicas().iter().enumerate() {
        let stats = devices[rank].transfer_stats().since(before[rank]);
        assert_eq!(stats.downloaded_bytes, 12);
        assert_eq!(stats.uploaded_bytes, 8);
        assert_eq!(stats.waits, 1);
        let probe = devices[rank].upload(&column(&[0., 1.])?)?;
        let values = replica.forward(&probe)?.to_cpu()?.data();
        close(values[0], -0.35);
        close(values[1], 0.50);
    }
    assert_eq!(layer.weight.data(), [2.]);
    model.step(&shards, 0.05)?;
    model.sync_to_cpu()?;
    close(layer.weight.item()?, 0.65);
    close(bias.item()?, -0.3775);
    Ok(())
}

fn graph_with_local_means(devices: &[Gpu; 2]) -> Result<()> {
    let layer = Linear::new(1, 1, true, &mut Rng::new(17))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[1.])?;
    let bias = layer.bias.as_ref().unwrap();
    bias.assign(&[0.])?;
    bias.set_requires_grad(false)?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let a = g.apply(x[0], &layer)?;
        Ok(vec![a, g.mul(a, x[1])?])
    })?;
    let mut model = DataParallel::from_graph(&graph, devices)?;
    let x = devices[0].upload(&column(&[1., 2.])?)?;
    let z = devices[1].upload(&column(&[3.])?)?;
    let batches: [&[&GpuTensor]; 2] = [&[&x, &x], &[&z, &z]];
    assert!(
        model
            .step_with_loss(&batches, 0.01, |_, y| Ok((0, y[0].mean()?, y.to_vec())))
            .is_err()
    );
    assert!(
        model
            .step_with_loss(&batches, 0.01, |_, y| Ok((1, y[0].mean()?, vec![])))
            .is_err()
    );
    let start = devices[0].transfer_stats();
    let value = model.step_with_loss(&batches, 0.01, |rank, y| {
        if rank == 1 {
            let stats = devices[0].transfer_stats().since(start);
            assert_eq!(stats.submissions, 1);
            assert_eq!(stats.waits, 0);
        }
        let n = y[0].shape()[0];
        let mean = y[0].square()?.add(&y[1].square()?)?.mean()?;
        let grads = y
            .iter()
            .map(|t| t.scale(2. / n as f32))
            .collect::<Result<_>>()?;
        Ok((n, mean, grads))
    })?;
    close(value, 112. / 3.);
    for (gpu, replica) in devices.iter().zip(model.replicas()) {
        let probe = gpu.upload(&column(&[1.])?)?;
        let y = replica.forward_multi(&[&probe, &probe])?;
        close(y[0].to_cpu()?.item()?, 1. - 0.01 * 224. / 3.);
    }
    model.sync_to_cpu()?;
    close(layer.weight.item()?, 1. - 0.01 * 224. / 3.);
    close(bias.item()?, 0.);
    Ok(())
}

fn classification_matches_global_batch(devices: &[Gpu; 2]) -> Result<()> {
    let layer = Linear::new(1, 2, true, &mut Rng::new(73))?;
    layer.to_dtype(DType::F32)?;
    let mut model = DataParallel::new(&layer, devices)?;
    let x = column(&[0., 1., -2., 3., 4.])?;
    let labels = [0, 1, 1, 0, 1];
    assert!(model.train_batch(&x, &labels[..4], 0.1).is_err());
    assert!(model.train_batch(&column(&[1.])?, &[0], 0.1).is_err());
    let expected = loss::cross_entropy(&layer.forward(&x)?, &labels)?;
    expected.backward()?;
    let params = layer.parameters();
    let before: Vec<_> = params.iter().map(Tensor::data).collect();
    close(model.train_batch(&x, &labels, 0.1)?, expected.item()?);
    model.sync_to_cpu()?;
    for (p, old) in params.iter().zip(before) {
        for ((x, y), g) in p.data().into_iter().zip(old).zip(p.grad().unwrap()) {
            close(x, y - 0.1 * g);
        }
    }
    let stochastic = Sequential::new().add(Dropout::new(0.3, 77)?).add(layer);
    assert!(DataParallel::new(&stochastic, devices).is_err());
    Ok(())
}

#[test]
#[ignore = "requires two Vulkan hardware adapters"]
fn synchronous_training_on_two_adapters() -> Result<()> {
    assert!(Gpu::at_index(usize::MAX).is_err());
    assert!(Gpu::matching_group("", 0).is_err());
    assert!(Gpu::matching_group("", usize::MAX).is_err());
    let devices = if let Ok(pattern) = std::env::var("XIYIML_SAME_GPU") {
        let pair = Gpu::matching_group(&pattern, 2)?;
        assert_eq!(pair[0].name(), pair[1].name());
        pair.try_into().unwrap()
    } else {
        [Gpu::at_index(0)?, Gpu::at_index(1)?]
    };
    eprintln!(
        "Vulkan replicas: {} and {}",
        devices[0].name(),
        devices[1].name()
    );
    resident_mse(&devices)?;
    graph_with_local_means(&devices)?;
    classification_matches_global_batch(&devices)
}
