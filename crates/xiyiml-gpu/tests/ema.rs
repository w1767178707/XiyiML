use xiyiml::{
    DType, Error, Result, Tensor,
    nn::{BatchNorm1d, ForwardGraph, Linear, Module, Sequential},
    random::Rng,
    train::{AveragingStrategy, ModelAverager},
};
use xiyiml_gpu::{Accelerated, Gpu, GpuEma, Target};

fn same_average(a: &ModelAverager, b: &GpuEma) -> Result<()> {
    let expected = a.state_dict()?;
    let actual = b.to_cpu()?.state_dict()?;
    assert_eq!(expected.len(), actual.len());
    for ((name, x), (key, y)) in expected.iter().zip(actual) {
        assert_eq!(*name, key);
        assert_eq!(x.shape(), y.shape());
        assert_eq!(x.dtype(), y.dtype());
        if x.dtype() == DType::I64 {
            assert_eq!(x.data_i64()?, y.data_i64()?);
        } else {
            for (l, r) in x.data().into_iter().zip(y.data()) {
                assert!((l - r).abs() < 2e-6 * (1. + l.abs()), "{name}: {l} vs {r}");
            }
        }
    }
    Ok(())
}

fn compare(gpu: &Gpu, cpu: &impl Module, mut net: Accelerated<'_>, buffers: bool) -> Result<()> {
    let x = gpu.upload(&Tensor::from_f32_values(
        vec![1., 2., 3., 4., 1., 0.],
        vec![3, 2],
    )?)?;
    let y = gpu.class_labels(&[0, 1, 0])?;
    let mut expected = ModelAverager::new(AveragingStrategy::Exponential { decay: 0.6 }, buffers)?;
    expected.update(cpu)?;
    let start = gpu.transfer_stats();
    let mut ema = GpuEma::new(&net, 0.6, buffers)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (
            stats.submissions,
            stats.waits,
            stats.downloaded_bytes,
            stats.uploaded_bytes
        ),
        (1, 0, 0, 0)
    );
    let mut opt = net.adam(Default::default())?;
    for _ in 0..3 {
        opt.step(&x, Target::Resident(&y))?;
        let start = gpu.transfer_stats();
        ema.update()?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (
                stats.submissions,
                stats.waits,
                stats.downloaded_bytes,
                stats.uploaded_bytes
            ),
            (1, 0, 0, 0)
        );
        opt.model().sync_to_cpu()?;
        expected.update(cpu)?;
        same_average(&expected, &ema)?;
    }
    assert_eq!(ema.num_averaged(), 4);
    drop(opt);
    ema.copy_to(&mut net)?;
    expected.copy_to(cpu)?;
    let mut snapshot = ModelAverager::new(expected.strategy(), buffers)?;
    snapshot.update(cpu)?;
    let current = GpuEma::new(&net, 0.6, buffers)?;
    same_average(&snapshot, &current)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn adam_averages_mlp_graph_and_running_statistics_on_device() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(911);
    let linear = Linear::new(2, 2, true, &mut rng)?;
    linear.to_dtype(DType::F32)?;
    linear.bias.as_ref().unwrap().set_requires_grad(false)?;
    compare(&gpu, &linear, gpu.accelerate(&linear)?, false)?;
    let g = ForwardGraph::build(|g, x| {
        let a = g.apply_named(x, "projection", &linear)?;
        g.add(x, a)
    })?;
    compare(&gpu, &g, gpu.accelerate_graph(&g)?, false)?;
    for buffers in [false, true] {
        let layers = Sequential::new()
            .add(Linear::new(2, 2, true, &mut rng)?)
            .add(BatchNorm1d::new(2, 1e-5, 0.1)?);
        layers.to_dtype(DType::F32)?;
        compare(&gpu, &layers, gpu.accelerate(&layers)?, buffers)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_layer_has_one_snapshot_and_round_trips_all_names() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(83);
    let layer = Linear::new(2, 2, true, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    let graph = ForwardGraph::build(|g, x| {
        let right = g.apply_named(x, "right", &layer)?;
        let left = g.apply_named(x, "left", &layer)?;
        g.add(left, right)
    })?;
    let mut net = gpu.accelerate_graph(&graph)?;
    assert_eq!(net.parameter_ids().len(), 2);
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 2., 3., 4.], vec![2, 2])?)?;
    let mut expected = ModelAverager::new(AveragingStrategy::Exponential { decay: 0.5 }, false)?;
    expected.update(&graph)?;
    let mut ema = net.ema(0.5)?;
    net.step(&x, Target::Classes(&[0, 0]), 0.05)?;
    ema.update()?;
    net.sync_to_cpu()?;
    expected.update(&graph)?;
    let start = gpu.transfer_stats();
    same_average(&expected, &ema)?;
    // Just the four weights and two biases, despite four registered paths.
    assert_eq!(gpu.transfer_stats().since(start).downloaded_bytes, 6 * 4);
    let live = net.forward(&x)?.to_cpu()?.data();
    let averaged = ema.with_weights(&net, |m| m.forward(&x))?.to_cpu()?.data();
    assert_ne!(averaged, live);
    assert_eq!(net.forward(&x)?.to_cpu()?.data(), live);

    let file = std::env::temp_dir().join(format!(
        "xiyiml-shared-ema-{}.safetensors",
        std::process::id()
    ));
    ema.save(&file)?;
    let mut resumed = GpuEma::load(&net, &file)?;
    same_average(&expected, &resumed)?;
    resumed.save_weights(&file)?;
    xiyiml::checkpoint::load_model(&file, &graph)?;
    assert_eq!(
        gpu.accelerate_graph(&graph)?.forward(&x)?.to_cpu()?.data(),
        averaged
    );
    net.sync_to_cpu()?;
    resumed.update()?;
    expected.update(&graph)?;
    same_average(&expected, &resumed)?;

    let mut bad = expected.state_dict()?;
    let (_, value) = bad
        .iter_mut()
        .find(|(key, _)| key == "parameter/right.weight")
        .unwrap();
    *value = Tensor::from_f32_values(vec![99.; 4], vec![2, 2])?;
    xiyiml::checkpoint::save_named_tensors(&file, &bad)?;
    let err = GpuEma::load(&net, &file).unwrap_err();
    assert!(err.to_string().contains("conflicting shared EMA values"));
    assert_eq!(net.forward(&x)?.to_cpu()?.data(), live);
    std::fs::remove_file(file).unwrap();
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_batch_norm_restores_running_statistics_and_counters() -> Result<()> {
    let gpu = Gpu::new()?;
    let norm = BatchNorm1d::new(2, 1e-5, 0.1)?;
    norm.to_dtype(DType::F32)?;
    let graph = ForwardGraph::build(|g, x| {
        let first = g.apply_named(x, "first", &norm)?;
        g.apply_named(first, "second", &norm)
    })?;
    compare(&gpu, &graph, gpu.accelerate_graph(&graph)?, true)?;
    let net = gpu.accelerate_graph(&graph)?;
    let mut cpu = ModelAverager::new(AveragingStrategy::Exponential { decay: 0.6 }, true)?;
    cpu.update(&graph)?;
    let file = std::env::temp_dir().join(format!(
        "xiyiml-shared-bn-ema-{}.safetensors",
        std::process::id()
    ));
    cpu.save(&file)?;
    let resumed = GpuEma::load(&net, &file)?;
    std::fs::remove_file(file).unwrap();
    same_average(&cpu, &resumed)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn evaluation_restores_live_buffers_and_resumes_cpu_checkpoint() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(201);
    let linear = Linear::new(2, 2, true, &mut rng)?;
    linear.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate(&linear)?;
    let wrong = Linear::new(3, 2, true, &mut rng)?;
    wrong.to_dtype(DType::F32)?;
    let mut other = gpu.accelerate(&wrong)?;
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 2., 3., 4.], vec![2, 2])?)?;
    let initial = net.forward(&x)?.to_cpu()?.data();
    for invalid in [-0.1, 1.1, f64::NAN] {
        assert!(net.ema(invalid).is_err());
    }
    let mut ema = net.ema(1.)?;
    assert!(ema.copy_to(&mut other).is_err());
    let mut opt = net.adam(Default::default())?;
    opt.step(&x, Target::Classes(&[0, 0]))?;
    ema.update()?;
    let live = opt.model().forward(&x)?.to_cpu()?.data();
    assert_ne!(live, initial);
    let result: Result<()> = ema.with_weights(opt.model(), |m| {
        assert_eq!(m.forward(&x)?.to_cpu()?.data(), initial);
        Err(Error::InvalidArgument("evaluation failed".into()))
    });
    assert!(result.is_err());
    assert_eq!(opt.model().forward(&x)?.to_cpu()?.data(), live);
    drop(opt);
    let file = std::env::temp_dir().join(format!("xiyiml-ema-{}.safetensors", std::process::id()));
    ema.save(&file)?;
    let cpu = ModelAverager::load(&file)?;
    let mut resumed = GpuEma::load(&net, &file)?;
    assert!(GpuEma::load(&other, &file).is_err());
    let exported = Linear::new(2, 2, true, &mut rng)?;
    exported.to_dtype(DType::F32)?;
    resumed.save_weights(&file)?;
    xiyiml::checkpoint::load_model(&file, &exported)?;
    assert_eq!(
        gpu.accelerate(&exported)?.forward(&x)?.to_cpu()?.data(),
        initial
    );
    std::fs::remove_file(file).unwrap();
    same_average(&cpu, &resumed)?;
    resumed.update()?;
    assert_eq!(resumed.num_averaged(), 3);
    resumed.copy_to(&mut net)?;
    assert_eq!(net.forward(&x)?.to_cpu()?.data(), initial);
    Ok(())
}
