use xiyiml::{
    DType, Error, Result, Tensor, checkpoint,
    nn::{BatchNorm1d, ForwardGraph, Linear, Module, Sequential},
    optim::{AdamConfig, SgdConfig},
    random::Rng,
    train::{AveragingStrategy, ModelAverager},
};
use xiyiml_gpu::{Device, Gpu, GpuEma, GpuOptimizer, GpuTrainingState};

fn path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "xiyi-ema64-{name}-{}.safetensors",
        std::process::id()
    ))
}

fn same(expected: &ModelAverager, actual: &GpuEma) -> Result<()> {
    let a = expected.state_dict()?;
    let b = actual.to_cpu()?.state_dict()?;
    assert_eq!(a.len(), b.len());
    for ((name, x), (other, y)) in a.into_iter().zip(b) {
        assert_eq!(name, other);
        assert_eq!(x.shape(), y.shape());
        assert_eq!(x.dtype(), y.dtype());
        if x.dtype() == DType::I64 {
            assert_eq!(x.data_i64()?, y.data_i64()?);
        } else {
            assert_eq!(x.dtype(), DType::F64);
            for (l, r) in x.data().into_iter().zip(y.data()) {
                assert!((l - r).abs() < 1e-14 * (1. + l.abs()), "{name}: {l} vs {r}");
            }
        }
    }
    Ok(())
}

fn model(seed: u64) -> Result<Sequential> {
    let linear = Linear::new(2, 2, true, &mut Rng::new(seed))?;
    linear.bias.as_ref().unwrap().set_requires_grad(false)?;
    let net = Sequential::new()
        .add(linear)
        .add(BatchNorm1d::new(2, 1e-5, 0.2)?);
    net.to_dtype(DType::F64)?;
    Ok(net)
}

fn batch() -> Result<(Tensor, Tensor)> {
    Ok((
        Tensor::new(vec![1., 2., 3., 4., 1., 0.], [3, 2])?,
        Tensor::new(vec![0., 1., 1., 0., -1., 2.], [3, 2])?,
    ))
}

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn sgd_tracks_replaced_weights_and_running_stats_without_transfers() -> Result<()> {
    let gpu = Gpu::new()?;
    let (x, y) = batch()?;
    for (decay, buffers) in [
        (0.0, false),
        (1., true),
        (0.600000000137, false),
        (0.600000000137, true),
    ] {
        let net = model(7)?;
        let mut runner = Device::Gpu(&gpu).bind_f64(&net)?;
        let mut cpu = ModelAverager::new(AveragingStrategy::Exponential { decay }, buffers)?;
        cpu.update(&net)?;
        let start = gpu.transfer_stats();
        let mut ema = GpuEma::new_f64(&runner, decay, buffers)?;
        assert!(ema.is_f64());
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
        for _ in 0..3 {
            runner.train_mse_batch(&x, &y, 0.01)?;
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
            runner.sync_to_cpu()?;
            cpu.update(&net)?;
            same(&cpu, &ema)?;
        }
        let live = runner.predict(&x)?.data();
        let predicted = ema.with_weights_f64(&runner, |m| m.predict(&x))?.data();
        assert!(
            ema.with_weights_f64::<()>(&runner, |_| Err(Error::InvalidArgument("stop".into())))
                .is_err()
        );
        assert_eq!(live, runner.predict(&x)?.data());
        ema.copy_to_f64(&mut runner)?;
        assert_eq!(predicted, runner.predict(&x)?.data());
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn adam_and_grouped_resume_preserve_and_rebind_ema() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = path("model");
    let (x, y) = batch()?;
    let (a, b) = (model(11)?, model(123)?);
    let mut left = Device::Gpu(&gpu).bind_f64(&a)?;
    let mut right = Device::Gpu(&gpu).bind_f64(&b)?;
    let mut state = GpuTrainingState {
        ema: Some(GpuEma::new_f64(&left, 0.713456789123, true)?),
        ..Default::default()
    };
    assert!(right.save_checkpoint(&path, &state).is_err());
    {
        let mut adam = left.adam(AdamConfig::default())?;
        let mut restored = right.adam(AdamConfig::default())?;
        adam.train_mse_batch(&x, &y)?;
        state.ema.as_mut().unwrap().update()?;
        adam.save_checkpoint(&path, &state)?;
        let mut resumed = restored.load_checkpoint(&path)?;
        assert_eq!(
            adam.train_mse_batch(&x, &y)?,
            restored.train_mse_batch(&x, &y)?
        );
        state.ema.as_mut().unwrap().update()?;
        resumed.ema.as_mut().unwrap().update()?;
        same(
            &state.ema.as_ref().unwrap().to_cpu()?,
            resumed.ema.as_ref().unwrap(),
        )?;
    }
    let mut opt = left.optimizer_f64(AdamConfig::default())?;
    let mut other = right.optimizer_f64(AdamConfig::default())?;
    let batch = left.prepare_mse(&x, &y)?;
    left.optimize_prepared_f64(&mut opt, &batch)?;
    state.ema.as_mut().unwrap().update()?;
    opt.save_checkpoint(&left, &path, &state, None)?;
    let (mut resumed, _) = other.load_checkpoint(&mut right, &path)?;
    assert_eq!(
        left.optimize_prepared_f64(&mut opt, &batch)?,
        right.optimize_prepared_f64(&mut other, &batch)?
    );
    state.ema.as_mut().unwrap().update()?;
    resumed.ema.as_mut().unwrap().update()?;
    same(
        &state.ema.as_ref().unwrap().to_cpu()?,
        resumed.ema.as_ref().unwrap(),
    )?;
    assert_eq!(resumed.ema.unwrap().num_averaged(), 5);
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn tensor_ema_preserves_precision_and_checks_binding_before_restore() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = path("list");
    let upload = |v| gpu.upload_f64(&Tensor::new(vec![v], [1])?);
    let weights = [upload(1.0000000000003)?, upload(2.)?];
    assert!(GpuEma::from_tensors_f64(&[], 0.5).is_err());
    assert!(GpuEma::from_tensors_f64(&weights, f64::NAN).is_err());
    assert!(
        GpuEma::from_tensors_f64(&[weights[0].clone(), weights[0].reshape(&[1, 1])?], 0.5).is_err()
    );
    let decay = 1. - 2f64.powi(-32);
    let mut ema = GpuEma::from_tensors_f64(&weights, decay)?;
    let mut opt = GpuOptimizer::new(
        &weights,
        SgdConfig {
            learning_rate: 1.0,
            ..Default::default()
        },
    )?;
    let grad = [Some(upload(-8.)?), None];
    opt.step_checked(&grad)?;
    ema.update()?;
    let fresh = [upload(0.)?, upload(0.)?];
    ema.copy_to_tensors_f64(&fresh)?;
    assert_eq!(
        fresh[0].to_cpu()?.data()[0],
        1.0000000000003 + 8. * (1. - decay)
    );
    assert_eq!(fresh[1].to_cpu()?.data()[0], 2.);
    ema.save(&path)?;
    same(&ema.to_cpu()?, &GpuEma::load_tensors_f64(&fresh, &path)?)?;
    let state = GpuTrainingState {
        ema: Some(ema),
        ..Default::default()
    };
    let mut restored = GpuOptimizer::new(&fresh, SgdConfig::default())?;
    assert!(
        restored
            .save_tensor_checkpoint(&path, &state, None)
            .is_err()
    );
    opt.save_tensor_checkpoint(&path, &state, None)?;
    let (mut loaded, _) = restored.load_tensor_checkpoint(&path)?;
    same(
        &state.ema.as_ref().unwrap().to_cpu()?,
        loaded.ema.as_ref().unwrap(),
    )?;
    restored.step_checked(&grad)?;
    loaded.ema.as_mut().unwrap().update()?;
    let before = fresh[0].to_cpu()?.data();
    let mut entries = checkpoint::load_named_tensors(&path)?;
    let (_, t) = entries
        .iter_mut()
        .find(|(k, _)| k == "ema/parameter/1")
        .unwrap();
    *t = t.to_dtype(DType::F32)?;
    checkpoint::save_named_tensors(&path, &entries)?;
    assert!(restored.load_tensor_checkpoint(&path).is_err());
    assert_eq!(fresh[0].to_cpu()?.data(), before);
    assert_eq!(restored.steps(), 2);
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn shared_model_paths_round_trip_and_reject_conflicts() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = path("aliases");
    let layer = Linear::new(2, 2, true, &mut Rng::new(7))?;
    layer.to_dtype(DType::F64)?;
    let graph = ForwardGraph::build(|g, x| {
        let a = g.apply_named(x, "left", &layer)?;
        let b = g.apply_named(x, "right", &layer)?;
        g.add(a, b)
    })?;
    let mut runner = Device::Gpu(&gpu).bind_graph_f64(&graph)?;
    let mut ema = runner.ema_f64(0.5)?;
    let mut cpu = ModelAverager::new(AveragingStrategy::Exponential { decay: 0.5 }, false)?;
    cpu.update(&graph)?;
    let (x, y) = batch()?;
    runner.train_mse_batch(&x, &y, 0.001)?;
    ema.update()?;
    runner.sync_to_cpu()?;
    cpu.update(&graph)?;
    same(&cpu, &ema)?;
    cpu.save(&path)?;
    same(&cpu, &GpuEma::load_f64(&runner, &path)?)?;
    let mut entries = checkpoint::load_named_tensors(&path)?;
    let (_, t) = entries
        .iter_mut()
        .find(|(k, _)| k.starts_with("parameter/") && k.ends_with("weight"))
        .unwrap();
    *t = Tensor::full(&t.shape(), 12., DType::F64)?;
    checkpoint::save_named_tensors(&path, &entries)?;
    assert!(GpuEma::load_f64(&runner, &path).is_err());
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn direct_hh_layer_refreshes_the_ema_source() -> Result<()> {
    use xiyiml::snn::{HhCable, HhConfig, HhMorphology, SpikingLayer};
    let gpu = Gpu::new()?;
    let mut shape = HhMorphology::new();
    shape.soma(18.)?;
    let cell = HhCable::new(shape, HhConfig::default(), DType::F64)?;
    let net = SpikingLayer::sequence(cell);
    let mut runner = Device::Gpu(&gpu).bind_f64(&net)?;
    let mut ema = runner.ema_f64(0.613)?;
    let mut expected = ModelAverager::new(AveragingStrategy::Exponential { decay: 0.613 }, false)?;
    expected.update(&net)?;
    let x = Tensor::new(vec![2., 3., 4., 5.], [1, 4, 1])?;
    let dy = Tensor::full(&[1, 4, 1], 1., DType::F64)?;
    runner
        .hh_f64()
        .unwrap()
        .step_gradients(&x, &dy, 1e-5, None)?;
    assert!(ema.update().is_err());
    assert_eq!(ema.num_averaged(), 1);
    ema.update_f64(&runner)?;
    runner.sync_to_cpu()?;
    expected.update(&net)?;
    same(&expected, &ema)
}
