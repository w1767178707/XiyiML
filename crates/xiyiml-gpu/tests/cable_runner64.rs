use xiyiml::{
    DType, Result, Tensor, checkpoint,
    nn::{Module, StepMode},
    optim::AdamConfig,
    snn::{HhCable, HhConfig, HhMorphology, HhSynapse, SpikingLayer},
};
use xiyiml_gpu::{Device, Gpu};

fn layer(rate: bool) -> Result<SpikingLayer<HhCable>> {
    let mut m = HhMorphology::new();
    m.soma(18.)?;
    m.dendrite(0, 22., 1.3, 110.)?;
    let model = HhCable::new(m, HhConfig::default(), DType::F64)?
        .with_trainable_geometry()?
        .with_synapses(vec![HhSynapse {
            v_half: -63.,
            tau: 0.5,
            ..HhSynapse::excitatory(1, 0, 0.1)
        }])?;
    model
        .synapse_log_gains()
        .unwrap()
        .set_requires_grad(false)?;
    Ok(if rate {
        SpikingLayer::rate(model)
    } else {
        SpikingLayer::sequence(model)
    })
}

fn input() -> Result<Tensor> {
    Tensor::new(
        (0..30).map(|i| 2.123456789 + (i % 11) as f64).collect(),
        [3, 5, 2],
    )
}

fn close(a: &Tensor, b: &Tensor, tol: f64) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), DType::F64);
    for (x, y) in a.data().into_iter().zip(b.data()) {
        assert!((x - y).abs() <= tol * (1. + x.abs()), "{x} != {y}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn runner_selects_double_hh_and_matches_vjps_in_all_layouts() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        assert!(Device::Gpu(&gpu).bind(&layer(false)?).is_err());
        return Ok(());
    }
    for rate in [false, true] {
        for mode in [
            StepMode::TimeMajor,
            StepMode::BatchFirst,
            StepMode::TimeLast,
        ] {
            let mut model = layer(rate)?;
            model.set_step_mode(mode);
            let x = match mode {
                StepMode::TimeMajor => input()?.transpose(0, 1)?,
                StepMode::TimeLast => input()?.transpose(1, 2)?,
                _ => input()?,
            };
            let cpu = Device::Cpu.bind(&model)?;
            let mut run = Device::Gpu(&gpu).bind(&model)?;
            assert!(matches!(run.device(), Device::Gpu(_)));
            assert!(run.accelerated().is_none());
            assert!(run.hh_f64().is_some());
            assert!(run.forward_multi(&[]).is_err());
            assert!(run.predict(&x.to_dtype(DType::F32)?).is_err());
            let expected = cpu.predict(&x)?;
            close(&run.forward_multi(&[&x])?[0], &expected, 1e-11);
            let dy = Tensor::new(
                (0..expected.numel()).map(|i| (i as f64).cos()).collect(),
                expected.shape(),
            )?;
            let a = cpu.vjp(&[&x], &[&dy])?;
            let b = run.vjp(&[&x], &[&dy])?;
            close(&a.outputs[0], &b.outputs[0], 1e-11);
            close(
                a.inputs[0].as_ref().unwrap(),
                b.inputs[0].as_ref().unwrap(),
                1e-9,
            );
            for parameter in model.parameters() {
                let (a, b) = (
                    &a.parameters[&parameter.id()],
                    &b.parameters[&parameter.id()],
                );
                assert_eq!(a.is_some(), b.is_some());
                if let (Some(a), Some(b)) = (a, b) {
                    close(a, b, 1e-8);
                }
            }
            assert!(run.vjp(&[&x], &[&dy, &dy]).is_err());
            let mut stream = run.bind_inference(&x)?;
            let y = stream.predict()?;
            close(&y, &expected, 1e-11);
            assert!(stream.write_input(&x.to_dtype(DType::F32)?).is_err());
            let other = x.scale(-0.6)?;
            let many = stream.predict_many(&[x.clone(), other.clone()])?;
            close(&many.select(0, 0)?, &y, 1e-11);
            close(&stream.predict()?, &cpu.predict(&other)?, 1e-11);
            stream.write_input(&x)?;
            if rate {
                assert_eq!(stream.predict_classes()?, cpu.predict_classes(&x)?);
                assert_eq!(run.predict_classes(&x)?, cpu.predict_classes(&x)?);
            } else {
                assert!(stream.predict_classes().is_err());
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn prepared_double_sgd_adam_and_checkpoint_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let host = layer(true)?;
    let source = layer(true)?;
    let mut cpu = Device::Cpu.bind(&host)?;
    let mut run = Device::Gpu(&gpu).bind(&source)?;
    let x = input()?;
    let t = Tensor::full(&[3, 2], -63.5, DType::F64)?;
    let seed = Tensor::new(vec![0.1, 0.2, 0.3, -0.1, 0.05, 0.11], [3, 2])?;
    let batch = run.prepare_mse(&x, &t)?;
    let data = cpu.prepare_mse(&x, &t)?;
    assert!(run.train_prepared(&data, 0.001, 1).is_err());
    assert!(run.train_prepared(&batch, 0.001, 0).is_err());
    assert!(run.prepare_classes(&x, &[]).is_err());
    assert!(run.train_batch(&x, &[2, 0, 1], 0.001).is_err());
    assert!(run.step_objective(&[&x], 0.001).is_err());
    assert!(
        (run.train_mse_batch(&x, &t, 0.001)? - cpu.train_mse_batch(&x, &t, 0.001)?).abs() < 1e-9
    );
    let a = run.train_prepared(&batch, 0.001, 2)?;
    let b = cpu.train_prepared(&data, 0.001, 2)?;
    for (x, y) in a.into_iter().zip(b) {
        assert!((x - y).abs() < 1e-9);
    }
    run.step_gradients(&[&x], &[&seed], 0.001)?;
    cpu.step_gradients(&[&x], &[&seed], 0.001)?;
    close(&run.predict(&x)?, &cpu.predict(&x)?, 1e-10);
    {
        let config = AdamConfig {
            amsgrad: true,
            decoupled_weight_decay: true,
            weight_decay: 1e-4,
            ..Default::default()
        };
        let mut a = run.adam(config.clone())?;
        let mut b = cpu.adam(config)?;
        assert!(a.train_batch(&x, &[0, 2, 0]).is_err());
        assert!(a.step_gradients(&[&x], &[]).is_err());
        assert_eq!(a.steps(), 0);
        a.set_learning_rate(0.0007)?;
        b.set_learning_rate(0.0007)?;
        a.step_gradients(&[&x], &[&seed])?;
        b.step_gradients(&[&x], &[&seed])?;
        assert!((a.train_mse_batch(&x, &t)? - b.train_mse_batch(&x, &t)?).abs() < 1e-8);
        let before = gpu.transfer_stats();
        let first = a.train_prepared(&batch, 2)?;
        assert_eq!(gpu.transfer_stats().waits - before.waits, 2);
        let second = b.train_prepared(&data, 2)?;
        assert_eq!(a.steps(), 4);
        // The two HH readouts are valid logits without a final Linear.
        let labels = [0, 1, 0];
        assert!((a.train_batch(&x, &labels)? - b.train_batch(&x, &labels)?).abs() < 1e-8);
        assert_eq!(a.steps(), 5);
        for (x, y) in first.into_iter().zip(second) {
            assert!((x - y).abs() < 1e-8);
        }
        close(&a.predict(&x)?, &b.predict(&x)?, 1e-8);
    }
    let path = std::env::temp_dir().join(format!("xiyi-f64-hh-{}.safetensors", std::process::id()));
    run.save_weights(&path)?;
    let restored = layer(true)?;
    let result = checkpoint::load_model(&path, &restored);
    std::fs::remove_file(path)?;
    result?;
    close(&restored.forward(&x)?, &run.predict(&x)?, 1e-9);
    for (a, b) in host.parameters().iter().zip(source.parameters()) {
        close(a, &b, 1e-7);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn f64_checked_updates_are_atomic_even_when_only_the_variance_overflows() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let source = layer(false)?;
    let mut cell = xiyiml_gpu::GpuHhCable64::from_cpu_f64(&gpu, source.cell())?;
    let original = cell.channels().to_cpu()?;
    let mut reference = cell.clone();
    let mut a = cell.adam(AdamConfig::default())?;
    let mut b = reference.adam(AdamConfig::default())?;
    let x = gpu.upload_cable_f64(&input()?)?;
    let pass = cell.training(&x, None)?;
    let (_, mut g) = pass.mse_backward(&x)?;
    let good = g.grad_channels.clone();
    // Each individual gradient is finite, yet g*g is outside F64 range.
    g.grad_channels = gpu.upload_cable_f64(&Tensor::full(good.shape(), 1e200, DType::F64)?)?;
    g.check_convergence()?;
    assert!(a.step_checked(&mut cell, &g).is_err());
    assert_eq!(a.steps(), 0);
    assert!(cell.sgd_step_checked(&g, 1e200).is_err());
    close(&cell.channels().to_cpu()?, &original, 0.);
    g.grad_channels = good;
    a.step_checked(&mut cell, &g)?;
    b.step(&mut reference, &g)?;
    assert_eq!(a.steps(), 1);
    close(
        &cell.channels().to_cpu()?,
        &reference.channels().to_cpu()?,
        0.,
    );
    close(
        &cell.geometry_log_gains().unwrap().to_cpu()?,
        &reference.geometry_log_gains().unwrap().to_cpu()?,
        0.,
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn edit_double_topology_resumes_optimizer_without_reading_moments() -> Result<()> {
    use xiyiml::{
        loss,
        optim::{Adam, Optimizer},
    };
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let (mut a, mut b) = (layer(false)?, layer(false)?);
    let config = AdamConfig {
        amsgrad: true,
        learning_rate: 0.0002,
        decoupled_weight_decay: true,
        weight_decay: 0.001,
        ..Default::default()
    };
    let mut opt = Adam::with_config(
        a.parameters()
            .into_iter()
            .filter(Tensor::requires_grad)
            .collect(),
        config.clone(),
    )?;
    let cpu_step = |m: &SpikingLayer<HhCable>, opt: &mut Adam, x: &Tensor| -> Result<f64> {
        opt.zero_grad();
        let loss = loss::mse(&m.forward(x)?, x)?;
        let value = loss.item()?;
        loss.backward()?;
        opt.step()?;
        Ok(value)
    };
    let x = input()?;
    let snapshot = {
        let mut run = Device::Gpu(&gpu).bind(&b)?;
        let mut train = run.adam(config)?;
        for _ in 0..3 {
            let cpu = cpu_step(&a, &mut opt, &x)?;
            let dev = train.train_mse_batch(&x, &x)?;
            assert!((cpu - dev).abs() < 1e-6);
        }
        train.snapshot_hh_adam()?
    };
    let edit = |tree: &mut xiyiml::snn::HhCableEditor| -> Result<()> {
        tree.dendrite(0, 14., 1.4, 100.)?;
        Ok(())
    };
    let bad = a.cell_mut().edit_with_adam(&mut opt, edit)?;
    let map = b.cell_mut().edit_topology(edit)?;
    let mut run = Device::Gpu(&gpu).bind(&b)?;
    assert!(run.resume_hh_adam(&bad, &snapshot).is_err());
    let before = gpu.transfer_stats();
    let mut train = run.resume_hh_adam(&map, &snapshot)?;
    assert_eq!(
        gpu.transfer_stats().downloaded_bytes,
        before.downloaded_bytes
    );
    assert_eq!(train.steps(), 3);
    let x = map.remap_input(&x)?;
    for _ in 0..2 {
        let cpu = cpu_step(&a, &mut opt, &x)?;
        let dev = train.train_mse_batch(&x, &x)?;
        assert!((cpu - dev).abs() < 1e-5, "{cpu} vs {dev}");
    }
    assert_eq!(train.steps(), 5);
    drop(train);
    run.sync_to_cpu()?;
    for (p, q) in a.parameters().iter().zip(b.parameters()) {
        close(p, &q, 1e-7);
    }
    Ok(())
}
