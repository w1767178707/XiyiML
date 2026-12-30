use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    optim::{Optimizer, Sgd, SgdConfig},
    random::Rng,
    scheduler::LrScheduler,
};
use xiyiml_gpu::{Gpu, GpuMomentum};

fn config(nesterov: bool) -> SgdConfig {
    SgdConfig {
        learning_rate: 0.125,
        momentum: 0.75,
        dampening: if nesterov { 0. } else { 0.25 },
        weight_decay: 0.125,
        nesterov,
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn momentum_matches_cpu_and_restores_history() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = std::env::temp_dir().join(format!("xiyi-gpu-momentum-{}.bin", std::process::id()));
    macro_rules! compare {
        ($dt:expr,$upload:ident) => {{
            for nesterov in [false, true] {
                let make = |a: f64, b: f64| Tensor::new_with_dtype(vec![a, b], [2], $dt);
                let cpu = [make(2., -1.)?, make(0.5, 1.)?];
                for p in &cpu {
                    p.set_requires_grad(true)?;
                }
                let params = [gpu.$upload(&cpu[0])?, gpu.$upload(&cpu[1])?];
                let mut opt = GpuMomentum::new(&params, config(nesterov))?;
                let mut reference = Sgd::with_config(cpu.to_vec(), config(nesterov))?;
                let g = gpu.$upload(&make(0.5, -0.25)?)?;
                let bad = gpu.$upload(&Tensor::full(&[1], 0., $dt)?)?;
                let nan = gpu.$upload(&make(f64::NAN, 0.)?)?;
                assert!(nan.to_cpu()?.data()[0].is_nan());
                let mut schedule = LrScheduler::step_lr(&opt, 1, 0.5)?;
                for round in 0..4 {
                    let active = [round != 2, round != 0];
                    let grads = active.map(|a| a.then(|| g.clone()));
                    let before = gpu.transfer_stats();
                    if round == 3 {
                        opt.step_checked(&grads)?;
                    } else {
                        opt.step(&grads)?;
                    }
                    let delta = gpu.transfer_stats().since(before);
                    assert_eq!(
                        (delta.downloaded_bytes, delta.uploaded_bytes, delta.waits),
                        if round == 3 { (4, 0, 1) } else { (0, 0, 0) }
                    );
                    reference.zero_grad();
                    for (x, use_it) in cpu.iter().zip(active) {
                        if use_it {
                            x.backward_with_grad(&[0.5, -0.25])?;
                        }
                    }
                    reference.step()?;
                    for (p, x) in params.iter().zip(&cpu) {
                        assert_eq!(p.to_cpu()?.data(), x.data());
                    }
                    if round == 0 {
                        opt.save(&path)?;
                        let mut restored = GpuMomentum::new(&params, SgdConfig::default())?;
                        restored.load(&path)?;
                        assert_eq!(restored.steps(), 1);
                        assert_eq!(restored.config().nesterov, nesterov);
                        let unchanged = params[0].to_cpu()?.data();
                        assert!(
                            restored
                                .step(&[Some(g.clone()), Some(bad.clone())])
                                .is_err()
                        );
                        assert!(
                            restored
                                .step_checked(&[Some(g.clone()), Some(nan.clone())])
                                .is_err()
                        );
                        assert_eq!(params[0].to_cpu()?.data(), unchanged);
                        assert_eq!(restored.steps(), 1);
                        assert!(restored.set_learning_rate(f64::NAN).is_err());
                        assert_eq!(restored.learning_rate(), 0.125);
                        schedule.advance(&mut restored, None)?;
                        assert_eq!(restored.learning_rate(), 0.0625);
                        reference.set_learning_rate(0.0625)?;
                        opt = restored;
                    }
                }
                assert!(GpuMomentum::new(&[g.clone(), g.clone()], config(false)).is_err());
                let mut invalid = config(true);
                invalid.dampening = 0.5;
                assert!(GpuMomentum::new(&params, invalid).is_err());
                let other = gpu.$upload(&Tensor::full(&[1, 2], 0., $dt)?)?;
                let mut wrong = GpuMomentum::new(&[other, g], config(true))?;
                assert!(wrong.load(&path).is_err());
                assert_eq!(wrong.steps(), 0);
            }
        }};
    }
    compare!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        compare!(DType::F64, upload_f64);
    }
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn accelerated_checks_bindings_and_frozen_parameters() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(2, 1, true, &mut Rng::new(33))?;
    layer.to_dtype(DType::F32)?;
    layer.bias.as_ref().unwrap().set_requires_grad(false)?;
    let mut model = gpu.accelerate(&layer)?;
    let mut other = gpu.accelerate(&layer)?;
    let mut optimizer = model.momentum(config(true))?;
    let x = gpu.upload(&Tensor::full(&[2, 2], 1., DType::F32)?)?;
    let dy = gpu.upload(&Tensor::full(&[2, 1], 1., DType::F32)?)?;
    let mut grads = model.vjp(&[&x], &[&dy])?.parameters;
    let before = model.forward(&x)?.to_cpu()?.data();
    assert!(
        other
            .apply_momentum_gradients(&mut optimizer, &grads)
            .is_err()
    );
    grads[1] = Some(gpu.upload(&Tensor::full(&[1], 1., DType::F32)?)?);
    assert!(
        model
            .apply_momentum_gradients(&mut optimizer, &grads)
            .is_err()
    );
    assert_eq!(optimizer.steps(), 0);
    grads[1] = None;
    let stats = gpu.transfer_stats();
    model.apply_momentum_gradients(&mut optimizer, &grads)?;
    let stats = gpu.transfer_stats().since(stats);
    assert_eq!(
        (stats.downloaded_bytes, stats.uploaded_bytes, stats.waits),
        (0, 0, 0)
    );
    assert_eq!(optimizer.steps(), 1);
    assert_ne!(model.forward(&x)?.to_cpu()?.data(), before);
    Ok(())
}
