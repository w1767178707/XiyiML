use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module},
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu};

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn rank_group_and_reduction_boundaries() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F32, DType::F64] {
        let rms = nn::RmsNorm::with_shape(&[2], None)?;
        rms.to_dtype(dt)?;
        let x = Tensor::full(&[2, 2], 0.001, dt)?;
        let y = Device::Gpu(&gpu).bind(&rms)?.predict(&x)?;
        let tol = if dt == DType::F32 { 2e-6 } else { 1e-12 };
        for (a, b) in y.data().into_iter().zip(rms.forward(&x)?.data()) {
            assert!((a - b).abs() < tol);
        }
        let m = nn::GroupNorm::new(4, 4, 1e-5)?;
        m.to_dtype(dt)?;
        let net = Device::Gpu(&gpu).bind(&m)?;
        assert!(
            net.predict(&Tensor::full(&[1, 4, 1, 1], 0.25, dt)?)
                .is_err()
        );
        assert_eq!(
            net.predict(&Tensor::full(&[2, 4, 1, 1], 0.25, dt)?)?.data(),
            vec![0.; 8]
        );
    }
    let m = nn::Softmax2d;
    let net = Device::Gpu(&gpu).bind_f64(&m)?;
    for shape in [&[1, 2][..], &[1, 2, 3, 2, 2]] {
        assert!(
            net.predict(&Tensor::full(shape, 0.25, DType::F64)?)
                .is_err()
        );
    }
    for shape in [&[2, 3, 4][..], &[1, 2, 3, 4]] {
        let x = Tensor::full(shape, 1., DType::F64)?;
        assert!(net.predict(&x)?.data().iter().all(|v| *v == 0.5));
        assert!(
            net.vjp(&[&x], &[&x])?.inputs[0]
                .as_ref()
                .unwrap()
                .data()
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
    }
    let x = gpu.upload(&Tensor::full(&[1], 1., DType::F32)?)?;
    assert!(x.var_dim(0, usize::MAX, false)?.to_cpu()?.item()?.is_nan());
    assert!(x.std_dim(0, 1, false)?.to_cpu()?.item()?.is_nan());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn exact_sgd_rate_and_explicit_shared_storage() -> Result<()> {
    let gpu = Gpu::new()?;
    let lr = 1.0 + 2f64.powi(-30);
    let t = Tensor::new(vec![1.], vec![1, 1])?;
    for dev in [Device::Cpu, Device::Gpu(&gpu)] {
        let m = nn::Linear::new(1, 1, false, &mut Rng::new(5))?;
        m.to_dtype(DType::F64)?;
        m.weight.assign(&[1.])?;
        let mut r = dev.bind(&m)?;
        r.step_gradients(&[&t], &[&t], lr)?;
        r.sync_to_cpu()?;
        assert_eq!(m.weight.data(), [1. - lr]);
        let target = Tensor::full(&[1, 1], 0., DType::F64)?;
        let b = r.prepare_mse(&t, &target)?;
        assert!(r.train_prepared(&b, f64::NAN, 1).is_err());
        r.train_prepared(&b, lr, 1)?;
        r.sync_to_cpu()?;
        assert_eq!(m.weight.data(), [(1. - lr) * (1. - 2. * lr)]);
    }
    macro_rules! test_alias {
        ($upload:ident,$dt:expr) => {{
            let mut v = gpu.$upload(&Tensor::new_with_dtype(vec![-1., 2.], [2], $dt)?)?;
            let view = v.reshape(&[1, 2])?;
            let alias = v.clone();
            v.update_shared(|t| t.relu_())?;
            assert_eq!(view.to_cpu()?.data(), [0., 2.]);
            assert_eq!(alias.to_cpu()?.data(), [0., 2.]);
            assert!(v.copy_(&view).is_err());
            v.copy_(&alias)?;
            v.threshold_(3., -1.)?;
            assert_eq!(view.to_cpu()?.data(), [0., 2.]);
        }};
    }
    test_alias!(upload, DType::F32);
    test_alias!(upload_f64, DType::F64);
    let mut input = gpu.upload(&Tensor::new_with_dtype(vec![-2., 1.], [2], DType::F32)?)?;
    let view = input.reshape(&[1, 2])?;
    let mut program = gpu.bind_compute(|| {
        input.update_shared(|t| t.relu_())?;
        Ok(vec![view.scale(2.)?])
    })?;
    assert_eq!(view.to_cpu()?.data(), [-2., 1.]);
    program.replay()?;
    assert_eq!(program.snapshot(0)?.to_cpu()?.data(), [0., 2.]);
    input.copy_(&gpu.upload(&Tensor::new_with_dtype(vec![4., -3.], [2], DType::F32)?)?)?;
    program.replay()?;
    assert_eq!(view.to_cpu()?.data(), [4., 0.]);
    assert_eq!(program.snapshot(0)?.to_cpu()?.data(), [8., 0.]);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan with shaderFloat64"]
fn scheduled_resume_replays_training_on_all_backends() -> Result<()> {
    use xiyiml::{
        optim::AdamConfig,
        scheduler::{LrScheduler, Scheduler},
    };
    use xiyiml_gpu::GpuTrainingState;
    let gpu = Gpu::new()?;
    let path = std::env::temp_dir().join(format!("xiyi-ann-resume-{}.nfg", std::process::id()));
    let state = GpuTrainingState {
        epoch: 3,
        batch: 7,
        rng: Some(Rng::new(97)),
        ..Default::default()
    };
    for dev in [Device::Cpu, Device::Gpu(&gpu)] {
        for dt in [DType::F32, DType::F64] {
            let mut rng = Rng::new(3);
            let m = nn::Sequential::new()
                .add(nn::Linear::new(3, 4, true, &mut rng)?)
                .add(nn::BatchNorm1d::new(4, 1e-5, 0.1)?)
                .add(nn::Dropout::new(0.25, 42)?)
                .add(nn::Linear::new(4, 2, true, &mut rng)?);
            m.to_dtype(dt)?;
            let x =
                Tensor::new_with_dtype((0..12).map(|i| (i as f64).sin()).collect(), [4, 3], dt)?;
            let target = Tensor::full(&[4, 2], 0.4, dt)?;
            let mut r = dev.bind(&m)?;
            let b = r.prepare_mse(&x, &target)?;
            let config = AdamConfig {
                weight_decay: 0.05,
                amsgrad: true,
                decoupled_weight_decay: true,
                ..Default::default()
            };
            let (expected, prediction, schedule) = {
                let mut a = r.adam(config)?;
                let mut s = LrScheduler::step_lr(&a, 2, 0.5)?;
                a.train_prepared(&b, 1)?;
                a.advance_schedule(&mut s, None)?;
                a.train_prepared(&b, 1)?;
                a.advance_schedule(&mut s, None)?;
                assert_eq!(a.learning_rate(), 0.0005);
                a.save_scheduled_checkpoint(&path, &state, &s)?;
                let losses = a.train_prepared(&b, 2)?;
                assert!(a.load_checkpoint(&path).is_err());
                assert_eq!(a.steps(), 4);
                use xiyiml::checkpoint::{load_named_tensors, save_named_tensors};
                let mut records = load_named_tensors(&path)?;
                let bad = path.with_extension("invalid.nfg");
                if matches!(dev, Device::Cpu) {
                    let before = records.len();
                    records.retain(|(k, _)| !k.starts_with("rng/"));
                    assert!(records.len() < before);
                } else {
                    let (_, cfg) = records
                        .iter_mut()
                        .find(|(k, _)| k == "adam/config")
                        .unwrap();
                    let mut values = cfg.data();
                    values[0] *= 2.;
                    *cfg = Tensor::new(values, [7])?;
                }
                save_named_tensors(&bad, &records)?;
                assert!(a.load_scheduled_checkpoint(&bad).is_err());
                std::fs::remove_file(bad).unwrap();
                assert_eq!(a.steps(), 4);
                assert_eq!(a.learning_rate(), 0.0005);
                (losses, a.predict(&x)?.data(), s)
            };
            let mut r = dev.bind(&m)?;
            let b = r.prepare_mse(&x, &target)?;
            {
                let mut a = r.adam(Default::default())?;
                let (restored, mut s) = a.load_scheduled_checkpoint(&path)?;
                assert_eq!((restored.epoch, restored.batch), (3, 7));
                assert_eq!(
                    restored.rng.unwrap().state_dict(),
                    state.rng.as_ref().unwrap().state_dict()
                );
                assert_eq!(a.steps(), 2);
                assert_eq!(s.state_dict(), schedule.state_dict());
                assert_eq!(a.learning_rate(), 0.0005);
                assert_eq!(a.train_prepared(&b, 2)?, expected);
                assert_eq!(a.predict(&x)?.data(), prediction);
                a.advance_schedule(&mut s, None)?;
                assert_eq!(a.advance_schedule(&mut s, None)?, 0.00025);
                let mut cosine = LrScheduler::cosine(&a, 1, 0.)?;
                cosine.advance(&mut a, None)?;
                assert_eq!(a.learning_rate(), 0.);
                assert!(a.save_scheduled_checkpoint(&path, &state, &s).is_err());
                let mut linear = LrScheduler::linear(&[0.01], 0.1, 1., 3)?;
                linear.apply(&mut a)?;
                linear.advance(&mut a, None)?;
                assert!((a.learning_rate() - 0.004).abs() < 1e-14);
            }
            r.save_checkpoint(&path, &state)?;
            let losses = r.train_prepared(&b, 0.03, 2)?;
            let _state = r.load_checkpoint(&path)?;
            assert_eq!(r.train_prepared(&b, 0.03, 2)?, losses);
        }
    }
    std::fs::remove_file(path).unwrap();
    Ok(())
}
