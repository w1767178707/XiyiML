use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig},
    checkpoint,
    nn::{BatchNorm1d, Dropout, Linear, Module, Sequential},
    optim::{AdagradConfig, AdamConfig, ParameterGroupState, RmspropConfig, SgdConfig},
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
};
use xiyiml_gpu::{Device, Gpu, GpuOptimizer, GpuTrainingState, InplaceMode};

fn progress() -> Result<GpuTrainingState> {
    Ok(GpuTrainingState {
        epoch: 13,
        batch: 7,
        rng: Some(Rng::new(37)),
        scaler: Some(GradScaler::new(GradScalerConfig::default())?),
        ema: None,
    })
}
fn assert_progress(a: &GpuTrainingState, b: &GpuTrainingState) -> Result<()> {
    assert_eq!((a.epoch, a.batch), (b.epoch, b.batch));
    assert_eq!(
        a.rng.as_ref().unwrap().state_dict(),
        b.rng.as_ref().unwrap().state_dict()
    );
    assert_eq!(
        a.scaler.as_ref().unwrap().to_bytes()?,
        b.scaler.as_ref().unwrap().to_bytes()?
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan with shaderFloat64"]
fn tensor_checkpoint_keeps_aliases_precision_and_slot_order() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    let path = std::env::temp_dir().join(format!(
        "xiyi-tensor-groups-{}.safetensors",
        std::process::id()
    ));
    macro_rules! run {
        ($upload:ident,$dtype:expr) => {{
            let upload = |v| gpu.$upload(&Tensor::full(&[2], v, $dtype)?);
            let weights = [upload(1.0000000000001)?, upload(-0.1234567890123)?];
            let groups = [
                ParameterGroupState {
                    parameter_indices: vec![1],
                    learning_rate: 0.031,
                    weight_decay: 0.1,
                },
                ParameterGroupState {
                    parameter_indices: vec![0],
                    learning_rate: 0.0010000000007,
                    weight_decay: 0.,
                },
            ];
            let mut opt = GpuOptimizer::with_groups(&weights, &groups, AdamConfig::default())?;
            let mut lr = LrScheduler::step_lr(&opt, 1, 0.5)?;
            let g = upload(0.213457801234)?;
            opt.step_checked(&[Some(g.clone()), None])?;
            lr.advance(&mut opt, None)?;
            let state = progress()?;
            let before = gpu.transfer_stats();
            opt.save_tensor_checkpoint(&path, &state, Some(&lr))?;
            assert_eq!(gpu.transfer_stats().since(before).waits, 1);
            let fresh = [upload(0.)?, upload(0.)?];
            let view = fresh[1].reshape(&[1, 2])?;
            let mut resumed = GpuOptimizer::with_groups(&fresh, &groups, AdamConfig::default())?;
            assert!(resumed.load(&path).is_err());
            let (saved, scheduler) = resumed.load_tensor_checkpoint(&path)?;
            assert_progress(&state, &saved)?;
            assert_eq!(lr.state_dict(), scheduler.unwrap().state_dict());
            assert_eq!(resumed.parameter_groups(), opt.parameter_groups());
            assert_eq!(resumed.parameter_steps(), &[1, 0]);
            assert_eq!(view.to_cpu()?.data(), weights[1].to_cpu()?.data());
            let grads = [Some(g.clone()), Some(g)];
            opt.step_checked(&grads)?;
            resumed.step_checked(&grads)?;
            for (a, b) in weights.iter().zip(&fresh) {
                assert_eq!(a.to_cpu()?.data(), b.to_cpu()?.data());
            }
            let mut entries = checkpoint::load_named_tensors(&path)?;
            let (_, broken) = entries
                .iter_mut()
                .find(|(name, _)| name == "extra/optimizer.weight.1")
                .unwrap();
            *broken = Tensor::full(&[2], 30., $dtype)?;
            checkpoint::save_named_tensors(&path, &entries)?;
            assert!(resumed.load_tensor_checkpoint(&path).is_err());
            assert_eq!(resumed.parameter_steps(), &[2, 1]);
            for (a, b) in weights.iter().zip(&fresh) {
                assert_eq!(a.to_cpu()?.data(), b.to_cpu()?.data());
            }
            opt.save_tensor_checkpoint(&path, &state, None)?;
            let (_, lr) = resumed.load_tensor_checkpoint(&path)?;
            assert!(lr.is_none());
        }};
    }
    run!(upload, DType::F32);
    run!(upload_f64, DType::F64);
    std::fs::remove_file(path)?;
    Ok(())
}

fn model(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    let net = Sequential::new()
        .add(Linear::new(2, 4, true, &mut rng)?)
        .add(BatchNorm1d::new(4, 1e-5, 0.2)?)
        .add(Dropout::new(0.25, seed)?)
        .add(Linear::new(4, 2, true, &mut rng)?);
    net.to_dtype(DType::F64)?;
    Ok(net)
}

#[test]
#[ignore = "requires hardware Vulkan with shaderFloat64"]
fn runner_resume_checks_all_groups_and_restores_rng_and_norm() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = std::env::temp_dir().join(format!("xiyi-f64-resume-{}.nfg", std::process::id()));
    let (a, b) = (model(1)?, model(1928)?);
    let mut runner = Device::Gpu(&gpu).bind_f64(&a)?;
    let mut resumed = Device::Gpu(&gpu).bind_f64(&b)?;
    let groups = [(0.01400000000011, 0.01), (0.03, 0.)];
    let select = |name: &str, _: &Tensor| usize::from(name.ends_with("bias"));
    let mut opt = runner.optimizer_by_name_f64(&groups, select, RmspropConfig::default())?;
    let mut restored = resumed.optimizer_by_name_f64(&groups, select, RmspropConfig::default())?;
    let mut schedule = LrScheduler::step_lr(&opt, 1, 0.75)?;
    let x = Tensor::new(vec![-1., 2., 3., -4., 0.5, 0.4], [3, 2])?;
    let batch = runner.prepare_classes(&x, &[0, 0, 1])?;
    let t = Tensor::new(vec![3., 4., 5., -1., 0., -0.8], [3, 2])?;
    let mse = runner.prepare_mse(&x, &t)?;
    assert!(runner.optimize_prepared_f64(&mut restored, &mse).is_err());
    let start = gpu.transfer_stats();
    runner.optimize_prepared_f64(&mut opt, &mse)?;
    let delta = gpu.transfer_stats().since(start);
    assert_eq!(
        (delta.waits, delta.downloaded_bytes, delta.uploaded_bytes),
        (1, 12, 0)
    );
    schedule.advance(&mut opt, None)?;
    let state = progress()?;
    opt.save_checkpoint(&runner, &path, &state, Some(&schedule))?;
    assert!(opt.save_tensor_checkpoint(&path, &state, None).is_err());
    let mut wrong = resumed.optimizer_by_name_f64(&groups, select, AdagradConfig::default())?;
    assert!(wrong.load_checkpoint(&mut resumed, &path).is_err());
    assert_eq!(wrong.steps(), 0);
    let (saved, lr) = restored.load_checkpoint(&mut resumed, &path)?;
    assert_progress(&state, &saved)?;
    assert_eq!(lr.unwrap().state_dict(), schedule.state_dict());
    assert_eq!(opt.parameter_groups(), restored.parameter_groups());
    // A separately bound optimizer must not silently write the replaced weights.
    assert!(resumed.optimize_prepared_f64(&mut wrong, &batch).is_err());
    let bad = runner.prepare_mse(&x, &Tensor::full(&[3, 2], f64::NAN, DType::F64)?)?;
    assert!(runner.optimize_prepared_f64(&mut opt, &bad).is_err());
    assert_eq!(opt.steps(), 1);
    for prepared in [&batch, &mse, &batch] {
        assert_eq!(
            runner.optimize_prepared_f64(&mut opt, prepared)?,
            resumed.optimize_prepared_f64(&mut restored, prepared)?
        );
    }
    runner.sync_to_cpu()?;
    resumed.sync_to_cpu()?;
    assert_eq!(a.rng_states(), b.rng_states());
    for (u, v) in a.parameters().iter().zip(b.parameters()) {
        assert_eq!(u.data(), v.data());
    }
    for ((_, u), (_, v)) in a.named_buffers().iter().zip(b.named_buffers()) {
        assert_eq!(u.data(), v.data());
    }
    // Rejection late in restore must not publish even the earlier staged weights.
    let mut records = checkpoint::load_named_tensors(&path)?;
    let (_, late) = records
        .iter_mut()
        .find(|(k, _)| k.starts_with("graph64/stats/"))
        .unwrap();
    *late = Tensor::full(&[1], 0., DType::F64)?;
    checkpoint::save_named_tensors(&path, &records)?;
    assert!(restored.load_checkpoint(&mut resumed, &path).is_err());
    assert_eq!(restored.steps(), 4);
    assert_eq!(
        runner.optimize_prepared_f64(&mut opt, &mse)?,
        resumed.optimize_prepared_f64(&mut restored, &mse)?
    );
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan with shaderFloat64"]
fn resident_custom_loss_rejects_overflow_and_preserves_frozen_slot() -> Result<()> {
    let gpu = Gpu::new()?;
    let net = Linear::new(1, 1, true, &mut Rng::new(80))?;
    net.to_dtype(DType::F64)?;
    net.weight.set_requires_grad(false)?;
    let w = net.weight.item()?;
    let b = net.bias.as_ref().unwrap().item()?;
    let mut runner = Device::Gpu(&gpu).bind_f64(&net)?;
    let lr = 0.012345678901231;
    let mut opt = runner.optimizer_f64(SgdConfig {
        learning_rate: lr,
        ..Default::default()
    })?;
    assert_eq!(opt.parameter_groups()[0].parameter_indices, &[1]);
    let x = gpu.upload_f64(&Tensor::full(&[1, 1], 1., DType::F64)?)?;
    let y = runner
        .optimize_with_loss_f64(&mut opt, &[&x], |out| Ok((out[0].clone(), vec![x.clone()])))?;
    assert!((y - w - b).abs() < 1e-14);
    runner.sync_to_cpu()?;
    assert_eq!(net.weight.item()?, w);
    assert_eq!(net.bias.as_ref().unwrap().item()?, b - lr);
    assert_eq!(opt.parameter_steps(), &[0, 1]);
    let mut adaptive = runner.optimizer_f64(AdagradConfig::default())?;
    let huge = gpu.upload_f64(&Tensor::full(&[1, 1], 1e250, DType::F64)?)?;
    assert!(
        runner
            .optimize_with_loss_f64(&mut adaptive, &[&x], |out| Ok((out[0].clone(), vec![huge])))
            .is_err()
    );
    assert_eq!(adaptive.steps(), 0);
    runner.sync_to_cpu()?;
    assert_eq!(net.bias.as_ref().unwrap().item()?, b - lr);
    let before = gpu.transfer_stats();
    let grads = runner.vjp_resident_f64(&[&x], &[&x])?;
    runner.apply_optimizer_gradients_f64(&mut opt, &grads.parameters)?;
    let delta = gpu.transfer_stats().since(before);
    assert_eq!(
        (delta.waits, delta.downloaded_bytes, delta.uploaded_bytes),
        (0, 0, 0)
    );
    assert_eq!(opt.parameter_steps(), &[0, 2]);
    runner.sync_to_cpu()?;
    assert_eq!(net.bias.as_ref().unwrap().item()?, b - lr - lr);
    Ok(())
}
