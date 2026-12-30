use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    checkpoint,
    nn::{Linear, Module},
    optim::{AdamConfig, ParameterGroupState},
    random::Rng,
    scheduler::{CyclicConfig, LrScheduler, Scheduler},
};
use xiyiml_gpu::{AcceleratedAdam16, Gpu, GpuTrainingState, Target};

fn weights(opt: &AcceleratedAdam16<'_>) -> Result<Vec<Vec<f64>>> {
    opt.model()
        .parameters()
        .iter()
        .map(|t| Ok(t.to_cpu()?.data()))
        .collect()
}

fn progress() -> Result<GpuTrainingState> {
    Ok(GpuTrainingState {
        epoch: 5,
        batch: 123,
        rng: Some(Rng::new(911)),
        scaler: Some(GradScaler::new(GradScalerConfig {
            init_scale: 4.,
            growth_interval: 2,
            ..Default::default()
        })?),
        ema: None,
    })
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn compact_adamw_scheduled_resume_is_exact_and_atomic() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let path = std::env::temp_dir().join(format!(
            "xiyi-compact-{}-{dt:?}.safetensors",
            std::process::id()
        ));
        let layer = Linear::new(3, 1, true, &mut Rng::new(7))?;
        layer.to_dtype(DType::F32)?;
        let mut net = gpu.accelerate16(&layer, dt)?;
        net.set_round_before_bias(true);
        net.set_f16_accumulation(dt == DType::F16 && gpu.supports_f16())?;
        let mut opt = net.adam_by_name(
            &[(0.025, 0.1), (0.125, 0.)],
            |name, _| usize::from(name.ends_with("bias")),
            AdamConfig {
                amsgrad: true,
                decoupled_weight_decay: true,
                ..Default::default()
            },
        )?;
        let mut lr = LrScheduler::cyclic_groups_with_momentum(
            &opt,
            &[0.025, 0.125],
            &[0.1, 0.25],
            CyclicConfig::new(3),
            &[0.8, 0.7],
            &[0.9, 0.85],
        )?;
        lr.apply(&mut opt)?;
        let mut state = progress()?;
        let x = gpu.upload16(&Tensor::new_with_dtype(vec![0.5, 0.25, 0.75], [1, 3], dt)?)?;
        let y = gpu.upload(&Tensor::full(&[1, 1], 1., DType::F32)?)?;
        let train = |opt: &mut AcceleratedAdam16<'_>,
                     lr: &mut LrScheduler,
                     s: &mut GpuTrainingState|
         -> Result<f64> {
            let (loss, outcome) = opt.step(&x, Target::Mse(&y), s.scaler.as_mut().unwrap())?;
            assert_eq!(outcome, StepOutcome::Applied);
            lr.advance(opt, None)?;
            loss.to_cpu()?.item()
        };
        train(&mut opt, &mut lr, &mut state)?;
        let before = weights(&opt)?;
        let rates = opt.parameter_groups();
        assert_ne!(rates[0].learning_rate, rates[1].learning_rate);
        assert_ne!(opt.group_configs()[0].beta1, opt.group_configs()[1].beta1);
        assert_eq!(opt.parameter_steps(), &[1, 1]);
        let marker = gpu.transfer_stats();
        opt.save_checkpoint(&path, &state, Some(&lr))?;
        assert_eq!(gpu.transfer_stats().since(marker).waits, 1);
        let other = Linear::new(3, 1, true, &mut Rng::new(93))?;
        other.to_dtype(DType::F32)?;
        let mut fresh = gpu.accelerate16(&other, dt)?;
        let (mut loaded, mut saved, scheduler) = fresh.resume_adam(&path)?;
        let mut rebound = scheduler.unwrap();
        assert_eq!(weights(&loaded)?, before);
        assert_eq!(loaded.parameter_groups(), rates);
        assert_eq!(loaded.parameter_steps(), opt.parameter_steps());
        assert_eq!(loaded.state_bytes(), 48);
        assert!(loaded.config().decoupled_weight_decay && loaded.config().amsgrad);
        assert_eq!(lr.state_dict(), rebound.state_dict());
        assert_eq!((saved.epoch, saved.batch), (5, 123));
        assert_eq!(
            saved.rng.as_ref().unwrap().state_dict(),
            state.rng.as_ref().unwrap().state_dict()
        );
        for _ in 0..4 {
            assert_eq!(
                state.scaler.as_ref().unwrap().to_bytes()?,
                saved.scaler.as_ref().unwrap().to_bytes()?
            );
            assert_eq!(
                train(&mut opt, &mut lr, &mut state)?,
                train(&mut loaded, &mut rebound, &mut saved)?
            );
            assert_eq!(weights(&opt)?, weights(&loaded)?);
            assert_eq!(lr.state_dict(), rebound.state_dict());
        }
        let snapshot = weights(&loaded)?;
        let old = loaded.parameter_groups();
        let mut records = checkpoint::load_named_tensors(&path)?;
        let history = records
            .iter_mut()
            .find(|(k, _)| k == "packed/history/1")
            .unwrap();
        history.1 = Tensor::from_f32_values(vec![0., 1., 0.], vec![1, 3])?;
        checkpoint::save_named_tensors(&path, &records)?;
        assert!(loaded.load_checkpoint(&path).is_err());
        assert_eq!(weights(&loaded)?, snapshot);
        assert_eq!(loaded.parameter_groups(), old);
        assert_eq!(loaded.steps(), 5);
        assert_eq!(
            train(&mut opt, &mut lr, &mut state)?,
            train(&mut loaded, &mut rebound, &mut saved)?
        );
        assert_eq!(weights(&opt)?, weights(&loaded)?);
        std::fs::remove_file(path).unwrap();
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn compact_groups_override_settings_and_reject_invalid_partitions() -> Result<()> {
    let gpu = Gpu::new()?;
    let dt = DType::F16;
    let layer = Linear::new(1, 1, true, &mut Rng::new(2))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[0.])?;
    layer.bias.as_ref().unwrap().assign(&[0.])?;
    let mut net = gpu.accelerate16(&layer, dt)?;
    let group = |parameter_indices, learning_rate| ParameterGroupState {
        parameter_indices,
        learning_rate,
        weight_decay: 0.,
    };
    for invalid in [
        vec![group(vec![1], 0.1)],
        vec![group(vec![0, 0], 0.1)],
        vec![group(vec![0, 2], 0.1)],
        vec![group(vec![0, 1], -1.)],
    ] {
        assert!(
            net.adam_with_groups(&invalid, AdamConfig::default())
                .is_err()
        );
    }
    let mut opt = net.adam_with_groups(
        &[group(vec![1], 0.25), group(vec![0], 0.125)],
        AdamConfig::default(),
    )?;
    let x = gpu.upload16(&Tensor::full(&[1, 1], 1., dt)?)?;
    let y = gpu.upload(&Tensor::full(&[1, 1], 1., DType::F32)?)?;
    let mut state = progress()?;
    let s = state.scaler.as_mut().unwrap();
    let (_, result) = opt.step(&x, Target::Mse(&y), s)?;
    assert_eq!(result, StepOutcome::Applied);
    assert_eq!(weights(&opt)?, vec![vec![0.125], vec![0.25]]);
    let old = opt.parameter_groups();
    assert!(opt.set_group_learning_rate(1, f64::NAN).is_err());
    assert!(opt.set_group_learning_rate(2, 0.01).is_err());
    assert_eq!(opt.parameter_groups(), old);
    let bad = gpu.upload(&Tensor::full(&[1, 1], f64::INFINITY, DType::F32)?)?;
    let (_, result) = opt.step_with_loss(&[&x], s, |ys| Ok((ys[0].sum()?, vec![bad])))?;
    assert_eq!(result, StepOutcome::SkippedNonFinite);
    assert_eq!(opt.parameter_steps(), &[1, 1]);
    assert_eq!(weights(&opt)?, vec![vec![0.125], vec![0.25]]);
    let path = std::env::temp_dir().join(format!("xiyi-compact-extra-{}.xiyi", std::process::id()));
    let extra = [("order".to_owned(), Tensor::from_i64(vec![3, 2, 1], [3])?)];
    opt.save_checkpoint_with_extras(&path, &state, None, &extra)?;
    assert!(opt.load_checkpoint(&path).is_err());
    opt.set_group_learning_rate(0, 0.1)?;
    let (_, schedule, extra) = opt.load_checkpoint_with_extras(&path)?;
    assert!(schedule.is_none());
    assert_eq!(extra[0].1.data_i64()?, vec![3, 2, 1]);
    assert_eq!(opt.parameter_groups(), old);
    drop(opt);
    let mut wrong = net.adam(AdamConfig::default())?;
    assert!(wrong.load_checkpoint_with_extras(&path).is_err());
    std::fs::remove_file(path).unwrap();
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn compact_frozen_slots_restore_with_storage_and_graph_guards() -> Result<()> {
    let gpu = Gpu::new()?;
    let dt = DType::BF16;
    let layer = Linear::new(1, 1, true, &mut Rng::new(2))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.set_requires_grad(false)?;
    let mut net = gpu.accelerate16(&layer, dt)?;
    let mut opt = net.adam(AdamConfig::default())?;
    let frozen = weights(&opt)?[0].clone();
    let order = opt.parameter_groups();
    assert_eq!(order[0].parameter_indices, vec![1]);
    let mut state = progress()?;
    let x = gpu.upload16(&Tensor::full(&[1, 1], 1., dt)?)?;
    let y = gpu.upload(&Tensor::full(&[1, 1], 7., DType::F32)?)?;
    let (_, status) = opt.step(&x, Target::Mse(&y), state.scaler.as_mut().unwrap())?;
    assert_eq!(status, StepOutcome::Applied);
    assert_eq!(opt.parameter_steps(), &[0, 1]);
    assert_eq!(weights(&opt)?[0], frozen);
    let path = std::env::temp_dir().join(format!(
        "xiyi-resume-frozen-{}.safetensors",
        std::process::id()
    ));
    opt.save_checkpoint(&path, &state, None)?;
    let stale = LrScheduler::step_lr(&opt, 1, 0.5)?;
    opt.set_learning_rate(0.1)?;
    assert!(opt.save_checkpoint(&path, &state, Some(&stale)).is_err());
    let mut mismatch = gpu.accelerate16(&layer, DType::F16)?;
    assert!(mismatch.resume_adam(&path).is_err());
    layer.weight.set_requires_grad(true)?;
    assert!(opt.load_checkpoint(&path).is_err());
    layer.weight.set_requires_grad(false)?;
    let _ = opt.load_checkpoint(&path)?;
    assert_eq!(opt.parameter_groups(), order);
    assert_eq!(opt.state_bytes(), 8);
    assert_eq!(opt.parameter_steps(), &[0, 1]);
    std::fs::remove_file(path).unwrap();
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn migrate_weights_explicitly_across_plan_changes_without_partial_writes() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::BF16, DType::F16] {
        let layer = Linear::new(2, 1, true, &mut Rng::new(5))?;
        layer.to_dtype(DType::F32)?;
        let mut source = gpu.accelerate16(&layer, dt)?;
        let opt = source.adam(AdamConfig::default())?;
        let original = weights(&opt)?;
        let path = std::env::temp_dir().join(format!(
            "xiyi-migrate-{}-{dt:?}.safetensors",
            std::process::id()
        ));
        opt.save_checkpoint(&path, &progress()?, None)?;
        let mut records = checkpoint::load_named_tensors(&path)?;
        let schema = records.iter().position(|r| r.0 == "packed/schema").unwrap();
        let labels = format!("{:?}", opt.model().parameter_names());
        let plan = |names: &str| {
            let text = format!("({names}, [LegacyPool], [0], [1], [], 0)");
            Tensor::from_i64(text.bytes().map(i64::from).collect(), vec![text.len()])
        };
        records[schema].1 = plan(&labels)?;
        checkpoint::save_named_tensors(&path, &records)?;
        let other = Linear::new(2, 1, true, &mut Rng::new(9))?;
        other.to_dtype(DType::F32)?;
        let mut dest = gpu.accelerate16(&other, dt)?;
        assert!(dest.resume_adam(&path).is_err());
        assert_eq!(dest.import_adam_weights(&path)?, 2);
        let reset = dest.adam(Default::default())?;
        assert_eq!(weights(&reset)?, original);
        assert_eq!(reset.steps(), 0);
        drop(reset);
        records[schema].1 = plan(&labels.replace("weight", "changed"))?;
        checkpoint::save_named_tensors(&path, &records)?;
        assert!(dest.import_adam_weights(&path).is_err());
        records[schema].1 = plan(&labels)?;
        for (key, t) in &mut records {
            if key == "packed/weight/0" {
                *t = Tensor::full(&t.shape(), 9., dt)?;
            }
            if key == "packed/weight/1" {
                *t = Tensor::full(&[2], 1., dt)?;
            }
        }
        checkpoint::save_named_tensors(&path, &records)?;
        assert!(dest.import_adam_weights(&path).is_err());
        assert_eq!(weights(&dest.adam(Default::default())?)?, original);
        std::fs::remove_file(path).unwrap();
    }
    Ok(())
}
