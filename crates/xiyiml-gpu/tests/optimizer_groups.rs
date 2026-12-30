use xiyiml::{
    DType, Result, Tensor, checkpoint,
    nn::{Linear, Module},
    optim::{
        Adadelta, AdadeltaConfig, Adagrad, AdagradConfig, Adam, AdamConfig, Adamax, AdamaxConfig,
        Optimizer, ParameterGroup, ParameterGroupState, Rmsprop, RmspropConfig, Sgd, SgdConfig,
    },
    random::Rng,
    scheduler::{CyclicConfig, LrScheduler, Scheduler},
};
use xiyiml_gpu::{Gpu, GpuOptimizer};

fn settings() -> [ParameterGroupState; 2] {
    [
        ParameterGroupState {
            parameter_indices: vec![1],
            learning_rate: 0.03,
            weight_decay: 0.1,
        },
        ParameterGroupState {
            parameter_indices: vec![0],
            learning_rate: 0.01,
            weight_decay: 0.,
        },
    ]
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn all_grouped_updates_match_cpu_and_resume_with_staggered_history() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = std::env::temp_dir().join(format!("gpu-grouped-{}.nfg", std::process::id()));
    macro_rules! compare {
        ($upload:ident,$dt:expr,$algo:ident,$cfg:expr,$cycle:expr) => {{
            let cfg = $cfg;
            let params = [
                Tensor::new_with_dtype(vec![0.5, -0.25, 1.25, 2.], [2, 2], $dt)?,
                Tensor::new_with_dtype(vec![1., 2., -1.], [3], $dt)?,
            ];
            for p in &params {
                p.set_requires_grad(true)?;
            }
            let weights = [gpu.$upload(&params[0])?, gpu.$upload(&params[1])?];
            let mut opt = GpuOptimizer::with_groups(&weights, &settings(), cfg.clone())?;
            let cpu_groups = settings()
                .iter()
                .map(|g| {
                    ParameterGroup::new(
                        vec![params[g.parameter_indices[0]].clone()],
                        g.learning_rate,
                        g.weight_decay,
                    )
                })
                .collect::<Result<_>>()?;
            let mut reference = $algo::with_groups(cpu_groups, cfg.clone())?;
            let mut schedule = if $cycle {
                LrScheduler::cyclic_groups_with_momentum(
                    &opt,
                    &[0.03, 0.01],
                    &[0.12, 0.03],
                    CyclicConfig::new(2),
                    &[0.3, 0.45],
                    &[0.85, 0.95],
                )?
            } else {
                LrScheduler::step_lr(&opt, 2, 0.75)?
            };
            schedule.apply(&mut opt)?;
            schedule.apply(&mut reference)?;
            for round in 0..5 {
                let mut gradients = [None, None];
                reference.zero_grad();
                for (i, p) in params.iter().enumerate() {
                    if (round == 0 && i == 1) || (round == 2 && i == 0) {
                        continue;
                    }
                    let grad = Tensor::new_with_dtype(
                        (0..p.numel())
                            .map(|j| ((round + 1 + j) as f64).sin() * 0.37)
                            .collect(),
                        p.shape(),
                        $dt,
                    )?;
                    p.backward_with_grad(&grad.data())?;
                    gradients[i] = Some(gpu.$upload(&grad)?);
                }
                let before = gpu.transfer_stats();
                if round == 3 {
                    opt.step_checked(&gradients)?;
                } else {
                    opt.step(&gradients)?;
                }
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.downloaded_bytes, stats.uploaded_bytes, stats.waits),
                    if round == 3 { (4, 0, 1) } else { (0, 0, 0) }
                );
                reference.step()?;
                for (p, d) in params.iter().zip(weights.iter()) {
                    for (x, y) in p.data().into_iter().zip(d.to_cpu()?.data()) {
                        let tol = if $dt == DType::F32 { 3e-6 } else { 1e-12 };
                        assert!(
                            (x - y).abs() < tol * (1. + x.abs()),
                            "{:?} {} {:?}: {x} vs {y}",
                            $dt,
                            round,
                            opt.kind()
                        );
                    }
                }
                schedule.advance(&mut opt, None)?;
                schedule.apply(&mut reference)?;
                if round == 0 || round == 2 {
                    opt.save_scheduled(&path, &schedule)?;
                    let mut resumed =
                        GpuOptimizer::with_groups(&weights, &settings(), cfg.clone())?;
                    assert!(resumed.load(&path).is_err());
                    assert_eq!(resumed.steps(), 0);
                    let next = resumed.load_scheduled(&path)?;
                    assert_eq!(next.state_dict(), schedule.state_dict());
                    assert_eq!(opt.parameter_steps(), resumed.parameter_steps());
                    assert_eq!(opt.parameter_groups(), resumed.parameter_groups());
                    schedule = next;
                    opt = resumed;
                }
            }
            assert_eq!(opt.parameter_steps(), &[4, 4]);
            assert_eq!(opt.steps(), 5);
        }};
    }
    macro_rules! run {
        ($upload:ident,$dt:expr) => {{
            compare!(
                $upload,
                $dt,
                Sgd,
                SgdConfig {
                    momentum: 0.9,
                    nesterov: true,
                    ..Default::default()
                },
                true
            );
            compare!(
                $upload,
                $dt,
                Adam,
                AdamConfig {
                    decoupled_weight_decay: true,
                    amsgrad: true,
                    ..Default::default()
                },
                true
            );
            compare!($upload, $dt, Adam, AdamConfig::default(), false);
            compare!(
                $upload,
                $dt,
                Rmsprop,
                RmspropConfig {
                    momentum: 0.7,
                    centered: true,
                    ..Default::default()
                },
                true
            );
            compare!($upload, $dt, Rmsprop, RmspropConfig::default(), false);
            compare!(
                $upload,
                $dt,
                Adagrad,
                AdagradConfig {
                    initial_accumulator: 0.3,
                    learning_rate_decay: 0.2,
                    ..Default::default()
                },
                false
            );
            compare!($upload, $dt, Adadelta, AdadeltaConfig::default(), false);
            compare!($upload, $dt, Adamax, AdamaxConfig::default(), false);
        }};
    }
    run!(upload, DType::F32);
    if gpu.supports_cable_f64() {
        run!(upload_f64, DType::F64);
    }
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn invalid_groups_steps_and_checkpoints_are_atomic() -> Result<()> {
    let gpu = Gpu::new()?;
    let cfg = AdagradConfig::default();
    let upload = |v| gpu.upload(&Tensor::full(&[2], v, DType::F32)?);
    let params = [upload(0.5)?, upload(-1.)?];
    let mut duplicate = settings();
    duplicate[0].parameter_indices.push(0);
    assert!(GpuOptimizer::with_groups(&params, &duplicate, cfg.clone()).is_err());
    assert!(GpuOptimizer::with_groups(&params, &settings()[0..1], cfg.clone()).is_err());
    let mut opt = GpuOptimizer::with_groups(&params, &settings(), cfg.clone())?;
    let mut invalid_schedule = LrScheduler::step_lr(&[0.1], 1, 0.1)?;
    let saved = invalid_schedule.state_dict();
    assert!(invalid_schedule.advance(&mut opt, None).is_err());
    assert_eq!(invalid_schedule.state_dict(), saved);
    assert!(
        LrScheduler::cyclic_with_momentum(&opt, 0.01, 0.1, CyclicConfig::new(2), 0.6, 0.9).is_err()
    );
    assert!(opt.set_group_learning_rate(0, f64::NAN).is_err());
    assert_eq!(opt.parameter_groups(), settings());
    let good = Some(upload(0.25)?);
    opt.step(&[good.clone(), good.clone()])?;
    let before = params[0].to_cpu()?.data();
    assert!(opt.step_checked(&[good, Some(upload(f64::NAN)?)]).is_err());
    assert_eq!(opt.steps(), 1);
    assert_eq!(params[0].to_cpu()?.data(), before);
    let file = std::env::temp_dir().join(format!("gpu-invalid-{}.nfg", std::process::id()));
    opt.save(&file)?;
    let mut swapped = settings();
    swapped.swap(0, 1);
    let mut wrong = GpuOptimizer::with_groups(&params, &swapped, cfg)?;
    assert!(wrong.load(&file).is_err());
    let mut records = checkpoint::load_named_tensors(&file)?;
    let (_, v) = records
        .iter_mut()
        .find(|(k, _)| k == "optimizer.history.1")
        .unwrap();
    *v = Tensor::full(&[1, 2], -0.1, DType::F32)?;
    checkpoint::save_named_tensors(&file, &records)?;
    opt.set_group_learning_rate(0, 0.8)?;
    assert!(opt.load(&file).is_err());
    assert_eq!(opt.parameter_groups()[0].learning_rate, 0.8);

    let mut sgd = GpuOptimizer::new(&params, SgdConfig::default())?;
    sgd.step(&[Some(upload(0.25)?), None])?;
    sgd.save(&file)?;
    sgd.load(&file)?;
    let mut records = checkpoint::load_named_tensors(&file)?;
    // A step without velocity is valid for ordinary SGD only.
    let (_, config) = records
        .iter_mut()
        .find(|(name, _)| name == "optimizer.groups")
        .unwrap();
    let mut values = config.data();
    values[2] = 0.9;
    values[5] = 1.;
    *config = Tensor::new(values, [1, 6])?;
    checkpoint::save_named_tensors(&file, &records)?;
    assert!(sgd.load(&file).is_err());
    assert_eq!(sgd.parameter_steps(), &[1, 0]);
    std::fs::remove_file(file)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bind_model_by_name_and_use_same_forward_objective() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(2, 1, true, &mut Rng::new(71))?;
    layer.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate(&layer)?;
    let mut opt = model.optimizer_by_name(
        &[(0., 0.), (0.2, 0.)],
        |name, _| usize::from(name == "bias"),
        AdagradConfig::default(),
    )?;
    let x = gpu.upload(&Tensor::full(&[1, 2], 1., DType::F32)?)?;
    let dy = gpu.upload(&Tensor::full(&[1, 1], 1., DType::F32)?)?;
    let mut other = gpu.accelerate(&layer)?;
    assert!(other.optimize_objective(&mut opt, &[&x]).is_err());
    let before = gpu.transfer_stats();
    let out = model.optimize_with_loss(&mut opt, &[&x], |out| {
        Ok((out[0].clone(), vec![dy.clone()]))
    })?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.downloaded_bytes, stats.uploaded_bytes, stats.waits),
        (0, 0, 0)
    );
    let a = out.to_cpu()?.item()?;
    let b = model
        .optimize_objective(&mut opt, &[&x])?
        .to_cpu()?
        .item()?;
    assert!((a - b - 0.2).abs() < 1e-5);
    layer.weight.set_requires_grad(false)?;
    assert!(model.optimize_objective(&mut opt, &[&x]).is_err());
    let mut frozen = model.optimizer(RmspropConfig::default())?;
    assert_eq!(frozen.parameter_groups()[0].parameter_indices, [1]);
    let g = model.vjp(&[&x], &[&dy])?;
    model.apply_optimizer_gradients(&mut frozen, &g.parameters)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn grouped_amp_skips_finite_gradients_that_overflow_optimizer_history() -> Result<()> {
    use xiyiml::amp::{GradScaler, GradScalerConfig, StepOutcome};
    use xiyiml_gpu::InplaceMode;
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    let layer = Linear::new(1, 1, true, &mut Rng::new(155))?;
    layer.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate(&layer)?;
    let mut opt = net.optimizer_by_name(
        &[(0.05, 0.), (0.01, 0.)],
        |name, _| usize::from(name == "bias"),
        AdagradConfig::default(),
    )?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 8.,
        growth_interval: 2,
        ..Default::default()
    })?;
    let upload = |v| gpu.upload(&Tensor::full(&[1, 1], v, DType::F32)?);
    let one = upload(1.)?;
    let tiny = upload(1e-20)?;
    let huge = upload(1e25)?;
    let bad_loss = upload(f64::NAN)?;
    let good = |ys: &[xiyiml_gpu::GpuTensor]| Ok((ys[0].clone(), vec![one.clone()]));
    let (_, outcome) =
        net.mixed_optimize_with_loss(&mut opt, DType::BF16, &[&one], &mut scaler, good)?;
    assert_eq!(outcome, StepOutcome::Applied);
    let path = std::env::temp_dir().join(format!("gpu-group-amp-{}.nfg", std::process::id()));
    opt.save(&path)?;
    let history = std::fs::read(&path)?;
    let before = net.forward(&one)?.to_cpu()?.item()?;
    // Finite BF16 dy and dW. Only the bias's Adagrad accumulator overflows
    // F32, so checking just the loss, gradients or new weights would miss it.
    for (loss, seed, scale) in [(&one, &huge, 4.), (&bad_loss, &one, 2.)] {
        let start = gpu.transfer_stats();
        let (_, outcome) =
            net.mixed_optimize_with_loss(&mut opt, DType::BF16, &[&tiny], &mut scaler, |_| {
                Ok((loss.clone(), vec![seed.clone()]))
            })?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (stats.downloaded_bytes, stats.uploaded_bytes, stats.waits),
            (4, 0, 1)
        );
        assert_eq!(outcome, StepOutcome::SkippedNonFinite);
        assert_eq!(scaler.get_scale(), scale);
        assert_eq!(opt.steps(), 1);
        assert_eq!(opt.parameter_steps(), &[1, 1]);
        assert_eq!(net.forward(&one)?.to_cpu()?.item()?, before);
        opt.save(&path)?;
        assert_eq!(std::fs::read(&path)?, history);
    }
    opt.load(&path)?;
    std::fs::remove_file(path)?;
    let (_, outcome) =
        net.mixed_optimize_with_loss(&mut opt, DType::BF16, &[&one], &mut scaler, good)?;
    assert_eq!(outcome, StepOutcome::Applied);
    assert_eq!(opt.parameter_steps(), &[2, 2]);
    assert_eq!(scaler.get_scale(), 2.);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn grouped_model_checkpoint_replays_dropout_and_all_groups() -> Result<()> {
    use xiyiml::{
        amp::{GradScaler, GradScalerConfig},
        nn,
    };
    use xiyiml_gpu::{GpuEma, GpuTensor, GpuTrainingState};
    let gpu = Gpu::new()?;
    let path = std::env::temp_dir().join(format!(
        "gpu-group-model-{}.safetensors",
        std::process::id()
    ));
    let mut rng = Rng::new(261);
    let source = nn::Sequential::new()
        .add(Linear::new(2, 3, true, &mut rng)?)
        .add(nn::BatchNorm1d::new(3, 1e-5, 0.2)?)
        .add(nn::Dropout::new(0.25, 118)?)
        .add(Linear::new(3, 1, true, &mut rng)?);
    source.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate(&source)?;
    let x = gpu.upload(&Tensor::new_with_dtype(
        vec![-1., 3., 2., -4., 1., 2.],
        [3, 2],
        DType::F32,
    )?)?;
    let dy = gpu.upload(&Tensor::full(&[3, 1], 1., DType::F32)?)?;
    let sum = |out: &[GpuTensor]| Ok((out[0].sum()?, vec![dy.clone()]));
    let groups = [(0.05, 0.01), (0.1, 0.)];
    let select = |name: &str, _: &Tensor| usize::from(name.ends_with("bias"));
    let mut optimizer = model.optimizer_by_name(&groups, select, RmspropConfig::default())?;
    let mut schedule = LrScheduler::step_lr(&optimizer, 1, 0.5)?;
    model.optimize_with_loss(&mut optimizer, &[&x], sum)?;
    schedule.advance(&mut optimizer, None)?;
    let state = GpuTrainingState {
        epoch: 7,
        batch: 3,
        rng: Some(Rng::new(99)),
        ema: Some(GpuEma::new(&model, 0.9, true)?),
        scaler: Some(GradScaler::new(GradScalerConfig::default())?),
    };
    optimizer.save_checkpoint(&model, &path, &state, Some(&schedule))?;
    let mut resumed = gpu.accelerate(&source)?;
    let mut mismatch = resumed.optimizer_by_name(&groups, select, AdagradConfig::default())?;
    assert!(mismatch.load_checkpoint(&mut resumed, &path).is_err());
    assert_eq!(mismatch.steps(), 0);
    let mut restored = resumed.optimizer_by_name(&groups, select, RmspropConfig::default())?;
    let (progress, s) = restored.load_checkpoint(&mut resumed, &path)?;
    assert_eq!(progress.epoch, 7);
    assert_eq!(progress.batch, 3);
    assert!(progress.ema.is_some());
    assert_eq!(
        progress.rng.unwrap().state_dict(),
        state.rng.unwrap().state_dict()
    );
    assert_eq!(
        progress.scaler.unwrap().to_bytes()?,
        state.scaler.unwrap().to_bytes()?
    );
    assert_eq!(s.unwrap().state_dict(), schedule.state_dict());
    assert_eq!(optimizer.parameter_groups(), restored.parameter_groups());
    for _ in 0..3 {
        let a = model
            .optimize_with_loss(&mut optimizer, &[&x], sum)?
            .to_cpu()?
            .item()?;
        let b = resumed
            .optimize_with_loss(&mut restored, &[&x], sum)?
            .to_cpu()?
            .item()?;
        assert_eq!(a, b);
    }
    assert_eq!(optimizer.parameter_steps(), restored.parameter_steps());
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn adaptive_updates_match_eight_step_pytorch_fixture() -> Result<()> {
    use xiyiml_gpu::GpuOptimizerConfig;
    let gpu = Gpu::new()?;
    let cases: [(&str, GpuOptimizerConfig); 4] = [
        (
            "rmsprop",
            RmspropConfig {
                learning_rate: 0.03,
                weight_decay: 0.02,
                alpha: 0.95,
                momentum: 0.2,
                centered: true,
                ..Default::default()
            }
            .into(),
        ),
        (
            "adagrad",
            AdagradConfig {
                learning_rate: 0.03,
                weight_decay: 0.02,
                learning_rate_decay: 0.01,
                initial_accumulator: 0.2,
                ..Default::default()
            }
            .into(),
        ),
        (
            "adadelta",
            AdadeltaConfig {
                learning_rate: 0.03,
                weight_decay: 0.02,
                ..Default::default()
            }
            .into(),
        ),
        (
            "adamax",
            AdamaxConfig {
                learning_rate: 0.03,
                weight_decay: 0.02,
                ..Default::default()
            }
            .into(),
        ),
    ];
    for (name, cfg) in cases {
        let expected = include_str!("../../../tests/fixtures/training_cpu.tsv")
            .lines()
            .filter_map(|s| s.split_once('\t'))
            .find(|(key, _)| *key == name)
            .unwrap()
            .1
            .trim()
            .split(',')
            .map(|v| v.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        macro_rules! compare {
            ($upload:ident,$dt:expr,$tol:expr) => {{
                let upload = |values| gpu.$upload(&Tensor::new_with_dtype(values, [3], $dt)?);
                let w = upload(vec![1., -2., 0.5])?;
                let mut opt = GpuOptimizer::new(std::slice::from_ref(&w), cfg)?;
                for i in 0..8 {
                    let t = f64::from(i);
                    opt.step(&[Some(upload(vec![
                        0.2 + t * 0.1,
                        -0.3 + t * 0.02,
                        0.05 - t * 0.03,
                    ])?)])?;
                }
                for (x, y) in w.to_cpu()?.data().into_iter().zip(&expected) {
                    assert!((x - y).abs() < $tol, "{name} {:?}: {x} vs {y}", $dt);
                }
            }};
        }
        compare!(upload, DType::F32, 3e-6);
        if gpu.supports_cable_f64() {
            compare!(upload_f64, DType::F64, 1e-12);
        }
    }
    Ok(())
}
