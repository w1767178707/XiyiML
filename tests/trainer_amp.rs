use std::{collections::BTreeMap, fs, path::PathBuf};
use xiyiml::{
    DType, Error, Result, Tensor,
    amp::{self, AutocastConfig, GradScaler, GradScalerConfig, OptimizerKey},
    checkpoint::{self, TrainingMetadata},
    data::TensorDataset,
    loss,
    nn::{Dropout, Linear, Module, Sequential, Tanh},
    optim::{Adam, Optimizer, Sgd},
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
    train::*,
};

fn tensor(values: &[f64], shape: &[usize]) -> Result<Tensor> {
    Tensor::new_with_dtype(values.to_vec(), shape.to_vec(), DType::F32)
}
fn dataset() -> Result<TensorDataset> {
    TensorDataset::new(
        tensor(
            &[
                0.25, -0.5, 0.5, 0.75, -0.25, 1., 1., -0.75, 0.75, 0.25, -0.5, -0.25, 1.25, 0.5,
            ],
            &[7, 2],
        )?,
        tensor(&[0.3, -0.2, 0.6, 0.1, -0.4, 0.2, 0.7], &[7, 1])?,
    )
}
fn linear() -> Result<Linear> {
    let model = Linear::new(2, 1, false, &mut Rng::new(1))?;
    model.to_dtype(DType::F32)?;
    model.weight.assign(&[0.25, -0.5])?;
    Ok(model)
}
fn scaler() -> Result<GradScaler> {
    GradScaler::new(GradScalerConfig {
        init_scale: 8.,
        growth_interval: 2,
        ..Default::default()
    })
}
fn config(epochs: usize) -> TrainConfig {
    TrainConfig {
        epochs,
        batch_size: 2,
        shuffle: false,
        restore_best: false,
        ..Default::default()
    }
}
fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() <= tolerance * (1. + b.abs()), "{a} != {b}");
    }
}
fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/trainer_amp_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (name, values) = l.split_once('|').unwrap();
            (
                name,
                values.split(',').map(|x| x.parse().unwrap()).collect(),
            )
        })
        .collect()
}

#[derive(Debug, Default)]
struct Observe {
    weights: Vec<Vec<f64>>,
    scales: Vec<f64>,
    skipped: usize,
}
impl TrainingCallback for Observe {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        assert!(!amp::is_autocast_enabled());
        assert!(optimizer.parameters().iter().all(|p| p.grad().is_none()));
        if matches!(event.kind, TrainingEventKind::OptimizerStep) {
            self.weights.push(model.parameters()[0].data());
            self.scales.push(
                event
                    .amp
                    .as_ref()
                    .unwrap()
                    .scaler
                    .as_ref()
                    .map_or(1., |s| s.scale),
            );
        } else if matches!(event.kind, TrainingEventKind::OptimizerStepSkipped) {
            self.skipped += 1;
        }
        let metadata = TrainingMetadata::from_event(event);
        assert_eq!(TrainerAmpState::from_metadata(&metadata)?, event.amp);
        Ok(TrainingControl::Continue)
    }
}

#[test]
fn bf16_trainer_matches_pytorch_accumulation_clip_and_growth() -> Result<()> {
    let mut model = linear()?;
    let mut optimizer = Sgd::new(model.parameters(), 0.04)?;
    let mut scaler = scaler()?;
    let mut progress = TrainingState::default();
    let mut observe = Observe::default();
    let mut options = FitOptions::new(&mut progress);
    options.gradient_accumulation_steps = 2;
    options.amp = Some(TrainerAmp::new(
        AutocastConfig::default(),
        Some(&mut scaler),
    ));
    options.callback = Some(&mut observe);
    let cfg = TrainConfig {
        gradient_clip: Some(0.35),
        ..config(2)
    };
    let history = fit_with_options(
        &mut model,
        &mut optimizer,
        &dataset()?,
        None,
        &mut |p, t| {
            assert!(amp::is_autocast_enabled());
            assert_eq!(p.dtype(), DType::BF16);
            let loss = loss::mse(p, t)?;
            assert_eq!(loss.dtype(), DType::F32);
            Ok(loss)
        },
        &cfg,
        &mut options,
    )?;
    assert_eq!(history.epochs.len(), 2);
    assert_eq!(progress.global_step, 4);
    let f = fixture();
    for i in 0..4 {
        // This reference CPU backward accumulates matrix gradients in F64;
        // native BF16 gradient kernels round intermediate sums differently.
        // Native clip also uses an extra 1e-6 norm guard.
        close(
            &observe.weights[i],
            &f[&format!("step{i}.weight")[..]],
            2e-4,
        );
        close(&[observe.scales[i]], &f[&format!("step{i}.scale")[..]], 0.);
    }
    close(
        &model.forward(dataset()?.inputs())?.data(),
        &f["prediction"],
        5e-4,
    );
    assert_eq!(scaler.get_scale(), 32.);
    assert_eq!(observe.skipped, 0);
    Ok(())
}

#[test]
fn bf16_without_scaler_matches_manual_weighted_windows() -> Result<()> {
    let data = dataset()?;
    let mut actual = linear()?;
    let mut actual_opt = Sgd::new(actual.parameters(), 0.03)?;
    let reference = linear()?;
    let mut reference_opt = Sgd::new(reference.parameters(), 0.03)?;
    let mut state = TrainingState::default();
    let mut options = FitOptions::new(&mut state);
    options.gradient_accumulation_steps = 2;
    options.amp = Some(TrainerAmp::bf16());
    fit_with_options(
        &mut actual,
        &mut actual_opt,
        &data,
        None,
        &mut loss::mse,
        &config(2),
        &mut options,
    )?;
    for _ in 0..2 {
        let batches = data.batches(2, false, 0)?.collect::<Result<Vec<_>>>()?;
        for window in batches.chunks(2) {
            reference_opt.zero_grad();
            let total: usize = window.iter().map(|b| b.indices.len()).sum();
            for batch in window {
                let l = amp::autocast(AutocastConfig::default(), || {
                    loss::mse(&reference.forward(&batch.inputs)?, &batch.targets)
                })?;
                l.scale(batch.indices.len() as f64 / total as f64)?
                    .backward()?;
            }
            reference_opt.step()?;
        }
    }
    assert_eq!(actual.weight.data(), reference.weight.data());
    assert_eq!(actual_opt.state_dict(), reference_opt.state_dict());
    Ok(())
}

#[test]
fn disabled_amp_preserves_full_precision_training() -> Result<()> {
    let mut a = linear()?;
    let mut b = linear()?;
    let mut oa = Adam::new(a.parameters(), 0.01)?;
    let mut ob = Adam::new(b.parameters(), 0.01)?;
    let mut pa = TrainingState::default();
    let mut pb = TrainingState::default();
    let mut disabled_scaler = GradScaler::new(GradScalerConfig {
        enabled: false,
        ..Default::default()
    })?;
    let mut options = FitOptions::new(&mut pa);
    options.amp = Some(TrainerAmp::new(
        AutocastConfig {
            enabled: false,
            ..Default::default()
        },
        Some(&mut disabled_scaler),
    ));
    fit_with_options(
        &mut a,
        &mut oa,
        &dataset()?,
        None,
        &mut loss::mse,
        &config(2),
        &mut options,
    )?;
    fit_with_options(
        &mut b,
        &mut ob,
        &dataset()?,
        None,
        &mut loss::mse,
        &config(2),
        &mut FitOptions::new(&mut pb),
    )?;
    assert_eq!(a.weight.data(), b.weight.data());
    assert_eq!(oa.state_dict(), ob.state_dict());
    assert_eq!(pa, pb);
    Ok(())
}

#[test]
fn overflowing_gradients_skip_update_and_step_schedule_but_consume_data() -> Result<()> {
    let mut model = linear()?;
    let initial = model.weight.data();
    let mut optimizer = Adam::new(model.parameters(), 0.01)?;
    let initial_opt = optimizer.state_dict();
    let mut scheduler = LrScheduler::step_lr(&optimizer, 1, 0.5)?;
    let mut scaler = scaler()?;
    let mut state = TrainingState::default();
    let mut observe = Observe::default();
    let mut options = FitOptions::new(&mut state);
    options.scheduler = Some(&mut scheduler);
    options.scheduler_interval = SchedulerInterval::OptimizerStep;
    options.amp = Some(TrainerAmp::new(
        AutocastConfig::default(),
        Some(&mut scaler),
    ));
    options.callback = Some(&mut observe);
    // A finite objective with a deliberately nonfinite derivative. This exercises
    // the gradient overflow path without violating finite metric requirements.
    fit_with_options(
        &mut model,
        &mut optimizer,
        &dataset()?,
        None,
        &mut |p, _| {
            let sum = p.sum()?;
            Tensor::operation_with_dtype(sum.data(), sum.shape(), sum.dtype(), vec![sum], |_| {
                Ok(vec![vec![f64::INFINITY]])
            })
        },
        &TrainConfig {
            gradient_clip: Some(1.),
            ..config(1)
        },
        &mut options,
    )?;
    assert_eq!(model.weight.data(), initial);
    assert_eq!(optimizer.state_dict(), initial_opt);
    assert_eq!(scheduler.state_dict().steps, 0);
    assert_eq!(state.global_step, 0);
    assert_eq!(state.epoch, 1);
    assert_eq!(observe.skipped, 4);
    assert_eq!(scaler.get_scale(), 0.5);
    Ok(())
}

#[derive(Debug)]
struct Save {
    path: PathBuf,
    stop_at: u64,
}
impl Drop for Save {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
impl TrainingCallback for Save {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        let stop = if self.stop_at == 0 {
            matches!(event.kind, TrainingEventKind::OptimizerStepSkipped)
        } else {
            matches!(event.kind, TrainingEventKind::OptimizerStep)
                && event.state.global_step == self.stop_at
        };
        if stop {
            checkpoint::save_training_checkpoint_with_metadata(
                &self.path,
                model,
                optimizer,
                &TrainingMetadata::try_from_event(event)?,
            )?;
            return Ok(TrainingControl::Stop);
        }
        Ok(TrainingControl::Continue)
    }
}
fn network(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    let model = Sequential::new()
        .add(Linear::new(2, 3, true, &mut rng)?)
        .add(Tanh)
        .add(Dropout::new(0.25, seed)?)
        .add(Linear::new(3, 1, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    Ok(model)
}

#[test]
fn checkpoint_resume_restores_amp_scheduler_rng_and_historical_best_exactly() -> Result<()> {
    let data = dataset()?;
    let cfg = TrainConfig {
        min_delta: 1e9,
        restore_best: true,
        ..config(4)
    };
    let mut expected = network(4)?;
    let mut expected_opt = Adam::new(expected.parameters(), 0.02)?;
    let mut expected_scale = scaler()?;
    let mut expected_schedule = LrScheduler::step_lr(&expected_opt, 1, 0.7)?;
    let mut expected_progress = TrainingState::default();
    {
        let mut options = FitOptions::new(&mut expected_progress);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut expected_schedule);
        options.amp = Some(TrainerAmp::new(
            AutocastConfig::default(),
            Some(&mut expected_scale),
        ));
        fit_with_options(
            &mut expected,
            &mut expected_opt,
            &data,
            Some(&data),
            &mut loss::mse,
            &cfg,
            &mut options,
        )?;
    }
    assert_eq!(expected_progress.epoch, 1);
    assert_eq!(expected_scale.get_scale(), 16.);
    let mut interrupted = network(4)?;
    let mut interrupted_opt = Adam::new(interrupted.parameters(), 0.02)?;
    let mut interrupted_scale = scaler()?;
    let mut interrupted_schedule = LrScheduler::step_lr(&interrupted_opt, 1, 0.7)?;
    let mut interrupted_progress = TrainingState::default();
    let mut save = Save {
        path: std::env::temp_dir().join(format!("xiyiml-amp-best-{}.nfg", std::process::id())),
        stop_at: 3,
    };
    {
        let mut options = FitOptions::new(&mut interrupted_progress);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut interrupted_schedule);
        options.amp = Some(TrainerAmp::new(
            AutocastConfig::default(),
            Some(&mut interrupted_scale),
        ));
        options.callback = Some(&mut save);
        fit_with_options(
            &mut interrupted,
            &mut interrupted_opt,
            &data,
            Some(&data),
            &mut loss::mse,
            &cfg,
            &mut options,
        )?;
    }
    let mut resumed = network(999)?;
    let mut resumed_opt = Adam::new(resumed.parameters(), 0.9)?;
    let metadata =
        checkpoint::load_training_checkpoint_with_metadata(&save.path, &resumed, &mut resumed_opt)?;
    let mut resumed_scaler = GradScaler::default();
    let mut resumed_amp = TrainerAmp::new(
        AutocastConfig {
            dtype: DType::F16,
            enabled: false,
        },
        Some(&mut resumed_scaler),
    );
    resumed_amp.load_metadata(&metadata)?;
    let mut resumed_schedule = LrScheduler::step_lr(&resumed_opt, 1, 0.7)?;
    resumed_schedule.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut resumed_progress = metadata.training;
    let mut options = FitOptions::new(&mut resumed_progress);
    options.gradient_accumulation_steps = 2;
    options.scheduler = Some(&mut resumed_schedule);
    options.amp = Some(resumed_amp);
    options.best_snapshot = metadata.best_snapshot;
    fit_with_options(
        &mut resumed,
        &mut resumed_opt,
        &data,
        Some(&data),
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    drop(options);
    assert_eq!(resumed_progress, expected_progress);
    assert_eq!(resumed_scaler.state_dict()?, expected_scale.state_dict()?);
    assert_eq!(resumed_opt.state_dict(), expected_opt.state_dict());
    assert_eq!(
        resumed_schedule.state_dict(),
        expected_schedule.state_dict()
    );
    assert_eq!(resumed.rng_states(), expected.rng_states());
    for (a, b) in resumed.parameters().iter().zip(expected.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    // Even the next update from the restored optimum agrees exactly.
    for (m, o, s) in [
        (&expected, &mut expected_opt, &mut expected_scale),
        (&resumed, &mut resumed_opt, &mut resumed_scaler),
    ] {
        o.zero_grad();
        let l = amp::autocast(AutocastConfig::default(), || {
            loss::mse(&m.forward(data.inputs())?, data.targets())
        })?;
        s.scale(&l)?.backward()?;
        s.step(o, OptimizerKey::new())?;
        s.update()?;
    }
    assert_eq!(resumed_opt.state_dict(), expected_opt.state_dict());
    for (a, b) in resumed.parameters().iter().zip(expected.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    Ok(())
}

#[test]
fn invalid_amp_policy_and_master_dtype_reject_before_updates() -> Result<()> {
    let data = dataset()?;
    let mut model = Linear::new(2, 1, false, &mut Rng::new(2))?; // F64 masters
    let initial = model.weight.data();
    let mut optimizer = Adam::new(model.parameters(), 0.01)?;
    let mut progress = TrainingState::default();
    let mut options = FitOptions::new(&mut progress);
    options.amp = Some(TrainerAmp::bf16());
    assert!(
        fit_with_options(
            &mut model,
            &mut optimizer,
            &data,
            None,
            &mut loss::mse,
            &config(1),
            &mut options
        )
        .is_err()
    );
    assert_eq!(model.weight.data(), initial);
    assert_eq!(optimizer.state_dict().step, 0);
    model.to_dtype(DType::F32)?;
    options.amp.as_mut().unwrap().autocast.dtype = DType::F32;
    assert!(
        fit_with_options(
            &mut model,
            &mut optimizer,
            &data,
            None,
            &mut loss::mse,
            &config(1),
            &mut options
        )
        .is_err()
    );
    assert!(!amp::is_autocast_enabled());
    Ok(())
}

#[test]
fn failed_objective_does_not_strand_scaler_and_scope_is_restored() -> Result<()> {
    let mut model = linear()?;
    let mut optimizer = Sgd::new(model.parameters(), 0.02)?;
    let mut scale = scaler()?;
    let initial = scale.state_dict()?;
    let mut progress = TrainingState::default();
    let mut options = FitOptions::new(&mut progress);
    options.amp = Some(TrainerAmp::new(AutocastConfig::default(), Some(&mut scale)));
    let outer = AutocastConfig {
        enabled: true,
        dtype: DType::F16,
    };
    amp::autocast(outer, || {
        assert!(
            fit_with_options(
                &mut model,
                &mut optimizer,
                &dataset()?,
                None,
                &mut |_, _| Err(Error::InvalidArgument("objective failed".into())),
                &config(1),
                &mut options
            )
            .is_err()
        );
        assert_eq!(amp::autocast_config(), outer);
        Ok(())
    })?;
    drop(options);
    assert_eq!(scale.state_dict()?, initial);
    assert_eq!(progress.global_step, 0);
    assert!(!amp::is_autocast_enabled());
    Ok(())
}

#[test]
fn amp_state_bytes_validate_and_presence_mismatch_is_atomic() -> Result<()> {
    let mut scale = scaler()?;
    let mut amp = TrainerAmp::new(AutocastConfig::default(), Some(&mut scale));
    let state = amp.state_dict()?;
    let bytes = state.to_bytes()?;
    assert_eq!(TrainerAmpState::from_bytes(&bytes)?, state);
    let mut corrupted = bytes.clone();
    corrupted[20] ^= 1;
    assert!(TrainerAmpState::from_bytes(&corrupted).is_err());
    assert!(TrainerAmpState::from_bytes(&bytes[..10]).is_err());
    assert!(amp.load_metadata(&TrainingMetadata::default()).is_err());
    let absent_scaler = TrainerAmp::bf16().state_dict()?;
    assert!(amp.load_state_dict(&absent_scaler).is_err());
    assert_eq!(amp.state_dict()?, state);
    let mut invalid = state.clone();
    invalid.scaler.as_mut().unwrap().scale = 0.;
    assert!(amp.load_state_dict(&invalid).is_err());
    assert_eq!(amp.state_dict()?, state);
    Ok(())
}

#[test]
fn f16_overflow_skip_checkpoint_resumes_the_same_next_successful_update() -> Result<()> {
    let data = TensorDataset::new(tensor(&[1.; 8], &[4, 2])?, tensor(&[0.; 4], &[4, 1])?)?;
    let policy = AutocastConfig {
        enabled: true,
        dtype: DType::F16,
    };
    let cfg = TrainConfig {
        batch_size: 1,
        ..config(1)
    };
    let mut reference = linear()?;
    reference.weight.assign(&[1., 1.])?;
    let mut reference_opt = Sgd::new(reference.parameters(), 0.01)?;
    let mut reference_scale = GradScaler::default();
    let mut reference_schedule = LrScheduler::step_lr(&reference_opt, 1, 0.5)?;
    let mut reference_state = TrainingState::default();
    let mut observe = Observe::default();
    {
        let mut options = FitOptions::new(&mut reference_state);
        options.amp = Some(TrainerAmp::new(policy, Some(&mut reference_scale)));
        options.scheduler = Some(&mut reference_schedule);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.callback = Some(&mut observe);
        fit_with_options(
            &mut reference,
            &mut reference_opt,
            &data,
            None,
            &mut loss::mse,
            &cfg,
            &mut options,
        )?;
    }
    assert_eq!(observe.skipped, 3);
    assert_eq!(reference_state.global_step, 1);
    assert_eq!(reference_schedule.state_dict().steps, 1);
    assert_eq!(reference_scale.get_scale(), 8192.);
    let f = fixture();
    close(&reference.weight.data(), &f["f16.step3.weight"], 1e-7);
    close(&[reference_scale.get_scale()], &f["f16.step3.scale"], 0.);

    let mut interrupted = linear()?;
    interrupted.weight.assign(&[1., 1.])?;
    let mut interrupted_opt = Sgd::new(interrupted.parameters(), 0.01)?;
    let mut interrupted_scale = GradScaler::default();
    let mut interrupted_schedule = LrScheduler::step_lr(&interrupted_opt, 1, 0.5)?;
    let mut interrupted_state = TrainingState::default();
    let mut save = Save {
        path: std::env::temp_dir().join(format!("xiyiml-amp-skipped-{}.nfg", std::process::id())),
        stop_at: 0,
    };
    {
        let mut options = FitOptions::new(&mut interrupted_state);
        options.amp = Some(TrainerAmp::new(policy, Some(&mut interrupted_scale)));
        options.scheduler = Some(&mut interrupted_schedule);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.callback = Some(&mut save);
        fit_with_options(
            &mut interrupted,
            &mut interrupted_opt,
            &data,
            None,
            &mut loss::mse,
            &cfg,
            &mut options,
        )?;
    }
    assert_eq!(interrupted_state.global_step, 0);
    assert_eq!(interrupted_state.batch_cursor, 1);
    assert_eq!(interrupted_scale.get_scale(), 32768.);
    let mut resumed = linear()?;
    let mut resumed_opt = Sgd::new(resumed.parameters(), 0.9)?;
    let metadata =
        checkpoint::load_training_checkpoint_with_metadata(&save.path, &resumed, &mut resumed_opt)?;
    let mut resumed_scale = GradScaler::default();
    let mut resumed_amp = TrainerAmp::new(AutocastConfig::default(), Some(&mut resumed_scale));
    resumed_amp.load_metadata(&metadata)?;
    let mut resumed_schedule = LrScheduler::step_lr(&resumed_opt, 1, 0.5)?;
    resumed_schedule.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut resumed_state = metadata.training;
    let mut options = FitOptions::new(&mut resumed_state);
    options.amp = Some(resumed_amp);
    options.scheduler = Some(&mut resumed_schedule);
    options.scheduler_interval = metadata.scheduler_interval;
    fit_with_options(
        &mut resumed,
        &mut resumed_opt,
        &data,
        None,
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    drop(options);
    assert_eq!(resumed_state, reference_state);
    assert_eq!(resumed.weight.data(), reference.weight.data());
    assert_eq!(resumed_opt.state_dict(), reference_opt.state_dict());
    assert_eq!(resumed_scale.state_dict()?, reference_scale.state_dict()?);
    assert_eq!(
        resumed_schedule.state_dict(),
        reference_schedule.state_dict()
    );
    Ok(())
}

#[test]
fn historical_amp_policy_mismatch_rejects_before_training_or_rewind() -> Result<()> {
    let data = dataset()?;
    let mut model = linear()?;
    let mut optimizer = Adam::new(model.parameters(), 0.01)?;
    let mut scaler = scaler()?;
    let mut state = TrainingState::default();
    let mut options = FitOptions::new(&mut state);
    options.amp = Some(TrainerAmp::new(
        AutocastConfig::default(),
        Some(&mut scaler),
    ));
    let cfg = TrainConfig {
        restore_best: true,
        ..config(1)
    };
    fit_with_options(
        &mut model,
        &mut optimizer,
        &data,
        Some(&data),
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    let before = model.weight.data();
    let original_optimizer = optimizer.state_dict();
    let original_progress = options.state.clone();
    options.amp.as_mut().unwrap().autocast.dtype = DType::F16;
    let original_amp = options.amp.as_ref().unwrap().state_dict()?;
    assert!(
        fit_with_options(
            &mut model,
            &mut optimizer,
            &data,
            Some(&data),
            &mut loss::mse,
            &TrainConfig { epochs: 2, ..cfg },
            &mut options
        )
        .is_err()
    );
    assert_eq!(model.weight.data(), before);
    assert_eq!(optimizer.state_dict(), original_optimizer);
    assert_eq!(*options.state, original_progress);
    assert_eq!(options.amp.as_ref().unwrap().state_dict()?, original_amp);

    let mut invalid_event = TrainingEvent {
        kind: TrainingEventKind::OptimizerStep,
        state: TrainingState::default(),
        scheduler: None,
        scheduler_interval: SchedulerInterval::Epoch,
        best_snapshot: None,
        amp: Some(original_amp),
        batch_source: None,
    };
    invalid_event.amp.as_mut().unwrap().autocast.dtype = DType::I64;
    assert!(TrainingMetadata::try_from_event(&invalid_event).is_err());
    Ok(())
}

fn blob_tensor(bytes: &[u8]) -> Result<Tensor> {
    let mut values = vec![bytes.len() as i64];
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        values.push(i64::from_le_bytes(word));
    }
    let len = values.len();
    Tensor::from_i64(values, vec![len])
}

#[test]
fn malformed_reserved_amp_metadata_is_rejected_before_checkpoint_mutation() -> Result<()> {
    let source = linear()?;
    let source_opt = Adam::new(source.parameters(), 0.01)?;
    let path = Save {
        path: std::env::temp_dir().join(format!("xiyiml-amp-invalid-{}.nfg", std::process::id())),
        stop_at: 0,
    };
    checkpoint::save_training_checkpoint(&path.path, &source, &source_opt)?;
    let valid_file = fs::read(&path.path).unwrap();
    let mut metadata = TrainingMetadata::default();
    metadata.extra.insert(TRAINER_AMP_KEY.to_owned(), vec![0]);
    assert!(
        checkpoint::save_training_checkpoint_with_metadata(
            &path.path,
            &source,
            &source_opt,
            &metadata
        )
        .is_err()
    );
    assert_eq!(fs::read(&path.path).unwrap(), valid_file);

    // Bypass the high-level writer to emulate a corrupt but checksummed file.
    let mut records = checkpoint::load_named_tensors(&path.path)?;
    records.push((
        format!("metadata/extra/{TRAINER_AMP_KEY}"),
        blob_tensor(&[0])?,
    ));
    checkpoint::save_named_tensors(&path.path, &records)?;
    let target = linear()?;
    target.weight.assign(&[-0.75, 0.125])?;
    let mut target_opt = Adam::new(target.parameters(), 0.9)?;
    let original_values = target.weight.data();
    let original_optimizer = target_opt.state_dict();
    assert!(
        checkpoint::load_training_checkpoint_with_metadata(&path.path, &target, &mut target_opt)
            .is_err()
    );
    assert_eq!(target.weight.data(), original_values);
    assert_eq!(target_opt.state_dict(), original_optimizer);
    Ok(())
}

#[test]
fn checkpoint_rejects_outer_and_historical_amp_policy_mismatch_atomically() -> Result<()> {
    let data = dataset()?;
    let mut source = linear()?;
    let mut source_opt = Adam::new(source.parameters(), 0.01)?;
    let mut source_scale = scaler()?;
    let mut state = TrainingState::default();
    let mut options = FitOptions::new(&mut state);
    options.amp = Some(TrainerAmp::new(
        AutocastConfig::default(),
        Some(&mut source_scale),
    ));
    fit_with_options(
        &mut source,
        &mut source_opt,
        &data,
        Some(&data),
        &mut loss::mse,
        &TrainConfig {
            restore_best: true,
            ..config(1)
        },
        &mut options,
    )?;
    let amp = options.amp.as_ref().unwrap().state_dict()?;
    let mut metadata = TrainingMetadata {
        training: options.state.clone(),
        best_snapshot: options.best_snapshot.clone(),
        ..Default::default()
    };
    metadata
        .extra
        .insert(TRAINER_AMP_KEY.to_owned(), amp.to_bytes()?);
    let path = Save {
        path: std::env::temp_dir().join(format!("xiyiml-amp-policy-{}.nfg", std::process::id())),
        stop_at: 0,
    };
    checkpoint::save_training_checkpoint_with_metadata(
        &path.path,
        &source,
        &source_opt,
        &metadata,
    )?;
    let valid_records = checkpoint::load_named_tensors(&path.path)?;
    let valid_file = fs::read(&path.path).unwrap();
    let target = linear()?;
    target.weight.assign(&[-0.75, 0.125])?;
    let mut target_opt = Adam::new(target.parameters(), 0.9)?;
    let original_values = target.weight.data();
    let original_optimizer = target_opt.state_dict();
    for case in 0..3 {
        let mut changed = amp.clone();
        match case {
            0 => changed.autocast.dtype = DType::F16,
            1 => changed.scaler.as_mut().unwrap().config.growth_interval += 1,
            _ => changed.scaler = None,
        }
        metadata
            .extra
            .insert(TRAINER_AMP_KEY.to_owned(), changed.to_bytes()?);
        assert!(
            checkpoint::save_training_checkpoint_with_metadata(
                &path.path,
                &source,
                &source_opt,
                &metadata
            )
            .is_err()
        );
        assert_eq!(fs::read(&path.path).unwrap(), valid_file);
        let records = valid_records
            .iter()
            .map(|(name, value)| {
                Ok((
                    name.clone(),
                    if name == &format!("metadata/extra/{TRAINER_AMP_KEY}") {
                        blob_tensor(&changed.to_bytes()?)?
                    } else {
                        value.clone()
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        checkpoint::save_named_tensors(&path.path, &records)?;
        assert!(
            checkpoint::load_training_checkpoint_with_metadata(
                &path.path,
                &target,
                &mut target_opt
            )
            .is_err()
        );
        assert_eq!(target.weight.data(), original_values);
        assert_eq!(target_opt.state_dict(), original_optimizer);
        fs::write(&path.path, &valid_file).unwrap();
    }
    Ok(())
}
