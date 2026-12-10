use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    Result, Tensor, checkpoint,
    data::TensorDataset,
    loss,
    nn::{Dropout, Linear, Module, Sequential, Tanh},
    optim::{Adam, Optimizer, ParameterGroup, Sgd, SgdConfig},
    random::Rng,
    scheduler::{AnnealStrategy, CyclicConfig, CyclicMode, LrScheduler, OneCycleConfig, Scheduler},
    train::*,
};

fn optimizer() -> Result<Sgd> {
    Sgd::with_groups(
        vec![
            ParameterGroup::new(vec![Tensor::parameter(vec![1.], vec![1])?], 0.2, 0.)?,
            ParameterGroup::new(vec![Tensor::parameter(vec![2.], vec![1])?], 0.05, 0.)?,
        ],
        SgdConfig::default(),
    )
}
fn make(name: &str, optimizer: &impl Optimizer) -> Result<LrScheduler> {
    Ok(match name {
        "linear" => LrScheduler::linear(optimizer, 0.2, 0.8, 5)?,
        "polynomial" => LrScheduler::polynomial(optimizer, 7, 1.7)?,
        "constant" => LrScheduler::constant(optimizer, 0.3, 4)?,
        "restarts" => LrScheduler::cosine_warm_restarts(optimizer, 3, 2, 0.01)?,
        "restarts_fixed" => LrScheduler::cosine_warm_restarts(optimizer, 3, 1, 0.01)?,
        "onecycle" | "onecycle_three" | "onecycle_linear" => {
            let mut c = OneCycleConfig::new(if name == "onecycle_three" { 18 } else { 16 });
            c.pct_start = 0.25;
            c.div_factor = 10.;
            c.final_div_factor = 100.;
            c.three_phase = name == "onecycle_three";
            if name == "onecycle_linear" {
                c.anneal_strategy = AnnealStrategy::Linear;
            }
            LrScheduler::one_cycle_groups(optimizer, &[0.8, 0.2], c)?
        }
        "cyclic" | "cyclic_half" | "cyclic_exp" => {
            let mut c = CyclicConfig::new(3);
            c.step_size_down = 5;
            c.mode = match name {
                "cyclic_half" => CyclicMode::Triangular2,
                "cyclic_exp" => CyclicMode::ExpRange { gamma: 0.93 },
                _ => CyclicMode::Triangular,
            };
            LrScheduler::cyclic_groups(optimizer, &[0.01, 0.003], &[0.2, 0.07], c)?
        }
        "sequential" => LrScheduler::sequential(
            vec![
                LrScheduler::linear(optimizer, 0.2, 1., 3)?,
                LrScheduler::cosine(optimizer, 5, 0.001)?,
                LrScheduler::exponential(optimizer, 0.8)?,
            ],
            &[3, 9],
        )?,
        "chained" => LrScheduler::chained(vec![
            LrScheduler::constant(optimizer, 0.4, 4)?,
            LrScheduler::linear(optimizer, 0.25, 0.9, 6)?,
            LrScheduler::step_lr(optimizer, 3, 0.7)?,
        ])?,
        "chained_cosine" => LrScheduler::chained(vec![
            LrScheduler::exponential(optimizer, 0.95)?,
            LrScheduler::cosine(optimizer, 4, 0.002)?,
        ])?,
        _ => panic!("unknown fixture {name}"),
    })
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-12 * (1. + b.abs()), "{a} != {b}");
    }
}
#[test]
fn every_schedule_matches_pytorch_group_curves_initialization_and_exact_resume() -> Result<()> {
    for line in include_str!("fixtures/scheduler_cpu.txt")
        .lines()
        .filter(|v| !v.starts_with('#'))
    {
        let mut parts = line.split_whitespace();
        let name = parts.next().unwrap();
        let expected: Vec<f64> = parts.map(|s| s.parse().unwrap()).collect();
        let mut optimizer = optimizer()?;
        let mut schedule = make(name, &optimizer)?;
        let original_config = schedule.state_dict().config;
        schedule.apply(&mut optimizer)?;
        close(&schedule.state_dict().current_lrs, &expected[..2]);
        assert_eq!(schedule.state_dict().steps, 0);
        for (i, rates) in expected.as_chunks::<2>().0.iter().skip(1).enumerate() {
            let saved = schedule.state_dict();
            let mut resumed = make(name, &optimizer)?;
            resumed.load_state_dict(&saved)?;
            schedule.advance(&mut optimizer, None)?;
            close(&schedule.state_dict().current_lrs, rates);
            assert_eq!(schedule.state_dict().current_lrs, resumed.step(None)?);
            assert_eq!(schedule.state_dict().steps, i as u64 + 1);
            assert_eq!(
                schedule.state_dict().config,
                original_config,
                "mutable config breaks best snapshot comparison"
            );
            close(
                &optimizer
                    .parameter_groups()
                    .iter()
                    .map(|g| g.learning_rate)
                    .collect::<Vec<_>>(),
                rates,
            );
        }
    }
    Ok(())
}
#[test]
fn invalid_extended_configs_and_malformed_compositions_are_transactional() -> Result<()> {
    let mut optimizer = optimizer()?;
    assert!(LrScheduler::linear(&optimizer, 0., 1., 4).is_err());
    assert!(LrScheduler::polynomial(&optimizer, 0, 1.).is_err());
    assert!(LrScheduler::constant(&optimizer, 1.1, 4).is_err());
    assert!(LrScheduler::cosine_warm_restarts(&optimizer, 2, 0, 0.).is_err());
    assert!(LrScheduler::one_cycle(&optimizer, 1., OneCycleConfig::new(1)).is_err());
    assert!(LrScheduler::cyclic_groups(&optimizer, &[0.1], &[0.2], CyclicConfig::new(2)).is_err());
    assert!(LrScheduler::chained(vec![LrScheduler::plateau(&optimizer, 0.5, 2, 0., 0.)?]).is_err());
    assert!(
        LrScheduler::chained(vec![LrScheduler::one_cycle(
            &optimizer,
            1.,
            OneCycleConfig::new(10)
        )?])
        .is_err()
    );
    assert!(
        LrScheduler::sequential(
            vec![make("linear", &optimizer)?, make("constant", &optimizer)?],
            &[]
        )
        .is_err()
    );
    let mut schedule = make("sequential", &optimizer)?;
    let saved = schedule.state_dict();
    for size in 0..saved.config.len() {
        let mut invalid = saved.clone();
        invalid.config.truncate(size);
        assert!(schedule.load_state_dict(&invalid).is_err());
        assert_eq!(schedule.state_dict(), saved);
    }
    let mut invalid = saved.clone();
    invalid.config[0] = f64::MAX;
    assert!(schedule.load_state_dict(&invalid).is_err());
    let mut config = OneCycleConfig::new(2);
    config.pct_start = 0.25;
    let mut exhausted = LrScheduler::one_cycle(&optimizer, 0.2, config)?;
    exhausted.advance(&mut optimizer, None)?;
    exhausted.advance(&mut optimizer, None)?;
    let saved = exhausted.state_dict();
    let before = optimizer.state_dict();
    assert!(exhausted.advance(&mut optimizer, None).is_err());
    assert_eq!(exhausted.state_dict(), saved);
    assert_eq!(optimizer.state_dict(), before);
    Ok(())
}

static ID: AtomicU64 = AtomicU64::new(0);
#[derive(Debug)]
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-schedules-{}-{}.nfg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn model(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    Ok(Sequential::new()
        .add(Linear::new(1, 3, true, &mut rng)?)
        .add(Tanh)
        .add(Dropout::new(0.2, 13)?)
        .add(Linear::new(3, 1, true, &mut rng)?))
}
fn dataset() -> Result<TensorDataset> {
    TensorDataset::new(
        Tensor::new((0..10).map(|i| i as f64 / 10.).collect(), vec![10, 1])?,
        Tensor::new((0..10).map(|i| i as f64 / 20.).collect(), vec![10, 1])?,
    )
}
#[derive(Debug)]
struct SaveStop {
    path: PathBuf,
    step: u64,
}
impl TrainingCallback for SaveStop {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(event.kind, TrainingEventKind::OptimizerStep)
            && event.state.global_step == self.step
        {
            assert_eq!(
                event.scheduler.as_ref().unwrap().steps,
                event.state.global_step
            );
            checkpoint::save_training_checkpoint_with_metadata(
                &self.path,
                model,
                optimizer,
                &checkpoint::TrainingMetadata::from_event(event),
            )?;
            Ok(TrainingControl::Stop)
        } else {
            Ok(TrainingControl::Continue)
        }
    }
}
#[test]
fn per_optimizer_step_onecycle_resumes_exactly_with_accumulation_dropout_and_shuffle() -> Result<()>
{
    let data = dataset()?;
    let path = Temp::new();
    let config = TrainConfig {
        epochs: 4,
        batch_size: 3,
        shuffle: true,
        restore_best: false,
        ..TrainConfig::default()
    };
    let mut reference = model(42)?;
    let mut a = Adam::new(reference.parameters(), 0.02)?;
    let mut schedule = LrScheduler::one_cycle(&a, 0.03, OneCycleConfig::new(8))?;
    let mut progress = TrainingState::default();
    {
        let mut options = FitOptions::new(&mut progress);
        options.scheduler = Some(&mut schedule);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.gradient_accumulation_steps = 2;
        fit_with_options(
            &mut reference,
            &mut a,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(progress.global_step, 8);
    assert_eq!(schedule.state_dict().steps, 8);
    let mut interrupted = model(42)?;
    let mut b = Adam::new(interrupted.parameters(), 0.02)?;
    let mut schedule_b = LrScheduler::one_cycle(&b, 0.03, OneCycleConfig::new(8))?;
    let mut state_b = TrainingState::default();
    {
        let mut callback = SaveStop {
            path: path.0.clone(),
            step: 3,
        };
        let mut options = FitOptions::new(&mut state_b);
        options.scheduler = Some(&mut schedule_b);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.gradient_accumulation_steps = 2;
        options.callback = Some(&mut callback);
        fit_with_options(
            &mut interrupted,
            &mut b,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(state_b.epoch, 1);
    assert_eq!(state_b.batch_cursor, 2);
    let mut resumed = model(999)?;
    let mut c = Adam::new(resumed.parameters(), 0.9)?;
    let metadata = checkpoint::load_training_checkpoint_with_metadata(&path.0, &resumed, &mut c)?;
    assert_eq!(
        metadata.scheduler_interval,
        SchedulerInterval::OptimizerStep
    );
    let mut schedule_c = LrScheduler::one_cycle(&c, 0.03, OneCycleConfig::new(8))?;
    schedule_c.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut state_c = metadata.training;
    {
        let mut options = FitOptions::new(&mut state_c);
        options.scheduler = Some(&mut schedule_c);
        options.scheduler_interval = metadata.scheduler_interval;
        options.gradient_accumulation_steps = 2;
        fit_with_options(
            &mut resumed,
            &mut c,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(state_c, progress);
    assert_eq!(c.state_dict(), a.state_dict());
    assert_eq!(schedule_c.state_dict(), schedule.state_dict());
    assert_eq!(resumed.rng_states(), reference.rng_states());
    for (actual, expected) in resumed.parameters().iter().zip(reference.parameters()) {
        assert_eq!(actual.data(), expected.data());
    }
    Ok(())
}
#[test]
fn extended_schedule_metadata_roundtrips_and_invalid_interval_fails_before_assignment() -> Result<()>
{
    let snapshot_model = model(5)?;
    let mut optimizer = Adam::new(snapshot_model.parameters(), 0.2)?;
    let path = Temp::new();
    for schedule in [
        LrScheduler::polynomial(&optimizer, 4, 2.)?,
        LrScheduler::cosine_warm_restarts(&optimizer, 2, 3, 0.)?,
        LrScheduler::cyclic(&optimizer, 0.01, 0.1, CyclicConfig::new(2))?,
        LrScheduler::chained(vec![
            LrScheduler::constant(&optimizer, 0.5, 2)?,
            LrScheduler::step_lr(&optimizer, 2, 0.8)?,
        ])?,
        LrScheduler::sequential(
            vec![
                LrScheduler::linear(&optimizer, 0.2, 1., 2)?,
                LrScheduler::cosine(&optimizer, 4, 0.)?,
            ],
            &[2],
        )?,
    ] {
        let mut schedule = schedule;
        for _ in 0..3 {
            schedule.advance(&mut optimizer, None)?;
        }
        let metadata = checkpoint::TrainingMetadata {
            scheduler: Some(schedule.state_dict()),
            ..Default::default()
        };
        checkpoint::save_training_checkpoint_with_metadata(
            &path.0,
            &snapshot_model,
            &optimizer,
            &metadata,
        )?;
        let loaded = checkpoint::load_training_checkpoint_with_metadata(
            &path.0,
            &snapshot_model,
            &mut optimizer,
        )?;
        assert_eq!(loaded.scheduler, metadata.scheduler);
        assert_eq!(loaded.scheduler_interval, SchedulerInterval::Epoch);
    }
    let mut state = TrainingState {
        global_step: 1,
        ..TrainingState::default()
    };
    let mut schedule = LrScheduler::polynomial(&optimizer, 5, 2.)?;
    let before = optimizer.state_dict();
    let mut trained = model(5)?;
    // Use the actual bound model so the interval check, not bindings, rejects it.
    let mut optimizer = Adam::new(trained.parameters(), 0.2)?;
    let original = optimizer.state_dict();
    let mut options = FitOptions::new(&mut state);
    options.scheduler = Some(&mut schedule);
    options.scheduler_interval = SchedulerInterval::OptimizerStep;
    assert!(
        fit_with_options(
            &mut trained,
            &mut optimizer,
            &dataset()?,
            None,
            &mut loss::mse,
            &TrainConfig {
                epochs: 1,
                restore_best: false,
                ..Default::default()
            },
            &mut options
        )
        .is_err()
    );
    assert_eq!(optimizer.state_dict(), original);
    assert_eq!(before.parameter_shapes, original.parameter_shapes);
    Ok(())
}

#[test]
fn optimizer_step_best_snapshot_restores_the_historical_scheduler_and_interval() -> Result<()> {
    let data = dataset()?;
    let path = Temp::new();
    let config = TrainConfig {
        epochs: 4,
        batch_size: 3,
        shuffle: true,
        restore_best: true,
        min_delta: 1e6,
        ..TrainConfig::default()
    };
    let mut reference = model(42)?;
    let mut a = Adam::new(reference.parameters(), 0.02)?;
    let mut schedule = LrScheduler::one_cycle(&a, 0.03, OneCycleConfig::new(8))?;
    let mut progress = TrainingState::default();
    {
        let mut options = FitOptions::new(&mut progress);
        options.scheduler = Some(&mut schedule);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.gradient_accumulation_steps = 2;
        fit_with_options(
            &mut reference,
            &mut a,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(progress.epoch, 1);
    assert_eq!(progress.global_step, 2);
    assert_eq!(schedule.state_dict().steps, 2);
    let mut interrupted = model(42)?;
    let mut b = Adam::new(interrupted.parameters(), 0.02)?;
    let mut schedule_b = LrScheduler::one_cycle(&b, 0.03, OneCycleConfig::new(8))?;
    let mut state_b = TrainingState::default();
    {
        let mut callback = SaveStop {
            path: path.0.clone(),
            step: 3,
        };
        let mut options = FitOptions::new(&mut state_b);
        options.scheduler = Some(&mut schedule_b);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.gradient_accumulation_steps = 2;
        options.callback = Some(&mut callback);
        fit_with_options(
            &mut interrupted,
            &mut b,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    let mut resumed = model(999)?;
    let mut c = Adam::new(resumed.parameters(), 0.9)?;
    let metadata = checkpoint::load_training_checkpoint_with_metadata(&path.0, &resumed, &mut c)?;
    let best = metadata.best_snapshot.as_ref().unwrap().metadata()?;
    assert_eq!(best.scheduler_interval, SchedulerInterval::OptimizerStep);
    assert_eq!(best.scheduler.as_ref().unwrap().steps, 2);
    let mut schedule_c = LrScheduler::one_cycle(&c, 0.03, OneCycleConfig::new(8))?;
    schedule_c.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut state_c = metadata.training;
    {
        let mut options = FitOptions::new(&mut state_c);
        options.scheduler = Some(&mut schedule_c);
        options.scheduler_interval = metadata.scheduler_interval;
        options.gradient_accumulation_steps = 2;
        options.best_snapshot = metadata.best_snapshot;
        fit_with_options(
            &mut resumed,
            &mut c,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(state_c, progress);
    assert_eq!(c.state_dict(), a.state_dict());
    assert_eq!(schedule_c.state_dict(), schedule.state_dict());
    assert_eq!(resumed.rng_states(), reference.rng_states());
    for (actual, expected) in resumed.parameters().iter().zip(reference.parameters()) {
        assert_eq!(actual.data(), expected.data());
    }
    Ok(())
}

#[test]
fn zero_terminal_factors_zero_power_and_linear_onecycle_extrapolation_are_explicit() -> Result<()> {
    let optimizer = optimizer()?;
    let mut linear = LrScheduler::linear(&optimizer, 0.5, 0.0, 2)?;
    close(&linear.step(None)?, &[0.05, 0.0125]);
    assert_eq!(linear.step(None)?, vec![0.0, 0.0]);
    assert_eq!(linear.step(None)?, vec![0.0, 0.0]);
    let mut polynomial = LrScheduler::polynomial(&optimizer, 2, 0.0)?;
    for _ in 0..4 {
        assert_eq!(polynomial.step(None)?, vec![0.2, 0.05]);
    }
    let mut config = OneCycleConfig::new(16);
    config.pct_start = 0.25;
    config.anneal_strategy = AnnealStrategy::Linear;
    config.div_factor = 10.0;
    config.final_div_factor = 100.0;
    let mut schedule = LrScheduler::one_cycle(&optimizer, 0.8, config)?;
    for _ in 0..15 {
        schedule.step(None)?;
    }
    let minimum = schedule.state_dict();
    // PyTorch extrapolates below zero after the last linear endpoint. This
    // framework rejects a negative rate instead of applying it to an optimizer.
    assert!(schedule.step(None).is_err());
    assert_eq!(schedule.state_dict(), minimum);
    assert!(LrScheduler::chained(vec![LrScheduler::warmup(&optimizer, 3, 0.0)?]).is_err());
    let mut restart = LrScheduler::cosine_warm_restarts(&optimizer, 3, 1, 0.0)?;
    let mut large = restart.state_dict();
    large.steps = 1_u64 << 53;
    restart.load_state_dict(&large)?;
    // 2^53 + 1 is an exact integer-cycle boundary, but not an exact f64.
    assert_eq!(restart.step(None)?, vec![0.2, 0.05]);
    Ok(())
}

#[derive(Debug, Default)]
struct CaptureUpdate {
    state: Option<xiyiml::optim::OptimizerState>,
    values: Vec<Vec<f64>>,
}
impl TrainingCallback for CaptureUpdate {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(event.kind, TrainingEventKind::OptimizerStep) {
            self.state = Some(optimizer.state_dict());
            self.values = model.parameters().iter().map(Tensor::data).collect();
        }
        Ok(TrainingControl::Continue)
    }
}
#[test]
fn an_exhausted_update_schedule_fails_before_an_additional_optimizer_commit() -> Result<()> {
    let mut model = model(7)?;
    let mut optimizer = Adam::new(model.parameters(), 0.02)?;
    let mut schedule = LrScheduler::one_cycle(&optimizer, 0.03, OneCycleConfig::new(2))?;
    let mut progress = TrainingState::default();
    let mut capture = CaptureUpdate::default();
    {
        let mut options = FitOptions::new(&mut progress);
        options.scheduler = Some(&mut schedule);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.callback = Some(&mut capture);
        let result = fit_with_options(
            &mut model,
            &mut optimizer,
            &dataset()?,
            None,
            &mut loss::mse,
            &TrainConfig {
                epochs: 3,
                batch_size: 10,
                restore_best: false,
                ..TrainConfig::default()
            },
            &mut options,
        );
        assert!(result.is_err());
    }
    assert_eq!(progress.global_step, 2);
    assert_eq!(schedule.state_dict().steps, 2);
    assert_eq!(optimizer.state_dict(), capture.state.unwrap());
    assert_eq!(
        model
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>(),
        capture.values
    );
    Ok(())
}
