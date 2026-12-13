use xiyiml::{Result, Tensor};

fn parameter() -> Result<Tensor> {
    let p = Tensor::ones(&[2, 2])?;
    p.set_requires_grad(true)?;
    Ok(p)
}

#[test]
fn autograd_values() -> Result<()> {
    use xiyiml::{autograd::*, nn::Linear, random::Rng};
    let mismatch = GradientMismatch {
        input: 0,
        element: 1,
        output: 0,
        analytical: 1.,
        numerical: 2.,
    };
    check!(
        xiyiml::autograd::CheckpointModule => <_>,
        CheckpointModule::new(Linear::new(1, 1, true, &mut Rng::new(3))?),
        fmt
    );
    check!(
        xiyiml::autograd::CheckpointOptions,
        CheckpointOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::autograd::GradcheckOptions,
        GradcheckOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::autograd::GradcheckReport,
        GradcheckReport {
            checked: 1,
            max_absolute_error: 1.,
            mismatches: vec![mismatch.clone()]
        },
        clone,
        fmt
    );
    check!(xiyiml::autograd::GradientMismatch, mismatch, clone, fmt);
    Ok(())
}

#[test]
fn optim_values() -> Result<()> {
    use xiyiml::optim::*;
    let p = parameter()?;
    let sgd = Sgd::new(vec![p.clone()], 0.01)?;
    let lbfgs = Lbfgs::new(vec![p.clone()], 0.2)?;
    let mut hooks = Sgd::new(vec![p.clone()], 0.01)?.with_step_hooks();
    check!(
        xiyiml::optim::Adafactor,
        Adafactor::new(vec![p.clone()], 0.01)?,
        fmt
    );
    check!(
        xiyiml::optim::AdafactorConfig,
        AdafactorConfig::default(),
        clone,
        fmt
    );
    check!(xiyiml::optim::Adam, Adam::new(vec![p.clone()], 0.01)?, fmt);
    check!(xiyiml::optim::AdamConfig, AdamConfig::default(), clone, fmt);
    check!(
        xiyiml::optim::GradientStats,
        GradientStats::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::optim::Lbfgs,
        Lbfgs::new(vec![p.clone()], 0.01)?,
        fmt
    );
    check!(
        xiyiml::optim::LbfgsConfig,
        LbfgsConfig::default(),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::optim::LbfgsState,
        lbfgs.state_dict(),
        clone,
        eq,
        fmt
    );
    check!(xiyiml::optim::Muon, Muon::new(vec![p.clone()], 0.01)?, fmt);
    check!(xiyiml::optim::MuonConfig, MuonConfig::default(), clone, fmt);
    check!(
        xiyiml::optim::OptimizerState,
        sgd.state_dict(),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::optim::ParameterGroup,
        ParameterGroup::new(vec![p.clone()], 0.01, 0.)?,
        clone,
        fmt
    );
    check!(
        xiyiml::optim::ParameterGroupState,
        sgd.parameter_groups().remove(0),
        clone,
        eq,
        fmt
    );
    check!(xiyiml::optim::Sgd, Sgd::new(vec![p.clone()], 0.01)?, fmt);
    check!(xiyiml::optim::SgdConfig, SgdConfig::default(), clone, fmt);
    check!(
        xiyiml::optim::StepHookHandle,
        hooks.register_step_post_hook(|_| {}),
        clone,
        fmt
    );
    check!(
        xiyiml::optim::MuonLrAdjustment,
        MuonLrAdjustment::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::optim::OptimizerKind,
        OptimizerKind::Adam,
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn functional_values() -> Result<()> {
    use xiyiml::optim::functional::*;
    let p = parameter()?;
    check!(
        xiyiml::optim::functional::AdadeltaOptions,
        AdadeltaOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::AdadeltaState,
        AdadeltaState::new(&p)?,
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::AdagradOptions,
        AdagradOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::AdagradState,
        AdagradState::new(&p, 0.25)?,
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::AdamOptions,
        AdamOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::AdamState,
        AdamState::new(&p, true)?,
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::RmspropOptions,
        RmspropOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::RmspropState,
        RmspropState::new(&p, &RmspropOptions::default())?,
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::SgdMomentum,
        SgdMomentum::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::SgdOptions,
        SgdOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::optim::functional::SgdState,
        SgdState::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::optim::functional::HyperParameter,
        HyperParameter::Value(0.3),
        clone,
        fmt
    );
    Ok(())
}

#[test]
fn profiler_values() -> Result<()> {
    use xiyiml::profiler::*;
    let session = Profiler::start(ProfilerOptions {
        with_source: true,
        ..Default::default()
    })?;
    {
        let _scope = record_function("mini_batch");
        Tensor::ones(&[2, 1])?.sum()?;
    }
    let report = session.finish();
    let scope = report
        .events
        .iter()
        .find_map(|event| match event {
            TraceEvent::Scope(s) if s.name == "mini_batch" => Some(s),
            _ => None,
        })
        .expect("recorded scope");
    let memory = report
        .events
        .iter()
        .find_map(|event| match event {
            TraceEvent::Memory(m) if m.action == MemoryAction::Allocate => Some(m),
            _ => None,
        })
        .expect("allocation during scope");
    let stats = report.key_averages(true);
    assert!(
        stats
            .iter()
            .any(|row| row.name == "mini_batch" && row.calls == 1)
    );
    check!(xiyiml::profiler::MemoryEvent, memory.clone(), clone, fmt);
    check!(
        xiyiml::profiler::MemorySummary,
        MemorySummary::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::profiler::OperationStats,
        stats[0].clone(),
        clone,
        fmt
    );
    check!(xiyiml::profiler::ProfileEvent, scope.clone(), clone, fmt);
    check!(xiyiml::profiler::ProfileReport, report.clone(), clone, fmt);
    check!(
        xiyiml::profiler::Profiler,
        Profiler::start(ProfilerOptions::default())?,
        fmt
    );
    check!(
        xiyiml::profiler::ProfilerOptions,
        ProfilerOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::profiler::RecordGuard,
        RecordGuard::default(),
        default,
        fmt
    );
    check!(
        xiyiml::profiler::SourceLocation,
        scope.source.as_ref().unwrap().clone(),
        clone,
        fmt
    );
    check!(
        xiyiml::profiler::TableOptions,
        TableOptions::default(),
        clone,
        default,
        fmt
    );
    let metadata = TensorMetadata {
        shape: vec![2, 1],
        dtype: "F64".into(),
    };
    let mut changed = metadata.clone();
    changed.shape[1] = 3;
    assert_ne!(metadata, changed);
    assert!(metadata < changed);
    assert_eq!(changed.cmp(&metadata), std::cmp::Ordering::Greater);
    check!(
        xiyiml::profiler::TensorMetadata,
        metadata,
        clone,
        cmp,
        eq,
        fmt,
        partial_cmp
    );
    check!(
        xiyiml::profiler::CpuSort,
        CpuSort::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::profiler::MemoryAction,
        MemoryAction::Allocate,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::profiler::TraceEvent,
        TraceEvent::Scope(scope.clone()),
        clone,
        fmt
    );
    Ok(())
}

#[test]
fn scheduler_values() -> Result<()> {
    use xiyiml::scheduler::*;
    let opt = xiyiml::optim::Sgd::new(vec![parameter()?], 0.1)?;
    let schedule = LrScheduler::step_lr(&opt, 2, 0.5)?;
    check!(
        xiyiml::scheduler::CyclicConfig,
        CyclicConfig::new(4),
        clone,
        fmt
    );
    check!(xiyiml::scheduler::LrScheduler, schedule.clone(), clone, fmt);
    check!(
        xiyiml::scheduler::OneCycleConfig,
        OneCycleConfig::new(8),
        clone,
        fmt
    );
    check!(
        xiyiml::scheduler::SchedulerState,
        schedule.state_dict(),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::scheduler::AnnealStrategy,
        AnnealStrategy::Cosine,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::scheduler::CyclicMode,
        CyclicMode::Triangular,
        clone,
        fmt
    );
    check!(
        xiyiml::scheduler::SchedulerKind,
        SchedulerKind::Step,
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn train_values() -> Result<()> {
    use xiyiml::{
        data::{ChainDataset, OwnedTensorDataset, TensorDataset},
        nn::{Linear, Module},
        random::Rng,
        train::*,
    };
    let dataset = TensorDataset::new(Tensor::ones(&[2, 1])?, Tensor::zeros(&[2, 1])?)?;
    let source = MapBatchSource::new(&dataset, "two rows");
    let mut model = Linear::new(1, 1, true, &mut Rng::new(3))?;
    let mut optimizer = xiyiml::optim::Sgd::new(model.parameters(), 0.1)?;
    let mut state = TrainingState::default();
    let mut options = FitOptions::new(&mut state);
    let config = TrainConfig {
        epochs: 1,
        batch_size: 2,
        ..Default::default()
    };
    let history = fit_from_source(
        &mut model,
        &mut optimizer,
        &source,
        Some(&source),
        &mut xiyiml::loss::mse,
        &config,
        &mut options,
    )?;
    assert_eq!(history.best_epoch, Some(1));
    let best = options
        .best_snapshot
        .as_deref()
        .expect("validation snapshot")
        .clone();
    let cursor = options
        .source_state
        .clone()
        .expect("completed epoch cursor");
    let event = TrainingEvent {
        kind: TrainingEventKind::EpochEnd(history.epochs[0].clone()),
        state: options.state.clone(),
        scheduler: None,
        scheduler_interval: SchedulerInterval::Epoch,
        best_snapshot: options.best_snapshot.clone(),
        amp: None,
        batch_source: Some(cursor.clone()),
    };
    let chain = ChainDataset::new(vec![]);
    let threaded = std::sync::Arc::new(OwnedTensorDataset::from_dataset(&dataset)?);
    check!(xiyiml::train::BatchSourceState, cursor, clone, eq, fmt);
    check!(xiyiml::train::BestSnapshot, best, clone, eq);
    check!(
        xiyiml::train::EpochMetrics,
        history.epochs[0].clone(),
        clone,
        fmt
    );
    check!(xiyiml::train::FitOptions => <'_>, options, fmt);
    check!(
        xiyiml::train::History,
        History::default(),
        clone,
        default,
        fmt
    );
    check!(xiyiml::train::MapBatchSource => <'_, _, _>, source, fmt);
    check!(
        xiyiml::train::Metrics,
        history.epochs[0].training.clone(),
        clone,
        fmt
    );
    check!(
        xiyiml::train::ModelAverager,
        ModelAverager::new(AveragingStrategy::Stochastic, false)?,
        fmt
    );
    check!(
        xiyiml::train::ParallelBatchSource => <'_, _, _>,
        ParallelBatchSource::new(threaded, Default::default(), "workers"),
        fmt
    );
    check!(
        xiyiml::train::ReplayableIterableSource => <'_, _, _>,
        ReplayableIterableSource::new(&chain, 2, "iterables"),
        fmt
    );
    check!(
        xiyiml::train::StepLr,
        StepLr {
            step_size: 2,
            gamma: 0.5
        },
        clone,
        fmt
    );
    check!(
        xiyiml::train::TrainConfig,
        TrainConfig::default(),
        clone,
        fmt
    );
    check!(xiyiml::train::TrainerAmp => <'_>, TrainerAmp::bf16(), fmt);
    check!(
        xiyiml::train::TrainerAmpState,
        TrainerAmp::bf16().state_dict()?,
        clone,
        eq,
        fmt
    );
    check!(xiyiml::train::TrainingEvent, event.clone(), clone, fmt);
    check!(
        xiyiml::train::TrainingState,
        TrainingState::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::train::WeightCheckpoint,
        WeightCheckpoint::every_steps("weights.safetensors", 2)?,
        fmt
    );
    check!(
        xiyiml::train::AveragingStrategy,
        AveragingStrategy::Stochastic,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::train::SchedulerInterval,
        SchedulerInterval::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(xiyiml::train::Task, Task::Regression, clone, eq, fmt);
    check!(
        xiyiml::train::TrainingControl,
        TrainingControl::Continue,
        clone,
        eq,
        fmt
    );
    check!(xiyiml::train::TrainingEventKind, event.kind, clone, fmt);
    Ok(())
}
