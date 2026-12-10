use std::{
    cell::Cell,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use xiyiml::{
    DType, Error, Result, Tensor,
    amp::{AutocastConfig, GradScaler, GradScalerConfig},
    checkpoint::{self, TrainingMetadata},
    data::*,
    loss,
    nn::{Dropout, Linear, Module, Sequential, Tanh},
    optim::{Adam, Optimizer, Sgd},
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
    train::*,
};
fn data(n: usize) -> Result<TensorDataset> {
    TensorDataset::new(
        Tensor::new((0..n).map(|i| i as f64 / 7. - 0.5).collect(), vec![n, 1])?,
        Tensor::new((0..n).map(|i| 0.3 + i as f64 / 11.).collect(), vec![n, 1])?,
    )
}
fn linear() -> Result<Linear> {
    Linear::new(1, 1, true, &mut Rng::new(3))
}
fn config(epochs: usize) -> TrainConfig {
    TrainConfig {
        epochs,
        batch_size: 3,
        shuffle: false,
        restore_best: false,
        ..Default::default()
    }
}
#[derive(Debug)]
struct DoubleTarget;
impl Collate for DoubleTarget {
    fn collate(&self, s: &[Sample]) -> Result<(Tensor, Tensor)> {
        let (x, y) = StackCollate.collate(s)?;
        Ok((x, y.scale(2.)?))
    }
}
fn equal(a: &dyn Module, b: &dyn Module) {
    for ((an, av), (bn, bv)) in a.named_parameters().into_iter().zip(b.named_parameters()) {
        assert_eq!(an, bn);
        assert_eq!(av.data(), bv.data());
    }
}

#[test]
fn weighted_custom_collation_and_accumulation_match_manual_minibatches() -> Result<()> {
    let data = data(7)?;
    let sampler = WeightedRandomSampler::new(vec![1., 2., 1., 3., 4., 1., 2.], 17, true)?;
    let source = MapBatchSource::new(&data, "weighted-doubled-v1")
        .with_sampler(&sampler)
        .with_collate(DoubleTarget);
    let cfg = TrainConfig {
        batch_size: 4,
        ..config(1)
    };
    let mut expected = linear()?;
    let mut actual = linear()?;
    let mut expected_opt = Sgd::new(expected.parameters(), 0.02)?;
    let mut actual_opt = Sgd::new(actual.parameters(), 0.02)?;
    let mut state = TrainingState::default();
    let mut options = FitOptions::new(&mut state);
    options.gradient_accumulation_steps = 2;
    let history = fit_from_source(
        &mut actual,
        &mut actual_opt,
        &source,
        None,
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    let saved = options.source_state.clone().unwrap();
    assert_eq!(saved.order.as_ref().unwrap().len(), 17);
    assert_eq!(history.epochs[0].training.samples, 17);
    assert_eq!(options.state.global_step, 3);
    let mut batches = DataLoader::from_indices(
        &data,
        (**saved.order.as_ref().unwrap()).clone(),
        BatchConfig {
            batch_size: 4,
            shuffle: false,
            seed: 42,
            drop_last: false,
        },
        DoubleTarget,
    )?;
    loop {
        let window = batches.by_ref().take(2).collect::<Result<Vec<_>>>()?;
        if window.is_empty() {
            break;
        }
        expected_opt.zero_grad();
        let n: usize = window.iter().map(|b| b.indices.len()).sum();
        for b in window {
            loss::mse(&expected.forward(&b.inputs)?, &b.targets)?
                .scale(b.indices.len() as f64 / n as f64)?
                .backward()?;
        }
        expected_opt.step()?;
    }
    equal(&actual, &expected);
    assert_eq!(actual_opt.state_dict(), expected_opt.state_dict());
    assert_eq!(BatchSourceState::from_bytes(&saved.to_bytes()?)?, saved);
    expected.eval();
    Ok(())
}

#[test]
fn worker_source_matches_map_source_and_keeps_owned_payloads() -> Result<()> {
    let data = data(13)?;
    let owned = Arc::new(OwnedTensorDataset::from_dataset(&data)?);
    let map = MapBatchSource::new(&data, "map-v1");
    let parallel = ParallelBatchSource::new(
        owned,
        ParallelLoaderConfig {
            workers: 2,
            prefetch_factor: 1,
        },
        "workers-v1",
    );
    let mut expected = linear()?;
    let mut actual = linear()?;
    let mut ao = Adam::new(actual.parameters(), 0.01)?;
    let mut eo = Adam::new(expected.parameters(), 0.01)?;
    let mut a = TrainingState::default();
    let mut e = TrainingState::default();
    let cfg = TrainConfig {
        shuffle: true,
        ..config(3)
    };
    let mut opts = FitOptions::new(&mut a);
    opts.gradient_accumulation_steps = 2;
    fit_from_source(
        &mut actual,
        &mut ao,
        &parallel,
        None,
        &mut loss::mse,
        &cfg,
        &mut opts,
    )?;
    let mut opts = FitOptions::new(&mut e);
    opts.gradient_accumulation_steps = 2;
    fit_from_source(
        &mut expected,
        &mut eo,
        &map,
        None,
        &mut loss::mse,
        &cfg,
        &mut opts,
    )?;
    equal(&actual, &expected);
    assert_eq!(ao.state_dict(), eo.state_dict());
    assert_eq!(a, e);
    Ok(())
}

#[derive(Debug)]
struct Stream {
    reads: Rc<Cell<usize>>,
    length: Option<usize>,
}
impl IterableDataset for Stream {
    fn iter(&self) -> Box<dyn Iterator<Item = Result<Sample>> + '_> {
        Box::new((0..).take(self.length.unwrap_or(usize::MAX)).map(|i| {
            self.reads.set(self.reads.get() + 1);
            Ok(Sample {
                input: Tensor::new(vec![i as f64 / 10.], vec![1])?,
                target: Tensor::new(vec![0.2 + i as f64 / 7.], vec![1])?,
            })
        }))
    }
}
#[derive(Debug)]
struct Stop {
    step: u64,
    event: Option<TrainingEvent>,
}
impl TrainingCallback for Stop {
    fn call(
        &mut self,
        e: &TrainingEvent,
        _: &dyn Module,
        _: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(e.kind, TrainingEventKind::OptimizerStep) && e.state.global_step == self.step {
            self.event = Some(e.clone());
            Ok(TrainingControl::Stop)
        } else {
            Ok(TrainingControl::Continue)
        }
    }
}

#[test]
fn unknown_length_source_is_lazy_and_replays_only_consumed_batches() -> Result<()> {
    let reads = Rc::new(Cell::new(0));
    let stream = Stream {
        reads: reads.clone(),
        length: Some(11),
    };
    let source = ReplayableIterableSource::new(&stream, 20, "finite-sequence-v1");
    let mut actual = linear()?;
    let mut expected = linear()?;
    let mut ao = Adam::new(actual.parameters(), 0.02)?;
    let mut eo = Adam::new(expected.parameters(), 0.02)?;
    let mut a = TrainingState::default();
    let mut e = TrainingState::default();
    let mut stop = Stop {
        step: 1,
        event: None,
    };
    let mut opts = FitOptions::new(&mut a);
    opts.gradient_accumulation_steps = 2;
    opts.callback = Some(&mut stop);
    fit_from_source(
        &mut actual,
        &mut ao,
        &source,
        None,
        &mut loss::mse,
        &config(1),
        &mut opts,
    )?;
    assert_eq!(reads.get(), 6);
    assert_eq!(opts.state.batch_cursor, 2);
    assert!(!opts.source_state.as_ref().unwrap().exhausted);
    opts.callback = None;
    let h = fit_from_source(
        &mut actual,
        &mut ao,
        &source,
        None,
        &mut loss::mse,
        &config(1),
        &mut opts,
    )?;
    assert_eq!(h.epochs[0].training.samples, 5);
    assert_eq!(opts.state.global_step, 2);
    assert_eq!(opts.source_state.as_ref().unwrap().total_batches, Some(4));
    let mut opts = FitOptions::new(&mut e);
    opts.gradient_accumulation_steps = 2;
    fit_from_source(
        &mut expected,
        &mut eo,
        &source,
        None,
        &mut loss::mse,
        &config(1),
        &mut opts,
    )?;
    equal(&actual, &expected);
    assert_eq!(ao.state_dict(), eo.state_dict());
    assert_eq!(a, e);
    Ok(())
}

#[test]
fn infinite_iterable_has_explicit_epoch_budget_and_no_shuffle() -> Result<()> {
    let reads = Rc::new(Cell::new(0));
    let stream = Stream {
        reads: reads.clone(),
        length: None,
    };
    let source = ReplayableIterableSource::new(&stream, 3, "infinite-v1");
    let mut m = linear()?;
    let mut opt = Adam::new(m.parameters(), 0.01)?;
    let mut state = TrainingState::default();
    let mut opts = FitOptions::new(&mut state);
    opts.gradient_accumulation_steps = 2;
    let cfg = TrainConfig {
        batch_size: 2,
        ..config(1)
    };
    let h = fit_from_source(
        &mut m,
        &mut opt,
        &source,
        None,
        &mut loss::mse,
        &cfg,
        &mut opts,
    )?;
    assert_eq!(reads.get(), 6);
    assert_eq!(h.epochs[0].training.samples, 6);
    assert_eq!(opts.state.global_step, 2);
    let state_before = opts.state.clone();
    let p = m.weight.data();
    let optimizer = opt.state_dict();
    assert!(
        fit_from_source(
            &mut m,
            &mut opt,
            &source,
            None,
            &mut loss::mse,
            &TrainConfig {
                epochs: 2,
                shuffle: true,
                ..cfg
            },
            &mut opts
        )
        .is_err()
    );
    assert_eq!(p, m.weight.data());
    assert_eq!(optimizer, opt.state_dict());
    assert_eq!(state_before, *opts.state);
    Ok(())
}

static FILE_ID: AtomicU64 = AtomicU64::new(0);
#[derive(Debug)]
struct Save {
    path: PathBuf,
    step: u64,
}
impl Save {
    fn new(step: u64) -> Self {
        Self {
            path: std::env::temp_dir().join(format!(
                "nfg-loader-{}-{}.nfg",
                std::process::id(),
                FILE_ID.fetch_add(1, Ordering::Relaxed)
            )),
            step,
        }
    }
}
impl Drop for Save {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
impl TrainingCallback for Save {
    fn call(
        &mut self,
        e: &TrainingEvent,
        m: &dyn Module,
        o: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(e.kind, TrainingEventKind::OptimizerStep) && e.state.global_step == self.step {
            checkpoint::save_training_checkpoint_with_metadata(
                &self.path,
                m,
                o,
                &TrainingMetadata::try_from_event(e)?,
            )?;
            Ok(TrainingControl::Stop)
        } else {
            Ok(TrainingControl::Continue)
        }
    }
}
fn network() -> Result<Sequential> {
    let m = Sequential::new()
        .add(Linear::new(1, 3, true, &mut Rng::new(3))?)
        .add(Tanh)
        .add(Dropout::new(0.2, 6)?)
        .add(Linear::new(3, 1, true, &mut Rng::new(9))?);
    m.to_dtype(DType::F32)?;
    Ok(m)
}
fn scaler() -> Result<GradScaler> {
    GradScaler::new(GradScalerConfig {
        init_scale: 128.,
        growth_interval: 2,
        ..Default::default()
    })
}

#[test]
fn parallel_amp_checkpoint_mid_epoch_restores_order_rng_schedule_and_best() -> Result<()> {
    let original = data(9)?;
    let data = TensorDataset::new(
        original.inputs().to_dtype(DType::F32)?,
        original.targets().to_dtype(DType::F32)?,
    )?;
    let owned = Arc::new(OwnedTensorDataset::from_dataset(&data)?);
    let source = ParallelBatchSource::new(
        owned.clone(),
        ParallelLoaderConfig {
            workers: 2,
            prefetch_factor: 2,
        },
        "stable-workers-v1",
    );
    let mut expected = network()?;
    let mut actual = network()?;
    let mut eo = Adam::new(expected.parameters(), 0.01)?;
    let mut ao = Adam::new(actual.parameters(), 0.01)?;
    let mut es = scaler()?;
    let mut acs = scaler()?;
    let mut el = LrScheduler::step_lr(&eo, 1, 0.8)?;
    let mut al = LrScheduler::step_lr(&ao, 1, 0.8)?;
    let mut ep = TrainingState::default();
    let mut ap = TrainingState::default();
    let cfg = TrainConfig {
        batch_size: 2,
        shuffle: true,
        restore_best: true,
        min_delta: 1e9,
        ..config(3)
    };
    let mut options = FitOptions::new(&mut ep);
    options.gradient_accumulation_steps = 2;
    options.scheduler = Some(&mut el);
    options.scheduler_interval = SchedulerInterval::OptimizerStep;
    options.amp = Some(TrainerAmp::new(AutocastConfig::default(), Some(&mut es)));
    fit_from_source(
        &mut expected,
        &mut eo,
        &source,
        Some(&source),
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    let expected_source = options.source_state.clone();
    drop(options);
    let mut save = Save::new(4);
    let mut options = FitOptions::new(&mut ap);
    options.gradient_accumulation_steps = 2;
    options.scheduler = Some(&mut al);
    options.scheduler_interval = SchedulerInterval::OptimizerStep;
    options.amp = Some(TrainerAmp::new(AutocastConfig::default(), Some(&mut acs)));
    options.callback = Some(&mut save);
    fit_from_source(
        &mut actual,
        &mut ao,
        &source,
        Some(&source),
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    drop(options);
    let mut resumed = network()?;
    let mut ro = Adam::new(resumed.parameters(), 0.01)?;
    let metadata =
        checkpoint::load_training_checkpoint_with_metadata(&save.path, &resumed, &mut ro)?;
    assert_eq!(metadata.training.batch_cursor, 2);
    let saved = BatchSourceState::from_metadata(&metadata)?.unwrap();
    assert_eq!(saved.epoch, 2);
    assert_eq!(saved.order.as_ref().unwrap().len(), 9);
    let mut rp = metadata.training.clone();
    let mut rs = scaler()?;
    let mut rl = LrScheduler::step_lr(&ro, 1, 0.8)?;
    rl.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut amp = TrainerAmp::new(AutocastConfig::default(), Some(&mut rs));
    amp.load_metadata(&metadata)?;
    // Worker count is a performance choice; seeds depend on sample positions.
    let source = ParallelBatchSource::new(
        owned,
        ParallelLoaderConfig {
            workers: 1,
            prefetch_factor: 1,
        },
        "stable-workers-v1",
    );
    let mut options = FitOptions::new(&mut rp);
    options.gradient_accumulation_steps = 2;
    options.scheduler = Some(&mut rl);
    options.scheduler_interval = metadata.scheduler_interval;
    options.amp = Some(amp);
    options.source_state = Some(saved);
    options.best_snapshot = metadata.best_snapshot;
    fit_from_source(
        &mut resumed,
        &mut ro,
        &source,
        Some(&source),
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    assert_eq!(options.source_state, expected_source);
    drop(options);
    equal(&resumed, &expected);
    assert_eq!(ro.state_dict(), eo.state_dict());
    assert_eq!(rs.state_dict()?, es.state_dict()?);
    assert_eq!(rl.state_dict(), el.state_dict());
    assert_eq!(rp, ep);
    assert_eq!(resumed.rng_states(), expected.rng_states());
    Ok(())
}

#[test]
fn source_identity_config_and_missing_resume_state_reject_before_mutation() -> Result<()> {
    let d = data(8)?;
    let source = MapBatchSource::new(&d, "content-v1");
    let mut m = linear()?;
    let mut opt = Adam::new(m.parameters(), 0.01)?;
    let mut state = TrainingState::default();
    let mut stop = Stop {
        step: 1,
        event: None,
    };
    let mut options = FitOptions::new(&mut state);
    options.callback = Some(&mut stop);
    fit_from_source(
        &mut m,
        &mut opt,
        &source,
        None,
        &mut loss::mse,
        &config(2),
        &mut options,
    )?;
    options.callback = None;
    let old = m.weight.data();
    let old_opt = opt.state_dict();
    let old_progress = options.state.clone();
    let old_source = options.source_state.clone();
    for (source, cfg) in [
        (MapBatchSource::new(&d, "changed-v2"), config(2)),
        (
            MapBatchSource::new(&d, "content-v1"),
            TrainConfig {
                batch_size: 2,
                ..config(2)
            },
        ),
        (
            MapBatchSource::new(&d, "content-v1"),
            TrainConfig {
                seed: 9,
                ..config(2)
            },
        ),
    ] {
        assert!(
            fit_from_source(
                &mut m,
                &mut opt,
                &source,
                None,
                &mut loss::mse,
                &cfg,
                &mut options
            )
            .is_err()
        );
        assert_eq!(m.weight.data(), old);
        assert_eq!(opt.state_dict(), old_opt);
        assert_eq!(*options.state, old_progress);
        assert_eq!(options.source_state, old_source);
    }
    options.source_state = None;
    assert!(
        fit_from_source(
            &mut m,
            &mut opt,
            &source,
            None,
            &mut loss::mse,
            &config(2),
            &mut options
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn failed_first_objective_leaves_source_boundary_retryable() -> Result<()> {
    let d = data(4)?;
    let source = MapBatchSource::new(&d, "retry-v1");
    let mut m = linear()?;
    let mut opt = Adam::new(m.parameters(), 0.01)?;
    let mut state = TrainingState::default();
    let mut options = FitOptions::new(&mut state);
    assert!(
        fit_from_source(
            &mut m,
            &mut opt,
            &source,
            None,
            &mut |_, _| Err(Error::InvalidArgument("objective failed".into())),
            &config(1),
            &mut options
        )
        .is_err()
    );
    assert!(options.source_state.is_none());
    assert_eq!(*options.state, TrainingState::default());
    fit_from_source(
        &mut m,
        &mut opt,
        &source,
        None,
        &mut loss::mse,
        &config(1),
        &mut options,
    )?;
    Ok(())
}

#[test]
fn malformed_reserved_source_metadata_is_rejected_before_checkpoint_commit() -> Result<()> {
    let d = data(4)?;
    let source = MapBatchSource::new(&d, "metadata-v1");
    let mut m = linear()?;
    let mut opt = Adam::new(m.parameters(), 0.01)?;
    let mut state = TrainingState::default();
    let mut stop = Stop {
        step: 1,
        event: None,
    };
    let mut options = FitOptions::new(&mut state);
    options.callback = Some(&mut stop);
    fit_from_source(
        &mut m,
        &mut opt,
        &source,
        None,
        &mut loss::mse,
        &config(1),
        &mut options,
    )?;
    drop(options);
    let mut metadata = TrainingMetadata::try_from_event(stop.event.as_ref().unwrap())?;
    let save = Save::new(1);
    checkpoint::save_training_checkpoint_with_metadata(&save.path, &m, &opt, &metadata)?;
    let original = std::fs::read(&save.path)?;
    metadata.extra.insert(BATCH_SOURCE_KEY.into(), vec![0]);
    assert!(
        checkpoint::save_training_checkpoint_with_metadata(&save.path, &m, &opt, &metadata)
            .is_err()
    );
    assert_eq!(std::fs::read(&save.path)?, original);
    let mut records = checkpoint::decode_named_tensors(&original)?;
    let blob = Tensor::from_i64(vec![1, 0], vec![2])?;
    *records
        .iter_mut()
        .find(|(n, _)| n == &format!("metadata/extra/{BATCH_SOURCE_KEY}"))
        .unwrap() = (format!("metadata/extra/{BATCH_SOURCE_KEY}"), blob);
    std::fs::write(&save.path, checkpoint::encode_named_tensors(&records)?)?;
    let target = linear()?;
    let mut to = Adam::new(target.parameters(), 0.01)?;
    let before = target.weight.data();
    let before_opt = to.state_dict();
    assert!(
        checkpoint::load_training_checkpoint_with_metadata(&save.path, &target, &mut to).is_err()
    );
    assert_eq!(target.weight.data(), before);
    assert_eq!(to.state_dict(), before_opt);
    Ok(())
}

#[derive(Default)]
struct CountSampler {
    calls: Cell<usize>,
}
impl std::fmt::Debug for CountSampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("counted_random_sampler-v1")
    }
}
impl Sampler for CountSampler {
    fn sample(&self, length: usize, rng: &mut Rng) -> Result<Vec<usize>> {
        self.calls.set(self.calls.get() + 1);
        RandomSampler::default().sample(length, rng)
    }
}
#[test]
fn sampled_order_is_restored_without_redrawing_and_accumulation_policy_is_checked() -> Result<()> {
    let d = data(8)?;
    let sampler = CountSampler::default();
    let source = MapBatchSource::new(&d, "counted-order-v1").with_sampler(&sampler);
    let mut m = linear()?;
    let mut opt = Adam::new(m.parameters(), 0.01)?;
    let mut state = TrainingState::default();
    let mut stop = Stop {
        step: 1,
        event: None,
    };
    let mut options = FitOptions::new(&mut state);
    options.callback = Some(&mut stop);
    options.gradient_accumulation_steps = 2;
    fit_from_source(
        &mut m,
        &mut opt,
        &source,
        None,
        &mut loss::mse,
        &config(1),
        &mut options,
    )?;
    assert_eq!(sampler.calls.get(), 1);
    let saved_order = options.source_state.as_ref().unwrap().order.clone();
    options.callback = None;
    options.gradient_accumulation_steps = 1;
    let before = m.weight.data();
    let optimizer = opt.state_dict();
    assert!(
        fit_from_source(
            &mut m,
            &mut opt,
            &source,
            None,
            &mut loss::mse,
            &config(1),
            &mut options
        )
        .is_err()
    );
    assert_eq!(before, m.weight.data());
    assert_eq!(optimizer, opt.state_dict());
    options.gradient_accumulation_steps = 2;
    fit_from_source(
        &mut m,
        &mut opt,
        &source,
        None,
        &mut loss::mse,
        &config(1),
        &mut options,
    )?;
    assert_eq!(sampler.calls.get(), 1);
    assert_eq!(options.source_state.as_ref().unwrap().order, saved_order);
    Ok(())
}
#[test]
fn short_final_unknown_window_can_checkpoint_before_epoch_end_and_finish_without_update()
-> Result<()> {
    let reads = Rc::new(Cell::new(0));
    let data = Stream {
        reads: reads.clone(),
        length: Some(5),
    };
    let source = ReplayableIterableSource::new(&data, 9, "short-tail-v1");
    let mut m = linear()?;
    let mut optimizer = Adam::new(m.parameters(), 0.01)?;
    let mut state = TrainingState::default();
    let mut stop = Stop {
        step: 2,
        event: None,
    };
    let mut options = FitOptions::new(&mut state);
    options.gradient_accumulation_steps = 2;
    options.callback = Some(&mut stop);
    let cfg = TrainConfig {
        batch_size: 2,
        ..config(1)
    };
    fit_from_source(
        &mut m,
        &mut optimizer,
        &source,
        None,
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    assert_eq!(options.state.batch_cursor, 3);
    assert!(options.source_state.as_ref().unwrap().exhausted);
    let before = m.weight.data();
    let opt = optimizer.state_dict();
    let source_state = options.source_state.clone();
    drop(options);
    let metadata = TrainingMetadata::try_from_event(stop.event.as_ref().unwrap())?;
    assert_eq!(BatchSourceState::from_metadata(&metadata)?, source_state);
    let mut options = FitOptions::new(&mut state);
    options.gradient_accumulation_steps = 2;
    options.source_state = source_state;
    fit_from_source(
        &mut m,
        &mut optimizer,
        &source,
        None,
        &mut loss::mse,
        &cfg,
        &mut options,
    )?;
    assert_eq!(m.weight.data(), before);
    assert_eq!(optimizer.state_dict(), opt);
    assert_eq!(options.state.global_step, 2);
    assert_eq!(options.state.epoch, 1);
    assert_eq!(options.state.batch_cursor, 0);
    Ok(())
}

#[test]
fn large_weighted_policy_keeps_bounded_schema_and_invalid_partial_window_cannot_save() -> Result<()>
{
    let d = data(10_000)?;
    let sampler = WeightedRandomSampler::new(vec![1.; 10_000], 25, true)?;
    let source = MapBatchSource::new(&d, "large-weighted-v1").with_sampler(&sampler);
    assert!(source.schema()?.len() < 256);
    let mut m = linear()?;
    let mut optimizer = Adam::new(m.parameters(), 0.01)?;
    let mut state = TrainingState::default();
    let mut stop = Stop {
        step: 1,
        event: None,
    };
    let mut options = FitOptions::new(&mut state);
    options.gradient_accumulation_steps = 2;
    options.callback = Some(&mut stop);
    fit_from_source(
        &mut m,
        &mut optimizer,
        &source,
        None,
        &mut loss::mse,
        &config(1),
        &mut options,
    )?;
    let mut bad = options.source_state.clone().unwrap();
    bad.batch_cursor = 1;
    assert!(bad.to_bytes().is_err());
    let mut malformed = options.source_state.as_ref().unwrap().to_bytes()?;
    // Cursor is the fifth little-endian integer after the version header.
    malformed[40..48].copy_from_slice(&1u64.to_le_bytes());
    assert!(BatchSourceState::from_bytes(&malformed).is_err());
    Ok(())
}
