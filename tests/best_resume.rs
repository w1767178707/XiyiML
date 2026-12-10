use std::{fs, path::PathBuf};
use xiyiml::{
    Result, Tensor,
    checkpoint::{self, TrainingMetadata},
    loss,
    nn::{Dropout, Linear, Module, Sequential, Tanh},
    optim::{Adam, Optimizer},
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
    train::*,
};

#[derive(Debug)]
struct Save {
    path: PathBuf,
}
impl TrainingCallback for Save {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(event.kind, TrainingEventKind::OptimizerStep) && event.state.global_step == 3 {
            assert!(event.best_snapshot.is_some());
            let metadata = TrainingMetadata::from_event(event);
            checkpoint::save_training_checkpoint_with_metadata(
                &self.path, model, optimizer, &metadata,
            )?;
            return Ok(TrainingControl::Stop);
        }
        Ok(TrainingControl::Continue)
    }
}
impl Drop for Save {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
fn model(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    Ok(Sequential::new()
        .add(Linear::new(2, 4, true, &mut rng)?)
        .add(Tanh)
        .add(Dropout::new(0.3, seed)?)
        .add(Linear::new(4, 1, true, &mut rng)?))
}

#[test]
fn historical_best_survives_mid_epoch_checkpoint_and_no_later_improvement() -> Result<()> {
    let inputs = Tensor::new((0..20).map(|i| i as f64 / 20. - 0.5).collect(), vec![10, 2])?;
    let targets = Tensor::new((0..10).map(|i| i as f64 / 10.).collect(), vec![10, 1])?;
    let data = xiyiml::data::TensorDataset::new(inputs, targets)?;
    let config = TrainConfig {
        epochs: 4,
        batch_size: 3,
        min_delta: 1e9,
        restore_best: true,
        ..Default::default()
    };
    let mut reference = model(7)?;
    let mut opt = Adam::new(reference.parameters(), 0.02)?;
    let mut schedule = LrScheduler::step_lr(&opt, 1, 0.7)?;
    let mut progress = TrainingState::default();
    let reference_best = {
        let mut options = FitOptions::new(&mut progress);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut schedule);
        let history = fit_with_options(
            &mut reference,
            &mut opt,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
        assert_eq!(history.best_epoch, Some(1));
        options.best_snapshot.unwrap()
    };
    assert_eq!(progress.epoch, 1);
    let mut interrupted = model(7)?;
    let mut interrupted_opt = Adam::new(interrupted.parameters(), 0.02)?;
    let mut interrupted_schedule = LrScheduler::step_lr(&interrupted_opt, 1, 0.7)?;
    let mut interrupted_progress = TrainingState::default();
    let mut callback = Save {
        path: std::env::temp_dir().join(format!("xiyiml-best-{}.nfg", std::process::id())),
    };
    {
        let mut options = FitOptions::new(&mut interrupted_progress);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut interrupted_schedule);
        options.callback = Some(&mut callback);
        fit_with_options(
            &mut interrupted,
            &mut interrupted_opt,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(interrupted_progress.global_step, 3);
    let mut resumed = model(999)?;
    let mut resumed_opt = Adam::new(resumed.parameters(), 0.9)?;
    let metadata = checkpoint::load_training_checkpoint_with_metadata(
        &callback.path,
        &resumed,
        &mut resumed_opt,
    )?;
    assert_eq!(
        metadata.best_snapshot.as_ref().unwrap().as_bytes(),
        reference_best.as_bytes()
    );
    let mut resumed_schedule = LrScheduler::step_lr(&resumed_opt, 1, 0.7)?;
    resumed_schedule.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut resumed_progress = metadata.training;
    {
        let mut options = FitOptions::new(&mut resumed_progress);
        options.best_snapshot = metadata.best_snapshot;
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut resumed_schedule);
        fit_with_options(
            &mut resumed,
            &mut resumed_opt,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(resumed_progress, progress);
    assert_eq!(resumed_opt.state_dict(), opt.state_dict());
    assert_eq!(resumed_schedule.state_dict(), schedule.state_dict());
    assert_eq!(resumed.rng_states(), reference.rng_states());
    for (a, b) in resumed.parameters().iter().zip(reference.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    Ok(())
}

#[test]
fn malformed_historical_snapshot_is_rejected_without_changes() -> Result<()> {
    assert!(BestSnapshot::from_bytes(vec![1, 2, 3]).is_err());
    let records = vec![("metadata/best_snapshot".into(), Tensor::scalar(1.))];
    assert!(BestSnapshot::from_bytes(checkpoint::encode_named_tensors(&records)?).is_err());
    Ok(())
}

#[test]
fn exhausted_progress_never_repeats_an_epoch_or_partly_updates_parameters() -> Result<()> {
    let data = xiyiml::data::TensorDataset::new(Tensor::ones(&[2, 2])?, Tensor::zeros(&[2, 1])?)?;
    let mut network = model(11)?;
    let mut optimizer = Adam::new(network.parameters(), 0.01)?;
    let before = network
        .parameters()
        .iter()
        .map(Tensor::data)
        .collect::<Vec<_>>();
    let original_rng = network.rng_states();
    let original_optimizer = optimizer.state_dict();
    let mut progress = TrainingState {
        global_step: u64::MAX,
        ..Default::default()
    };
    let mut options = FitOptions::new(&mut progress);
    assert!(
        fit_with_options(
            &mut network,
            &mut optimizer,
            &data,
            None,
            &mut loss::mse,
            &TrainConfig {
                epochs: 1,
                ..Default::default()
            },
            &mut options
        )
        .is_err()
    );
    assert_eq!(
        network
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>(),
        before
    );
    assert_eq!(network.rng_states(), original_rng);
    assert_eq!(optimizer.state_dict(), original_optimizer);
    let mut progress = TrainingState {
        epoch: usize::MAX,
        ..Default::default()
    };
    let mut options = FitOptions::new(&mut progress);
    let history = fit_with_options(
        &mut network,
        &mut optimizer,
        &data,
        None,
        &mut loss::mse,
        &TrainConfig {
            epochs: usize::MAX,
            ..Default::default()
        },
        &mut options,
    )?;
    assert!(history.epochs.is_empty());
    assert_eq!(
        network
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>(),
        before
    );
    Ok(())
}

#[derive(Debug)]
struct Scenario {
    network: Sequential,
    optimizer: Adam,
    progress: TrainingState,
    scheduler: LrScheduler,
    best: std::rc::Rc<BestSnapshot>,
}
fn scenario() -> Result<Scenario> {
    let data = xiyiml::data::TensorDataset::new(Tensor::ones(&[2, 2])?, Tensor::zeros(&[2, 1])?)?;
    let mut network = model(17)?;
    let mut optimizer = Adam::new(network.parameters(), 0.01)?;
    let mut scheduler = LrScheduler::step_lr(&optimizer, 1, 0.8)?;
    let mut progress = TrainingState::default();
    let best = {
        let mut options = FitOptions::new(&mut progress);
        options.scheduler = Some(&mut scheduler);
        fit_with_options(
            &mut network,
            &mut optimizer,
            &data,
            Some(&data),
            &mut loss::mse,
            &TrainConfig {
                epochs: 1,
                batch_size: 2,
                ..Default::default()
            },
            &mut options,
        )?;
        options.best_snapshot.unwrap()
    };
    Ok(Scenario {
        network,
        optimizer,
        progress,
        scheduler,
        best,
    })
}

#[test]
fn incompatible_best_scheduler_fails_before_any_training_or_rewind() -> Result<()> {
    let mut session = scenario()?;
    let data = xiyiml::data::TensorDataset::new(Tensor::ones(&[2, 2])?, Tensor::zeros(&[2, 1])?)?;
    let original = session
        .network
        .parameters()
        .iter()
        .map(Tensor::data)
        .collect::<Vec<_>>();
    let original_opt = session.optimizer.state_dict();
    let progress = session.progress.clone();
    let mut cosine = LrScheduler::cosine(&session.optimizer, 10, 0.0)?;
    let schedule_before = cosine.state_dict();
    let mut options = FitOptions::new(&mut session.progress);
    options.best_snapshot = Some(session.best);
    options.scheduler = Some(&mut cosine);
    assert!(
        fit_with_options(
            &mut session.network,
            &mut session.optimizer,
            &data,
            Some(&data),
            &mut loss::mse,
            &TrainConfig {
                epochs: 2,
                batch_size: 2,
                ..Default::default()
            },
            &mut options
        )
        .is_err()
    );
    assert_eq!(
        session
            .network
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>(),
        original
    );
    assert_eq!(session.optimizer.state_dict(), original_opt);
    assert_eq!(session.progress, progress);
    assert_eq!(cosine.state_dict(), schedule_before);
    Ok(())
}

#[test]
fn inconsistent_outer_progress_and_schedule_are_rejected_transactionally() -> Result<()> {
    let session = scenario()?;
    let path = Save {
        path: std::env::temp_dir()
            .join(format!("xiyiml-malformed-best-{}.nfg", std::process::id())),
    };
    for case in 0..3 {
        let mut metadata = TrainingMetadata {
            training: session.progress.clone(),
            scheduler: Some(session.scheduler.state_dict()),
            best_snapshot: Some(session.best.clone()),
            ..Default::default()
        };
        match case {
            0 => metadata.training.epoch = 0,
            1 => metadata.scheduler.as_mut().unwrap().current_lrs[0] *= 0.5,
            _ => metadata.scheduler = None,
        };
        checkpoint::save_training_checkpoint_with_metadata(
            &path.path,
            &session.network,
            &session.optimizer,
            &metadata,
        )?;
        let target = model(99)?;
        let mut optimizer = Adam::new(target.parameters(), 0.4)?;
        let values = target
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>();
        let original = optimizer.state_dict();
        let rng = target.rng_states();
        assert!(
            checkpoint::load_training_checkpoint_with_metadata(&path.path, &target, &mut optimizer)
                .is_err()
        );
        assert_eq!(
            target
                .parameters()
                .iter()
                .map(Tensor::data)
                .collect::<Vec<_>>(),
            values
        );
        assert_eq!(optimizer.state_dict(), original);
        assert_eq!(target.rng_states(), rng);
    }
    Ok(())
}
