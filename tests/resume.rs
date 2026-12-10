use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    Result, Tensor,
    checkpoint::*,
    data::*,
    loss,
    nn::{Dropout, Linear, Module, Sequential, Tanh},
    optim::{Adam, Optimizer},
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
    train::*,
};

static ID: AtomicU64 = AtomicU64::new(0);
struct TestPath(PathBuf);
impl TestPath {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-resume-{}-{}.nfg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for TestPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn model(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    Ok(Sequential::new()
        .add(Linear::new(2, 5, true, &mut rng)?)
        .add(Tanh)
        .add(Dropout::new(0.3, seed.wrapping_add(100))?)
        .add(Linear::new(5, 1, true, &mut rng)?))
}
fn dataset() -> Result<TensorDataset> {
    let x: Vec<f64> = (0..20).map(|i| f64::from(i) / 20.0 - 0.5).collect();
    let y = x
        .as_chunks::<2>()
        .0
        .iter()
        .map(|a| a[0] * 0.7 + a[1] * 0.3)
        .collect();
    TensorDataset::new(Tensor::new(x, vec![10, 2])?, Tensor::new(y, vec![10, 1])?)
}

#[derive(Debug)]
struct SaveThenStop {
    path: PathBuf,
    step: u64,
}
impl TrainingCallback for SaveThenStop {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(event.kind, TrainingEventKind::OptimizerStep)
            && event.state.global_step == self.step
        {
            let metadata = TrainingMetadata {
                training: event.state.clone(),
                scheduler: event.scheduler.clone(),
                extra: BTreeMap::from([("experiment".into(), b"dropout-mid-epoch".to_vec())]),
                ..TrainingMetadata::default()
            };
            save_training_checkpoint_with_metadata(&self.path, model, optimizer, &metadata)?;
            Ok(TrainingControl::Stop)
        } else {
            Ok(TrainingControl::Continue)
        }
    }
}

#[test]
fn dropout_shuffle_accumulation_scheduler_resume_matches_uninterrupted_training() -> Result<()> {
    let data = dataset()?;
    let config = TrainConfig {
        epochs: 4,
        batch_size: 3,
        shuffle: true,
        seed: 93,
        restore_best: false,
        ..TrainConfig::default()
    };
    let mut reference = model(7)?;
    let mut optimizer = Adam::adamw(reference.parameters(), 0.02, 0.01)?;
    let mut schedule = LrScheduler::step_lr(&optimizer, 1, 0.8)?;
    let mut reference_state = TrainingState::default();
    {
        let mut options = FitOptions::new(&mut reference_state);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut schedule);
        fit_with_options(
            &mut reference,
            &mut optimizer,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }

    let mut interrupted = model(7)?;
    let mut interrupted_optimizer = Adam::adamw(interrupted.parameters(), 0.02, 0.01)?;
    let mut interrupted_schedule = LrScheduler::step_lr(&interrupted_optimizer, 1, 0.8)?;
    let mut progress = TrainingState::default();
    let path = TestPath::new();
    let mut callback = SaveThenStop {
        path: path.0.clone(),
        step: 3,
    };
    {
        let mut options = FitOptions::new(&mut progress);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut interrupted_schedule);
        options.callback = Some(&mut callback);
        fit_with_options(
            &mut interrupted,
            &mut interrupted_optimizer,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(progress.global_step, 3);
    assert_eq!(progress.epoch, 1);
    assert_eq!(progress.batch_cursor, 2);

    let mut resumed = model(999)?;
    let mut resumed_optimizer = Adam::new(resumed.parameters(), 0.9)?;
    let metadata =
        load_training_checkpoint_with_metadata(&path.0, &resumed, &mut resumed_optimizer)?;
    assert_eq!(metadata.extra["experiment"], b"dropout-mid-epoch");
    assert!(metadata.model_training);
    let mut resumed_schedule = LrScheduler::step_lr(&resumed_optimizer, 1, 0.8)?;
    resumed_schedule.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut resumed_state = metadata.training;
    {
        let mut options = FitOptions::new(&mut resumed_state);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut resumed_schedule);
        fit_with_options(
            &mut resumed,
            &mut resumed_optimizer,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(resumed_state, reference_state);
    assert_eq!(resumed_optimizer.state_dict(), optimizer.state_dict());
    assert_eq!(resumed_schedule.state_dict(), schedule.state_dict());
    for (first, second) in reference.parameters().iter().zip(resumed.parameters()) {
        assert_eq!(first.data(), second.data());
    }
    assert_eq!(reference.rng_states(), resumed.rng_states());
    Ok(())
}

#[test]
fn metadata_preserves_loader_rng_cached_normal_and_arbitrary_binary_state() -> Result<()> {
    let source = model(8)?;
    let optimizer = Adam::new(source.parameters(), 0.01)?;
    let data = dataset()?;
    let mut loader = data.batches(3, true, 77)?;
    loader.next().unwrap()?;
    let mut rng = Rng::new(u64::MAX);
    rng.normal();
    let metadata = TrainingMetadata {
        training: TrainingState {
            epoch: 3,
            global_step: u64::MAX - 5,
            batch_cursor: 1,
            best_validation_loss: Some(0.4),
            epochs_without_improvement: 2,
        },
        data_rng: Some(rng.snapshot()),
        loader: Some(loader.state_dict()),
        extra: BTreeMap::from([("bytes".into(), (0..=255).collect())]),
        ..TrainingMetadata::default()
    };
    let path = TestPath::new();
    save_training_checkpoint_with_metadata(&path.0, &source, &optimizer, &metadata)?;
    let destination = model(9)?;
    let mut restored_optimizer = Adam::new(destination.parameters(), 0.02)?;
    let loaded =
        load_training_checkpoint_with_metadata(&path.0, &destination, &mut restored_optimizer)?;
    assert_eq!(loaded.training, metadata.training);
    assert_eq!(loaded.data_rng, metadata.data_rng);
    assert_eq!(loaded.loader, metadata.loader);
    assert_eq!(loaded.extra, metadata.extra);
    let mut restored_rng = Rng::new(0);
    restored_rng.restore(loaded.data_rng.as_ref().unwrap())?;
    assert_eq!(rng.normal().to_bits(), restored_rng.normal().to_bits());
    let mut resumed = data.batches(1, false, 0)?;
    resumed.load_state_dict(loaded.loader.as_ref().unwrap())?;
    assert_eq!(
        loader
            .map(|b| b.map(|b| b.indices))
            .collect::<Result<Vec<_>>>()?,
        resumed
            .map(|b| b.map(|b| b.indices))
            .collect::<Result<Vec<_>>>()?
    );
    Ok(())
}

#[test]
fn invalid_module_rng_is_rejected_before_any_model_or_optimizer_mutation() -> Result<()> {
    let source = model(3)?;
    let optimizer = Adam::new(source.parameters(), 0.01)?;
    let path = TestPath::new();
    save_training_checkpoint(&path.0, &source, &optimizer)?;
    let mut records = load_named_tensors(&path.0)?;
    let state = records
        .iter_mut()
        .find(|(name, _)| name.starts_with("rng/"))
        .unwrap();
    state.1 = Tensor::from_i64(vec![1, 1, f64::NAN.to_bits() as i64], vec![3])?;
    save_named_tensors(&path.0, &records)?;
    let destination = model(9)?;
    let values: Vec<_> = destination.parameters().iter().map(Tensor::data).collect();
    let mut target_optimizer = Adam::new(destination.parameters(), 0.2)?;
    let before = target_optimizer.state_dict();
    let rng = destination.rng_states();
    assert!(load_training_checkpoint(&path.0, &destination, &mut target_optimizer).is_err());
    assert_eq!(before, target_optimizer.state_dict());
    assert_eq!(rng, destination.rng_states());
    assert_eq!(
        values,
        destination
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>()
    );
    Ok(())
}
