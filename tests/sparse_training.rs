use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    data::TensorDataset,
    loss,
    nn::Module,
    optim::{Adam, Optimizer, OptimizerKind, ParameterGroup},
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
    sparse::{SparseAdam, SparseAdamConfig, SparseEmbedding},
    train::*,
};

static ID: AtomicU64 = AtomicU64::new(0);
#[derive(Debug)]
struct Path(PathBuf);
impl Path {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-sparse-fit-{}-{}.nfg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Path {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn embedding(seed: u64, dtype: DType) -> Result<SparseEmbedding> {
    SparseEmbedding::new_with_dtype(8, 2, dtype, &mut Rng::new(seed))?.padding_idx(0)
}
fn dataset(dtype: DType) -> Result<TensorDataset> {
    let ids = [1i64, 2, 1, 3, 2, 3, 1, 2, 3];
    let targets = ids
        .iter()
        .flat_map(|&i| [i as f64 * 0.1, -(i as f64) * 0.2])
        .collect();
    TensorDataset::new(
        Tensor::from_i64(ids.to_vec(), vec![ids.len()])?,
        Tensor::new_with_dtype(targets, vec![ids.len(), 2], dtype)?,
    )
}
fn values(model: &impl Module) -> Vec<Vec<f64>> {
    model.parameters().iter().map(Tensor::data).collect()
}

#[test]
fn common_protocol_preserves_manual_numeric_updates_and_sparse_storage() -> Result<()> {
    let manual = embedding(21, DType::F64)?;
    let generic = embedding(21, DType::F64)?;
    let mut a = SparseAdam::new(&manual, 0.03)?;
    let mut b = SparseAdam::new(&generic, 0.03)?;
    for indices in [
        &[1usize, 2, 1][..],
        &[][..],
        &[0, 0][..],
        &[2, 3][..],
        &[1, 3, 3][..],
    ] {
        a.zero_grad();
        Optimizer::zero_grad(&mut b);
        manual.lookup(indices)?.square()?.sum()?.backward()?;
        generic.lookup(indices)?.square()?.sum()?.backward()?;
        a.step()?;
        Optimizer::step(&mut b)?;
        assert_eq!(values(&manual), values(&generic));
        assert_eq!(a.state_dict(), b.state_dict());
    }
    assert_eq!(b.allocated_rows(), 3);
    let state = Optimizer::state_dict(&b);
    assert_eq!(state.kind, OptimizerKind::SparseAdam);
    assert!(state.first_moments[7].is_empty());
    assert!(state.second_moments[7].is_empty());
    assert!(generic.row(7)?.grad().is_none());
    let before = state.clone();
    assert!(
        Optimizer::add_param_group(
            &mut b,
            ParameterGroup::new(vec![Tensor::parameter(vec![1.], vec![1])?], 0.1, 0.0)?
        )
        .is_err()
    );
    assert_eq!(Optimizer::state_dict(&b), before);
    let path = Path::new();
    checkpoint::save_optimizer(&path.0, &b)?;
    let table = embedding(88, DType::F64)?;
    let mut restored = SparseAdam::new(&table, 0.9)?;
    checkpoint::load_optimizer(&path.0, &mut restored)?;
    assert_eq!(restored.state_dict(), b.state_dict());
    Ok(())
}

#[test]
fn sparse_optimizer_trains_through_generic_fit_and_clips_only_defined_rows() -> Result<()> {
    let mut model = embedding(33, DType::F64)?;
    let data = dataset(DType::F64)?;
    let untouched = model.row(7)?.data();
    let mut optimizer = SparseAdam::new(&model, 0.05)?;
    fit_with_options(
        &mut model,
        &mut optimizer,
        &data,
        None,
        &mut loss::mse,
        &TrainConfig {
            epochs: 80,
            batch_size: 3,
            gradient_clip: Some(0.4),
            restore_best: false,
            ..Default::default()
        },
        &mut FitOptions::new(&mut TrainingState::default()),
    )?;
    let metrics = evaluate_with_loss(&mut model, &data, 3, &mut loss::mse)?;
    assert!(metrics.loss < 1e-4, "{}", metrics.loss);
    assert_eq!(optimizer.allocated_rows(), 3);
    assert_eq!(model.row(7)?.data(), untouched);
    assert!(model.row(7)?.grad().is_none());
    optimizer.zero_grad();
    model.lookup(&[1, 1, 2])?.sum()?.backward()?;
    let norm = Optimizer::clip_grad_norm(&mut optimizer, 1.0)?;
    assert!((norm - 10f64.sqrt()).abs() < 1e-12);
    let gradient = model.sparse_grad()?.unwrap().values().data();
    assert!((gradient.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);
    Optimizer::clip_grad_value(&mut optimizer, 0.1)?;
    assert!(
        model
            .sparse_grad()?
            .unwrap()
            .values()
            .data()
            .iter()
            .all(|v| v.abs() <= 0.1)
    );
    assert!(model.row(7)?.grad().is_none());
    Ok(())
}

#[derive(Debug)]
struct Stop {
    path: PathBuf,
}
impl TrainingCallback for Stop {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(event.kind, TrainingEventKind::OptimizerStep) && event.state.global_step == 4 {
            assert!(event.best_snapshot.is_some());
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
fn sparse_joint_checkpoint_scheduler_and_historical_best_resume_exactly() -> Result<()> {
    let data = dataset(DType::F32)?;
    let config = TrainConfig {
        epochs: 4,
        batch_size: 2,
        seed: 93,
        min_delta: 1e9,
        restore_best: true,
        ..Default::default()
    };
    let mut reference = embedding(7, DType::F32)?;
    let mut optimizer = SparseAdam::new(&reference, 0.03)?;
    let mut schedule = LrScheduler::step_lr(&optimizer, 1, 0.7)?;
    let mut state = TrainingState::default();
    {
        let mut options = FitOptions::new(&mut state);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut schedule);
        fit_with_options(
            &mut reference,
            &mut optimizer,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(state.epoch, 1);
    assert_eq!(optimizer.allocated_rows(), 3);
    let mut interrupted = embedding(7, DType::F32)?;
    let mut partial = SparseAdam::new(&interrupted, 0.03)?;
    let mut partial_schedule = LrScheduler::step_lr(&partial, 1, 0.7)?;
    let mut progress = TrainingState::default();
    let path = Path::new();
    let mut stop = Stop {
        path: path.0.clone(),
    };
    {
        let mut options = FitOptions::new(&mut progress);
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut partial_schedule);
        options.callback = Some(&mut stop);
        fit_with_options(
            &mut interrupted,
            &mut partial,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(progress.global_step, 4);
    let mut resumed = embedding(999, DType::F32)?;
    let mut resumed_optimizer = SparseAdam::new(&resumed, 0.9)?;
    let metadata = checkpoint::load_training_checkpoint_with_metadata(
        &path.0,
        &resumed,
        &mut resumed_optimizer,
    )?;
    let mut resumed_schedule = LrScheduler::step_lr(&resumed_optimizer, 1, 0.7)?;
    resumed_schedule.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut resumed_state = metadata.training;
    {
        let mut options = FitOptions::new(&mut resumed_state);
        options.best_snapshot = metadata.best_snapshot;
        options.gradient_accumulation_steps = 2;
        options.scheduler = Some(&mut resumed_schedule);
        fit_with_options(
            &mut resumed,
            &mut resumed_optimizer,
            &data,
            Some(&data),
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(resumed_state, state);
    assert_eq!(values(&resumed), values(&reference));
    assert_eq!(resumed_optimizer.state_dict(), optimizer.state_dict());
    assert_eq!(
        Optimizer::state_dict(&resumed_optimizer),
        Optimizer::state_dict(&optimizer)
    );
    assert_eq!(resumed_schedule.state_dict(), schedule.state_dict());
    Ok(())
}

#[test]
fn malformed_sparse_states_and_wrong_dense_optimizer_are_transactional() -> Result<()> {
    let model = embedding(8, DType::F64)?;
    let mut optimizer = SparseAdam::new(&model, 0.03)?;
    model.lookup(&[1, 2])?.square()?.sum()?.backward()?;
    optimizer.step()?;
    let original = Optimizer::state_dict(&optimizer);
    let old_weights = values(&model);
    for case in 0..7 {
        let mut bad = original.clone();
        match case {
            0 => bad.kind = OptimizerKind::Adam,
            1 => bad.param_groups[0].weight_decay = 0.1,
            2 => bad.first_moments[1].clear(),
            3 => bad.second_moments[1][0] = -1.,
            4 => bad.parameter_steps[7] = 1,
            5 => bad.config[4] = 0.,
            _ => bad.parameter_shapes[3] = vec![9],
        };
        assert!(Optimizer::load_state_dict(&mut optimizer, &bad).is_err());
        assert_eq!(Optimizer::state_dict(&optimizer), original);
        assert_eq!(values(&model), old_weights);
    }
    let path = Path::new();
    checkpoint::save_training_checkpoint(&path.0, &model, &optimizer)?;
    let target = embedding(77, DType::F64)?;
    let mut wrong = Adam::new(target.parameters(), 0.1)?;
    let before = wrong.state_dict();
    let weights = values(&target);
    assert!(checkpoint::load_training_checkpoint(&path.0, &target, &mut wrong).is_err());
    assert_eq!(wrong.state_dict(), before);
    assert_eq!(values(&target), weights);
    Ok(())
}

#[test]
fn common_maximize_forces_ascent_without_double_inverting_configured_ascent() -> Result<()> {
    for maximize in [false, true] {
        let manual = embedding(77, DType::F64)?;
        let generic = embedding(77, DType::F64)?;
        let mut expected = SparseAdam::with_config(
            &manual,
            SparseAdamConfig {
                learning_rate: 0.02,
                maximize: true,
                ..Default::default()
            },
        )?;
        let mut optimizer = SparseAdam::with_config(
            &generic,
            SparseAdamConfig {
                learning_rate: 0.02,
                maximize,
                ..Default::default()
            },
        )?;
        manual.lookup(&[1, 2, 1])?.square()?.sum()?.backward()?;
        generic.lookup(&[1, 2, 1])?.square()?.sum()?.backward()?;
        expected.step()?;
        Optimizer::step_maximize(&mut optimizer)?;
        assert_eq!(values(&manual), values(&generic));
        assert_eq!(optimizer.state_dict().config.maximize, maximize);
    }
    Ok(())
}
