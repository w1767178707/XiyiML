//! Minibatch fitting, validation, scheduling and a resumable training checkpoint.
use xiyiml::{
    Result, Tensor, checkpoint,
    data::TensorDataset,
    nn::{Linear, Module},
    optim::Adam,
    random::Rng,
    train::{StepLr, Task, TrainConfig, evaluate, fit},
};

fn main() -> Result<()> {
    let mut rng = Rng::new(55);
    let mut features = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..96 {
        let a = rng.normal();
        let b = rng.normal();
        features.extend([a, b]);
        targets.push(3.0 * a - 2.0 * b + 0.5);
    }
    let dataset = TensorDataset::new(
        Tensor::new(features, vec![96, 2])?,
        Tensor::new(targets, vec![96, 1])?,
    )?;
    let (training, validation) = dataset.split(0.25, 42)?;
    let mut model = Linear::new(2, 1, true, &mut rng)?;
    let mut optimizer = Adam::new(model.parameters(), 0.05)?;
    let config = TrainConfig {
        epochs: 180,
        batch_size: 16,
        gradient_clip: Some(5.0),
        scheduler: Some(StepLr {
            step_size: 60,
            gamma: 0.8,
        }),
        early_stopping_patience: Some(30),
        min_delta: 1e-10,
        ..Default::default()
    };
    let history = fit(
        &mut model,
        &mut optimizer,
        &training,
        Some(&validation),
        Task::Regression,
        &config,
    )?;
    let metrics = evaluate(&mut model, &validation, Task::Regression, 16)?;
    println!(
        "Trained {} epochs, best {:?}, validation MSE = {:.10}",
        history.epochs.len(),
        history.best_epoch,
        metrics.loss
    );
    assert!(metrics.loss < 1e-5);
    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_training_checkpoint(
        "artifacts/regression-training.safetensors",
        &model,
        &optimizer,
    )?;
    println!("Model and Adam state saved to artifacts/regression-training.safetensors");
    Ok(())
}
