//! Probabilistic regression, reparameterization, and learned matrix dynamics.
use xiyiml::{
    Result, Tensor, checkpoint,
    data::TensorDataset,
    distributions::{Distribution, Normal, kl_divergence},
    linalg, loss,
    nn::{Linear, Module},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    special,
    tensor::TensorIndex as I,
    train::{FitOptions, TrainConfig, TrainingState, fit_with_options},
};

fn prediction(raw: &Tensor) -> Result<Normal> {
    Normal::new(
        &raw.select(-1, 0)?,
        &raw.select(-1, 1)?.softplus(1., 20.)?.add_scalar(1e-4)?,
    )
}

fn main() -> Result<()> {
    let mut rng = Rng::new(801);
    let inputs: Vec<_> = (0..64).map(|i| i as f64 / 31.5 - 1.).collect();
    let targets: Vec<_> = inputs
        .iter()
        .map(|&x| 0.7 * x + 0.3 + 0.08 * rng.normal())
        .collect();
    let x = Tensor::new(inputs, vec![64, 1])?;
    let y = Tensor::new(targets, vec![64])?;
    let data = TensorDataset::new(x.clone(), y.clone())?;
    let mut model = Linear::new(1, 2, true, &mut rng)?;
    let mut optimizer = Adam::new(model.parameters(), 0.03)?;
    let config = TrainConfig {
        epochs: 120,
        batch_size: 16,
        restore_best: false,
        ..Default::default()
    };
    let mut state = TrainingState::default();
    fit_with_options(
        &mut model,
        &mut optimizer,
        &data,
        None,
        &mut |raw, target| prediction(raw)?.log_prob(target)?.neg()?.mean(),
        &config,
        &mut FitOptions::new(&mut state),
    )?;
    let raw = no_grad(|| model.forward(&x))?;
    let fitted = prediction(&raw)?;
    let mse = loss::mse(&fitted.mean()?, &y)?.item()?;
    let sigma = fitted.stddev()?.mean()?.item()?;
    assert!(mse < 0.02 && (0.03..0.2).contains(&sigma));
    println!(
        "Probabilistic regression: {} updates, MSE={mse:.3e}, mean sigma={sigma:.4}",
        state.global_step
    );

    let saved_rng = rng.snapshot();
    let draws = fitted.sample(&[8], &mut rng)?;
    rng.restore(&saved_rng)?;
    assert_eq!(draws.data(), fitted.sample(&[8], &mut rng)?.data());
    let selected = draws.index_with(&[
        I::All,
        I::Tensor(Tensor::from_i64(vec![0, 17, 63], vec![3])?),
    ])?;
    assert_eq!(selected.shape(), [8, 3]);
    assert!(!selected.requires_grad());
    println!(
        "Predictive samples: {:?}; selected {:?}",
        draws.shape(),
        selected.shape()
    );

    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_training_checkpoint(
        "artifacts/probabilistic-training.safetensors",
        &model,
        &optimizer,
    )?;
    let restored = Linear::new(1, 2, true, &mut Rng::new(2))?;
    let mut restored_optimizer = Adam::new(restored.parameters(), 0.03)?;
    checkpoint::load_training_checkpoint(
        "artifacts/probabilistic-training.safetensors",
        &restored,
        &mut restored_optimizer,
    )?;
    assert_eq!(no_grad(|| restored.forward(&x))?.data(), raw.data());
    assert_eq!(restored_optimizer.state_dict(), optimizer.state_dict());

    let loc = Tensor::parameter(vec![0.2, -0.3], vec![2])?;
    let scale = Tensor::parameter(vec![0.7, 1.1], vec![2])?;
    let posterior = Normal::new(&loc, &scale)?;
    let prior = Normal::new(&Tensor::zeros(&[2])?, &Tensor::ones(&[2])?)?;
    let variational = posterior
        .rsample(&[16], &mut rng)?
        .square()?
        .mean()?
        .add(&kl_divergence(&posterior, &prior)?.sum()?.scale(0.1)?)?;
    let hvp = variational.hvp(&loc, &Tensor::ones(&[2])?, false)?;
    assert!(hvp.data().iter().all(|v| v.is_finite()));
    println!(
        "Reparameterized Normal + analytic KL: finite HVP {:?}; log Phi(-40)={:.4}",
        hvp.data(),
        special::log_ndtr(&Tensor::scalar(-40.))?.item()?
    );

    let raw_rate = Tensor::parameter(vec![0., 0.], vec![2])?;
    let target = linalg::matrix_exp(&Tensor::new(vec![-0.4, -0.8], vec![2])?.diag(0)?)?;
    let mut dynamics_optimizer = Adam::new(vec![raw_rate.clone()], 0.08)?;
    for _ in 0..180 {
        dynamics_optimizer.zero_grad();
        let generator = raw_rate.softplus(1., 20.)?.neg()?.diag(0)?;
        loss::mse(&linalg::matrix_exp(&generator)?, &target)?.backward()?;
        dynamics_optimizer.step()?;
    }
    let rates = raw_rate.softplus(1., 20.)?;
    let transition = linalg::matrix_exp(&rates.neg()?.diag(0)?)?;
    let error = loss::mse(&transition, &target)?.item()?;
    assert!(error < 1e-7, "matrix exponential training error={error}");
    println!(
        "Learned continuous dynamics: rates={:?}, transition MSE={error:.3e}",
        rates.data()
    );
    Ok(())
}
