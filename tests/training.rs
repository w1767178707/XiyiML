use xiyiml::{
    Result, Tensor,
    data::TensorDataset,
    loss,
    nn::{Linear, Module, Sequential, Tanh},
    optim::{Adam, AdamConfig, Optimizer, Sgd, SgdConfig},
    random::Rng,
    train::{self, StepLr, Task, TrainConfig},
};

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} != {b}");
}
fn gradient_check(
    values: Vec<f64>,
    shape: Vec<usize>,
    f: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<()> {
    let x = Tensor::parameter(values.clone(), shape.clone())?;
    f(&x)?.backward()?;
    let gradient = x.grad().unwrap();
    for i in 0..values.len() {
        let mut plus = values.clone();
        let mut minus = values.clone();
        plus[i] += 1e-5;
        minus[i] -= 1e-5;
        let numeric = (f(&Tensor::new(plus, shape.clone())?)?.data()[0]
            - f(&Tensor::new(minus, shape.clone())?)?.data()[0])
            / 2e-5;
        close(gradient[i], numeric, 2e-7);
    }
    Ok(())
}

#[test]
fn losses_match_finite_differences() -> Result<()> {
    let target = Tensor::new(vec![0.1, 0.9, 0.2, 0.7], vec![2, 2])?;
    gradient_check(vec![0.2, -0.4, 1.2, 0.4], vec![2, 2], |x| {
        loss::mse(x, &target)
    })?;
    gradient_check(vec![0.2, -0.4, 1.2, 0.4], vec![2, 2], |x| {
        loss::mae(x, &target)
    })?;
    gradient_check(vec![0.2, -0.4, 1.2, 0.4], vec![2, 2], |x| {
        loss::binary_cross_entropy_with_logits(x, &target)
    })?;
    gradient_check(vec![0.2, -0.4, 1.2, 0.4, 0.3, -0.1], vec![2, 3], |x| {
        loss::cross_entropy(x, &[1, 2])
    })
}

#[test]
fn extreme_logits_are_stable() -> Result<()> {
    let logits = Tensor::parameter(vec![1000.0, -1000.0, -1000.0, 1000.0], vec![2, 2])?;
    let loss = loss::cross_entropy(&logits, &[0, 1])?;
    close(loss.data()[0], 0.0, 1e-15);
    loss.backward()?;
    assert!(logits.grad().unwrap().iter().all(|g| g.is_finite()));
    let binary = Tensor::parameter(vec![1000.0, -1000.0], vec![2])?;
    let target = Tensor::new(vec![0.0, 1.0], vec![2])?;
    let loss = loss::binary_cross_entropy_with_logits(&binary, &target)?;
    close(loss.data()[0], 1000.0, 1e-12);
    loss.backward()?;
    assert_eq!(binary.grad().unwrap(), vec![0.5, -0.5]);
    Ok(())
}

#[test]
fn invalid_targets_and_accidental_broadcasting_are_rejected() -> Result<()> {
    let x = Tensor::ones(&[2, 2])?;
    assert!(loss::mse(&x, &Tensor::ones(&[2])?).is_err());
    assert!(loss::cross_entropy(&x, &[0]).is_err());
    assert!(loss::cross_entropy(&x, &[0, 2]).is_err());
    assert!(
        loss::binary_cross_entropy_with_logits(
            &x,
            &Tensor::new(vec![0.0, 1.1, 0.5, 1.0], vec![2, 2])?
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn sgd_deduplicates_parameters_and_uses_momentum() -> Result<()> {
    let p = Tensor::parameter(vec![1.0], vec![1])?;
    let mut optimizer = Sgd::with_config(
        vec![p.clone(), p.clone()],
        SgdConfig {
            learning_rate: 0.1,
            momentum: 0.9,
            ..SgdConfig::default()
        },
    )?;
    assert_eq!(optimizer.parameters().len(), 1);
    p.set_grad(vec![2.0])?;
    optimizer.step()?;
    close(p.data()[0], 0.8, 1e-14);
    p.set_grad(vec![3.0])?;
    optimizer.step()?;
    close(p.data()[0], 0.32, 1e-14);
    optimizer.zero_grad();
    assert!(p.grad().is_none());
    Ok(())
}

#[test]
fn nesterov_matches_reference_equations() -> Result<()> {
    let p = Tensor::parameter(vec![1.0], vec![1])?;
    let mut optimizer = Sgd::with_config(
        vec![p.clone()],
        SgdConfig {
            learning_rate: 0.1,
            momentum: 0.9,
            nesterov: true,
            ..SgdConfig::default()
        },
    )?;
    p.set_grad(vec![2.0])?;
    optimizer.step()?;
    close(p.data()[0], 0.62, 1e-14);
    p.set_grad(vec![3.0])?;
    optimizer.step()?;
    close(p.data()[0], -0.112, 1e-14);
    Ok(())
}

#[test]
fn adamw_decay_and_skipped_gradients() -> Result<()> {
    let p = Tensor::parameter(vec![2.0], vec![1])?;
    let q = Tensor::parameter(vec![3.0], vec![1])?;
    let mut optimizer = Adam::adamw(vec![p.clone(), q.clone()], 0.1, 0.2)?;
    p.set_grad(vec![1.0])?;
    optimizer.step()?;
    close(p.data()[0], 1.86, 2e-9);
    close(q.data()[0], 3.0, 1e-15);
    assert_eq!(optimizer.state_dict().parameter_steps, vec![1, 0]);
    p.zero_grad();
    q.set_grad(vec![1.0])?;
    optimizer.step()?;
    close(q.data()[0], 2.84, 2e-9);
    assert_eq!(optimizer.state_dict().parameter_steps, vec![1, 1]);
    Ok(())
}

#[test]
fn optimizer_errors_are_transactional() -> Result<()> {
    let p = Tensor::parameter(vec![1.0], vec![1])?;
    let q = Tensor::parameter(vec![2.0], vec![1])?;
    let mut optimizer = Adam::new(vec![p.clone(), q.clone()], 0.01)?;
    let before = optimizer.state_dict();
    p.set_grad(vec![1.0])?;
    q.set_grad(vec![f64::NAN])?;
    assert!(optimizer.step().is_err());
    assert_eq!(p.data(), vec![1.0]);
    assert_eq!(q.data(), vec![2.0]);
    assert_eq!(optimizer.state_dict(), before);
    q.set_grad(vec![f64::MAX])?;
    assert!(optimizer.step().is_err());
    assert_eq!(p.data(), vec![1.0]);
    assert_eq!(optimizer.state_dict(), before);
    Ok(())
}

#[test]
fn global_clipping_uses_all_parameters() -> Result<()> {
    let p = Tensor::parameter(vec![1.0, 2.0], vec![2])?;
    let q = Tensor::parameter(vec![3.0], vec![1])?;
    let mut optimizer = Sgd::new(vec![p.clone(), q.clone()], 0.1)?;
    p.set_grad(vec![3.0, 0.0])?;
    q.set_grad(vec![4.0])?;
    close(optimizer.clip_grad_norm(2.5)?, 5.0, 1e-14);
    assert_eq!(p.grad().unwrap(), vec![1.5, 0.0]);
    assert_eq!(q.grad().unwrap(), vec![2.0]);
    assert!(optimizer.clip_grad_norm(f64::NAN).is_err());
    Ok(())
}

#[test]
fn optimizer_state_restores_exact_continuation() -> Result<()> {
    let p = Tensor::parameter(vec![1.0, -1.0], vec![2])?;
    let mut first = Adam::new(vec![p.clone()], 0.03)?;
    for gradient in [vec![0.4, -0.7], vec![0.2, -0.6]] {
        p.set_grad(gradient)?;
        first.step()?;
    }
    let state = first.state_dict();
    let q = Tensor::parameter(p.data(), vec![2])?;
    let mut resumed = Adam::new(vec![q.clone()], 0.01)?;
    resumed.load_state_dict(&state)?;
    p.set_grad(vec![0.7, 0.1])?;
    q.set_grad(vec![0.7, 0.1])?;
    first.step()?;
    resumed.step()?;
    assert_eq!(p.data(), q.data());
    assert_eq!(first.state_dict(), resumed.state_dict());
    let mut invalid = state.clone();
    invalid.second_moments[0][0] = -1.0;
    let before = resumed.state_dict();
    assert!(resumed.load_state_dict(&invalid).is_err());
    assert_eq!(before, resumed.state_dict());
    Ok(())
}

#[test]
fn invalid_optimizer_configs_and_nonleaf_parameters_fail() -> Result<()> {
    let p = Tensor::parameter(vec![1.0], vec![1])?;
    assert!(Sgd::new(vec![p.clone()], -0.1).is_err());
    assert!(
        Sgd::with_config(
            vec![p.clone()],
            SgdConfig {
                nesterov: true,
                ..SgdConfig::default()
            }
        )
        .is_err()
    );
    assert!(
        Adam::with_config(
            vec![p.clone()],
            AdamConfig {
                beta2: 1.0,
                ..AdamConfig::default()
            }
        )
        .is_err()
    );
    assert!(Adam::new(vec![p.scale(2.0)?], 0.01).is_err());
    assert!(Adam::new(vec![], 0.01).is_err());
    Ok(())
}

#[test]
fn loader_is_lazy_deterministic_and_includes_partial_batch() -> Result<()> {
    let dataset = TensorDataset::new(
        Tensor::new((0..7).map(f64::from).collect(), vec![7, 1])?,
        Tensor::new((0..7).map(|x| f64::from(x * 2)).collect(), vec![7])?,
    )?;
    let first: Vec<_> = dataset.batches(3, true, 17)?.collect::<Result<_>>()?;
    let second: Vec<_> = dataset.batches(3, true, 17)?.collect::<Result<_>>()?;
    assert_eq!(first.len(), 3);
    assert_eq!(first[2].indices.len(), 1);
    assert_eq!(
        first
            .iter()
            .flat_map(|b| b.indices.clone())
            .collect::<Vec<_>>(),
        second
            .iter()
            .flat_map(|b| b.indices.clone())
            .collect::<Vec<_>>()
    );
    let mut all: Vec<_> = first.iter().flat_map(|b| b.indices.clone()).collect();
    all.sort_unstable();
    assert_eq!(all, (0..7).collect::<Vec<_>>());
    for batch in first {
        for (x, y) in batch.inputs.data().iter().zip(batch.targets.data()) {
            close(2.0 * x, y, 0.0);
        }
    }
    let (train, validation) = dataset.split(0.3, 17)?;
    assert_eq!(train.len() + validation.len(), 7);
    assert!(dataset.batches(0, false, 0).is_err());
    Ok(())
}

#[test]
fn fit_learns_regression_and_predict_disables_gradients() -> Result<()> {
    let mut model = Sequential::new().add(Linear::new(1, 1, true, &mut Rng::new(3))?);
    let x: Vec<f64> = (0..30).map(|i| (f64::from(i) - 15.0) / 15.0).collect();
    let y = x.iter().map(|x| 2.0 * x + 0.5).collect();
    let dataset = TensorDataset::new(Tensor::new(x, vec![30, 1])?, Tensor::new(y, vec![30, 1])?)?;
    let mut optimizer = Adam::new(model.parameters(), 0.05)?;
    let history = train::fit(
        &mut model,
        &mut optimizer,
        &dataset,
        None,
        Task::Regression,
        &TrainConfig {
            epochs: 100,
            batch_size: 7,
            ..TrainConfig::default()
        },
    )?;
    assert_eq!(history.epochs.len(), 100);
    let result = train::evaluate(&mut model, &dataset, Task::Regression, 8)?;
    assert!(result.loss < 1e-8, "{}", result.loss);
    assert_eq!(result.samples, 30);
    assert!(result.accuracy.is_none());
    let prediction = train::predict(&mut model, &Tensor::new(vec![0.75], vec![1, 1])?)?;
    assert!(!prediction.requires_grad());
    close(prediction.data()[0], 2.0, 1e-3);
    Ok(())
}

#[test]
fn fit_classification_uses_logits() -> Result<()> {
    let mut rng = Rng::new(12);
    let mut model = Sequential::new()
        .add(Linear::new(2, 8, true, &mut rng)?)
        .add(Tanh)
        .add(Linear::new(8, 2, true, &mut rng)?);
    let dataset = TensorDataset::new(
        Tensor::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], vec![4, 2])?,
        Tensor::new(vec![0.0, 1.0, 1.0, 0.0], vec![4])?,
    )?;
    let mut optimizer = Adam::new(model.parameters(), 0.05)?;
    train::fit(
        &mut model,
        &mut optimizer,
        &dataset,
        None,
        Task::Classification,
        &TrainConfig {
            epochs: 250,
            batch_size: 4,
            gradient_clip: Some(5.0),
            ..TrainConfig::default()
        },
    )?;
    let metrics = train::evaluate(&mut model, &dataset, Task::Classification, 3)?;
    close(metrics.accuracy.unwrap(), 1.0, 0.0);
    assert!(metrics.loss < 0.01, "{}", metrics.loss);
    Ok(())
}

#[test]
fn early_stopping_restores_optimizer_and_scheduler() -> Result<()> {
    let mut model = Sequential::new().add(Linear::new(1, 1, true, &mut Rng::new(3))?);
    let dataset = TensorDataset::new(Tensor::ones(&[4, 1])?, Tensor::zeros(&[4, 1])?)?;
    let mut optimizer = Sgd::new(model.parameters(), 0.01)?;
    let config = TrainConfig {
        epochs: 20,
        batch_size: 4,
        min_delta: 1e6,
        early_stopping_patience: Some(2),
        scheduler: Some(StepLr {
            step_size: 1,
            gamma: 0.5,
        }),
        ..TrainConfig::default()
    };
    let history = train::fit(
        &mut model,
        &mut optimizer,
        &dataset,
        Some(&dataset),
        Task::Regression,
        &config,
    )?;
    assert_eq!(history.epochs.len(), 3);
    assert_eq!(history.best_epoch, Some(1));
    assert!(history.stopped_early);
    assert_eq!(optimizer.state_dict().step, 1);
    close(optimizer.learning_rate(), 0.005, 1e-15);
    assert!(!model.is_training());
    Ok(())
}

#[test]
fn fit_rejects_an_optimizer_for_another_model() -> Result<()> {
    let mut model = Linear::new(1, 1, true, &mut Rng::new(1))?;
    let other = Linear::new(1, 1, true, &mut Rng::new(1))?;
    let mut optimizer = Adam::new(other.parameters(), 0.01)?;
    let dataset = TensorDataset::new(Tensor::ones(&[2, 1])?, Tensor::zeros(&[2, 1])?)?;
    assert!(
        train::fit(
            &mut model,
            &mut optimizer,
            &dataset,
            None,
            Task::Regression,
            &TrainConfig::default()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn large_finite_batch_losses_produce_a_finite_dataset_mean() -> Result<()> {
    let mut identity = Sequential::new();
    let dataset = TensorDataset::new(
        Tensor::new(vec![7e153; 4], vec![4, 1])?,
        Tensor::zeros(&[4, 1])?,
    )?;
    for batch_size in [1, 3, 4] {
        let metrics = train::evaluate(&mut identity, &dataset, Task::Regression, batch_size)?;
        assert!(metrics.loss.is_finite());
        close(metrics.loss / 4.9e307, 1.0, 2e-15);
        assert_eq!(metrics.samples, 4);
    }
    Ok(())
}

#[test]
fn adam_rejects_nonzero_moments_for_parameters_never_updated() -> Result<()> {
    let p = Tensor::parameter(vec![1.0], vec![1])?;
    let q = Tensor::parameter(vec![2.0], vec![1])?;
    let mut optimizer = Adam::new(vec![p.clone(), q], 0.01)?;
    p.set_grad(vec![0.5])?;
    optimizer.step()?;
    let before = optimizer.state_dict();
    assert_eq!(before.parameter_steps, vec![1, 0]);
    for first_moment in [true, false] {
        let mut invalid = before.clone();
        if first_moment {
            invalid.first_moments[1][0] = 0.5;
        } else {
            invalid.second_moments[1][0] = 0.5;
        }
        assert!(optimizer.load_state_dict(&invalid).is_err());
        assert_eq!(optimizer.state_dict(), before);
    }
    optimizer.load_state_dict(&before)?;
    Ok(())
}

#[test]
fn fit_trains_bias_while_preserving_frozen_weight() -> Result<()> {
    let mut model = Linear::new(1, 1, true, &mut Rng::new(1))?;
    model.weight.assign(&[2.0])?;
    model.weight.set_requires_grad(false)?;
    let original_weight = model.weight.data();
    let parameters = model
        .parameters()
        .into_iter()
        .filter(Tensor::requires_grad)
        .collect();
    let mut optimizer = Sgd::new(parameters, 0.1)?;
    let dataset = TensorDataset::new(
        Tensor::new(vec![-1.0, 0.0, 1.0, 2.0], vec![4, 1])?,
        Tensor::new(vec![1.0, 3.0, 5.0, 7.0], vec![4, 1])?,
    )?;
    train::fit(
        &mut model,
        &mut optimizer,
        &dataset,
        None,
        Task::Regression,
        &TrainConfig {
            epochs: 80,
            batch_size: 4,
            ..TrainConfig::default()
        },
    )?;
    assert_eq!(model.weight.data(), original_weight);
    assert!(model.weight.grad().is_none());
    close(model.bias.as_ref().unwrap().data()[0], 3.0, 1e-6);
    assert_eq!(model.named_parameters().len(), 2);
    assert_eq!(optimizer.parameters().len(), 1);
    Ok(())
}
