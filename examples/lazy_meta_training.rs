//! Safe lazy model construction, configured convolutions and differentiable updates.
use xiyiml::{
    DType, Result, Tensor, amp, checkpoint,
    data::TensorDataset,
    loss,
    nn::{
        ConfiguredConv2d, ConfiguredConvOptions, ConvPadding, ConvPaddingMode, Flatten,
        LazyBatchNorm2d, LazyConv2d, LazyConvConfig, LazyLinear, Module, RecurrentConfig, Relu,
        Rnn, RnnNonlinearity, RnnOptions, Sequential,
    },
    no_grad,
    optim::{Adam, Optimizer, functional as opt},
    random::Rng,
    train::{self, FitOptions, TrainConfig, TrainerAmp, TrainingState},
};

fn network(seed: u64) -> Result<Sequential> {
    let mut config = LazyConvConfig::new(4, [3, 3]);
    config.padding = [1, 1];
    Ok(Sequential::new()
        .add(LazyConv2d::new(config, seed)?)
        .add(LazyBatchNorm2d::new(1e-5)?)
        .add(Relu)
        .add(ConfiguredConv2d::new(
            4,
            4,
            [2, 2],
            ConfiguredConvOptions {
                padding: ConvPadding::Same,
                padding_mode: ConvPaddingMode::Reflect,
                ..Default::default()
            },
            true,
            &mut Rng::new(seed + 1),
        )?)
        .add(Relu)
        .add(Flatten::new(1))
        .add(LazyLinear::new(2, true, seed + 2)?))
}
fn dataset() -> Result<TensorDataset> {
    let x = (0..24 * 25)
        .map(|index| {
            let sample = index / 25;
            let pixel = index % 25;
            let active = if sample % 2 == 0 {
                pixel / 5 == 2
            } else {
                pixel % 5 == 2
            };
            f64::from(active) + 0.02 * (index as f64).sin()
        })
        .collect();
    TensorDataset::new(
        Tensor::new_with_dtype(x, vec![24, 1, 5, 5], DType::F32)?,
        Tensor::from_i64((0..24).map(|i| i % 2).collect(), vec![24])?,
    )
}
fn update(
    model: &mut Sequential,
    optimizer: &mut Adam,
    x: &Tensor,
    targets: &Tensor,
) -> Result<()> {
    model.train();
    optimizer.zero_grad();
    let labels = targets
        .data_i64()?
        .into_iter()
        .map(|v| v as usize)
        .collect::<Vec<_>>();
    amp::autocast(Default::default(), || {
        loss::cross_entropy(&model.forward(x)?, &labels)
    })?
    .backward()?;
    optimizer.step()
}
fn lazy_cnn() -> Result<()> {
    let data = dataset()?;
    let dummy = data.inputs().narrow(0, 0, 2)?;
    let mut model = network(17)?;
    model.to_dtype(DType::F32)?;
    assert!(model.trainable_parameters().is_err());
    model.eval();
    no_grad(|| model.forward(&dummy))?;
    model.validate_initialized()?;
    assert!(model.parameters().iter().all(|p| p.dtype() == DType::F32));
    assert_eq!(
        model.try_state_dict()?["1.num_batches_tracked"].data_i64()?,
        vec![0]
    );
    let mut optimizer = Adam::new(model.trainable_parameters()?, 0.02)?;
    let mut progress = TrainingState::default();
    let config = TrainConfig {
        epochs: 20,
        batch_size: 6,
        gradient_clip: Some(2.0),
        restore_best: false,
        ..Default::default()
    };
    {
        let mut options = FitOptions::new(&mut progress);
        options.amp = Some(TrainerAmp::bf16());
        let objective = &mut |x: &Tensor, y: &Tensor| {
            loss::cross_entropy(
                x,
                &y.data_i64()?
                    .into_iter()
                    .map(|i| i as usize)
                    .collect::<Vec<_>>(),
            )
        };
        train::fit_with_options(
            &mut model,
            &mut optimizer,
            &data,
            None,
            objective,
            &config,
            &mut options,
        )?;
    }
    let metrics = train::evaluate(&mut model, &data, train::Task::Classification, 6)?;
    assert!(metrics.accuracy.unwrap() > 0.95);
    let mut metadata = checkpoint::TrainingMetadata {
        training: progress.clone(),
        model_training: false,
        ..Default::default()
    };
    metadata.extra.insert(
        train::TRAINER_AMP_KEY.into(),
        TrainerAmp::bf16().state_dict()?.to_bytes()?,
    );
    let path = "artifacts/lazy-meta-model.safetensors";
    checkpoint::save_training_checkpoint_with_metadata(path, &model, &optimizer, &metadata)?;
    let mut restored = network(99)?;
    restored.to_dtype(DType::F32)?;
    restored.eval();
    no_grad(|| restored.forward(&dummy))?;
    let mut restored_optimizer = Adam::new(restored.trainable_parameters()?, 0.02)?;
    let metadata = checkpoint::load_training_checkpoint_with_metadata(
        path,
        &restored,
        &mut restored_optimizer,
    )?;
    TrainerAmp::bf16().load_metadata(&metadata)?;
    assert_eq!(metadata.training, progress);
    assert_eq!(
        no_grad(|| restored.forward(data.inputs()))?.data(),
        no_grad(|| model.forward(data.inputs()))?.data()
    );
    let x = data.inputs().narrow(0, 0, 6)?;
    let y = data.targets().narrow(0, 0, 6)?;
    update(&mut model, &mut optimizer, &x, &y)?;
    update(&mut restored, &mut restored_optimizer, &x, &y)?;
    assert_eq!(optimizer.state_dict(), restored_optimizer.state_dict());
    for ((_, a), (_, b)) in model
        .try_state_dict()?
        .into_iter()
        .zip(restored.try_state_dict()?)
    {
        assert_eq!(a.data(), b.data());
    }
    println!(
        "Lazy/configured CNN: loss {:.8}, accuracy {:.1}%; {} updates; next checkpoint update exact",
        metrics.loss,
        metrics.accuracy.unwrap() * 100.0,
        progress.global_step
    );
    Ok(())
}
fn prediction(x: &Tensor, weights: &Tensor) -> Result<Tensor> {
    x.mul(&weights.narrow(0, 0, 1)?.reshape(&[])?)?
        .add(&weights.narrow(0, 1, 1)?.reshape(&[])?)
}
fn inner(initial: &Tensor, log_lr: &Tensor, decay: &Tensor) -> Result<Tensor> {
    let x = Tensor::new(vec![-1.0, -0.5, 0.0, 0.5, 1.0], vec![5])?;
    let y = x.scale(2.0)?.add_scalar(0.3)?;
    let options = opt::SgdOptions {
        learning_rate: opt::HyperParameter::Tensor(log_lr.exp()?),
        weight_decay: opt::HyperParameter::Tensor(decay.clone()),
        momentum: Some(opt::SgdMomentum {
            momentum: 0.5.into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut weights = initial.clone();
    let mut state = opt::SgdState::default();
    for _ in 0..4 {
        let value = loss::mse(&prediction(&x, &weights)?, &y)?;
        let gradient = value
            .gradients(std::slice::from_ref(&weights), None, true)?
            .remove(0);
        (weights, state) = opt::sgd(&weights, Some(&gradient), &state, &options)?;
    }
    let validation = Tensor::new(vec![-0.75, 0.25, 0.8], vec![3])?;
    loss::mse(
        &prediction(&validation, &weights)?,
        &validation.scale(2.0)?.add_scalar(0.3)?,
    )
}
fn meta_updates() -> Result<()> {
    let initial = Tensor::parameter(vec![0.2, -0.1], vec![2])?;
    let log_lr = Tensor::parameter(vec![-2.0], vec![])?;
    let decay = Tensor::parameter(vec![0.03], vec![])?;
    let outer = inner(&initial, &log_lr, &decay)?;
    let gradients = outer.gradients(
        &[initial.clone(), log_lr.clone(), decay.clone()],
        None,
        true,
    )?;
    let epsilon = 1e-5;
    let plus = inner(&initial, &Tensor::scalar(-2.0 + epsilon), &decay)?.item()?;
    let minus = inner(&initial, &Tensor::scalar(-2.0 - epsilon), &decay)?.item()?;
    assert!((gradients[1].item()? - (plus - minus) / (2.0 * epsilon)).abs() < 1e-7);
    assert!(
        outer
            .hvp(&initial, &initial.ones_like()?, false)?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    assert_eq!(initial.data(), vec![0.2, -0.1]);
    let mut parameters = initial.clone();
    let mut state = opt::AdamState::new(&parameters, true)?;
    let options = opt::AdamOptions {
        learning_rate: 0.1.into(),
        amsgrad: true,
        ..opt::AdamOptions::adamw()
    };
    for _ in 0..3 {
        let value = parameters.square()?.sum()?;
        let gradient = value
            .gradients(std::slice::from_ref(&parameters), None, true)?
            .remove(0);
        (parameters, state) = opt::adamw(&parameters, Some(&gradient), &state, &options)?;
    }
    let (same, same_state) = opt::adamw(&parameters, None, &state, &options)?;
    assert_eq!(same.id(), parameters.id());
    assert_eq!(same_state.step, 3);
    assert!(
        parameters
            .square()?
            .sum()?
            .hvp(&initial, &initial.ones_like()?, false)?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    println!(
        "Four-step SGD: validation {:.8}, d(log_lr) {:.8}, d(decay) {:.8}; finite difference/HVP verified",
        outer.item()?,
        gradients[1].item()?,
        gradients[2].item()?
    );
    println!("Three-step AMSGrad AdamW preserves the graph; None gradient preserves state");
    Ok(())
}
fn unbatched_rnn() -> Result<()> {
    let mut config = RecurrentConfig::new(2, 3);
    config.num_layers = 2;
    config.bidirectional = true;
    let rnn = Rnn::with_options(
        config,
        RnnOptions {
            nonlinearity: RnnNonlinearity::Relu,
            bias: false,
        },
        &mut Rng::new(19),
    )?;
    let x = Tensor::parameter(vec![0.1, 0.4, -0.2, 0.3, 0.5, -0.1, 0.7, 0.2], vec![4, 2])?;
    let (output, state) = rnn.forward_with_state(&x, None)?;
    assert_eq!(output.shape(), vec![4, 6]);
    assert_eq!(state.shape(), vec![4, 3]);
    assert!(
        output
            .square()?
            .sum()?
            .hvp(&x, &x.ones_like()?, false)?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    println!(
        "Unbatched bias-free ReLU RNN: output {:?}, state {:?}, HVP verified",
        output.shape(),
        state.shape()
    );
    Ok(())
}
fn main() -> Result<()> {
    std::fs::create_dir_all("artifacts")?;
    lazy_cnn()?;
    meta_updates()?;
    unbatched_rnn()
}
