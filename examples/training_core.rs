//! CPU training with explicit parameters, mixed precision, checkpoint resume and adaptive classes.
use std::path::PathBuf;
use xiyiml::{
    DType, Result, Tensor,
    amp::{AutocastConfig, GradScaler, GradScalerConfig},
    checkpoint,
    data::TensorDataset,
    loss,
    nn::{
        AdaptiveLogSoftmaxConfig, AdaptiveLogSoftmaxWithLoss, Module, ParameterDict,
        functional as f,
    },
    optim::{Adam, Optimizer},
    random::Rng,
    train::{
        self, FitOptions, TrainConfig, TrainerAmp, TrainingCallback, TrainingControl,
        TrainingEvent, TrainingEventKind, TrainingState,
    },
};

#[derive(Debug)]
struct Classifier {
    parameters: ParameterDict,
}
impl Classifier {
    fn new(seed: u64) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let parameter = |shape: &[usize], rng: &mut Rng| {
            Tensor::parameter(
                (0..shape.iter().product())
                    .map(|_| (rng.uniform() - 0.5) * 0.4)
                    .collect(),
                shape.to_vec(),
            )
        };
        let out = Self {
            parameters: ParameterDict::from_parameters([
                ("conv_weight", parameter(&[4, 1, 3], &mut rng)?),
                ("conv_bias", Tensor::parameter(vec![0.; 4], vec![4])?),
                ("weight", parameter(&[3, 4], &mut rng)?),
                ("bias", Tensor::parameter(vec![0.; 3], vec![3])?),
            ])?,
        };
        out.to_dtype(DType::F32)?;
        Ok(out)
    }
}
impl Module for Classifier {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let p = &self.parameters;
        let features = f::conv1d(
            x,
            p.get("conv_weight").unwrap(),
            p.get("conv_bias"),
            f::ConvOptions::default(),
        )?
        .tanh()?
        .mean_dim(2, false)?;
        f::linear(&features, p.get("weight").unwrap(), p.get("bias"))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.parameters.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.parameters.named_parameters()
    }
}
#[derive(Debug)]
struct Capture {
    path: PathBuf,
}
impl TrainingCallback for Capture {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(event.kind, TrainingEventKind::EpochEnd(_)) {
            checkpoint::save_training_checkpoint_with_metadata(
                &self.path,
                model,
                optimizer,
                &checkpoint::TrainingMetadata::try_from_event(event)?,
            )?;
        }
        Ok(TrainingControl::Continue)
    }
}
fn objective(prediction: &Tensor, targets: &Tensor) -> Result<Tensor> {
    loss::cross_entropy(
        prediction,
        &targets
            .data_i64()?
            .into_iter()
            .map(|v| v as usize)
            .collect::<Vec<_>>(),
    )
}
fn dataset() -> Result<TensorDataset> {
    let mut x = Vec::new();
    let mut labels = Vec::new();
    for row in 0..90 {
        let class = row % 3;
        labels.push(class as i64);
        for col in 0..12 {
            x.push((class as f64 - 1.) + 0.02 * ((row * 7 + col * 3) as f64).sin());
        }
    }
    TensorDataset::new(
        Tensor::new_with_dtype(x, vec![90, 1, 12], DType::F32)?,
        Tensor::from_i64(labels, vec![90])?,
    )
}
fn trainer_resume() -> Result<()> {
    let data = dataset()?;
    let mut model = Classifier::new(7)?;
    let mut optimizer = Adam::new(model.parameters(), 0.03)?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 128.,
        growth_interval: 16,
        ..Default::default()
    })?;
    let mut progress = TrainingState::default();
    let config = TrainConfig {
        epochs: 15,
        batch_size: 11,
        gradient_clip: Some(2.),
        restore_best: false,
        ..Default::default()
    };
    let path = PathBuf::from("artifacts/training-core-amp.safetensors");
    let mut capture = Capture { path: path.clone() };
    {
        let mut options = FitOptions::new(&mut progress);
        options.gradient_accumulation_steps = 3;
        options.amp = Some(TrainerAmp::new(
            AutocastConfig::default(),
            Some(&mut scaler),
        ));
        options.callback = Some(&mut capture);
        train::fit_with_options(
            &mut model,
            &mut optimizer,
            &data,
            None,
            &mut objective,
            &config,
            &mut options,
        )?;
    }
    let mut resumed = Classifier::new(99)?;
    let mut resumed_optimizer = Adam::new(resumed.parameters(), 0.03)?;
    let metadata = checkpoint::load_training_checkpoint_with_metadata(
        &path,
        &resumed,
        &mut resumed_optimizer,
    )?;
    let mut resumed_scaler = GradScaler::default();
    let mut resumed_amp = TrainerAmp::new(AutocastConfig::default(), Some(&mut resumed_scaler));
    resumed_amp.load_metadata(&metadata)?;
    let mut resumed_progress = metadata.training;
    let config = TrainConfig {
        epochs: 30,
        ..config
    };
    {
        let mut options = FitOptions::new(&mut progress);
        options.gradient_accumulation_steps = 3;
        options.amp = Some(TrainerAmp::new(
            AutocastConfig::default(),
            Some(&mut scaler),
        ));
        train::fit_with_options(
            &mut model,
            &mut optimizer,
            &data,
            None,
            &mut objective,
            &config,
            &mut options,
        )?;
    }
    {
        let mut options = FitOptions::new(&mut resumed_progress);
        options.gradient_accumulation_steps = 3;
        options.amp = Some(resumed_amp);
        train::fit_with_options(
            &mut resumed,
            &mut resumed_optimizer,
            &data,
            None,
            &mut objective,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(progress, resumed_progress);
    assert_eq!(optimizer.state_dict(), resumed_optimizer.state_dict());
    assert_eq!(scaler.state_dict()?, resumed_scaler.state_dict()?);
    for ((_, a), (_, b)) in model
        .named_parameters()
        .into_iter()
        .zip(resumed.named_parameters())
    {
        assert_eq!(a.data(), b.data());
    }
    let metrics = train::evaluate(&mut model, &data, train::Task::Classification, 17)?;
    assert!(metrics.accuracy.unwrap() > 0.98);
    println!(
        "BF16 Trainer: loss={:.6}, accuracy={:.1}%, {} updates; resume exact",
        metrics.loss,
        metrics.accuracy.unwrap() * 100.,
        progress.global_step
    );
    Ok(())
}
fn adaptive_classes() -> Result<()> {
    let model = AdaptiveLogSoftmaxWithLoss::with_config(
        AdaptiveLogSoftmaxConfig {
            in_features: 8,
            n_classes: 8,
            cutoffs: vec![3, 6],
            div_value: 2.,
            head_bias: true,
        },
        &mut Rng::new(11),
    )?;
    let input = Tensor::new(
        (0..64).map(|i| f64::from(i / 8 == i % 8)).collect(),
        vec![8, 8],
    )?;
    let target = Tensor::from_i64((0..8).collect(), vec![8])?;
    let mut optimizer = Adam::new(model.parameters(), 0.06)?;
    let initial = model.forward_with_target(&input, &target)?.loss.item()?;
    for _ in 0..150 {
        optimizer.zero_grad();
        model
            .forward_with_target(&input, &target)?
            .loss
            .backward()?;
        optimizer.step()?;
    }
    let value = model.forward_with_target(&input, &target)?;
    assert_eq!(model.predict(&input)?.data_i64()?, target.data_i64()?);
    for mass in model.log_prob(&input)?.exp()?.sum_dim(1, false)?.data() {
        assert!((mass - 1.).abs() < 1e-10);
    }
    let curvature = value
        .loss
        .hvp(&model.head.weight, &model.head.weight.ones_like()?, false)?;
    assert!(curvature.data().iter().all(|v| v.is_finite()));
    println!(
        "Adaptive classes: NLL {initial:.6} -> {:.6}; predict, normalization and HVP verified",
        value.loss.item()?
    );
    Ok(())
}
fn differentiable_inner_update() -> Result<()> {
    let input = Tensor::new(vec![0.2, -0.5, 0.8, 1.1], vec![1, 1, 4])?;
    let weight = Tensor::parameter(vec![0.3, -0.2], vec![1, 1, 2])?;
    let inner = f::conv1d(&input, &weight, None, f::ConvOptions::default())?
        .tanh()?
        .powf(2.)?
        .mean()?;
    let gradient = inner
        .gradients(std::slice::from_ref(&weight), None, true)?
        .remove(0);
    let updated = weight.sub(&gradient.scale(0.1)?)?;
    let outer = f::conv1d(&input, &updated, None, f::ConvOptions::default())?
        .powf(2.)?
        .mean()?;
    let meta = outer
        .gradients(std::slice::from_ref(&weight), None, false)?
        .remove(0);
    assert!(meta.data().iter().all(|v| v.is_finite()));
    println!("Explicit convolution meta-gradient: {:?}", meta.data());
    Ok(())
}
fn main() -> Result<()> {
    std::fs::create_dir_all("artifacts")?;
    trainer_resume()?;
    adaptive_classes()?;
    differentiable_inner_update()
}
