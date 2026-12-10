use std::{
    cell::Cell,
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    Error, Result, Tensor, checkpoint,
    data::TensorDataset,
    nn::{Linear, Module, ParameterDict},
    optim::{Optimizer, Sgd},
    random::Rng,
    safetensors,
    train::{self, AveragingStrategy, FitOptions, ModelAverager, TrainConfig, TrainingState},
};
#[derive(Debug)]
struct Gate {
    inner: Linear,
    ready: Cell<bool>,
    training: bool,
}
impl Module for Gate {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.inner.forward(input)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.inner.parameters()
    }
    fn validate_initialized(&self) -> Result<()> {
        if self.ready.get() {
            Ok(())
        } else {
            Err(Error::InvalidArgument("model is not ready".into()))
        }
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-ready-{}-{}.bin",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn checked_optimizer_binding_keeps_frozen_state_and_shared_identity() -> Result<()> {
    let p = Tensor::parameter(vec![1.0, 2.0], vec![2])?;
    let frozen = Tensor::new(vec![7.0], vec![1])?;
    let model = ParameterDict::from_parameters([
        ("left", p.clone()),
        ("alias", p.clone()),
        ("frozen", frozen.clone()),
    ])?;
    let parameters = model.trainable_parameters()?;
    assert_eq!(parameters.len(), 1);
    assert_eq!(parameters[0].id(), p.id());
    assert_eq!(model.try_state_dict()?.len(), 3);
    let mut optimizer = Sgd::new(parameters, 0.1)?;
    p.square()?.sum()?.backward()?;
    optimizer.step()?;
    assert_eq!(p.data(), vec![0.8, 1.6]);
    assert_eq!(frozen.data(), vec![7.0]);
    assert!(!frozen.requires_grad());
    Ok(())
}

#[test]
fn readiness_errors_preserve_modes_optimizer_progress_and_existing_snapshot() -> Result<()> {
    let mut model = Gate {
        inner: Linear::new(1, 1, true, &mut Rng::new(7))?,
        ready: Cell::new(false),
        training: false,
    };
    let mut optimizer = Sgd::new(model.parameters(), 0.1)?;
    let original_optimizer = optimizer.state_dict();
    let original_parameters = model
        .parameters()
        .iter()
        .map(Tensor::data)
        .collect::<Vec<_>>();
    let data = TensorDataset::new(
        Tensor::new(vec![1.0, 2.0], vec![2, 1])?,
        Tensor::new(vec![2.0, 4.0], vec![2, 1])?,
    )?;
    let config = TrainConfig {
        epochs: 1,
        ..Default::default()
    };
    let mut progress = TrainingState::default();
    let mut options = FitOptions::new(&mut progress);
    assert!(model.trainable_parameters().is_err());
    assert!(model.try_state_dict().is_err());
    assert!(model.load_state_dict(&BTreeMap::new()).is_err());
    assert!(
        train::fit(
            &mut model,
            &mut optimizer,
            &data,
            None,
            train::Task::Regression,
            &config
        )
        .is_err()
    );
    assert!(
        train::fit_with_options(
            &mut model,
            &mut optimizer,
            &data,
            None,
            &mut xiyiml::loss::mse,
            &config,
            &mut options
        )
        .is_err()
    );
    assert_eq!(*options.state, TrainingState::default());
    assert!(!model.is_training());
    let path = Temp::new();
    fs::write(&path.0, b"original snapshot")?;
    assert!(checkpoint::save_model(&path.0, &model).is_err());
    assert!(checkpoint::save_training_checkpoint(&path.0, &model, &optimizer).is_err());
    assert!(safetensors::save_model(&path.0, &model, BTreeMap::new()).is_err());
    assert_eq!(fs::read(&path.0)?, b"original snapshot");
    let mut averager = ModelAverager::new(AveragingStrategy::Stochastic, false)?;
    assert!(averager.update(&model).is_err());
    assert_eq!(averager.num_averaged(), 0);
    assert_eq!(optimizer.state_dict(), original_optimizer);
    assert_eq!(
        model
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>(),
        original_parameters
    );
    model.ready.set(true);
    assert!(model.trainable_parameters().is_ok());
    Ok(())
}

#[test]
fn checked_in_place_binding_rejects_graph_values() -> Result<()> {
    #[derive(Debug)]
    struct GraphParameter(Tensor);
    impl Module for GraphParameter {
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            x.mul(&self.0)
        }
        fn parameters(&self) -> Vec<Tensor> {
            vec![self.0.clone()]
        }
    }
    let original = Tensor::parameter(vec![0.5], vec![])?;
    let model = GraphParameter(original.square()?);
    assert!(model.trainable_parameters().is_err());
    // Such graph parameters are supported by the explicitly functional updater.
    let (updated, _) = xiyiml::optim::functional::sgd(
        &model.0,
        Some(&model.0.ones_like()?),
        &Default::default(),
        &Default::default(),
    )?;
    assert!(
        updated.gradients(&[original], None, false)?[0]
            .item()?
            .is_finite()
    );
    Ok(())
}
