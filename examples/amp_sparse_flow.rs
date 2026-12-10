//! CPU mixed precision, profiled density training, sparse propagation and flows.
use std::rc::Rc;
use xiyiml::{
    DType, Result, Tensor,
    amp::{self, AutocastConfig, GradScaler, GradScalerConfig, OptimizerKey, StepOutcome},
    checkpoint::{self, TrainingMetadata},
    distributions::{
        Categorical, Distribution, ExpTransform, MixtureSameFamily, Normal, TanhTransform,
        TransformedDistribution,
    },
    loss,
    nn::{Linear, Module},
    no_grad,
    optim::{Adam, Optimizer},
    profiler::{Profiler, ProfilerOptions, record_function},
    random::Rng,
    sparse::CooTensor,
};

fn positive_density(raw: &Tensor) -> Result<TransformedDistribution<Normal>> {
    // Transform arithmetic remains F32; the Linear computation is autocast BF16.
    let raw = raw.to_dtype(DType::F32)?;
    let loc = raw.select(-1, 0)?;
    let scale = raw.select(-1, 1)?.softplus(1., 20.)?.add_scalar(1e-3)?;
    TransformedDistribution::new(Normal::new(&loc, &scale)?, vec![Rc::new(ExpTransform)])
}
fn density_step(
    model: &Linear,
    opt: &mut Adam,
    scaler: &mut GradScaler,
    key: OptimizerKey,
    x: &Tensor,
    y: &Tensor,
) -> Result<()> {
    opt.zero_grad();
    let nll = amp::autocast(AutocastConfig::default(), || {
        positive_density(&model.forward(x)?)?
            .log_prob(y)?
            .neg()?
            .mean()
    })?;
    assert_eq!(nll.dtype(), DType::F32);
    scaler.scale(&nll)?.backward()?;
    scaler.unscale(opt, key)?;
    opt.clip_grad_norm(10.)?;
    assert_eq!(scaler.step(opt, key)?, StepOutcome::Applied);
    scaler.update()
}

fn profiled_amp_training() -> Result<()> {
    let mut rng = Rng::new(1010);
    let xvalues: Vec<_> = (0..64).map(|i| i as f64 / 31.5 - 1.).collect();
    let yvalues = xvalues
        .iter()
        .map(|x| (0.6 * x - 0.2 + 0.1 * rng.normal()).exp())
        .collect();
    let x = Tensor::new_with_dtype(xvalues, vec![64, 1], DType::F32)?;
    let y = Tensor::new_with_dtype(yvalues, vec![64], DType::F32)?;
    let model = Linear::new(1, 2, true, &mut rng)?;
    model.to_dtype(DType::F32)?;
    let mut opt = Adam::new(model.parameters(), 0.03)?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 128.,
        growth_interval: 50,
        ..Default::default()
    })?;
    let key = OptimizerKey::new();
    let mut profiler = Some(Profiler::start(ProfilerOptions {
        max_events: 20_000,
        ..Default::default()
    })?);
    let mut report = None;
    for step in 0..250 {
        {
            let _scope = record_function("AMP density training step");
            density_step(&model, &mut opt, &mut scaler, key, &x, &y)?;
        }
        if let Some(p) = &profiler {
            p.step()?;
        }
        if step == 9 {
            report = profiler.take().map(Profiler::finish);
        }
    }
    let raw = no_grad(|| amp::autocast(AutocastConfig::default(), || model.forward(&x)))?;
    let mse = loss::mse(&raw.select(-1, 0)?.to_dtype(DType::F32)?.exp()?, &y)?.item()?;
    assert!(mse < 0.04, "conditional positive-density fit MSE={mse}");
    assert!(model.parameters().iter().all(|p| p.dtype() == DType::F32));
    std::fs::create_dir_all("artifacts")?;
    let report = report.expect("ten profiling steps completed");
    assert_eq!(report.dropped_events, 0);
    assert!(
        report
            .key_averages(false)
            .iter()
            .any(|s| s.name == "tensor::matmul")
    );
    report.export_chrome_trace("artifacts/amp-cpu-trace.json")?;
    println!(
        "CPU BF16 autocast/F32 weights: MSE={mse:.3e}, loss scale={:.0}",
        scaler.get_scale()
    );
    println!(
        "10 profiled steps: {} events, logical tensor-storage peak={} bytes; artifacts/amp-cpu-trace.json",
        report.events.len(),
        report.memory.peak_live_bytes
    );

    let mut metadata = TrainingMetadata::default();
    metadata.training.global_step = 250;
    metadata
        .extra
        .insert("grad_scaler".into(), scaler.to_bytes()?);
    checkpoint::save_training_checkpoint_with_metadata(
        "artifacts/amp-density-training.safetensors",
        &model,
        &opt,
        &metadata,
    )?;
    let restored = Linear::new(1, 2, true, &mut Rng::new(7))?;
    restored.to_dtype(DType::F32)?;
    let mut restored_opt = Adam::new(restored.parameters(), 0.03)?;
    let loaded = checkpoint::load_training_checkpoint_with_metadata(
        "artifacts/amp-density-training.safetensors",
        &restored,
        &mut restored_opt,
    )?;
    assert_eq!(loaded.training.global_step, 250);
    let mut restored_scaler = GradScaler::from_bytes(&loaded.extra["grad_scaler"])?;
    density_step(&model, &mut opt, &mut scaler, key, &x, &y)?;
    density_step(
        &restored,
        &mut restored_opt,
        &mut restored_scaler,
        OptimizerKey::new(),
        &x,
        &y,
    )?;
    for (a, b) in model.parameters().iter().zip(restored.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(opt.state_dict(), restored_opt.state_dict());
    assert_eq!(scaler.state_dict()?, restored_scaler.state_dict()?);
    println!("Model/Adam/GradScaler restored and one further update agrees exactly.");
    Ok(())
}

fn sparse_propagation() -> Result<()> {
    let rows = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let columns = vec![0, 1, 1, 2, 2, 3, 3, 0];
    let features = Tensor::new(vec![1., 0., 0., 1., -1., 0., 0., -1.], vec![4, 2])?;
    let target = CooTensor::new(
        vec![rows.clone(), columns.clone()],
        Tensor::new(vec![0.3, 0.7, 0.3, 0.7, 0.3, 0.7, 0.3, 0.7], vec![8])?,
        vec![4, 4],
    )?
    .matmul(&features)?;
    let logits = Tensor::parameter(vec![0.; 8], vec![8])?;
    let adjacency = CooTensor::new(vec![rows, columns], logits.clone(), vec![4, 4])?;
    let mut opt = Adam::new(vec![logits.clone()], 0.08)?;
    for _ in 0..150 {
        opt.zero_grad();
        loss::mse(&adjacency.softmax(1)?.matmul(&features)?, &target)?.backward()?;
        opt.step()?;
    }
    let probabilities = adjacency.softmax(1)?;
    let prediction = probabilities.matmul(&features)?;
    let mse = loss::mse(&prediction, &target)?.item()?;
    assert!(mse < 1e-6, "sparse propagation MSE={mse}");
    let csc = probabilities.to_csc()?;
    assert_eq!(csc.matmul(&features)?.data(), prediction.data());
    let two_hop = probabilities.matmul_sparse(&probabilities)?;
    let direction = Tensor::new((0..8).map(|i| 0.1 + i as f64 * 0.07).collect(), vec![8])?;
    let h = prediction
        .square()?
        .sum()?
        .hvp(&logits, &direction, false)?;
    assert!(h.data().iter().all(|v| v.is_finite()));
    println!(
        "Trainable sparse softmax + propagation: MSE={mse:.3e}; two-hop support={}, finite HVP.",
        two_hop.nnz()
    );
    Ok(())
}

fn mixture_and_bounded_samples() -> Result<()> {
    let logits = Tensor::parameter(vec![0.2, -0.2], vec![2])?;
    let mixture = MixtureSameFamily::new(
        Categorical::from_logits(&logits)?,
        Normal::new(
            &Tensor::new(vec![-1., 1.], vec![2])?,
            &Tensor::new(vec![0.3, 0.2], vec![2])?,
        )?,
    )?;
    let samples = mixture.sample(&[64], &mut Rng::new(1011))?;
    let objective = mixture.log_prob(&samples)?.neg()?.mean()?;
    let gradients = objective.gradients(&[logits], None, false)?;
    assert!(gradients[0].data().iter().all(|v| v.is_finite()));
    let loc = Tensor::parameter(vec![20.], vec![])?;
    let bounded = TransformedDistribution::new(
        Normal::new(&loc, &Tensor::scalar(0.1))?,
        vec![Rc::new(TanhTransform)],
    )?;
    let (actions, log_density) = bounded.rsample_with_log_prob(&[8], &mut Rng::new(1012))?;
    assert!(actions.data().iter().all(|&v| v == 1.));
    assert!(log_density.data().iter().all(|v| v.is_finite()));
    assert!(
        log_density.sum()?.gradients(&[loc], None, false)?[0]
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    println!(
        "Mixture likelihood gradients and saturated Tanh forward-preimage densities stay finite."
    );
    Ok(())
}

fn main() -> Result<()> {
    profiled_amp_training()?;
    sparse_propagation()?;
    mixture_and_bounded_samples()
}
