//! Parameter constraints, joint LR/beta1 scheduling, EMA, and trainable spectra.
use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{Linear, Module, parametrize::ParametrizedLinear},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    scheduler::{LrScheduler, OneCycleConfig},
    signal::{self, StftOptions},
    tensor::QuantileInterpolation,
    train::{AveragingStrategy, ModelAverager},
};

fn main() -> Result<()> {
    let mut rng = Rng::new(318);
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..32 {
        let a = rng.normal() * 0.5;
        let b = rng.normal() * 0.5;
        inputs.extend([a, b]);
        targets.push(0.7 * a - 0.4 * b + 0.1);
    }
    let x = Tensor::new(inputs, vec![32, 2])?;
    let y = Tensor::new(targets, vec![32, 1])?;
    let model = ParametrizedLinear::weight_norm(Linear::new(2, 1, true, &mut rng)?, Some(0))?;
    let mut optimizer = Adam::new(model.parameters(), 0.01)?;
    let mut schedule = LrScheduler::one_cycle_with_momentum(
        &optimizer,
        0.04,
        OneCycleConfig::new(200),
        0.8,
        0.95,
    )?;
    schedule.apply(&mut optimizer)?;
    let mut average = ModelAverager::new(AveragingStrategy::Exponential { decay: 0.9 }, false)?;
    for step in 0..200 {
        optimizer.zero_grad();
        loss::mse(&model.forward(&x)?, &y)?.backward()?;
        optimizer.step()?;
        schedule.advance(&mut optimizer, None)?;
        if step >= 100 {
            average.update(&model)?;
        }
    }
    let mut evaluation =
        ParametrizedLinear::weight_norm(Linear::new(2, 1, true, &mut Rng::new(8))?, Some(0))?;
    average.copy_to(&evaluation)?;
    evaluation.eval();
    let prediction = no_grad(|| evaluation.forward(&x))?;
    let mse = loss::mse(&prediction, &y)?.item()?;
    assert!(mse < 0.001, "EMA constrained fit MSE={mse}");
    let q90 = prediction
        .sub(&y)?
        .abs()?
        .quantile(0.9, None, false, QuantileInterpolation::Linear)?
        .item()?;
    println!(
        "WeightNorm + beta1 OneCycle: EMA MSE={mse:.3e}, |residual| q90={q90:.3e}, beta1={:?}",
        optimizer.group_momentums()
    );
    println!(
        "Feature covariance: {:?}",
        x.transpose(0, 1)?.cov(1, None, None)?.data()
    );
    std::fs::create_dir_all("artifacts")?;
    average.save("artifacts/ema-parameters.safetensors")?;
    let restored = ModelAverager::load("artifacts/ema-parameters.safetensors")?;
    assert_eq!(restored.num_averaged(), 100);
    restored.copy_to(&evaluation)?;
    assert_eq!(
        no_grad(|| evaluation.forward(&x))?.data(),
        prediction.data()
    );

    let waveform = Tensor::parameter(
        (0..96)
            .map(|i| ((i % 48) as f64 * 0.21).sin() + 0.2 * (i as f64 * 0.7).cos())
            .collect(),
        vec![2, 48],
    )?;
    let window = signal::hann_window(16, true, DType::F64)?;
    window.set_requires_grad(true)?;
    let mut options = StftOptions::new(16);
    options.hop_length = Some(4);
    let spectrum = signal::stft(&waveform, Some(&window), &options)?;
    let reconstruction = signal::istft(&spectrum, Some(&window), &options, Some(48))?;
    let max_error = waveform
        .data()
        .iter()
        .zip(reconstruction.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(max_error < 1e-10);
    let curvature =
        spectrum
            .abs_square()?
            .mean()?
            .hvp(&waveform, &Tensor::ones(&[2, 48])?, false)?;
    assert!(curvature.data().iter().all(|v| v.is_finite()));
    println!(
        "STFT/ISTFT: spectrum {:?}, max reconstruction error={max_error:.2e}, finite HVP.",
        spectrum.shape()
    );
    Ok(())
}
