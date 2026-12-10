//! Train a differentiable Fourier filter with accumulated gradients and OneCycle.
use xiyiml::{
    Result, Tensor,
    data::TensorDataset,
    fft::{self, ComplexTensor, FftNorm},
    linalg, loss,
    nn::{Module, functional},
    optim::Adam,
    scheduler::{LrScheduler, OneCycleConfig, Scheduler},
    train::{
        FitOptions, SchedulerInterval, TrainConfig, TrainingState, evaluate_with_loss,
        fit_with_options,
    },
};

#[derive(Debug)]
struct FourierFilter {
    gain: Tensor,
    length: usize,
}
impl FourierFilter {
    fn new(length: usize) -> Result<Self> {
        Ok(Self {
            gain: Tensor::parameter(vec![1.0; length / 2 + 1], vec![length / 2 + 1])?,
            length,
        })
    }
}
impl Module for FourierFilter {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let spectrum = fft::rfft(input, None, -1, FftNorm::Ortho)?;
        let filtered = ComplexTensor::new(
            spectrum.real().mul(&self.gain)?,
            spectrum.imag().mul(&self.gain)?,
        )?;
        fft::irfft(&filtered, Some(self.length), -1, FftNorm::Ortho)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.gain.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("gain".into(), self.gain.clone())]
    }
}

fn main() -> Result<()> {
    let n = 17; // Prime length exercises the Bluestein path.
    let mut noisy = Vec::new();
    let mut clean = Vec::new();
    for sample in 0..16 {
        let phase = sample as f64 * 0.4;
        for time in 0..n {
            let t = std::f64::consts::TAU * time as f64 / n as f64;
            let signal = (t + phase).sin() + 0.5 * (2.0 * t - phase).cos();
            clean.push(signal);
            noisy.push(signal + 0.35 * (6.0 * t + phase * 3.0).sin());
        }
    }
    let data = TensorDataset::new(
        Tensor::new(noisy, vec![16, n])?,
        Tensor::new(clean, vec![16, n])?,
    )?;
    let mut model = FourierFilter::new(n)?;
    let mut optimizer = Adam::new(model.parameters(), 0.01)?;
    let config = TrainConfig {
        epochs: 50,
        batch_size: 4,
        restore_best: false,
        ..Default::default()
    };
    let total_steps = 100;
    let mut schedule = LrScheduler::one_cycle(&optimizer, 0.08, OneCycleConfig::new(total_steps))?;
    schedule.apply(&mut optimizer)?;
    let mut state = TrainingState::default();
    let mut options = FitOptions::new(&mut state);
    options.gradient_accumulation_steps = 2;
    options.scheduler = Some(&mut schedule);
    options.scheduler_interval = SchedulerInterval::OptimizerStep;
    fit_with_options(
        &mut model,
        &mut optimizer,
        &data,
        None,
        &mut loss::mse,
        &config,
        &mut options,
    )?;
    let metrics = evaluate_with_loss(&mut model, &data, 4, &mut loss::mse)?;
    assert_eq!(schedule.state_dict().steps, total_steps);
    assert!(metrics.loss < 1e-4, "spectral filter MSE={}", metrics.loss);
    println!(
        "Prime-length Fourier filter: {} updates, MSE={:.3e}, frequency-6 gain={:.4}",
        state.global_step,
        metrics.loss,
        model.gain.data()[6]
    );

    let design = Tensor::new(vec![1., 0., 1., 1., 1., 2., 1., 3.], vec![4, 2])?;
    let target = Tensor::new(vec![1., 3., 5., 7.], vec![4, 1])?;
    let fitted = linalg::lstsq(&design, &target, None)?;
    let coefficients = fitted.solution.data();
    assert!((coefficients[0] - 1.0).abs() < 1e-10 && (coefficients[1] - 2.0).abs() < 1e-10);
    println!(
        "SVD least squares: coefficients={coefficients:?}, rank={:?}",
        fitted.rank.data_i64()?
    );
    let similarity = functional::cosine_similarity(&design, &design, -1, 1e-8)?;
    assert!(similarity.data().iter().all(|v| (v - 1.0).abs() < 1e-12));
    let batched = design.unsqueeze(0)?;
    let gram = Tensor::einsum("...mi,...mj->...ij", &[batched.clone(), batched])?;
    assert_eq!(gram.shape(), [1, 2, 2]);
    println!("Broadcast einsum Gram matrix: {:?}", gram.data());
    Ok(())
}
