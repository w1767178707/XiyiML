//! Fit shared Na/K/leak conductances to a synthetic voltage recording.
//! Run with --release --example fit_hh -- gpu (or cpu).
use std::time::Instant;
use xiyiml::{
    DType, Error, Result, Tensor, loss,
    nn::Module,
    optim::{Adam, AdamConfig, Optimizer},
    snn::{HhConfig, HhReadout, Neuron, SpikingLayer, TrainableHh},
};
use xiyiml_gpu::{Accelerate, Gpu, Target};

fn main() -> Result<()> {
    let device = std::env::args().nth(1).unwrap_or_else(|| "gpu".into());
    let (batch, steps) = (128, 96);
    let currents = Tensor::from_f32_values(
        (0..batch * steps)
            .map(|i| 3. + (i / steps % 20) as f32 * 0.5)
            .collect(),
        vec![batch, steps],
    )?;
    let cell = Neuron::hodgkin_huxley(HhConfig::default())?;
    // Use the same CPU-generated target on both devices. Replace this tensor
    // with your measured post-frame mV samples to fit your own recordings.
    let reference = Tensor::from_f32_values(vec![0.025, -0.015, 0.04], vec![3])?;
    let (_, [voltage, ..]) =
        cell.hh_trace_with_log_gains(&currents.transpose(0, 1)?, None, &reference)?;
    let target = voltage.transpose(0, 1)?;
    let layer = SpikingLayer::sequence(TrainableHh::new(cell, HhReadout::Voltage, DType::F32)?);
    let config = AdamConfig {
        learning_rate: 0.003,
        ..Default::default()
    };
    let updates = 80;
    let mse = || loss::mse(&layer.forward(&currents)?, &target)?.item();
    let initial = mse()?;
    // Use the first update to warm up the solver and optimizer on both devices.
    let elapsed = match device.as_str() {
        "gpu" => {
            let gpu = Gpu::new()?;
            let (x, y) = (gpu.upload(&currents)?, gpu.upload(&target)?);
            let mut model = layer.accelerate(&gpu)?;
            let mut opt = model.adam(config)?;
            opt.step(&x, Target::Mse(&y))?;
            gpu.synchronize()?;
            let timer = Instant::now();
            // Forward, BPTT, reductions and Adam stay on the device.
            opt.step_many(&x, Target::Mse(&y), updates - 1)?;
            gpu.synchronize()?;
            let elapsed = timer.elapsed();
            opt.model().sync_to_cpu()?;
            elapsed
        }
        "cpu" => {
            let mut opt = Adam::with_config(layer.trainable_parameters()?, config)?;
            let mut update = || -> Result<()> {
                opt.zero_grad();
                loss::mse(&layer.forward(&currents)?, &target)?.backward()?;
                opt.step()
            };
            update()?;
            let timer = Instant::now();
            for _ in 1..updates {
                update()?;
            }
            timer.elapsed()
        }
        _ => return Err(Error::InvalidArgument("choose cpu or gpu".into())),
    };
    let final_loss = mse()?;
    println!("device={device} updates={updates} voltage_mse={initial:.6} -> {final_loss:.6}");
    println!(
        "ms_per_update={:.4}",
        elapsed.as_secs_f64() * 1000. / (updates - 1) as f64
    );
    println!("log_gains={:?}", layer.cell().log_gains().data());
    if !final_loss.is_finite() || final_loss >= initial {
        return Err(Error::Autograd(
            "HH fit failed to reduce the voltage loss".into(),
        ));
    }
    Ok(())
}
