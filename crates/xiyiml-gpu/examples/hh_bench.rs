//! HH forward + spike-seeded BPTT, with FP32 inputs resident on each device.
//! Run with --release --example hh_bench -- [steps lanes samples solver substeps].
use std::{
    env,
    hint::black_box,
    time::{Duration, Instant},
};
use xiyiml::{
    DType, Error, Result, Tensor, cpu,
    snn::{HhConfig, Neuron, Solver, Surrogate},
};
use xiyiml_gpu::{Gpu, GpuStatefulNeuron};

fn median_ms<T>(samples: usize, mut run: impl FnMut() -> Result<T>) -> Result<f64> {
    let mut times = Vec::new();
    for _ in 0..samples {
        let start = Instant::now();
        drop(black_box(run()?));
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_unstable_by(f64::total_cmp);
    Ok((times[(samples - 1) / 2] + times[samples / 2]) / 2.)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let usage = || {
        Error::InvalidArgument(
            "hh_bench [steps lanes samples euler|midpoint|rk4 substeps] (positive integers)".into(),
        )
    };
    let number = |i: usize, default| match args.get(i) {
        Some(s) => s.parse::<usize>().ok().filter(|&v| v > 0).ok_or_else(usage),
        None => Ok(default),
    };
    let (steps, lanes, samples) = (number(0, 128)?, number(1, 1024)?, number(2, 5)?);
    let solver = match args.get(3).map(String::as_str).unwrap_or("rk4") {
        "euler" => Solver::Euler,
        "midpoint" => Solver::Midpoint,
        "rk4" => Solver::Rk4,
        _ => return Err(usage()),
    };
    let substeps = number(4, 1)?;
    let count = steps.checked_mul(lanes).ok_or_else(usage)?;
    if args.len() > 5 || count > u32::MAX as usize / 4 / substeps {
        return Err(usage());
    }

    let cell = Neuron::hodgkin_huxley(HhConfig::default())?
        .with_solver(solver, substeps)?
        .with_surrogate(Surrogate::ATan { alpha: 0.05 })?;
    let tensor = |v| Tensor::new_with_dtype(v, vec![steps, lanes], DType::F32);
    let x = tensor(
        (0..count)
            .map(|i| 10. + (i % lanes % 8) as f64 / 32.)
            .collect(),
    )?;
    x.set_requires_grad(true)?;
    let seed = tensor((0..count).map(|i| (i % 17) as f64 / 8. - 1.).collect())?;
    let dy = seed.data();
    let gpu = Gpu::new()?;
    let device_cell = GpuStatefulNeuron::from_cpu(&gpu, &cell)?;
    let (gx, gseed) = (gpu.upload(&x)?, gpu.upload(&seed)?);
    let cpu_pass = || {
        x.zero_grad();
        let spikes = cell.multi_step_with_state(&x, None)?.0;
        spikes.backward_with_grad(&dy)?;
        Ok(spikes)
    };
    let gpu_pass = || {
        let result = device_cell.spikes_vjp(&gx, None, &gseed, None)?;
        gpu.synchronize()?;
        Ok(result)
    };

    // Warm both paths and compare before timing. CPU uses F64 internal arithmetic.
    let expected: Tensor = cpu_pass()?;
    let actual = gpu_pass()?;
    if actual.spikes.to_cpu()?.data() != expected.data() {
        return Err(Error::InvalidArgument(
            "CPU/GPU spike timing differs".into(),
        ));
    }
    let dx = x
        .grad()
        .ok_or_else(|| Error::Autograd("missing current gradient".into()))?;
    let mut max_error = 0_f64;
    for (a, b) in actual.grad_input.to_cpu()?.data().iter().zip(dx) {
        let error = (a - b).abs();
        if !error.is_finite() || error > 2e-4 * (1. + b.abs()) {
            return Err(Error::Autograd(format!("current VJP differs: {a} vs {b}")));
        }
        max_error = max_error.max(error);
    }
    drop((actual, expected));
    let cpu_ms = median_ms(samples, cpu_pass)?;
    // A long CPU run can return a laptop GPU to its idle clock.
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(100) {
        drop(gpu_pass()?);
    }
    let gpu_ms = median_ms(samples, gpu_pass)?;
    println!(
        "gpu={:?} cpu_threads={} steps={steps} lanes={lanes} samples={samples} solver={solver:?} \
         substeps={substeps} cpu_ms={cpu_ms:.4} gpu_ms={gpu_ms:.4} max_dx_error={max_error:.3e}",
        gpu.name(),
        cpu::num_threads()
    );
    Ok(())
}
