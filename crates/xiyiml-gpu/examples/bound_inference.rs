//! Run with `cargo run --manifest-path crates/xiyiml-gpu/Cargo.toml --release --example bound_inference`.
use std::time::Instant;
use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, Silu, StepMode},
    no_grad,
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Gpu, TransferStats};

const WARMUP: usize = 8;
const ROUNDS: usize = 41;
const PATHS: [&str; 4] = [
    "upload + forward",
    "resident + forward",
    "write_input + replay",
    "resident + replay",
];

fn inputs(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 31 + 19) % 83) as f32 / 16. - 1.25)
            .collect(),
        shape.to_vec(),
    )
}

fn compare(gpu: &Gpu, name: &str, graph: &ForwardGraph<'_>, x: &Tensor) -> Result<()> {
    graph.to_dtype(DType::F32)?;
    let expected = no_grad(|| graph.forward(x))?;
    let model = gpu.accelerate_graph(graph)?;
    let gx = gpu.upload(x)?;
    let mut resident = model.bind_inference(&gx)?;
    let mut stream = model.bind_host(x)?;
    let mut uploaded = None;
    let mut regular = None;
    let mut times = [[0.; ROUNDS]; 4];
    let mut traffic = [TransferStats::default(); 4];
    gpu.synchronize()?;

    // Rotate execution order. Every sample includes one completion wait.
    for round in 0..WARMUP + ROUNDS {
        for offset in 0..PATHS.len() {
            let path = (round + offset) % PATHS.len();
            let before = gpu.transfer_stats();
            let start = Instant::now();
            match path {
                0 => uploaded = Some(model.forward(&gpu.upload(x)?)?),
                1 => regular = Some(model.forward(&gx)?),
                2 => {
                    stream.write_input(x)?;
                    stream.replay()?;
                }
                _ => resident.replay()?,
            }
            gpu.synchronize()?;
            let elapsed = start.elapsed().as_secs_f64() * 1e6;
            if round >= WARMUP {
                times[path][round - WARMUP] = elapsed;
                let step = gpu.transfer_stats().since(before);
                let total = &mut traffic[path];
                total.uploaded_bytes += step.uploaded_bytes;
                total.downloaded_bytes += step.downloaded_bytes;
                total.submissions += step.submissions;
                total.waits += step.waits;
            }
        }
    }

    // Only the latest result is needed. Ownership transfer and validation are outside timing.
    let host_output = stream.into_output()?;
    let device_output = resident.into_output()?;
    let outputs = gpu.download(&[
        uploaded.as_ref().unwrap(),
        regular.as_ref().unwrap(),
        &host_output,
        &device_output,
    ])?;
    let bits = outputs[0].data_f32_bits()?;
    for output in &outputs {
        assert_eq!(output.shape(), expected.shape());
        assert!(
            output.data_f32_bits()? == bits,
            "GPU paths disagree for {name}"
        );
    }
    let mut max_error = 0_f64;
    for (a, b) in outputs[0].data().into_iter().zip(expected.data()) {
        let error = (a - b).abs();
        assert!(
            error <= 5e-5 * (1. + b.abs()),
            "{name} got {a}, CPU expected {b}"
        );
        max_error = max_error.max(error);
    }
    println!(
        "\n{name}  {:?} -> {:?}  max CPU error {max_error:.3e}",
        x.shape(),
        expected.shape()
    );
    println!(
        "{:<23} {:>11} {:>12} {:>12} {:>10} {:>8}",
        "path", "median us", "upload B", "download B", "submits", "waits"
    );
    let mut medians = [0.; 4];
    for (path, label) in PATHS.iter().enumerate() {
        times[path].sort_unstable_by(f64::total_cmp);
        medians[path] = times[path][ROUNDS / 2];
        let t = traffic[path];
        println!(
            "{label:<23} {:>11.2} {:>12} {:>12} {:>10} {:>8}",
            medians[path], t.uploaded_bytes, t.downloaded_bytes, t.submissions, t.waits
        );
    }
    println!(
        "forward / replay latency   host {:.2}x   resident {:.2}x",
        medians[0] / medians[2],
        medians[1] / medians[3]
    );
    Ok(())
}

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    println!(
        "{}  FP32  {WARMUP} warmups, {ROUNDS} timed runs per path",
        gpu.name()
    );
    println!("Transfer totals exclude setup, warmup, device-local copies and final validation.");
    println!("Forward returns independent outputs. Replay retains only the latest output.");
    let mut rng = Rng::new(2026);
    let projection = Linear::new(256, 256, true, &mut rng)?;
    let mut ann = ForwardGraph::new();
    let x = ann.input();
    let y = ann.apply(x, &projection)?;
    let y = ann.apply(y, &Silu)?;
    ann.add(x, y)?;
    compare(&gpu, "ANN residual", &ann, &inputs(&[256, 256])?)?;

    let mut cell = SpikingLayer::sequence(Neuron::lif(2., true, Default::default())?);
    cell.set_step_mode(StepMode::TimeMajor);
    let head = Linear::new(128, 64, true, &mut rng)?;
    let mut snn = ForwardGraph::new();
    let spikes = snn.apply(snn.input(), &cell)?;
    let rates = snn.mean_dim(spikes, 0, false)?;
    snn.apply(rates, &head)?;
    compare(&gpu, "SNN LIF readout", &snn, &inputs(&[24, 64, 128])?)
}
