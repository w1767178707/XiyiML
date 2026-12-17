//! Compare two resident SGD schedules on the same batch-first PLIF classifier.
use std::time::Instant;
use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, StepMode},
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Gpu, Target, TransferStats};

const ROWS: usize = 256;
const BATCH: usize = 32;
const TIME: usize = 12;
const WIDTH: usize = 64;
const CLASSES: usize = 4;
const EPOCHS: usize = 8;
const LR: f32 = 0.025;

fn report(path: &str, ms: f64, traffic: TransferStats, history: &[f64], w: f64) {
    println!(
        "{path}  ms={ms:.6}  upload={}  download={}  submits={}  waits={}  loss={:.9}  w={w:.9}",
        traffic.uploaded_bytes,
        traffic.downloaded_bytes,
        traffic.submissions,
        traffic.waits,
        history[EPOCHS - 1],
    );
}

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("device {}", gpu.name());
    println!(
        "rows={ROWS} batch={BATCH} time={TIME} features={WIDTH} classes={CLASSES} warmup=1 epochs={EPOCHS} lr={LR}"
    );
    let mut rng = Rng::new(124);
    let labels: Vec<_> = (0..ROWS).map(|i| i % CLASSES).collect();
    let data = (0..ROWS * TIME * WIDTH)
        .map(|i| {
            let active = i % CLASSES == labels[i / (TIME * WIDTH)];
            rng.uniform() as f32 + if active { 1.25 } else { 0.25 }
        })
        .collect();
    let x = Tensor::from_f32_values(data, vec![ROWS, TIME, WIDTH])?;
    let mut cell = SpikingLayer::sequence(Neuron::parametric_lif(
        2.,
        true,
        Default::default(),
        DType::F32,
    )?);
    cell.set_step_mode(StepMode::BatchFirst);
    let head = Linear::new(WIDTH, CLASSES, true, &mut rng)?;
    let mut graph = ForwardGraph::new();
    let spikes = graph.apply_named(graph.input(), "plif", &cell)?;
    let rates = graph.mean_dim(spikes, 1, false)?;
    graph.apply_named(rates, "readout", &head)?;
    graph.to_dtype(DType::F32)?;
    let initial = cell.parameters()[0].item()?;
    let mut direct = gpu.accelerate_graph(&graph)?;
    let mut resident = gpu.accelerate_graph(&graph)?;
    let mut minibatches = Vec::new();
    for start in (0..ROWS).step_by(BATCH) {
        minibatches.push((
            gpu.upload(&x.narrow(0, start, BATCH)?)?,
            gpu.class_labels(&labels[start..start + BATCH])?,
        ));
    }
    let order: Vec<_> = (0..ROWS).collect();
    let batches = gpu.samples(&x, &labels)?.batches(&order, BATCH)?;
    for (features, target) in &minibatches {
        direct.step(features, Target::Resident(target), LR)?;
    }
    batches.train_epochs(&mut resident, 1, LR)?;
    gpu.synchronize()?;

    // Both timers include completion and one loss readback. No per-step waits.
    let before = gpu.transfer_stats();
    let start = Instant::now();
    let mut losses = Vec::with_capacity(EPOCHS * batches.steps());
    for _ in 0..EPOCHS {
        for (features, target) in &minibatches {
            losses.push(direct.step(features, Target::Resident(target), LR)?);
        }
    }
    let losses = gpu.download(&losses.iter().collect::<Vec<_>>())?;
    let mut means = Vec::new();
    for epoch in losses.chunks_exact(batches.steps()) {
        let mut sum = 0.;
        for loss in epoch {
            sum += loss.item()?;
        }
        means.push(sum / batches.steps() as f64);
    }
    let direct_ms = start.elapsed().as_secs_f64() * 1000.;
    let direct_stats = gpu.transfer_stats().since(before);

    let before = gpu.transfer_stats();
    let start = Instant::now();
    let history = batches
        .train_epochs(&mut resident, EPOCHS, LR)?
        .to_cpu()?
        .data();
    let resident_ms = start.elapsed().as_secs_f64() * 1000.;
    let resident_stats = gpu.transfer_stats().since(before);

    let mut outputs = Vec::new();
    for (name, model, ms, stats, epochs) in [
        ("step", &direct, direct_ms, direct_stats, &means),
        (
            "train_epochs",
            &resident,
            resident_ms,
            resident_stats,
            &history,
        ),
    ] {
        let logits = model.predict(&x)?;
        model.sync_to_cpu()?;
        let w = cell.parameters()[0].item()?;
        assert!(w.is_finite() && w != initial, "PLIF weight did not change");
        report(name, ms, stats, epochs, w);
        let mut result = epochs.clone();
        result.extend(logits.data());
        for parameter in graph.parameters() {
            result.extend(parameter.data());
        }
        outputs.push(result);
    }
    assert_eq!(outputs[0].len(), outputs[1].len());
    for (a, b) in outputs[0].iter().zip(&outputs[1]) {
        assert!(
            (a - b).abs() <= 3e-5 * (1. + a.abs()),
            "SGD mismatch {a} vs {b}"
        );
    }
    if let Some(path) = std::env::args_os().nth(1) {
        let bytes: Vec<_> = outputs
            .into_iter()
            .flatten()
            .flat_map(f64::to_le_bytes)
            .collect();
        std::fs::write(path, bytes).expect("write epoch losses, logits and parameters");
    }
    Ok(())
}
