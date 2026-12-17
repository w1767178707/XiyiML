//! Reuse the same GPU sample order for logits, top-1, accuracy and training.
use std::time::Instant;
use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, Silu},
    random::Rng,
};
use xiyiml_gpu::Gpu;

const ROWS: usize = 2053;
const BATCH: usize = 32;
const WIDTH: usize = 64;
const CLASSES: usize = 10;

fn measure<T>(gpu: &Gpu, name: &str, mut run: impl FnMut() -> Result<T>) -> Result<T> {
    run()?;
    let mut result = run()?;
    let mut times = Vec::new();
    let before = gpu.transfer_stats();
    for _ in 0..9 {
        let t = Instant::now();
        result = run()?;
        times.push(t.elapsed().as_secs_f64() * 1000.);
    }
    times.sort_by(f64::total_cmp);
    let delta = gpu.transfer_stats().since(before);
    println!(
        "{name} ms={:.6} upload={} download={} submits={} waits={}",
        times[4],
        delta.uploaded_bytes / 9,
        delta.downloaded_bytes / 9,
        delta.submissions / 9,
        delta.waits / 9
    );
    Ok(result)
}

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("device {}", gpu.name());
    let mut rng = Rng::new(37);
    let x = Tensor::from_f32_values(
        (0..ROWS * WIDTH)
            .map(|_| rng.uniform() as f32 - 0.5)
            .collect(),
        vec![ROWS, WIDTH],
    )?;
    let labels: Vec<_> = (0..ROWS).map(|i| i % CLASSES).collect();
    let a = Linear::new(WIDTH, 96, true, &mut rng)?;
    let b = Linear::new(96, CLASSES, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let h = g.apply(g.input(), &a)?;
    let h = g.apply(h, &Silu)?;
    g.apply(h, &b)?;
    g.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate_graph(&g)?;
    let order: Vec<_> = (0..ROWS).map(|i| (i * 73 + 5) % ROWS).collect();
    let batches = gpu.samples(&x, &labels)?.batches(&order, BATCH)?;
    let logits = measure(&gpu, "predict", || {
        let y = batches.predict(&net)?;
        gpu.synchronize()?;
        Ok(y)
    })?;
    let classes = measure(&gpu, "classes", || batches.predict_classes(&net))?;
    let score = measure(&gpu, "accuracy", || batches.accuracy(&net))?;
    assert_eq!(logits.argmax(1)?, classes);
    let hits = classes
        .iter()
        .zip(&order)
        .filter(|(id, i)| **id == labels[**i])
        .count();
    assert_eq!(score, hits as f64 / ROWS as f64);
    let loss = measure(&gpu, "epoch", || batches.train_epoch(&mut net, 0.01))?;
    assert!(loss.is_finite());
    if let Some(path) = std::env::args_os().nth(1) {
        let mut data = logits.to_cpu()?.data();
        data.extend(classes.into_iter().map(|i| i as f64));
        data.extend([score, loss]);
        net.sync_to_cpu()?;
        for p in g.parameters() {
            data.extend(p.data());
        }
        std::fs::write(
            path,
            data.into_iter()
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .expect("write validation data");
    }
    Ok(())
}
