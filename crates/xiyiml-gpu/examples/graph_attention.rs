//! Build a named attention graph directly from borrowed XiyiML layers.
use std::path::PathBuf;
use xiyiml::{
    DType, Result, Tensor,
    nn::{AttentionOptions, ForwardGraph, Linear, Module, ModuleExt},
    no_grad,
    random::Rng,
};
use xiyiml_gpu::Gpu;

fn classifier<'a>(projection: &'a Linear, head: &'a Linear) -> Result<ForwardGraph<'a>> {
    let mut graph = ForwardGraph::new();
    let x = graph.input();
    let qkv = graph.apply_named(x, "qkv", projection)?;
    let q = graph.narrow(qkv, 2, 0, 8)?;
    let k = graph.narrow(qkv, 2, 8, 8)?;
    let v = graph.narrow(qkv, 2, 16, 8)?;
    let attention = graph.scaled_dot_product_attention(
        q,
        k,
        v,
        AttentionOptions {
            causal: true,
            ..Default::default()
        },
    )?;
    let hidden = graph.add(x, attention)?;
    let pooled = graph.mean_dim(hidden, 1, false)?;
    graph.apply_named(pooled, "classifier", head)?;
    graph.to_dtype(DType::F32)?;
    Ok(graph)
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .expect("supply an unused .safetensors path"),
    );
    assert!(!path.exists() && path.extension().is_some_and(|s| s == "safetensors"));
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(72);
    let projection = Linear::new(8, 24, true, &mut rng)?;
    let head = Linear::new(8, 4, true, &mut rng)?;
    let graph = classifier(&projection, &head)?;
    let mut model = gpu.accelerate_graph(&graph)?;
    let labels = (0..129).map(|i| i % 4).collect::<Vec<_>>();
    let mut signals = Vec::new();
    for &class in &labels {
        for _ in 0..12 {
            for feature in 0..8 {
                let value = if feature == class { 2.0 } else { 0.0 };
                signals.push(value + (rng.uniform() as f32 - 0.5) * 0.2);
            }
        }
    }
    let x = Tensor::from_f32_values(signals, vec![labels.len(), 12, 8])?;
    let samples = gpu.samples(&x, &labels)?;
    let batches = samples.batches(&(0..labels.len()).collect::<Vec<_>>(), 32)?;
    let before = gpu.transfer_stats();
    let history = batches.fit(&mut model, 12, 0.05)?;
    println!(
        "{} | loss {:.5} -> {:.5} | {:?}",
        gpu.name(),
        history[0],
        history[11],
        gpu.transfer_stats().since(before)
    );
    assert!(history[11] < history[0]);
    let before = gpu.transfer_stats();
    let accuracy = batches.accuracy(&model)?;
    println!(
        "accuracy {accuracy:.4} | {:?}",
        gpu.transfer_stats().since(before)
    );
    let expected = batches.predict_classes(&model)?;
    let correct = expected.iter().zip(&labels).filter(|(p, y)| p == y).count();
    assert_eq!(accuracy, correct as f64 / labels.len() as f64);
    model.save_weights(&path)?;
    let fresh_proj = Linear::new(8, 24, true, &mut rng)?;
    let fresh_head = Linear::new(8, 4, true, &mut rng)?;
    let mut restored = classifier(&fresh_proj, &fresh_head)?;
    restored.load_for_inference(&path)?;
    assert_eq!(no_grad(|| restored.forward(&x))?.argmax(1)?, expected);
    assert_eq!(
        gpu.accelerate_graph(&restored)?.predict_classes(&x)?,
        expected
    );
    assert_eq!(expected, labels);
    Ok(())
}
