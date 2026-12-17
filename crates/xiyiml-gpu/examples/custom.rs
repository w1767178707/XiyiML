//! A single gated residual model for CPU and GPU. Reuse the same device batch order.
use std::path::PathBuf;
use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, ModuleExt},
    no_grad,
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu};

#[derive(Debug)]
struct Classifier {
    value: Linear,
    gate: Linear,
    head: Linear,
}

impl Classifier {
    fn new(seed: u64) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let net = Self {
            value: Linear::new(4, 4, true, &mut rng)?,
            gate: Linear::new(4, 4, true, &mut rng)?,
            head: Linear::new(4, 4, true, &mut rng)?,
        };
        net.to_dtype(DType::F32)?;
        Ok(net)
    }
}

impl Module for Classifier {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        Ok(Some(ForwardGraph::build(|g, x| {
            let values = g.apply_named(x, "value", &self.value)?;
            let gates = g.apply_named(x, "gate", &self.gate)?;
            let weights = g.sigmoid(gates)?;
            let update = g.mul(values, weights)?;
            let hidden = g.add(x, update)?;
            g.apply_named(hidden, "head", &self.head)
        })?))
    }

    fn parameters(&self) -> Vec<Tensor> {
        [&self.value, &self.gate, &self.head]
            .into_iter()
            .flat_map(Module::parameters)
            .collect()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        [
            ("value", &self.value),
            ("gate", &self.gate),
            ("head", &self.head),
        ]
        .into_iter()
        .flat_map(|(prefix, layer)| {
            layer
                .named_parameters()
                .into_iter()
                .map(move |(key, value)| (format!("{prefix}.{key}"), value))
        })
        .collect()
    }
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .expect("pass an unused .safetensors path"),
    );
    assert!(!path.exists() && path.extension().is_some_and(|ext| ext == "safetensors"));
    let gpu = Gpu::new()?;
    let net = Classifier::new(42)?;
    let mut fast = net.accelerate(&gpu)?;
    println!("Fused operations: {:?}", fast.fusion_report());
    let labels = (0..129).map(|i| i % 4).collect::<Vec<_>>();
    let data = labels
        .iter()
        .enumerate()
        .flat_map(|(i, &c)| (0..4).map(move |j| if j == c { 2. } else { (i % 7) as f32 * 0.025 }))
        .collect();
    let x = Tensor::from_f32_values(data, vec![labels.len(), 4])?;
    let samples = gpu.samples(&x, &labels)?;
    let order = (0..labels.len()).collect::<Vec<_>>();
    let batches = samples.batches(&order, 32)?;
    let start = gpu.transfer_stats();
    let first = batches.train_epoch(&mut fast, 0.1)?;
    let mut loss = first;
    for _ in 1..12 {
        loss = batches.train_epoch(&mut fast, 0.1)?;
    }
    let stats = gpu.transfer_stats().since(start);
    println!(
        "{} | 12 epochs | {first:.5} -> {loss:.5} | {stats:?}",
        gpu.name()
    );
    assert!(loss < first);
    let pred = batches.predict(&fast)?.argmax(1)?;
    fast.save_weights(&path)?;
    let mut cpu = Classifier::new(7)?;
    cpu.load_for_inference(&path)?;
    assert_eq!(pred, no_grad(|| cpu.forward(&x))?.argmax(1)?);
    assert_eq!(pred, cpu.accelerate(&gpu)?.predict_classes(&x)?);
    assert_eq!(pred, labels);
    Ok(())
}
