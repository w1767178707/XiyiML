//! A tiny, reproducible token classification task. The encoder has no dropout.
use std::path::PathBuf;
use xiyiml::{
    DType, Result, Tensor,
    nn::{
        Embedding, ForwardGraph, Linear, Module, ModuleExt, TransformerConfig,
        TransformerEncoderLayer,
    },
    no_grad,
    random::Rng,
};
use xiyiml_gpu::Gpu;

struct Classifier {
    tokens: Embedding,
    encoder: TransformerEncoderLayer,
    head: Linear,
}

impl Classifier {
    fn new(rng: &mut Rng) -> Result<Self> {
        let config = TransformerConfig {
            feedforward_dim: 32,
            dropout: 0.,
            ..TransformerConfig::new(16, 4)
        };
        Ok(Self {
            tokens: Embedding::new(16, 16, rng)?,
            encoder: TransformerEncoderLayer::new(config, rng)?,
            head: Linear::new(16, 4, true, rng)?,
        })
    }

    fn graph(&self) -> Result<ForwardGraph<'_>> {
        let mut graph = ForwardGraph::new();
        let ids = graph.input();
        let x = graph.apply_named(ids, "tokens", &self.tokens)?;
        let x = graph.encoder_layer(x, &self.encoder, false)?;
        let x = graph.mean_dim(x, 1, false)?;
        graph.apply_named(x, "head", &self.head)?;
        graph.to_dtype(DType::F32)?;
        Ok(graph)
    }
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .expect("supply an unused .safetensors path"),
    );
    assert!(!path.exists() && path.extension().is_some_and(|s| s == "safetensors"));
    let mut rng = Rng::new(71);
    let model = Classifier::new(&mut rng)?;
    let graph = model.graph()?;
    let gpu = Gpu::new()?;
    let mut net = gpu.accelerate_graph(&graph)?;
    let labels = (0..129).map(|i| i % 4).collect::<Vec<_>>();
    let ids = labels
        .iter()
        .enumerate()
        .flat_map(|(i, &class)| {
            (0..8).map(move |j| (if j == i % 8 { 4 + i % 12 } else { class }) as i64)
        })
        .collect();
    let input = Tensor::from_i64(ids, vec![labels.len(), 8])?;
    let order = (0..labels.len()).collect::<Vec<_>>();
    let batches = gpu.samples(&input, &labels)?.batches(&order, 32)?;
    let start = gpu.transfer_stats();
    let losses = batches.fit(&mut net, 8, 0.03)?;
    let accuracy = batches.accuracy(&net)?;
    println!(
        "loss {:.5} -> {:.5} | training accuracy {accuracy:.4} | {:?}",
        losses[0],
        losses[7],
        gpu.transfer_stats().since(start)
    );
    assert!(losses[7] < losses[0] && accuracy > 0.95);
    let expected = batches.predict_classes(&net)?;
    net.save_weights(&path)?;
    let fresh = Classifier::new(&mut rng)?;
    let mut loaded = fresh.graph()?;
    loaded.load_for_inference(path)?;
    assert_eq!(no_grad(|| loaded.forward(&input))?.argmax(1)?, expected);
    assert_eq!(
        gpu.accelerate_graph(&loaded)?.predict_classes(&input)?,
        expected
    );
    Ok(())
}
