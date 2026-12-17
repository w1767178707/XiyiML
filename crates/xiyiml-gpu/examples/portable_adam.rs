use std::path::PathBuf;
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    nn::{ForwardGraph, Linear, Module},
    optim::AdamConfig,
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Device, Gpu};

struct Classifier {
    projection: Linear,
    spikes: Option<SpikingLayer>,
    output: Linear,
}

impl Classifier {
    fn new(seed: u64, spiking: bool) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let projection = Linear::new(2, 16, true, &mut rng)?;
        let output = Linear::new(16, 2, true, &mut rng)?;
        projection.to_dtype(DType::F32)?;
        output.to_dtype(DType::F32)?;
        let spikes = if spiking {
            Some(SpikingLayer::rate(Neuron::parametric_lif(
                2.,
                true,
                Default::default(),
                DType::F32,
            )?))
        } else {
            None
        };
        Ok(Self {
            projection,
            spikes,
            output,
        })
    }

    fn graph(&self) -> Result<ForwardGraph<'_>> {
        let mut g = ForwardGraph::new();
        let h = g.apply_named(g.input(), "projection", &self.projection)?;
        let value = g.relu(h)?;
        let gate = g.sigmoid(h)?;
        let gated = g.mul(value, gate)?;
        let pooled = match &self.spikes {
            Some(layer) => g.apply_named(gated, "rate", layer)?,
            None => g.mean_dim(gated, 1, false)?,
        };
        g.apply_named(pooled, "output", &self.output)?;
        Ok(g)
    }
}

fn main() -> Result<()> {
    let flags: Vec<_> = std::env::args().skip(1).collect();
    let gpu = flags
        .iter()
        .any(|a| a == "--gpu")
        .then(Gpu::new)
        .transpose()?;
    let device = gpu.as_ref().map_or(Device::Cpu, Device::Gpu);
    let spiking = flags.iter().any(|a| a == "--spikes");
    let path = flags
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from);
    if let Some(p) = &path {
        assert!(
            !p.exists() && p.extension().is_some_and(|s| s == "safetensors"),
            "choose an unused .safetensors path"
        );
    }
    let model = Classifier::new(42, spiking)?;
    let graph = model.graph()?;
    let mut runner = device.bind_graph(&graph)?;
    let x = Tensor::from_f32_values(
        [[3., 0.], [0., 3.], [2., 0.], [0., 2.]]
            .into_iter()
            .flat_map(|s| s.repeat(8))
            .collect(),
        vec![4, 8, 2],
    )?;
    let labels = [0, 1, 0, 1];
    let batch = runner.prepare_classes(&x, &labels)?;
    let losses = {
        let mut opt = runner.adam(AdamConfig {
            learning_rate: 0.025,
            weight_decay: 0.01,
            decoupled_weight_decay: true,
            ..Default::default()
        })?;
        opt.train_prepared(&batch, 48)?
    };
    let classes = runner.predict_classes(&x)?;
    let last = losses.last().unwrap();
    println!("loss {:.5} -> {last:.5}, classes {classes:?}", losses[0]);
    assert!(last < &losses[0]);
    assert_eq!(classes, labels);
    if let Some(path) = path {
        runner.save_weights(&path)?;
        let restored = Classifier::new(0, spiking)?;
        let loaded = restored.graph()?;
        checkpoint::load_model(&path, &loaded)?;
        let cpu = Device::Cpu.bind_graph(&loaded)?;
        assert_eq!(cpu.predict_classes(&x)?, classes);
        for (a, b) in cpu
            .predict(&x)?
            .data()
            .into_iter()
            .zip(runner.predict(&x)?.data())
        {
            assert!((a - b).abs() < 2e-5);
        }
        println!("CPU reload passed");
    }
    Ok(())
}
