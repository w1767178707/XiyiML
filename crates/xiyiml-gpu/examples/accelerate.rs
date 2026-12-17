//! Train a pre-existing XiyiML module, then verify SafeTensors on both devices.
use std::path::PathBuf;
use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module, ModuleExt, Sequential},
    no_grad,
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Accelerate, Gpu, Target};

fn classifier(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    let model = Sequential::new()
        .add_named("input", Linear::new(2, 16, true, &mut rng)?)?
        .add_named(
            "rate",
            SpikingLayer::rate(Neuron::parametric_lif(
                2.,
                true,
                Default::default(),
                DType::F32,
            )?),
        )?
        .add_named("output", Linear::new(16, 2, true, &mut rng)?)?;
    model.to_dtype(DType::F32)?;
    Ok(model)
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .expect("pass an unused .safetensors path"),
    );
    assert!(!path.exists() && path.extension().is_some_and(|ext| ext == "safetensors"));
    let gpu = Gpu::new()?;
    let model = classifier(42)?;
    let mut fast = model.accelerate(&gpu)?;
    let x = Tensor::from_f32_values(
        [[3., 0.], [0., 3.], [2., 0.], [0., 2.]]
            .into_iter()
            .flat_map(|sample| sample.repeat(8))
            .collect(),
        vec![4, 8, 2],
    )?;
    let batch = gpu.upload(&x)?;
    let labels = gpu.class_labels(&[0, 1, 0, 1])?;
    let mut losses = Vec::new();
    for i in 0..80 {
        let loss = fast.step(&batch, Target::Resident(&labels), 0.05)?;
        if i == 0 || i == 79 {
            losses.push(loss.to_cpu()?.item()?);
        }
    }
    assert!(losses[1] < losses[0]);
    fast.save_weights(&path)?;
    let expected = fast.forward(&batch)?.to_cpu()?;
    let mut restored = classifier(99)?;
    restored.load_for_inference(&path)?;
    let cpu = no_grad(|| restored.forward(&x))?;
    let resident = restored.accelerate(&gpu)?.predict(&x)?;
    for prediction in [cpu, resident] {
        assert_eq!(prediction.argmax(1)?, vec![0, 1, 0, 1]);
        for (a, b) in prediction.data().into_iter().zip(expected.data()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    println!(
        "{} | loss {:.5} -> {:.5} | CPU and GPU reload passed",
        gpu.name(),
        losses[0],
        losses[1]
    );
    Ok(())
}
