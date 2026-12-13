//! Train a spike-rate classifier on two channels of time-stamped events.
use std::path::Path;
use xiyiml::{
    DType, Error, Result, Tensor,
    data::TensorDataset,
    nn::{Linear, Module, ModuleExt, Sequential},
    optim::Adam,
    random::Rng,
    snn::{Neuron, NeuronConfig, SpikingLayer},
    train::{self, Task, TrainConfig},
};

fn model(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    let cell = Neuron::parametric_lif(
        2.5,
        false,
        NeuronConfig {
            threshold: 0.5,
            ..Default::default()
        },
        DType::F64,
    )?;
    Sequential::new()
        .add_named("projection", Linear::new(2, 8, true, &mut rng)?)?
        .add_named("spiking", SpikingLayer::rate(cell))?
        .add_named("classifier", Linear::new(8, 2, true, &mut rng)?)
}

fn events(samples: usize, offset: usize) -> Result<(Tensor, Tensor)> {
    let steps = 8;
    let mut currents = vec![0.; samples * steps * 2];
    let mut labels = Vec::with_capacity(samples);
    for sample in 0..samples {
        let class = sample % 2;
        labels.push(class as i64);
        let phase = sample / 2 + offset;
        for t in 0..steps {
            let start = (sample * steps + t) * 2;
            if !(t + phase).is_multiple_of(3) {
                currents[start + class] = 1.;
            }
            if t == phase % steps {
                currents[start + 1 - class] = 1.;
            }
        }
    }
    Ok((
        Tensor::new(currents, [samples, steps, 2])?,
        Tensor::from_i64(labels, [samples])?,
    ))
}

fn train_model(path: &Path) -> Result<()> {
    let (train_x, train_y) = events(32, 0)?;
    let (valid_x, valid_y) = events(16, 17)?;
    let training = TensorDataset::new(train_x, train_y)?;
    let validation = TensorDataset::new(valid_x, valid_y)?;
    let mut network = model(12)?;
    let mut optimizer = Adam::new(network.trainable_parameters()?, 0.025)?;
    let config = TrainConfig {
        epochs: 16,
        batch_size: 8,
        seed: 42,
        ..Default::default()
    };
    train::fit(
        &mut network,
        &mut optimizer,
        &training,
        Some(&validation),
        Task::Classification,
        &config,
    )?;
    let metrics = train::evaluate(&mut network, &validation, Task::Classification, 8)?;
    network.save_weights(path)?;
    println!(
        "Validation accuracy {:.1}%, weights {}",
        metrics.accuracy.unwrap_or_default() * 100.,
        path.display()
    );
    Ok(())
}

fn predict(path: &Path) -> Result<Vec<usize>> {
    let mut network = model(100)?;
    network.load_for_inference(path)?;
    train::predict(&mut network, &events(4, 23)?.0)?.argmax(1)
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mode = args.next().unwrap_or_else(|| "train".into());
    let weight_path = args.next().unwrap_or_else(|| "spiking.safetensors".into());
    if args.next().is_some() {
        return Err(Error::InvalidArgument(
            "expected train|predict and an optional weight path".into(),
        ));
    }
    let path = Path::new(&weight_path);
    if mode == "train" {
        train_model(path)
    } else if mode == "predict" {
        println!("Predicted classes {:?}", predict(path)?);
        Ok(())
    } else {
        Err(Error::InvalidArgument("expected train or predict".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trained_weights_classify_fresh_sequences_after_reload() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "xiyi-spiking-example-{}.safetensors",
            std::process::id()
        ));
        train_model(&path)?;
        let prediction = predict(&path);
        std::fs::remove_file(path)?;
        assert_eq!(prediction?, [0, 1, 0, 1]);
        Ok(())
    }
}
