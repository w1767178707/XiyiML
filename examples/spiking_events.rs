//! Train and evaluate a small PLIF network on uncompressed N-MNIST recordings.
use std::path::Path;
use xiyiml::{
    DType, Error, Result, loss,
    nn::{Module, ModuleExt, Sequential},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    snn::{
        events::{Binning, EventDataset, EventFormat},
        models::{Benchmark, VotingNetConfig},
    },
};
const STEPS: usize = 5;
fn model() -> Result<Sequential> {
    let mut cfg = VotingNetConfig::new(Benchmark::NMnist, 8);
    cfg.hidden = 96;
    cfg.votes = 4;
    cfg.dropout = 0.15;
    cfg.cell.config.threshold = 0.35;
    let net = cfg.build(&mut Rng::new(123))?;
    net.to_dtype(DType::F32)?;
    Ok(net)
}
fn train(data: &EventDataset, path: &Path, epochs: usize) -> Result<()> {
    let net = model()?;
    let mut opt = Adam::new(net.trainable_parameters()?, 0.005)?;
    for epoch in 0..epochs {
        let mut total = 0.;
        for batch in data.batches(10, Binning::Time(STEPS), DType::F32, Some(epoch as u64))? {
            let (x, y) = batch?;
            let target = y.one_hot(Some(10))?.to_dtype(DType::F32)?;
            opt.zero_grad();
            let error = loss::mse(&net.forward(&x)?, &target)?;
            total += error.item()? * x.shape()[0] as f64;
            error.backward()?;
            opt.step()?;
        }
        println!(
            "epoch {} mse {:.8}",
            epoch + 1,
            total / data.samples().len() as f64
        );
    }
    net.save_weights(path)
}
fn evaluate(data: &EventDataset, path: &Path) -> Result<()> {
    let mut net = model()?;
    net.load_for_inference(path)?;
    let mut correct = 0;
    for batch in data.batches(10, Binning::Time(STEPS), DType::F32, None)? {
        let (x, y) = batch?;
        let predictions = no_grad(|| net.forward(&x))?.argmax(1)?;
        for (class, label) in predictions.into_iter().zip(y.data_i64()?) {
            correct += usize::from(class as i64 == label);
        }
    }
    println!("correct {correct}/{}", data.samples().len());
    Ok(())
}
fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let usage = || {
        Error::InvalidArgument("spiking_events train <Train> <weights.safetensors> [epochs] | eval <Test> <weights.safetensors>".into())
    };
    if !(3..=4).contains(&args.len()) {
        return Err(usage());
    }
    let data = EventDataset::from_folders(&args[1], EventFormat::NMnist)?;
    if data.samples().iter().any(|s| s.label >= 10) {
        return Err(Error::InvalidArgument(
            "expected N-MNIST labels 0 to 9".into(),
        ));
    }
    let path = Path::new(&args[2]);
    match args[0].to_str() {
        Some("train") => {
            let epochs = if args.len() == 4 {
                args[3]
                    .to_str()
                    .and_then(|s| s.parse().ok())
                    .filter(|n| *n > 0)
                    .ok_or_else(usage)?
            } else {
                8
            };
            train(&data, path, epochs)
        }
        Some("eval") if args.len() == 3 => evaluate(&data, path),
        _ => Err(usage()),
    }
}
