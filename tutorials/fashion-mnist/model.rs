use std::{env, path::PathBuf};
use xiyiml::{
    DType, Error, Result,
    datasets::{ImageDataset, Split, fashion_mnist_sample, load_mnist_idx},
    loss,
    nn::{Linear, Module, ModuleExt, Sequential, Tanh},
    optim::{Optimizer, Sgd},
    random::Rng,
    train,
};

fn dataset(split: Split) -> Result<ImageDataset> {
    if let Some(dir) = env::var_os("XIYIML_FASHION_MNIST_DIR") {
        let dir = PathBuf::from(dir);
        let prefix = match split {
            Split::Train => "train",
            Split::Test => "t10k",
        };
        return load_mnist_idx(
            dir.join(format!("{prefix}-images-idx3-ubyte")),
            dir.join(format!("{prefix}-labels-idx1-ubyte")),
        );
    }
    fashion_mnist_sample(split)
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let usage = || Error::InvalidArgument("use train|predict <weight-file>".into());
    let action = args.next().ok_or_else(usage)?;
    let weights = PathBuf::from(args.next().ok_or_else(usage)?);
    if args.next().is_some() || (action != "train" && action != "predict") {
        return Err(usage());
    }
    let mut rng = Rng::new(42);
    let mut model = Sequential::new()
        .add(Linear::new(28 * 28, 32, true, &mut rng)?)
        .add(Tanh)
        .add(Linear::new(32, 10, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    if action == "train" {
        let training = dataset(Split::Train)?;
        let mut order: Vec<_> = (0..training.len()).collect();
        let mut opt = Sgd::new(model.parameters(), 0.12)?;
        for _ in 0..8 {
            rng.shuffle(&mut order);
            for rows in order.chunks(64) {
                let (images, labels) = training.batch(rows)?;
                let inputs = images.reshape(&[rows.len(), 28 * 28])?;
                opt.zero_grad();
                loss::cross_entropy(&model.forward(&inputs)?, &labels)?.backward()?;
                opt.step()?;
            }
        }
        model.save_weights(&weights)?;
    } else {
        model.load_for_inference(&weights)?;
    }
    let test = dataset(Split::Test)?;
    let mut correct = 0;
    for start in (0..test.len()).step_by(64) {
        let rows: Vec<_> = (start..(start + 64).min(test.len())).collect();
        let (images, labels) = test.batch(&rows)?;
        let inputs = images.reshape(&[rows.len(), 28 * 28])?;
        let predicted = train::predict(&mut model, &inputs)?.argmax(1)?;
        correct += predicted
            .iter()
            .zip(&labels)
            .filter(|(a, b)| a == b)
            .count();
        if start == 0 {
            println!(
                "First test image: prediction {}, label {}",
                predicted[0], labels[0]
            );
        }
    }
    println!("Test images: {correct}/{} correct", test.len());
    Ok(())
}
