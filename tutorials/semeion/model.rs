use std::{env, path::PathBuf};
use xiyiml::{
    DType, Error, Result,
    datasets::semeion,
    loss,
    nn::{Linear, Module, ModuleExt},
    optim::{Optimizer, Sgd},
    random::Rng,
    train,
};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let usage = || Error::InvalidArgument("use train|predict <weight-file>".into());
    let action = args.next().ok_or_else(usage)?;
    let weights = PathBuf::from(args.next().ok_or_else(usage)?);
    if args.next().is_some() || (action != "train" && action != "predict") {
        return Err(usage());
    }

    let digits = semeion()?;
    let mut split_rng = Rng::new(17);
    let mut indices: Vec<_> = (0..digits.len()).collect();
    split_rng.shuffle(&mut indices);
    let (training, held_out) = indices.split_at_mut(digits.len() * 4 / 5);
    let mut model = Linear::new(16 * 16, 10, true, &mut Rng::new(42))?;
    model.to_dtype(DType::F32)?;

    if action == "train" {
        let mut opt = Sgd::new(model.parameters(), 0.15)?;
        for _ in 0..12 {
            split_rng.shuffle(training);
            for rows in training.chunks(64) {
                let (images, labels) = digits.batch(rows)?;
                let inputs = images.reshape(&[rows.len(), 16 * 16])?;
                opt.zero_grad();
                loss::cross_entropy(&model.forward(&inputs)?, &labels)?.backward()?;
                opt.step()?;
            }
        }
        model.save_weights(&weights)?;
    } else {
        model.load_for_inference(&weights)?;
    }

    let (images, labels) = digits.batch(held_out)?;
    let inputs = images.reshape(&[held_out.len(), 16 * 16])?;
    let predicted = train::predict(&mut model, &inputs)?.argmax(1)?;
    let correct = predicted
        .iter()
        .zip(&labels)
        .filter(|(a, b)| a == b)
        .count();
    println!("Held-out digits: {correct}/{} correct", labels.len());
    println!(
        "First digit: prediction {}, label {}",
        predicted[0], labels[0]
    );
    Ok(())
}
