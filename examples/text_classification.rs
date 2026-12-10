//! Train an AG_NEWS classifier on train.csv, then evaluate its saved weights on test.csv.
use std::{env, path::PathBuf};
use xiyiml::{
    DType, Error, Result, Tensor,
    datasets::text::{Classification, LabeledText},
    loss,
    nn::{Linear, Module, ModuleExt},
    optim::{Optimizer, Sgd},
    random::Rng,
    train,
};

const FEATURES: usize = 1024;

fn features(rows: &[LabeledText]) -> Result<Tensor> {
    let mut data = vec![0.0; rows.len() * FEATURES];
    for (row, bins) in rows.iter().zip(data.as_chunks_mut::<FEATURES>().0) {
        for word in row
            .text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            let hash = word.bytes().fold(2166136261_u32, |hash, byte| {
                (hash ^ u32::from(byte.to_ascii_lowercase())).wrapping_mul(16777619)
            });
            bins[hash as usize % FEATURES] += 1.0;
        }
        let norm = bins.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1.0);
        for value in bins {
            *value /= norm;
        }
    }
    Tensor::new_with_dtype(data, [rows.len(), FEATURES], DType::F32)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [action, csv, weights] = args.as_slice() else {
        return Err(Error::InvalidArgument(
            "use train|predict <AG_NEWS.csv> <weights.safetensors>".into(),
        ));
    };
    let weights = PathBuf::from(weights);
    let mut model = Linear::new(
        FEATURES,
        Classification::AgNews.classes(),
        true,
        &mut Rng::new(17),
    )?;
    model.to_dtype(DType::F32)?;
    let mut optimizer = if action == "train" {
        Some(Sgd::new(model.parameters(), 0.5)?)
    } else if action == "predict" {
        model.load_for_inference(&weights)?;
        None
    } else {
        return Err(Error::InvalidArgument("expected train or predict".into()));
    };
    let mut records = Classification::AgNews.open_file(csv)?;
    let mut correct = 0;
    let mut total = 0;
    loop {
        let rows = records
            .by_ref()
            .take(64)
            .collect::<std::io::Result<Vec<_>>>()?;
        if rows.is_empty() {
            break;
        }
        let inputs = features(&rows)?;
        let labels: Vec<_> = rows.iter().map(|r| r.label - 1).collect();
        if let Some(optimizer) = &mut optimizer {
            optimizer.zero_grad();
            loss::cross_entropy(&model.forward(&inputs)?, &labels)?.backward()?;
            optimizer.step()?;
        } else {
            let predicted = train::predict(&mut model, &inputs)?.argmax(1)?;
            correct += predicted
                .iter()
                .zip(&labels)
                .filter(|(a, b)| a == b)
                .count();
        }
        total += rows.len();
    }
    if total == 0 {
        return Err(Error::InvalidArgument("empty AG_NEWS split".into()));
    }
    if optimizer.is_some() {
        if let Some(parent) = weights.parent() {
            std::fs::create_dir_all(parent)?;
        }
        model.save_weights(weights)?;
        println!("Trained on {total} records");
    } else {
        println!("Accuracy {correct}/{total}");
    }
    Ok(())
}
