//! Train or evaluate an eight-word YESNO baseline on the extracted OpenSLR recordings.
use std::{env, path::PathBuf};
use xiyiml::{
    DType, Error, Result, Tensor,
    datasets::audio::{AudioDataset, yesno},
    loss,
    nn::{Linear, Module, ModuleExt},
    optim::{Optimizer, Sgd},
    random::Rng,
    train,
};

const FEATURES: usize = 9;

fn word_ranges(pcm: &[f64]) -> Result<Vec<std::ops::Range<usize>>> {
    const FRAME: usize = 160; // 20 ms at 8 kHz
    if pcm.len() < 32 {
        return Err(Error::InvalidArgument(
            "recording is too short for eight words".into(),
        ));
    }
    let envelope: Vec<_> = pcm
        .chunks(FRAME)
        .map(|chunk| chunk.iter().map(|x| x.abs()).sum::<f64>() / chunk.len() as f64)
        .collect();
    let mut ordered = envelope.clone();
    let quantile = ordered.len() * 85 / 100;
    let (_, level, _) = ordered.select_nth_unstable_by(quantile, f64::total_cmp);
    let threshold = *level * 0.1;
    let mut regions: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, _) in envelope.iter().enumerate().filter(|(_, v)| **v > threshold) {
        if let Some(region) = regions.last_mut()
            && i <= region.end + 2
        {
            region.end = i + 1;
        } else {
            regions.push(i..i + 1);
        }
    }
    if regions.len() < 8 {
        return Ok((0..8)
            .map(|i| i * pcm.len() / 8..(i + 1) * pcm.len() / 8)
            .collect());
    }
    // The corpus contains eight isolated words. Keep the eight most energetic regions.
    regions.sort_by_cached_key(|r| {
        std::cmp::Reverse(envelope[r.clone()].iter().sum::<f64>().to_bits())
    });
    regions.truncate(8);
    regions.sort_by_key(|r| r.start);
    Ok(regions
        .into_iter()
        .map(|r| r.start * FRAME..(r.end * FRAME).min(pcm.len()))
        .collect())
}

fn batch(dataset: &AudioDataset<[u8; 8]>, indices: &[usize]) -> Result<(Tensor, Tensor)> {
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for &index in indices {
        let (wave, labels) = dataset.get(index)?;
        if wave.sample_rate != 8000 || wave.samples.shape()[0] != 1 {
            return Err(Error::InvalidArgument(
                "expected mono 8 kHz YESNO audio".into(),
            ));
        }
        let pcm = wave.samples.data();
        for range in word_ranges(&pcm)? {
            let word = &pcm[range];
            inputs.push(word.len() as f64 / 8000.);
            for i in 0..4 {
                let section = &word[i * word.len() / 4..(i + 1) * word.len() / 4];
                let power = section.iter().map(|x| x * x).sum::<f64>();
                let difference = section
                    .windows(2)
                    .map(|w| (w[1] - w[0]).powi(2))
                    .sum::<f64>();
                inputs.push((1e-8 + power / section.len().max(1) as f64).ln() / 10.);
                inputs.push((difference / (1e-8 + power)).sqrt());
            }
        }
        targets.extend(labels.iter().map(|&label| f64::from(label)));
    }
    let n = indices.len() * 8;
    Ok((
        Tensor::new_with_dtype(inputs, [n, FEATURES], DType::F32)?,
        Tensor::new_with_dtype(targets, [n, 1], DType::F32)?,
    ))
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [action, root, weights] = args.as_slice() else {
        return Err(Error::InvalidArgument(
            "use train|predict <waves_yesno_dir> <weights>".into(),
        ));
    };
    if action != "train" && action != "predict" {
        return Err(Error::InvalidArgument("expected train or predict".into()));
    }
    let dataset = yesno(root)?;
    if dataset.len() < 5 {
        return Err(Error::InvalidArgument(
            "expected at least five recordings".into(),
        ));
    }
    let mut rng = Rng::new(42);
    let mut indices: Vec<_> = (0..dataset.len()).collect();
    rng.shuffle(&mut indices);
    let (test, training) = indices.split_at(dataset.len() / 5);
    let mut model = Linear::new(FEATURES, 1, true, &mut rng)?;
    model.to_dtype(DType::F32)?;
    let weights = PathBuf::from(weights);
    if action == "train" {
        let (features, targets) = batch(&dataset, training)?;
        let mut optimizer = Sgd::new(model.parameters(), 0.2)?;
        for _ in 0..200 {
            optimizer.zero_grad();
            loss::binary_cross_entropy_with_logits(&model.forward(&features)?, &targets)?
                .backward()?;
            optimizer.step()?;
        }
        if let Some(parent) = weights.parent() {
            std::fs::create_dir_all(parent)?;
        }
        model.save_weights(&weights)?;
    } else {
        model.load_for_inference(&weights)?;
    }
    let (features, targets) = batch(&dataset, test)?;
    let scores = train::predict(&mut model, &features)?.data();
    let correct = scores
        .iter()
        .zip(targets.data())
        .filter(|(score, label)| (**score >= 0.) == (*label == 1.))
        .count();
    println!(
        "Held-out words: {correct}/{} ({} recordings)",
        scores.len(),
        test.len()
    );
    Ok(())
}
