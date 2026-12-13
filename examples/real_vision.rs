//! Full Fashion-MNIST classification and SEMEION denoising.
use std::{
    env,
    path::{Path, PathBuf},
    time::Instant,
};
use xiyiml::{
    DType, Error, Result, Tensor, cpu,
    datasets::{ImageDataset, load_mnist_idx, semeion},
    loss,
    nn::{Conv2d, Conv2dConfig, Flatten, Linear, Module, ModuleExt, Relu, Sequential, Sigmoid},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    snn::{Neuron, NeuronConfig, SpikingLayer},
};

const BATCH: usize = 128;
#[derive(Clone, Copy, Debug, PartialEq)]
enum Task {
    Cnn,
    Plif,
    Denoise,
}
impl Task {
    fn model(self) -> Result<Sequential> {
        let mut rng = Rng::new(731);
        let net = Sequential::new();
        let model = match self {
            Self::Cnn => net
                .add(Conv2d::new(
                    Conv2dConfig {
                        kernel_size: [4, 4],
                        stride: [4, 4],
                        out_channels: 12,
                        ..Default::default()
                    },
                    &mut rng,
                )?)
                .add(Relu)
                .add(Flatten::default())
                .add(Linear::new(12 * 7 * 7, 64, true, &mut rng)?)
                .add(Relu)
                .add(Linear::new(64, 10, true, &mut rng)?),
            Self::Plif => net
                .add(Linear::new(196, 128, true, &mut rng)?)
                .add(SpikingLayer::rate(Neuron::parametric_lif(
                    2.5,
                    false,
                    NeuronConfig {
                        threshold: 0.5,
                        ..Default::default()
                    },
                    DType::F32,
                )?))
                .add(Linear::new(128, 10, true, &mut rng)?),
            Self::Denoise => net
                .add(Linear::new(256, 128, true, &mut rng)?)
                .add(Relu)
                .add(Linear::new(128, 40, true, &mut rng)?)
                .add(Relu)
                .add(Linear::new(40, 128, true, &mut rng)?)
                .add(Relu)
                .add(Linear::new(128, 256, true, &mut rng)?)
                .add(Sigmoid),
        };
        model.to_dtype(DType::F32)?;
        Ok(model)
    }
    fn split(self, dir: &Path, train: bool) -> Result<(ImageDataset, Vec<usize>)> {
        if self == Self::Denoise {
            let data = semeion()?;
            let mut ids: Vec<_> = (0..data.len()).collect();
            Rng::new(429).shuffle(&mut ids);
            let test = ids.split_off(1274);
            return Ok((data, if train { ids } else { test }));
        }
        let name = if train { "train" } else { "t10k" };
        let root = dir.join("fashion");
        let data = load_mnist_idx(
            root.join(format!("{name}-images-idx3-ubyte")),
            root.join(format!("{name}-labels-idx1-ubyte")),
        )?;
        if data.dimensions() != (28, 28) || data.len() != if train { 60_000 } else { 10_000 } {
            return Err(Error::InvalidArgument(
                "expected full Fashion-MNIST IDX files".into(),
            ));
        }
        let ids = (0..data.len()).collect();
        Ok((data, ids))
    }
    fn batch(
        self,
        data: &ImageDataset,
        ids: &[usize],
        rng: &mut Rng,
    ) -> Result<(Tensor, Tensor, Vec<usize>)> {
        let (img, labels) = data.batch(ids)?;
        let input = match self {
            Self::Cnn => img.clone(),
            Self::Plif => img.reshape(&[ids.len(), 4, 196])?,
            Self::Denoise => {
                let noisy = img
                    .data()
                    .into_iter()
                    .map(|p| if rng.uniform() < 0.2 { 1. - p } else { p })
                    .collect();
                Tensor::new_with_dtype(noisy, [ids.len(), 256], DType::F32)?
            }
        };
        Ok((
            input,
            img.reshape(&[ids.len(), img.numel() / ids.len()])?,
            labels,
        ))
    }
    fn train(self, net: &mut Sequential, dir: &Path) -> Result<()> {
        let (data, mut ids) = self.split(dir, true)?;
        let mut order = Rng::new(894);
        let mut noise = Rng::new(132);
        let mut adam = Adam::new(net.trainable_parameters()?, 0.003)?;
        let epochs = match self {
            Self::Cnn => 4,
            Self::Plif => 5,
            Self::Denoise => 45,
        };
        let start = Instant::now();
        for epoch in 1..=epochs {
            order.shuffle(&mut ids);
            let mut total = 0.;
            for group in ids.chunks(BATCH) {
                let (input, clean, labels) = self.batch(&data, group, &mut noise)?;
                adam.zero_grad();
                let pred = net.forward(&input)?;
                let l = if self == Self::Denoise {
                    loss::mse(&pred, &clean)?
                } else {
                    loss::cross_entropy(&pred, &labels)?
                };
                total += l.item()? * group.len() as f64;
                l.backward()?;
                adam.step()?;
            }
            if !total.is_finite() {
                return Err(Error::InvalidArgument("nonfinite training loss".into()));
            }
            if epoch == 1 || epoch == epochs || epoch % 5 == 0 {
                println!(
                    "task={self:?} train={} epoch={epoch} loss={:.7} elapsed_s={:.3}",
                    ids.len(),
                    total / ids.len() as f64,
                    start.elapsed().as_secs_f64()
                );
            }
        }
        Ok(())
    }
    fn evaluate(self, net: &Sequential, dir: &Path) -> Result<Vec<f64>> {
        let (data, ids) = self.split(dir, false)?;
        let mut rng = Rng::new(2026);
        let mut outputs = Vec::new();
        let mut correct = 0;
        let (mut mse, mut noisy) = (0., 0.);
        let start = Instant::now();
        for group in ids.chunks(BATCH) {
            let (x, y, labels) = self.batch(&data, group, &mut rng)?;
            let z = net.forward(&x)?;
            outputs.extend(z.data());
            if self == Self::Denoise {
                mse += loss::mse(&z, &y)?.item()? * group.len() as f64;
                noisy += loss::mse(&x, &y)?.item()? * group.len() as f64;
            } else {
                correct += z
                    .argmax(1)?
                    .iter()
                    .zip(labels)
                    .filter(|(p, t)| **p == *t)
                    .count();
            }
        }
        if !outputs.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidArgument("nonfinite prediction".into()));
        }
        let size = ids.len() as f64;
        let metric = if self == Self::Denoise {
            format!(
                "noisy_mse={:.8} mse={:.8} psnr_db={:.3}",
                noisy / size,
                mse / size,
                -10. * (mse / size).log10()
            )
        } else {
            format!("correct={correct} accuracy={:.6}", correct as f64 / size)
        };
        println!(
            "task={self:?} test={} {metric} eval_s={:.3}",
            ids.len(),
            start.elapsed().as_secs_f64()
        );
        Ok(outputs)
    }
}
fn main() -> Result<()> {
    cpu::set_num_threads(1)?;
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let usage = || {
        Error::InvalidArgument(
            "real_vision cnn|plif|denoise train|eval <data_dir> <weights.safetensors>".into(),
        )
    };
    let [task, action, dir, path] = args.as_slice() else {
        return Err(usage());
    };
    let task = match task.to_str() {
        Some("cnn") => Task::Cnn,
        Some("plif") => Task::Plif,
        Some("denoise") => Task::Denoise,
        _ => return Err(usage()),
    };
    let (dir, path) = (Path::new(dir), PathBuf::from(path));
    let mut model = task.model()?;
    let reference = if action == "train" {
        task.train(&mut model, dir)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        model.save_weights(&path)?;
        model.eval();
        Some(no_grad(|| task.evaluate(&model, dir))?)
    } else if action == "eval" {
        None
    } else {
        return Err(usage());
    };
    let mut fresh = task.model()?;
    fresh.load_for_inference(&path)?;
    let scores = no_grad(|| task.evaluate(&fresh, dir))?;
    if let Some(expected) = reference {
        if expected != scores {
            return Err(Error::InvalidArgument(
                "predictions changed after weight reload".into(),
            ));
        }
        println!("reload_exact=true values={}", scores.len());
    }
    Ok(())
}

#[test]
fn denoising_split_and_corruption_are_replayable() -> Result<()> {
    let task = Task::Denoise;
    let (data, a) = task.split(Path::new("."), true)?;
    let (_, b) = task.split(Path::new("."), false)?;
    assert_eq!((a.len(), b.len()), (1274, 319));
    assert!(b.iter().all(|i| !a.contains(i)));
    let sample = || task.batch(&data, &b[..2], &mut Rng::new(2026));
    let (x, y, _) = sample()?;
    assert_ne!(x.data(), y.data());
    assert_eq!(x.data(), sample()?.0.data());
    Ok(())
}
