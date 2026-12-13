//! Train and reload IF, PLIF and LIF networks on full, non-synthetic datasets.
#![forbid(unsafe_code)]
use std::{path::Path, time::Instant};
use xiyiml::{
    DType, Error, Result, Tensor, cpu, datasets, loss,
    nn::{Flatten, Linear, Module, ModuleExt, Sequential},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    snn::{
        Neuron, NeuronConfig, SpikingLayer,
        events::{AuditoryBinning, AuditoryDataset, AuditoryFormat},
    },
};

const SEED: u64 = 42;
const BATCH: usize = 64;
const DAYS: usize = 14;
const TRAIN_DAYS: usize = 8 * 365;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Task {
    Semeion,
    Shd,
    Weather,
}

impl Task {
    fn name(self) -> &'static str {
        match self {
            Self::Semeion => "semeion",
            Self::Shd => "shd",
            Self::Weather => "weather",
        }
    }
    fn epochs(self) -> usize {
        match self {
            Self::Semeion => 20,
            Self::Shd => 12,
            Self::Weather => 15,
        }
    }
    fn model(self, seed: u64) -> Result<Sequential> {
        let cfg = NeuronConfig {
            threshold: 0.5,
            ..Default::default()
        };
        let (steps, features, hidden, outputs, cell) = match self {
            Self::Semeion => (4, 64, 96, 10, Neuron::integrate_and_fire(cfg)?),
            Self::Shd => (
                12,
                70,
                96,
                20,
                Neuron::parametric_lif(2.5, false, cfg, DType::F32)?,
            ),
            Self::Weather => (DAYS, 3, 32, 1, Neuron::lif(2., false, cfg)?),
        };
        let mut rng = Rng::new(seed);
        let net = Sequential::new()
            .add(Linear::new(features, hidden, true, &mut rng)?)
            .add(SpikingLayer::sequence(cell))
            .add(Flatten::default())
            .add(Linear::new(steps * hidden, outputs, true, &mut rng)?);
        net.to_dtype(DType::F32)?;
        Ok(net)
    }
}

struct Samples {
    x: Tensor,
    y: Vec<f64>,
    split: usize,
    scale: f64,
    baseline: f64,
}
fn invalid(msg: &str) -> Error {
    Error::InvalidArgument(msg.into())
}

fn semeion() -> Result<Samples> {
    let ds = datasets::semeion()?;
    let mut indices = (0..ds.len()).collect::<Vec<_>>();
    Rng::new(17).shuffle(&mut indices);
    let (images, labels) = ds.batch(&indices)?;
    Ok(Samples {
        x: images.reshape(&[ds.len(), 4, 64])?,
        y: labels.into_iter().map(|x| x as f64).collect(),
        split: ds.len() * 4 / 5,
        scale: 1.,
        baseline: 0.,
    })
}

fn shd(root: &Path) -> Result<Samples> {
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for (split, n) in [("train", 8156), ("test", 2264)] {
        let ds = AuditoryDataset::open(
            root.join(format!("shd_{split}.h5")),
            AuditoryFormat::SpikingHeidelbergDigits,
        )?;
        if ds.len() != n {
            return Err(invalid("expected complete SHD train and test files"));
        }
        for i in 0..ds.len() {
            let (event, label) = ds.get(i)?;
            let frames = event.frames(AuditoryBinning::Time(12), DType::F32)?.data();
            rows.extend(
                frames
                    .as_chunks::<10>()
                    .0
                    .iter()
                    .map(|b| b.iter().sum::<f64>().ln_1p() as f32),
            );
            labels.push(label as f64);
        }
    }
    Ok(Samples {
        x: Tensor::from_f32_values(rows, vec![labels.len(), 12, 70])?,
        y: labels,
        split: 8156,
        scale: 1.,
        baseline: 0.,
    })
}

fn weather(root: &Path) -> Result<Samples> {
    let csv = std::fs::read_to_string(root.join("daily-min-temperatures.csv"))?;
    let temps = csv
        .lines()
        .skip(1)
        .map(|s| {
            s.split_once(',')
                .and_then(|(_, x)| x.parse::<f64>().ok())
                .filter(|x| x.is_finite())
                .ok_or_else(|| invalid("invalid temperature"))
        })
        .collect::<Result<Vec<_>>>()?;
    windows(&temps)
}

fn windows(temps: &[f64]) -> Result<Samples> {
    if temps.len() != 3650 {
        return Err(invalid("expected 3650 Melbourne observations"));
    }
    let mean = temps[..TRAIN_DAYS].iter().sum::<f64>() / TRAIN_DAYS as f64;
    let scale = (temps[..TRAIN_DAYS]
        .iter()
        .map(|&x| (x - mean).powi(2))
        .sum::<f64>()
        / TRAIN_DAYS as f64)
        .sqrt();
    if scale <= 0. || !scale.is_finite() {
        return Err(invalid("invalid training temperature variance"));
    }
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut baseline = 0.;
    for t in DAYS..temps.len() {
        for (offset, &value) in temps[t - DAYS..t].iter().enumerate() {
            let j = t - DAYS + offset;
            let phase = std::f64::consts::TAU * (j % 365) as f64 / 365.;
            x.extend([(value - mean) / scale, phase.sin(), phase.cos()]);
        }
        y.push((temps[t] - mean) / scale);
        if t >= TRAIN_DAYS {
            baseline += (temps[t] - temps[t - 1]).abs();
        }
    }
    Ok(Samples {
        x: Tensor::new_with_dtype(x, [y.len(), DAYS, 3], DType::F32)?,
        y,
        split: TRAIN_DAYS - DAYS,
        scale,
        baseline: baseline / (temps.len() - TRAIN_DAYS) as f64,
    })
}

fn evaluate(net: &Sequential, data: &Samples) -> Result<Vec<f64>> {
    no_grad(|| {
        let mut values = Vec::new();
        for start in (data.split..data.y.len()).step_by(BATCH) {
            let x = data.x.narrow(0, start, BATCH.min(data.y.len() - start))?;
            values.extend(net.forward(&x)?.data());
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(invalid("nonfinite predictions"));
        }
        Ok(values)
    })
}

fn run(task: Task, root: &Path, output: &Path, reload_only: bool) -> Result<()> {
    let name = task.name();
    let file = output.join(format!("{name}.safetensors"));
    let timer = Instant::now();
    let data = match task {
        Task::Semeion => semeion()?,
        Task::Shd => shd(root)?,
        Task::Weather => weather(root)?,
    };
    let test = &data.y[data.split..];
    println!(
        "{name} train={} test={} seed={SEED} batch={BATCH} load_s={:.3}",
        data.split,
        test.len(),
        timer.elapsed().as_secs_f64()
    );
    let mut reference = None;
    if !reload_only {
        std::fs::create_dir_all(output)?;
        let mut net = task.model(SEED)?;
        let mut opt = Adam::new(
            net.trainable_parameters()?,
            if task == Task::Weather { 0.002 } else { 0.004 },
        )?;
        let mut rng = Rng::new(SEED);
        let mut ids = (0..data.split).collect::<Vec<_>>();
        let timer = Instant::now();
        for epoch in 1..=task.epochs() {
            rng.shuffle(&mut ids);
            let mut total = 0.;
            for b in ids.chunks(BATCH) {
                opt.zero_grad();
                let prediction = net.forward(&data.x.index_select(0, b)?)?;
                let value = if task == Task::Weather {
                    let y = Tensor::new_with_dtype(
                        b.iter().map(|&i| data.y[i]).collect(),
                        [b.len(), 1],
                        DType::F32,
                    )?;
                    loss::mse(&prediction, &y)?
                } else {
                    let labels = b.iter().map(|&i| data.y[i] as usize).collect::<Vec<_>>();
                    loss::cross_entropy(&prediction, &labels)?
                };
                total += value.item()? * b.len() as f64;
                value.backward()?;
                opt.step()?;
            }
            println!("{name} epoch={epoch} loss={:.8}", total / data.split as f64);
        }
        println!("{name} train_s={:.3}", timer.elapsed().as_secs_f64());
        net.eval();
        net.save_weights(&file)?;
        reference = Some(evaluate(&net, &data)?);
    }
    let mut restored = task.model(SEED + 1)?;
    restored.load_for_inference(&file)?;
    let timer = Instant::now();
    let values = evaluate(&restored, &data)?;
    let duration = timer.elapsed().as_secs_f64();
    if let Some(reference) = reference {
        if values != reference {
            return Err(invalid("reload changed predictions"));
        }
        println!("{name} reload_exact=true");
    }
    if task == Task::Weather {
        let residuals = values
            .iter()
            .zip(test)
            .map(|(a, b)| (a - b) * data.scale)
            .collect::<Vec<_>>();
        let mae = residuals.iter().map(|x| x.abs()).sum::<f64>() / test.len() as f64;
        let rmse = (residuals.iter().map(|x| x * x).sum::<f64>() / test.len() as f64).sqrt();
        println!(
            "{name} mae_c={mae:.6} rmse_c={rmse:.6} persistence_mae_c={:.6} eval_s={duration:.4}",
            data.baseline
        );
    } else {
        let output = Tensor::new(
            values,
            [test.len(), if task == Task::Shd { 20 } else { 10 }],
        )?;
        let correct = output
            .argmax(1)?
            .iter()
            .zip(test)
            .filter(|(p, y)| **p == **y as usize)
            .count();
        println!(
            "{name} correct={correct}/{} accuracy={:.6} eval_s={duration:.4}",
            test.len(),
            correct as f64 / test.len() as f64
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    cpu::set_num_threads(1)?;
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let usage = || invalid("real_spikes <all|shd|semeion|weather> <data-dir> <output-dir> [eval]");
    if !(3..=4).contains(&args.len()) || args.get(3).is_some_and(|s| s != "eval") {
        return Err(usage());
    }
    let tasks = match args[0].to_str() {
        Some("all") => &[Task::Semeion, Task::Weather, Task::Shd][..],
        Some("shd") => &[Task::Shd],
        Some("semeion") => &[Task::Semeion],
        Some("weather") => &[Task::Weather],
        _ => return Err(usage()),
    };
    for &task in tasks {
        run(
            task,
            Path::new(&args[1]),
            Path::new(&args[2]),
            args.len() == 4,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn holdout_values_cannot_change_training_or_their_own_inputs() -> Result<()> {
        let mut values = (0..3650).map(|i| (i % 21) as f64).collect::<Vec<_>>();
        let a = windows(&values)?;
        values[TRAIN_DAYS] += 100.;
        let b = windows(&values)?;
        assert_eq!(a.split, 2906);
        assert_eq!(a.scale, b.scale);
        assert_eq!(
            a.x.narrow(0, 0, a.split + 1)?.data(),
            b.x.narrow(0, 0, b.split + 1)?.data()
        );
        assert_ne!(a.y[a.split], b.y[b.split]);
        assert!(windows(&values[..3649]).is_err());
        Ok(())
    }
    #[test]
    fn all_networks_backpropagate_to_the_input_projection() -> Result<()> {
        for (task, steps, width, outputs) in [
            (Task::Semeion, 4, 64, 10),
            (Task::Weather, DAYS, 3, 1),
            (Task::Shd, 12, 70, 20),
        ] {
            let model = task.model(SEED)?;
            let y = model.forward(&Tensor::full(&[2, steps, width], 0.5, DType::F32)?)?;
            assert_eq!(y.shape(), [2, outputs]);
            y.sum()?.backward()?;
            for p in model.trainable_parameters()? {
                assert!(p.grad().unwrap().iter().all(|x| x.is_finite()));
            }
        }
        Ok(())
    }
}
