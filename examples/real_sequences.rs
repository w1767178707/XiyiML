//! Reproduce the four corpus experiments in docs/real-sequences.md.
use std::{env, fs, path::Path, time::Instant};
use xiyiml::{
    Error, Result, Tensor, cpu, loss,
    nn::{
        Embedding, Flatten, Gru, Linear, Lstm, Mamba3, Mamba3Config, Module, ModuleExt,
        RecurrentConfig, Sequential, TransformerConfig, TransformerEncoder,
    },
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

const SEED: u64 = 131;
const ASCII: usize = 96;
const TASKS: [&str; 4] = ["air", "power", "sms", "alice"];

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

fn numbers(line: &str) -> Result<Vec<f64>> {
    line.split_whitespace()
        .map(|s| {
            s.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid("expected finite number"))
        })
        .collect()
}

enum Target {
    Labels(Vec<usize>),
    Growth { y: Tensor, year_ago: Vec<f64> },
}

struct Batch {
    x: Tensor,
    target: Target,
}

impl Batch {
    fn count(&self) -> usize {
        match &self.target {
            Target::Labels(y) => y.len(),
            Target::Growth { year_ago, .. } => year_ago.len(),
        }
    }
    fn output(&self, model: &Sequential) -> Result<Tensor> {
        let y = model.forward(&self.x)?;
        if y.ndim() == 3 {
            y.reshape(&[self.count(), ASCII])
        } else {
            Ok(y)
        }
    }
    fn objective(&self, y: &Tensor) -> Result<Tensor> {
        match &self.target {
            Target::Labels(labels) => loss::cross_entropy(y, labels),
            Target::Growth { y: target, .. } => loss::mse(y, target),
        }
    }
}

// Predict log year-on-year growth. Each forecast uses only earlier observations.
fn passengers(series: &[f64], train: bool) -> Result<Vec<Batch>> {
    if series.len() != 144 || series.iter().any(|&x| !x.is_finite() || x <= 0.) {
        return Err(invalid("expected all 144 monthly observations"));
    }
    let targets: Vec<_> = if train { 24..120 } else { 120..144 }.collect();
    targets
        .chunks(24)
        .map(|dates| {
            let mut x = Vec::new();
            let mut y = Vec::new();
            let mut year_ago = Vec::new();
            for &t in dates {
                for i in t - 12..t {
                    let phase = std::f64::consts::TAU * (i % 12) as f64 / 12.;
                    x.extend([
                        10. * (series[i] / series[i - 12]).ln(),
                        5. * (series[i] / series[i - 1]).ln(),
                        phase.sin(),
                        phase.cos(),
                    ]);
                }
                year_ago.push(series[t - 12]);
                y.push(10. * (series[t] / series[t - 12]).ln());
            }
            Ok(Batch {
                x: Tensor::new(x, [dates.len(), 12, 4])?,
                target: Target::Growth {
                    y: Tensor::new(y, [dates.len(), 1])?,
                    year_ago,
                },
            })
        })
        .collect()
}

fn classification(text: &str, sms: bool, train: bool) -> Result<Vec<Batch>> {
    let mut rows = text.lines().map(numbers).collect::<Result<Vec<_>>>()?;
    let size = match (sms, train) {
        (true, true) => 4513,
        (true, false) => 1061,
        (false, true) => 67,
        (false, false) => 1029,
    };
    if rows.len() != size || rows.iter().any(|r| r.len() != 25) {
        return Err(invalid(
            "wrong split size or row width, rerun prepare_sequences.py",
        ));
    }
    if train {
        Rng::new(SEED).shuffle(&mut rows);
    }
    rows.chunks(if sms { 64 } else { 32 })
        .map(|part| {
            let mut labels = Vec::new();
            let mut features = Vec::new();
            for row in part {
                let label = row[0] - if sms { 0. } else { 1. };
                if !matches!(label, 0. | 1.) {
                    return Err(invalid("expected a binary label"));
                }
                labels.push(label as usize);
                features.extend_from_slice(&row[1..]);
            }
            let x = if sms {
                if features
                    .iter()
                    .any(|v| !(0.0..4096.).contains(v) || v.fract() != 0.)
                {
                    return Err(invalid("invalid word ID"));
                }
                Tensor::from_i64(
                    features.into_iter().map(|v| v as i64).collect(),
                    [part.len(), 24],
                )?
            } else {
                Tensor::new(features, [part.len(), 24, 1])?
            };
            Ok(Batch {
                x,
                target: Target::Labels(labels),
            })
        })
        .collect()
}

fn language(text: &str) -> Result<Vec<Batch>> {
    let ids = text
        .bytes()
        .map(|b| match b {
            b'\n' => Ok(0_i64),
            b' '..=b'~' => Ok(i64::from(b - 31)),
            _ => Err(invalid("unexpected character")),
        })
        .collect::<Result<Vec<_>>>()?;
    if ids.len() < 2 {
        return Err(invalid("empty book split"));
    }
    let mut batches = Vec::new();
    let mut pos = 0;
    while pos + 1 < ids.len() {
        let rest = ids.len() - 1 - pos;
        let steps = rest.min(32);
        let batch = (rest / steps).min(64);
        let end = pos + batch * steps;
        batches.push(Batch {
            x: Tensor::from_i64(ids[pos..end].to_vec(), [batch, steps])?,
            target: Target::Labels(ids[pos + 1..=end].iter().map(|&v| v as usize).collect()),
        });
        pos = end;
    }
    Ok(batches)
}

fn data(root: &Path, task: &str, train: bool) -> Result<Vec<Batch>> {
    if task == "air" {
        return passengers(&numbers(&fs::read_to_string(root.join("air.txt"))?)?, train);
    }
    let split = if train { "train" } else { "test" };
    let text = fs::read_to_string(root.join(format!("{task}-{split}.txt")))?;
    match task {
        "alice" if text.len() == if train { 132658 } else { 11684 } => language(&text),
        "alice" => Err(invalid(
            "unexpected book length, rerun prepare_sequences.py",
        )),
        "power" | "sms" => classification(&text, task == "sms", train),
        _ => Err(invalid("unknown task")),
    }
}

#[derive(Debug)]
struct AddPositions;
impl Module for AddPositions {
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut data = Vec::new();
        for i in 0..24 {
            for j in 0..8 {
                let a = i as f64 / 10000_f64.powf(j as f64 / 8.);
                data.extend([a.sin(), a.cos()]);
            }
        }
        x.add(&Tensor::new(data, [24, 16])?.scale(0.2)?)
    }
}

#[derive(Debug)]
struct MeanReadout;
impl Module for MeanReadout {
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mean_dim(1, false)
    }
}

fn model(task: &str, seed: u64) -> Result<(Sequential, usize, f64)> {
    let rng = &mut Rng::new(seed);
    let net = Sequential::new();
    Ok(match task {
        "air" => (
            net.add(Mamba3::new(
                Mamba3Config {
                    d_state: 4,
                    headdim: 4,
                    ..Mamba3Config::new(4)
                },
                rng,
            )?)
            .add(Flatten::default())
            .add(Linear::new(48, 1, true, rng)?),
            36,
            0.006,
        ),
        "power" => (
            net.add(Gru::new(RecurrentConfig::new(1, 8), rng)?)
                .add(Flatten::default())
                .add(Linear::new(24 * 8, 2, true, rng)?),
            25,
            0.01,
        ),
        "sms" => (
            net.add(Embedding::new(4096, 16, rng)?)
                .add(AddPositions)
                .add(TransformerEncoder::new(
                    TransformerConfig {
                        feedforward_dim: 32,
                        dropout: 0.,
                        ..TransformerConfig::new(16, 2)
                    },
                    1,
                    true,
                    rng,
                )?)
                .add(MeanReadout)
                .add(Linear::new(16, 2, true, rng)?),
            5,
            0.005,
        ),
        "alice" => (
            net.add(Embedding::new(ASCII, 16, rng)?)
                .add(Lstm::new(RecurrentConfig::new(16, 24), rng)?)
                .add(Linear::new(24, ASCII, true, rng)?),
            3,
            0.01,
        ),
        _ => return Err(invalid("unknown task")),
    })
}

fn train(net: &mut Sequential, task: &str, root: &Path, epochs: usize, rate: f64) -> Result<()> {
    let mut batches = data(root, task, true)?;
    let count: usize = batches.iter().map(Batch::count).sum();
    net.train();
    let mut opt = Adam::new(net.trainable_parameters()?, rate)?;
    let mut order = Rng::new(SEED + 1);
    let start = Instant::now();
    for epoch in 1..=epochs {
        order.shuffle(&mut batches);
        let mut total = 0.;
        for batch in &batches {
            opt.zero_grad();
            let loss = batch.objective(&batch.output(net)?)?;
            total += loss.item()? * batch.count() as f64;
            if !total.is_finite() {
                return Err(invalid("training diverged"));
            }
            loss.backward()?;
            opt.step()?;
        }
        if epoch == 1 || epoch == epochs {
            println!(
                "{task} epoch={epoch}/{epochs} train_n={count} loss={:.8}",
                total / count as f64
            );
        }
    }
    println!("{task} train_seconds={:.3}", start.elapsed().as_secs_f64());
    net.eval();
    Ok(())
}

fn outputs(net: &Sequential, batches: &[Batch]) -> Result<Vec<Tensor>> {
    no_grad(|| batches.iter().map(|b| b.output(net)).collect())
}

fn evaluate(task: &str, batches: &[Batch], out: &[Tensor]) -> Result<()> {
    let mut n = 0;
    let (mut correct, mut tp, mut positives, mut predicted) = (0, 0, 0, 0);
    let (mut sum, mut squared, mut baseline) = (0., 0., 0.);
    for (batch, logits) in batches.iter().zip(out) {
        if logits.data().iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite prediction"));
        }
        n += batch.count();
        match &batch.target {
            Target::Labels(labels) => {
                sum += batch.objective(logits)?.item()? * batch.count() as f64;
                for (guess, &truth) in logits.argmax(1)?.into_iter().zip(labels) {
                    correct += usize::from(guess == truth);
                    tp += usize::from(guess == 1 && truth == 1);
                    predicted += usize::from(guess == 1);
                    positives += usize::from(truth == 1);
                }
            }
            Target::Growth { y, year_ago } => {
                for ((p, truth), &base) in logits.data().into_iter().zip(y.data()).zip(year_ago) {
                    let actual = base * (truth / 10.).exp();
                    let delta = base * (p / 10.).exp() - actual;
                    sum += delta.abs();
                    squared += delta * delta;
                    baseline += (base - actual).abs();
                }
            }
        }
    }
    print!("{task} test_n={n} ");
    let n = n as f64;
    match task {
        "air" => println!(
            "mae={:.5} rmse={:.5} seasonal_mae={:.5}",
            sum / n,
            (squared / n).sqrt(),
            baseline / n
        ),
        "alice" => println!(
            "perplexity={:.5} bits_per_character={:.5}",
            (sum / n).exp(),
            sum / n / std::f64::consts::LN_2
        ),
        _ => println!(
            "correct={correct} accuracy={:.6} positive_f1={:.6} tp={tp} actual_pos={positives} predicted_pos={predicted}",
            correct as f64 / n,
            2. * tp as f64 / (predicted + positives).max(1) as f64
        ),
    }
    Ok(())
}

fn experiment(task: &str, root: &Path, fit: bool) -> Result<()> {
    let path = root.join(format!("{task}.safetensors"));
    let test = data(root, task, false)?;
    let before = if fit {
        let (mut net, epochs, rate) = model(task, SEED)?;
        train(&mut net, task, root, epochs, rate)?;
        net.save_weights(&path)?;
        Some(outputs(&net, &test)?)
    } else {
        None
    };
    let (mut net, _, _) = model(task, SEED + 2)?;
    net.load_for_inference(&path)?;
    let start = Instant::now();
    let out = outputs(&net, &test)?;
    println!(
        "{task} inference_ms={:.3}",
        start.elapsed().as_secs_f64() * 1000.
    );
    if let Some(reference) = before {
        for (a, b) in reference.iter().zip(&out) {
            if a.shape() != b.shape()
                || a.data()
                    .iter()
                    .zip(b.data())
                    .any(|(x, y)| x.to_bits() != y.to_bits())
            {
                return Err(invalid("SafeTensors round-trip changed predictions"));
            }
        }
        println!("{task} reloaded=bitwise_identical");
    }
    evaluate(task, &test, &out)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if !(2..=3).contains(&args.len())
        || (args[0] != "train" && args[0] != "eval")
        || args
            .get(2)
            .is_some_and(|t| !TASKS.iter().any(|name| t == *name))
    {
        return Err(invalid("use train|eval <directory> [air|power|sms|alice]"));
    }
    cpu::set_num_threads(1)?;
    for task in TASKS {
        if args.get(2).is_none_or(|t| t == task) {
            experiment(task, Path::new(&args[1]), args[0] == "train")?;
        }
    }
    Ok(())
}
