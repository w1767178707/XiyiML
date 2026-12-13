//! Complete UCI datasets with training-only feature statistics and grouped splits.
#[path = "real_tabular/cells.rs"]
mod cells;
use std::{collections::BTreeMap, env, fs, path::Path, time::Instant};
use xiyiml::{
    Error, Result, Tensor, cpu, loss,
    nn::{Linear, Module, ModuleExt, Relu, Sequential},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Task {
    Airfoil,
    Seeds,
    Skin,
}
struct Data {
    rows: Vec<Vec<f64>>,
    train: Vec<usize>,
    test: Vec<usize>,
    mean: f64,
    scale: f64,
    width: usize,
    classes: usize,
}

fn invalid(msg: &str) -> Error {
    Error::InvalidArgument(msg.into())
}
fn split(rows: &[Vec<f64>], task: Task) -> (Vec<usize>, Vec<usize>) {
    let mut groups = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        let start = usize::from(task == Task::Airfoil);
        let key = r[start..r.len() - 1]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        groups.entry(key).or_insert_with(Vec::new).push(i);
    }
    let mut groups = groups.into_values().collect::<Vec<_>>();
    Rng::new(420).shuffle(&mut groups);
    let test = groups.split_off(groups.len() * 4 / 5);
    (
        groups.into_iter().flatten().collect(),
        test.into_iter().flatten().collect(),
    )
}
impl Data {
    fn load(dir: &Path, task: Task) -> Result<Self> {
        let (file, n, width, classes) = match task {
            Task::Airfoil => ("airfoil.txt", 1503, 5, 1),
            Task::Seeds => ("seeds.txt", 210, 7, 3),
            Task::Skin => ("skin.txt", 245057, 3, 2),
        };
        let mut rows = Vec::with_capacity(n);
        for line in fs::read_to_string(dir.join(file))?.lines() {
            let mut row = line
                .split_whitespace()
                .map(|s| s.parse::<f64>().map_err(|_| invalid("bad number")))
                .collect::<Result<Vec<_>>>()?;
            if row.len() != width + 1 || row.iter().any(|x| !x.is_finite()) {
                return Err(invalid("bad dimensions or nonfinite data"));
            }
            if classes > 1 {
                row[width] -= 1.;
                if !(0.0..classes as f64).contains(&row[width]) || row[width].fract() != 0. {
                    return Err(invalid("bad class index"));
                }
            }
            if task == Task::Airfoil {
                for j in [0, 4] {
                    if row[j] <= 0. {
                        return Err(invalid("expected positive frequency and displacement"));
                    }
                    row[j] = row[j].ln();
                }
            }
            rows.push(row);
        }
        if rows.len() != n {
            return Err(invalid("expected complete UCI dataset"));
        }
        let (train, test) = split(&rows, task);
        if train.is_empty() || test.is_empty() {
            return Err(invalid("empty partition"));
        }
        let (mut mean, mut scale) = (0., 1.);
        for j in 0..width + usize::from(classes == 1) {
            let mu = train.iter().map(|&i| rows[i][j]).sum::<f64>() / train.len() as f64;
            let sigma = (train
                .iter()
                .map(|&i| (rows[i][j] - mu).powi(2))
                .sum::<f64>()
                / train.len() as f64)
                .sqrt()
                .max(1e-10);
            if j == width {
                (mean, scale) = (mu, sigma);
            }
            for row in &mut rows {
                row[j] = (row[j] - mu) / sigma;
            }
        }
        Ok(Self {
            rows,
            train,
            test,
            mean,
            scale,
            width,
            classes,
        })
    }
    fn x(&self, ids: &[usize]) -> Result<Tensor> {
        Tensor::new(
            ids.iter()
                .flat_map(|&i| self.rows[i][..self.width].iter().copied())
                .collect(),
            [ids.len(), self.width],
        )
    }
    fn targets(&self, ids: &[usize]) -> Vec<f64> {
        ids.iter().map(|&i| self.rows[i][self.width]).collect()
    }
    fn network(&self) -> Result<Sequential> {
        let mut rng = Rng::new(211);
        Ok(Sequential::new()
            .add(Linear::new(self.width, 32, true, &mut rng)?)
            .add(Relu)
            .add(Linear::new(32, 16, true, &mut rng)?)
            .add(Relu)
            .add(Linear::new(16, self.classes, true, &mut rng)?))
    }
    fn train(&self, model: &Sequential, task: Task) -> Result<()> {
        let (epochs, batch) = match task {
            Task::Airfoil => (100, 64),
            Task::Seeds => (60, 32),
            Task::Skin => (5, 512),
        };
        let mut rng = Rng::new(104);
        let mut order = self.train.clone();
        let mut opt = Adam::new(model.trainable_parameters()?, 0.005)?;
        let start = Instant::now();
        for epoch in 1..=epochs {
            rng.shuffle(&mut order);
            let mut total = 0.;
            for ids in order.chunks(batch) {
                opt.zero_grad();
                let pred = model.forward(&self.x(ids)?)?;
                let y = self.targets(ids);
                let error = if self.classes == 1 {
                    loss::mse(&pred, &Tensor::new(y, [ids.len(), 1])?)?
                } else {
                    loss::cross_entropy(
                        &pred,
                        &y.into_iter().map(|x| x as usize).collect::<Vec<_>>(),
                    )?
                };
                total += error.item()? * ids.len() as f64;
                error.backward()?;
                opt.step()?;
            }
            if !total.is_finite() {
                return Err(invalid("nonfinite loss"));
            }
            if epoch == 1 || epoch == epochs {
                println!(
                    "task={task:?} train={} epoch={epoch} loss={:.7} elapsed_s={:.3}",
                    order.len(),
                    total / order.len() as f64,
                    start.elapsed().as_secs_f64()
                );
            }
        }
        Ok(())
    }
    fn evaluate(&self, model: &Sequential) -> Result<Vec<f64>> {
        let now = Instant::now();
        let mut scores = Vec::new();
        for ids in self.test.chunks(512) {
            scores.extend(model.forward(&self.x(ids)?)?.data());
        }
        if !scores.iter().all(|v| v.is_finite()) {
            return Err(invalid("nonfinite prediction"));
        }
        let y = self.targets(&self.test);
        let n = y.len() as f64;
        if self.classes == 1 {
            let diff = scores
                .iter()
                .zip(&y)
                .map(|(z, t)| (z - t) * self.scale)
                .collect::<Vec<_>>();
            let mae = diff.iter().map(|v| v.abs()).sum::<f64>() / n;
            let rmse = (diff.iter().map(|v| v * v).sum::<f64>() / n).sqrt();
            let base = (y.iter().map(|v| v * v).sum::<f64>() / n).sqrt() * self.scale;
            println!(
                "test={} train_mean={:.4} baseline_rmse={base:.5} mae={mae:.5} rmse={rmse:.5} eval_s={:.5}",
                y.len(),
                self.mean,
                now.elapsed().as_secs_f64()
            );
        } else {
            let mut counts = vec![[0usize; 3]; self.classes];
            let mut correct = 0;
            for (logits, t) in scores.chunks_exact(self.classes).zip(y) {
                let p = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let t = t as usize;
                if p == t {
                    correct += 1;
                    counts[t][0] += 1;
                } else {
                    counts[p][1] += 1;
                    counts[t][2] += 1;
                }
            }
            let f1 = counts
                .iter()
                .map(|&[tp, fp, neg]| (2 * tp) as f64 / (2 * tp + fp + neg).max(1) as f64)
                .sum::<f64>()
                / self.classes as f64;
            println!(
                "test={} correct={correct} accuracy={:.6} macro_f1={f1:.6} eval_s={:.5}",
                self.test.len(),
                correct as f64 / n,
                now.elapsed().as_secs_f64()
            );
        }
        Ok(scores)
    }
}
fn main() -> Result<()> {
    cpu::set_num_threads(1)?;
    let argv = env::args_os().skip(1).collect::<Vec<_>>();
    let usage = || {
        invalid(
            "real_tabular airfoil|seeds|skin|cells train|eval <data_dir> <weights.safetensors or cell directory>",
        )
    };
    let [name, action, dir, path] = argv.as_slice() else {
        return Err(usage());
    };
    if name == "cells" && (action == "train" || action == "eval") {
        return cells::run(Path::new(dir), Path::new(path), action == "train");
    }
    let task = match name.to_str() {
        Some("seeds") => Task::Seeds,
        Some("airfoil") => Task::Airfoil,
        Some("skin") => Task::Skin,
        _ => return Err(usage()),
    };
    let d = Data::load(Path::new(dir), task)?;
    let mut net = d.network()?;
    let pred = if action == "train" {
        d.train(&net, task)?;
        if let Some(parent) = Path::new(path).parent() {
            fs::create_dir_all(parent)?;
        }
        net.save_weights(path)?;
        net.eval();
        Some(no_grad(|| d.evaluate(&net))?)
    } else if action == "eval" {
        None
    } else {
        return Err(usage());
    };
    let mut loaded = d.network()?;
    loaded.load_for_inference(path)?;
    let out = no_grad(|| d.evaluate(&loaded))?;
    if let Some(expected) = pred {
        if expected != out {
            return Err(invalid("reload mismatch"));
        }
        println!("reload_exact=true values={}", out.len());
    }
    Ok(())
}

#[test]
fn grouped_holdout_keeps_repeated_measurements_together() {
    for task in [Task::Airfoil, Task::Skin] {
        let rows = (0..100)
            .map(|i| {
                vec![
                    if task == Task::Skin { 0. } else { i as f64 },
                    (i % 10) as f64,
                    (i % 3) as f64,
                ]
            })
            .collect::<Vec<_>>();
        let (a, b) = split(&rows, task);
        assert_eq!((a.len(), b.len()), (80, 20));
        assert!(a.iter().all(|i| b.iter().all(|j| i % 10 != j % 10)));
        assert_eq!((a, b), split(&rows, task));
    }
}
