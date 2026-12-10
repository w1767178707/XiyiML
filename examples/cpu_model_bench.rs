//! End-to-end CPU timings. tools/compare_cpu_models.py runs the paired PyTorch checks.
use std::{env, error::Error, hint::black_box, path::Path, time::Instant};
use xiyiml::{
    DType, Result, Tensor, cpu, loss,
    nn::{
        Conv2d, Conv2dConfig, Flatten, Gru, Linear, MaxPool2d, Module, MultiheadAttention,
        RecurrentConfig, Relu, Sequential,
    },
    no_grad,
    optim::{
        Adam, AdamConfig, Adamax, AdamaxConfig, NAdam, NAdamConfig, Optimizer, RAdam, RAdamConfig,
        Sgd, SgdConfig,
    },
    random::Rng,
    safetensors::{self, SafeTensors},
};

// Integer generation and power-of-two scaling give both frameworks identical initial values.
fn values(count: usize, mut seed: u32, scale: f64) -> Vec<f64> {
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (f64::from(seed >> 8) / 8388608.0 - 1.0) * scale
        })
        .collect()
}

struct Workload {
    model: Sequential,
    x: Tensor,
    y: Tensor,
    optimizer: Box<dyn Optimizer>,
}

impl Workload {
    fn new(
        model_name: &str,
        dtype: DType,
        batch: usize,
        time: usize,
        optimizer: &str,
        epsilon: f64,
    ) -> Result<Self> {
        let mut rng = Rng::new(1);
        let (model, input_shape, output_shape) = match model_name {
            "mlp" => (
                Sequential::new()
                    .add(Linear::new(128, 256, true, &mut rng)?)
                    .add(Relu)
                    .add(Linear::new(256, 32, true, &mut rng)?),
                vec![batch, 128],
                vec![batch, 32],
            ),
            "cnn" => (
                Sequential::new()
                    .add(Conv2d::new(
                        Conv2dConfig {
                            out_channels: 8,
                            padding: [1, 1],
                            ..Default::default()
                        },
                        &mut rng,
                    )?)
                    .add(Relu)
                    .add(MaxPool2d::new([2, 2], [2, 2], [0, 0])?)
                    .add(Flatten::default())
                    .add(Linear::new(512, 16, true, &mut rng)?),
                vec![batch, 1, 16, 16],
                vec![batch, 16],
            ),
            "gru" => (
                Sequential::new()
                    .add(Gru::new(RecurrentConfig::new(16, 24), &mut rng)?)
                    .add(Linear::new(24, 8, true, &mut rng)?),
                vec![batch, time, 16],
                vec![batch, time, 8],
            ),
            "attention" => (
                Sequential::new()
                    .add(MultiheadAttention::new(32, 4, 0.0, &mut rng)?)
                    .add(Linear::new(32, 8, true, &mut rng)?),
                vec![batch, time, 32],
                vec![batch, time, 8],
            ),
            _ => unreachable!("fixed benchmark suite"),
        };
        model.to_dtype(dtype)?;
        for (index, p) in model.parameters().iter().enumerate() {
            p.assign(&values(p.numel(), 500 + index as u32, 0.0625))?;
        }
        let params = model.trainable_parameters()?;
        let lr = 1.0 / 128.0;
        let optimizer: Box<dyn Optimizer> = match optimizer {
            "sgd" => Box::new(Sgd::new(params, lr)?),
            "momentum" | "nesterov" => Box::new(Sgd::with_config(
                params,
                SgdConfig {
                    learning_rate: lr,
                    momentum: 0.9,
                    weight_decay: 0.01,
                    nesterov: optimizer == "nesterov",
                    ..Default::default()
                },
            )?),
            "adam" | "adamw" => Box::new(Adam::with_config(
                params,
                AdamConfig {
                    learning_rate: lr,
                    epsilon,
                    decoupled_weight_decay: optimizer == "adamw",
                    weight_decay: if optimizer == "adamw" { 0.01 } else { 0.0 },
                    ..Default::default()
                },
            )?),
            "adamax" => Box::new(Adamax::with_config(
                params,
                AdamaxConfig {
                    learning_rate: lr,
                    epsilon,
                    ..Default::default()
                },
            )?),
            "radam" => Box::new(RAdam::with_config(
                params,
                RAdamConfig {
                    learning_rate: lr,
                    epsilon,
                    ..Default::default()
                },
            )?),
            "nadam" => Box::new(NAdam::with_config(
                params,
                NAdamConfig {
                    learning_rate: lr,
                    epsilon,
                    ..Default::default()
                },
            )?),
            _ => unreachable!("validated optimizer"),
        };
        Ok(Self {
            model,
            x: Tensor::new_with_dtype(
                values(input_shape.iter().product(), 80, 1.0),
                input_shape,
                dtype,
            )?,
            y: Tensor::new_with_dtype(
                values(output_shape.iter().product(), 81, 1.0),
                output_shape,
                dtype,
            )?,
            optimizer,
        })
    }

    fn step(&mut self, training: bool) -> Result<()> {
        if training {
            self.optimizer.zero_grad();
            loss::mse(&self.model.forward(&self.x)?, &self.y)?.backward()?;
            self.optimizer.step()
        } else {
            black_box(no_grad(|| self.model.forward(&self.x))?);
            Ok(())
        }
    }

    // Capture one independent transition outside every timing interval.
    fn save_reference(&mut self, path: &Path, verify_multiple_steps: bool) -> Result<()> {
        let mut state = SafeTensors::default();
        self.model.eval();
        state
            .tensors
            .insert("inference".into(), no_grad(|| self.model.forward(&self.x))?);
        self.model.train();
        let out = self.model.forward(&self.x)?;
        let objective = loss::mse(&out, &self.y)?;
        objective.backward()?;
        state.tensors.insert("loss".into(), objective.detach());
        for (name, p) in self.model.named_parameters() {
            let g = p.grad().expect("every benchmark parameter participates");
            state.tensors.insert(
                format!("grad.{name}"),
                Tensor::new_with_dtype(g, p.shape(), p.dtype())?,
            );
        }
        self.optimizer.step()?;
        self.model.eval();
        state.tensors.insert(
            "updated_inference".into(),
            no_grad(|| self.model.forward(&self.x))?,
        );
        state.tensors.extend(
            self.model
                .named_parameters()
                .into_iter()
                .map(|(name, p)| (format!("updated.{name}"), p.detach().copy())),
        );
        if verify_multiple_steps {
            self.model.train();
            for _ in 1..8 {
                self.step(true)?;
            }
            for (name, p) in self.model.named_parameters() {
                state.tensors.insert(format!("step8.{name}"), p);
            }
            self.model.eval();
            state.tensors.insert(
                "step8.inference".into(),
                no_grad(|| self.model.forward(&self.x))?,
            );
        }
        safetensors::save(path, &state)
    }
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    let precision = if let Some(i) = args.iter().position(|a| a == "--linear-precision") {
        let policy = match args.get(i + 1).and_then(|v| v.to_str()) {
            Some("f64") => cpu::LinearPrecision::Float64,
            Some("f32") => cpu::LinearPrecision::Float32,
            _ => return Err("expected --linear-precision f64 or f32".into()),
        };
        args.drain(i..i + 2);
        policy
    } else {
        cpu::LinearPrecision::Float64
    };
    cpu::with_linear_precision(precision, || run(args))
}

fn run(mut args: Vec<std::ffi::OsString>) -> std::result::Result<(), Box<dyn Error>> {
    let modes: &[(&str, bool)] = if let Some(i) = args.iter().position(|a| a == "--mode") {
        let modes: &[(&str, bool)] = match args.get(i + 1).and_then(|v| v.to_str()) {
            Some("infer") => &[("infer", false)],
            Some("train") => &[("train", true)],
            Some("both") => &[("infer", false), ("train", true)],
            _ => return Err("expected --mode infer, train or both".into()),
        };
        args.drain(i..i + 2);
        modes
    } else {
        &[("infer", false), ("train", true)]
    };
    let epsilon = if let Some(i) = args.iter().position(|a| a == "--optimizer-epsilon") {
        let value = args
            .get(i + 1)
            .and_then(|v| v.to_str())
            .ok_or("missing epsilon")?
            .parse::<f64>()?;
        if !value.is_finite() || value <= 0.0 {
            return Err("epsilon must be positive and finite".into());
        }
        args.drain(i..i + 2);
        value
    } else {
        1e-8
    };
    let sequence_length = if let Some(i) = args.iter().position(|a| a == "--sequence-length") {
        let n = args
            .get(i + 1)
            .and_then(|v| v.to_str())
            .ok_or("missing sequence length")?
            .parse::<usize>()?;
        if n == 0 {
            return Err("sequence length must be positive".into());
        }
        args.drain(i..i + 2);
        Some(n)
    } else {
        None
    };
    let optimizer = if let Some(i) = args.iter().position(|a| a == "--optimizer") {
        let name = args
            .get(i + 1)
            .and_then(|v| v.to_str())
            .ok_or("missing optimizer")?
            .to_owned();
        if !matches!(
            name.as_str(),
            "sgd" | "momentum" | "nesterov" | "adam" | "adamw" | "adamax" | "radam" | "nadam"
        ) {
            return Err("unsupported optimizer".into());
        }
        args.drain(i..i + 2);
        name
    } else {
        String::from("sgd")
    };
    let dtypes: &[(&str, DType)] = if let Some(i) = args.iter().position(|a| a == "--dtype") {
        let selected: &[(&str, DType)] = match args.get(i + 1).and_then(|v| v.to_str()) {
            Some("f32") => &[("f32", DType::F32)],
            Some("f64") => &[("f64", DType::F64)],
            _ => return Err("expected --dtype f32 or f64".into()),
        };
        args.drain(i..i + 2);
        selected
    } else {
        &[("f32", DType::F32), ("f64", DType::F64)]
    };
    let models: &[&str] = if let Some(i) = args.iter().position(|arg| arg == "--suite") {
        let models: &[&str] = match args.get(i + 1).and_then(|v| v.to_str()) {
            Some("dense") => &["mlp", "cnn"],
            Some("mlp") => &["mlp"],
            Some("cnn") => &["cnn"],
            Some("sequence") => &["gru"],
            Some("attention") => &["attention"],
            Some("all") => &["mlp", "cnn", "gru", "attention"],
            _ => return Err("expected --suite mlp, cnn, dense, sequence, attention or all".into()),
        };
        args.drain(i..i + 2);
        models
    } else {
        &["mlp", "cnn"]
    };
    if sequence_length.is_some() && !models.iter().any(|m| matches!(*m, "attention" | "gru")) {
        return Err("--sequence-length needs a sequence workload".into());
    }
    let batch_override = if let Some(i) = args.iter().position(|arg| arg == "--batch-size") {
        let batch: usize = args
            .get(i + 1)
            .and_then(|v| v.to_str())
            .ok_or("missing batch size")?
            .parse()?;
        if batch == 0 || batch > isize::MAX as usize / (8 * 16 * 16 * size_of::<f64>()) {
            return Err("batch size is empty or overflows the CNN working shape".into());
        }
        args.drain(i..i + 2);
        Some(batch)
    } else {
        None
    };
    if args.len() > 5 {
        return Err(
            "usage: cpu_model_bench [threads [warmup [samples [iterations [reference_dir]]]]] [--mode infer|train|both] [--batch-size N] [--suite mlp|cnn|dense|sequence|attention|all] [--sequence-length N] [--optimizer sgd|momentum|nesterov|adam|adamw|adamax|radam|nadam] [--optimizer-epsilon EPS] [--dtype f32|f64] [--linear-precision f64|f32]"
                .into(),
        );
    }
    let parse = |index: usize, default: usize| -> std::result::Result<usize, Box<dyn Error>> {
        Ok(match args.get(index) {
            Some(v) => v.to_str().ok_or("expected a numeric argument")?.parse()?,
            None => default,
        })
    };
    let (threads, warmup, samples, iterations) =
        (parse(0, 1)?, parse(1, 3)?, parse(2, 9)?, parse(3, 3)?);
    if samples == 0 || iterations == 0 {
        return Err("samples and iterations must be positive".into());
    }
    cpu::set_num_threads(threads)?;
    let policy = if cpu::linear_precision() == cpu::LinearPrecision::Float32 {
        "f32"
    } else {
        "f64"
    };
    for &(dtype_name, dtype) in dtypes {
        for &model_name in models {
            let batch = batch_override.unwrap_or(if model_name == "mlp" { 64 } else { 8 });
            let time = match model_name {
                "gru" => sequence_length.unwrap_or(12),
                "attention" => sequence_length.unwrap_or(16),
                _ => 0,
            };
            // Check products before generating inputs or a quadratic attention score matrix.
            let largest = if model_name == "attention" {
                batch
                    .checked_mul(time)
                    .and_then(|n| n.checked_mul(time.max(32)))
                    .and_then(|n| n.checked_mul(4))
            } else {
                batch
                    .checked_mul(time.max(1))
                    .and_then(|n| n.checked_mul(256))
            };
            if largest.is_none_or(|n| n > isize::MAX as usize / size_of::<f64>()) {
                return Err("benchmark working shape overflows".into());
            }
            if let Some(dir) = args.get(4) {
                Workload::new(model_name, dtype, batch, time, &optimizer, epsilon)?
                    .save_reference(
                        &Path::new(dir).join(format!("{model_name}-{dtype_name}.safetensors")),
                        optimizer != "sgd",
                    )?;
            }
            for &(mode, training) in modes {
                let workload = || -> Result<Workload> {
                    let mut w = Workload::new(model_name, dtype, batch, time, &optimizer, epsilon)?;
                    if training {
                        w.model.train();
                    } else {
                        w.model.eval();
                    }
                    Ok(w)
                };
                let mut warm = workload()?;
                for _ in 0..warmup {
                    warm.step(training)?;
                }
                drop(warm);
                let mut measured = workload()?;
                let mut sample_ms = Vec::with_capacity(samples);
                for _ in 0..samples {
                    let start = Instant::now();
                    for _ in 0..iterations {
                        measured.step(training)?;
                    }
                    sample_ms.push(start.elapsed().as_secs_f64() * 1000.0 / iterations as f64);
                }
                println!(
                    r#"{{"version":"{}","model":"{model_name}","mode":"{mode}","dtype":"{dtype_name}","optimizer":"{optimizer}","optimizer_epsilon":{epsilon},"sequence_length":{time},"linear_precision":"{policy}","threads":{threads},"batch":{batch},"sample_ms":{sample_ms:?}}}"#,
                    env!("CARGO_PKG_VERSION")
                );
            }
        }
    }
    Ok(())
}
