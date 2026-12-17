//! End-to-end F32 comparison on the full Fashion-MNIST split.
use std::{env, path::Path, time::Instant};
use xiyiml::{
    DType, Error, Result, Tensor, cpu,
    datasets::{ImageDataset, load_mnist_idx},
    loss,
    nn::{Linear, Module},
    no_grad,
    optim::{Adam, AdamConfig, Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuAdam, GpuMlp, GpuSamples};

const BATCH: usize = 512;
const LR: f32 = 0.1;

fn split(root: &Path, name: &str, len: usize) -> Result<ImageDataset> {
    let data = load_mnist_idx(
        root.join(format!("{name}-images-idx3-ubyte")),
        root.join(format!("{name}-labels-idx1-ubyte")),
    )?;
    if data.dimensions() != (28, 28) || data.len() != len {
        return Err(Error::InvalidShape(
            "expected full Fashion-MNIST IDX files".into(),
        ));
    }
    Ok(data)
}

fn batches(
    data: &ImageDataset,
    indices: &[usize],
    mut run: impl FnMut(&Tensor, &[usize]) -> Result<()>,
) -> Result<()> {
    for group in indices.chunks(BATCH) {
        let (images, labels) = data.batch(group)?;
        run(&images.reshape(&[group.len(), 784])?, &labels)?;
    }
    Ok(())
}

fn train(
    data: &ImageDataset,
    mut step: impl FnMut(&Tensor, &[usize]) -> Result<f64>,
) -> Result<(f64, f64)> {
    let mut ids = (0..data.len()).collect::<Vec<_>>();
    let mut order = Rng::new(894);
    let mut mean = 0.;
    let start = Instant::now();
    for _ in 0..3 {
        order.shuffle(&mut ids);
        let mut total = 0.;
        batches(data, &ids, |x, y| {
            total += step(x, y)? * y.len() as f64;
            Ok(())
        })?;
        mean = total / data.len() as f64;
        if !mean.is_finite() {
            return Err(Error::InvalidArgument("nonfinite training loss".into()));
        }
    }
    Ok((start.elapsed().as_secs_f64(), mean))
}

fn evaluate(
    data: &ImageDataset,
    mut predict: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<(f64, usize)> {
    let ids = (0..data.len()).collect::<Vec<_>>();
    let mut correct = 0;
    let start = Instant::now();
    batches(data, &ids, |x, y| {
        let pred = predict(x)?.argmax(1)?;
        correct += pred.iter().zip(y).filter(|(a, b)| a == b).count();
        Ok(())
    })?;
    Ok((start.elapsed().as_secs_f64(), correct))
}

enum Trainer {
    Sgd(GpuMlp),
    AdamW(GpuAdam),
}

impl Trainer {
    fn model(&self) -> &GpuMlp {
        match self {
            Self::Sgd(net) => net,
            Self::AdamW(opt) => opt.model(),
        }
    }

    fn step(&mut self, x: &Tensor, labels: &[usize]) -> Result<f64> {
        match self {
            Self::Sgd(net) => net.train_batch(x, labels, LR),
            Self::AdamW(opt) => opt.train_batch(x, labels),
        }
    }

    fn epoch(&mut self, data: &GpuSamples, ids: &[usize]) -> Result<f64> {
        match self {
            Self::Sgd(net) => net.train_epoch(data, ids, BATCH, LR),
            Self::AdamW(opt) => opt.train_epoch(data, ids, BATCH),
        }
    }
}

fn compare(root: &Path, optimizer: &str) -> Result<()> {
    let cfg = match optimizer {
        "sgd" => None,
        "adamw" => Some(AdamConfig {
            decoupled_weight_decay: true,
            weight_decay: 0.01,
            ..Default::default()
        }),
        _ => return Err(Error::InvalidArgument("expected sgd or adamw".into())),
    };
    let training = split(root, "train", 60_000)?;
    let test = split(root, "t10k", 10_000)?;
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(731);
    let layers = [
        Linear::new(784, 512, true, &mut rng)?,
        Linear::new(512, 10, true, &mut rng)?,
    ];
    for layer in &layers {
        layer.to_dtype(DType::F32)?;
    }
    let make = || -> Result<Trainer> {
        let model = GpuMlp::from_cpu(&gpu, &layers.each_ref())?;
        Ok(match &cfg {
            None => Trainer::Sgd(model),
            Some(c) => Trainer::AdamW(GpuAdam::new(model, c.clone())?),
        })
    };
    let mut net = make()?;
    let mut resident = make()?;
    let params = layers.iter().flat_map(Module::parameters).collect();
    let mut opt: Box<dyn Optimizer> = match cfg {
        None => Box::new(Sgd::new(params, f64::from(LR))?),
        Some(c) => Box::new(Adam::with_config(params, c)?),
    };
    let forward = |x: &Tensor| layers[1].forward(&layers[0].forward_relu(x)?);
    let predict = |x: &Tensor| no_grad(|| forward(x));
    println!(
        "{} CPU threads={} batch={BATCH} epochs=3 train=60000 test=10000 optimizer={optimizer}",
        gpu.name(),
        cpu::num_threads()
    );
    let (cpu_train, cpu_loss) = train(&training, |x, y| {
        opt.zero_grad();
        let cost = loss::cross_entropy(&forward(x)?, y)?;
        cost.backward()?;
        opt.step()?;
        cost.item()
    })?;
    let (cpu_eval, cpu_correct) = evaluate(&test, predict)?;
    let (gpu_train, gpu_loss) = train(&training, |x, y| net.step(x, y))?;
    let (gpu_eval, gpu_correct) = evaluate(&test, |x| net.model().predict(x))?;
    let mut ids = (0..training.len()).collect::<Vec<_>>();
    let mut order = Rng::new(894);
    let start = Instant::now();
    let data = GpuSamples::from_images(&gpu, &training)?;
    let mut mean = 0.;
    for _ in 0..3 {
        order.shuffle(&mut ids);
        mean = resident.epoch(&data, &ids)?;
    }
    let rt = start.elapsed().as_secs_f64();
    let indices = (0..test.len()).collect::<Vec<_>>();
    let start = Instant::now();
    let test_set = GpuSamples::from_images(&gpu, &test)?;
    let logits = resident
        .model()
        .predict_batches(&test_set, &indices, BATCH)?
        .to_cpu()?;
    let correct = logits
        .argmax(1)?
        .iter()
        .zip(test.as_bytes().1)
        .filter(|(a, b)| **a == usize::from(**b))
        .count();
    let re = start.elapsed().as_secs_f64();
    let stream = net
        .model()
        .predict_batches(&test_set, &indices, BATCH)?
        .to_cpu()?;
    if logits.data_f32_bits()? != stream.data_f32_bits()?
        || mean != gpu_loss
        || correct != gpu_correct
    {
        return Err(Error::InvalidArgument("GPU batch paths disagree".into()));
    }
    println!(
        "CPU train_s={cpu_train:.4} eval_s={cpu_eval:.4} final_loss={cpu_loss:.7} correct={cpu_correct}/10000"
    );
    println!(
        "GPU train_s={gpu_train:.4} eval_s={gpu_eval:.4} final_loss={gpu_loss:.7} correct={gpu_correct}/10000"
    );
    println!(
        "train_speedup={:.2}x eval_speedup={:.2}x",
        cpu_train / gpu_train,
        cpu_eval / gpu_eval
    );
    println!(
        "resident train_s={rt:.4} eval_s={re:.4} final_loss={mean:.7} correct={correct}/10000"
    );
    println!(
        "resident_train_speedup={:.2}x resident_eval_speedup={:.2}x",
        cpu_train / rt,
        cpu_eval / re
    );
    Ok(())
}

fn main() -> Result<()> {
    let folder = env::args_os()
        .nth(1)
        .unwrap_or_else(|| "data/fashion".into());
    let optimizer = env::args_os().nth(2).unwrap_or_else(|| "sgd".into());
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        compare(Path::new(&folder), &optimizer.to_string_lossy())
    })
}
