//! Train on the bundled SEMEION digits. Export and reload on CPU.
use std::{env, path::PathBuf, time::Instant};
use xiyiml::{
    DType, Error, Result, Tensor, cpu,
    datasets::semeion,
    nn::{Linear, Module},
    no_grad,
    random::Rng,
    safetensors,
};
use xiyiml_gpu::{Gpu, GpuMlp, GpuSamples};

#[derive(Debug)]
struct Digits([Linear; 2]);

impl Digits {
    fn new(seed: u64) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let net = Self([
            Linear::new(256, 256, true, &mut rng)?,
            Linear::new(256, 10, true, &mut rng)?,
        ]);
        net.to_dtype(DType::F32)?;
        Ok(net)
    }
}

impl Module for Digits {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.0[1].forward(&self.0[0].forward_relu(input)?)
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.0.iter().flat_map(Module::parameters).collect()
    }
}

fn main() -> Result<()> {
    let path = PathBuf::from(
        env::args_os()
            .nth(1)
            .unwrap_or_else(|| "digits-gpu.safetensors".into()),
    );
    if path.exists() {
        return Err(Error::InvalidArgument(format!(
            "choose a new output path, {} exists",
            path.display()
        )));
    }
    let data = semeion()?;
    let mut ids: Vec<usize> = (0..data.len()).collect();
    Rng::new(429).shuffle(&mut ids);
    let test = ids.split_off(1274);
    let gpu = Gpu::new()?;
    let model = Digits::new(731)?;
    let mut net = GpuMlp::from_cpu(&gpu, &model.0.each_ref())?;
    let mut order = Rng::new(894);
    let start = Instant::now();
    let samples = GpuSamples::from_images(&gpu, &data)?;
    for epoch in 1..=30 {
        order.shuffle(&mut ids);
        let loss = net.train_epoch(&samples, &ids, 128, 0.15)?;
        if epoch == 1 || epoch % 10 == 0 {
            println!("epoch={epoch} loss={loss:.6}");
        }
    }
    let elapsed = start.elapsed();
    let (x, labels) = data.batch(&test)?;
    let x = x.reshape(&[test.len(), 256])?;
    let logits = net.predict_batches(&samples, &test, 128)?.to_cpu()?;
    let preds = logits.argmax(1)?;
    let correct = preds.iter().zip(&labels).filter(|(a, b)| a == b).count();

    net.copy_to(&model.0.each_ref())?;
    safetensors::save_model(&path, &model, Default::default())?;
    let restored = Digits::new(0)?;
    safetensors::load_model(&path, &restored)?;
    let output = cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        no_grad(|| restored.forward(&x))
    })?;
    assert_eq!(preds, output.argmax(1)?);
    let error = logits
        .data()
        .into_iter()
        .zip(output.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!(error < 1e-4);
    println!(
        "{} train={} train_s={:.3} test={correct}/{} accuracy={:.2}% reload_max_abs={error:.3e} saved={}",
        gpu.name(),
        ids.len(),
        elapsed.as_secs_f64(),
        test.len(),
        100. * correct as f64 / test.len() as f64,
        path.display()
    );
    Ok(())
}
