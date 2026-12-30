//! Train a two-output linear map with a user-selected CUDA BF16 worker.
use xiyiml::{DType, Tensor};
use xiyiml_gpu::NativeBf16Linear;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let worker = std::env::args_os()
        .nth(1)
        .or_else(|| std::env::var_os("XIYIML_BF16_WORKER"))
        .ok_or("provide the worker path built with tools/build_native_bf16.py")?;
    // 33 examples with two features. No manual padding is required.
    let mut data = Vec::new();
    let mut labels = Vec::new();
    for i in 0..33 {
        let a = (i as f64 - 16.) / 16.;
        let b = (i % 5) as f64 * 0.5 - 1.;
        data.extend([a, b]);
        labels.extend([a + b, 2. * a - b]);
    }
    let x = Tensor::new_with_dtype(data, [33, 2], DType::F32)?;
    let target = Tensor::new_with_dtype(labels, [33, 2], DType::F32)?;
    let weights = Tensor::full(&[2, 2], 0., DType::F32)?;
    let mut layer = NativeBf16Linear::new(worker, &weights)?;
    layer.bind(&x, &target)?;
    let initial = layer.step(0.5)?;
    layer.train_steps(31, 0.5)?;
    let last = layer.gradients()?.loss;
    println!("{} | MSE {initial:.6} -> {last:.6}", layer.device_name());
    println!("Trained weights {:?}", layer.weight()?.data());
    if last >= initial {
        return Err("expected the training loss to decrease".into());
    }
    Ok(())
}
