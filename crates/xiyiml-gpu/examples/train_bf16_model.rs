//! Train a two-layer regression model on one CUDA device.
use xiyiml::{DType, Tensor, nn};
use xiyiml_gpu::NativeBf16Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let worker = std::env::args_os()
        .nth(1)
        .or_else(|| std::env::var_os("XIYIML_BF16_WORKER"))
        .ok_or("provide the worker path built with tools/build_native_bf16.py")?;
    // Learn the absolute value from 33 examples, with two trainable biases.
    let data: Vec<_> = (0..33).map(|i| (i as f32 - 16.) / 16.).collect();
    let target = Tensor::from_f32_values(data.iter().map(|x| x.abs()).collect(), vec![33, 1])?;
    let input = Tensor::from_f32_values(data, vec![33, 1])?;
    let model = nn::Sequential::new()
        .add(nn::Linear::from_weights(
            Tensor::from_f32_values(vec![1., -1.], vec![2, 1])?,
            Some(Tensor::full(&[2], 0., DType::F32)?),
        )?)
        .add(nn::Relu)
        .add(nn::Linear::from_weights(
            Tensor::full(&[1, 2], 0.25, DType::F32)?,
            Some(Tensor::full(&[1], 0., DType::F32)?),
        )?);
    // from_weights preserves the original tensors' requires_grad flags.
    for parameter in nn::Module::parameters(&model) {
        parameter.set_requires_grad(true)?;
    }
    let mut trainer = NativeBf16Model::new(worker, &model)?;
    trainer.bind(&input, &target)?;
    let initial = trainer.step(0.125)?;
    trainer.train_steps(127, 0.125)?;
    let final_loss = trainer.gradients()?.loss;
    println!(
        "{} | MSE {initial:.6} -> {final_loss:.6}",
        trainer.device_name()
    );
    for (index, layer) in trainer.snapshot()?.iter().enumerate() {
        println!(
            "layer {index} {:?}, weight {:?}",
            layer.activation,
            layer.weight.data()
        );
    }
    if final_loss >= initial {
        return Err("expected decreasing loss".into());
    }
    Ok(())
}
