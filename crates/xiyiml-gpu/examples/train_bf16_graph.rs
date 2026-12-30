//! Train a branched Conv2d network on one CUDA device using AdamW.
use xiyiml::{
    DType, Tensor,
    nn::{self, Module},
    random::Rng,
};
use xiyiml_gpu::{NativeBf16Model, NativeBf16Optimizer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut worker = None;
    let mut checkpoint = None;
    let mut gradients = false;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--gradients" {
            gradients = true;
        } else if arg == "--checkpoint" && checkpoint.is_none() {
            checkpoint = Some(std::path::PathBuf::from(
                args.next().ok_or("missing checkpoint path")?,
            ));
        } else if worker.is_none() && !arg.to_string_lossy().starts_with("--") {
            worker = Some(arg);
        } else {
            return Err(
                "usage: train_bf16_graph [worker] [--gradients] [--checkpoint file.safetensors]"
                    .into(),
            );
        }
    }
    let worker = worker
        .or_else(|| std::env::var_os("XIYIML_BF16_WORKER"))
        .ok_or("provide the worker path built with tools/build_native_bf16.py")?;
    let mut rng = Rng::new(7);
    let conv = nn::Conv2d::new(
        nn::Conv2dConfig {
            in_channels: 1,
            out_channels: 2,
            kernel_size: [2, 2],
            stride: [2, 1],
            padding: [1, 0],
            dilation: [2, 1],
            ..Default::default()
        },
        &mut rng,
    )?;
    let projection = nn::Linear::new(18, 1, true, &mut rng)?;
    conv.to_dtype(DType::F32)?;
    projection.to_dtype(DType::F32)?;
    // Fixed values make the example reproducible across initialization policies.
    conv.weight
        .assign(&[0.5, 0., -0.25, 0.25, 0., 0.25, 0.5, -0.5])?;
    conv.bias.as_ref().unwrap().assign(&[0.125, -0.125])?;
    projection.weight.assign(&[0.125; 18])?;
    projection.bias.as_ref().unwrap().assign(&[0.125])?;
    let flatten = nn::Flatten::default();
    let graph = nn::ForwardGraph::build(|g, x| {
        let features = g.apply(x, &conv)?;
        let active = g.apply(features, &nn::Relu)?;
        let merged = g.add(features, active)?;
        let flat = g.apply(merged, &flatten)?;
        g.apply(flat, &projection)
    })?;
    let mut net = NativeBf16Model::from_graph(worker, &graph)?;
    if let Some(path) = &checkpoint
        && path.try_exists()?
    {
        net.load_checkpoint(path)?;
    } else {
        net.set_optimizer(NativeBf16Optimizer::adamw(0.01))?;
    }
    let x = Tensor::from_f32_values(
        (0..40).map(|i| ((i % 7) as f32 - 3.) / 4.).collect(),
        vec![2, 1, 5, 4],
    )?;
    let target = Tensor::from_f32_values(vec![0.5, -0.5], net.output_shape(&x.shape())?)?;
    net.bind(&x, &target)?;
    let initial = net.gradients()?;
    println!("output {:?}", initial.output.data());
    if gradients {
        println!("dx {:?}", initial.input_gradient.data());
        for (i, g) in initial.parameter_gradients.iter().enumerate() {
            println!("dw{i} {:?}", g.weight.data());
            println!("db{i} {:?}", g.bias.as_ref().unwrap().data());
        }
    }
    net.train_steps(32, 0.01)?;
    let final_loss = net.gradients()?.loss;
    println!(
        "{} | {} steps | MSE {:.8} -> {:.8}",
        net.device_name(),
        net.steps(),
        initial.loss,
        final_loss
    );
    if net.steps() == 32 && final_loss >= initial.loss {
        return Err("training did not reduce the example loss".into());
    }
    if let Some(path) = checkpoint {
        net.save_checkpoint(path)?;
    }
    Ok(())
}
