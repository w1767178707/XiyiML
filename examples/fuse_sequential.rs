//! Preview, fold and time a complete F32 inference model.
use std::{hint::black_box, time::Instant};
use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{
        BatchNorm1d, BatchNorm2d, Conv2d, Conv2dConfig, Flatten, Linear, Module, Relu, Sequential,
        SequentialFusionConfig, fuse_sequential_eval, preview_sequential_fusion,
    },
    no_grad,
    random::Rng,
};

fn model() -> Result<Sequential> {
    let mut rng = Rng::new(207);
    let conv = Conv2d::new(
        Conv2dConfig {
            out_channels: 4,
            kernel_size: [3, 3],
            padding: [1, 1],
            bias: false,
            ..Default::default()
        },
        &mut rng,
    )?;
    let bn = BatchNorm2d::new(4, 1e-5, 0.1)?;
    bn.running_mean.assign(&[-0.2, 0.3, 0.7, -0.1])?;
    bn.running_var.assign(&[0.8, 1.4, 0.5, 1.1])?;
    let head_bn = BatchNorm1d::new(3, 1e-5, 0.1)?;
    head_bn.running_mean.assign(&[0.2, -0.2, 0.1])?;
    let stem = Sequential::new()
        .add_named("conv", conv)?
        .add_named("norm", bn)?
        .add_named("relu", Relu)?;
    let head = Sequential::new()
        .add_named("projection", Linear::new(4 * 8 * 8, 3, true, &mut rng)?)?
        .add_named("norm", head_bn)?;
    let mut model = Sequential::new()
        .add_named("stem", stem)?
        .add_named("flatten", Flatten::default())?
        .add_named("head", head)?;
    model.to_dtype(DType::F32)?;
    model.eval();
    Ok(model)
}

fn time_batch(model: &Sequential, input: &Tensor) -> Result<f64> {
    no_grad(|| {
        let start = Instant::now();
        for _ in 0..8 {
            black_box(model.forward(black_box(input))?);
        }
        Ok(start.elapsed().as_secs_f64() * 1e6 / 8.)
    })
}

fn main() -> Result<()> {
    cpu::set_num_threads(1)?;
    let original = model()?;
    let mut deployed = model()?;
    let options = SequentialFusionConfig::default()
        .only(["stem", "head.norm"])
        .linear_rank2();
    let preview = preview_sequential_fusion(&deployed, &options)?;
    let report = fuse_sequential_eval(&mut deployed, &options)?;
    assert_eq!(preview, report);
    for pair in report.fused {
        println!("Folded {} into {}", pair.batch_norm, pair.affine);
    }
    let mut rng = Rng::new(43);
    let x = Tensor::new_with_dtype(
        (0..8 * 8 * 8).map(|_| rng.normal()).collect(),
        [8, 1, 8, 8],
        DType::F32,
    )?;
    let baseline = no_grad(|| original.forward(&x))?;
    let predicted = no_grad(|| deployed.forward(&x))?;
    let max_error = baseline
        .data()
        .into_iter()
        .zip(predicted.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!(max_error < 1e-5);
    println!(
        "Maximum absolute difference over {} outputs: {max_error:.3e}",
        predicted.numel()
    );
    let mut times = [Vec::with_capacity(7), Vec::with_capacity(7)];
    for m in [&original, &deployed] {
        time_batch(m, &x)?;
    }
    for round in 0..7 {
        for i in [round % 2, 1 - round % 2] {
            times[i].push(time_batch([&original, &deployed][i], &x)?);
        }
    }
    for row in &mut times {
        row.sort_by(f64::total_cmp);
    }
    println!(
        "B8 CPU median: {:.1} us original, {:.1} us folded",
        times[0][3], times[1][3]
    );
    Ok(())
}
