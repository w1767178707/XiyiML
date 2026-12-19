use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    nn::{ForwardGraph, Linear, Module, Relu, Sequential},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target};

fn values(data: Vec<f32>, shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(data, shape.to_vec())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn genuine_half_products_and_float_accumulation() -> Result<()> {
    let gpu = Gpu::new()?;
    eprintln!("{} SHADER_F16={}", gpu.name(), gpu.supports_f16());
    // Choose an input that rounds down in half precision. A GPU may fuse a
    // multiply into a full-precision add, so the product need not round twice.
    let x = gpu.upload(&values(vec![1. + 1. / 4096.], &[1, 1])?)?;
    if !gpu.supports_f16() {
        assert!(x.matmul_f16(&x).is_err());
        return Ok(());
    }
    let y = x.matmul_f16(&x)?.to_cpu()?.item()?;
    assert_eq!(y, 1.);
    assert_ne!(x.matmul(&x)?.to_cpu()?.item()?, y);
    let mut a = vec![1.; 19];
    a[0] = 2048.;
    a[18] = -2048.;
    let a = gpu.upload(&values(a, &[1, 19])?)?;
    let b = gpu.upload(&values(vec![1.; 19], &[19, 1])?)?;
    assert_eq!(a.matmul_f16(&b)?.to_cpu()?.item()?, 17.);
    assert!(a.matmul_f16(&x).is_err());
    assert!(a.reshape(&[19])?.matmul_f16(&b).is_err());
    let a = gpu.upload(&values(
        (0..65 * 19).map(|i| (i % 17) as f32 / 8. - 1.).collect(),
        &[65, 19],
    )?)?;
    let b = gpu.upload(&values(
        (0..19 * 73).map(|i| (i % 13) as f32 / 8. - 1.).collect(),
        &[19, 73],
    )?)?;
    assert_eq!(
        a.matmul_f16(&b)?.to_cpu()?.data(),
        a.matmul(&b)?.to_cpu()?.data()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn scaled_sgd_keeps_master_and_skips_an_overflowing_step() -> Result<()> {
    let gpu = Gpu::new()?;
    let linear = Linear::new(1, 1, true, &mut Rng::new(121))?;
    linear.to_dtype(DType::F32)?;
    let weight = 1. + 1. / 4096.;
    linear
        .weight
        .assign_tensor(&values(vec![weight], &[1, 1])?)?;
    let bias = linear.bias.as_ref().unwrap();
    bias.assign_tensor(&values(vec![0.], &[1])?)?;
    let g = ForwardGraph::build(|g, x| {
        let a = g.apply_named(x, "projection", &linear)?;
        g.add(a, x)
    })?;
    let x = gpu.upload(&values(vec![1.], &[1, 1])?)?;
    let target = gpu.upload(&values(vec![0.], &[1, 1])?)?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 8.,
        growth_interval: 1,
        ..Default::default()
    })?;
    let mut net = gpu.accelerate_graph(&g)?;
    if !gpu.supports_f16() {
        assert!(
            net.mixed_precision_step(&x, Target::Mse(&target), 0.03125, &mut scaler)
                .is_err()
        );
        return Ok(());
    }
    let start = gpu.transfer_stats();
    let (loss, outcome) =
        net.mixed_precision_step(&x, Target::Mse(&target), 0.03125, &mut scaler)?;
    let transfer = gpu.transfer_stats().since(start);
    assert_eq!((transfer.downloaded_bytes, transfer.uploaded_bytes), (4, 0));
    assert_eq!(loss.to_cpu()?.item()?, 4.);
    assert_eq!(outcome, StepOutcome::Applied);
    assert_eq!(scaler.get_scale(), 16.);
    net.sync_to_cpu()?;
    assert_eq!(linear.weight.item()?, f64::from(weight) - 0.125);
    assert_eq!(bias.item()?, -0.125);
    let huge = gpu.upload(&values(vec![20000.], &[1, 1])?)?;
    let (_, outcome) = net.mixed_precision_step(&x, Target::Mse(&huge), 0.03125, &mut scaler)?;
    assert_eq!(outcome, StepOutcome::SkippedNonFinite);
    assert_eq!(scaler.get_scale(), 8.);
    net.sync_to_cpu()?;
    assert_eq!(linear.weight.item()?, f64::from(weight) - 0.125);
    assert_eq!(bias.item()?, -0.125);
    let mut no_products = gpu.accelerate(&Relu)?;
    assert!(
        no_products
            .mixed_precision_step(&x, Target::Mse(&target), 0.03125, &mut scaler)
            .is_err()
    );
    assert_eq!(scaler.get_scale(), 8.);
    // A failed capture must not change subsequent FP32 inference or gradients.
    assert_eq!(net.forward(&x)?.to_cpu()?.item()?, f64::from(weight) + 0.75);
    let mut mlp = gpu.accelerate(&linear)?;
    let (_, outcome) = mlp.mixed_precision_step_with_loss(&[&x], 0.125, &mut scaler, |ys| {
        let [y] = ys else { unreachable!() };
        Ok((y.sum()?, vec![x.clone()]))
    })?;
    assert_eq!(outcome, StepOutcome::Applied);
    mlp.sync_to_cpu()?;
    assert_eq!(linear.weight.item()?, f64::from(weight) - 0.25);
    assert_eq!(bias.item()?, -0.25);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn rectangular_mlp_matches_float_forward_and_backward_on_exact_half_values() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_f16() {
        return Ok(());
    }
    let mut rng = Rng::new(5);
    let cpu = Sequential::new()
        .add(Linear::new(3, 5, true, &mut rng)?)
        .add(Relu)
        .add(Linear::new(5, 2, true, &mut rng)?);
    cpu.to_dtype(DType::F32)?;
    let exact = |shape: &[usize]| {
        values(
            (0..shape.iter().product())
                .map(|i: usize| ((i * 3) % 5) as f32 / 4. - 0.5)
                .collect(),
            shape,
        )
    };
    for p in cpu.parameters() {
        p.assign_tensor(&exact(&p.shape())?)?;
    }
    let x = gpu.upload(&exact(&[4, 3])?)?;
    let y = gpu.upload(&exact(&[4, 2])?)?;
    let mut full = gpu.accelerate(&cpu)?;
    let mut mixed = gpu.accelerate(&cpu)?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 8.,
        ..Default::default()
    })?;
    let reference = full.step(&x, Target::Mse(&y), 0.125)?;
    let (loss, outcome) = mixed.mixed_precision_step(&x, Target::Mse(&y), 0.125, &mut scaler)?;
    assert_eq!(outcome, StepOutcome::Applied);
    assert_eq!(loss.to_cpu()?.item()?, reference.to_cpu()?.item()?);
    full.sync_to_cpu()?;
    let snapshot: Vec<_> = cpu.parameters().iter().map(Tensor::data).collect();
    mixed.sync_to_cpu()?;
    for (parameter, expected) in cpu.parameters().iter().zip(snapshot) {
        assert_eq!(parameter.data(), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires two Vulkan contexts"]
fn mixed_precision_rejects_other_devices() -> Result<()> {
    let gpu = Gpu::new()?;
    let other = Gpu::available_devices()?
        .into_iter()
        .filter(|name| name != gpu.name())
        .find_map(|name| Gpu::matching(&name).ok())
        .map_or_else(Gpu::new, Ok)?;
    eprintln!("{} SHADER_F16={}", other.name(), other.supports_f16());
    let v = values(vec![1.], &[1, 1])?;
    let x = gpu.upload(&v)?;
    let y = other.upload(&v)?;
    assert!(x.matmul_f16(&y).is_err());
    if !other.supports_f16() {
        assert!(y.matmul_f16(&y).is_err());
    }
    let layer = Linear::new(1, 1, true, &mut Rng::new(121))?;
    layer.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate(&layer)?;
    let mut foreign = other.accelerate(&layer)?;
    assert!(net.ema(0.8)?.copy_to(&mut foreign).is_err());
    let mut scaler = GradScaler::default();
    assert!(
        net.mixed_precision_step(&x, Target::Mse(&y), 0.01, &mut scaler)
            .is_err()
    );
    assert!(
        net.mixed_precision_step(&y, Target::Mse(&x), 0.01, &mut scaler)
            .is_err()
    );
    Ok(())
}
