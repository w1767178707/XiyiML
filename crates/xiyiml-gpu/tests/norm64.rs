use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module},
};
use xiyiml_gpu::{Device, Gpu, ModelDirection, ModelGradients};

fn signal(shape: &[usize], phase: f64) -> Result<Tensor> {
    Tensor::new(
        (0..shape.iter().product())
            .map(|i| (0.713 * i as f64 + phase).cos() + 0.1234567890123)
            .collect(),
        shape.to_vec(),
    )
}

#[track_caller]
fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(b.dtype(), DType::F64);
    for (i, (x, y)) in a.data().iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() < 5e-10 * (1. + x.abs()),
            "entry {i}: {x} vs {y}"
        );
    }
}

fn compare(a: &ModelGradients, b: &ModelGradients) {
    close(&a.outputs[0], &b.outputs[0]);
    close(a.inputs[0].as_ref().unwrap(), b.inputs[0].as_ref().unwrap());
    for (id, value) in &a.parameters {
        close(value.as_ref().unwrap(), b.parameters[id].as_ref().unwrap());
    }
}

fn check<M: Module + 'static>(gpu: &Gpu, m: M, shape: &[usize]) -> Result<()> {
    m.to_dtype(DType::F64)?;
    let params = m.parameters();
    for (i, t) in params.iter().enumerate() {
        t.assign(&signal(&t.shape(), i as f64)?.data())?;
    }
    let cpu = Device::Cpu.bind_f64(&m)?;
    let dev = Device::Gpu(gpu).bind_f64(&m)?;
    assert!(dev.is_gpu_f64());
    let (x, dx, g) = (
        signal(shape, 0.37)?,
        signal(shape, 1.77)?,
        signal(shape, 0.52)?,
    );
    let dp = params
        .iter()
        .enumerate()
        .map(|(i, t)| signal(&t.shape(), 2.21 + i as f64))
        .collect::<Result<Vec<_>>>()?;
    let d = ModelDirection {
        inputs: &[Some(&dx)],
        parameters: &dp.iter().map(Some).collect::<Vec<_>>(),
    };
    compare(&cpu.vjp(&[&x], &[&g])?, &dev.vjp(&[&x], &[&g])?);
    close(&cpu.jvp(&[&x], &d)?[0], &dev.jvp(&[&x], &d)?[0]);
    let a = cpu.mse_hessian_vector_product(&[&x], &d, &g)?;
    let before = gpu.transfer_stats();
    let b = dev.mse_hessian_vector_product(&[&x], &d, &g)?;
    assert_eq!(gpu.transfer_stats().since(before).waits, 1);
    compare(&a, &b);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn normalization_joint_derivatives() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    check(
        &gpu,
        nn::LayerNorm::with_shape(&[4, 19], 1e-5)?,
        &[3, 4, 19],
    )?;
    check(&gpu, nn::LayerNorm::new(7, 1e-5)?.with_bias(false), &[3, 7])?;
    check(&gpu, nn::RmsNorm::with_shape(&[4, 19], 1e-5)?, &[3, 4, 19])?;
    check(&gpu, nn::GroupNorm::new(2, 4, 1e-5)?, &[3, 4, 5])?;
    check(
        &gpu,
        nn::BatchNorm1d::new(4, 1e-5, 0.3)?.track_running_stats(false),
        &[5, 4],
    )?;
    check(&gpu, nn::BatchNorm2d::new(4, 1e-5, 0.2)?, &[3, 4, 2, 5])?;
    check(
        &gpu,
        nn::BatchNorm3d::new(4, 1e-5, 0.2)?.affine(false),
        &[3, 4, 2, 5, 3],
    )?;
    check(
        &gpu,
        nn::InstanceNorm1d::new(4, 1e-5)?.affine(true),
        &[4, 7],
    )?;
    check(&gpu, nn::InstanceNorm2d::new(4, 1e-5)?, &[2, 4, 2, 5])?;
    let mut fixed = nn::InstanceNorm3d::new(4, 1e-5)?
        .affine(true)
        .track_running_stats(true);
    fixed.running_mean.assign(&[0.5, -0.1, 0., 1.3])?;
    fixed.running_var.assign(&[1.1, 0.2, 3., 0.4])?;
    fixed.eval();
    check(&gpu, fixed, &[4, 2, 3, 2])?;
    check(
        &gpu,
        nn::LocalResponseNorm::new(4, 0.3, 0.72, 1.01)?,
        &[3, 5, 2, 7],
    )?;
    check(
        &gpu,
        nn::LocalResponseNorm::new(3, 0.35, 0.9, 0.95)?,
        &[2, 4, 5],
    )?;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let group = nn::CpuProcessGroup::from_listener(listener, 1, std::time::Duration::from_secs(2))?;
    check(
        &gpu,
        nn::SyncBatchNorm::new(4, 1e-5, None, group)?,
        &[3, 4, 5, 2],
    )
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn running_stats_counter_carry_eval_and_failed_step() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let make = || nn::BatchNorm1d::with_momentum(3, 1e-5, None);
    let (mut reference, mut model) = (make()?, make()?);
    for m in [&reference, &model] {
        m.num_batches_tracked
            .assign_tensor(&Tensor::from_i64(vec![u32::MAX as i64], [])?)?;
    }
    let mut dev = Device::Gpu(&gpu).bind_f64(&model)?;
    assert!(dev.predict(&signal(&[1, 3], 0.)?).is_err());
    let x = signal(&[3, 3, 5], 0.12)?;
    for t in [&x, &signal(&[7, 3], 1.23)?] {
        close(&reference.forward(t)?, &dev.predict(t)?);
    }
    let nan = Tensor::full(&x.shape(), f64::NAN, DType::F64)?;
    assert!(dev.train_mse_batch(&nan, &x, 0.001).is_err());
    dev.sync_to_cpu()?;
    drop(dev);
    assert_eq!(
        model.num_batches_tracked.data_i64()?,
        reference.num_batches_tracked.data_i64()?
    );
    close(&reference.running_mean, &model.running_mean);
    close(&reference.running_var, &model.running_var);
    reference.eval();
    model.eval();
    let x = signal(&[1, 3], 0.25)?;
    close(
        &reference.forward(&x)?,
        &Device::Gpu(&gpu).bind_f64(&model)?.predict(&x)?,
    );

    let make =
        || Ok::<_, xiyiml::Error>(nn::InstanceNorm1d::new(3, 1e-5)?.track_running_stats(true));
    let (reference, model) = (make()?, make()?);
    let dev = Device::Gpu(&gpu).bind_f64(&model)?;
    for t in [signal(&[4, 3, 7], 0.31)?, signal(&[3, 9], 1.11)?] {
        close(&reference.forward(&t)?, &dev.predict(&t)?);
    }
    dev.sync_to_cpu()?;
    close(&reference.running_mean, &model.running_mean);
    close(&reference.running_var, &model.running_var);
    assert_eq!(model.num_batches_tracked.data_i64()?, [0]);
    Ok(())
}
