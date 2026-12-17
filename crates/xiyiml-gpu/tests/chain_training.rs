use xiyiml::{
    DType, Result, Tensor, cpu, loss,
    nn::{self, Module, Sequential},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Accelerate, Gpu, Target};

fn sample(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 37 + 7) % 143) as f32 / 36. - 1.93)
            .collect(),
        shape.into(),
    )
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() < 3e-5 * (1. + x.abs()),
            "index {i}: {x} != {y}"
        );
    }
}

fn check(gpu: &Gpu, net: Sequential, x: Tensor) -> Result<()> {
    net.to_dtype(DType::F32)?;
    let mut plan = net.accelerate(gpu)?;
    assert!(plan.supports_training());
    let mut opt = Sgd::new(net.trainable_parameters()?, 0.01)?;
    let gx = gpu.upload(&x)?;
    let labels = [0, 1, 2, 1];
    let indices = gpu.class_labels(&labels)?;
    let target = sample(&[4, 3])?;
    let t = gpu.upload(&target)?;
    let before = plan.forward(&gx)?.to_cpu()?.data();
    assert!(
        plan.step(&gx, Target::Classes(&[0, 1, 3, 0]), 0.01)
            .is_err()
    );
    assert!(plan.step(&gx, Target::Mse(&gx), 0.01).is_err());
    assert!(
        plan.step(&gx, Target::Resident(&indices), f32::NAN)
            .is_err()
    );
    assert_eq!(before, plan.forward(&gx)?.to_cpu()?.data());
    for i in 0..3 {
        opt.zero_grad();
        let y = net.forward(&x)?;
        let (cpu_loss, gpu_target) = match i {
            0 => (loss::cross_entropy(&y, &labels)?, Target::Classes(&labels)),
            1 => (
                loss::cross_entropy(&y, &labels)?,
                Target::Resident(&indices),
            ),
            _ => (loss::mse(&y, &target)?, Target::Mse(&t)),
        };
        cpu_loss.backward()?;
        opt.step()?;
        let loss = plan.step(&gx, gpu_target, 0.01)?;
        close(&cpu_loss.data(), &loss.to_cpu()?.data());
    }
    let expected = no_grad(|| net.forward(&x))?.data();
    close(&expected, &plan.predict(&x)?.data());
    assert_ne!(before, expected);
    let params: Vec<_> = net.parameters().iter().map(Tensor::data).collect();
    plan.sync_to_cpu()?;
    for (cpu, p) in params.iter().zip(net.parameters()) {
        close(cpu, &p.data());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn supervised_conv_pool_and_frozen_parameters() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(91);
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        for max in [true, false] {
            let mut net = Sequential::new()
                .add(nn::Conv2d::new(
                    nn::Conv2dConfig {
                        in_channels: 2,
                        out_channels: 6,
                        padding: [1, 1],
                        ..Default::default()
                    },
                    &mut rng,
                )?)
                .add(nn::Relu);
            if max {
                net.push(nn::MaxPool2d::new([2, 2], [2, 2], [0, 0])?)
                    .push(nn::AdaptiveAvgPool2d::new([2, 2])?);
            } else {
                net.push(nn::AvgPool2d::new([2, 2], [2, 2], [0, 0])?)
                    .push(nn::AdaptiveMaxPool2d::new([2, 2])?);
            }
            let linear = nn::Linear::new(24, 3, true, &mut rng)?;
            linear.weight.set_requires_grad(false)?;
            let net = net.add(nn::Flatten::default()).add(linear);
            check(&gpu, net, sample(&[4, 2, 10, 10])?)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn supervised_norm_and_softmax() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(42);
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        let seq = Sequential::new()
            .add(nn::Linear::new(7, 11, true, &mut rng)?)
            .add(nn::LayerNorm::new(11, 1e-5)?)
            .add(nn::Gelu)
            .add(nn::RmsNorm::new(11, 1e-5)?)
            .add(nn::Linear::new(11, 3, true, &mut rng)?)
            .add(nn::LogSoftmax { axis: -1 });
        check(&gpu, seq, sample(&[4, 7])?)
    })
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn supervised_sequence_and_trainable_rate() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(14);
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        for rate in [true, false] {
            let cell = Neuron::parametric_lif(2., true, Default::default(), DType::F32)?;
            let layer = if rate {
                SpikingLayer::rate(cell)
            } else {
                SpikingLayer::sequence(cell)
            };
            let net = Sequential::new()
                .add(nn::Linear::new(6, 12, true, &mut rng)?)
                .add(layer)
                .add(nn::Flatten::default())
                .add(nn::Linear::new(
                    if rate { 12 } else { 60 },
                    3,
                    true,
                    &mut rng,
                )?);
            check(&gpu, net, sample(&[4, 5, 6])?)?;
        }
        Ok(())
    })
}
