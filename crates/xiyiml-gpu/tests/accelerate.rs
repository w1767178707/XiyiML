use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{self, Module, Sequential, StepMode},
    no_grad,
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Accelerate, Activation, Gpu};

fn sample(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 37 + 7) % 143) as f32 / 20. - 3.534)
            .collect(),
        shape.into(),
    )
}
fn close(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    values(&x.data(), &y.data());
}
fn values(x: &[f64], y: &[f64]) {
    assert_eq!(x.len(), y.len());
    for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
        assert!(
            (a - b).abs() < 3e-5 * (1. + a.abs()),
            "item {i}: {a} vs {b}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn activations_and_derivatives() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = sample(&[7, 21, 5])?;
    let seed = sample(&x.shape())?;
    x.set_requires_grad(true)?;
    let gx = gpu.upload(&x)?;
    let dy = gpu.upload(&seed)?;
    let cases: &[(Activation, &dyn Module)] = &[
        (Activation::Relu, &nn::Relu),
        (Activation::Sigmoid, &nn::Sigmoid),
        (Activation::Tanh, &nn::Tanh),
        (Activation::Silu, &nn::Silu),
        (Activation::Gelu, &nn::Gelu),
        (Activation::GeluTanh, &nn::GeluTanh),
        (Activation::Relu6, &nn::Relu6),
        (Activation::Selu, &nn::Selu),
        (Activation::Mish, &nn::Mish),
        (Activation::Hardsigmoid, &nn::Hardsigmoid),
        (Activation::Hardswish, &nn::Hardswish),
        (Activation::LogSigmoid, &nn::LogSigmoid),
        (Activation::Softsign, &nn::Softsign),
        (Activation::Celu(0.4), &nn::Celu::new(0.4)?),
        (
            Activation::Threshold {
                threshold: 0.2,
                value: -1.,
            },
            &nn::Threshold::new(0.2, -1.)?,
        ),
        (Activation::Hardshrink(0.5), &nn::Hardshrink::default()),
        (Activation::Softshrink(0.5), &nn::Softshrink::default()),
        (
            Activation::Hardtanh {
                min: -0.5,
                max: 0.8,
            },
            &nn::Hardtanh {
                min: -0.5,
                max: 0.8,
            },
        ),
        (
            Activation::LeakyRelu(0.15),
            &nn::LeakyRelu {
                negative_slope: 0.15,
            },
        ),
        (Activation::Elu(0.7), &nn::Elu { alpha: 0.7 }),
        (
            Activation::Softplus {
                beta: 1.5,
                threshold: 12.,
            },
            &nn::Softplus {
                beta: 1.5,
                threshold: 12.,
            },
        ),
    ];
    for &(op, layer) in cases {
        println!("{op:?}");
        x.zero_grad();
        let y = layer.forward(&x)?;
        close(&y, &gx.activate(op)?.to_cpu()?);
        y.backward_with_grad(&seed.data())?;
        values(
            &x.grad().unwrap(),
            &gx.activation_vjp(op, &dy)?.to_cpu()?.data(),
        );
    }
    assert!(gx.clamp(2., 1.)?.to_cpu()?.data().iter().all(|&x| x == 1.));
    assert!(
        gx.activation_vjp(Activation::Gelu, &dy.flatten(0)?)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn layout_broadcast_normalization_and_reductions() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = sample(&[3, 139, 5])?;
    let y = sample(&[1, 139, 1])?;
    let z = sample(&[5])?;
    let (a, b, c) = (gpu.upload(&x)?, gpu.upload(&y)?, gpu.upload(&z)?);
    close(
        &a.add(&b)?.mul(&c)?.sub(&a)?.to_cpu()?,
        &x.add(&y)?.mul(&z)?.sub(&x)?,
    );
    close(&a.permute(&[1, 2, 0])?.to_cpu()?, &x.permute(&[1, 2, 0])?);
    close(&a.transpose(0, 2)?.to_cpu()?, &x.transpose(0, 2)?);
    assert!(a.permute(&[1, 1, 0]).is_err());
    assert!(b.add(&c.reshape(&[5, 1])?).is_err());
    close(&a.mean()?.to_cpu()?, &x.mean()?);
    for axis in 0..3 {
        let d = axis as isize;
        close(&a.var_dim(d, 1, true)?.to_cpu()?, &x.var_dim(d, 1, true)?);
        close(&a.mean_dim(d - 3, false)?.to_cpu()?, &x.mean_dim(d, false)?);
        close(&a.sum_dim(d, true)?.to_cpu()?, &x.sum_dim(d, true)?);
        x.set_requires_grad(true)?;
        for log in [false, true] {
            x.zero_grad();
            let target = if log {
                x.log_softmax(axis)?
            } else {
                x.softmax(axis)?
            };
            let out = if log {
                a.log_softmax(axis)?
            } else {
                a.softmax(axis)?
            };
            close(&out.to_cpu()?, &target);
            target.backward_with_grad(&x.data())?;
            let dx = if log {
                out.log_softmax_vjp(axis, &a)?
            } else {
                out.softmax_vjp(axis, &a)?
            };
            values(&dx.to_cpu()?.data(), &x.grad().unwrap());
        }
    }
    let norm = nn::LayerNorm::with_shape(&[139, 5], 1e-5)?;
    norm.to_dtype(DType::F32)?;
    let norm = Sequential::new()
        .add(norm)
        .add(nn::Silu)
        .add(nn::RmsNorm::new(5, 1e-5)?)
        .add(nn::LogSoftmax { axis: -1 });
    norm.to_dtype(DType::F32)?;
    close(
        &no_grad(|| norm.forward(&x))?,
        &norm.accelerate(&gpu)?.predict(&x)?,
    );
    assert!(a.mean_dim(-4, false).is_err());
    assert!(
        a.var_dim(2, 5, false)?
            .to_cpu()?
            .data()
            .iter()
            .all(|x| !x.is_finite())
    );
    assert!(a.rms_norm(&[4], None, 1e-5).is_err());
    let other = Gpu::new()?.upload(&x)?;
    assert!(a.add(&other).is_err());
    assert!(a.softmax_vjp(1, &other).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn train_original_model_and_restore_cpu_names() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(22);
    let net = Sequential::new()
        .add_named(
            "features",
            Sequential::new()
                .add(nn::Linear::new(5, 12, true, &mut rng)?)
                .add(nn::Relu),
        )?
        .add_named("predict", nn::Linear::new(12, 3, true, &mut rng)?)?;
    net.to_dtype(DType::F32)?;
    let x = sample(&[6, 5])?;
    let mut accelerated = net.accelerate(&gpu)?;
    assert!(accelerated.supports_training());
    assert!(accelerated.cpu_layers().is_empty());
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        let before = no_grad(|| net.forward(&x))?;
        close(&before, &accelerated.predict(&x)?);
        let labels = [0, 1, 2, 1, 2, 0];
        for _ in 0..4 {
            accelerated.train_batch(&x, &labels, 0.01)?;
        }
        close(&before, &no_grad(|| net.forward(&x))?);
        accelerated.sync_to_cpu()?;
        let after = no_grad(|| net.forward(&x))?;
        assert_ne!(before.data(), after.data());
        assert!(net.state_dict().contains_key("features.0.weight"));
        close(&after, &accelerated.predict(&x)?);
        let x = x.reshape(&[2, 3, 5])?;
        close(&no_grad(|| net.forward(&x))?, &accelerated.predict(&x)?);
        Ok(())
    })
}

#[derive(Debug)]
struct Double;
impl Module for Double {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.add(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn strict_and_hybrid_models_and_encoder_recovery() -> Result<()> {
    let gpu = Gpu::new()?;
    let net = Sequential::new()
        .add(nn::Relu)
        .add_named("special", Sequential::new().add(Double).add(Double))?
        .add(nn::Sigmoid);
    assert!(
        net.accelerate(&gpu)
            .unwrap_err()
            .to_string()
            .contains("special.0")
    );
    let x = sample(&[2, 8])?;
    let mut mixed = gpu.hybrid(&net)?;
    assert_eq!(mixed.cpu_layers().len(), 2);
    assert!(!mixed.supports_training());
    assert!(mixed.train_batch(&x, &[1, 1], 0.01).is_err());
    close(&mixed.predict(&x)?, &net.forward(&x)?);
    let seq = Sequential::new().add(nn::Sigmoid).add(nn::Softmax::new(1));
    let plan = seq.accelerate(&gpu)?;
    assert!(plan.predict(&sample(&[3])?).is_err());
    close(&plan.predict(&x)?, &seq.forward(&x)?);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cnn_and_spike_layouts() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(27);
    let model = Sequential::new()
        .add(nn::Conv2d::new(
            nn::Conv2dConfig {
                out_channels: 8,
                ..Default::default()
            },
            &mut rng,
        )?)
        .add(nn::Relu)
        .add(nn::MaxPool2d::new([2, 2], [2, 2], [0, 0])?)
        .add(nn::AdaptiveAvgPool2d::new([2, 2])?)
        .add(nn::Flatten::default())
        .add(nn::Linear::new(32, 10, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let x = sample(&[3, 1, 11, 13])?;
    let plan = model.accelerate(&gpu)?;
    close(&plan.predict(&x)?, &no_grad(|| model.forward(&x))?);
    for mode in [
        StepMode::BatchFirst,
        StepMode::TimeMajor,
        StepMode::TimeLast,
    ] {
        for rate in [true, false] {
            let n = Neuron::lif(2., true, Default::default())?;
            let mut l = if rate {
                SpikingLayer::rate(n)
            } else {
                SpikingLayer::sequence(n)
            };
            l.set_step_mode(mode);
            let net = Sequential::new().add(l).add(nn::Tanh);
            let x = sample(&[4, 3, 9])?;
            let plan = net.accelerate(&gpu)?;
            close(&plan.predict(&x)?, &no_grad(|| net.forward(&x))?);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn scalar_functions_and_reduction_tails() -> Result<()> {
    let gpu = Gpu::new()?;
    let v = [0.125f32, 0.25, 0.75, 1.25, 1.75, 3.125, 5.25, 7.125];
    let x = Tensor::from_f32_values(v.to_vec(), vec![2, 4])?;
    let a = gpu.upload(&x)?;
    let b = gpu.upload(&Tensor::from_f32_values(vec![1.5], vec![])?)?;
    let check = |actual: xiyiml_gpu::GpuTensor, reference: fn(f32) -> f32| -> Result<()> {
        let expected = v.map(|n| reference(n) as f64);
        values(&expected, &actual.to_cpu()?.data());
        Ok(())
    };
    check(a.sqrt()?, f32::sqrt)?;
    check(a.rsqrt()?, |n| n.sqrt().recip())?;
    check(a.log()?, f32::ln)?;
    check(a.exp()?, f32::exp)?;
    check(a.floor()?, f32::floor)?;
    check(a.ceil()?, f32::ceil)?;
    check(a.round()?, f32::round_ties_even)?;
    check(a.sign()?, f32::signum)?;
    check(a.sin()?, f32::sin)?;
    check(a.cos()?, f32::cos)?;
    check(a.square()?, |n| n * n)?;
    check(a.reciprocal()?, f32::recip)?;
    check(a.scale(-2.)?.abs()?, |n| 2. * n)?;
    check(a.minimum(&b)?, |n| n.min(1.5))?;
    check(b.maximum(&a)?, |n| n.max(1.5))?;
    check(b.div(&a)?, |n| 1.5 / n)?;
    assert_eq!(a.max_dim(-1, true)?.to_cpu()?.data(), [1.25, 7.125]);
    assert_eq!(a.min_dim(1, false)?.to_cpu()?.data(), [0.125, 1.75]);
    assert_eq!(a.sum()?.to_cpu()?.shape(), Vec::<usize>::new());
    let boundary = gpu.upload(&Tensor::from_f32_values(vec![-3., 0., 3.], vec![3])?)?;
    let seed = gpu.upload(&Tensor::from_f32_values(vec![1.; 3], vec![3])?)?;
    assert_eq!(
        boundary
            .activation_vjp(Activation::Hardswish, &seed)?
            .to_cpu()?
            .data(),
        [0., 0.5, 1.]
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shrink_boundaries_and_channel_softmax() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(vec![-0.51, -0.5, -0.001, 0., 0.5, 0.51], vec![2, 3])?;
    let y = gpu.upload(&x)?;
    let dy = gpu.upload(&Tensor::from_f32_values(vec![1.; 6], vec![2, 3])?)?;
    for op in [Activation::Softshrink(0.5), Activation::Hardshrink(0.5)] {
        assert_eq!(
            y.activation_vjp(op, &dy)?.to_cpu()?.data(),
            [1., 0., 0., 0., 0., 1.]
        );
    }
    assert!(y.activate(Activation::Celu(0.)).is_err());
    let net = nn::Sequential::new()
        .add(nn::Threshold::new(-0.5, -2.)?)
        .add(nn::Celu::new(10.)?)
        .add(nn::Softshrink::new(0.1)?)
        .add(nn::Hardshrink::new(0.01)?);
    close(&net.forward(&x)?, &gpu.accelerate(&net)?.predict(&x)?);
    let sm = gpu.accelerate(&nn::Softmax2d)?;
    assert!(sm.predict(&x).is_err());
    for shape in [vec![5, 4, 3], vec![2, 5, 4, 3]] {
        let x = sample(&shape)?;
        close(&nn::Softmax2d.forward(&x)?, &sm.predict(&x)?);
    }
    Ok(())
}
