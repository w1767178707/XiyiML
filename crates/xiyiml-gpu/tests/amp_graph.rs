use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    nn::{Conv2d, Conv2dConfig, ForwardGraph, Linear, Module, Relu, Sequential},
    optim::AdamConfig,
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuTrainingState, Target};

fn rounded(v: f64, dtype: DType) -> f64 {
    Tensor::full(&[], v, DType::F32)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .item()
        .unwrap()
}
fn scaler() -> Result<GradScaler> {
    GradScaler::new(GradScalerConfig {
        init_scale: 4.,
        growth_interval: 2,
        ..Default::default()
    })
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn device_rounding_and_convolution_gradient_match_explicit_casts() -> Result<()> {
    let gpu = Gpu::new()?;
    let special = Tensor::from_f32_values(
        vec![
            0.,
            -0.,
            1.0002441,
            1.0017,
            65504.,
            65520.,
            0.000000059604645,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ],
        vec![11],
    )?;
    let device = gpu.upload(&special)?;
    assert!(device.round_to(DType::F64).is_err());
    for dtype in [DType::F16, DType::BF16] {
        let reference = special.to_dtype(dtype)?;
        let actual = device.round_to(dtype)?.to_cpu()?;
        for (x, y) in actual.data().into_iter().zip(reference.data()) {
            assert!(
                x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan(),
                "{x} vs {y}"
            );
        }
        let layer = Conv2d::new(
            Conv2dConfig {
                kernel_size: [1, 1],
                ..Default::default()
            },
            &mut Rng::new(53),
        )?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&[0.8007])?;
        layer.bias.as_ref().unwrap().assign(&[0.1409])?;
        let before = layer.weight.data()[0];
        let mut net = gpu.accelerate(&layer)?;
        let x = gpu.upload(&Tensor::full(&[1, 1, 1, 2], 1.01, DType::F32)?)?;
        let dy = gpu.upload(&Tensor::full(&[1, 1, 1, 2], 0.123, DType::F32)?)?;
        let y = net.mixed_precision_forward(dtype, &[&x])?;
        let cast = |v| rounded(v, dtype);
        // torch 2.16 CUDA autocast conv2d rounds the pre-bias result.
        // A fused one-round affine transform would give F16 0.94970703125.
        assert_eq!(y[0].to_cpu()?.data(), [0.94921875; 2]);
        let mut scale = scaler()?;
        let (_, step) =
            net.mixed_precision_step_with_loss_as(dtype, &[&x], 0.25, &mut scale, |out| {
                Ok((out[0].sum()?, vec![dy]))
            })?;
        assert_eq!(step, StepOutcome::Applied);
        net.sync_to_cpu()?;
        let dw = cast(2. * cast(1.01) * cast(4. * 0.123)) / 4.;
        assert_eq!(
            dw,
            if dtype == DType::F16 {
                0.2484130859375
            } else {
                0.248046875
            }
        );
        assert_eq!(
            layer.weight.data(),
            [f64::from((before - 0.25 * dw) as f32)]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn batched_multi_output_adam_resumes_and_skips_overflow_without_advancing_moments() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = std::env::temp_dir().join(format!("xiyi-amp-graph-{}.nfg", std::process::id()));
    for dt in [DType::BF16, DType::F16] {
        let layer = Linear::new(1, 1, false, &mut Rng::new(7))?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&[1.01071])?;
        let graph = ForwardGraph::build_multi(2, |g, inputs| {
            let a = g.apply(inputs[0], &layer)?;
            let b = g.matmul(a, inputs[1])?;
            Ok(vec![a, b])
        })?;
        let mut net = gpu.accelerate_graph(&graph)?;
        let x = gpu.upload(&Tensor::full(&[2, 2, 1], 0.302, DType::F32)?)?;
        let b = gpu.upload(&Tensor::full(&[2, 1, 1], 1.108, DType::F32)?)?;
        let bad = gpu.upload(&Tensor::full(&[2, 2, 1], f64::INFINITY, DType::F32)?)?;
        let cast = |v| rounded(v, dt);
        let pred = net.mixed_precision_forward(dt, &[&x, &b])?;
        let a = cast(cast(0.302) * cast(1.01071));
        assert_eq!(pred[0].to_cpu()?.data(), [a; 4]);
        assert_eq!(pred[1].to_cpu()?.data(), [cast(a * cast(1.108)); 4]);
        let mut adam = net.adam(AdamConfig {
            amsgrad: true,
            decoupled_weight_decay: true,
            weight_decay: 0.01,
            ..Default::default()
        })?;
        let mut s = scaler()?;
        let start = gpu.transfer_stats();
        let (_, step) = adam.mixed_precision_step_with_loss_as(dt, &[&x, &b], &mut s, |ys| {
            Ok((ys[0].sum()?, vec![x.clone(), x.clone()]))
        })?;
        let transfers = gpu.transfer_stats().since(start);
        // Adam uploads only its 12-word bias-correction and update uniform.
        assert_eq!(
            (transfers.uploaded_bytes, transfers.downloaded_bytes),
            (48, 4)
        );
        assert_eq!(step, StepOutcome::Applied);
        assert_eq!(adam.steps(), 1);
        let saved = GpuTrainingState {
            scaler: Some(s),
            ..Default::default()
        };
        adam.save_checkpoint(&path, &saved)?;
        let mut s = saved.scaler.unwrap();
        let (_, step) = adam.mixed_precision_step_with_loss_as(dt, &[&x, &b], &mut s, |ys| {
            Ok((ys[0].sum()?, vec![x.clone(), bad.clone()]))
        })?;
        assert_eq!(step, StepOutcome::SkippedNonFinite);
        assert_eq!(adam.steps(), 1);
        assert_eq!(s.get_scale(), 2.);
        let (_, step) = adam.mixed_precision_step_with_loss_as(dt, &[&x, &b], &mut s, |ys| {
            Ok((ys[0].sum()?, vec![x.clone(), x.clone()]))
        })?;
        assert_eq!(step, StepOutcome::Applied);
        adam.model().sync_to_cpu()?;
        let expected = layer.weight.data();
        let mut s = adam.load_checkpoint(&path)?.scaler.unwrap();
        assert_eq!((adam.steps(), s.get_scale()), (1, 4.));
        let (_, step) = adam.mixed_precision_step_with_loss_as(dt, &[&x, &b], &mut s, |ys| {
            Ok((ys[0].sum()?, vec![x.clone(), x.clone()]))
        })?;
        assert_eq!(step, StepOutcome::Applied);
        assert_eq!((adam.steps(), s.get_scale()), (2, 8.));
        adam.model().sync_to_cpu()?;
        assert_eq!(layer.weight.data(), expected);
    }
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn mixed_mlp_adam_rejects_bad_modes_and_preserves_frozen_parameters() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(12);
    let model = Sequential::new()
        .add(Linear::new(3, 4, true, &mut rng)?)
        .add(Relu)
        .add(Linear::new(4, 2, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let params = model.parameters();
    params[0].set_requires_grad(false)?;
    let initial = params[0].data();
    let mut net = gpu.accelerate(&model)?;
    let x = gpu.upload(&Tensor::full(&[2, 3], 0.52, DType::F32)?)?;
    let t = gpu.upload(&Tensor::full(&[2, 2], 0.24, DType::F32)?)?;
    let mut s = scaler()?;
    assert!(
        net.mixed_precision_step_as(DType::F64, &x, Target::Mse(&t), 0.1, &mut s)
            .is_err()
    );
    let mut adam = net.adam(Default::default())?;
    for dt in [DType::BF16, DType::F16] {
        let (_, status) = adam.mixed_precision_step_as(dt, &x, Target::Mse(&t), &mut s)?;
        assert_eq!(status, StepOutcome::Applied);
    }
    if gpu.supports_f16() {
        let (_, status) = adam.mixed_precision_step(&x, Target::Mse(&t), &mut s)?;
        assert_eq!(status, StepOutcome::Applied);
    }
    adam.model().sync_to_cpu()?;
    assert_eq!(params[0].data(), initial);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn prepared_batches_and_adagrad_groups_preserve_optimizer_step_boundaries() -> Result<()> {
    use xiyiml::optim::AdagradConfig;
    use xiyiml_gpu::Device;
    let gpu = Gpu::new()?;
    let layer = Linear::new(2, 1, true, &mut Rng::new(8))?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::full(&[2, 2], 0.25, DType::F32)?;
    let y = Tensor::full(&[2, 1], 1., DType::F32)?;
    let mut s = scaler()?;
    let mut net = Device::Gpu(&gpu).bind(&layer)?;
    let b = net.prepare_mse(&x, &y)?;
    let cpu = Device::Cpu.bind(&layer)?.prepare_mse(&x, &y)?;
    assert!(
        net.mixed_precision_step_prepared(DType::F16, &cpu, 0.01, &mut s)
            .is_err()
    );
    assert_eq!(
        net.mixed_precision_step_prepared(DType::BF16, &b, 0.01, &mut s)?
            .1,
        StepOutcome::Applied
    );
    {
        let mut adam = net.adam(Default::default())?;
        assert_eq!(
            adam.mixed_precision_step_prepared(DType::F16, &b, &mut s)?
                .1,
            StepOutcome::Applied
        );
        assert_eq!(adam.steps(), 1);
    }
    let net = net.accelerated().unwrap();
    let mut opt = net.optimizer_by_name(
        &[(0.01, 0.), (0.02, 0.)],
        |name, _| usize::from(name.ends_with("bias")),
        AdagradConfig::default(),
    )?;
    let x = gpu.upload(&x)?;
    let y = gpu.upload(&y)?;
    let bad = gpu.upload(&Tensor::full(&[2, 1], f64::NAN, DType::F32)?)?;
    for (target, outcome) in [
        (&y, StepOutcome::Applied),
        (&bad, StepOutcome::SkippedNonFinite),
    ] {
        assert_eq!(
            net.mixed_optimize(&mut opt, DType::BF16, &x, Target::Mse(target), &mut s)?
                .1,
            outcome
        );
        assert_eq!(opt.steps(), 1);
    }
    Ok(())
}
