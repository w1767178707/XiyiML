use xiyiml::{
    DType, Result, Tensor,
    nn::{
        self,
        FractionalPoolOutput::{Ratio, Size},
        InterpolationMode::*,
        Module,
        PaddingMode::*,
    },
    random::Rng,
};
use xiyiml_gpu::{Accelerated16, Gpu, GpuTensor16};

const TYPES: [DType; 2] = [DType::F16, DType::BF16];

fn data(shape: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 17 + offset) % 83) as f32 / 32. - 1.25)
            .collect(),
        shape.to_vec(),
    )
}

fn close(got: &GpuTensor16, expected: &Tensor) -> Result<()> {
    assert_eq!(got.shape(), expected.shape());
    assert_eq!(
        got.storage_bytes(),
        (expected.numel().div_ceil(2) * 4) as u64
    );
    let tol = if got.dtype() == DType::F16 {
        0.001
    } else {
        0.008
    };
    for (i, (&a, b)) in got
        .to_cpu()?
        .data()
        .iter()
        .zip(expected.to_dtype(got.dtype())?.data())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 2e-5 + tol * b.abs(),
            "{:?}[{i}] {a} != {b}",
            got.shape()
        );
    }
    Ok(())
}

fn compare(gpu: &Gpu, net: &Accelerated16, model: &dyn Module, shape: &[usize]) -> Result<()> {
    let x = data(shape, 3)?;
    x.set_requires_grad(true)?;
    let y = model.forward(&x)?;
    let dy = data(&y.shape(), 7)?;
    let mut args = vec![x.clone()];
    args.extend(model.parameters());
    let grads = y.gradients(&args, Some(&dy), false)?;
    let input = gpu.upload16(&x.to_dtype(net.dtype())?)?;
    let seed = gpu.upload16(&dy.to_dtype(net.dtype())?)?;
    let before = gpu.transfer_stats();
    let g = net.vjp(&[&input], &[&seed])?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.downloaded_bytes, stats.waits, stats.submissions),
        (0, 0, 1)
    );
    close(&g.outputs[0], &y)?;
    close(g.inputs[0].as_ref().unwrap(), &grads[0])?;
    for (id, v) in net.parameter_ids().iter().zip(g.parameters) {
        let idx = args.iter().position(|t| t.id() == *id).unwrap();
        close(v.as_ref().unwrap(), &grads[idx])?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_padding_crops_overlap_and_padded_convolution() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in TYPES {
        for (shape, pad, mode) in [
            (&[3, 5, 7][..], &[-2, 2, 1, 0][..], Reflect),
            (&[1, 3, 5, 7], &[4, 5, 1, 4, 2, 2], Reflect),
            (&[1, 3, 5, 7], &[-2, 3, 0, 0, 2, -1], Circular),
            (&[3, 1, 5], &[6, -2, 3, 4], Replicate),
            (&[2, 3, 5, 7], &[-3, 0, 1, 2, 0, -1, 1, 1], Constant(-0.75)),
            (&[2, 3, 5, 7], &[1, 0, 0, -1, 2, 0, -1, 0], Circular),
        ] {
            let mut graph = nn::ForwardGraph::new();
            graph.pad(graph.input(), pad, mode)?;
            compare(&gpu, &gpu.accelerate_graph16(&graph, dt)?, &graph, shape)?;
        }
        let layer = nn::ReflectionPad2d::new([2, 3, 1, 1]);
        let net = gpu.accelerate16(&layer, dt)?;
        compare(&gpu, &net, &layer, &[2, 3, 5])?;
        let x = gpu.upload16(&data(&[5, 5], 0)?.to_dtype(dt)?)?;
        assert!(net.forward(&x).is_err());
        assert!(x.pad(&[5, 1], Reflect).is_err());
        assert!(x.pad(&[2, -4], Circular).is_err());
        assert!(x.pad(&[1], Replicate).is_err());
        assert!(x.pad_vjp(&[1, 1], Replicate, &x).is_err());

        let conv = nn::ConfiguredConv::new(
            2,
            4,
            [2, 2],
            nn::ConfiguredConvOptions {
                padding_mode: nn::ConvPaddingMode::Circular,
                padding: nn::ConvPadding::Explicit([[0, 2], [1, 0]]),
                groups: 2,
                ..Default::default()
            },
            true,
            &mut Rng::new(12),
        )?;
        conv.to_dtype(DType::F32)?;
        for p in conv.parameters() {
            p.assign(&vec![0.25; p.numel()])?;
        }
        compare(&gpu, &gpu.accelerate16(&conv, dt)?, &conv, &[2, 2, 5, 7])?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_interpolation_filter_order_and_singletons() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in TYPES {
        for (shape, size, mode, align) in [
            (&[2, 3, 7][..], &[11][..], Linear, false),
            (&[1, 3, 7], &[1], Area, false),
            (&[1, 3, 5, 7], &[1, 1], Bilinear, true),
            (&[2, 3, 5, 7], &[7, 3], Bicubic, false),
            (&[1, 3, 5, 7], &[3, 7], InterArea, false),
            (&[1, 3, 2, 5, 7], &[5, 5, 3], Trilinear, true),
            (&[1, 3, 2, 5, 7], &[3, 1, 1], Trilinear, false),
            (&[2, 3, 3, 1, 7], &[1, 3, 5], NearestExact, false),
            (&[1, 3, 2, 5, 7], &[5, 1, 3], Nearest, false),
        ] {
            let layer = nn::Upsample {
                output_size: size.to_vec(),
                mode,
                align_corners: align,
            };
            compare(&gpu, &gpu.accelerate16(&layer, dt)?, &layer, shape)?;
        }
        for mode in [Bilinear, Bicubic, Lanczos] {
            let mut graph = nn::ForwardGraph::new();
            graph.interpolate_antialias(graph.input(), [3, 4], mode, false)?;
            compare(
                &gpu,
                &gpu.accelerate_graph16(&graph, dt)?,
                &graph,
                &[1, 3, 7, 9],
            )?;
        }
        for mode in [Bilinear, Nearest, InterArea, Lanczos] {
            let mut layer = nn::InterpolationOptions::scaled(mode, [1.65, 0.86]);
            layer.antialias = matches!(mode, Lanczos);
            compare(&gpu, &gpu.accelerate16(&layer, dt)?, &layer, &[1, 3, 7, 9])?;
        }
        let x = gpu.upload16(&data(&[1, 2, 3], 1)?.to_dtype(dt)?)?;
        assert!(x.interpolate(&[5], Bilinear, false).is_err());
        assert!(x.interpolate_vjp(&[5], Linear, false, &x).is_err());
        assert!(x.interpolate(&[0], Linear, false).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_fractional_winners_seeded_and_explicit_samples() -> Result<()> {
    let gpu = Gpu::new()?;
    let pool = nn::FractionalMaxPool2d::new([3, 4], Ratio([0.55, 0.6]), 9)?;
    let volume = nn::FractionalMaxPool3d::new([2, 3, 2], Size([1, 5, 5]), 19)?;
    for dt in TYPES {
        for (shape, rank) in [(&[3, 9, 11][..], 2), (&[1, 3, 5, 9, 10], 3)] {
            let x = data(shape, 1)?;
            x.set_requires_grad(true)?;
            let gx = gpu.upload16(&x.to_dtype(dt)?)?;
            let samples = Tensor::from_f32_values(
                (0..3 * rank).map(|j| j as f32 / 16.).collect(),
                vec![1, 3, rank],
            )?;
            let ((y, indices), pass) = if rank == 2 {
                (
                    pool.forward_with_samples(&x, &samples)?,
                    gx.fractional_max_pool2d(&pool, &samples)?,
                )
            } else {
                (
                    volume.forward_with_samples(&x, &samples)?,
                    gx.fractional_max_pool3d(&volume, &samples)?,
                )
            };
            close(&pass.output, &y)?;
            assert_eq!(indices.data_i64()?, pass.indices()?.data_i64()?);
            let dy = data(&y.shape(), 2)?;
            let dx = y.gradients(&[x], Some(&dy), false)?;
            close(&pass.backward(&gpu.upload16(&dy.to_dtype(dt)?)?)?, &dx[0])?;
            assert!(pass.backward(&gx).is_err());
            if rank == 2 {
                assert!(
                    gx.fractional_max_pool2d(&pool, &Tensor::full(&[1, 3, 2], 1., DType::F32)?)
                        .is_err()
                );
            } else {
                let mut net = gpu.accelerate16(&volume, dt)?;
                for _ in 0..2 {
                    compare(&gpu, &net, &volume, shape)?;
                }
                net.eval();
                compare(&gpu, &net, &volume, shape)?;
                let expected = volume.rng_states();
                net.sync_to_cpu()?;
                assert_eq!(volume.rng_states(), expected);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_shared_fractional_stream_adam_resume_and_skip() -> Result<()> {
    use xiyiml::{
        amp::{GradScaler, GradScalerConfig, StepOutcome},
        optim::AdamConfig,
    };
    use xiyiml_gpu::{GpuTrainingState, Target};
    let gpu = Gpu::new()?;
    for dt in TYPES {
        let pool = nn::FractionalMaxPool2d::new([3, 3], Size([5, 6]), u64::MAX - 9)?;
        let mut graph = nn::ForwardGraph::new();
        let a = graph.apply(graph.input(), &pool)?;
        let b = graph.apply(graph.input(), &pool)?;
        graph.add(a, b)?;
        let net = gpu.accelerate_graph16(&graph, dt)?;
        let shape = [1, 3, 9, 11];
        compare(&gpu, &net, &graph, &shape)?;
        let expected = pool.rng_states();
        net.sync_to_cpu()?;
        assert_eq!(pool.rng_states(), expected);
        // Both graph nodes consume consecutive samples even when detached
        // model inference has not yet synchronized the host generator.
        let input = data(&shape, 5)?;
        let x = gpu.upload16(&input.to_dtype(dt)?)?;
        let output = net.forward(&x)?;
        assert_eq!(pool.rng_states(), expected);
        close(&output, &graph.forward(&input)?)?;

        let linear = nn::Linear::new(11, 11, true, &mut Rng::new(47))?;
        let mut train = nn::ForwardGraph::new();
        let x0 = train.apply_named(train.input(), "linear", &linear)?;
        train.apply_named(x0, "pool", &pool)?;
        train.to_dtype(DType::F32)?;
        let mut first = gpu.accelerate_graph16(&train, dt)?;
        let mut next = gpu.accelerate_graph16(&train, dt)?;
        let mut opt = first.adam(AdamConfig::default())?;
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 4.,
            ..Default::default()
        })?;
        let y = gpu.upload(&data(&[1, 3, 5, 6], 6)?)?;
        let bad = gpu.upload(&Tensor::full(&[1, 3, 5, 6], f64::NAN, DType::F32)?)?;
        let path = std::env::temp_dir().join(format!(
            "compact-fractional-{}-{dt:?}.safetensors",
            std::process::id()
        ));
        let before = gpu.transfer_stats();
        assert_eq!(
            opt.step(&x, Target::Mse(&y), &mut scaler)?.1,
            StepOutcome::Applied
        );
        assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 4);
        opt.save_checkpoint(&path, &GpuTrainingState::default(), None)?;
        opt.model().sync_to_cpu()?;
        let state = pool.rng_states();
        assert_eq!(
            opt.step(&x, Target::Mse(&bad), &mut scaler)?.1,
            StepOutcome::SkippedNonFinite
        );
        opt.model().sync_to_cpu()?;
        assert_eq!(pool.rng_states(), state);
        let (mut resumed, _, _) = next.resume_adam(&path)?;
        std::fs::remove_file(path)?;
        resumed.model().sync_to_cpu()?;
        assert_eq!(pool.rng_states(), state);
        for m in [&mut opt, &mut resumed] {
            assert_eq!(
                m.step(&x, Target::Mse(&y), &mut scaler)?.1,
                StepOutcome::Applied
            );
        }
        assert_eq!(
            opt.model().forward(&x)?.to_cpu()?.data(),
            resumed.model().forward(&x)?.to_cpu()?.data()
        );
    }
    Ok(())
}
