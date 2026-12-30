use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module},
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuTensor16};

fn values(n: usize, salt: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 13 + salt) % 39 + (i / 3) % 5) as f64 / 32. - 0.5)
        .collect()
}
fn close(got: &GpuTensor16, expected: &Tensor, dt: DType) -> Result<()> {
    assert_eq!(got.dtype(), dt);
    assert_eq!(got.shape(), expected.shape());
    assert_eq!(got.storage_bytes(), expected.numel().div_ceil(2) as u64 * 4);
    let tol = if dt == DType::F16 { 0.001 } else { 0.008 };
    for (i, (&a, b)) in got
        .to_cpu()?
        .data()
        .iter()
        .zip(expected.to_dtype(dt)?.data())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 3e-5 + tol * b.abs(),
            "{dt:?} element {i} in {:?}: {a} != {b}",
            got.shape()
        );
    }
    Ok(())
}

fn compare<M: Module + 'static>(gpu: &Gpu, model: &M, shape: &[usize]) -> Result<()> {
    model.to_dtype(DType::F32)?;
    for (i, p) in model.parameters().iter().enumerate() {
        p.assign(&values(p.numel(), i + 3))?;
    }
    let x = Tensor::new_with_dtype(values(shape.iter().product(), 1), shape, DType::F32)?;
    x.set_requires_grad(true)?;
    let y = model.forward(&x)?;
    let dy = Tensor::new_with_dtype(values(y.numel(), 2), y.shape(), DType::F32)?;
    let mut params = vec![x.clone()];
    params.extend(model.parameters());
    let grads = y.gradients(&params, Some(&dy), false)?;
    for dt in [DType::F16, DType::BF16] {
        let net = gpu.accelerate16(model, dt)?;
        let input = gpu.upload16(&x.to_dtype(dt)?)?;
        let seed = gpu.upload16(&dy.to_dtype(dt)?)?;
        let before = gpu.transfer_stats();
        let g = net.vjp(&[&input], &[&seed])?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                stats.submissions,
                stats.uploaded_bytes,
                stats.downloaded_bytes,
                stats.waits
            ),
            (1, 0, 0, 0)
        );
        close(&g.outputs[0], &y, dt)?;
        close(g.inputs[0].as_ref().unwrap(), &grads[0], dt)?;
        assert_eq!(g.parameters.len(), params.len() - 1);
        for (v, id) in g.parameters.iter().zip(net.parameter_ids()) {
            let j = params.iter().position(|p| p.id() == id).unwrap();
            close(v.as_ref().unwrap(), &grads[j], dt)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_convolution_and_adjoint_match_cpu_on_each_spatial_rank() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(37);
    for rank in 1..=3 {
        for transposed in [false, true] {
            let mut cfg = nn::ConvNdConfig::new(4, 6, vec![3; rank]);
            cfg.padding.fill(1);
            cfg.stride[rank - 1] = 2;
            cfg.dilation[0] = 2;
            cfg.groups = 2;
            cfg.transposed = transposed;
            cfg.output_padding[rank - 1] = usize::from(transposed);
            cfg.bias = rank != 2;
            let layer = nn::ConvNd::new(cfg, &mut rng)?;
            let mut shape = vec![2, 4];
            shape.extend(vec![5; rank]);
            compare(&gpu, &layer, &shape)?;
            compare(&gpu, &layer, &shape[1..])?;
        }
    }
    let layer = nn::Conv2d::new(
        nn::Conv2dConfig {
            in_channels: 3,
            out_channels: 3,
            groups: 3,
            kernel_size: [3, 1],
            padding: [1, 0],
            ..Default::default()
        },
        &mut rng,
    )?;
    let net = nn::Sequential::new().add(layer).add(nn::Relu);
    compare(&gpu, &net, &[1, 3, 5, 7])?;
    let bad = gpu.upload16(&Tensor::full(&[3, 2, 5, 7], 1., DType::F16)?)?;
    assert!(gpu.accelerate16(&net, DType::F16)?.forward(&bad).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_affine_norms_handle_odd_rows_groups_and_multi_axis_weights() -> Result<()> {
    let gpu = Gpu::new()?;
    for width in [3, 8, 257] {
        compare(&gpu, &nn::LayerNorm::new(width, 1e-5)?, &[5, width])?;
        compare(&gpu, &nn::RmsNorm::new(width, 1e-5)?, &[5, width])?;
    }
    compare(
        &gpu,
        &nn::LayerNorm::with_shape(&[3, 5], 1e-5)?.with_bias(false),
        &[5, 3, 5],
    )?;
    compare(&gpu, &nn::LayerNorm::new(5, 1e-5)?.affine(false), &[9, 5])?;
    compare(&gpu, &nn::GroupNorm::new(3, 9, 1e-5)?, &[5, 9, 3, 5])?;
    compare(
        &gpu,
        &nn::InstanceNorm2d::new(3, 1e-5)?.affine(true),
        &[3, 5, 7],
    )?;
    let net = gpu.accelerate16(&nn::GroupNorm::new(3, 3, 1e-5)?.affine(false), DType::F16)?;
    let bad = gpu.upload16(&Tensor::full(&[1, 3], 1., DType::F16)?)?;
    assert!(net.forward(&bad).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_norm_training_handles_frozen_affine_parts_and_no_input_grad() -> Result<()> {
    use xiyiml::amp::{GradScaler, GradScalerConfig, StepOutcome};
    use xiyiml_gpu::Target;
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let x = gpu.upload16(&Tensor::new_with_dtype(values(55, 2), [11, 5], dt)?)?;
        let target = gpu.upload(&Tensor::new_with_dtype(values(55, 5), [11, 5], DType::F32)?)?;
        for frozen in 0..2 {
            let layer = nn::LayerNorm::new(5, 1e-5)?;
            layer.to_dtype(DType::F32)?;
            let params = layer.parameters();
            params[frozen].set_requires_grad(false)?;
            let mut model = gpu.accelerate16(&layer, dt)?;
            let mut scaler = GradScaler::new(GradScalerConfig {
                init_scale: 4.,
                ..Default::default()
            })?;
            let saved = params.iter().map(Tensor::data).collect::<Vec<_>>();
            let before = gpu.transfer_stats();
            let (_, status) = model.step(&x, Target::Mse(&target), 0.25, &mut scaler)?;
            assert_eq!(status, StepOutcome::Applied);
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
                (0, 4, 1)
            );
            model.sync_to_cpu()?;
            assert_eq!(params[frozen].data(), saved[frozen]);
            assert_ne!(params[1 - frozen].data(), saved[1 - frozen]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_pool_windows_and_overlap_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    for rank in 1..=3 {
        let mut shape = vec![3];
        shape.extend(vec![5; rank]);
        let mut cfg = nn::PoolConfig::new(vec![3; rank]);
        cfg.stride.fill(2);
        cfg.padding.fill(1);
        cfg.ceil_mode = true;
        for count in [true, false] {
            cfg.count_include_pad = count;
            compare(&gpu, &nn::PoolNd::avg(cfg.clone())?, &shape)?;
            compare(
                &gpu,
                &nn::AdaptivePoolNd::new(vec![4; rank], count)?,
                &shape,
            )?;
        }
        cfg.dilation[0] = 2;
        compare(&gpu, &nn::PoolNd::max(cfg)?, &shape)?;
        compare(
            &gpu,
            &nn::LpPoolNd::new(2., nn::PoolConfig::new(vec![2; rank]))?,
            &shape,
        )?;
    }
    compare(
        &gpu,
        &nn::MaxPool2d::new([2; 2], [2; 2], [0; 2])?,
        &[2, 3, 5, 7],
    )?;
    compare(
        &gpu,
        &nn::AdaptivePoolAxes::new([None, Some(2)], true)?,
        &[1, 3, 5, 7],
    )?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_broadcast_gathers_repeated_axes_with_single_rounding() -> Result<()> {
    let gpu = Gpu::new()?;
    let make = |shape: &[usize], s: usize| -> Result<Tensor> {
        let t = Tensor::new_with_dtype(
            values(shape.iter().product(), s)
                .into_iter()
                .map(|v| v + 1.)
                .collect(),
            shape,
            DType::F32,
        )?;
        t.set_requires_grad(true)?;
        Ok(t)
    };
    let a = make(&[3, 1, 5], 1)?;
    let b = make(&[1, 97, 1], 3)?;
    let c = make(&[2, 3, 1, 1], 7)?;
    for op in 0..12 {
        let count = if op == 10 {
            1
        } else if op == 11 {
            3
        } else {
            2
        };
        let graph = nn::ForwardGraph::build_multi(count, |g, x| {
            let y = match op {
                0 => g.add(x[0], x[1])?,
                1 => g.sub(x[0], x[1])?,
                2 => g.mul(x[0], x[1])?,
                3 => g.div(x[0], x[1])?,
                4 => g.minimum(x[0], x[1])?,
                5 => g.maximum(x[0], x[1])?,
                6 => g.atan2(x[0], x[1])?,
                7 => g.logaddexp(x[0], x[1])?,
                8 => g.logaddexp2(x[0], x[1])?,
                9 => g.hypot(x[0], x[1])?,
                10 => g.expand(x[0], &[2, 3, 97, 5])?,
                _ => {
                    let v = g.silu(x[0])?;
                    let product = g.mul(v, x[1])?;
                    g.add(product, x[2])?
                }
            };
            Ok(vec![y])
        })?;
        let inputs = [&a, &b, &c];
        let y = graph.forward_multi(&inputs[..count])?.remove(0);
        let seed = make(&y.shape(), 9)?;
        let grads = y.gradients(
            &[a.clone(), b.clone(), c.clone()][..count],
            Some(&seed),
            false,
        )?;
        for dt in [DType::F16, DType::BF16] {
            let net = gpu.accelerate_graph16(&graph, dt)?;
            let upload = |v: &Tensor| gpu.upload16(&v.to_dtype(dt)?);
            let ga = upload(&a)?;
            let gb = upload(&b)?;
            let gc = upload(&c)?;
            let dy = upload(&seed)?;
            let before = gpu.transfer_stats();
            let g = net.vjp(&[&ga, &gb, &gc][..count], &[&dy])?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (
                    stats.submissions,
                    stats.downloaded_bytes,
                    stats.uploaded_bytes
                ),
                (1, 0, 0)
            );
            close(&g.outputs[0], &y, dt)?;
            for (got, expected) in g.inputs.iter().zip(&grads) {
                close(got.as_ref().unwrap(), expected, dt)?;
            }
            if op == 0 {
                close(&ga.add(&gb)?, &y, dt)?;
                assert!(ga.add(&gc.reshape(&[6])?).is_err());
                assert!(ga.broadcast_to(&[5]).is_err());
                assert!(ga.broadcast_to(&[1 << 24, 3, 1 << 24, 5]).is_err());
            }
        }
    }
    Ok(())
}

fn tracked(gpu: &Gpu, mut layer: impl Module + 'static, shape: &[usize]) -> Result<()> {
    layer.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(values(shape.iter().product(), 3), shape, DType::F32)?;
    x.set_requires_grad(true)?;
    let seed = Tensor::new_with_dtype(values(x.numel(), 5), shape, DType::F32)?;
    for dt in [DType::F16, DType::BF16] {
        layer.set_training(true);
        let mut net = gpu.accelerate16(&layer, dt)?;
        let input = gpu.upload16(&x.to_dtype(dt)?)?;
        let dy = gpu.upload16(&seed.to_dtype(dt)?)?;
        for train in [true, false, true] {
            net.set_training(train);
            layer.set_training(train);
            let y = layer.forward(&x)?;
            let expected = layer
                .named_buffers()
                .iter()
                .map(|(_, v)| v.copy())
                .collect::<Vec<_>>();
            let mut params = vec![x.clone()];
            params.extend(layer.parameters());
            let grads = y.gradients(&params, Some(&seed), false)?;
            let before = gpu.transfer_stats();
            let g = net.vjp(&[&input], &[&dy])?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (
                    stats.submissions,
                    stats.downloaded_bytes,
                    stats.uploaded_bytes
                ),
                (1, 0, 0)
            );
            close(&g.outputs[0], &y, dt)?;
            close(g.inputs[0].as_ref().unwrap(), &grads[0], dt)?;
            for (got, v) in g.parameters.iter().zip(&grads[1..]) {
                close(got.as_ref().unwrap(), v, dt)?;
            }
            net.sync_to_cpu()?;
            for ((_, buffer), v) in layer.named_buffers().iter().zip(expected) {
                if buffer.dtype() == DType::I64 {
                    assert_eq!(buffer.data_i64()?, v.data_i64()?);
                } else {
                    for (a, b) in buffer.data().into_iter().zip(v.data()) {
                        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn tracked_norm_training_eval_and_device_history() -> Result<()> {
    let gpu = Gpu::new()?;
    tracked(&gpu, nn::BatchNorm1d::new(3, 1e-5, 0.15)?, &[5, 3])?;
    tracked(
        &gpu,
        nn::BatchNorm2d::with_momentum(3, 1e-5, None)?,
        &[2, 3, 3, 5],
    )?;
    tracked(
        &gpu,
        nn::BatchNorm3d::new(3, 1e-5, 0.1)?.affine(false),
        &[2, 3, 2, 3, 4],
    )?;
    tracked(
        &gpu,
        nn::InstanceNorm1d::new(3, 1e-5)?.track_running_stats(true),
        &[3, 5],
    )?;
    tracked(
        &gpu,
        nn::InstanceNorm2d::new(3, 1e-5)?
            .track_running_stats(true)
            .affine(true),
        &[2, 3, 3, 5],
    )?;
    compare(
        &gpu,
        &nn::BatchNorm1d::new(3, 1e-5, 0.1)?.track_running_stats(false),
        &[3, 3, 2],
    )?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn tracked_norm_adam_checkpoint_and_skip_are_atomic() -> Result<()> {
    use xiyiml::{
        amp::{GradScaler, GradScalerConfig, StepOutcome},
        optim::AdamConfig,
    };
    use xiyiml_gpu::{GpuTrainingState, Target};
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let path = std::env::temp_dir().join(format!(
            "packed-norm-{}-{dt:?}.safetensors",
            std::process::id()
        ));
        let layer = nn::BatchNorm1d::with_momentum(3, 1e-5, None)?;
        layer.to_dtype(DType::F32)?;
        let x = gpu.upload16(&Tensor::new_with_dtype(values(15, 3), [5, 3], dt)?)?;
        let bad = gpu.upload16(&Tensor::new_with_dtype(vec![f64::NAN; 15], [5, 3], dt)?)?;
        let y = gpu.upload(&Tensor::full(&[5, 3], 0.1, DType::F32)?)?;
        let mut first = gpu.accelerate16(&layer, dt)?;
        let mut next = gpu.accelerate16(&layer, dt)?;
        assert_eq!(first.running_bytes(), (3 * 2 + 5) * 4);
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 4.,
            ..Default::default()
        })?;
        let mut opt = first.adam(AdamConfig::default())?;
        let before = gpu.transfer_stats();
        assert_eq!(
            opt.step(&x, Target::Mse(&y), &mut scaler)?.1,
            StepOutcome::Applied
        );
        assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 4);
        opt.save_checkpoint(&path, &GpuTrainingState::default(), None)?;
        assert_eq!(
            opt.step(&bad, Target::Mse(&y), &mut scaler)?.1,
            StepOutcome::SkippedNonFinite
        );
        let (mut restored, _, _) = next.resume_adam(&path)?;
        std::fs::remove_file(path)?;
        for model in [&mut opt, &mut restored] {
            model.model().sync_to_cpu()?;
            assert_eq!(layer.num_batches_tracked.data_i64()?, [1]);
            assert_eq!(
                model.step(&x, Target::Mse(&y), &mut scaler)?.1,
                StepOutcome::Applied
            );
            model.set_training(false);
        }
        assert_eq!(
            opt.model().forward(&x)?.to_cpu()?.data(),
            restored.model().forward(&x)?.to_cpu()?.data()
        );
    }
    Ok(())
}
