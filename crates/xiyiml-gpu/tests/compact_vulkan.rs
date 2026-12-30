use xiyiml::{
    DType, Result, Tensor,
    amp::StepOutcome,
    nn::{self, Module},
};
use xiyiml_gpu::{Gpu, GpuTensor16};

fn values(shape: &[usize], offset: usize, dtype: DType) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 7 + offset) % 43) as f32 / 8. - 2.)
            .collect(),
        shape.to_vec(),
    )?
    .to_dtype(dtype)
}

fn close(x: &GpuTensor16, reference: &Tensor) -> Result<()> {
    let eps = if x.dtype() == DType::F16 {
        0.001
    } else {
        0.008
    };
    assert_eq!(x.shape(), reference.shape());
    for (a, b) in x.to_cpu()?.data().iter().zip(reference.data()) {
        assert!((a - b).abs() <= eps * (1. + b.abs()), "{a} vs {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn local_response_norm_uses_packed_inputs_and_outputs() -> Result<()> {
    let gpu = Gpu::new()?;
    for dtype in [DType::F16, DType::BF16] {
        for (shape, size) in [
            (&[1, 5, 3][..], 4),
            (&[2, 4, 3, 3], 3),
            (&[2, 2, 5], 11),
            (&[1, 1, 1], 1),
        ] {
            let layer = nn::LocalResponseNorm::new(size, 0.25, 0.75, 1.5)?;
            let host = values(shape, 17, dtype)?;
            let seed = values(shape, 2, dtype)?;
            let x = gpu.upload16(&host)?;
            let dy = gpu.upload16(&seed)?;
            let f32_x = gpu.upload(&host.to_dtype(DType::F32)?)?;
            let f32_dy = gpu.upload(&seed.to_dtype(DType::F32)?)?;
            let expected = f32_x
                .local_response_norm(&layer)?
                .to_cpu()?
                .to_dtype(dtype)?;
            let f32_y = gpu.upload(&expected.to_dtype(DType::F32)?)?;
            let expected_dx = f32_x
                .local_response_norm_vjp(&layer, &f32_y, &f32_dy)?
                .to_cpu()?
                .to_dtype(dtype)?;
            let model = gpu.accelerate16(&layer, dtype)?;
            let before = gpu.transfer_stats();
            let y = x.local_response_norm(&layer)?;
            let dx = x.local_response_norm_vjp(&layer, &y, &dy)?;
            let grads = model.vjp(&[&x], &[&dy])?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.downloaded_bytes, stats.waits), (0, 0));
            close(&y, &expected)?;
            close(&dx, &expected_dx)?;
            close(grads.inputs[0].as_ref().unwrap(), &expected_dx)?;
            let bad = gpu.upload16(&values(&[2, 3], 2, dtype)?)?;
            assert!(bad.local_response_norm(&layer).is_err());
            assert!(x.local_response_norm_vjp(&layer, &y, &bad).is_err());
        }
    }
    Ok(())
}

fn half(gpu: &Gpu, values: &[f32], shape: &[usize]) -> Result<GpuTensor16> {
    gpu.upload16(&Tensor::from_f32_slice(values, shape)?.to_dtype(DType::F16)?)
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_axis_arithmetic_is_explicit_and_reversible() -> Result<()> {
    let gpu = Gpu::new()?;
    // 2048 + 1 rounds to 2048 with F16 arithmetic, so the final sum is zero.
    let x = half(
        &gpu,
        &[2048., 2048., 2048., 1., 1., 1., -2048., -2048., -2048.],
        &[3, 3],
    )?;
    for mean in [false, true] {
        let graph = nn::ForwardGraph::build(|g, x| {
            if mean {
                g.mean_dim(x, -2, true)
            } else {
                g.sum_dim(x, 0, true)
            }
        })?;
        let mut net = gpu.accelerate_graph16(&graph, DType::F16)?;
        let default = net.forward(&x)?.to_cpu()?;
        assert!(default.data().iter().all(|v| *v > 0.));
        net.set_f16_reductions(true)?;
        assert_eq!(net.forward(&x)?.to_cpu()?.data(), [0.; 3]);
        // An aligned word loads two independent reduction lanes. The
        // cancellation in the first must not affect the second.
        let pair = half(&gpu, &[2048., 2., 1., 3., -2048., 4.], &[3, 2])?;
        assert_eq!(
            net.forward(&pair)?.to_cpu()?.data(),
            [0., if mean { 3. } else { 9. }]
        );
        // Only the second lane must stay wide near the half range limit.
        let mixed = half(&gpu, &[2048., 65504., 1., 3., -2048., -65504.], &[3, 2])?;
        assert_eq!(
            net.forward(&mixed)?.to_cpu()?.data(),
            [0., if mean { 1. } else { 3. }]
        );
        let dy = half(&gpu, &[3.; 3], &[1, 3])?;
        let grads = net.vjp(&[&x], &[&dy])?;
        assert_eq!(
            grads.inputs[0].as_ref().unwrap().to_cpu()?.data(),
            [if mean { 1. } else { 3. }; 9]
        );
        net.set_f16_reductions(false)?;
        assert_eq!(net.forward(&x)?.to_cpu()?.data(), default.data());
        let mut bf = gpu.accelerate_graph16(&graph, DType::BF16)?;
        assert!(bf.set_f16_reductions(true).is_err());
        assert!(bf.set_f16_sgd(true).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_axis_tree_honors_precision_and_preserves_range() -> Result<()> {
    let gpu = Gpu::new()?;
    let graph = nn::ForwardGraph::build(|g, x| g.sum_dim(x, 0, false))?;
    let mut net = gpu.accelerate_graph16(&graph, DType::F16)?;
    for (width, stride) in [(513, 3), (1024, 1), (65536, 2), (65537, 2)] {
        let mut values = vec![0.; width * stride];
        // Lanes 0 and 64 combine before lane 32. Contiguous even rows
        // assign two terms to a lane. The second output must stay wide.
        let step = if stride == 1 { 2 } else { 1 };
        for (lane, a, b) in [(0, 2048., 65504.), (64, 1., 3.), (32, -2048., -65504.)] {
            let i = lane * step * stride;
            values[i] = a;
            if stride > 1 {
                values[i + 1] = b;
            }
        }
        if stride == 3 {
            // Odd tail. All three terms accumulate in one lane before the tree.
            for (row, term) in [(0, 2048.), (128, 1.), (256, -2048.)] {
                values[row * stride + 2] = term;
            }
        }
        let x = half(&gpu, &values, &[width, stride])?;
        for narrow in [false, true, false] {
            net.set_f16_reductions(narrow)?;
            let small = if narrow && width <= 65536 { 0. } else { 1. };
            assert_eq!(
                net.forward(&x)?.to_cpu()?.data(),
                [small, 3., small][..stride],
                "width={width} stride={stride} narrow={narrow}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_sgd_rounds_rate_checks_overflow_and_commits_atomically() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = nn::Linear::from_weights(
        Tensor::from_f32_slice(&[1., 1., 1.], &[1, 3])?,
        Some(Tensor::from_f32_slice(&[1.], &[1])?),
    )?;
    for p in layer.parameters() {
        p.set_requires_grad(true)?;
    }
    let gradients = [
        Some(half(&gpu, &[1.; 3], &[1, 3])?),
        Some(half(&gpu, &[1.], &[1])?),
    ];
    let mut model = gpu.accelerate16(&layer, DType::F16)?;
    let mut baseline = gpu.accelerate16(&layer, DType::F16)?;
    let rate = 1.0003;
    assert_eq!(
        baseline.apply_gradients(&gradients, rate)?,
        StepOutcome::Applied
    );
    assert!(baseline.parameters()[0].to_cpu()?.data()[0] < 0.);
    model.set_f16_sgd(true)?;
    for invalid in [1e-10, 65536., -0.1, f32::NAN] {
        assert!(model.apply_gradients(&gradients, invalid).is_err());
    }
    assert_eq!(
        model.apply_gradients(&gradients, rate)?,
        StepOutcome::Applied
    );
    assert_eq!(model.parameters()[0].to_cpu()?.data(), [0.; 3]);
    let bad = [gradients[0].clone(), Some(half(&gpu, &[65504.], &[1])?)];
    assert_eq!(
        model.apply_gradients(&bad, 2.)?,
        StepOutcome::SkippedNonFinite
    );
    assert_eq!(model.parameters()[0].to_cpu()?.data(), [0.; 3]);
    assert_eq!(model.parameters()[1].to_cpu()?.data(), [0.]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_arithmetic_checkpoint_restores_sgd_and_bias_sum_modes() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = nn::Linear::from_weights(
        Tensor::from_f32_slice(&[1.], &[1, 1])?,
        Some(Tensor::from_f32_slice(&[1.], &[1])?),
    )?;
    for p in layer.parameters() {
        p.set_requires_grad(true)?;
    }
    let path = std::env::temp_dir().join(format!(
        "xiyi-native-arithmetic-{}.safetensors",
        std::process::id()
    ));
    let x = half(&gpu, &[1.; 3], &[3, 1])?;
    let dy = half(&gpu, &[2048., 1., -2048.], &[3, 1])?;
    let gradients = [
        Some(half(&gpu, &[1.], &[1, 1])?),
        Some(half(&gpu, &[1.], &[1])?),
    ];
    for enabled in [true, false] {
        let mut src = gpu.accelerate16(&layer, DType::F16)?;
        src.set_f16_reductions(enabled)?;
        src.set_f16_sgd(enabled)?;
        src.adam(Default::default())?
            .save_checkpoint(&path, &Default::default(), None)?;
        let mut net = gpu.accelerate16(&layer, DType::F16)?;
        net.set_f16_reductions(!enabled)?;
        net.set_f16_sgd(!enabled)?;
        let _ = net.resume_adam(&path)?;
        std::fs::remove_file(&path).unwrap();
        let vjp = net.vjp(&[&x], &[&dy])?;
        let db = vjp.parameters[1].as_ref().unwrap().to_cpu()?.data()[0];
        assert_eq!(db, if enabled { 0. } else { 1. });
        assert_eq!(
            net.apply_gradients(&gradients, 1.0003)?,
            StepOutcome::Applied
        );
        assert_eq!(net.parameters()[1].to_cpu()?.data()[0] == 0., enabled);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_reduction_guards_keep_representable_outputs_finite() -> Result<()> {
    let gpu = Gpu::new()?;
    let graph = nn::ForwardGraph::build(|g, x| g.sum_dim(x, 0, true))?;
    let mut net = gpu.accelerate_graph16(&graph, DType::F16)?;
    net.set_f16_reductions(true)?;
    // A huge partial sum may be followed by cancellation. A long sum of
    // unit increments would stall at 2048 with serial F16 arithmetic.
    for (values, expected) in [
        (vec![65504., 65504., -65504.], 65504.),
        (vec![1.; 4096], 4096.),
    ] {
        let x = half(&gpu, &values, &[values.len(), 1])?;
        assert_eq!(net.forward(&x)?.to_cpu()?.item()?, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_broadcast_reduces_serial_and_parallel_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = half(&gpu, &[1.; 3], &[1, 3])?;
    for rows in [3, 64, 524288] {
        let graph = nn::ForwardGraph::build(|g, x| g.expand(x, &[rows, 3]))?;
        let mut net = gpu.accelerate_graph16(&graph, DType::F16)?;
        let mut values = vec![0.; rows * 3];
        if rows > 64 {
            // Each of the 128 lanes would otherwise stop after 2048 terms.
            values.fill(0.0625);
        } else {
            // The tree adds lane 2 to lane 0 before merging lane 1.
            let order = if rows == 3 { [0, 1, 2] } else { [0, 2, 1] };
            for (row, pair) in
                order
                    .into_iter()
                    .zip([[2048., 65504.], [1., 65504.], [-2048., -65504.]])
            {
                values[row * 3..row * 3 + 3].copy_from_slice(&[pair[0], pair[1], 1.]);
            }
        }
        let seed = half(&gpu, &values, &[rows, 3])?;
        for enabled in [false, true] {
            net.set_f16_reductions(enabled)?;
            let grad = net.vjp(&[&x], &[&seed])?;
            let expected = if rows > 64 {
                [32768.; 3]
            } else {
                [if enabled { 0. } else { 1. }, 65504., 3.]
            };
            assert_eq!(grad.inputs[0].as_ref().unwrap().to_cpu()?.data(), expected);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_spatial_gradients_respect_the_arithmetic_switch() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = xiyiml::random::Rng::new(37);
    let x = half(&gpu, &[1.; 4], &[1, 1, 4])?;
    let seed = half(&gpu, &[2048., -2048., 1., 0.], &[1, 1, 4])?;
    for transposed in [false, true] {
        let mut config = nn::ConvNdConfig::new(1, 1, vec![1]);
        config.transposed = transposed;
        config.bias = true;
        let conv = nn::ConvNd::new(config, &mut rng)?;
        conv.to_dtype(DType::F32)?;
        let mut net = gpu.accelerate16(&conv, DType::F16)?;
        for enabled in [false, true] {
            net.set_f16_reductions(enabled)?;
            let grad = net.vjp(&[&x], &[&seed])?;
            assert_eq!(grad.parameters.len(), 2);
            for param in grad.parameters {
                assert_eq!(
                    param.unwrap().to_cpu()?.item()?,
                    if enabled { 0. } else { 1. }
                );
            }
        }
    }

    let norm = nn::LayerNorm::new(2, 1e-5)?;
    norm.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate16(&norm, DType::F16)?;
    let x = half(&gpu, &[-1., 1.].repeat(4), &[4, 2])?;
    let seed = half(
        &gpu,
        &[2048., 2048., -2048., -2048., 1., 1., 0., 0.],
        &[4, 2],
    )?;
    let reference = net.forward(&x)?.to_cpu()?.data();
    for enabled in [false, true] {
        net.set_f16_reductions(enabled)?;
        let grad = net.vjp(&[&x], &[&seed])?;
        assert_eq!(grad.outputs[0].to_cpu()?.data(), reference);
        let expected = if enabled { 0. } else { 1. };
        assert_eq!(
            grad.parameters[0].as_ref().unwrap().to_cpu()?.data(),
            [-expected, expected]
        );
        assert_eq!(
            grad.parameters[1].as_ref().unwrap().to_cpu()?.data(),
            [expected; 2]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_conv_reduces_channels_in_both_directions_and_preserves_product_residuals() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = xiyiml::random::Rng::new(11);
    let x = half(
        &gpu,
        &[32., 128.125, 0.015625, -128.25, -32., 0.],
        &[1, 3, 2],
    )?;
    for transposed in [false, true] {
        let mut config = nn::ConvNdConfig::new(3, 3, vec![1]);
        config.bias = false;
        config.transposed = transposed;
        let conv = nn::ConvNd::new(config, &mut rng)?;
        conv.to_dtype(DType::F32)?;
        let mut weights = [1.; 9];
        weights[if transposed { 2 } else { 6 }] = 1. + 1. / 1024.;
        weights[8] = 1. + 1. / 1024.;
        conv.parameters()[0].assign(&weights)?;
        let mut net = gpu.accelerate16(&conv, DType::F16)?;
        for enabled in [false, true] {
            net.set_f16_reductions(enabled)?;
            let grad = net.vjp(&[&x], &[&x])?;
            let output = grad.outputs[0].to_cpu()?.data();
            let input = grad.inputs[0].as_ref().unwrap().to_cpu()?.data();
            // 32 + 2^-6 rounds back to 32 in half. Opposite F32 products
            // in channel 2 retain the exactly representable residual 2^-13.
            let expected = if enabled { 0. } else { 0.015625 };
            assert_eq!(output[0], expected);
            assert_eq!(input[2], expected);
            assert_eq!(output[5], 1. / 8192.);
            // Here the first addition has already rounded. Mixing it with the
            // last unrounded product would introduce a spurious -2^-13.
            let rounded = half(&gpu, &[128.125, 0.0625, -128.125], &[1, 3, 1])?;
            assert_eq!(
                net.forward(&rounded)?.to_cpu()?.data()[2],
                if enabled { 0. } else { 0.0625 }
            );
        }
    }
    Ok(())
}
