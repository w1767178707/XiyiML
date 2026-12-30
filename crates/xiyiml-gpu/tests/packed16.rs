use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::Gpu;

#[test]
#[ignore = "requires Vulkan"]
fn compact_binary_and_square_match_one_rounded_f32_operation() -> Result<()> {
    let cards = Gpu::adapter_profiles()?;
    let mut tested = 0;
    for (index, card) in cards.iter().enumerate() {
        if card.compute_limit_error.is_some() {
            continue;
        }
        let gpu = Gpu::at_index(index)?;
        check_binary_precision(&gpu)?;
        check_finite_halves(&gpu)?;
        println!(
            "Compact F16/BF16 arithmetic and VJP passed on {}",
            gpu.name()
        );
        tested += 1;
    }
    assert!(tested > 0);
    Ok(())
}

// Cover every finite F16 encoding in the left operand, with a deterministic
// permutation of the same set on the right. Also exercise signed zeros.
fn check_finite_halves(gpu: &Gpu) -> Result<()> {
    let a: Vec<u16> = (0..=u16::MAX).filter(|x| x & 0x7c00 != 0x7c00).collect();
    let b = (0..a.len())
        .map(|i| a[(i * 7919 + 173) % a.len()])
        .collect();
    let shape = vec![a.len()];
    let x = gpu.upload16(&Tensor::from_f16_bits(a, shape.clone())?)?;
    let y = gpu.upload16(&Tensor::from_f16_bits(b, shape)?)?;
    let (u, v) = (x.to_f32()?, y.to_f32()?);
    for (op, result, reference) in [
        ("add", x.add(&y)?, u.add(&v)?),
        ("sub", x.sub(&y)?, u.sub(&v)?),
        ("mul", x.mul(&y)?, u.mul(&v)?),
        ("square", x.square()?, u.square()?),
    ] {
        let got = result.to_cpu()?.data_f16_bits()?;
        let want = reference.pack16(DType::F16)?.to_cpu()?.data_f16_bits()?;
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a, b, "{} {op} at index {i}", gpu.name());
        }
    }
    Ok(())
}

fn check_binary_precision(gpu: &Gpu) -> Result<()> {
    let graph = ForwardGraph::build_multi(2, |g, x| Ok(vec![g.mul(x[0], x[1])?, g.square(x[0])?]))?;
    // Tie-to-even in both directions, minimum and maximum safe exponents,
    // cancellation, overflow, special values and an unpaired final element.
    let tiny = 2f32.powi(-24);
    let a = [
        128.,
        128.125,
        1.5,
        -1.5,
        0.0625 + 1024. * tiny,
        32752.,
        1. / 128.,
        255.875,
        65504.,
        0.5,
        tiny,
        -0.,
        f32::INFINITY,
        f32::NAN,
        0.03125,
        -1.,
        2.5,
    ];
    let b = [
        0.0625,
        0.0625,
        1. + 1. / 1024.,
        1. + 3. / 1024.,
        -0.0625,
        32752.,
        1. / 128.,
        -255.875,
        2.,
        0.75,
        1.,
        -1.,
        -1.,
        1.,
        -0.03125 + tiny * 256.,
        1.,
        -3.,
    ];
    for dtype in [DType::F16, DType::BF16] {
        let upload =
            |v: &[f32]| gpu.upload16(&Tensor::from_f32_slice(v, &[v.len()])?.to_dtype(dtype)?);
        let bits = |t: &Tensor| match dtype {
            DType::F16 => t.data_f16_bits(),
            _ => t.data_bf16_bits(),
        };
        let (x, y) = (upload(&a)?, upload(&b)?);
        let (u, v) = (x.to_f32()?, y.to_f32()?);
        for (got, wide) in [
            (x.add(&y)?, u.add(&v)?),
            (x.sub(&y)?, u.sub(&v)?),
            (x.mul(&y)?, u.mul(&v)?),
            (x.square()?, u.square()?),
        ] {
            assert_eq!(bits(&got.to_cpu()?)?, bits(&wide.pack16(dtype)?.to_cpu()?)?);
        }
        let net = gpu.accelerate_graph16(&graph, dtype)?;
        let grads = net.vjp(&[&x, &y], &[&x, &y])?;
        let squared = bits(&u.square()?.pack16(dtype)?.to_cpu()?)?;
        assert_eq!(bits(&grads.outputs[1].to_cpu()?)?, squared);
        assert_eq!(bits(&grads.inputs[1].as_ref().unwrap().to_cpu()?)?, squared);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_transpose_preserves_raw_bits_in_both_graph_directions() -> Result<()> {
    let gpu = Gpu::new()?;
    let graph = ForwardGraph::build(|g, x| g.transpose(x, 1, 0))?;
    for dtype in [DType::F16, DType::BF16] {
        let net = gpu.accelerate_graph16(&graph, dtype)?;
        let bits = |t: &Tensor| match dtype {
            DType::F16 => t.data_f16_bits(),
            _ => t.data_bf16_bits(),
        };
        for width in [1, 3, 4] {
            // Include a noncanonical NaN, negative zero and subnormals.
            let mut raw: Vec<u16> = (0..15 * width as u16).collect();
            raw[0] = 0x7fc1;
            raw[1] = 0x8000;
            let shape = vec![3, 5, width];
            let cpu = match dtype {
                DType::F16 => Tensor::from_f16_bits(raw.clone(), shape)?,
                _ => Tensor::from_bf16_bits(raw.clone(), shape)?,
            };
            let x = gpu.upload16(&cpu)?;
            let mut expected = Vec::new();
            for col in 0..5 {
                for row in 0..3 {
                    let start = (row * 5 + col) * width;
                    expected.extend_from_slice(&raw[start..start + width]);
                }
            }
            let y = x.permute(&[1, 0, 2])?;
            assert_eq!(y.shape(), &[5, 3, width]);
            assert_eq!(bits(&y.to_cpu()?)?, expected);
            let grads = net.vjp(&[&x], &[&y])?;
            assert_eq!(bits(&grads.outputs[0].to_cpu()?)?, expected);
            assert_eq!(bits(&grads.inputs[0].as_ref().unwrap().to_cpu()?)?, raw);
            assert!(x.permute(&[0, 0, 2]).is_err());
            assert!(x.transpose(1, 3).is_err());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_shuffle_graph_uses_inverse_layouts_for_gradients() -> Result<()> {
    use xiyiml::nn::{ChannelShuffle, PixelShuffle, PixelUnshuffle, Unflatten};
    let gpu = Gpu::new()?;
    let split = Unflatten::new(-1, vec![-1, 2, 3])?;
    let shuffle = ChannelShuffle::new(3)?;
    let up = PixelShuffle::new(2)?;
    let down = PixelUnshuffle::new(2)?;
    let graph = ForwardGraph::build_multi(1, |g, xs| {
        let x = g.apply(xs[0], &split)?;
        let x = g.apply(x, &shuffle)?;
        let y = g.apply(x, &up)?;
        Ok(vec![y, g.apply(y, &down)?])
    })?;
    let cpu = Tensor::from_f32_values((0..144).map(|i| i as f32).collect(), vec![2, 72])?;
    let channels = shuffle.forward(&split.forward(&cpu)?)?;
    let pixels = up.forward(&channels)?;
    for dtype in [DType::F16, DType::BF16] {
        let model = gpu.accelerate_graph16(&graph, dtype)?;
        let x = gpu.upload16(&cpu.to_dtype(dtype)?)?;
        let y = gpu.upload16(&pixels.to_dtype(dtype)?)?;
        let z = gpu.upload16(&channels.to_dtype(dtype)?)?;
        let before = gpu.transfer_stats();
        let grads = model.vjp(&[&x], &[&y, &z])?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (stats.downloaded_bytes, stats.uploaded_bytes, stats.waits),
            (0, 0, 0)
        );
        assert_eq!(grads.outputs[0].to_cpu()?.data(), pixels.data());
        assert_eq!(grads.outputs[1].to_cpu()?.data(), channels.data());
        let dx = grads.inputs[0].as_ref().unwrap();
        assert_eq!(dx.shape(), &[2, 72]);
        assert_eq!(
            dx.to_cpu()?.data(),
            cpu.data().iter().map(|v| v * 2.).collect::<Vec<_>>()
        );
        assert!(x.channel_shuffle(0).is_err());
        assert!(y.pixel_unshuffle(3).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn storage_round_trips_and_odd_row_products() -> Result<()> {
    let gpu = Gpu::new()?;
    for dtype in [DType::F16, DType::BF16] {
        let a = Tensor::from_f32_values(
            vec![
                0.,
                -0.,
                1.001,
                1.002,
                -1.,
                0.000000059604645,
                1e-8,
                65504.,
                65520.,
                f32::INFINITY,
                f32::NAN,
            ],
            vec![11],
        )?;
        let low = a.to_dtype(dtype)?;
        let uploaded = gpu.upload16(&low)?;
        assert_eq!(uploaded.storage_bytes(), 24);
        let start = gpu.transfer_stats();
        let restored = uploaded.to_cpu()?;
        assert_eq!(gpu.transfer_stats().since(start).downloaded_bytes, 24);
        let bits = |x: &Tensor| {
            if dtype == DType::F16 {
                x.data_f16_bits()
            } else {
                x.data_bf16_bits()
            }
        };
        assert_eq!(bits(&restored)?, bits(&low)?);
        let packed = gpu.upload(&a)?.pack16(dtype)?;
        for output in [packed.to_cpu()?, packed.to_f32()?.to_cpu()?] {
            for (v, e) in output.data().iter().zip(low.data()) {
                assert!(
                    v.to_bits() == e.to_bits() || v.is_nan() && e.is_nan(),
                    "{dtype:?} {v} vs {e}"
                );
            }
        }
        assert!(packed.reshape(&[12]).is_err());
        for (m, k, n) in [
            (7, 5, 3),
            (17, 19, 34),
            (32, 16, 16),
            (8, 16, 15),
            (9, 19, 17),
            (16, 17, 29),
            (17, 16, 31),
            (33, 33, 43),
            (31, 32, 129),
            (1, 1, 1),
            (3, 5, 1),
        ] {
            let values = |n| (0..n).map(|i| (i % 9) as f64 - 4.).collect();
            let x = Tensor::new_with_dtype(values(m * k), [m, k], dtype)?;
            let w = Tensor::new_with_dtype(values(k * n), [k, n], dtype)?;
            let (a, b) = (gpu.upload16(&x)?, gpu.upload16(&w)?);
            let y = a.matmul(&b)?;
            assert_eq!(y.to_cpu()?.data(), x.matmul(&w)?.data());
            if dtype == DType::F16 && gpu.supports_f16() {
                assert_eq!(a.matmul_f16_accum(&b)?.to_cpu()?.data(), y.to_cpu()?.data());
            } else {
                assert!(a.matmul_f16_accum(&b).is_err());
            }
        }
    }
    Ok(())
}

use xiyiml::{
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    nn::{Conv2d, Conv2dConfig, ForwardGraph, Linear, Module, Relu, Sequential},
    random::Rng,
};
use xiyiml_gpu::Target;

fn scaler() -> Result<GradScaler> {
    GradScaler::new(GradScalerConfig {
        init_scale: 4.,
        growth_interval: 2,
        ..Default::default()
    })
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_linear_train_and_finite_guard_use_no_master_parameters() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let mut rng = Rng::new(1);
        let model = Sequential::new()
            .add(Linear::new(3, 2, true, &mut rng)?)
            .add(Relu)
            .add(Linear::new(2, 1, false, &mut rng)?);
        model.to_dtype(DType::F32)?;
        let params = model.parameters();
        params[0].assign(&[1., 0., 0., 0., 1., 0.])?;
        params[1].assign(&[0., 0.])?;
        params[2].assign(&[1., 1.])?;
        let mut net = gpu.accelerate16(&model, dt)?;
        assert_eq!(net.parameter_bytes(), 20);
        assert!(net.parameters().iter().all(|v| v.dtype() == dt));
        assert_eq!(
            net.parameter_ids(),
            params.iter().map(|p| p.id()).collect::<Vec<_>>()
        );
        if dt == DType::F16 && gpu.supports_f16() {
            net.set_f16_accumulation(true)?;
        } else {
            assert!(net.set_f16_accumulation(true).is_err());
        }
        let x = gpu.upload16(&Tensor::new_with_dtype(
            vec![1., -1., 2., -2., 2., 1.],
            [1, 2, 3],
            dt,
        )?)?;
        let y = gpu.upload(&Tensor::full(&[1, 2, 1], 0., DType::F32)?)?;
        let mut s = scaler()?;
        let start = gpu.transfer_stats();
        let (value, status) = net.step(&x, Target::Mse(&y), 0.125, &mut s)?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
            (0, 4, 1)
        );
        assert_eq!(status, StepOutcome::Applied);
        assert_eq!(value.to_cpu()?.item()?, 2.5);
        net.sync_to_cpu()?;
        assert_eq!(params[0].data(), [0.875, 0.125, -0.25, 0.5, 0.5, -0.25]);
        assert_eq!(params[1].data(), [-0.125, -0.25]);
        assert_eq!(params[2].data(), [0.875, 0.5]);
        let bad = gpu.upload(&Tensor::full(&[1, 2, 1], f64::INFINITY, DType::F32)?)?;
        let saved = net.forward(&x)?.to_cpu()?.data();
        let (value, status) =
            net.step_with_loss(&[&x], 0.125, &mut s, |out| Ok((out[0].sum()?, vec![bad])))?;
        assert!(value.to_cpu()?.item()?.is_finite());
        assert_eq!(status, StepOutcome::SkippedNonFinite);
        assert_eq!(s.get_scale(), 2.);
        assert_eq!(net.forward(&x)?.to_cpu()?.data(), saved);
        assert!(
            net.step_with_loss(&[&x], 0.1, &mut s, |ys| Ok((ys[0].sum()?, vec![])))
                .is_err()
        );
        assert_eq!(net.forward(&x)?.to_cpu()?.data(), saved);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_multi_input_vjp_and_repeated_outputs_preserve_tied_weights() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let w = Linear::new(1, 1, false, &mut Rng::new(3))?;
        w.to_dtype(DType::F32)?;
        w.weight.assign(&[2.])?;
        let graph = ForwardGraph::build_multi(2, |g, x| {
            let a = g.apply(x[0], &w)?;
            let b = g.mul(a, x[1])?;
            let c = g.apply(b, &w)?;
            Ok(vec![b, c, a, b, x[1]])
        })?;
        let mut net = gpu.accelerate_graph(&graph)?.into_packed16(dt)?;
        let scalar = |n| gpu.upload16(&Tensor::full(&[1, 1], n, dt)?);
        let (x, z, one) = (scalar(3.)?, scalar(4.)?, scalar(1.)?);
        let inputs = [&x, &z];
        assert!(net.forward(&x).is_err());
        let start = gpu.transfer_stats();
        let result = net.vjp(&inputs, &[&one; 5])?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (
                stats.submissions,
                stats.downloaded_bytes,
                stats.uploaded_bytes
            ),
            (1, 0, 0)
        );
        for (out, expected) in result.outputs.iter().zip([24., 48., 6., 24., 4.]) {
            assert_eq!(out.to_cpu()?.item()?, expected);
        }
        assert_eq!(result.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 34.);
        assert_eq!(result.inputs[1].as_ref().unwrap().to_cpu()?.item()?, 25.);
        assert_eq!(
            result.parameters[0].as_ref().unwrap().to_cpu()?.item()?,
            75.
        );
        let seed = one.to_f32()?;
        let (_, status) = net.step_with_loss(&inputs, 0.01, &mut scaler()?, |out| {
            Ok((out[0].sum()?, vec![seed.clone(); 5]))
        })?;
        assert_eq!(status, StepOutcome::Applied);
        net.sync_to_cpu()?;
        assert_eq!(w.weight.data(), [1.25]);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_conv_and_reductions_keep_values_on_device() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let layer = Conv2d::new(
            Conv2dConfig {
                kernel_size: [1, 1],
                ..Default::default()
            },
            &mut Rng::new(7),
        )?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&[2.])?;
        layer.bias.as_ref().unwrap().assign(&[1.])?;
        let graph = ForwardGraph::build(|g, x| {
            let v = g.apply(x, &layer)?;
            g.sum_dim(v, -1, false)
        })?;
        let net = gpu.accelerate_graph16(&graph, dt)?;
        let x = gpu.upload16(&Tensor::new_with_dtype(
            vec![1., 2., 3., 4.],
            [1, 1, 2, 2],
            dt,
        )?)?;
        let dy = gpu.upload16(&Tensor::full(&[1, 1, 2], 1., dt)?)?;
        let start = gpu.transfer_stats();
        let result = net.vjp(&[&x], &[&dy])?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (
                stats.submissions,
                stats.downloaded_bytes,
                stats.uploaded_bytes
            ),
            (1, 0, 0)
        );
        assert_eq!(result.outputs[0].to_cpu()?.data(), [8., 16.]);
        assert_eq!(result.inputs[0].as_ref().unwrap().to_cpu()?.data(), [2.; 4]);
        assert_eq!(
            result.parameters[0].as_ref().unwrap().to_cpu()?.item()?,
            10.
        );
        assert_eq!(result.parameters[1].as_ref().unwrap().to_cpu()?.item()?, 4.);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn odd_tiled_linear_preserves_bias_and_both_transposed_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let (m, k, n) = (17, 31, 29);
    // Small dyadic values make every intermediate exact in F32.
    let data = |size, offset| {
        (0..size)
            .map(|i: usize| (((i * 5 + i / 7 + offset) % 13) as f64 - 6.) / 8.)
            .collect::<Vec<_>>()
    };
    let weights = data(n * k, 3);
    let bias = data(n, 7);
    let x = data(m * k, 0);
    let seed = data(m * n, 8);
    let layer = Linear::new(k, n, true, &mut Rng::new(3))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&weights)?;
    layer.bias.as_ref().unwrap().assign(&bias)?;
    let mut y = bias.repeat(m);
    let mut dx = vec![0.; m * k];
    let mut dw = vec![0.; n * k];
    for r in 0..m {
        for c in 0..n {
            for i in 0..k {
                y[r * n + c] += x[r * k + i] * weights[c * k + i];
                dx[r * k + i] += seed[r * n + c] * weights[c * k + i];
                dw[c * k + i] += seed[r * n + c] * x[r * k + i];
            }
        }
    }
    for dt in [DType::F16, DType::BF16] {
        let model = gpu.accelerate16(&layer, dt)?;
        let input = gpu.upload16(&Tensor::new_with_dtype(x.clone(), [m, k], dt)?)?;
        let dy = gpu.upload16(&Tensor::new_with_dtype(seed.clone(), [m, n], dt)?)?;
        let result = model.vjp(&[&input], &[&dy])?;
        for (actual, expected) in [
            (&result.outputs[0], &y),
            (result.inputs[0].as_ref().unwrap(), &dx),
            (result.parameters[0].as_ref().unwrap(), &dw),
        ] {
            let reference = Tensor::new_with_dtype(expected.clone(), actual.shape(), dt)?;
            assert_eq!(actual.to_cpu()?.data(), reference.data());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_linear_bias_rounding_is_explicit_for_both_matrix_paths() -> Result<()> {
    let gpu = Gpu::new()?;
    for (dt, tie) in [(DType::BF16, 1. / 256.), (DType::F16, 1. / 2048.)] {
        for width in [1, 2] {
            let layer = Linear::new(2, width, true, &mut Rng::new(2))?;
            layer.to_dtype(DType::F32)?;
            layer.weight.assign(&[1., tie].repeat(width))?;
            layer.bias.as_ref().unwrap().assign(&vec![-1.; width])?;
            let mut model = gpu.accelerate16(&layer, dt)?;
            let x = gpu.upload16(&Tensor::full(&[1, 2], 1., dt)?)?;
            let seed = gpu.upload16(&Tensor::full(&[1, width], 1., dt)?)?;
            for (split, expected) in [(false, tie), (true, 0.), (false, tie)] {
                model.set_round_before_bias(split);
                let vjp = model.vjp(&[&x], &[&seed])?;
                assert_eq!(vjp.outputs[0].to_cpu()?.data(), vec![expected; width]);
                assert_eq!(
                    vjp.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                    [width as f64, tie * width as f64]
                );
            }
        }
    }
    Ok(())
}

use xiyiml::{optim::AdamConfig, scheduler::LrScheduler};
use xiyiml_gpu::Activation;

#[test]
#[ignore = "requires Vulkan"]
fn compact_unary_and_fused_expressions_match_f32_formulas() -> Result<()> {
    use Activation::*;
    let gpu = Gpu::new()?;
    let values = Tensor::new_with_dtype(
        vec![-5., -3., -1., -0.25, 0., 0.125, 0.5, 1., 3., 5., 8.],
        [11],
        DType::F32,
    )?;
    let seed = Tensor::new_with_dtype(
        vec![-1., 0., 2., 3., 2., 1., -1., 0.5, 1., -0.5, 0.25],
        [11],
        DType::F32,
    )?;
    let wide = gpu.upload(&values)?;
    let dy = gpu.upload(&seed)?;
    for dt in [DType::F16, DType::BF16] {
        let x = wide.pack16(dt)?;
        let g = dy.pack16(dt)?;
        for op in [
            Relu,
            Sigmoid,
            Tanh,
            Silu,
            Gelu,
            GeluTanh,
            Relu6,
            Selu,
            Mish,
            Hardsigmoid,
            Hardswish,
            LogSigmoid,
            Softsign,
            Tanhshrink,
            Hardtanh { min: -1., max: 1. },
            LeakyRelu(0.125),
            Elu(0.75),
            Celu(1.5),
            Threshold {
                threshold: -0.5,
                value: 1.,
            },
            Hardshrink(0.25),
            Softshrink(0.25),
            Softplus {
                beta: 0.75,
                threshold: 4.,
            },
        ] {
            let y = x.activate(op)?;
            assert_eq!(y.storage_bytes(), 24);
            assert_eq!(
                y.to_cpu()?.data(),
                wide.activate(op)?.pack16(dt)?.to_cpu()?.data(),
                "{op:?}"
            );
            assert_eq!(
                x.activation_vjp(op, &g)?.to_cpu()?.data(),
                wide.activation_vjp(op, &dy)?.pack16(dt)?.to_cpu()?.data(),
                "{op:?} gradient"
            );
        }
        assert!(x.activate(Celu(0.)).is_err());
        assert!(x.activation_vjp(Gelu, &g.reshape(&[1, 11])?).is_err());
        for branch in [false, true] {
            let graph = ForwardGraph::build(|graph, t| {
                let z = graph.reshape(t, &[1, -1])?;
                let v = graph.gelu(z)?;
                let w = graph.silu(v)?;
                let out = if branch {
                    graph.add(w, z)?
                } else {
                    graph.affine(w, 0.5, -0.25)?
                };
                graph.reshape(out, &[-1])
            })?;
            let model = gpu.accelerate_graph16(&graph, dt)?;
            let result = model.vjp(&[&x], &[&g])?;
            let a = wide.gelu()?;
            let b = a.silu()?;
            let (output, upstream) = if branch {
                (b.add(&wide)?, dy.clone())
            } else {
                (b.affine(0.5, -0.25)?, dy.scale(0.5)?)
            };
            let mut dx = wide.activation_vjp(Gelu, &a.activation_vjp(Silu, &upstream)?)?;
            if branch {
                dx = dx.add(&dy)?;
            }
            assert_eq!(
                result.outputs[0].to_cpu()?.data(),
                output.pack16(dt)?.to_cpu()?.data()
            );
            assert_eq!(
                result.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                dx.pack16(dt)?.to_cpu()?.data()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_adam_family_matches_rounded_reference_and_skips_bad_history() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        for (adamw, amsgrad) in [(false, false), (true, false), (true, true)] {
            let layer = Linear::new(1, 3, true, &mut Rng::new(5))?;
            layer.to_dtype(DType::F32)?;
            let mut w = [1f32, -0.5, 0.25];
            layer.weight.assign(&w.map(f64::from))?;
            layer.bias.as_ref().unwrap().assign(&[0.; 3])?;
            let mut net = gpu.accelerate16(&layer, dt)?;
            let config = AdamConfig {
                learning_rate: 0.125,
                beta1: 0.5,
                beta2: 0.75,
                epsilon: 1e-6,
                weight_decay: 0.125,
                amsgrad,
                ..Default::default()
            };
            let mut opt = if adamw {
                net.adamw(config)?
            } else {
                net.adam(config)?
            };
            assert_eq!(opt.state_bytes(), if amsgrad { 72 } else { 48 });
            assert_eq!(opt.model().parameter_bytes(), 16);
            assert_eq!(opt.config().decoupled_weight_decay, adamw);
            assert!(opt.set_learning_rate(-1.).is_err());
            let mut scheduler = LrScheduler::step_lr(&opt, 2, 0.5)?;
            let x = gpu.upload16(&Tensor::full(&[1, 1], 1., dt)?)?;
            let mut s = scaler()?;
            let mut m = [0.; 3];
            let mut v = [0.; 3];
            let mut maxima = [0f32; 3];
            for (t, seed) in [[1., -0.5, 2.], [-0.25, 0.125, -0.5], [0., 1., -1.]]
                .into_iter()
                .enumerate()
            {
                if t == 1 {
                    let bad = if dt == DType::F16 {
                        f64::INFINITY
                    } else {
                        1e30
                    };
                    let bad = gpu.upload(&Tensor::full(&[1, 3], bad, DType::F32)?)?;
                    let snapshot = opt
                        .model()
                        .parameters()
                        .iter()
                        .map(|p| p.to_cpu().map(|t| t.data()))
                        .collect::<Result<Vec<_>>>()?;
                    let (_, status) =
                        opt.step_with_loss(&[&x], &mut s, |ys| Ok((ys[0].sum()?, vec![bad])))?;
                    assert_eq!(
                        status,
                        StepOutcome::SkippedNonFinite,
                        "{dt:?} adamw={adamw} amsgrad={amsgrad}"
                    );
                    assert_eq!(opt.steps(), 1);
                    assert_eq!(s.get_scale(), 2.);
                    for (p, before) in opt.model().parameters().iter().zip(snapshot) {
                        assert_eq!(p.to_cpu()?.data(), before);
                    }
                }
                let lr = opt.learning_rate() as f32;
                let grad = gpu.upload(&Tensor::from_f32_values(seed.to_vec(), vec![1, 3])?)?;
                let before = gpu.transfer_stats();
                let (_, status) =
                    opt.step_with_loss(&[&x], &mut s, |ys| Ok((ys[0].sum()?, vec![grad])))?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
                    (0, 4, 1)
                );
                assert_eq!(status, StepOutcome::Applied);
                assert_eq!(opt.steps(), t as u64 + 1);
                for i in 0..3 {
                    let g = seed[i] + if adamw { 0. } else { w[i] * 0.125 };
                    m[i] = 0.5 * m[i] + 0.5 * g;
                    v[i] = 0.75 * v[i] + 0.25 * g * g;
                    maxima[i] = maxima[i].max(v[i]);
                    let a = m[i] / (1. - 0.5f32.powi(t as i32 + 1));
                    let b =
                        if amsgrad { maxima[i] } else { v[i] } / (1. - 0.75f32.powi(t as i32 + 1));
                    let base = if adamw {
                        w[i] * (1. - lr * 0.125)
                    } else {
                        w[i]
                    };
                    w[i] = base - lr * a / (b.sqrt() + 1e-6);
                }
                let expected = Tensor::from_f32_values(w.to_vec(), vec![3, 1])?
                    .to_dtype(dt)?
                    .data();
                assert_eq!(opt.model().parameters()[0].to_cpu()?.data(), expected);
                w = std::array::from_fn(|i| expected[i] as f32);
                scheduler.advance(&mut opt, None)?;
            }
            assert_eq!(opt.learning_rate(), 0.0625);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_mse_seed_and_frozen_weights_work_across_blocks() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let layer = Linear::new(1, 1, true, &mut Rng::new(5))?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&[1.])?;
        layer.weight.set_requires_grad(false)?;
        layer.bias.as_ref().unwrap().assign(&[0.])?;
        let mut net = gpu.accelerate16(&layer, dt)?;
        let x = gpu.upload16(&Tensor::full(&[259, 1], 1., dt)?)?;
        let y = gpu.upload(&Tensor::full(&[259, 1], 0., DType::F32)?)?;
        let mut s = scaler()?;
        assert!(
            net.adam(AdamConfig {
                beta1: 1.,
                ..Default::default()
            })
            .is_err()
        );
        let mut opt = net.adam(AdamConfig {
            learning_rate: 0.125,
            ..Default::default()
        })?;
        assert_eq!(opt.state_bytes(), 8);
        let (loss, status) = opt.step(&x, Target::Mse(&y), &mut s)?;
        assert_eq!(status, StepOutcome::Applied);
        assert!((loss.to_cpu()?.item()? - 1.).abs() < 1e-6);
        assert_eq!(opt.model().parameters()[0].to_cpu()?.item()?, 1.);
        assert_eq!(opt.model().parameters()[1].to_cpu()?.item()?, -0.125);
        layer.weight.set_requires_grad(true)?;
        assert!(opt.step(&x, Target::Mse(&y), &mut s).is_err());
        assert_eq!(opt.steps(), 1);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_strided_softmax_and_reductions_match_rounded_vjp() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        for (shape, axis) in [
            ([3, 5, 7], 1),
            ([1, 3, 259], 2),
            ([1, 3, 260], 2), // paired stores spanning multiple lane iterations
            ([2, 5, 2], 2),
            ([2, 4, 3], 1), // an even width alone does not guarantee word ownership
            ([1, 1, 3], 0),
        ] {
            let n = shape.iter().product::<usize>();
            let x = gpu.upload16(&Tensor::new_with_dtype(
                (0..n).map(|i| ((i * 7 % 19) as f64 - 9.) / 4.).collect(),
                shape,
                dt,
            )?)?;
            let seed = gpu.upload16(&Tensor::new_with_dtype(
                (0..n).map(|i| ((i * 3 % 13) as f64 - 6.) / 8.).collect(),
                shape,
                dt,
            )?)?;
            let wide = x.to_f32()?;
            let grad = seed.to_f32()?;
            let signed = axis as isize - 3;
            for op in 0..3 {
                let graph = ForwardGraph::build(|g, x| match op {
                    0 => g.softmax(x, axis),
                    1 => g.log_softmax(x, axis),
                    _ => g.softmin(x, signed),
                })?;
                let net = gpu.accelerate_graph16(&graph, dt)?;
                let vjp = net.vjp(&[&x], &[&seed])?;
                let y = match op {
                    0 => wide.softmax(axis)?,
                    1 => wide.log_softmax(axis)?,
                    _ => wide.softmin(signed)?,
                };
                let rounded = vjp.outputs[0].to_f32()?;
                let dx = match op {
                    0 => rounded.softmax_vjp(axis, &grad)?,
                    1 => rounded.log_softmax_vjp(axis, &grad)?,
                    _ => rounded.softmin_vjp(signed, &grad)?,
                };
                let compare =
                    |a: &xiyiml_gpu::GpuTensor16, b: &xiyiml_gpu::GpuTensor| -> Result<()> {
                        assert_eq!(a.shape(), b.shape());
                        for (actual, reference) in a
                            .to_cpu()?
                            .data()
                            .into_iter()
                            .zip(b.pack16(dt)?.to_cpu()?.data())
                        {
                            let eps = if dt == DType::F16 {
                                1. / 1024.
                            } else {
                                1. / 128.
                            };
                            assert!(
                                (actual - reference).abs() <= 2e-6 + eps * reference.abs(),
                                "{dt:?} {shape:?} axis={axis} mode={op} {actual} vs {reference}"
                            );
                        }
                        Ok(())
                    };
                compare(&vjp.outputs[0], &y)?;
                compare(vjp.inputs[0].as_ref().unwrap(), &dx)?;
            }
            for keep in [false, true] {
                let graph = ForwardGraph::build(|g, x| g.mean_dim(x, signed, keep))?;
                let net = gpu.accelerate_graph16(&graph, dt)?;
                let mean = wide.mean_dim(signed, keep)?;
                let ones = gpu.upload16(&Tensor::full(mean.shape(), 1., dt)?)?;
                let vjp = net.vjp(&[&x], &[&ones])?;
                assert_eq!(
                    vjp.outputs[0].to_cpu()?.data(),
                    mean.pack16(dt)?.to_cpu()?.data()
                );
                let dx = Tensor::full(&shape, 1. / shape[axis] as f64, dt)?;
                assert_eq!(vjp.inputs[0].as_ref().unwrap().to_cpu()?.data(), dx.data());
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_cross_entropy_preserves_class_axis_and_resident_labels() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let layer = Linear::new(1, 1, false, &mut Rng::new(7))?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&[1.])?;
        let mut net = gpu.accelerate16(&layer, dt)?;
        let x = gpu.upload16(&Tensor::new_with_dtype(
            vec![2., -1., 1., 0., 0., 0., -1., 1., -1.],
            [1, 3, 3, 1],
            dt,
        )?)?;
        let labels = gpu.class_labels(&[0, 2, 0])?;
        let mut s = scaler()?;
        let mut opt = net.adamw(AdamConfig {
            learning_rate: 0.125,
            ..Default::default()
        })?;
        assert!(opt.step(&x, Target::Classes(&[0, 3, 0]), &mut s).is_err());
        assert_eq!(opt.steps(), 0);
        let before = gpu.transfer_stats();
        let (loss, status) = opt.step(&x, Target::Resident(&labels), &mut s)?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
            (0, 4, 1)
        );
        assert_eq!(status, StepOutcome::Applied);
        let logprob = x.to_f32()?.log_softmax(1)?.to_cpu()?.data();
        let expected = -(logprob[0] + logprob[7] + logprob[2]) / 3.;
        assert!((loss.to_cpu()?.item()? - expected).abs() < 1e-5);
        assert_eq!(opt.model().parameters()[0].to_cpu()?.item()?, 1.125);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_gelu_and_silu_gates_with_residuals() -> Result<()> {
    let gpu = Gpu::new()?;
    for dt in [DType::F16, DType::BF16] {
        let x = gpu.upload16(&Tensor::new_with_dtype(
            vec![-2., -0.25, 0., 1., 3.],
            [5],
            dt,
        )?)?;
        let value = gpu.upload16(&Tensor::new_with_dtype(
            vec![1., -0.5, 2., 0.25, 0.],
            [5],
            dt,
        )?)?;
        let skip = gpu.upload16(&Tensor::full(&[5], 0.125, dt)?)?;
        let seed = gpu.upload16(&Tensor::full(&[5], 0.5, dt)?)?;
        for (act, residual) in [(Activation::Gelu, true), (Activation::Silu, false)] {
            let graph = ForwardGraph::build_multi(3, |g, inputs| {
                let v = if act == Activation::Gelu {
                    g.gelu(inputs[0])?
                } else {
                    g.silu(inputs[0])?
                };
                let p = g.mul(v, inputs[1])?;
                Ok(vec![if residual { g.add(p, inputs[2])? } else { p }])
            })?;
            let net = gpu.accelerate_graph16(&graph, dt)?;
            let vjp = net.vjp(&[&x, &value, &skip], &[&seed])?;
            let a = x.to_f32()?;
            let b = value.to_f32()?;
            let c = skip.to_f32()?;
            let dy = seed.to_f32()?;
            let y = a.gated_mul(act, &b, residual.then_some(&c))?;
            assert_eq!(
                vjp.outputs[0].to_cpu()?.data(),
                y.pack16(dt)?.to_cpu()?.data()
            );
            let dx = a.activation_vjp(act, &b.mul(&dy)?)?;
            let dv = a.activate(act)?.mul(&dy)?;
            for (slot, expected) in vjp.inputs.iter().zip([dx, dv]) {
                assert_eq!(
                    slot.as_ref().unwrap().to_cpu()?.data(),
                    expected.pack16(dt)?.to_cpu()?.data()
                );
            }
            if residual {
                assert_eq!(
                    vjp.inputs[2].as_ref().unwrap().to_cpu()?.data(),
                    seed.to_cpu()?.data()
                );
            } else {
                assert!(vjp.inputs[2].is_none());
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_axis_sums_cover_long_rows_strides_and_odd_output_tails() -> Result<()> {
    let gpu = Gpu::new()?;
    for dtype in [DType::F16, DType::BF16] {
        for (width, stride) in [
            (1, 3),
            (7, 6),
            (512, 1),
            (512, 2),
            (513, 1),
            (1024, 1),
            (1024, 2),
            (1025, 3),
        ] {
            let shape = [3, width, stride];
            let mut sums = vec![0f32; 3 * stride];
            let values = (0..3 * width * stride)
                .map(|i| {
                    let j = (i / stride / width) * stride + i % stride;
                    let v = (j as f32 - 3.) * 0.25 + ((i % 11) as f32 - 5.) * 0.125;
                    sums[j] += v;
                    v
                })
                .collect();
            let x =
                gpu.upload16(&Tensor::from_f32_values(values, shape.to_vec())?.to_dtype(dtype)?)?;
            let before = gpu.transfer_stats();
            let sum = x.sum_dim(-2, false)?;
            let mean = x.mean_dim(1, true)?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.waits, stats.downloaded_bytes), (0, 0));
            if width == 1 {
                assert_eq!(stats.submissions, 0);
            }
            assert_eq!(sum.shape(), [3, stride]);
            assert_eq!(mean.shape(), [3, 1, stride]);
            let rounded = |a: &[f32]| -> Result<Vec<f64>> {
                Ok(Tensor::from_f32_slice(a, &[3, stride])?
                    .to_dtype(dtype)?
                    .data())
            };
            assert_eq!(
                sum.to_cpu()?.data(),
                rounded(&sums)?,
                "sum {dtype:?} {shape:?}"
            );
            let factor = 1. / width as f32;
            for s in &mut sums {
                *s *= factor;
            }
            assert_eq!(
                mean.to_cpu()?.data(),
                rounded(&sums)?,
                "mean {dtype:?} {shape:?}"
            );

            let graph = ForwardGraph::build(|g, x| g.mean_dim(x, -2, false))?;
            let net = gpu.accelerate_graph16(&graph, dtype)?;
            let dy = gpu.upload16(&Tensor::full(&[3, stride], 1., dtype)?)?;
            let grad = net.vjp(&[&x], &[&dy])?;
            assert_eq!(grad.outputs[0].to_cpu()?.data(), rounded(&sums)?);
            assert_eq!(
                grad.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                Tensor::full(&shape, f64::from(factor), dtype)?.data()
            );
            assert!(x.sum_dim(3, false).is_err());
            assert!(x.mean_dim(-4, false).is_err());
        }
    }
    Ok(())
}
