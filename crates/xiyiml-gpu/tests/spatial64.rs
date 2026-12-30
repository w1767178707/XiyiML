use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module},
};
use xiyiml_gpu::{Device, Gpu, ModelDirection};

fn values(shape: &[usize], phase: f64) -> Result<Tensor> {
    Tensor::new(
        (0..shape.iter().product())
            .map(|i| (phase + 0.62359 * i as f64).sin() + 1.23456789012)
            .collect(),
        shape.to_vec(),
    )
}

#[track_caller]
fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(b.dtype(), DType::F64);
    assert_eq!(a.shape(), b.shape());
    for (i, (x, y)) in a.data().iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() < 3e-10 * (1. + x.abs()),
            "entry {i}: {x} != {y}"
        );
    }
}

fn check<M: Module + 'static>(gpu: &Gpu, m: M, shape: &[usize]) -> Result<()> {
    let cpu = Device::Cpu.bind_f64(&m)?;
    let dev = Device::Gpu(gpu).bind_f64(&m)?;
    assert!(dev.is_gpu_f64());
    let x = values(shape, 1.21)?;
    let dx = values(shape, 0.31)?;
    let seed = values(&m.forward(&x)?.shape(), 3.815)?;
    let d = ModelDirection {
        inputs: &[Some(&dx)],
        parameters: &[],
    };
    let a = cpu.vjp(&[&x], &[&seed])?;
    let b = dev.vjp(&[&x], &[&seed])?;
    close(&a.outputs[0], &b.outputs[0]);
    close(a.inputs[0].as_ref().unwrap(), b.inputs[0].as_ref().unwrap());
    close(&cpu.jvp(&[&x], &d)?[0], &dev.jvp(&[&x], &d)?[0]);
    let a = cpu.mse_hessian_vector_product(&[&x], &d, &seed)?;
    let before = gpu.transfer_stats();
    let b = dev.mse_hessian_vector_product(&[&x], &d, &seed)?;
    assert_eq!(gpu.transfer_stats().since(before).waits, 1);
    close(a.inputs[0].as_ref().unwrap(), b.inputs[0].as_ref().unwrap());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn pool_and_unpool() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    for d in 1..=3 {
        let shape = &[2, 3, 5, 4, 7][..d + 2];
        let mut config = nn::PoolConfig::new(vec![3; d]);
        config.stride.fill(2);
        config.ceil_mode = true;
        check(
            &gpu,
            nn::LpPoolNd::new(2.1234567890123, config.clone())?,
            shape,
        )?;
        config.padding.fill(1);
        check(&gpu, nn::PoolNd::avg(config.clone())?, shape)?;
        config.count_include_pad = false;
        check(&gpu, nn::PoolNd::avg(config.clone())?, shape)?;
        config.dilation[0] = 2;
        check(&gpu, nn::PoolNd::max(config)?, shape)?;
        for maximum in [false, true] {
            check(&gpu, nn::AdaptivePoolNd::new(vec![3; d], maximum)?, shape)?;
        }
        let unpool = nn::MaxUnpoolNd::new(nn::PoolConfig::new(vec![2; d]))?;
        let s = vec![2; d + 2];
        let indices = (0..s.iter().product())
            .map(|i| (i % 2usize.pow(d as u32)) * 2 + 1)
            .collect::<Vec<_>>();
        check(&gpu, unpool.plan(&s, &indices, None)?, &s)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn rearrangements() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let shape = &[2, 8, 4, 6];
    check(&gpu, nn::PixelShuffle::new(2)?, shape)?;
    check(&gpu, nn::PixelUnshuffle::new(2)?, shape)?;
    check(&gpu, nn::ChannelShuffle::new(2)?, shape)?;
    check(&gpu, nn::Unflatten::new(1, vec![2, -1])?, shape)?;
    check(&gpu, nn::Unfold::new([3, 2]), shape)?;
    check(&gpu, nn::Fold::new([4, 6], [3, 2]), &[2, 48, 10])?;
    check(&gpu, nn::ReflectionPad2d::new([1, 1, 1, 1]), shape)?;
    check(&gpu, nn::CircularPad2d::new([1, 1, 1, 1]), shape)?;
    check(&gpu, nn::ReplicationPad2d::new([1, 1, 1, 1]), shape)?;
    check(
        &gpu,
        nn::ConstantPad2d::new([-1, 2, 1, 1], 0.1234567890123),
        shape,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn interpolation() -> Result<()> {
    use nn::InterpolationMode::*;
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    for mode in [
        Nearest,
        NearestExact,
        Area,
        Linear,
        Bilinear,
        Bicubic,
        Trilinear,
        InterArea,
        Lanczos,
    ] {
        let d = match mode {
            Linear => 1,
            Trilinear => 3,
            _ => 2,
        };
        let mut m = nn::InterpolationOptions::sized(mode, vec![7, 3, 4][..d].to_vec());
        m.antialias = matches!(mode, Bicubic | Lanczos);
        check(&gpu, m, &[2, 3, 5, 6, 7][..d + 2])?;
    }
    check(&gpu, nn::UpsamplingBilinear2d::new([7, 4]), &[2, 3, 4, 6])?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn fractional_with_device_rng() -> Result<()> {
    use nn::FractionalPoolOutput::Size;
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    fn compare<M: Module + 'static>(
        gpu: &Gpu,
        m: M,
        shape: &[usize],
        output: &[usize],
    ) -> Result<()> {
        let input = values(shape, 0.4)?;
        let seed = values(output, 0.72)?;
        let dev = Device::Gpu(gpu).bind_f64(&m)?;
        let cpu = Device::Cpu.bind_f64(&m)?;
        for _ in 0..3 {
            let a = cpu.vjp(&[&input], &[&seed])?;
            let b = dev.vjp(&[&input], &[&seed])?;
            close(&a.outputs[0], &b.outputs[0]);
            close(a.inputs[0].as_ref().unwrap(), b.inputs[0].as_ref().unwrap());
        }
        Ok(())
    }
    compare(
        &gpu,
        nn::FractionalMaxPool2d::new([3, 2], Size([4, 5]), 224)?,
        &[2, 3, 8, 12],
        &[2, 3, 4, 5],
    )?;
    compare(
        &gpu,
        nn::FractionalMaxPool3d::new([2, 3, 2], Size([3, 4, 5]), 126)?,
        &[2, 2, 6, 8, 11],
        &[2, 2, 3, 4, 5],
    )?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn spatial_transformer() -> Result<()> {
    use nn::{ForwardGraph, GridPaddingMode::*, GridSampleMode::*};
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    for size in [&[2, 3, 5, 6][..], &[2, 3, 4, 5, 3]] {
        let d = size.len() - 2;
        let x = values(size, 0.13)?;
        let theta = Tensor::new(
            (0..size[0] * d * (d + 1))
                .map(|i| (0.54531 + 0.781 * i as f64).cos() * 0.681)
                .collect(),
            vec![size[0], d, d + 1],
        )?;
        let seed = values(size, 2.4)?;
        let dx = values(size, 2.55)?;
        let dt = values(&theta.shape(), 0.62)?;
        let dir = ModelDirection {
            inputs: &[Some(&dx), Some(&dt)],
            parameters: &[],
        };
        for mode in [Nearest, Bilinear, Bicubic] {
            if d == 3 && mode == Bicubic {
                continue;
            }
            for padding in [Zeros, Border, Reflection] {
                let graph = ForwardGraph::build_multi(2, |g, x| {
                    let grid = g.affine_grid(x[1], size, false)?;
                    Ok(vec![g.grid_sample(x[0], grid, mode, padding, false)?])
                })?;
                let dev = Device::Gpu(&gpu).bind_graph_f64(&graph)?;
                let cpu = Device::Cpu.bind_graph_f64(&graph)?;
                let a = cpu.vjp(&[&x, &theta], &[&seed])?;
                let b = dev.vjp(&[&x, &theta], &[&seed])?;
                close(&a.outputs[0], &b.outputs[0]);
                for i in 0..2 {
                    close(a.inputs[i].as_ref().unwrap(), b.inputs[i].as_ref().unwrap());
                }
                let j = dev.jvp(&[&x, &theta], &dir)?;
                let left: f64 = j[0]
                    .data()
                    .iter()
                    .zip(seed.data())
                    .map(|(a, b)| a * b)
                    .sum();
                let right: f64 = [&dx, &dt]
                    .iter()
                    .zip(&b.inputs)
                    .flat_map(|(z, g)| z.data().into_iter().zip(g.as_ref().unwrap().data()))
                    .map(|(a, b)| a * b)
                    .sum();
                assert!((left - right).abs() < 2e-9);
                let hv = dev.mse_hessian_vector_product(&[&x, &theta], &dir, &seed)?;
                // PyTorch CUDA grid_sample lacks a second backward. Independently
                // differentiate the CPU MSE pullback on both image and transform.
                let pullback = |t: f64| -> Result<_> {
                    let shift = |v: &Tensor, dv: &Tensor| {
                        Tensor::new(
                            v.data()
                                .iter()
                                .zip(dv.data())
                                .map(|(a, b)| a + t * b)
                                .collect(),
                            v.shape(),
                        )
                    };
                    let image = shift(&x, &dx)?;
                    let transform = shift(&theta, &dt)?;
                    let y = graph.forward_multi(&[&image, &transform])?;
                    let scale = 2. / seed.numel() as f64;
                    let grad = Tensor::new(
                        y[0].data()
                            .iter()
                            .zip(seed.data())
                            .map(|(u, v)| (u - v) * scale)
                            .collect(),
                        seed.shape(),
                    )?;
                    cpu.vjp(&[&image, &transform], &[&grad])
                };
                let eps = 1e-6;
                let plus = pullback(eps)?;
                let minus = pullback(-eps)?;
                for i in 0..2 {
                    let field =
                        |v: &xiyiml_gpu::ModelGradients| v.inputs[i].as_ref().unwrap().data();
                    for ((a, b), v) in field(&plus).iter().zip(field(&minus)).zip(field(&hv)) {
                        let fd = (a - b) / (2. * eps);
                        assert!(
                            (fd - v).abs() < 1e-6 * (1. + v.abs()),
                            "{mode:?}, {padding:?}, operand {i}: {fd} != {v}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn resident_api_and_maps() -> Result<()> {
    use nn::InterpolationMode::Bilinear;
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let shape = &[2, 4, 4, 6];
    let input = values(shape, 0.123)?;
    let x = gpu.upload_cable_f64(&input)?;
    let seed = gpu.upload_cable_f64(&values(&[2, 4, 2, 3], 0.543)?)?;
    let layer = nn::PoolNd::max(nn::PoolConfig::new([2, 2]))?;
    let (expected, indices) = layer.forward_with_indices(&input)?;
    let unpool = nn::MaxUnpoolNd::new(nn::PoolConfig::new([2, 2]))?;
    let image = unpool.forward(&expected, &indices, Some(shape))?;
    // The first call prepares the per-axis coefficient tables. A repeated
    // call with the same spatial dimensions must reuse the device cache.
    x.interpolate(&[2, 3], Bilinear, false)?;
    x.interpolate_vjp(&[2, 3], Bilinear, false, &seed)?;
    let before = gpu.transfer_stats();
    let (pooled, map) = x.max_pool_nd_with_indices(&layer)?;
    let back = map.forward_f64(&pooled)?;
    let sampled = map.backward_f64(&x)?;
    let avg = x.avg_pool2d([2; 2], [2; 2], [0; 2], false)?;
    let max = x.max_pool2d([2; 2], [2; 2], [0; 2])?;
    let grad = x.max_pool2d_backward([2; 2], [2; 2], [0; 2], &seed)?;
    let adaptive = x.adaptive_avg_pool2d([2, 3])?;
    let y = x.interpolate(&[2, 3], Bilinear, false)?;
    let dy = x.interpolate_vjp(&[2, 3], Bilinear, false, &seed)?;
    let shuffle = x.pixel_shuffle(2)?.pixel_unshuffle(2)?;
    let cols = x.unfold(&nn::Unfold::new([1, 1]))?;
    let folded = cols.fold(&nn::Fold::new([4, 6], [1, 1]))?;
    let t = gpu.transfer_stats().since(before);
    assert_eq!((t.downloaded_bytes, t.uploaded_bytes, t.waits), (0, 0, 0));
    close(&expected, &pooled.to_cpu()?);
    close(&expected, &sampled.to_cpu()?);
    close(&expected, &max.to_cpu()?);
    close(&image, &back.to_cpu()?);
    close(&grad.to_cpu()?, &map.forward_f64(&seed)?.to_cpu()?);
    close(&input, &shuffle.to_cpu()?);
    close(&input, &folded.to_cpu()?);
    close(&avg.to_cpu()?, &adaptive.to_cpu()?);
    close(&avg.to_cpu()?, &y.to_cpu()?);
    close(
        &dy.to_cpu()?,
        &x.avg_pool2d_backward([2; 2], [2; 2], [0; 2], false, &seed)?
            .to_cpu()?,
    );
    assert!(x.interpolate_vjp(&[2, 5], Bilinear, false, &seed).is_err());
    assert!(x.pool_nd_backward(&layer, &x).is_err());
    assert!(x.pad_vjp(&[1, 0], nn::PaddingMode::Reflect, &x).is_err());
    let a = gpu.upload_cable_f64(&Tensor::new(vec![1., 5., 2.], vec![1, 1, 3])?)?;
    let mut config = nn::PoolConfig::new([2]);
    config.stride[0] = 1;
    let (p, m) = a.max_pool_nd_with_indices(&nn::PoolNd::max(config)?)?;
    assert_eq!(m.forward_f64(&p)?.to_cpu()?.data(), vec![0., 5., 0.]);
    assert_eq!(m.backward_f64(&a)?.to_cpu()?.data(), vec![0., 5.]);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn resident_affine_grid_sample_chain_and_vjp() -> Result<()> {
    use nn::{ForwardGraph, GridPaddingMode::Reflection, GridSampleMode::Bilinear};
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    // Choose different input and output resolutions so that a gradient
    // accidentally checked against the source image will be rejected.
    for (shape, size) in [
        (&[2, 2, 4, 6][..], &[2, 2, 3, 5][..]),
        (&[2, 2, 3, 4, 5][..], &[2, 2, 4, 3, 2][..]),
    ] {
        let d = size.len() - 2;
        let theta = Tensor::new(
            (0..size[0] * d * (d + 1))
                .map(|i| (0.37151 + i as f64 * 1.37).sin() * 0.65)
                .collect(),
            vec![size[0], d, d + 1],
        )?;
        let input = values(shape, 0.901)?;
        let seed = values(size, 1.257)?;
        let x = gpu.upload_f64(&input)?;
        let t = gpu.upload_f64(&theta)?;
        let grad = gpu.upload_f64(&seed)?;
        for align in [false, true] {
            let graph = ForwardGraph::build_multi(2, |g, x| {
                let grid = g.affine_grid(x[1], size, align)?;
                Ok(vec![
                    g.grid_sample(x[0], grid, Bilinear, Reflection, align)?,
                ])
            })?;
            let expected = Device::Cpu
                .bind_graph_f64(&graph)?
                .vjp(&[&input, &theta], &[&seed])?;
            let before = gpu.transfer_stats();
            let grid = t.affine_grid(size, align)?;
            let y = x.grid_sample(&grid, Bilinear, Reflection, align)?;
            let (dx, dg) = x.grid_sample_vjp(&grid, Bilinear, Reflection, align, &grad)?;
            let dt = t.affine_grid_vjp(size, align, &dg)?;
            let transfers = gpu.transfer_stats().since(before);
            assert_eq!(
                (
                    transfers.uploaded_bytes,
                    transfers.downloaded_bytes,
                    transfers.waits
                ),
                (0, 0, 0)
            );
            close(&expected.outputs[0], &y.to_cpu()?);
            close(expected.inputs[0].as_ref().unwrap(), &dx.to_cpu()?);
            close(expected.inputs[1].as_ref().unwrap(), &dt.to_cpu()?);
            assert!(
                x.grid_sample_vjp(&grid, Bilinear, Reflection, align, &x)
                    .is_err()
            );
            assert!(x.affine_grid_vjp(size, align, &dg).is_err());
            assert!(t.affine_grid_vjp(size, align, &x).is_err());
        }
    }
    Ok(())
}
