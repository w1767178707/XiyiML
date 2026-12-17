use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{
        self, AdaptiveAvgPool2d, AdaptiveMaxPool2d, AvgPool2d, Conv2d, Conv2dConfig, ConvNd,
        ConvNdConfig, MaxPool2d, Module,
    },
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, GpuConv2d, GpuTensor};

fn data(shape: &[usize]) -> Result<Tensor> {
    let values = (0..shape.iter().product())
        .map(|i| ((i * 71 + i / 31 + 17) % 89) as f32 / 32. - 1.25)
        .collect();
    Tensor::from_f32_values(values, shape.to_vec())
}

fn close(got: &GpuTensor, shape: &[usize], values: &[f64]) -> Result<()> {
    assert_eq!(got.shape(), shape);
    let actual = got.to_cpu()?.data();
    assert_eq!(actual.len(), values.len());
    for (i, (&x, &y)) in actual.iter().zip(values).enumerate() {
        assert!(
            (x - y).abs() <= 3e-5 * (1. + y.abs()),
            "index {i} got {x} expected {y}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn direct_tiled_grouped_and_depthwise() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(781);
    for (cin, cout, groups, kernel_size, stride, padding, dilation, bias) in [
        (1, 4, 1, [3, 3], [1, 1], [1, 1], [1, 1], true),
        (4, 4, 4, [3, 2], [2, 1], [1, 0], [1, 2], false),
        (3, 17, 1, [3, 3], [1, 1], [1, 1], [1, 1], false),
        (6, 38, 2, [3, 2], [1, 2], [2, 1], [2, 3], true),
        (9, 16, 1, [1, 1], [1, 1], [0, 0], [1, 1], true),
    ] {
        let config = Conv2dConfig {
            in_channels: cin,
            out_channels: cout,
            groups,
            kernel_size,
            stride,
            padding,
            dilation,
            bias,
        };
        let layer = Conv2d::new(config, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        let x = data(&[2, cin, 9, 13])?;
        x.set_requires_grad(true)?;
        let y = layer.forward(&x)?;
        let seed = data(&y.shape())?;
        y.backward_with_grad(&seed.data())?;
        let gpu_layer = GpuConv2d::from_cpu(&gpu, &layer)?;
        let gx = gpu.upload(&x)?;
        close(&gpu_layer.forward(&gx)?, &y.shape(), &y.data())?;
        close(&gpu_layer.forward_relu(&gx)?, &y.shape(), &y.relu()?.data())?;
        let grad = gpu_layer.backward(&gx, &gpu.upload(&seed)?)?;
        close(&grad.grad_input, &x.shape(), &x.grad().unwrap())?;
        close(
            &grad.grad_weight,
            &layer.weight.shape(),
            &layer.weight.grad().unwrap(),
        )?;
        assert_eq!(bias, grad.grad_bias.is_some());
        if let Some(b) = &layer.bias {
            close(
                grad.grad_bias.as_ref().unwrap(),
                &b.shape(),
                &b.grad().unwrap(),
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn output_padding_requires_a_transposed_device_convolution() -> Result<()> {
    let gpu = Gpu::new()?;
    let weight = gpu.upload(&data(&[4, 4, 3, 3])?)?;
    let mut cfg = ConvNdConfig::new(4, 4, [3, 3]);
    cfg.bias = false;
    cfg.stride = vec![2, 2];
    cfg.output_padding = vec![1, 0];
    assert!(GpuConv2d::from_tensors(&cfg, weight.clone(), None).is_err());
    cfg.transposed = true;
    let layer = GpuConv2d::from_tensors(&cfg, weight, None)?;
    assert_eq!(layer.output_padding(), Some([1, 0]));
    let x = gpu.upload(&data(&[1, 4, 3, 3])?)?;
    assert_eq!(layer.forward(&x)?.shape(), [1, 4, 8, 7]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spatial_convolutions_and_transposes() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(401);
    let mut one = ConvNdConfig::new(4, 6, [3]);
    one.groups = 2;
    one.stride = vec![2];
    one.dilation = vec![3];
    one.padding = vec![1];
    one.output_padding = vec![2];
    let mut deconv = ConvNdConfig::new(6, 10, [2, 3]);
    deconv.transposed = true;
    deconv.groups = 2;
    deconv.stride = vec![3, 2];
    deconv.padding = vec![1, 2];
    deconv.output_padding = vec![1, 1];
    deconv.dilation = vec![1, 2];
    let mut tiled = ConvNdConfig::new(32, 32, [3, 3]);
    tiled.padding = vec![1; 2];
    tiled.groups = 2;
    let mut depth = ConvNdConfig::new(3, 3, [3, 3]);
    depth.padding = vec![1; 2];
    depth.groups = 3;
    depth.bias = false;
    let mut multiplier = ConvNdConfig::new(3, 6, [3, 3]);
    multiplier.padding = vec![1; 2];
    multiplier.groups = 3;
    let mut point = ConvNdConfig::new(8, 16, [1, 1]);
    point.groups = 2;
    let mut volume = ConvNdConfig::new(4, 6, [2, 3, 2]);
    volume.groups = 2;
    volume.stride = vec![2, 1, 2];
    volume.padding = vec![1, 1, 0];
    volume.dilation = vec![2, 1, 1];
    volume.output_padding = vec![1, 0, 1];
    for (config, shape) in [
        (one.clone(), vec![4, 17]),
        (one, vec![3, 4, 19]),
        (deconv, vec![2, 6, 7, 8]),
        (tiled.clone(), vec![2, 32, 8, 8]),
        (tiled, vec![32, 16, 12]),
        (depth.clone(), vec![3, 3, 11, 17]),
        (depth.clone(), vec![2, 3, 1, 4]),
        (depth, vec![2, 3, 1, 1]),
        (multiplier.clone(), vec![2, 3, 7, 12]),
        (multiplier, vec![3, 5, 8]),
        (point.clone(), vec![2, 8, 8, 13]),
        (point, vec![8, 7, 7]),
        (ConvNdConfig::new(8, 12, [1]), vec![8, 36]),
        (volume.clone(), vec![2, 4, 5, 4, 7]),
        (volume, vec![4, 6, 5, 6]),
    ] {
        for transposed in [false, true] {
            let mut c = config.clone();
            c.transposed = transposed;
            if !transposed {
                c.output_padding.fill(0);
            }
            let layer = ConvNd::new(c.clone(), &mut rng)?;
            layer.to_dtype(DType::F32)?;
            let x = data(&shape)?;
            x.set_requires_grad(true)?;
            let y = layer.forward(&x)?;
            let seed = data(&y.shape())?;
            y.backward_with_grad(&seed.data())?;
            let conv = GpuConv2d::from_nd(&gpu, &layer)?;
            assert_eq!(conv.nd_config().unwrap().kernel_size, c.kernel_size);
            assert_eq!(conv.output_padding().is_some(), transposed);
            assert_eq!(conv.spatial_rank(), c.kernel_size.len());
            let (gx, dy) = (gpu.upload(&x)?, gpu.upload(&seed)?);
            close(&conv.forward(&gx)?, &y.shape(), &y.data())?;
            close(&conv.forward_relu(&gx)?, &y.shape(), &y.relu()?.data())?;
            let g = conv.backward(&gx, &dy)?;
            close(&g.grad_input, &shape, &x.grad().unwrap())?;
            close(
                &g.grad_weight,
                &layer.weight.shape(),
                &layer.weight.grad().unwrap(),
            )?;
            if let Some(b) = &layer.bias {
                close(
                    g.grad_bias.as_ref().unwrap(),
                    &b.shape(),
                    &b.grad().unwrap(),
                )?;
            }
            let (dx, dw, db) = conv.backward_selected(&gx, &dy, false, true, false)?;
            assert!(dx.is_none() && db.is_none());
            assert_eq!(dw.unwrap().to_cpu()?.data(), g.grad_weight.to_cpu()?.data());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn accelerate_encoder_decoder() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(783);
    for dims in 1..=3 {
        let mut c = ConvNdConfig::new(2, 3, vec![2; dims]);
        c.stride = vec![2; dims];
        let mut model = nn::Sequential::new()
            .add(ConvNd::new(c.clone(), &mut rng)?)
            .add(nn::Relu);
        c.in_channels = 3;
        c.out_channels = 2;
        match dims {
            1 => model.push(nn::ConvTranspose1d::new(c, &mut rng)?),
            2 => model.push(nn::ConvTranspose2d::new(c, &mut rng)?),
            _ => model.push(nn::ConvTranspose3d::new(c, &mut rng)?),
        };
        let model = model.add(nn::Relu).add(nn::Flatten::default());
        model.to_dtype(DType::F32)?;
        let x = data(&[2, 2, 4, 4, 4][..2 + dims])?;
        let mut fast = model.accelerate(&gpu)?;
        assert!(fast.supports_training() && fast.cpu_layers().is_empty());
        let mut sgd = Sgd::new(model.trainable_parameters()?, 0.01)?;
        let y = model.forward(&x)?;
        let target = data(&y.shape())?;
        let before = loss::mse(&y, &target)?;
        before.backward()?;
        sgd.step()?;
        let input = gpu.upload(&x)?;
        let gt = gpu.upload(&target)?;
        let score = fast.step(&input, xiyiml_gpu::Target::Mse(&gt), 0.01)?;
        close(&score, &before.shape(), &before.data())?;
        close(
            &fast.forward(&input)?,
            &y.shape(),
            &model.forward(&x)?.data(),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn disjoint_pool_indices_and_gradient() -> Result<()> {
    let gpu = Gpu::new()?;
    for shape in [vec![2, 4, 14], vec![2, 5, 10, 16]] {
        let x = data(&shape)?;
        x.set_requires_grad(true)?;
        let y = MaxPool2d::new([2; 2], [2; 2], [0; 2])?.forward(&x)?;
        let seed = data(&y.shape())?;
        y.backward_with_grad(&seed.data())?;
        let dx = gpu.max_pool2d_backward(
            &gpu.upload(&x)?,
            [2; 2],
            [2; 2],
            [0; 2],
            &gpu.upload(&seed)?,
        )?;
        assert_eq!(dx.to_cpu()?.data(), x.grad().unwrap());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn overlapping_pools_and_adaptive_windows() -> Result<()> {
    let gpu = Gpu::new()?;
    for shape in [&[2, 7, 9][..], &[2, 3, 7, 9][..]] {
        let x = data(shape)?;
        x.set_requires_grad(true)?;
        let gx = gpu.upload(&x)?;
        let check = |cpu: Tensor,
                     got: GpuTensor,
                     back: &dyn Fn(&GpuTensor) -> Result<GpuTensor>|
         -> Result<()> {
            x.zero_grad();
            let dy = data(&cpu.shape())?;
            cpu.backward_with_grad(&dy.data())?;
            close(&got, &cpu.shape(), &cpu.data())?;
            close(&back(&gpu.upload(&dy)?)?, &x.shape(), &x.grad().unwrap())
        };
        for (k, s, p) in [([3, 4], [1, 2], [1, 2]), ([2, 1], [4, 2], [0, 0])] {
            check(
                MaxPool2d::new(k, s, p)?.forward(&x)?,
                gpu.max_pool2d(&gx, k, s, p)?,
                &|dy| gpu.max_pool2d_backward(&gx, k, s, p, dy),
            )?;
            for count in [true, false] {
                check(
                    AvgPool2d::new(k, s, p)?
                        .count_include_pad(count)
                        .forward(&x)?,
                    gpu.avg_pool2d(&gx, k, s, p, count)?,
                    &|dy| gpu.avg_pool2d_backward(&gx, k, s, p, count, dy),
                )?;
            }
        }
        for output in [[1, 1], [3, 4], [9, 11]] {
            check(
                AdaptiveAvgPool2d::new(output)?.forward(&x)?,
                gpu.adaptive_avg_pool2d(&gx, output)?,
                &|dy| gpu.adaptive_avg_pool2d_backward(&gx, output, dy),
            )?;
            check(
                AdaptiveMaxPool2d::new(output)?.forward(&x)?,
                gpu.adaptive_max_pool2d(&gx, output)?,
                &|dy| gpu.adaptive_max_pool2d_backward(&gx, output, dy),
            )?;
        }
    }
    let equal = gpu.upload(&Tensor::from_f32_values(vec![1.; 9], vec![1, 3, 3])?)?;
    let seed = gpu.upload(&Tensor::from_f32_values(vec![1.; 4], vec![1, 2, 2])?)?;
    let dx = gpu.max_pool2d_backward(&equal, [2, 2], [1, 1], [0, 0], &seed)?;
    assert_eq!(dx.to_cpu()?.data(), [1., 1., 0., 1., 1., 0., 0., 0., 0.]);
    let mut pixels = vec![0.; 224 * 224];
    pixels[47_123] = 1.;
    let image = gpu.upload(&Tensor::from_f32_values(pixels, vec![1, 224, 224])?)?;
    let seed = gpu.upload(&Tensor::from_f32_values(vec![1.], vec![1, 1, 1])?)?;
    let dx = gpu.adaptive_max_pool2d_backward(&image, [1, 1], &seed)?;
    assert_eq!(dx.to_cpu()?.data(), image.to_cpu()?.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn reject_invalid_shapes_and_contexts() -> Result<()> {
    let gpu = Gpu::new()?;
    let c = Conv2dConfig {
        bias: false,
        ..Default::default()
    };
    let w = gpu.upload(&data(&[1, 1, 3, 3])?)?;
    let x = gpu.upload(&data(&[1, 1, 7, 7])?)?;
    for invalid in [
        Conv2dConfig { groups: 0, ..c },
        Conv2dConfig {
            stride: [0, 1],
            ..c
        },
        Conv2dConfig {
            in_channels: 2,
            ..c
        },
        Conv2dConfig {
            out_channels: 4,
            ..c
        },
        Conv2dConfig {
            padding: [usize::MAX, 1],
            ..c
        },
        Conv2dConfig { bias: true, ..c },
        Conv2dConfig {
            dilation: [usize::MAX, 1],
            ..c
        },
    ] {
        assert!(gpu.conv2d(&x, &w, None, invalid).is_err());
    }
    assert!(gpu.conv2d_backward(&x, &w, None, c, &w).is_err());
    assert!(gpu.avg_pool2d(&x, [2, 2], [1, 1], [3, 0], true).is_err());
    assert!(gpu.max_pool2d(&x, [0, 0], [1, 1], [0, 0]).is_err());
    assert!(gpu.adaptive_max_pool2d(&x, [0, 1]).is_err());
    assert!(gpu.adaptive_avg_pool2d(&x, [usize::MAX, 1]).is_err());
    let other = Gpu::new()?.upload(&data(&[1, 1, 5, 5])?)?;
    assert!(gpu.conv2d(&other, &w, None, c).is_err());
    assert!(gpu.conv2d_backward(&x, &w, None, c, &other).is_err());
    assert!(
        gpu.adaptive_max_pool2d_backward(&x, [5, 5], &other)
            .is_err()
    );
    Ok(())
}
