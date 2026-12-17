use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, Module, PoolConfig},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, GpuTensor, Target, TransferStats};

fn data(shape: &[usize], bias: f32) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 59 + 11) % 97) as f32 / 32. + bias)
            .collect(),
        shape.to_vec(),
    )
}

fn check(actual: &GpuTensor, expected: &[f64]) -> Result<()> {
    let a = actual.to_cpu()?.data();
    assert_eq!(a.len(), expected.len());
    for (i, (&v, &w)) in a.iter().zip(expected).enumerate() {
        assert!(
            (v - w).abs() <= 3e-5 * (1. + w.abs()) || (v.is_nan() && w.is_nan()),
            "index {i} expected {w}, got {v}"
        );
    }
    Ok(())
}

fn compare<M: Module + 'static>(
    gpu: &Gpu,
    layer: &M,
    x: &Tensor,
    op: impl Fn(&GpuTensor, Option<&GpuTensor>) -> Result<GpuTensor>,
) -> Result<()> {
    x.zero_grad();
    x.set_requires_grad(true)?;
    let y = layer.forward(x)?;
    let dy = data(&y.shape(), -1.375)?;
    y.backward_with_grad(&dy.data())?;
    let gx = gpu.upload(x)?;
    let gy = gpu.upload(&dy)?;
    let start = gpu.transfer_stats();
    let out = op(&gx, None)?;
    let dx = op(&gx, Some(&gy))?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            submissions: 2,
            ..Default::default()
        }
    );
    assert_eq!(out.shape(), y.shape());
    assert_eq!(dx.shape(), x.shape());
    check(&out, &y.data())?;
    check(&dx, &x.grad().unwrap())?;
    check(&layer.accelerate(gpu)?.forward(&gx)?, &y.data())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn windows_and_adaptive_grids() -> Result<()> {
    let gpu = Gpu::new()?;
    for (shape, k, s, p, d) in [
        (vec![3, 12], vec![2], vec![2], vec![0], vec![1]),
        (vec![2, 3, 11], vec![4], vec![3], vec![2], vec![2]),
        (
            vec![3, 4, 5],
            vec![3, 3],
            vec![2, 1],
            vec![1, 1],
            vec![2, 1],
        ),
        (
            vec![3, 4, 6, 8],
            vec![2; 3],
            vec![2; 3],
            vec![0; 3],
            vec![1; 3],
        ),
        (
            vec![2, 2, 5, 6, 8],
            vec![2, 3, 4],
            vec![1, 3, 3],
            vec![1, 1, 2],
            vec![1, 2, 2],
        ),
    ] {
        let x = data(&shape, -1.5)?;
        let mut c = PoolConfig::new(k);
        c.padding = p;
        c.stride = s;
        for ceil in [false, true] {
            c.ceil_mode = ceil;
            for mode in 0..4 {
                c.count_include_pad = mode == 1;
                c.divisor_override = (mode == 2).then_some(7);
                c.dilation = if mode == 3 {
                    d.clone()
                } else {
                    vec![1; d.len()]
                };
                let l = if mode == 3 {
                    nn::PoolNd::max(c.clone())?
                } else {
                    nn::PoolNd::avg(c.clone())?
                };
                compare(&gpu, &l, &x, |v, g| match g {
                    Some(dy) => gpu.pool_nd_backward(v, &l, dy),
                    None => gpu.pool_nd(v, &l),
                })?;
            }
        }
        for size in [1, 3, 9] {
            for maximum in [false, true] {
                let l = nn::AdaptivePoolNd::new(vec![size; d.len()], maximum)?;
                compare(&gpu, &l, &x, |v, g| match g {
                    Some(dy) => gpu.adaptive_pool_nd_backward(v, &l, dy),
                    None => gpu.adaptive_pool_nd(v, &l),
                })?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn lp_windows_and_edges() -> Result<()> {
    let gpu = Gpu::new()?;
    for rank in 1..=3 {
        let mut config = PoolConfig::new(vec![3; rank]);
        config.ceil_mode = true;
        config.stride = vec![2; rank];
        for p in [1., 2., 3., 1.5] {
            let layer = nn::LpPoolNd::new(p, config.clone())?;
            let x = data(
                &vec![6; rank + 1],
                if p == 2. || p == 1. { -1.5 } else { 0.125 },
            )?;
            compare(&gpu, &layer, &x, |v, g| match g {
                Some(dy) => gpu.lp_pool_nd_backward(v, &layer, dy),
                None => gpu.lp_pool_nd(v, &layer),
            })?;
        }
    }
    let zeros = Tensor::from_f32_values(vec![0.; 8], vec![1, 8])?;
    let layer = nn::LpPool1d::new(2., PoolConfig::new([2]))?;
    compare(&gpu, &layer, &zeros, |v, g| match g {
        Some(dy) => gpu.lp_pool_nd_backward(v, &layer, dy),
        None => gpu.lp_pool_nd(v, &layer),
    })?;
    let layer = nn::MaxPool1d::new(PoolConfig::new([3]))?;
    let ties = Tensor::from_f32_values(vec![1., 1., 0., f32::NAN, 4., f32::NAN], vec![1, 6])?;
    compare(&gpu, &layer, &ties, |v, g| match g {
        Some(dy) => gpu.pool_nd_backward(v, &layer, dy),
        None => gpu.pool_nd(v, &layer),
    })?;
    let x = gpu.upload(&zeros)?;
    assert!(gpu.pool_nd_backward(&x, &layer, &x).is_err());
    let volume = nn::AdaptiveAvgPool3d::new([1; 3])?;
    assert!(gpu.adaptive_pool_nd(&x, &volume).is_err());
    let mut c = PoolConfig::new([2]);
    c.padding = vec![1];
    c.dilation = vec![2];
    let single = gpu.upload(&data(&[1, 1], 0.)?)?;
    assert!(gpu.pool_nd(&single, &nn::PoolNd::max(c.clone())?).is_err());
    c.stride = vec![usize::MAX];
    assert!(gpu.pool_nd(&x, &nn::PoolNd::max(c)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn sequence_and_custom_training() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(75);
    let x = data(&[4, 2, 4, 4, 4], -1.)?;
    let labels = [0, 1, 1, 2];
    let seq = nn::Sequential::new()
        .add(nn::AvgPool3d::new(PoolConfig::new([2; 3]))?)
        .add(nn::AdaptiveMaxPool3d::new([1; 3])?)
        .add(nn::Flatten::default())
        .add(nn::Linear::new(2, 3, true, &mut rng)?);
    seq.to_dtype(DType::F32)?;
    let mut fast = seq.accelerate(&gpu)?;
    assert!(fast.supports_training());
    let expected = loss::cross_entropy(&seq.forward(&x)?, &labels)?;
    assert!((fast.train_batch(&x, &labels, 0.03)? - expected.data()[0]).abs() < 3e-5);

    let projection = nn::Linear::new(4, 4, true, &mut rng)?;
    let max = nn::MaxPool3d::new(PoolConfig::new([2; 3]))?;
    let avg = nn::AdaptiveAvgPool3d::new([2; 3])?;
    let head = nn::Linear::new(16, 3, true, &mut rng)?;
    let mut g = nn::ForwardGraph::new();
    let h = g.apply_named(g.input(), "projection", &projection)?;
    let a = g.apply(h, &max)?;
    let b = g.apply(h, &avg)?;
    let c = g.add(a, b)?;
    let f = g.reshape(c, &[-1, 16])?;
    g.apply_named(f, "head", &head)?;
    g.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate_graph(&g)?;
    let mut sgd = Sgd::new(g.parameters(), 0.03)?;
    let gx = gpu.upload(&x)?;
    let target = gpu.class_labels(&labels)?;
    for _ in 0..3 {
        sgd.zero_grad();
        let expected = loss::cross_entropy(&g.forward(&x)?, &labels)?;
        expected.backward()?;
        sgd.step()?;
        let start = gpu.transfer_stats();
        let value = model.step(&gx, Target::Resident(&target), 0.03)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        check(&value, &expected.data())?;
    }
    check(&model.forward(&gx)?, &g.forward(&x)?.data())?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fractional_selections_and_gradients() -> Result<()> {
    use nn::FractionalPoolOutput::{Ratio, Size};
    let gpu = Gpu::new()?;
    let layer = nn::FractionalMaxPool2d::new([3, 4], Ratio([0.55, 0.6]), 9)?;
    let volume = nn::FractionalMaxPool3d::new([2, 3, 2], Size([1, 4, 5]), 19)?;
    for (shape, rank) in [(vec![2, 9, 11], 2), (vec![2, 2, 5, 9, 10], 3)] {
        let x = data(&shape, -0.8)?;
        x.set_requires_grad(true)?;
        let samples = Tensor::from_f32_values(
            (0..6 * rank).map(|i| ((i * 5) % 13) as f32 / 13.).collect(),
            vec![3, 2, rank],
        )?;
        let gx = gpu.upload(&x)?;
        let ((y, indices), result) = if rank == 2 {
            (
                layer.forward_with_samples(&x, &samples)?,
                gpu.fractional_max_pool2d(&gx, &layer, &samples)?,
            )
        } else {
            (
                volume.forward_with_samples(&x, &samples)?,
                gpu.fractional_max_pool3d(&gx, &volume, &samples)?,
            )
        };
        let dy = data(&y.shape(), -1.375)?;
        y.backward_with_grad(&dy.data())?;
        assert_eq!(result.output.shape(), y.shape());
        check(&result.output, &y.data())?;
        assert_eq!(result.indices()?.data(), indices.data());
        let grad = gpu.upload(&dy)?;
        let start = gpu.transfer_stats();
        let dx = result.backward(&grad)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        check(&dx, &x.grad().unwrap())?;
        assert!(result.backward(&gx).is_err());
        if rank == 3 {
            let fast = volume.accelerate(&gpu)?;
            for _ in 0..3 {
                check(&fast.forward(&gx)?, &volume.forward(&x)?.data())?;
            }
            let before = volume.rng_states();
            let _ = fast.forward(&gx)?;
            assert_eq!(volume.rng_states(), before);
            let _ = volume.forward(&x)?;
            let expected = volume.rng_states();
            volume.load_rng_states(&before)?;
            fast.sync_to_cpu()?;
            assert_eq!(volume.rng_states(), expected);
        }
    }
    let gx = gpu.upload(&data(&[2, 9, 11], 0.)?)?;
    let samples = Tensor::from_f32_values(vec![0., 0., 1., 0.], vec![1, 2, 2])?;
    assert!(gpu.fractional_max_pool2d(&gx, &layer, &samples).is_err());
    let invalid = nn::FractionalMaxPool3d::new([2; 3], Size([3; 3]), 7)?;
    let x = gpu.upload(&data(&[2, 4, 4, 4], 0.)?)?;
    assert!(invalid.accelerate(&gpu)?.forward(&x).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fractional_shared_rng_graph_training_and_replay() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(20);
    let projection = nn::Linear::new(11, 11, true, &mut rng)?;
    let layer = nn::FractionalMaxPool2d::new([3, 3], nn::FractionalPoolOutput::Size([5, 6]), 1234)?;
    let head = nn::Linear::new(60, 3, true, &mut rng)?;
    let mut g = nn::ForwardGraph::new();
    let h = g.apply_named(g.input(), "projection", &projection)?;
    let a = g.apply(h, &layer)?;
    let b = g.apply(h, &layer)?;
    let c = g.add(a, b)?;
    let flat = g.reshape(c, &[-1, 60])?;
    g.apply_named(flat, "head", &head)?;
    g.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate_graph(&g)?;
    let mut sgd = Sgd::new(g.parameters(), 0.002)?;
    let labels = [0, 1, 2];
    let target = gpu.class_labels(&labels)?;
    let x = data(&[3, 2, 9, 11], -1.5)?;
    let gx = gpu.upload(&x)?;
    for _ in 0..4 {
        check(&model.forward(&gx)?, &g.forward(&x)?.data())?;
        sgd.zero_grad();
        let expected = loss::cross_entropy(&g.forward(&x)?, &labels)?;
        expected.backward()?;
        sgd.step()?;
        let start = gpu.transfer_stats();
        let loss = model.step(&gx, Target::Resident(&target), 0.002)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        check(&loss, &expected.data())?;
    }
    check(&model.forward(&gx)?, &g.forward(&x)?.data())
}
