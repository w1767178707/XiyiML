use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{
        self, ForwardGraph,
        InterpolationMode::{self, *},
        Linear, Module,
    },
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target, TransferStats};

fn values(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 17 + 9) % 83) as f32 / 32. - 1.2)
            .collect(),
        shape.to_vec(),
    )
}

fn close(actual: &Tensor, expected: &[f64]) {
    assert_eq!(actual.numel(), expected.len());
    for (i, (x, y)) in actual.data().iter().zip(expected).enumerate() {
        assert!(
            (x - y).abs() < 3e-5 * (1. + y.abs()),
            "index {i}: {x} vs {y}"
        );
    }
}

fn compare(
    gpu: &Gpu,
    shape: &[usize],
    size: &[usize],
    mode: InterpolationMode,
    align: bool,
    aa: bool,
) -> Result<()> {
    let x = values(shape)?;
    x.set_requires_grad(true)?;
    let layer = nn::Upsample {
        output_size: size.to_vec(),
        mode,
        align_corners: align,
    };
    let cpu = if aa {
        nn::interpolate_antialias(&x, size.try_into().unwrap(), mode, align)?
    } else {
        layer.forward(&x)?
    };
    let dy = values(&cpu.shape())?;
    cpu.backward_with_grad(&dy.data())?;
    let gx = gpu.upload(&x)?;
    let grad = gpu.upload(&dy)?;
    let (y, dx) = if aa {
        let size = size.try_into().unwrap();
        (
            gx.interpolate_antialias(size, mode, align)?,
            gx.interpolate_antialias_vjp(size, mode, align, &grad)?,
        )
    } else {
        (
            gpu.accelerate(&layer)?.forward(&gx)?,
            gx.interpolate_vjp(size, mode, align, &grad)?,
        )
    };
    assert_eq!(y.shape(), cpu.shape());
    assert_eq!(dx.shape(), shape);
    close(&y.to_cpu()?, &cpu.data());
    close(&dx.to_cpu()?, &x.grad().unwrap());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn upsample_modes_cover_all_ranks_and_transposed_filters() -> Result<()> {
    let gpu = Gpu::new()?;
    for align in [false, true] {
        for mode in [Nearest, NearestExact, Linear, Area] {
            compare(&gpu, &[2, 3, 9], &[13], mode, align, false)?;
        }
        for mode in [Nearest, NearestExact, Bilinear, Bicubic, Area] {
            compare(&gpu, &[2, 3, 5, 7], &[9, 3], mode, align, false)?;
            compare(&gpu, &[2, 3, 5, 7], &[10, 14], mode, align, false)?;
            compare(&gpu, &[1, 2, 1, 3], &[2, 6], mode, align, false)?;
            compare(&gpu, &[2, 1, 1, 4], &[3, 1], mode, align, false)?;
        }
        for mode in [NearestExact, Trilinear, Area] {
            compare(&gpu, &[2, 3, 2, 5, 7], &[5, 1, 4], mode, align, false)?;
        }
    }
    let x = values(&[1, 2, 3, 5])?;
    let a = nn::UpsamplingNearest2d::new([7, 4]);
    let b = nn::UpsamplingBilinear2d::new([2, 9]);
    close(&gpu.accelerate(&a)?.predict(&x)?, &a.forward(&x)?.data());
    close(&gpu.accelerate(&b)?.predict(&x)?, &b.forward(&x)?.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn antialias_and_invalid_sizes_check_endpoints_and_cached_taps() -> Result<()> {
    let gpu = Gpu::new()?;
    for mode in [Bilinear, Bicubic] {
        for align in [true, false] {
            compare(&gpu, &[2, 1, 8, 13], &[3, 7], mode, align, true)?;
            compare(&gpu, &[2, 1, 2, 5], &[1, 9], mode, align, true)?;
        }
    }
    let x = gpu.upload(&values(&[2, 4, 8, 11])?)?;
    assert!(x.interpolate(&[2, 7], Linear, false).is_err());
    assert!(x.interpolate(&[0, 2], Nearest, false).is_err());
    assert!(x.interpolate(&[usize::MAX, 4], Bicubic, false).is_err());
    assert!(x.interpolate_antialias([8, 11], Nearest, false).is_err());
    assert!(x.interpolate_vjp(&[3, 7], Bilinear, false, &x).is_err());
    let first = x.interpolate_antialias([3, 7], Bicubic, true)?;
    let before = gpu.transfer_stats();
    let second = x.interpolate_antialias([3, 7], Bicubic, true)?;
    assert_eq!(
        gpu.transfer_stats().since(before),
        TransferStats {
            submissions: 1,
            ..Default::default()
        }
    );
    assert_eq!(first.to_cpu()?.data(), second.to_cpu()?.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn train_graph_through_resizing_and_repeated_antialias() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut resize = ForwardGraph::new();
    resize.interpolate_antialias(resize.input(), [2, 3], Bicubic, false)?;
    let data = values(&[2, 3, 7, 9])?;
    let fast = gpu.accelerate(&resize)?;
    assert!(fast.cpu_layers().is_empty());
    close(&fast.predict(&data)?, &resize.forward(&data)?.data());
    let mut rng = Rng::new(231);
    let projection = Linear::new(4, 30, true, &mut rng)?;
    let readout = Linear::new(12, 4, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let y = g.apply(g.input(), &projection)?;
    let y = g.reshape(y, &[-1, 2, 3, 5])?;
    let y = g.interpolate(y, &[7, 9], Bilinear, false)?;
    let y = g.interpolate_antialias(y, [2, 3], Bicubic, false)?;
    let y = g.reshape(y, &[-1, 12])?;
    g.apply(y, &readout)?;
    g.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate_graph(&g)?;
    assert!(net.cpu_layers().is_empty() && net.supports_training());
    let x = values(&[5, 4])?;
    let labels = [0, 1, 3, 2, 1];
    let gx = gpu.upload(&x)?;
    let target = gpu.class_labels(&labels)?;
    let mut opt = Sgd::new(g.parameters(), 0.01)?;
    for i in 0..3 {
        opt.zero_grad();
        let l = loss::cross_entropy(&g.forward(&x)?, &labels)?;
        l.backward()?;
        opt.step()?;
        let start = gpu.transfer_stats();
        let dl = net.step(&gx, Target::Resident(&target), 0.01)?;
        if i > 0 {
            assert_eq!(
                gpu.transfer_stats().since(start),
                TransferStats {
                    submissions: 1,
                    ..Default::default()
                }
            );
        }
        close(&dl.to_cpu()?, &l.data());
    }
    let expected = g.parameters().iter().map(Tensor::data).collect::<Vec<_>>();
    net.sync_to_cpu()?;
    for (p, e) in g.parameters().iter().zip(expected) {
        close(p, &e);
    }
    Ok(())
}
