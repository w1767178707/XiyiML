use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::functional::{self, SpikeCoding},
};
use xiyiml_gpu::{Gpu, GpuTensor, Target, TransferStats};

fn input(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 37 % 113) as f32 - 29.) / 32.)
            .collect(),
        shape.to_vec(),
    )
}

fn exact(a: &Tensor, b: GpuTensor) -> Result<()> {
    let actual = b.to_cpu()?;
    assert_eq!(a.shape(), actual.shape());
    assert_eq!(a.data(), actual.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn strided_axes_temporal_differences_and_views() -> Result<()> {
    let g = Gpu::new()?;
    let x = input(&[7, 3, 19])?;
    let d = g.upload(&x)?;
    let start = g.transfer_stats();
    let y = d.unsqueeze(-2)?.squeeze(Some(2))?;
    assert_eq!(g.transfer_stats().since(start), TransferStats::default());
    exact(&x, y)?;
    exact(&x.flip(&[-1, 0])?, d.flip(&[-1, 0])?)?;
    exact(
        &x.roll(&[isize::MIN, 6, -5], &[1, 1, -1])?,
        d.roll(&[isize::MIN, 6, -5], &[1, 1, -1])?,
    )?;
    exact(&x.roll(&[-130], &[])?, d.roll(&[-130], &[])?)?;
    for k in -3..=3 {
        exact(&x.rot90(k, [-1, 0])?, d.rot90(k, [-1, 0])?)?;
    }
    exact(&x.select(-2, -1)?, d.select(-2, -1)?)?;
    exact(&x.repeat(&[2, 1, 3, 2])?, d.repeat(&[2, 1, 3, 2])?)?;
    exact(&x.tile(&[2, 3])?, d.tile(&[2, 3])?)?;
    for dim in [None, Some(-2), Some(0)] {
        exact(
            &x.repeat_interleave(&Tensor::from_i64(vec![3], vec![])?, dim)?,
            d.repeat_interleave(3, dim)?,
        )?;
    }
    for dim in [0, 1, -1] {
        exact(&x.diff(2, dim, None, None)?, d.diff(2, dim)?)?;
    }
    for axis in [0, -1] {
        let mut expected = x.clone();
        for order in 1..=5 {
            expected = expected.diff(1, axis, None, None)?;
            exact(&expected, d.diff(order, axis)?)?;
        }
    }
    assert!(d.repeat(&[3]).is_err());
    assert!(d.repeat(&[1, usize::MAX, 1]).is_err());
    assert!(d.rot90(1, [2, -1]).is_err());
    assert!(d.roll(&[1], &[1, 1]).is_err());
    assert!(d.flip(&[-2, 1]).is_err());
    assert!(d.unsqueeze(4).is_err());
    assert!(d.select(1, -4).is_err());
    assert!(d.diff(3, 1).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn contiguous_runs_keep_repeat_boundaries_and_singleton_views() -> Result<()> {
    let g = Gpu::new()?;
    let x = input(&[2, 1, 3, 4, 1, 5, 2, 1])?;
    let d = g.upload(&x)?;
    let start = g.transfer_stats();
    let flipped = d.flip(&[1, 4, -1])?;
    let rotated = d.rot90(1, [0, 1])?;
    assert_eq!(g.transfer_stats().since(start), TransferStats::default());
    exact(&x, flipped)?;
    exact(&x.rot90(1, [0, 1])?, rotated)?;
    for dims in [&[0, 2, 3, 5, 6][..], &[2, 3, 6]] {
        exact(&x.flip(dims)?, d.flip(dims)?)?;
    }
    let repeats = [2, 1, 2, 1, 3, 2, 1, 1];
    exact(&x.repeat(&repeats)?, d.repeat(&repeats)?)?;
    exact(&x.roll(&[1, 1], &[2, 3])?, d.roll(&[1, 1], &[2, 3])?)?;
    exact(&x.rot90(3, [2, 5])?, d.rot90(3, [2, 5])?)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spike_slots_tail_bins_and_ste_match_cpu() -> Result<()> {
    let g = Gpu::new()?;
    let x = Tensor::from_f32_values(
        vec![-1., 0., 0.5, 1., 1.5, 2., 2.5, 3., 3.5, 5.],
        vec![5, 2],
    )?;
    x.set_requires_grad(true)?;
    let d = g.upload(&x)?;
    for n in [1, 2, 3, 7] {
        let y = functional::spike_count_to_binary(&x, n)?;
        exact(&y, d.spike_count_to_binary(n)?)?;
        let seed = input(&y.shape())?;
        y.backward_with_grad(&seed.data())?;
        let grad = d
            .spike_count_to_binary_vjp(n, &g.upload(&seed)?)?
            .to_cpu()?;
        for (a, b) in grad.data().iter().zip(x.grad().unwrap()) {
            assert!((a - b).abs() < 2e-6);
        }
        x.zero_grad();
        let z = functional::temporal_bin_sum(&x, n)?;
        exact(&z, d.temporal_bin_sum(n)?)?;
        let seed = input(&z.shape())?;
        z.backward_with_grad(&seed.data())?;
        assert_eq!(
            d.temporal_bin_sum_vjp(n, &g.upload(&seed)?)?
                .to_cpu()?
                .data(),
            x.grad().unwrap()
        );
        x.zero_grad();
    }
    for window in [None, Some((0.5, 1.5)), Some((0.500000001, 1.499999999))] {
        let counts = functional::multi_level_spike_count(&x, 3, window)?;
        exact(&counts, d.multi_level_spike_count(3)?)?;
        let seed = input(&x.shape())?;
        counts.backward_with_grad(&seed.data())?;
        assert_eq!(
            x.grad().unwrap(),
            d.multi_level_spike_count_vjp(3, window, &g.upload(&seed)?)?
                .to_cpu()?
                .data()
        );
        x.zero_grad();
    }
    assert!(d.temporal_bin_sum(0).is_err());
    assert!(d.spike_count_to_binary(usize::MAX).is_err());
    assert!(d.multi_level_spike_count(0).is_err());
    assert!(
        d.multi_level_spike_count_vjp(4, Some((1., 0.)), &d)
            .is_err()
    );
    assert!(d.temporal_bin_sum_vjp(2, &d).is_err());
    assert!(d.spike_count_to_binary_vjp(3, &d).is_err());
    Ok(())
}

fn compare_graph(gpu: &Gpu, g: &ForwardGraph<'_>, x: &Tensor) -> Result<()> {
    g.to_dtype(DType::F32)?;
    let y = g.forward(x)?;
    let t = input(&y.shape())?;
    let mut model = gpu.accelerate_graph(g)?;
    assert!(model.supports_training() && model.cpu_layers().is_empty());
    let mut opt = Sgd::new(g.parameters(), 0.03)?;
    let gx = gpu.upload(x)?;
    let gt = gpu.upload(&t)?;
    let close = |a: Vec<f64>, b: Vec<f64>| {
        assert_eq!(a.len(), b.len());
        for (i, j) in a.iter().zip(b) {
            assert!((i - j).abs() < 4e-5 * (1. + j.abs()), "{i} vs {j}");
        }
    };
    for _ in 0..3 {
        opt.zero_grad();
        let y = g.forward(x)?;
        close(y.data(), model.forward(&gx)?.to_cpu()?.data());
        let loss = loss::mse(&y, &t)?;
        loss.backward()?;
        opt.step()?;
        let before = gpu.transfer_stats();
        let cost = model.step(&gx, Target::Mse(&gt), 0.03)?;
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(loss.data(), cost.to_cpu()?.data());
    }
    let saved: Vec<_> = g.parameters().iter().map(Tensor::data).collect();
    model.sync_to_cpu()?;
    for (p, v) in g.parameters().iter().zip(saved) {
        close(p.data(), v);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn layout_and_spiking_graph_train_without_host_round_trips() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[7, 3, 4])?;
    let projection = Linear::new(4, 5, true, &mut Rng::new(52))?;
    let mut g = ForwardGraph::new();
    let v = g.apply(g.input(), &projection)?;
    let v = g.roll(v, &[isize::MIN, 5], &[0, -1])?;
    let v = g.flip(v, &[-1, 1])?;
    let v = g.rot90(v, 1, [0, 1])?;
    let v = g.diff(v, 2, 1)?;
    let v = g.select(v, -2, -2)?;
    let v = g.unsqueeze(v, -1)?;
    let v = g.squeeze(v, None)?;
    let v = g.repeat(v, &[2, 1, 2])?;
    let v = g.tile(v, &[2, 1])?;
    let v = g.repeat_interleave(v, 2, Some(-1))?;
    g.reshape(v, &[-1, 5])?;
    compare_graph(&gpu, &g, &x)?;

    let count = SpikeCoding::MultiLevel {
        maximum: 3,
        window: Some((-1., 2.)),
    };
    let expand = SpikeCoding::ToBinary { slots: 3 };
    let bins = SpikeCoding::BinSum { slots: 4 };
    let mut g = ForwardGraph::new();
    let v = g.apply(g.input(), &projection)?;
    let v = g.apply(v, &count)?;
    let v = g.apply(v, &expand)?;
    let v = g.apply(v, &bins)?;
    g.reshape(v, &[-1, 5])?;
    compare_graph(&gpu, &g, &x)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn diagonal_and_triangle_maps_match_rectangular_and_permuted_inputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[2, 3, 5, 4])?;
    let t = gpu.upload(&x)?;
    let double = if gpu.supports_cable_f64() {
        Some(gpu.upload_f64(&x.to_dtype(DType::F64)?)?)
    } else {
        None
    };
    for k in [isize::MIN, -3, 0, 2, isize::MAX] {
        exact(&x.tril(k)?, t.tril(k)?)?;
        exact(&x.triu(k)?, t.triu(k)?)?;
    }
    for a in 0..4 {
        for b in 0..4 {
            if a == b {
                continue;
            }
            for k in [-1, 0, 1] {
                let values = x.diagonal(k, a, b)?;
                exact(&values, t.diagonal(k, a, b)?)?;
                if let Some(d) = &double {
                    let y = d.diagonal(k, a, b)?.to_cpu()?;
                    assert_eq!(y.shape(), values.shape());
                    assert_eq!(y.data(), values.data());
                }
                exact(
                    &values.diag_embed(k, a, b)?,
                    gpu.upload(&values)?.diag_embed(k, a, b)?,
                )?;
            }
        }
    }
    assert!(t.diagonal(0, 0, -4).is_err());
    assert!(t.diagonal(4, -2, -1).is_err());
    assert!(t.diag_embed(isize::MIN, 0, 1).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cached_gathers_refresh_inputs_and_preserve_returned_snapshots() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[2, 4, 3])?;
    let mut t = gpu.upload(&x)?;
    let old = t.diagonal(1, -2, -1)?;
    let rotated = t.rot90(-1, [1, 2])?;
    let replacement = Tensor::full(&[2, 4, 3], 2., DType::F32)?;
    t.copy_(&gpu.upload(&replacement)?)?;
    for _ in 0..3 {
        exact(&replacement.diagonal(1, -2, -1)?, t.diagonal(1, -2, -1)?)?;
        exact(&replacement.cumprod(1)?, t.cumprod(1)?)?;
        exact(&replacement.repeat(&[1, 1, 2])?, t.repeat(&[1, 1, 2])?)?;
        exact(
            &replacement.repeat(&[1, 1, 1, 2])?,
            t.repeat(&[1, 1, 1, 2])?,
        )?;
    }
    exact(&x.diagonal(1, -2, -1)?, old)?;
    exact(&x.rot90(-1, [1, 2])?, rotated)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn prefix_gradients_include_multiple_zeros_and_large_log_inputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(
        vec![2., 0., 3., 4., 0., 0., 1., -1., 0.5, 1., 2., 3.],
        vec![2, 3, 2],
    )?;
    x.set_requires_grad(true)?;
    let seed = input(&x.shape())?;
    let grad = gpu.upload(&seed)?;
    for d in [-1, 0, 1] {
        let dev = gpu.upload(&x)?;
        let y = x.cumprod(d)?;
        y.backward_with_grad(&seed.data())?;
        let out = dev.cumprod(d)?;
        let dx = dev.cumprod_vjp(d, &out, &grad)?;
        exact(&y, out)?;
        assert_eq!(dx.to_cpu()?.data(), x.grad().unwrap());
        x.zero_grad();
        let logs = x.scale(512.)?;
        let z = logs.logcumsumexp(d)?;
        let t = gpu.upload(&logs)?;
        let res = t.logcumsumexp(d)?;
        let vjp = t.logcumsumexp_vjp(d, &res, &grad)?;
        z.backward_with_grad(&seed.data())?;
        for (a, b) in res.to_cpu()?.data().into_iter().zip(z.data()) {
            assert!((a - b).abs() < 2e-4);
        }
        for (a, b) in vjp.to_cpu()?.data().into_iter().zip(x.grad().unwrap()) {
            assert!((a - b / 512.).abs() < 3e-5);
        }
        x.zero_grad();
        assert!(dev.cumprod_vjp(d, &dev, &grad.flatten(0)?).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn integrated_prefix_diagonal_and_spatial_attention_training() -> Result<()> {
    use xiyiml::snn::layer::MultiDimensionalAttention;
    let gpu = Gpu::new()?;
    let x = input(&[3, 4, 5])?.scale(0.2)?;
    let layer = Linear::new(5, 4, true, &mut Rng::new(53))?;
    let mut g = ForwardGraph::new();
    let y = g.apply(g.input(), &layer)?;
    let prefix = g.cumprod(y, 1)?;
    let z = g.logcumsumexp(prefix, -1)?;
    let d = g.diagonal(z, -1, -1, 1)?;
    let m = g.diag_embed(d, 1, 0, 2)?;
    let m = g.triu(m, 0)?;
    let m = g.tril(m, 1)?;
    let lo = g.min_first(m, 2, true)?;
    let hi = g.max_first(m, 2, true)?;
    let extrema = g.add(lo, hi)?;
    let out = g.add(extrema, m)?;
    g.flatten_range(out, 1, -1)?;
    compare_graph(&gpu, &g, &x)?;
    let mut rng = Rng::new(76);
    let attention = MultiDimensionalAttention::new(3, 4, 1, 2, 3, &mut rng)?;
    let projection = Linear::new(4, 4, true, &mut rng)?;
    let x = input(&[2, 3, 4, 3, 4])?;
    let mut graph = ForwardGraph::new();
    let v = graph.apply(graph.input(), &projection)?;
    let v = graph.apply(v, &attention)?;
    graph.flatten_range(v, 1, -1)?;
    compare_graph(&gpu, &graph, &x)?;
    let mut scalars = ForwardGraph::new();
    let v = scalars.apply(scalars.input(), &projection)?;
    let v = scalars.flatten_range(v, 0, -1)?;
    let v = scalars.mean_dim(v, 0, false)?;
    let v = scalars.max_first(v, -1, true)?;
    let v = scalars.min_first(v, 0, false)?;
    scalars.reshape(v, &[1, 1])?;
    compare_graph(&gpu, &scalars, &x)?;
    let strict = gpu.accelerate(&attention)?;
    assert!(strict.cpu_layers().is_empty() && strict.supports_training());
    assert!(strict.predict(&x.flatten_range(3, 4)?).is_err());
    Ok(())
}
