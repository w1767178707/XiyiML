use xiyiml::{
    DType, Result, Tensor,
    nn::{
        self, ForwardGraph, GridPaddingMode::*, GridSampleMode::*, MaxUnpoolNd, Module, PoolConfig,
    },
};
use xiyiml_gpu::{Device, Gpu, GpuTensor, ModelGradients, vision_ops::GpuMaxUnpool};

fn data(s: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..s.iter().product())
            .map(|i| (((i * 37 + 11) % 89) as f32 - 41.3) / 19.0)
            .collect(),
        s.to_vec(),
    )
}

fn close(x: &GpuTensor, y: &[f64]) -> Result<()> {
    assert_eq!(x.numel(), y.len());
    for (i, (&a, &b)) in x.to_cpu()?.data().iter().zip(y).enumerate() {
        assert!(
            (a - b).abs() <= 4e-5 * (1. + b.abs()),
            "element {i}: {a} vs {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn grid_sampling_values_and_both_derivatives() -> Result<()> {
    let gpu = Gpu::new()?;
    for (shape, gs) in [
        (&[2, 3, 4, 5][..], &[2, 2, 6, 2][..]),
        (&[2, 2, 1, 4, 3], &[2, 3, 1, 4, 3]),
    ] {
        for mode in [Nearest, Bilinear, Bicubic] {
            if shape.len() == 5 && mode == Bicubic {
                continue;
            }
            for pad in [Zeros, Border, Reflection] {
                for align in [true, false] {
                    let x = data(shape)?;
                    let grid = data(gs)?;
                    x.set_requires_grad(true)?;
                    grid.set_requires_grad(true)?;
                    let y = nn::grid_sample(&x, &grid, mode, pad, align)?;
                    let dy = data(&y.shape())?;
                    y.backward_with_grad(&dy.data())?;
                    let gx = gpu.upload(&x)?;
                    let gg = gpu.upload(&grid)?;
                    let gy = gx.grid_sample(&gg, mode, pad, align)?;
                    let (dx, dg) = gx.grid_sample_vjp(&gg, mode, pad, align, &gpu.upload(&dy)?)?;
                    assert_eq!(gy.shape(), y.shape());
                    close(&gy, &y.data())?;
                    close(&dx, &x.grad().unwrap())?;
                    close(&dg, &grid.grad().unwrap())?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spatial_transform_graph() -> Result<()> {
    let gpu = Gpu::new()?;
    for size in [&[2, 3, 7, 24][..], &[2, 3, 1, 4, 5]] {
        let d = size.len() - 2;
        let graph = ForwardGraph::build_multi(2, |g, x| {
            let grid = g.affine_grid(x[1], size, false)?;
            Ok(vec![
                g.grid_sample(x[0], grid, Bilinear, Reflection, false)?,
            ])
        })?;
        let x = data(size)?;
        let theta = data(&[size[0], d, d + 1])?;
        x.set_requires_grad(true)?;
        theta.set_requires_grad(true)?;
        let y = graph.forward_multi(&[&x, &theta])?;
        let dy = data(size)?;
        y[0].backward_with_grad(&dy.data())?;
        let gx = gpu.upload(&x)?;
        let gt = gpu.upload(&theta)?;
        let model = gpu.accelerate_graph(&graph)?;
        let result = model.vjp(&[&gx, &gt], &[&gpu.upload(&dy)?])?;
        close(&result.outputs[0], &y[0].data())?;
        close(result.inputs[0].as_ref().unwrap(), &x.grad().unwrap())?;
        close(result.inputs[1].as_ref().unwrap(), &theta.grad().unwrap())?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn unpool_indices_shapes_and_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    for d in 1..=3 {
        let layer = MaxUnpoolNd::new(PoolConfig::new(vec![2; d]))?;
        let mut shape = vec![2; d + 2];
        for _ in 0..2 {
            let x = data(&shape)?;
            let indices: Vec<_> = (0..x.numel())
                .map(|i| (i % 2usize.pow(d as u32)) * 2 + 1)
                .collect();
            let plan = layer.plan(&shape, &indices, None)?;
            let op = GpuMaxUnpool::new(&gpu, &plan)?;
            x.set_requires_grad(true)?;
            let y = plan.forward(&x)?;
            let dy = data(&y.shape())?;
            y.backward_with_grad(&dy.data())?;
            let gx = gpu.upload(&x)?;
            let grad = gpu.upload(&dy)?;
            close(&gx.max_unpool_nd(&layer, &indices, None)?, &y.data())?;
            close(&op.backward(&grad)?, &x.grad().unwrap())?;
            let result = gpu.accelerate(&plan)?.vjp(&[&gx], &[&grad])?;
            close(&result.outputs[0], &y.data())?;
            close(result.inputs[0].as_ref().unwrap(), &x.grad().unwrap())?;
            assert!(layer.plan(&shape, &vec![0; x.numel()], None).is_err());
            assert!(
                layer
                    .plan(&shape, &vec![usize::MAX; x.numel()], None)
                    .is_err()
            );
            assert!(layer.plan(&shape, &indices, Some(&vec![1; d])).is_err());
            shape.pop();
        }
    }
    Ok(())
}

fn compare_module(gpu: &Gpu, layer: &(impl Module + 'static), shape: &[usize]) -> Result<()> {
    let x = data(shape)?;
    x.set_requires_grad(true)?;
    let y = layer.forward(&x)?;
    let dy = data(&y.shape())?;
    y.backward_with_grad(&dy.data())?;
    let input = gpu.upload(&x)?;
    let seed = gpu.upload(&dy)?;
    let grads = gpu.accelerate(layer)?.vjp(&[&input], &[&seed])?;
    close(&grads.outputs[0], &y.data())?;
    close(grads.inputs[0].as_ref().unwrap(), &x.grad().unwrap())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn interpolation_options_and_preserved_pool_axes() -> Result<()> {
    use nn::{InterpolationMode::*, InterpolationOptions};
    let gpu = Gpu::new()?;
    for size in [[4, 5], [4, 11], [14, 3]] {
        let options = InterpolationOptions::sized(InterArea, size);
        compare_module(&gpu, &options, &[1, 2, 7, 9])?;
    }
    for mode in [Bilinear, Bicubic, InterArea, Lanczos] {
        for scale in [[1.6, 0.8], [1.65, 0.86]] {
            let mut options = InterpolationOptions::scaled(mode, scale);
            options.antialias = matches!(mode, Lanczos);
            compare_module(&gpu, &options, &[1, 2, 7, 9])?;
        }
    }
    let op = nn::AdaptivePoolAxes::new([None, Some(2)], true)?;
    compare_module(&gpu, &op, &[2, 5, 3])?;
    compare_module(&gpu, &op, &[2, 3, 6, 5])?;
    let x = gpu.upload(&data(&[1, 2, 5, 4])?)?;
    let mut invalid = InterpolationOptions::scaled(Nearest, [1.2]);
    invalid.align_corners = Some(false);
    assert!(x.interpolate_with_options(&invalid).is_err());
    invalid.align_corners = None;
    invalid.scale_factor = Some(vec![-1.]);
    assert!(x.interpolate_with_options(&invalid).is_err());
    Ok(())
}

fn csv<T: std::str::FromStr>(s: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    s.split(',').map(|v| v.parse().unwrap()).collect()
}

fn cuda_case(gpu: &Gpu, row: &[&str], dtype: DType) -> Result<Vec<Tensor>> {
    fn unary<M: Module + 'static>(
        gpu: &Gpu,
        m: M,
        x: &Tensor,
        dy: &Tensor,
    ) -> Result<ModelGradients> {
        let dev = Device::Gpu(gpu);
        let runner = if x.dtype() == DType::F64 {
            dev.bind_f64(&m)?
        } else {
            dev.bind(&m)?
        };
        runner.vjp(&[x], &[dy])
    }
    use nn::{InterpolationMode as I, InterpolationOptions};
    let args: Vec<_> = row[1].split(',').collect();
    let s = csv::<usize>(row[2]);
    let out = csv::<usize>(row[5]);
    let upload =
        |data: &str, shape: &[usize]| Tensor::new_with_dtype(csv(data), shape.to_vec(), dtype);
    let x = upload(row[3], &s)?;
    let dy = upload(row[6], &out)?;
    let dev = Device::Gpu(gpu);
    let graph_case = |graph: &ForwardGraph<'_>, inputs: &[&Tensor]| -> Result<ModelGradients> {
        let runner = if dtype == DType::F64 {
            dev.bind_graph_f64(graph)?
        } else {
            dev.bind_graph(graph)?
        };
        runner.vjp(inputs, &[&dy])
    };
    let grads = match row[0] {
        "grid" => {
            let mode = match args[0] {
                "nearest" => Nearest,
                "bilinear" => Bilinear,
                "bicubic" => Bicubic,
                _ => unreachable!(),
            };
            let pad = match args[1] {
                "zeros" => Zeros,
                "border" => Border,
                "reflection" => Reflection,
                _ => unreachable!(),
            };
            let mut gs = vec![out[0]];
            gs.extend_from_slice(&out[2..]);
            gs.push(out.len() - 2);
            let g = upload(row[4], &gs)?;
            let align = args[2] == "1";
            let graph = ForwardGraph::build_multi(2, |b, x| {
                Ok(vec![b.grid_sample(x[0], x[1], mode, pad, align)?])
            })?;
            graph_case(&graph, &[&x, &g])?
        }
        "affine" => {
            let values = csv::<usize>(row[1]);
            let (align, shape) = (values[0] == 1, &values[1..]);
            let graph = ForwardGraph::build(|g, x| g.affine_grid(x, shape, align))?;
            graph_case(&graph, &[&x])?
        }
        "unpool" => {
            let op = MaxUnpoolNd::new(PoolConfig::new(vec![2; s.len() - 2]))?;
            unary(gpu, op.plan(&s, &csv(row[4]), Some(&out))?, &x, &dy)?
        }
        "adaptive" => {
            let maximum = args[0] == "1";
            match s.len() {
                3 => unary(gpu, nn::AdaptivePoolAxes::new([Some(3)], maximum)?, &x, &dy)?,
                4 => unary(
                    gpu,
                    nn::AdaptivePoolAxes::new([Some(3), None], maximum)?,
                    &x,
                    &dy,
                )?,
                5 => unary(
                    gpu,
                    nn::AdaptivePoolAxes::new([Some(3), None, None], maximum)?,
                    &x,
                    &dy,
                )?,
                _ => unreachable!(),
            }
        }
        "resize-size" => {
            let mode = if args[0] == "nearest" {
                nn::InterpolationMode::Nearest
            } else {
                nn::InterpolationMode::NearestExact
            };
            unary(gpu, InterpolationOptions::sized(mode, &out[2..]), &x, &dy)?
        }
        "resize" => {
            let mode = match args[0] {
                "nearest" => I::Nearest,
                "nearest-exact" => I::NearestExact,
                "area" => I::Area,
                "linear" => I::Linear,
                "bilinear" => I::Bilinear,
                "bicubic" => I::Bicubic,
                "trilinear" => I::Trilinear,
                _ => unreachable!(),
            };
            let scales: Vec<f64> = args[4..].iter().map(|v| v.parse().unwrap()).collect();
            let mut opt = InterpolationOptions::scaled(mode, scales);
            opt.recompute_scale_factor = args[1] == "1";
            opt.antialias = args[2] == "1";
            opt.align_corners = (args[3] != "-1").then_some(args[3] == "1");
            unary(gpu, opt, &x, &dy)?
        }
        _ => unreachable!(),
    };
    let mut result = grads.outputs;
    result.extend(grads.inputs.into_iter().map(Option::unwrap));
    assert_eq!(result[0].shape(), out);
    assert_eq!(result[1].shape(), s);
    Ok(result)
}

#[test]
#[ignore = "run with python tools/check_torch_gpu_vision.py"]
fn torch_cuda_reference() -> Result<()> {
    let (path, dtype, tol) = if let Some(path) = std::env::var_os("XIYIML_CUDA_VISION64") {
        (path, DType::F64, 3e-10)
    } else if let Some(path) = std::env::var_os("XIYIML_CUDA_VISION") {
        (path, DType::F32, 4e-5)
    } else {
        eprintln!("No CUDA fixtures supplied. Run python tools/check_torch_gpu_vision.py");
        return Ok(());
    };
    let fixtures = std::fs::read_to_string(path).unwrap();
    let gpu = Gpu::new()?;
    let mut failed = 0;
    let mut peak = 0f64;
    let mut total = 0usize;
    for (n, line) in fixtures.lines().enumerate() {
        let row: Vec<_> = line.split('\t').collect();
        let values = cuda_case(&gpu, &row, dtype)?;
        for (slot, t) in values.iter().enumerate() {
            assert_eq!(t.dtype(), dtype);
            let actual = t.data();
            let expected = csv::<f64>(row[slot + 7]);
            assert_eq!(actual.len(), expected.len());
            total += actual.len();
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                let error = (a - b).abs();
                peak = peak.max(error);
                if !error.is_finite() || error > tol * (1. + b.abs()) {
                    eprintln!(
                        "CUDA case {} {} {} shape {} output {slot} element {i}: {a} vs {b}",
                        n + 1,
                        row[0],
                        row[1],
                        row[2]
                    );
                    failed += 1;
                    break;
                }
            }
        }
    }
    println!(
        "CUDA vision {dtype:?}: {} cases, {total} scalar comparisons, max absolute error {peak:e}",
        fixtures.lines().count()
    );
    assert!(total > 0 && failed == 0, "{failed} mismatched outputs");
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn pooling_maps_stay_on_device_and_replay_without_stale_indices() -> Result<()> {
    let gpu = Gpu::new()?;
    for d in 1..=3 {
        let mut shape = vec![2, 2];
        shape.extend(vec![5; d]);
        let x = data(&shape)?;
        let gx = gpu.upload(&x)?;
        let cfg = PoolConfig::new(vec![2; d]);
        let layer = nn::PoolNd::max(cfg.clone())?;
        let (expected, indices) = layer.forward_with_indices(&x)?;
        let y = MaxUnpoolNd::new(cfg)?.forward(&expected, &indices, Some(&shape))?;
        let (values, map) = gpu.max_pool_nd_with_indices(&gx, &layer)?;
        close(&values, &expected.data())?;
        close(&map.forward(&values)?, &y.data())?;
        close(&map.backward(&gx)?, &expected.data())?;
    }

    // Consecutive overlapping windows first share a winner, then do not.
    let shape = vec![1, 1, 3];
    let a = Tensor::from_f32_values(vec![0., 5., 2.], shape.clone())?;
    let b = Tensor::from_f32_values(vec![5., 0., 4.], shape)?;
    let mut cfg = PoolConfig::new([2]);
    cfg.stride = vec![1];
    let pool = nn::PoolNd::max(cfg)?;
    let adaptive = nn::AdaptivePoolNd::new([2], true)?;
    let mut program = gpu.bind_compute_host(&[&a], |slots| {
        let (pooled, map) = gpu.max_pool_nd_with_indices(&slots[0], &pool)?;
        let (adaptive_values, adaptive_map) =
            gpu.adaptive_max_pool_nd_with_indices(&slots[0], &adaptive)?;
        Ok(vec![
            map.forward(&pooled)?,
            map.backward(&slots[0])?,
            adaptive_map.forward(&adaptive_values)?,
        ])
    })?;
    program.replay()?;
    close(&program.snapshot(0)?, &[0., 5., 0.])?;
    close(&program.snapshot(1)?, &[0., 5.])?;
    close(&program.snapshot(2)?, &[0., 5., 0.])?;
    program.write_input(0, &b)?;
    program.replay()?;
    close(&program.snapshot(0)?, &[5., 0., 4.])?;
    close(&program.snapshot(1)?, &[5., 4.])?;
    close(&program.snapshot(2)?, &[5., 0., 4.])?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn nonfinite_grid_coordinates_match_cuda_native_padding() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&Tensor::from_f32_values(
        vec![1., 2., 3., 4.],
        vec![1, 1, 2, 2],
    )?)?;
    let grad = gpu.upload(&Tensor::from_f32_values(vec![1.], vec![1, 1, 1, 1])?)?;
    for raw in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let grid = gpu.upload(&Tensor::from_f32_values(vec![raw, 0.2], vec![1, 1, 1, 2])?)?;
        for pad in [Zeros, Border, Reflection] {
            let right = pad == Border && raw == f32::INFINITY;
            for mode in [Bilinear, Nearest, Bicubic] {
                let y = x.grid_sample(&grid, mode, pad, false)?;
                let (dx, dg) = x.grid_sample_vjp(&grid, mode, pad, false, &grad)?;
                if mode == Bicubic {
                    assert!(y.to_cpu()?.data()[0].is_nan());
                    assert!(dg.to_cpu()?.data().iter().all(|a| a.is_nan()));
                    for (i, a) in dx.to_cpu()?.data().iter().enumerate() {
                        if pad != Zeros && i % 2 == usize::from(right) {
                            assert!(a.is_nan());
                        } else {
                            assert_eq!(*a, 0.);
                        }
                    }
                } else {
                    let value = if pad == Zeros {
                        0.
                    } else if mode == Nearest {
                        3.
                    } else {
                        2.4
                    };
                    close(&y, &[value + if right { 1. } else { 0. }])?;
                    if pad == Border && raw.is_infinite() {
                        let mut weights = [0.; 4];
                        let j = usize::from(right);
                        weights[j] = if mode == Nearest { 0. } else { 0.3 };
                        weights[j + 2] = 1. - weights[j];
                        close(&dx, &weights)?;
                        close(&dg, &[0., if mode == Nearest { 0. } else { 2. }])?;
                    } else {
                        close(&dx, &[0.; 4])?;
                        close(&dg, &[0.; 2])?;
                    }
                }
            }
        }
    }
    Ok(())
}
