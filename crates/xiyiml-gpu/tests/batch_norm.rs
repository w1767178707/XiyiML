use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, Target, TransferStats};

fn data(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 43 + 7) % 123) as f32 / 31. - 2.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    if a.dtype() == DType::I64 {
        assert_eq!(a.data_i64().unwrap(), b.data_i64().unwrap());
        return;
    }
    for (x, y) in a.data().into_iter().zip(b.data()) {
        assert!((x - y).abs() <= 4e-5 * (1. + y.abs()), "{x} vs {y}");
    }
}

fn check(gpu: &Gpu, layer: impl Module + 'static, shape: &[usize]) -> Result<()> {
    layer.to_dtype(DType::F32)?;
    let fast = layer.accelerate(gpu)?;
    let x = data(shape)?;
    for batch in [&x, &Tensor::full(shape, 0.25, DType::F32)?, &x] {
        close(&fast.predict(batch)?, &layer.forward(batch)?);
    }
    let states = layer.named_buffers();
    let expected = states.iter().map(|(_, v)| v.copy()).collect::<Vec<_>>();
    fast.sync_to_cpu()?;
    for ((_, v), w) in states.iter().zip(&expected) {
        close(v, w);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn ranks_stats_and_mode() -> Result<()> {
    let gpu = Gpu::new()?;
    for affine in [false, true] {
        check(
            &gpu,
            nn::BatchNorm1d::new(5, 1e-5, 0.2)?.affine(affine),
            &[7, 5],
        )?;
        check(
            &gpu,
            nn::BatchNorm1d::new(5, 1e-5, 0.2)?.affine(affine),
            &[7, 5, 37],
        )?;
        check(
            &gpu,
            nn::BatchNorm2d::with_momentum(5, 1e-5, None)?.affine(affine),
            &[2, 5, 7, 11],
        )?;
        check(
            &gpu,
            nn::BatchNorm3d::new(5, 1e-5, 0.05)?.affine(affine),
            &[3, 5, 7, 4, 2],
        )?;
        for track in [false, true] {
            let mut norm = nn::BatchNorm1d::new(5, 1e-5, 0.1)?
                .affine(affine)
                .track_running_stats(track);
            norm.eval();
            check(&gpu, norm, if track { &[1, 5] } else { &[4, 5] })?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn training_graph_and_failed_step() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(74);
    for train in [true, false] {
        let mut norm = nn::BatchNorm2d::with_momentum(4, 1e-4, None)?;
        norm.set_training(train);
        norm.weight.assign(&[1.1, 0.3, -0.6, 0.])?;
        norm.bias.assign(&[-0.3, -0.6, 0., 0.4])?;
        norm.running_mean.assign(&[0.6, 0., -0.3, 0.5])?;
        norm.running_var.assign(&[0.2, 1.1, 1.5, 0.8])?;
        let proj = nn::Linear::new(3, 3, true, &mut rng)?;
        let head = nn::Linear::new(24, 3, true, &mut rng)?;
        let mut graph = nn::ForwardGraph::new();
        let x = graph.apply(graph.input(), &proj)?;
        let h = graph.apply(x, &norm)?;
        let y = graph.reshape(h, &[-1, 24])?;
        graph.apply(y, &head)?;
        graph.to_dtype(DType::F32)?;
        let mut fast = gpu.accelerate_graph(&graph)?;
        let mut opt = Sgd::new(graph.parameters(), 0.01)?;
        let labels = [2, 0, 1, 0];
        let x = data(&[4, 4, 2, 3])?;
        let gx = gpu.upload(&x)?;
        let target = gpu.class_labels(&labels)?;
        assert!(fast.step(&gx, Target::Classes(&[3; 4]), 0.01).is_err());
        for i in 0..4 {
            let z = x.add_scalar(0.2 * i as f64)?;
            opt.zero_grad();
            let expected = loss::cross_entropy(&graph.forward(&z)?, &labels)?;
            expected.backward()?;
            opt.step()?;
            let gz = gpu.upload(&z)?;
            let before = gpu.transfer_stats();
            let actual = fast.step(&gz, Target::Resident(&target), 0.01)?;
            assert_eq!(
                gpu.transfer_stats().since(before),
                TransferStats {
                    submissions: 1,
                    ..Default::default()
                }
            );
            close(&actual.to_cpu()?, &expected);
        }
        let params = graph
            .parameters()
            .into_iter()
            .chain(norm.named_buffers().into_iter().map(|(_, v)| v))
            .collect::<Vec<_>>();
        let copies = params.iter().map(Tensor::copy).collect::<Vec<_>>();
        fast.sync_to_cpu()?;
        for (v, w) in params.iter().zip(&copies) {
            close(v, w);
        }
        assert_eq!(
            norm.num_batches_tracked.data_i64()?,
            [if train { 4 } else { 0 }]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn reused_counter_carries_and_validates() -> Result<()> {
    let gpu = Gpu::new()?;
    let norm = nn::BatchNorm1d::new(3, 1e-4, 0.4)?.affine(false);
    let mut graph = nn::ForwardGraph::new();
    let a = graph.apply(graph.input(), &norm)?;
    graph.apply(a, &norm)?;
    graph.to_dtype(DType::F32)?;
    let start = (1i64 << 56) - 1;
    norm.num_batches_tracked
        .assign_tensor(&Tensor::from_i64(vec![start], vec![])?)?;
    let fast = gpu.accelerate_graph(&graph)?;
    for bad in [&[1, 3][..], &[5, 2], &[4, 3, 2, 1]] {
        assert!(fast.predict(&data(bad)?).is_err());
    }
    let x = data(&[7, 3, 5])?;
    close(&fast.predict(&x)?, &graph.forward(&x)?);
    let m = norm.running_mean.copy();
    let v = norm.running_var.copy();
    fast.sync_to_cpu()?;
    close(&m, &norm.running_mean);
    close(&v, &norm.running_var);
    assert_eq!(norm.num_batches_tracked.data_i64()?, [start + 2]);
    for n in [-1, i64::MAX] {
        norm.num_batches_tracked
            .assign_tensor(&Tensor::from_i64(vec![n], vec![])?)?;
        assert!(gpu.accelerate_graph(&graph).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires two Vulkan contexts"]
fn sync_batch_norm_reduces_across_unequal_ranks() -> Result<()> {
    use std::{net::TcpListener, time::Duration};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let timeout = Duration::from_secs(60);
    let run = move |rank: usize, group: nn::CpuProcessGroup| -> Result<()> {
        let gpu = Gpu::new()?;
        let mut reference = nn::SyncBatchNorm::new(2, 1e-5, None, group.clone())?;
        let mut model = nn::SyncBatchNorm::new(2, 1e-5, None, group)?;
        for m in [&model, &reference] {
            m.to_dtype(DType::F32)?;
            m.local_norm().weight.assign(&[1.5, -0.5])?;
            m.local_norm().bias.assign(&[2., -1.])?;
        }
        assert!(model.accelerate(&gpu).is_err());
        let shape = [1 + rank, 2, 3];
        let x = data(&shape)?.add_scalar(rank as f64)?;
        let dy = data(&shape)?;
        let input = gpu.upload(&x)?;
        x.set_requires_grad(true)?;
        let cpu = reference.forward(&x)?;
        let batch = input.sync_batch_norm(&model)?;
        close(&cpu, &batch.output().to_cpu()?);
        cpu.backward_with_grad(&dy.data())?;
        let grads = batch.vjp(&gpu.upload(&dy)?)?;
        let compare = |t: &Tensor, d: &xiyiml_gpu::GpuTensor| -> Result<()> {
            let expected = Tensor::new_with_dtype(t.grad().unwrap(), t.shape(), DType::F32)?;
            close(&expected, &d.to_cpu()?);
            Ok(())
        };
        compare(&x, &grads.input)?;
        let (dw, db) = grads.affine.unwrap();
        compare(&reference.local_norm().weight, &dw)?;
        compare(&reference.local_norm().bias, &db)?;
        for ((_, a), (_, b)) in reference.named_buffers().iter().zip(model.named_buffers()) {
            close(a, &b);
        }
        model.eval();
        reference.eval();
        close(
            &reference.forward(&x)?,
            &input.sync_batch_norm(&model)?.output().to_cpu()?,
        );
        Ok(())
    };
    let worker =
        std::thread::spawn(move || run(1, nn::CpuProcessGroup::connect(addr, 1, 2, timeout)?));
    run(0, nn::CpuProcessGroup::from_listener(listener, 2, timeout)?)?;
    worker.join().unwrap()
}
