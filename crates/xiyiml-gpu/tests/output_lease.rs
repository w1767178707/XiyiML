use xiyiml::{
    DType, Result, Tensor,
    nn::{self, InterpolationMode, Module},
};
use xiyiml_gpu::Gpu;

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn synchronized_replays_restart_bursts_and_keep_distinct_completion_points() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(xiyiml_gpu::InplaceMode::Shared);
    let mut x = gpu.upload(&Tensor::full(&[4], -512., DType::F32)?)?;
    let mut plan = gpu.bind_replay(|| x.leaky_relu_(0.5))?;
    let start = gpu.transfer_stats();
    for n in 1..=5 {
        plan.run()?;
        assert_eq!(gpu.transfer_stats().since(start).submissions, n);
        gpu.synchronize()?;
    }
    // After the last synchronization the first two calls are eager again.
    // The third stays pending until the first fence flushes it.
    for expected in [6, 7, 7] {
        plan.run()?;
        assert_eq!(gpu.transfer_stats().since(start).submissions, expected);
    }
    let first = gpu.fence();
    let (_, second) = plan.run_fenced()?;
    first.wait()?;
    assert!(first.is_ready()?);
    second.wait()?;
    assert!(second.is_ready()?);
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (stats.submissions, stats.waits, stats.downloaded_bytes),
        (9, 7, 0)
    );
    assert_eq!(x.to_cpu()?.data(), [-1.; 4]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn pending_steps_and_prepared_replay_apply_each_shared_write_once() -> Result<()> {
    let gpu = Gpu::new()?
        .with_submission_batch_size(16)?
        .with_inplace_mode(xiyiml_gpu::InplaceMode::Shared);
    let mut x = gpu.upload(&Tensor::full(&[4], -262144., DType::F32)?)?;
    let mut plan = gpu.bind_replay(|| {
        x.leaky_relu_(0.5)?;
        x.leaky_relu_(0.25)
    })?;
    let start = gpu.transfer_stats();
    plan.run()?;
    assert_eq!(gpu.transfer_stats().since(start).submissions, 0);
    plan.run_and_wait()?;
    plan.run()?;
    plan.run_fenced()?.1.wait()?;
    plan.run_steps_and_wait(2)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (stats.submissions, stats.waits, stats.downloaded_bytes),
        (3, 3, 0)
    );
    assert!(gpu.try_synchronize()?);
    assert_eq!(x.to_cpu()?.data(), [-1.; 4]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn synchronous_batch_preserves_pending_work_on_error_and_waits_once() -> Result<()> {
    let gpu = Gpu::new()?
        .with_submission_batch_size(16)?
        .with_inplace_mode(xiyiml_gpu::InplaceMode::Shared);
    let mut x = gpu.upload(&Tensor::full(&[4], -16., DType::F32)?)?;
    let mut plan = gpu.bind_replay(|| x.leaky_relu_(0.5))?;
    let start = gpu.transfer_stats();
    plan.run()?;
    assert!(
        gpu.batch_and_wait(|| {
            plan.run()?;
            gpu.batch_and_wait(|| Ok(()))
        })
        .is_err()
    );
    let stats = gpu.transfer_stats().since(start);
    assert_eq!((stats.submissions, stats.waits), (0, 0));
    let result = gpu.batch_and_wait(|| {
        plan.run()?;
        x.scale(2.)
    })?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (stats.submissions, stats.waits, stats.downloaded_bytes),
        (1, 1, 0)
    );
    assert!(gpu.try_synchronize()?);
    assert_eq!(result.to_cpu()?.data(), [-8.; 4]);
    assert_eq!(x.to_cpu()?.data(), [-4.; 4]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn synchronized_cached_ops_observe_writes_and_do_not_overwrite_leased_results() -> Result<()> {
    for immediate in [false, true] {
        let gpu = Gpu::new()?;
        let gpu = if immediate {
            gpu.with_submission_batch_size(1)?
        } else {
            gpu
        };
        macro_rules! check {
            ($upload:ident, $dtype:expr) => {{
                let a = gpu.$upload(&Tensor::full(&[3, 4], 2., $dtype)?)?;
                let b = gpu.$upload(&Tensor::full(&[3, 4], -7., $dtype)?)?;
                let mut x = gpu.$upload(&Tensor::full(&[3, 4], 2., $dtype)?)?;
                let mut saved = None;
                for i in 0..10 {
                    if i == 3 || i == 6 {
                        x.copy_(if i == 3 { &b } else { &a })?;
                        gpu.synchronize()?;
                    }
                    let start = gpu.transfer_stats();
                    let out = x.scale(3.)?;
                    gpu.synchronize()?;
                    let stats = gpu.transfer_stats().since(start);
                    assert_eq!(
                        (stats.submissions, stats.waits, stats.downloaded_bytes),
                        (1, 1, 0)
                    );
                    assert_eq!(
                        out.to_cpu()?.data(),
                        vec![if (3..6).contains(&i) { -21. } else { 6. }; 12]
                    );
                    if i == 5 {
                        saved = Some(out);
                    }
                }
                gpu.clear_operation_cache();
                assert_eq!(saved.unwrap().to_cpu()?.data(), [-21.; 12]);
            }};
        }
        check!(upload, DType::F32);
        if gpu.supports_cable_f64() {
            check!(upload_f64, DType::F64);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn concurrent_fences_keep_each_submission_and_shared_write() -> Result<()> {
    for immediate in [false, true] {
        let gpu = Gpu::new()?.with_inplace_mode(xiyiml_gpu::InplaceMode::Shared);
        let gpu = if immediate {
            gpu.with_submission_batch_size(1)?
        } else {
            gpu
        };
        let before = gpu.transfer_stats();
        let outputs = std::thread::scope(|scope| {
            let workers = (1..=3)
                .map(|n| {
                    let gpu = &gpu;
                    scope.spawn(move || -> Result<_> {
                        let mut x = gpu.upload(&Tensor::full(&[n], -4096., DType::F32)?)?;
                        let mut plan = gpu.bind_replay(|| x.leaky_relu_(0.5))?;
                        for _ in 0..4 {
                            let (_, first) = plan.run_fenced()?;
                            let (_, second) = plan.run_fenced()?;
                            let _ = first.is_ready()?;
                            first.wait()?;
                            assert!(first.is_ready()?);
                            second.wait()?;
                            plan.run_and_wait()?;
                        }
                        Ok(x)
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .map(|w| w.join().unwrap())
                .collect::<Result<Vec<_>>>()
        })?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (stats.submissions, stats.waits, stats.downloaded_bytes),
            (36, 36, 0)
        );
        assert!(gpu.try_synchronize()?);
        for (i, output) in outputs.iter().enumerate() {
            assert_eq!(output.to_cpu()?.data(), vec![-1.; i + 1]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_single_output_preserves_snapshots_and_input_views() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut x = gpu.upload(&Tensor::from_f32_values(
        (0..24).map(|v| v as f32).collect(),
        vec![2, 4, 3],
    )?)?;
    let mut y = gpu.upload(&Tensor::from_f32_values(vec![-1.; 24], vec![2, 4, 3])?)?;
    let graph = nn::ForwardGraph::build(|g, x| g.diagonal(x, 0, -2, -1))?;
    let runner = xiyiml_gpu::Device::Gpu(&gpu).bind_graph(&graph)?;
    let old = runner.forward_resident(&[&x])?.remove(0);
    let mut replay = gpu.bind_compute(|| runner.forward_resident(&[&y]))?;
    let before = gpu.transfer_stats();
    for input in [&x, &x, &y, &x, &y] {
        drop(runner.forward_resident(&[input])?);
    }
    let delta = gpu.transfer_stats().since(before);
    assert_eq!(
        (delta.waits, delta.uploaded_bytes, delta.downloaded_bytes),
        (0, 0, 0)
    );
    replay.replay()?;
    assert_eq!(replay.snapshot(0)?.to_cpu()?.data(), vec![-1.; 6]);
    assert_eq!(old.to_cpu()?.data(), vec![0., 4., 8., 12., 16., 20.]);

    let view = nn::ForwardGraph::build(|g, x| g.reshape(x, &[2, 12]))?;
    let model = gpu.accelerate_graph(&view)?;
    drop(model.forward_multi(&[&x])?);
    let changed = model.forward_multi(&[&y])?.remove(0);
    y.copy_(&x)?;
    assert_eq!(changed.to_cpu()?.data(), x.to_cpu()?.data());
    x.copy_(&gpu.upload(&Tensor::from_f32_values(vec![5.; 24], vec![2, 4, 3])?)?)?;
    assert_eq!(
        runner.forward_resident(&[&x])?[0].to_cpu()?.data(),
        vec![5.; 6]
    );
    assert_eq!(old.to_cpu()?.data(), vec![0., 4., 8., 12., 16., 20.]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn views_captures_and_replaced_batches_keep_their_own_results() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = nn::Upsample {
        output_size: vec![5, 6],
        mode: InterpolationMode::Nearest,
        align_corners: false,
    };
    let mut net = gpu.accelerate(&layer)?;
    let input =
        |k: f32| Tensor::from_f32_values((0..8).map(|i| k + i as f32).collect(), vec![1, 1, 2, 4]);
    let a = input(3.)?;
    let b = input(-9.)?;
    let expected_a = layer.forward(&a)?.data();
    let expected_b = layer.forward(&b)?.data();
    let x = gpu.upload(&a)?;
    let y = gpu.upload(&b)?;
    let old = net.forward(&x)?.reshape(&[30])?;
    let latest = net.forward(&y)?;
    assert_eq!(net.predict(&a)?.data(), expected_a);
    assert_eq!(old.to_cpu()?.data(), expected_a);
    assert_eq!(latest.to_cpu()?.data(), expected_b);

    let mut captured = gpu.bind_compute(|| Ok(vec![net.forward(&x)?]))?;
    let temp = net.forward(&y)?;
    let mut dependent = gpu.bind_compute(|| Ok(vec![temp.scale(2.)?]))?;
    drop(temp);
    let before = gpu.transfer_stats();
    for _ in 0..4 {
        drop(net.forward(&y)?);
        drop(net.forward(&x)?);
    }
    let delta = gpu.transfer_stats().since(before);
    assert_eq!(
        (
            delta.submissions,
            delta.waits,
            delta.downloaded_bytes,
            delta.uploaded_bytes
        ),
        (8, 0, 0, 0)
    );
    net.clear_cache();
    dependent.replay()?;
    captured.replay()?;
    assert_eq!(
        dependent.snapshot(0)?.to_cpu()?.data(),
        expected_b.iter().map(|v| v * 2.).collect::<Vec<_>>()
    );
    assert_eq!(captured.snapshot(0)?.to_cpu()?.data(), expected_a);
    assert_eq!(latest.to_cpu()?.data(), expected_b);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn standalone_bindings_revalidate_layout_options_and_liveness() -> Result<()> {
    let gpu = Gpu::new()?;
    let a = gpu.upload(&Tensor::from_f32_values(
        vec![1., 2., 3., 4., 5., 6.],
        vec![2, 3],
    )?)?;
    let b = gpu.upload(&Tensor::from_f32_values(
        vec![2., 0., 0., 1., 1., 2.],
        vec![3, 2],
    )?)?;
    let original = a.matmul(&b)?.reshape(&[4])?;
    let changed = a.reshape(&[3, 2])?.matmul(&b.reshape(&[2, 3])?)?;
    assert_eq!(changed.shape(), &[3, 3]);
    let result = a.matmul_transposed(&b.reshape(&[2, 3])?)?;
    assert_eq!(result.to_cpu()?.data(), vec![2., 9., 8., 21.]);
    assert!(a.matmul(&a).is_err());
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 0., 0., 1.], vec![2, 2])?)?;
    let run = |causal| gpu.scaled_dot_product_attention(&x, &x, &x, causal);
    let reference = run(false)?.to_cpu()?.data();
    assert!(reference[0] < 1. && reference[1] > 0.);
    let causal = run(true)?;
    let saved = run(false)?;
    let mut replay = gpu.bind_compute(|| Ok(vec![saved.scale(2.)?]))?;
    drop(saved);
    let counters = gpu.transfer_stats();
    // The two attention calls above started the burst. The third stays
    // pending and shares a single submission with the first matmul.
    drop(run(false)?);
    assert_eq!(gpu.transfer_stats().since(counters).submissions, 0);
    drop(a.matmul(&b)?);
    assert_eq!(gpu.transfer_stats().since(counters).submissions, 1);
    for _ in 0..4 {
        drop(run(false)?);
        drop(a.matmul(&b)?);
    }
    let delta = gpu.transfer_stats().since(counters);
    assert_eq!(
        (
            delta.submissions,
            delta.waits,
            delta.downloaded_bytes,
            delta.uploaded_bytes
        ),
        (9, 0, 0, 0)
    );
    gpu.clear_operation_cache();
    replay.replay()?;
    assert_eq!(
        replay.snapshot(0)?.to_cpu()?.data(),
        reference.iter().map(|x| x * 2.).collect::<Vec<_>>()
    );
    assert_eq!(causal.to_cpu()?.data()[..2], [1., 0.]);
    assert_eq!(original.to_cpu()?.data(), vec![5., 8., 14., 17.]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn padding_bindings_follow_mode_edges_and_gradient_direction() -> Result<()> {
    use nn::PaddingMode::*;
    let gpu = Gpu::new()?;
    let input = Tensor::from_f32_values((0..12).map(|v| v as f32).collect(), vec![1, 1, 3, 4])?;
    input.set_requires_grad(true)?;
    let x = gpu.upload(&input)?;
    let ones = gpu.upload(&Tensor::from_f32_values(vec![1.; 12], vec![1, 1, 3, 4])?)?;
    let mut keep = Vec::new();
    for (p, mode) in [
        ([1, -1, 1, -1], Reflect),
        ([-1, 1, -1, 1], Replicate),
        ([1, -1, 1, -1], Constant(2.)),
        ([1, -1, 1, -1], Constant(-3.)),
    ] {
        let reference = nn::pad(&input, &p, mode)?;
        let expected =
            reference
                .sum()?
                .gradients_optional(std::slice::from_ref(&input), None, false)?[0]
                .as_ref()
                .unwrap()
                .data();
        for _ in 0..2 {
            drop(x.pad(&p, mode)?);
        }
        keep.push((x.pad(&p, mode)?, reference.data()));
        for _ in 0..2 {
            drop(x.pad_vjp(&p, mode, &ones)?);
        }
        keep.push((x.pad_vjp(&p, mode, &ones)?, expected));
    }
    gpu.clear_operation_cache();
    for (y, reference) in keep {
        assert_eq!(y.to_cpu()?.data(), reference);
    }
    Ok(())
}
