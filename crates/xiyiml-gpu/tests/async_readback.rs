//! Request snapshots before a later write, then consume them out of order.
use xiyiml::{DType, Result, Tensor, nn};
use xiyiml_gpu::{Device, Gpu, InplaceMode};

#[test]
#[ignore = "requires hardware Vulkan"]
fn synchronous_host_buffers_survive_async_and_grouped_overwrites() -> Result<()> {
    let gpu = Gpu::new()?;
    let model = nn::Relu;
    let plan = gpu.accelerate(&model)?;
    let x = Tensor::new_with_dtype(vec![-1., 2., 3., -4.], [2, 2], DType::F32)?;
    let view = x.transpose(0, 1)?;
    for i in 1..=4 {
        let v = i as f64 + 4.;
        x.assign(&[-1., v, 3., -4.])?;
        let start = gpu.transfer_stats();
        assert_eq!(plan.predict(&x)?.data(), [0., v, 3., 0.]);
        assert_eq!(plan.predict(&view)?.data(), [0., 3., v, 0.]);
        let cost = gpu.transfer_stats().since(start);
        assert_eq!((cost.submissions, cost.waits), (2, 2));
        assert_eq!((cost.uploaded_bytes, cost.downloaded_bytes), (32, 32));
        let pending = plan.predict_async(&view)?;
        assert_eq!(plan.predict(&x)?.data(), [0., v, 3., 0.]);
        let out = plan.predict_many(&[view.clone(), x.clone()])?;
        assert_eq!(out.data(), [0., 3., v, 0., 0., v, 3., 0.]);
        assert_eq!(pending.wait()?.data(), [0., 3., v, 0.]);
        assert_eq!(plan.predict(&x)?.data(), [0., v, 3., 0.]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn snapshots_do_not_wait_for_the_caller_and_keep_their_values() -> Result<()> {
    let gpu = Gpu::new()?
        .with_submission_batch_size(16)?
        .with_inplace_mode(InplaceMode::Shared);
    macro_rules! sweep {
        ($kind:expr, $upload:ident) => {{
            let initial = Tensor::full(&[37], -8., $kind)?;
            let mut x = gpu.$upload(&initial)?;
            let alias = x.clone();
            let before = gpu.transfer_stats();
            x.leaky_relu_(0.5)?;
            let mut first = alias.to_cpu_async()?;
            let delta = gpu.transfer_stats().since(before);
            assert_eq!((delta.submissions, delta.waits), (1, 0));
            assert_eq!(
                delta.downloaded_bytes,
                if $kind == DType::F32 { 148 } else { 296 }
            );
            assert!(gpu.batch(|| x.to_cpu_async()).is_err());
            let second = gpu.compute_host_async(|| {
                x.leaky_relu_(0.5)?;
                x.scale(3.)
            })?;
            assert_eq!(gpu.transfer_stats().since(before).waits, 0);
            assert_eq!(second.wait()?.data(), vec![-6.; 37]);
            gpu.synchronize()?;
            assert!(first.is_ready()? && first.is_ready()?);
            let waits = gpu.transfer_stats().waits;
            let snapshot = first.wait()?;
            assert_eq!(gpu.transfer_stats().waits, waits);
            assert_eq!(snapshot.dtype(), $kind);
            assert_eq!(snapshot.data(), vec![-4.; 37]);
            let mut plan = gpu.bind_replay(|| x.scale(2.))?;
            let before = gpu.transfer_stats();
            let a = plan.run_to_cpu_async()?;
            let b = plan.run_to_cpu_async()?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.submissions, stats.waits), (2, 0));
            assert_eq!(b.wait()?.data(), vec![-4.; 37]);
            assert_eq!(a.wait()?.data(), vec![-4.; 37]);
            let before = gpu.transfer_stats();
            assert_eq!(plan.run_to_cpu()?.data(), vec![-4.; 37]);
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.submissions, stats.waits), (1, 1));
            for _ in 0..4 {
                drop(x.to_cpu_async()?);
            }
            assert_eq!(alias.to_cpu()?.data(), vec![-2.; 37]);
        }};
    }
    sweep!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        sweep!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn inference_slots_refresh_views_values_and_shapes() -> Result<()> {
    let gpu = Gpu::new()?;
    let relu = nn::Relu;
    macro_rules! check {
        ($kind:expr,$other:expr,$bind:ident,$width:expr) => {{
            let runner = Device::Gpu(&gpu).$bind(&relu)?;
            let x = Tensor::new_with_dtype(vec![-1., 2., 3., -4., 5., 6.], [2, 3], $kind)?;
            let view = x.transpose(0, 1)?;
            for _ in 0..2 {
                let before = gpu.transfer_stats();
                let y = runner.predict(&view)?;
                assert_eq!(y.data(), vec![0., 0., 2., 5., 3., 6.]);
                let delta = gpu.transfer_stats().since(before);
                assert_eq!((delta.submissions, delta.waits), (1, 1));
                assert_eq!(
                    (delta.uploaded_bytes, delta.downloaded_bytes),
                    (6 * $width, 6 * $width)
                );
            }
            assert!(runner.predict(&view.to_dtype($other)?).is_err());
            x.assign(&[7., -1., 2., 1., 0., -1.])?;
            assert_eq!(runner.predict(&view)?.data(), vec![7., 1., 0., 0., 2., 0.]);
            assert_eq!(runner.predict(&x)?.data(), vec![7., 0., 2., 1., 0., 0.]);
            assert_eq!(
                runner.predict(&Tensor::full(&[1, 1], 3., $kind)?)?.data(),
                [3.]
            );
        }};
    }
    check!(DType::F32, DType::F64, bind, 4);
    if gpu.supports_cable_f64() {
        check!(DType::F64, DType::F32, bind_f64, 8);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn repeated_resident_calls_coalesce_without_losing_outputs() -> Result<()> {
    for eager in [false, true] {
        let gpu = Gpu::new()?;
        let gpu = if eager {
            gpu.with_submission_batch_size(1)?
        } else {
            gpu
        };
        let x = gpu.upload(&Tensor::full(&[8], 2., DType::F32)?)?;
        let start = gpu.transfer_stats();
        let outputs = (0..10)
            .map(|i| x.scale(i as f32 + 1.))
            .collect::<Result<Vec<_>>>()?;
        let before_read = gpu.transfer_stats().since(start);
        assert_eq!(before_read.waits, 0);
        assert_eq!(before_read.submissions, if eager { 10 } else { 2 });
        let values = gpu.download(&outputs.iter().collect::<Vec<_>>())?;
        for (i, val) in values.into_iter().enumerate() {
            assert_eq!(val.data(), vec![2. * (i + 1) as f64; 8]);
        }
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(stats.waits, 1);
        assert_eq!(stats.submissions, if eager { 11 } else { 3 });
        let mut plan = gpu.bind_replay(|| x.scale(3.))?;
        let start = gpu.transfer_stats();
        for _ in 0..19 {
            plan.run()?;
        }
        gpu.flush();
        assert_eq!(
            gpu.transfer_stats().since(start).submissions,
            if eager { 19 } else { 4 }
        );
        let start = gpu.transfer_stats();
        plan.run()?;
        gpu.synchronize()?;
        assert_eq!(gpu.transfer_stats().since(start).submissions, 1);
        assert_eq!(plan.run_to_cpu()?.data(), vec![6.; 8]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn queued_operations_and_blocking_replay_share_one_completion() -> Result<()> {
    let gpu = Gpu::new()?.with_submission_batch_size(32)?;
    assert!(gpu.try_synchronize()?);
    macro_rules! check {
        ($upload:ident, $dtype:expr) => {{
            let first = gpu.$upload(&Tensor::full(&[13], 2., $dtype)?)?;
            let mut x = first.scale(5.)?;
            gpu.synchronize()?;
            // Prior queued work and the one-off batch share one submission,
            // while the host can enqueue another batch before waiting.
            let start = gpu.transfer_stats();
            let pending = first.scale(2.)?;
            let (out, fence) = gpu.batch_fenced(|| pending.scale(3.))?;
            let delta = gpu.transfer_stats().since(start);
            assert_eq!(
                (delta.submissions, delta.waits, delta.downloaded_bytes),
                (1, 0, 0)
            );
            let (later, other) = gpu.batch_fenced(|| first.scale(4.))?;
            fence.wait()?;
            assert!(fence.is_ready()?);
            other.wait()?;
            assert_eq!(out.to_cpu()?.data(), vec![12.; 13]);
            assert_eq!(later.to_cpu()?.data(), vec![8.; 13]);
            let start = gpu.transfer_stats();
            assert!(gpu.batch(|| gpu.batch_fenced(|| first.scale(1.))).is_err());
            assert_eq!(gpu.transfer_stats().since(start).submissions, 0);

            let mut plan = gpu.bind_replay(|| x.scale(2.))?;
            assert!(gpu.batch(|| plan.run_and_wait().map(|_| ())).is_err());
            let start = gpu.transfer_stats();
            let values = (1..=8)
                .map(|i| first.scale(i as _))
                .collect::<Result<Vec<_>>>()?;
            let sum = values[0].add(&values[7])?;
            x.copy_(&sum)?;
            let result = plan.run_and_wait()?;
            let delta = gpu.transfer_stats().since(start);
            assert_eq!(
                (delta.submissions, delta.waits, delta.downloaded_bytes),
                (1, 1, 0)
            );
            assert!(gpu.try_synchronize()?);
            assert_eq!(result.to_cpu()?.data(), vec![36.; 13]);
            let start = gpu.transfer_stats();
            for _ in 0..6 {
                plan.run()?;
            }
            if !gpu.try_synchronize()? {
                gpu.synchronize()?;
            }
            assert!(gpu.try_synchronize()?);
            assert_eq!(gpu.transfer_stats().since(start).submissions, 1);
            assert_eq!(values[4].to_cpu()?.data(), vec![10.; 13]);
        }};
    }
    check!(upload, DType::F32);
    if gpu.supports_cable_f64() {
        check!(upload_f64, DType::F64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn mixed_replay_consumes_a_partial_burst_in_one_submission() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    macro_rules! check {
        ($upload:ident, $dtype:expr) => {{
            let mut x = gpu.$upload(&Tensor::full(&[13], -32., $dtype)?)?;
            let mut producer = gpu.bind_replay(|| x.leaky_relu_(0.5))?;
            let mut consumer = gpu.bind_replay(|| {
                let y = x.scale(2.)?;
                x.copy_(&y)?;
                Ok(x.clone())
            })?;
            producer.run()?;
            producer.run()?;
            let before = gpu.transfer_stats();
            producer.run()?; // First deferred write after two eager calls.
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
            let result = consumer.run()?;
            gpu.synchronize()?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.submissions, stats.waits, stats.downloaded_bytes),
                (1, 1, 0)
            );
            assert_eq!(result.to_cpu()?.data(), vec![-8.; 13]);
            let mut expected = -8.;
            for n in [1, 1, 3, 3, 3, 1] {
                let before = gpu.transfer_stats();
                let result = consumer.run_steps_and_wait(n)?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.submissions, stats.waits, stats.downloaded_bytes),
                    (1, 1, 0)
                );
                expected *= 2_f64.powi(n as i32);
                assert_eq!(result.to_cpu()?.data(), vec![expected; 13]);
            }
        }};
    }
    check!(upload, DType::F32);
    if gpu.supports_cable_f64() {
        check!(upload_f64, DType::F64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn bound_compute_waits_and_fences_keep_live_inputs_and_distinct_snapshots() -> Result<()> {
    let gpu = Gpu::new()?.with_submission_batch_size(16)?;
    let input = Tensor::full(&[7], 3., DType::F32)?;
    let mut tmp = gpu.upload(&input)?;
    let mut plan = gpu.bind_compute_host(&[&input], |xs| {
        tmp.copy_(&xs[0].scale(2.)?)?;
        Ok(vec![tmp.clone(), tmp.relu()?])
    })?;
    assert!(gpu.batch(|| plan.replay_and_wait()).is_err());
    assert!(gpu.batch(|| plan.replay_fenced()).is_err());
    assert!(plan.snapshot(0).is_err());
    let start = gpu.transfer_stats();
    let done = plan.replay_fenced()?;
    let delta = gpu.transfer_stats().since(start);
    assert_eq!((delta.waits, delta.submissions), (0, 1));
    let previous = plan.snapshot(1)?;
    plan.write_input(0, &Tensor::full(&[7], -4., DType::F32)?)?;
    assert!(plan.snapshot(1).is_err());
    let start = gpu.transfer_stats();
    plan.replay_and_wait()?;
    let delta = gpu.transfer_stats().since(start);
    assert_eq!(
        (delta.waits, delta.submissions, delta.downloaded_bytes),
        (1, 1, 0)
    );
    assert!(done.is_ready()?);
    assert_eq!(previous.to_cpu()?.data(), vec![6.; 7]);
    let out = plan.into_outputs()?;
    assert_eq!(out[0].to_cpu()?.data(), vec![-8.; 7]);
    assert_eq!(out[1].to_cpu()?.data(), vec![0.; 7]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn long_bursts_reset_at_fences_and_preserve_deferred_work() -> Result<()> {
    for size in [None, Some(7), Some(1)] {
        let gpu = Gpu::new()?;
        let gpu = if let Some(n) = size {
            gpu.with_submission_batch_size(n)?
        } else {
            gpu
        };
        let x = gpu.upload(&Tensor::full(&[3], 2., DType::F32)?)?;
        let mut plan = gpu.bind_replay(|| x.scale(3.))?;
        let start = gpu.transfer_stats();
        for _ in 0..162 {
            plan.run()?;
        }
        let done = gpu.fence();
        let before = gpu.transfer_stats().since(start);
        assert_eq!(
            before.submissions,
            size.map_or(6, |n| 162usize.div_ceil(n) as u64)
        );
        assert_eq!(before.waits, 0);
        for _ in 0..4 {
            plan.run()?;
        }
        done.wait()?;
        done.wait()?;
        let after = gpu.transfer_stats().since(start);
        assert_eq!(
            after.submissions - before.submissions,
            match size {
                None => 2,
                Some(1) => 4,
                _ => 0,
            }
        );
        assert_eq!(after.waits, 2);
        assert_eq!(plan.run_and_wait()?.to_cpu()?.data(), vec![6.; 3]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn short_replay_bursts_bound_dispatches_without_skipping_writes() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(xiyiml_gpu::InplaceMode::Shared);
    let mut x = gpu.upload(&Tensor::full(&[7], -1., DType::F32)?)?;
    let alias = x.clone();
    let mut plan = gpu.bind_replay(|| x.leaky_relu_(0.99609375))?;
    let start = gpu.transfer_stats();
    for _ in 0..26 {
        plan.run_steps(20)?;
    }
    // Two eager calls, then two submissions of 12 calls (240 writes) each.
    assert_eq!(gpu.transfer_stats().since(start).submissions, 4);
    let expected = (0..520).fold(-1f32, |v, _| v * 0.99609375);
    assert_eq!(alias.to_cpu()?.data(), vec![f64::from(expected); 7]);
    let start = gpu.transfer_stats();
    for _ in 0..4 {
        plan.run_steps(33)?;
    }
    assert_eq!(gpu.transfer_stats().since(start).submissions, 4);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn prepared_replay_observes_new_inputs_and_fences_never_execute_a_future_step() -> Result<()> {
    for policy in [None, Some(1), Some(4)] {
        let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
        let gpu = if let Some(n) = policy {
            gpu.with_submission_batch_size(n)?
        } else {
            gpu
        };
        macro_rules! check {
            ($dtype:expr, $upload:ident) => {{
                let mut x = gpu.$upload(&Tensor::full(&[13], -256., $dtype)?)?;
                let mut alias = x.clone();
                let mut p = gpu.bind_replay(|| x.leaky_relu_(0.5))?;
                for i in 1..=4 {
                    if i == 1 {
                        p.run_and_wait()?;
                    } else {
                        p.run()?;
                        gpu.synchronize()?;
                    }
                    assert_eq!(alias.to_cpu()?.data(), vec![-256. / (1 << i) as f64; 13]);
                }
                let before = gpu.transfer_stats();
                p.prepare_next()?;
                p.prepare_next()?;
                assert!(gpu.batch(|| p.prepare_next()).is_err());
                assert_eq!(gpu.transfer_stats().since(before), Default::default());
                alias.copy_(&gpu.$upload(&Tensor::full(&[13], -64., $dtype)?)?)?;
                gpu.synchronize()?;
                let before = gpu.transfer_stats();
                assert!(gpu.batch(|| p.run_fenced().map(|_| ())).is_err());
                p.run_steps(2)?;
                let (_, fence) = p.run_fenced()?;
                let submitted = gpu.transfer_stats().since(before);
                assert_eq!(submitted.waits, 0);
                assert_eq!(submitted.submissions, if policy == Some(4) { 1 } else { 2 });
                let snapshot = alias.to_cpu_async()?;
                p.run()?;
                let before = gpu.transfer_stats();
                if !fence.is_ready()? {
                    fence.wait()?;
                }
                assert!(fence.is_ready()?);
                assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
                assert_eq!(snapshot.wait()?.data(), vec![-8.; 13]);
                assert_eq!(alias.to_cpu()?.data(), vec![-4.; 13]);
                // Multi-step completion must execute every write and leave
                // the prepared single-step command intact.
                p.prepare_next()?;
                let before = gpu.transfer_stats();
                assert!(p.run_steps_and_wait(0).is_err());
                assert!(p.run_steps_fenced(0).is_err());
                assert!(gpu.batch(|| p.run_steps_and_wait(2).map(|_| ())).is_err());
                assert!(gpu.batch(|| p.run_steps_fenced(2).map(|_| ())).is_err());
                let delta = gpu.transfer_stats().since(before);
                assert_eq!((delta.submissions, delta.waits), (0, 0));
                p.run_steps_and_wait(2)?;
                let delta = gpu.transfer_stats().since(before);
                assert_eq!(
                    (delta.submissions, delta.waits, delta.downloaded_bytes),
                    (1, 1, 0)
                );
                assert_eq!(alias.to_cpu()?.data(), vec![-1.; 13]);
                let before = gpu.transfer_stats();
                let (_, earlier) = p.run_steps_fenced(3)?;
                let (_, later) = p.run_fenced()?;
                let delta = gpu.transfer_stats().since(before);
                assert_eq!((delta.submissions, delta.waits), (2, 0));
                earlier.wait()?;
                assert!(earlier.is_ready()?);
                later.wait()?;
                assert_eq!(alias.to_cpu()?.data(), vec![-0.0625; 13]);
                // A prepared group must use the latest buffer contents even
                // across count changes, single calls and unprepared long runs.
                let mut expected = -0.0625_f64;
                for steps in [8, 8, 1, 8, 4, 4, 4, 65, 4] {
                    if steps == 65 {
                        alias.copy_(&gpu.$upload(&Tensor::full(&[13], -128., $dtype)?)?)?;
                        gpu.synchronize()?;
                        expected = -128.;
                    }
                    let before = gpu.transfer_stats();
                    p.run_steps_and_wait(steps)?;
                    let delta = gpu.transfer_stats().since(before);
                    assert_eq!(
                        (delta.submissions, delta.waits, delta.downloaded_bytes),
                        (1, 1, 0)
                    );
                    expected *= 0.5_f64.powi(steps as i32);
                    assert_eq!(alias.to_cpu()?.data(), vec![expected; 13]);
                }
                drop(p);
                gpu.synchronize()?;
                assert_eq!(alias.to_cpu()?.data(), vec![expected; 13]);

                // Five dispatches warm up only after observing a wait.
                alias.copy_(&gpu.$upload(&Tensor::full(&[13], -32., $dtype)?)?)?;
                let mut chain = gpu.bind_replay(|| {
                    for _ in 0..5 {
                        x.leaky_relu_(0.5)?;
                    }
                    Ok(())
                })?;
                chain.run()?;
                gpu.synchronize()?;
                chain.run_fenced()?.1.wait()?;
                chain.run_and_wait()?;
                assert_eq!(alias.to_cpu()?.data(), vec![-1. / 1024.; 13]);
            }};
        }
        check!(DType::F32, upload);
        if gpu.supports_cable_f64() {
            check!(DType::F64, upload_f64);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn bound_snapshots_and_batched_predictions_preserve_request_order() -> Result<()> {
    use xiyiml_gpu::Accelerate;
    let gpu = Gpu::new()?.with_submission_batch_size(1)?;
    let model = nn::Relu;
    let fast = model.accelerate(&gpu)?;
    let x = Tensor::new_with_dtype(vec![-2., 3., 5., -1.], [2, 2], DType::F32)?;
    let y = x.transpose(0, 1)?;
    let mut stream = fast.bind_host(&x)?;
    let before = gpu.transfer_stats();
    let old = stream.predict_async()?;
    stream.write_input(&y)?;
    let next = stream.predict_async()?;
    let delta = gpu.transfer_stats().since(before);
    assert_eq!((delta.submissions, delta.waits), (2, 0));
    assert_eq!(next.wait()?.data(), [0., 5., 3., 0.]);
    assert_eq!(old.wait()?.data(), [0., 3., 5., 0.]);
    for i in 1..=4 {
        let batch = Tensor::full(&[2, 2], i as f64, DType::F32)?;
        stream.write_input(&batch)?;
        stream.replay()?;
        gpu.synchronize()?;
        assert_eq!(stream.snapshot()?.to_cpu()?.data(), vec![i as f64; 4]);
    }
    let before = gpu.transfer_stats();
    assert!(stream.predict_many_async(&[]).is_err());
    assert!(
        stream
            .predict_many_async(&[x.clone(), y.to_dtype(DType::F64)?])
            .is_err()
    );
    assert!(
        stream
            .predict_many_async(&[x.clone(), Tensor::full(&[4], 1., DType::F32)?])
            .is_err()
    );
    let earlier = stream.predict_many_async(&[y.clone(), x.clone()])?;
    let later = stream.predict_many_async(&[x.clone(), y.clone()])?;
    let delta = gpu.transfer_stats().since(before);
    assert_eq!(
        (
            delta.submissions,
            delta.waits,
            delta.uploaded_bytes,
            delta.downloaded_bytes
        ),
        (2, 0, 64, 64)
    );
    // Outstanding async snapshots remain independent of the synchronous
    // group's upload and readback buffers, even with the same request count.
    for _ in 0..3 {
        let output = stream.predict_many(&[y.clone(), y.clone()])?;
        assert_eq!(output.data(), [0., 5., 3., 0., 0., 5., 3., 0.]);
    }
    assert_eq!(later.wait()?.data(), [0., 3., 5., 0., 0., 5., 3., 0.]);
    assert_eq!(earlier.wait()?.data(), [0., 5., 3., 0., 0., 3., 5., 0.]);
    assert_eq!(stream.predict()?.data(), [0., 5., 3., 0.]);
    for device in [Device::Cpu, Device::Gpu(&gpu)] {
        let runner = device.bind(&model)?;
        assert!(runner.predict_many(&[]).is_err());
        let output = runner.predict_many(&[x.clone(), y.clone()])?;
        assert_eq!(output.shape(), [2, 2, 2]);
        assert_eq!(output.data(), [0., 3., 5., 0., 0., 5., 3., 0.]);
    }
    for (dtype, bytes) in [(DType::F32, 32), (DType::F64, 64)] {
        let device = Device::Gpu(&gpu);
        let runner = match dtype {
            DType::F32 => device.bind(&model)?,
            _ if gpu.supports_cable_f64() => device.bind_f64(&model)?,
            _ => continue,
        };
        let x = x.to_dtype(dtype)?;
        let y = x.transpose(0, 1)?;
        let start = gpu.transfer_stats();
        let out = runner.predict_many(&[x, y])?;
        let delta = gpu.transfer_stats().since(start);
        assert_eq!(
            (
                delta.submissions,
                delta.waits,
                delta.uploaded_bytes,
                delta.downloaded_bytes
            ),
            (1, 1, bytes, bytes)
        );
        assert_eq!(out.data(), [0., 3., 5., 0., 0., 5., 3., 0.]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn grouped_readback_refreshes_values_after_count_changes_and_rejections() -> Result<()> {
    let gpu = Gpu::new()?;
    let model = nn::Relu;
    let device = Device::Gpu(&gpu);
    for dtype in [DType::F32, DType::F64] {
        let runner = if dtype == DType::F32 {
            device.bind(&model)?
        } else if gpu.supports_cable_f64() {
            device.bind_f64(&model)?
        } else {
            continue;
        };
        let x = Tensor::new_with_dtype(vec![-1., 2., 3., -4.], [2, 2], dtype)?;
        let view = x.transpose(0, 1)?;
        let mut stream = runner.bind_inference(&x)?;
        for (i, count) in [2, 2, 2, 1, 2, 65, 3, 3, 3, 1, 1, 1]
            .into_iter()
            .enumerate()
        {
            let v = i as f64 + 5.;
            x.assign(&[-1., v, 3., -4.])?;
            let mut batches = vec![x.clone(); count];
            batches[count - 1] = view.clone();
            let mut expected = [0., v, 3., 0.].repeat(count - 1);
            expected.extend([0., 3., v, 0.]);
            let start = gpu.transfer_stats();
            let out = stream.predict_many(&batches)?;
            let cost = gpu.transfer_stats().since(start);
            let bytes = count as u64 * if dtype == DType::F32 { 16 } else { 32 };
            assert_eq!((cost.submissions, cost.waits), (1, 1));
            assert_eq!((cost.uploaded_bytes, cost.downloaded_bytes), (bytes, bytes));
            assert_eq!(out.shape(), [count, 2, 2]);
            assert_eq!(out.data(), expected);
            assert_eq!(runner.predict_many(&batches)?.data(), expected);
            let start = gpu.transfer_stats();
            let bad = Tensor::full(&[4], 1., dtype)?;
            assert!(stream.predict_many(&[x.clone(), bad]).is_err());
            assert_eq!(gpu.transfer_stats().since(start).submissions, 0);
            assert_eq!(stream.predict()?.data(), [0., 3., v, 0.]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn staging_slots_survive_an_identity_alias_and_a_large_transfer() -> Result<()> {
    let gpu = Gpu::new()?;
    let model = nn::Identity;
    let runner = Device::Gpu(&gpu).bind(&model)?;
    let relu = nn::Relu;
    let compute = Device::Gpu(&gpu).bind(&relu)?;
    for n in [3, 3, 270_001, 270_001, 3] {
        let input = Tensor::full(&[n], 4., DType::F32)?;
        for value in [4., -3.] {
            if value < 0. {
                input.assign(&vec![value; n])?;
            }
            let before = gpu.transfer_stats();
            let result = runner.predict(&input)?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.submissions, stats.waits), (0, 0));
            assert_eq!((stats.uploaded_bytes, stats.downloaded_bytes), (0, 0));
            assert_ne!(result.storage_id(), input.storage_id());
            assert!(result.data().iter().all(|&v| v == value));

            // A real kernel must exercise both cached and oversize readbacks.
            let before = gpu.transfer_stats();
            let result = compute.predict(&input)?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.submissions, stats.waits), (1, 1));
            assert_eq!(stats.uploaded_bytes, 4 * n as u64);
            assert_eq!(stats.downloaded_bytes, 4 * n as u64);
            assert!(result.data().iter().all(|&v| v == value.max(0.)));
        }
    }
    Ok(())
}
