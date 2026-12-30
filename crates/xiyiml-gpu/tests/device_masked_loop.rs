use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module},
    random::Rng,
};
use xiyiml_gpu::{Device, DeviceLoop, Gpu, LoopRoute};

#[test]
#[ignore = "requires hardware Vulkan"]
fn replay_schedule_checks_partial_blocks_and_limits_without_retracing() -> Result<()> {
    let gpu = Gpu::new()?;
    let start = gpu.upload(&Tensor::from_f32_values(vec![65., 1.], vec![2])?)?;
    let delta = gpu.upload(&Tensor::full(&[2], -1., DType::F32)?)?;
    let mut session = gpu.bind_masked_loop(
        &[&start],
        DeviceLoop::chunked(17),
        |s| Ok(s[0].clone()),
        |s| Ok(vec![s[0].add(&delta)?]),
    )?;
    assert!(!session.advance()?);
    assert_eq!(session.steps(), 17);
    let (done, count) = session.finish()?;
    assert_eq!(count, 65);
    assert_eq!(done[0].to_cpu()?.data(), [0., 0.]);
    let run = |schedule: DeviceLoop| {
        gpu.device_masked_until_with(
            &[&start],
            schedule,
            |s| Ok(s[0].clone()),
            |s| Ok(vec![s[0].add(&delta)?]),
        )
    };
    for (policy, waits) in [
        (DeviceLoop::chunked(17), 4),
        (DeviceLoop::chunked(128), 1),
        // 4 + 8 + 16 + 32 + 5. No extra reads for choosing a block size.
        (DeviceLoop::adaptive(4, 32), 5),
    ] {
        let before = gpu.transfer_stats();
        let (out, steps) = run(policy.with_limit(65))?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!((stats.downloaded_bytes, stats.waits), (8 * waits, waits));
        assert_eq!(steps, 65);
        assert_eq!(out[0].to_cpu()?.data(), [0., 0.]);
    }
    assert!(run(DeviceLoop::chunked(17).with_limit(64)).is_err());
    assert!(run(DeviceLoop::adaptive(4, 32).with_limit(64)).is_err());
    assert!(run(DeviceLoop::adaptive(5, 4).with_limit(65)).is_err());
    assert!(run(DeviceLoop::chunked(0)).is_err());
    assert!(run(DeviceLoop::from(0usize)).is_err());
    assert_eq!(start.to_cpu()?.data(), [65., 1.]);

    let zero = gpu.upload(&Tensor::full(&[1], 0., DType::F32)?)?;
    let one = gpu.upload(&Tensor::full(&[1], 1., DType::F32)?)?;
    let mut tests = 0;
    let mut bodies = 0;
    let (out, steps) = gpu.device_until_with(
        &[&zero, &zero, &one],
        DeviceLoop::chunked(2).with_limit(5),
        |s| {
            tests += 1;
            s[0].lt_scalar(5.)
        },
        |s| {
            bodies += 1;
            Ok(vec![s[0].add(&one)?, s[2].clone(), s[1].clone()])
        },
    )?;
    assert_eq!((tests, bodies, steps), (1, 1, 5));
    assert_eq!(out[0].to_cpu()?.item()?, 5.);
    assert_eq!(out[1].to_cpu()?.item()?, 1.);
    assert_eq!(out[2].to_cpu()?.item()?, 0.);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn replay_masked_until_records_once_and_never_restarts_a_lane() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! run {
        ($dtype:expr, $upload:ident) => {{
            let pair = |a, b| gpu.$upload(&Tensor::new_with_dtype(vec![a, b], vec![2], $dtype)?);
            let minus_one = pair(-1., -1.)?;
            let coupling = pair(0., -1.)?;
            for (n, chunks) in [(0, 1), (32, 1), (64, 2), (65, 3)] {
                let other = if n == 0 { 0. } else { 5. };
                let start = pair(n as f64, other)?;
                let mut tests = 0;
                let mut bodies = 0;
                let before = gpu.transfer_stats();
                let (out, steps) = gpu.device_masked_until(
                    &[&start],
                    |state| {
                        tests += 1;
                        // Lane 1 stops at the first test. Its score later
                        // becomes positive, including across a replay boundary.
                        state[0].add(&state[0].flip(&[0])?.mul(&coupling)?)
                    },
                    |state| {
                        bodies += 1;
                        Ok(vec![state[0].add(&minus_one)?])
                    },
                )?;
                let delta = gpu.transfer_stats().since(before);
                assert_eq!((tests, bodies, steps), (1, 1, n));
                assert_eq!((delta.downloaded_bytes, delta.waits), (8 * chunks, chunks));
                assert_eq!(out[0].to_cpu()?.data(), vec![0., other]);
                assert_eq!(start.to_cpu()?.data(), vec![n as f64, other]);
            }
        }};
    }
    run!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        run!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn masked_lane_stops_survive_chunk_boundaries_and_backward() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($dt:expr,$upload:ident,$vjp:ident, $small:expr) => {{
            let layer = Linear::new(1, 1, false, &mut Rng::new(12))?;
            layer.to_dtype($dt)?;
            layer.weight.assign(&[2.])?;
            let graph = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
            let runner = Device::Gpu(&gpu).bind_graph(&graph)?;
            let state = gpu.$upload(&Tensor::new_with_dtype(
                vec![1., 2., 3., 4.],
                vec![4, 1],
                $dt,
            )?)?;
            let seed = gpu.$upload(&Tensor::full(&[4, 1], 1., $dt)?)?;
            // Lane 1 tries to rejoin after stopping. Lane 3 stops last.
            let scores = [
                [$small, -0., f64::INFINITY, 1.],
                [1., 1., f64::NAN, 1.],
                [-1., 1., 1., 1.],
                [1., 1., 1., 0.],
            ]
            .map(|a| gpu.$upload(&Tensor::new_with_dtype(a.to_vec(), vec![4], $dt)?))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
            for (policy, waits) in [(DeviceLoop::chunked(1), 3), (DeviceLoop::from(5usize), 1)] {
                let before = gpu.transfer_stats();
                let (g, n) = runner.$vjp(
                    &[&state],
                    policy,
                    |i, _| Ok(scores[i.min(3)].clone()),
                    |_| Ok(vec![seed.clone()]),
                )?;
                let delta = gpu.transfer_stats().since(before);
                assert_eq!((delta.downloaded_bytes, delta.waits), (8 * waits, waits));
                assert_eq!(n, 3);
                assert_eq!(g.outputs[0].to_cpu()?.data(), vec![4., 2., 6., 32.]);
                assert_eq!(
                    g.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                    vec![4., 1., 2., 8.]
                );
                assert_eq!(g.parameters[0].as_ref().unwrap().to_cpu()?.item()?, 55.);
            }
            let (out, n) = gpu.device_masked_while(
                &[&state, &seed],
                None,
                |i, _| Ok(scores[i.min(3)].clone()),
                |_, s| Ok(vec![s[0].scale(2.)?, s[1].scale(2.)?]),
            )?;
            assert_eq!(n, 3);
            assert_eq!(out[0].to_cpu()?.data(), vec![4., 2., 6., 32.]);
            assert_eq!(out[1].to_cpu()?.data(), vec![4., 1., 2., 8.]);
        }};
    }
    case!(DType::F32, upload, device_masked_while_vjp, 1e-30);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64, device_masked_while_vjp_f64, 1e-300);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn masked_loop_device_scores_zero_steps_limits_and_validation() -> Result<()> {
    let gpu = Gpu::new()?;
    // Only the last workgroup has an active lane.
    let mut x = vec![0.; 257];
    x[256] = 3.;
    let initial = gpu.upload(&Tensor::new_with_dtype(x, vec![257], DType::F32)?)?;
    let minus_one = gpu.upload(&Tensor::full(&[257], -1., DType::F32)?)?;
    let run = |n| {
        gpu.device_masked_while(
            &[&initial],
            Some(n),
            |_, s| Ok(s[0].clone()),
            |_, s| Ok(vec![s[0].add(&minus_one)?]),
        )
    };
    assert!(run(2).is_err());
    let (out, n) = run(3)?;
    assert_eq!(n, 3);
    assert_eq!(out[0].to_cpu()?.data(), vec![0.; 257]);
    let (out, n) = gpu.device_masked_while(
        &[&initial],
        0,
        |_, _| Ok(minus_one.clone()),
        |_, _| unreachable!(),
    )?;
    assert_eq!(n, 0);
    assert_eq!(out[0].to_cpu()?.data()[256], 3.);
    let bad = gpu.upload(&Tensor::full(&[2], 1., DType::F32)?)?;
    assert!(
        gpu.device_masked_while(
            &[&initial],
            None,
            |_, _| Ok(bad.clone()),
            |_, _| unreachable!()
        )
        .is_err()
    );
    assert!(
        gpu.device_masked_while(
            &[&initial],
            Some(1),
            |_, s| Ok(s[0].clone()),
            |_, _| Ok(vec![bad.clone()])
        )
        .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn exact_window_shapes_share_one_wait_and_accumulate_into_source() -> Result<()> {
    let gpu = Gpu::new()?;
    let graph = ForwardGraph::build_multi(2, |g, x| Ok(vec![g.add(x[0], x[1])?]))?;
    macro_rules! case {
        ($dt:expr,$upload:ident,$bind:ident,$vjp:ident,$device:ident) => {{
            let runner = Device::Gpu(&gpu).$bind(&graph)?;
            let pair = |x, y| gpu.$upload(&Tensor::new_with_dtype(vec![x, y], vec![2], $dt)?);
            let start = pair(0., 0.)?;
            let offset = pair(1., 1.)?;
            let size = pair(2.7, 2.9)?;
            let x = gpu.$upload(&Tensor::new_with_dtype(
                (1..=9).map(f64::from).collect(),
                vec![3, 3],
                $dt,
            )?)?;
            let seed = gpu.$upload(&Tensor::new_with_dtype(
                vec![1., 2., 3., 4.],
                vec![2, 2],
                $dt,
            )?)?;
            let route = || {
                LoopRoute::new([0, 0])
                    .window_exact(0, start.clone(), size.clone())?
                    .window_exact(1, offset.clone(), size.clone())
            };
            let before = gpu.transfer_stats();
            let (g, n) = runner.$vjp(
                &[&x],
                None,
                |i, s| {
                    if i == 0 {
                        return Ok(Some(route()?));
                    }
                    assert_eq!(s[0].shape(), &[2, 2]);
                    Ok(None)
                },
                |_| Ok(vec![seed.clone()]),
            )?;
            let delta = gpu.transfer_stats().since(before);
            assert_eq!((delta.downloaded_bytes, delta.waits), (16, 1));
            assert_eq!(n, 1);
            assert_eq!(g.outputs[0].to_cpu()?.data(), vec![6., 8., 12., 14.]);
            assert_eq!(
                g.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                vec![1., 2., 0., 3., 5., 2., 0., 3., 4.]
            );
            assert!(
                runner
                    .$vjp(
                        &[&x],
                        Some(1),
                        |_, _| Ok(Some(route()?.window_exact(
                            0,
                            start.clone(),
                            start.clone()
                        )?)),
                        |_| unreachable!()
                    )
                    .is_err()
            );
            assert!(
                runner
                    .$device(
                        &[&x],
                        1,
                        |_, s| s[0].sum()?.lt_scalar(50.),
                        |_, _| route(),
                        |_| unreachable!()
                    )
                    .is_err()
            );
        }};
    }
    case!(
        DType::F32,
        upload,
        bind_graph,
        routed_while_vjp,
        device_routed_while_vjp
    );
    if gpu.supports_cable_f64() {
        case!(
            DType::F64,
            upload_f64,
            bind_graph_f64,
            routed_while_vjp_f64,
            device_routed_while_vjp_f64
        );
    }
    Ok(())
}
