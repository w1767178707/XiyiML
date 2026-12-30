use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu, InplaceMode};

#[test]
#[ignore = "requires hardware Vulkan"]
fn device_branches_and_loops_use_no_per_step_readback() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    macro_rules! case {
        ($ty:expr,$upload:ident,$real:ty) => {{
            let scalar = |v| gpu.$upload(&Tensor::full(&[1], v, $ty)?);
            let start = scalar(-1.)?;
            let x = gpu.$upload(&Tensor::full(&[7, 39], 2., $ty)?)?;
            let y = gpu.$upload(&Tensor::full(&[7, 39], 11., $ty)?)?;
            let one = scalar(1.)?;
            let before = gpu.transfer_stats();
            let run = gpu.device_while(
                &[&start, &x, &y],
                9,
                |s| s[0].lt_scalar(2.),
                |s| Ok(vec![s[0].add(&one)?, s[2].clone(), s[1].clone()]),
            )?;
            let trace = gpu.transfer_stats().since(before);
            assert_eq!(
                (trace.downloaded_bytes, trace.waits, trace.submissions),
                (0, 0, 1)
            );
            let (state, n) = run.finish()?;
            assert_eq!(n, 3);
            assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 8);
            assert_eq!(state[0].to_cpu()?.item()?, 2.);
            assert_eq!(state[1].to_cpu()?.data(), vec![11.; 7 * 39]);
            assert_eq!(state[2].to_cpu()?.data(), vec![2.; 7 * 39]);
            assert_eq!(start.to_cpu()?.item()?, -1.);
            assert_eq!(x.to_cpu()?.data(), vec![2.; 7 * 39]);
            for (a, b) in [
                (-1.0, -0.5),
                (-0., 0.),
                (0., -0.),
                (3., 2.),
                (f64::NAN, 0.),
                (f64::NEG_INFINITY, -10.),
            ] {
                let pred = scalar(a)?.lt_scalar(b as $real)?;
                let (out, steps) = gpu
                    .device_cond(&pred, || x.scale(2.), || y.scale(3.))?
                    .finish()?;
                assert_eq!(steps, 1);
                assert_eq!(
                    out[0].to_cpu()?.data(),
                    vec![if a < b { 4. } else { 33. }; 7 * 39]
                );
            }
            let zero = scalar(0.)?;
            for (max, stop) in [(0, 0.), (2, 2.)] {
                let (_, steps) = gpu
                    .device_while(
                        &[&zero],
                        max,
                        |s| s[0].lt_scalar(stop),
                        |s| Ok(vec![s[0].add(&one)?]),
                    )?
                    .finish()?;
                assert_eq!(steps, max);
            }
            assert!(
                gpu.device_while(&[&zero], 2, |_| Ok(one.clone()), |s| Ok(s.to_vec()))?
                    .finish()
                    .is_err()
            );
            assert!(
                gpu.device_cond(&scalar(0.5)?, || Ok(x.clone()), || Ok(y.clone()))?
                    .finish()
                    .is_err()
            );
            assert!(
                gpu.device_cond(&one, || Ok(x.clone()), || Ok(one.clone()))
                    .is_err()
            );
            assert!(
                gpu.device_while(&[&zero], 2, |_| Ok(one.clone()), |_| Ok(vec![x.clone()]))
                    .is_err()
            );
        }};
    }
    case!(DType::F32, upload, f32);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64, f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn replay_observes_new_predicates_instead_of_freezing_the_first_branch() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::full(&[1], 0., DType::F32)?;
    let y = Tensor::full(&[1], 1., DType::F32)?;
    let mut net = gpu.bind_compute_host(&[&x, &y], |slots| {
        let v = gpu.device_cond(&slots[0], || slots[1].scale(3.), || slots[1].scale(-1.))?;
        let run = gpu.device_while(
            &[&v.pending_outputs()[0]],
            5,
            |s| s[0].lt_scalar(2.),
            |s| Ok(vec![s[0].add(&slots[1])?]),
        )?;
        Ok(run.pending_outputs().to_vec())
    })?;
    for (v, expected) in [(&y, 3.), (&x, 2.), (&y, 3.)] {
        net.write_input(0, v)?;
        let before = gpu.transfer_stats();
        net.replay()?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
            (0, 0, 0)
        );
        assert_eq!(net.snapshot(0)?.to_cpu()?.item()?, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn resident_runner_agrees_with_host_without_transfers() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($ty:expr,$upload:ident,$fw:ident,$vjp:ident) => {{
            let layer = Linear::new(2, 3, true, &mut Rng::new(17))?;
            layer.to_dtype($ty)?;
            let x = Tensor::full(&[4, 2], 0.5, $ty)?;
            let seed = Tensor::full(&[4, 3], 0.75, $ty)?;
            let runner = Device::Gpu(&gpu).bind(&layer)?;
            let reference = runner.vjp(&[&x], &[&seed])?;
            let data = gpu.$upload(&x)?;
            let grad = gpu.$upload(&seed)?;
            let before = gpu.transfer_stats();
            let out = runner.$fw(&[&data])?;
            let vjp = runner.$vjp(&[&data], &[&grad])?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
                (0, 0, 0)
            );
            assert_eq!(out[0].to_cpu()?.data(), reference.outputs[0].data());
            assert_eq!(
                vjp.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                reference.inputs[0].as_ref().unwrap().data()
            );
            for (slot, id) in vjp.parameters.iter().zip(runner.parameter_ids()) {
                assert_eq!(
                    slot.as_ref().unwrap().to_cpu()?.data(),
                    reference.parameters[&id].as_ref().unwrap().data()
                );
            }
            assert!(runner.$vjp(&[&data], &[&data]).is_err());
        }};
    }
    case!(DType::F32, upload, forward_resident, vjp_resident);
    if gpu.supports_cable_f64() {
        case!(
            DType::F64,
            upload_f64,
            forward_resident_f64,
            vjp_resident_f64
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn unbounded_chunks_changing_shapes_and_reverse_time_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($ty:expr,$upload:ident,$vjp:ident) => {{
            let one = gpu.$upload(&Tensor::full(&[1, 1], 1., $ty)?)?;
            let before = gpu.transfer_stats();
            let (end, n) = gpu.device_until(
                &[&one],
                |s| s[0].lt_scalar(71.),
                |s| Ok(vec![s[0].add(&one)?]),
            )?;
            assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 24);
            assert_eq!(n, 70);
            assert_eq!(end[0].to_cpu()?.item()?, 71.);
            let data = gpu.$upload(&Tensor::full(&[7, 3], 4., $ty)?)?;
            let (end, n) = gpu.dynamic_while(
                &[&data],
                None,
                |_, s| Ok(s[0].shape()[0] > 2),
                |_, s| Ok(vec![s[0].narrow(0, 1, s[0].shape()[0] - 1)?]),
            )?;
            assert_eq!(n, 5);
            assert_eq!(end[0].shape(), &[2, 3]);
            assert_eq!(end[0].to_cpu()?.data(), vec![4.; 6]);
            let layer = Linear::new(1, 1, true, &mut Rng::new(18))?;
            layer.to_dtype($ty)?;
            layer.weight.assign(&[2.])?;
            layer.bias.as_ref().unwrap().assign(&[1.])?;
            let runner = Device::Gpu(&gpu).bind(&layer)?;
            let (g, n) = runner.$vjp(
                &[&one],
                None,
                |_, s| s[0].lt_scalar(10.),
                |_| Ok(vec![one.clone()]),
            )?;
            assert_eq!(n, 3);
            assert_eq!(g.outputs[0].to_cpu()?.item()?, 15.);
            assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 8.);
            for (slot, id) in g.parameters.iter().zip(runner.parameter_ids()) {
                assert_eq!(
                    slot.as_ref().unwrap().to_cpu()?.item()?,
                    if id == layer.weight.id() { 17. } else { 7. }
                );
            }
            let (g, n) = runner.$vjp(
                &[&one],
                Some(0),
                |_, _| Ok(false),
                |_| Ok(vec![one.clone()]),
            )?;
            assert_eq!(n, 0);
            assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 1.);
            assert!(g.parameters.iter().all(Option::is_none));
            assert!(
                runner
                    .$vjp(&[&one], Some(2), |_, _| Ok(true), |_| Ok(vec![one.clone()]))
                    .is_err()
            );
            assert!(
                runner
                    .$vjp(&[&one], None, |_, _| Ok(false), |_| Ok(vec![data.clone()]))
                    .is_err()
            );
        }};
    }
    case!(DType::F32, upload, while_vjp);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64, while_vjp_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn loop_tapes_keep_variable_shapes_and_random_masks() -> Result<()> {
    use xiyiml::nn::{Dropout, ForwardGraph};
    let gpu = Gpu::new()?;
    let grow = ForwardGraph::build(|g, x| g.concat(x, x, 0))?;
    macro_rules! case {
        ($ty:expr,$upload:ident,$bind_graph:ident,$bind:ident,$vjp:ident) => {{
            let one = gpu.$upload(&Tensor::full(&[2, 3], 1., $ty)?)?;
            let runner = Device::Gpu(&gpu).$bind_graph(&grow)?;
            let before = gpu.transfer_stats();
            let (g, n) = runner.$vjp(
                &[&one],
                None,
                |_, s| Ok(s[0].shape()[0] < 16),
                |s| Ok(s.to_vec()),
            )?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.downloaded_bytes, stats.waits), (0, 0));
            assert_eq!(n, 3);
            assert_eq!(g.outputs[0].shape(), &[16, 3]);
            assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.data(), vec![8.; 6]);
            let mut layer = Dropout::new(0.5, 142)?;
            layer.train();
            let runner = Device::Gpu(&gpu).$bind(&layer)?;
            let ones = gpu.$upload(&Tensor::full(&[8, 128], 1., $ty)?)?;
            let (g, n) = runner.$vjp(
                &[&ones],
                Some(3),
                |i, _| Ok(i < 3),
                |_| Ok(vec![ones.clone()]),
            )?;
            assert_eq!(n, 3);
            let values = g.outputs[0].to_cpu()?.data();
            let active = values.iter().filter(|&&x| x == 8.).count();
            assert!(
                (64..200).contains(&active),
                "expected independent draws, got {active}"
            );
            assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.data(), values);
        }};
    }
    case!(DType::F32, upload, bind_graph, bind, while_vjp);
    if gpu.supports_cable_f64() {
        case!(
            DType::F64,
            upload_f64,
            bind_graph_f64,
            bind_f64,
            while_vjp_f64
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn guarded_shapes_and_reverse_sweep_need_one_status_read() -> Result<()> {
    use xiyiml::nn::ForwardGraph;
    let gpu = Gpu::new()?;
    let grow = ForwardGraph::build(|g, x| g.concat(x, x, 0))?;
    macro_rules! case {
        ($ty:expr,$upload:ident,$bind:ident,$method:ident) => {{
            let one = gpu.$upload(&Tensor::full(&[1, 1], 1., $ty)?)?;
            let values = gpu.$upload(&Tensor::full(&[7, 2], 2., $ty)?)?;
            let before = gpu.transfer_stats();
            let (outputs, n) = gpu.device_dynamic_while(
                &[&one, &values],
                5,
                |_, s| s[0].lt_scalar(4.),
                |_, s| {
                    Ok(vec![
                        s[0].add(&one)?,
                        s[1].narrow(0, 1, s[1].shape()[0] - 1)?,
                    ])
                },
            )?;
            let t = gpu.transfer_stats().since(before);
            assert_eq!(
                (n, t.downloaded_bytes, t.submissions, t.waits),
                (3, 8, 1, 1)
            );
            assert_eq!(outputs[1].shape(), &[4, 2]);
            assert_eq!(outputs[1].to_cpu()?.data(), vec![2.; 8]);
            let layer = Linear::new(1, 1, true, &mut Rng::new(33))?;
            layer.to_dtype($ty)?;
            layer.weight.assign(&[2.])?;
            layer.bias.as_ref().unwrap().assign(&[1.])?;
            let runner = Device::Gpu(&gpu).bind(&layer)?;
            for (stop, max, steps) in [(10., 5, 3), (10., 3, 3), (0., 3, 0), (0., 0, 0)] {
                let before = gpu.transfer_stats();
                let (g, n) = runner.$method(
                    &[&one],
                    max,
                    |_, s| s[0].lt_scalar(stop),
                    |_| Ok(vec![one.clone()]),
                )?;
                let t = gpu.transfer_stats().since(before);
                assert_eq!(
                    (n, t.downloaded_bytes, t.submissions, t.waits),
                    (steps, 8, 1, 1)
                );
                assert_eq!(
                    g.outputs[0].to_cpu()?.item()?,
                    if steps == 0 { 1. } else { 15. }
                );
                assert_eq!(
                    g.inputs[0].as_ref().unwrap().to_cpu()?.item()?,
                    if steps == 0 { 1. } else { 8. }
                );
                for (slot, id) in g.parameters.iter().zip(runner.parameter_ids()) {
                    if steps == 0 {
                        assert!(slot.is_none());
                    } else {
                        assert_eq!(
                            slot.as_ref().unwrap().to_cpu()?.item()?,
                            if id == layer.weight.id() { 17. } else { 7. }
                        );
                    }
                }
            }
            assert!(
                runner
                    .$method(
                        &[&one],
                        2,
                        |_, _| Ok(one.clone()),
                        |_| Ok(vec![one.clone()])
                    )
                    .is_err()
            );
            let bad = gpu.$upload(&Tensor::full(&[], 0.5, $ty)?)?;
            assert!(
                runner
                    .$method(
                        &[&one],
                        3,
                        |_, _| Ok(bad.clone()),
                        |_| Ok(vec![one.clone()])
                    )
                    .is_err()
            );
            let runner = Device::Gpu(&gpu).$bind(&grow)?;
            let (g, n) = runner.$method(
                &[&one],
                5,
                |_, s| s[0].sum()?.lt_scalar(8.),
                |s| Ok(s.to_vec()),
            )?;
            assert_eq!(n, 3);
            assert_eq!(g.outputs[0].shape(), &[8, 1]);
            assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 8.);
        }};
    }
    case!(DType::F32, upload, bind_graph, device_while_vjp);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64, bind_graph_f64, device_while_vjp_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn batch_and_typed_replay_respect_input_updates_and_failures() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($ty:expr,$upload:ident,$bind:ident,$fw:ident,$vjp:ident) => {{
            let layer = xiyiml::nn::Relu;
            let runner = Device::Gpu(&gpu).$bind(&layer)?;
            let scalar = |v| gpu.$upload(&Tensor::full(&[7, 31], v, $ty)?);
            let mut x = scalar(1.)?;
            let seed = scalar(2.)?;
            let before = gpu.transfer_stats();
            let mut plan = gpu.bind_replay(|| runner.$vjp(&[&x], &[&seed]))?;
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
            assert!(plan.run_steps(0).is_err());
            for (v, y, dx) in [(1., 1., 2.), (-2., 0., 0.), (3., 3., 2.)] {
                x.copy_(&scalar(v)?)?;
                let before = gpu.transfer_stats();
                let g = plan.run_steps(7)?;
                let t = gpu.transfer_stats().since(before);
                assert_eq!((t.submissions, t.waits, t.downloaded_bytes), (1, 0, 0));
                assert_eq!(g.outputs[0].to_cpu()?.data(), vec![y; 217]);
                assert_eq!(
                    g.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                    vec![dx; 217]
                );
            }
            let before = gpu.transfer_stats();
            let y = gpu.batch(|| {
                let v = runner.$fw(&[&x])?;
                let g = runner.$vjp(&[&v[0]], &[&seed])?;
                g.outputs[0].add(g.inputs[0].as_ref().unwrap())
            })?;
            assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
            assert_eq!(y.to_cpu()?.data(), vec![5.; 217]);
            let before = gpu.transfer_stats();
            assert!(gpu.batch(|| x.add(&seed)?.to_cpu()).is_err());
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
            assert!(gpu.bind_replay(|| Ok(x.clone())).is_err());
        }};
    }
    case!(DType::F32, upload, bind, forward_resident, vjp_resident);
    if gpu.supports_cable_f64() {
        case!(
            DType::F64,
            upload_f64,
            bind_f64,
            forward_resident_f64,
            vjp_resident_f64
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn adaptive_stream_does_not_recharge_unchanged_state_buffers() -> Result<()> {
    use xiyiml_gpu::DeviceLoop;
    let gpu = Gpu::new()?;
    let zero = gpu.upload(&Tensor::full(&[1], 0., DType::F32)?)?;
    let one = gpu.upload(&Tensor::full(&[1], 1., DType::F32)?)?;
    // A 4 MiB buffer and its view swap slots with a scalar on every step.
    // Charging them again would prematurely finish the last five-step
    // block at the 16 MiB lookahead threshold.
    let shared = gpu.upload(&Tensor::full(&[1024, 1024], 1., DType::F32)?)?;
    let view = shared.reshape(&[1024 * 1024])?;
    let mut checks = Vec::new();
    let before = gpu.transfer_stats();
    let (out, steps) = gpu.device_dynamic_while(
        &[&zero, &shared, &one, &view],
        DeviceLoop::adaptive(2, 8).with_limit(11),
        |i, state| {
            checks.push(i);
            state[0].lt_scalar(11.)
        },
        |_, state| {
            Ok(vec![
                state[0].add(&one)?,
                state[2].clone(),
                state[1].clone(),
                state[3].clone(),
            ])
        },
    )?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!((steps, stats.waits, stats.downloaded_bytes), (11, 3, 24));
    assert_eq!(checks, (0..=11).collect::<Vec<_>>());
    assert_eq!(out[0].to_cpu()?.item()?, 11.);
    assert_eq!(out[1].to_cpu()?.item()?, 1.);
    assert_eq!(out[2].shape(), [1024, 1024]);
    assert_eq!(out[3].shape(), [1024 * 1024]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn streamed_shapes_skip_unreachable_errors_and_check_total_limit() -> Result<()> {
    use xiyiml_gpu::DeviceLoop;
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($ty:expr,$upload:ident) => {{
            let one = gpu.$upload(&Tensor::full(&[1], 1., $ty)?)?;
            let values = gpu.$upload(&Tensor::full(&[9, 3], 5., $ty)?)?;
            let mut tests = Vec::new();
            let before = gpu.transfer_stats();
            let (out, steps) = gpu.device_dynamic_while(
                &[&one, &values],
                DeviceLoop::chunked(3),
                |i, s| {
                    tests.push(i);
                    s[0].lt_scalar(8.)
                },
                |_, s| {
                    Ok(vec![
                        s[0].add(&one)?,
                        s[1].narrow(0, 1, s[1].shape()[0] - 1)?,
                    ])
                },
            )?;
            // The last window tried to narrow a row to length zero. That
            // invalid body isn't reached. No predicate is repeated at a seam.
            let t = gpu.transfer_stats().since(before);
            assert_eq!(
                (steps, t.downloaded_bytes, t.waits, t.submissions),
                (7, 24, 3, 3)
            );
            assert_eq!(tests, (0..=8).collect::<Vec<_>>());
            assert_eq!(out[0].to_cpu()?.item()?, 8.);
            assert_eq!(out[1].shape(), &[2, 3]);
            assert_eq!(out[1].to_cpu()?.data(), vec![5.; 6]);
            let go = |n: usize, stop| {
                gpu.device_dynamic_while(
                    &[&one],
                    Some(n),
                    |_, s| s[0].lt_scalar(stop),
                    |_, s| Ok(vec![s[0].add(&one)?]),
                )
            };
            assert_eq!(go(0, 0.)?.1, 0);
            assert!(go(0, 2.).is_err());
            assert_eq!(go(18, 19.)?.1, 18);
            assert!(go(17, 19.).is_err());
            let shape = |stop| {
                gpu.device_dynamic_while(
                    &[&one],
                    None,
                    |i, s| {
                        if i == 2 {
                            return Err(xiyiml::Error::InvalidShape(
                                "invalid future condition".into(),
                            ));
                        }
                        s[0].lt_scalar(stop)
                    },
                    |_, s| Ok(vec![s[0].add(&one)?]),
                )
            };
            assert_eq!(shape(2.)?.1, 1);
            assert!(shape(3.).is_err());
            let bad = gpu.$upload(&Tensor::full(&[], 0.5, $ty)?)?;
            assert!(
                gpu.device_dynamic_while(
                    &[&one],
                    DeviceLoop::chunked(2),
                    |i, _| Ok(if i == 3 { bad.clone() } else { one.clone() }),
                    |_, s| Ok(s.to_vec())
                )
                .is_err()
            );
            assert!(
                gpu.device_dynamic_while(
                    &[&one],
                    DeviceLoop::chunked(0),
                    |_, s| s[0].lt_scalar(0.),
                    |_, s| Ok(s.to_vec())
                )
                .is_err()
            );
            assert!(
                gpu.device_dynamic_while(
                    &[&one],
                    None,
                    |_, s| s[0].lt_scalar(2.),
                    |_, _| Ok(Vec::new())
                )
                .is_err()
            );

            // Fixed-shape loops and branches support guarded storage copies too.
            let data = one.concat(&one, 0)?;
            let (out, n) = gpu
                .device_while(
                    &[&data],
                    3,
                    |s| s[0].narrow(0, 0, 1)?.lt_scalar(3.),
                    |s| {
                        let a = s[0].narrow(0, 0, 1)?.add(&one)?;
                        Ok(vec![a.concat(&a, 0)?])
                    },
                )?
                .finish()?;
            assert_eq!(n, 2);
            assert_eq!(out[0].to_cpu()?.data(), vec![3.; 2]);
            let (out, _) = gpu
                .device_cond(&one, || out[0].narrow(0, 1, 1), || data.narrow(0, 0, 1))?
                .finish()?;
            assert_eq!(out[0].to_cpu()?.item()?, 3.);
        }};
    }
    case!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn streamed_vjp_selects_one_real_seed_and_accumulates_across_chunks() -> Result<()> {
    use xiyiml::nn::ForwardGraph;
    use xiyiml_gpu::DeviceLoop;
    let gpu = Gpu::new()?;
    let grow = ForwardGraph::build(|g, x| g.concat(x, x, 0))?;
    macro_rules! case {
        ($ty:expr,$upload:ident,$bind_graph:ident,$method:ident) => {{
            let one = gpu.$upload(&Tensor::full(&[1, 1], 1., $ty)?)?;
            let graph = Device::Gpu(&gpu).$bind_graph(&grow)?;
            let mut seeds = 0;
            let before = gpu.transfer_stats();
            let (g, n) = graph.$method(
                &[&one],
                None,
                |_, s| s[0].sum()?.lt_scalar(32.),
                |s| {
                    seeds += 1;
                    assert_eq!(s[0].shape(), &[32, 1]);
                    Ok(vec![s[0].scale(2.)?])
                },
            )?;
            let t = gpu.transfer_stats().since(before);
            assert_eq!((n, seeds), (5, 1));
            assert_eq!((t.downloaded_bytes, t.waits, t.submissions), (24, 3, 4));
            assert_eq!(g.outputs[0].shape(), &[32, 1]);
            assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 64.);
            assert!(
                graph
                    .$method(
                        &[&one],
                        None,
                        |_, s| s[0].sum()?.lt_scalar(8.),
                        |_| Ok(vec![one.clone()])
                    )
                    .is_err()
            );
            let layer = Linear::new(1, 1, true, &mut Rng::new(101))?;
            layer.to_dtype($ty)?;
            layer.weight.assign(&[2.])?;
            layer.bias.as_ref().unwrap().assign(&[1.])?;
            let graph = Device::Gpu(&gpu).bind(&layer)?;
            let run = |limit, stop| {
                graph.$method(
                    &[&one],
                    DeviceLoop::chunked(2).with_limit(limit),
                    |_, s| s[0].lt_scalar(stop),
                    |_| Ok(vec![one.clone()]),
                )
            };
            for limit in [4, 20] {
                let (g, n) = run(limit, 16.)?;
                assert_eq!(n, 4);
                assert_eq!(g.outputs[0].to_cpu()?.item()?, 31.);
                assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 16.);
                for (slot, id) in g.parameters.iter().zip(graph.parameter_ids()) {
                    assert_eq!(
                        slot.as_ref().unwrap().to_cpu()?.item()?,
                        if id == layer.weight.id() { 49. } else { 15. }
                    );
                }
            }
            assert!(run(3, 16.).is_err());
            let (g, n) = run(20, 0.)?;
            assert_eq!(n, 0);
            assert!(g.parameters.iter().all(Option::is_none));
            assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 1.);
        }};
    }
    case!(DType::F32, upload, bind_graph, device_while_vjp);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64, bind_graph_f64, device_while_vjp_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn unbounded_loop_can_pause_resume_and_cancel_at_block_boundaries() -> Result<()> {
    use xiyiml_gpu::DeviceLoop;
    let gpu = Gpu::new()?;
    let start = gpu.upload(&Tensor::full(&[1], 0., DType::F32)?)?;
    let one = gpu.upload(&Tensor::full(&[1], 1., DType::F32)?)?;
    let build = |stop: f32, policy| {
        gpu.bind_device_loop(
            &[&start],
            policy,
            |s| s[0].lt_scalar(stop),
            |s| Ok(vec![s[0].add(&one)?]),
        )
    };
    let before = gpu.transfer_stats();
    let mut run = build(9., DeviceLoop::adaptive(2, 4))?;
    assert_eq!(run.steps(), 0);
    assert!(gpu.batch(|| run.advance()).is_err());
    assert!(!run.advance()?);
    assert_eq!(run.steps(), 2);
    assert!(!run.advance()?);
    assert_eq!(run.steps(), 6);
    assert!(run.advance()?);
    assert!(run.advance()?);
    let (state, steps) = run.finish()?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.submissions, stats.waits, stats.downloaded_bytes),
        (3, 3, 24)
    );
    assert_eq!(steps, 9);
    assert_eq!(state[0].to_cpu()?.data(), [9.]);
    assert_eq!(start.to_cpu()?.data(), [0.]);
    let mut run = build(3., DeviceLoop::chunked(2).with_limit(2))?;
    assert!(run.advance().is_err());
    let before = gpu.transfer_stats();
    assert!(run.finish().is_err());
    assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
    assert_eq!(
        build(0., DeviceLoop::chunked(2).with_limit(0))?.finish()?.1,
        0
    );
    let mut endless = gpu.bind_device_loop(
        &[&start],
        DeviceLoop::chunked(2),
        |_| Ok(one.clone()),
        |s| Ok(vec![s[0].add(&one)?]),
    )?;
    assert!(!endless.advance()?);
    let before = gpu.transfer_stats();
    drop(endless);
    assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
    Ok(())
}
