use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module},
    random::Rng,
};
use xiyiml_gpu::{
    Device, DeviceLoop, Gpu, LoopEdit, LoopRoute,
    LoopSlot::{Output, State},
};

#[test]
#[ignore = "requires hardware Vulkan"]
fn duplicate_inputs_skip_paths_and_dropped_states() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($dt:expr,$upload:ident,$eager:ident,$device:ident) => {{
            let layer = Linear::new(1, 1, true, &mut Rng::new(8))?;
            layer.to_dtype($dt)?;
            layer.weight.assign(&[2.])?;
            layer.bias.as_ref().unwrap().assign(&[1.])?;
            let g = ForwardGraph::build_multi(2, |g, x| {
                let sum = g.add(x[0], x[1])?;
                Ok(vec![g.apply(sum, &layer)?])
            })?;
            let runner = Device::Gpu(&gpu).bind_graph(&g)?;
            let one = gpu.$upload(&Tensor::full(&[1, 1], 1., $dt)?)?;
            let dead = gpu.$upload(&Tensor::full(&[1, 1], -3., $dt)?)?;
            let initial = [&one, &dead];
            let route = |i| match i {
                0 => LoopRoute::new([0, 0]).output(0).output(0).state(0),
                1 => LoopRoute::new([0, 1]).output(0).state(2),
                2 => LoopRoute::new([0, 1]),
                _ => LoopRoute::new([0, 0]).output(0).state(0),
            };
            for mode in 0..3 {
                let before = gpu.transfer_stats();
                let (grad, steps) = if mode == 0 {
                    runner.$eager(
                        &initial,
                        Some(3),
                        |i, s| {
                            assert_eq!(s.len(), [2, 3, 2, 1][i]);
                            Ok((s[0].to_cpu()?.item()? < 40.).then(|| route(i)))
                        },
                        |s| Ok(vec![one.clone(); s.len()]),
                    )?
                } else {
                    let policy = if mode == 1 {
                        DeviceLoop::from(4usize)
                    } else {
                        DeviceLoop::chunked(1).with_limit(3)
                    };
                    runner.$device(
                        &initial,
                        policy,
                        |_, s| s[0].lt_scalar(40.),
                        |i, _| Ok(route(i)),
                        |s| Ok(vec![one.clone(); s.len()]),
                    )?
                };
                let stats = gpu.transfer_stats().since(before);
                if mode == 1 {
                    assert_eq!(
                        (stats.downloaded_bytes, stats.waits, stats.submissions),
                        (8, 1, 1)
                    );
                } else if mode == 2 {
                    assert_eq!(
                        (stats.downloaded_bytes, stats.waits, stats.submissions),
                        (24, 3, 4)
                    );
                }
                assert_eq!(steps, 3);
                assert_eq!(grad.outputs.len(), 1);
                assert_eq!(grad.outputs[0].to_cpu()?.item()?, 45.);
                assert_eq!(grad.inputs.len(), 2);
                assert_eq!(grad.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 34.);
                assert!(grad.inputs[1].is_none());
                for (v, id) in grad.parameters.iter().zip(runner.parameter_ids()) {
                    assert_eq!(
                        v.as_ref().unwrap().to_cpu()?.item()?,
                        if id == layer.weight.id() { 58. } else { 11. }
                    );
                }
            }
            let (z, n) = runner.$device(
                &[&one],
                0,
                |_, s| s[0].lt_scalar(1.),
                |_, _| unreachable!(),
                |s| Ok(s.to_vec()),
            )?;
            assert_eq!(n, 0);
            assert_eq!(z.inputs[0].as_ref().unwrap().to_cpu()?.item()?, 1.);
            assert!(z.parameters.iter().all(Option::is_none));
            for route in [
                LoopRoute::new([2, 0]),
                LoopRoute::new([0]),
                LoopRoute::new([0, 0]).output(1),
            ] {
                assert!(
                    runner
                        .$eager(
                            &initial,
                            Some(1),
                            |_, _| Ok(Some(route.clone())),
                            |_| unreachable!()
                        )
                        .is_err()
                );
            }
        }};
    }
    case!(
        DType::F32,
        upload,
        routed_while_vjp,
        device_routed_while_vjp
    );
    if gpu.supports_cable_f64() {
        case!(
            DType::F64,
            upload_f64,
            routed_while_vjp_f64,
            device_routed_while_vjp_f64
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn prefix_device_mask_splits_gradients_before_undoing_crops() -> Result<()> {
    let gpu = Gpu::new()?;
    let g = ForwardGraph::build(|g, x| g.add(x, x))?;
    macro_rules! case {
        ($dt:expr,$upload:ident,$bind:ident,$vjp:ident,$small:expr) => {{
            let runner = Device::Gpu(&gpu).$bind(&g)?;
            let x = gpu.$upload(&Tensor::full(&[6, 2], 3., $dt)?)?;
            let y = gpu.$upload(&Tensor::full(&[4, 2], 7., $dt)?)?;
            let mask = gpu.$upload(&Tensor::new_with_dtype(
                vec![$small, -0., f64::NAN, f64::INFINITY],
                vec![4],
                $dt,
            )?)?;
            let seed = gpu.$upload(&Tensor::full(&[4, 2], 1., $dt)?)?;
            let before = gpu.transfer_stats();
            let (r, n) = runner.$vjp(
                &[&x, &y, &mask],
                1,
                |_, s| s[0].sum()?.lt_scalar(45.),
                |_, s| {
                    Ok(LoopRoute::new([0])
                        .edit(
                            0,
                            LoopEdit::Narrow {
                                axis: 0,
                                start: 1,
                                len: 4,
                            },
                        )?
                        .select(s[2].clone(), Output(0), State(1)))
                },
                |s| {
                    Ok(if s.len() == 1 {
                        vec![seed.clone()]
                    } else {
                        s.to_vec()
                    })
                },
            )?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.downloaded_bytes, stats.waits, stats.submissions),
                (8, 1, 1)
            );
            assert_eq!(n, 1);
            assert_eq!(
                r.outputs[0].to_cpu()?.data(),
                vec![6., 6., 7., 7., 7., 7., 6., 6.]
            );
            assert_eq!(
                r.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                vec![0., 0., 2., 2., 0., 0., 0., 0., 2., 2., 0., 0.]
            );
            assert_eq!(
                r.inputs[1].as_ref().unwrap().to_cpu()?.data(),
                vec![0., 0., 1., 1., 1., 1., 0., 0.]
            );
            assert!(r.inputs[2].is_none());
        }};
    }
    case!(
        DType::F32,
        upload,
        bind_graph,
        device_routed_while_vjp,
        1e-30
    );
    if gpu.supports_cable_f64() {
        case!(
            DType::F64,
            upload_f64,
            bind_graph_f64,
            device_routed_while_vjp_f64,
            1e-300
        );
    }
    Ok(())
}
