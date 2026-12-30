use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module},
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu, LoopEdit};

#[test]
#[ignore = "requires hardware Vulkan"]
fn eager_decisions_and_body_can_read_back_and_change_state_arity() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($dt:expr, $upload:ident, $width:expr) => {{
            let data = gpu.$upload(&Tensor::full(&[6, 1], 1., $dt)?)?;
            let before = gpu.transfer_stats();
            let mut seen = Vec::new();
            let (end, n) = gpu.eager_while(
                &[&data],
                Some(2),
                |_, s| {
                    seen.push(s.len());
                    Ok((s[0].shape()[0] > 2).then_some(s[0].shape()[0]))
                },
                |_, s, rows| {
                    // Read a reduction inside the actual body. These operations
                    // cannot run inside a replayable capture.
                    let v = gpu.compute_scalars(|| {
                        let sum = s[0].sum()?;
                        Ok(vec![sum.scale(0.5)?, sum])
                    })?;
                    assert_eq!(v[1], rows as f64);
                    let mut out = s.to_vec();
                    out[0] = s[0].narrow(0, 0, v[0].ceil() as usize)?;
                    out.push(s[0].clone());
                    Ok(out)
                },
            )?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.waits, stats.downloaded_bytes, stats.submissions),
                (2, 4 * $width, 4)
            );
            assert_eq!(seen, [1, 2, 3]);
            assert_eq!(n, 2);
            assert_eq!(end[0].shape(), &[2, 1]);
            assert_eq!(end[2].shape(), &[3, 1]);
            assert!(gpu.compute_scalars(|| Ok(vec![data.clone()])).is_err());
            assert!(
                gpu.eager_while(
                    &[&data],
                    Some(0),
                    |_, _| Ok(Some(())),
                    |_, _, _| unreachable!()
                )
                .is_err()
            );
            assert!(
                gpu.eager_while(&[&data], None, |_, _| Ok(Some(())), |_, _, _| Ok(vec![]))
                    .is_err()
            );
            assert!(
                gpu.batch(|| gpu.eager_while(
                    &[&data],
                    None,
                    |_, _| Ok(None::<()>),
                    |_, _, _| unreachable!()
                ))
                .is_err()
            );
        }};
    }
    case!(DType::F32, upload, 4);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64, 8);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn edited_multi_state_gradients_follow_only_the_executed_shapes() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($dt:expr, $upload:ident, $vjp:ident, $width:expr) => {{
            let layer = Linear::new(1, 1, true, &mut Rng::new(1))?;
            layer.to_dtype($dt)?;
            layer.weight.assign(&[2.])?;
            layer.bias.as_ref().unwrap().assign(&[1.])?;
            let graph = ForwardGraph::build_multi(2, |g, x| {
                Ok(vec![g.apply(x[0], &layer)?, g.add(x[1], x[1])?])
            })?;
            let runner = Device::Gpu(&gpu).bind_graph(&graph)?;
            let x = gpu.$upload(&Tensor::new_with_dtype(
                vec![1., 2., 3., 4.],
                vec![4, 1],
                $dt,
            )?)?;
            let y = gpu.$upload(&Tensor::full(&[1, 2], 1., $dt)?)?;
            let before = gpu.transfer_stats();
            let mut decisions = Vec::new();
            let (g, n) = runner.$vjp(
                &[&x, &y],
                Some(2),
                |_, state| {
                    let totals =
                        gpu.compute_scalars(|| Ok(vec![state[0].sum()?, state[1].sum()?]))?;
                    decisions.push(totals.clone());
                    let len = totals[1] as usize;
                    Ok(if totals[0] > 20. {
                        None
                    } else if len < state[0].shape()[0] {
                        Some(vec![
                            LoopEdit::Narrow {
                                axis: 0,
                                start: 1,
                                len,
                            },
                            LoopEdit::Reshape(vec![2, 1]),
                        ])
                    } else {
                        Some(vec![LoopEdit::Resize { axis: 0, len }, LoopEdit::Keep])
                    })
                },
                |s| Ok(s.to_vec()),
            )?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.waits, stats.downloaded_bytes), (3, 6 * $width));
            assert_eq!(n, 2);
            assert_eq!(decisions, [vec![10., 2.], vec![12., 4.], vec![28., 8.]]);
            assert_eq!(g.outputs[0].to_cpu()?.data(), vec![11., 15., 1., 1.]);
            assert_eq!(g.outputs[1].shape(), &[2, 1]);
            assert_eq!(
                g.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                vec![0., 44., 60., 0.]
            );
            let dy = g.inputs[1].as_ref().unwrap();
            assert_eq!(dy.shape(), y.shape());
            assert_eq!(dy.to_cpu()?.data(), vec![16.; 2]);
            for (slot, id) in g.parameters.iter().zip(runner.parameter_ids()) {
                assert_eq!(
                    slot.as_ref().unwrap().to_cpu()?.item()?,
                    if id == layer.weight.id() { 294. } else { 80. }
                );
            }
            let (zero, n) = runner.$vjp(&[&x, &y], Some(0), |_, _| Ok(None), |s| Ok(s.to_vec()))?;
            assert_eq!(n, 0);
            assert!(zero.parameters.iter().all(Option::is_none));
            assert_eq!(
                zero.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                x.to_cpu()?.data()
            );
            for edits in [
                vec![],
                vec![LoopEdit::Resize { axis: 0, len: 0 }, LoopEdit::Keep],
                vec![
                    LoopEdit::Narrow {
                        axis: 0,
                        start: 2,
                        len: 3,
                    },
                    LoopEdit::Keep,
                ],
            ] {
                assert!(
                    runner
                        .$vjp(
                            &[&x, &y],
                            Some(1),
                            |_, _| Ok(Some(edits.clone())),
                            |_| unreachable!()
                        )
                        .is_err()
                );
            }
        }};
    }
    case!(DType::F32, upload, eager_while_vjp, 4);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64, eager_while_vjp_f64, 8);
    }
    Ok(())
}
