use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
};
use xiyiml_gpu::{Device, DeviceLoop, Gpu, GpuRows};

#[test]
#[ignore = "requires Vulkan"]
fn exact_selection_sizes_only_live_payload_and_checks_the_budget() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($ty:expr, $upload:ident) => {{
            let a = gpu.$upload(&Tensor::new_with_dtype(vec![3., -1., 4.], [3], $ty)?)?;
            let first = GpuRows::new(&a)?;
            let b = gpu.$upload(&Tensor::full(&[129, 2], 7., $ty)?)?;
            let second = GpuRows::new(&b)?;
            let none = gpu.$upload(&Tensor::full(&[3], 0., $ty)?)?;
            let mut mask = vec![0.; 129];
            mask[128] = 1.;
            let keep = gpu.$upload(&Tensor::new_with_dtype(mask, [129], $ty)?)?;
            let requests = [(&first, &a), (&first, &none), (&second, &keep)];
            let before = gpu.transfer_stats();
            assert!(GpuRows::filter_exact_many(&requests[..0], None)?.is_empty());
            let selected = GpuRows::filter_exact_many(&requests, Some(3))?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.submissions, stats.waits, stats.downloaded_bytes),
                (2, 1, 12)
            );
            let [Some(left), None, Some(right)] = selected.as_slice() else {
                panic!("expected two nonempty results with an empty selection between them");
            };
            assert_eq!(left.to_cpu()?.data(), [3., 4.]);
            assert_eq!(right.shape(), [1, 2]);
            assert_eq!(right.to_cpu()?.data(), [7., 7.]);
            let before = gpu.transfer_stats();
            assert!(GpuRows::filter_exact_many(&requests, Some(2)).is_err());
            assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
            let before = gpu.transfer_stats();
            assert!(GpuRows::filter_exact_many(&[requests[0], (&second, &none)], None).is_err());
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);

            let before = gpu.transfer_stats();
            let full = GpuRows::materialize_many(&[&first, &second], Some(132))?;
            assert_eq!(full[0].as_ref().unwrap().shape(), [3]);
            assert!(GpuRows::materialize_many(&[&first, &second], Some(131)).is_err());
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
            let (left, empty, right) = gpu.batch(|| {
                Ok((
                    first.filter(&a)?,
                    first.filter(&none)?,
                    second.filter(&keep)?,
                ))
            })?;
            let inputs = [&left, &first, &empty, &right];
            let before = gpu.transfer_stats();
            assert!(GpuRows::to_cpu_many(&inputs[..0])?.is_empty());
            let host = GpuRows::to_cpu_many(&inputs)?;
            let stats = gpu.transfer_stats().since(before);
            let width = if $ty == DType::F64 { 8 } else { 4 };
            assert_eq!(
                (stats.waits, stats.submissions, stats.downloaded_bytes),
                (1, 1, 12 + (3 + 3 + 3 + 129 * 2) * width)
            );
            assert_eq!(host[0].data(), [3., 4.]);
            assert_eq!(host[1].data(), [3., -1., 4.]);
            assert_eq!(host[2].shape(), [0]);
            assert_eq!(host[3].shape(), [1, 2]);
            assert_eq!(host[3].data(), [7., 7.]);
            assert!(host.iter().all(|t| t.dtype() == $ty));
            let before = gpu.transfer_stats();
            assert!(GpuRows::materialize_many(&inputs[..0], None)?.is_empty());
            let outputs = GpuRows::materialize_many(&inputs, Some(6))?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.waits, stats.submissions, stats.downloaded_bytes),
                (1, 2, 12)
            );
            let [Some(x), Some(y), None, Some(z)] = outputs.as_slice() else {
                panic!("materialization must preserve empty rows and input order");
            };
            assert_eq!(x.to_cpu()?.data(), [3., 4.]);
            assert_eq!(y.to_cpu()?.data(), [3., -1., 4.]);
            assert_eq!(z.to_cpu()?.data(), [7., 7.]);
            let before = gpu.transfer_stats();
            assert!(GpuRows::materialize_many(&inputs, Some(5)).is_err());
            assert_eq!(gpu.transfer_stats().since(before).submissions, 1);

            for n in [1, 128, 129, 257] {
                let data = (1..=n * 2).map(|i| i as f64).collect::<Vec<_>>();
                let x = gpu.$upload(&Tensor::new_with_dtype(data.clone(), [n, 2], $ty)?)?;
                let rows = GpuRows::new(&x)?;
                let mut mask = vec![0.; n];
                mask[0] = 1.;
                mask[n - 1] = 1.;
                let scores = gpu.$upload(&Tensor::new_with_dtype(mask, [n], $ty)?)?;
                let keep = n.min(2);
                let before = gpu.transfer_stats();
                let exact = rows.filter_exact(&scores, Some(keep))?.unwrap();
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.submissions, stats.waits, stats.downloaded_bytes),
                    (2, 1, 4)
                );
                assert_eq!(exact.shape(), [keep, 2]);
                let mut expected = data[..2].to_vec();
                if n > 1 {
                    expected.extend_from_slice(&data[2 * n - 2..]);
                }
                assert_eq!(exact.to_cpu()?.data(), expected);
                let before = gpu.transfer_stats();
                assert!(rows.filter_exact(&scores, Some(keep - 1)).is_err());
                assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
                let filtered = rows.filter(&scores)?;
                let all = gpu.$upload(&Tensor::full(&[n], 1., $ty)?)?;
                assert_eq!(
                    filtered.filter_exact(&all, None)?.unwrap().to_cpu()?.data(),
                    expected
                );
                let none = gpu.$upload(&Tensor::full(&[n], 0., $ty)?)?;
                assert!(filtered.filter_exact(&none, Some(0))?.is_none());
                assert!(
                    gpu.bind_replay(|| rows.filter_exact(&scores, None))
                        .is_err()
                );
            }
        }};
    }
    case!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn compact_replay_uses_a_shared_schedule_and_obeys_the_final_partial_block() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 5., 3.], vec![3])?)?;
    let delta = gpu.upload(&Tensor::full(&[3], -1., DType::F32)?)?;
    let rows = GpuRows::new(&x)?;
    let run = |schedule| {
        rows.device_until_with(
            schedule,
            |r| r.more_than(1),
            |v| {
                let next = v.add(&delta)?;
                Ok((next.clone(), next))
            },
        )
    };
    for (chunk, waits) in [(2, 2), (32, 1)] {
        let before = gpu.transfer_stats();
        assert_eq!(rows.row_count()?, 3);
        let (out, n) = run(DeviceLoop::chunked(chunk).with_limit(3))?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (n, stats.waits, stats.downloaded_bytes),
            (3, waits, 8 * waits)
        );
        let before = gpu.transfer_stats();
        assert_eq!(out.to_cpu()?.data(), [2.]);
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (stats.waits, stats.submissions, stats.downloaded_bytes),
            (1, 1, 16)
        );
    }
    assert!(run(DeviceLoop::chunked(2).with_limit(2)).is_err());
    assert_eq!(rows.to_cpu()?.data(), [1., 5., 3.]);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn stable_rank_replay_and_pullback_handle_more_than_128_blocks() -> Result<()> {
    let gpu = Gpu::new()?;
    // A partial last workgroup and a second level with over 128 entries.
    let n = 17_011;
    let values = (0..n * 3).map(|v| v as f64 + 0.25).collect::<Vec<_>>();
    let upstream = values.iter().rev().copied().collect::<Vec<_>>();
    let scores = (0..n)
        .map(|i| {
            [
                1.,
                -1.,
                -0.,
                0.,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                0.25,
            ][i % 8]
        })
        .collect::<Vec<_>>();
    macro_rules! case {
        ($ty:expr,$upload:ident) => {{
            let matrix =
                |data: &[f64]| gpu.$upload(&Tensor::new_with_dtype(data.to_vec(), [n, 3], $ty)?);
            let mask =
                |data: &[f64]| gpu.$upload(&Tensor::new_with_dtype(data.to_vec(), [n], $ty)?);
            let x = matrix(&values)?;
            let rows = GpuRows::new(&x)?;
            let dy = matrix(&upstream)?;
            let mut keep = mask(&scores)?;
            let all = mask(&vec![1.; n])?;
            let mut plan = gpu.bind_replay(|| {
                let filtered = rows.filter(&keep)?;
                let more = filtered.more_than(2)?;
                let grad = rows.filter_vjp(&keep, &dy)?;
                Ok((filtered, more, grad))
            })?;
            for flags in [&scores, &vec![1.; n], &vec![0.; n], &scores] {
                keep.copy_(&mask(flags)?)?;
                let before = gpu.transfer_stats();
                let (filtered, more, grad) = plan.run_steps(2)?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.submissions, stats.downloaded_bytes, stats.waits),
                    (1, 0, 0)
                );
                let mut selected = Vec::new();
                let mut expected = vec![0.; n * 3];
                for (i, &score) in flags.iter().enumerate() {
                    if score > 0. {
                        let start = selected.len();
                        selected.extend_from_slice(&values[3 * i..3 * i + 3]);
                        expected[3 * i..3 * i + 3].copy_from_slice(&upstream[start..start + 3]);
                    }
                }
                let count = selected.len() / 3;
                assert_eq!(filtered.capacity(), n);
                let before = gpu.transfer_stats();
                assert_eq!(filtered.row_count()?, count);
                assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 4);
                assert_eq!(more.to_cpu()?.item()?, f64::from(count > 2));
                let before = gpu.transfer_stats();
                let dense = filtered.to_cpu()?;
                let stats = gpu.transfer_stats().since(before);
                let width = if $ty == DType::F64 { 8 } else { 4 };
                let waits = if count == 0 { 1 } else { 2 };
                assert_eq!((stats.waits, stats.submissions), (waits, waits));
                assert_eq!(stats.downloaded_bytes, 4 + selected.len() as u64 * width);
                assert_eq!(dense.shape(), [count, 3]);
                assert_eq!(dense.dtype(), $ty);
                assert!(dense.data().iter().eq(&selected));
                // Replayed counts can grow, shrink to zero and grow again.
                let before = gpu.transfer_stats();
                let both = GpuRows::to_cpu_many(&[filtered, filtered])?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!((stats.waits, stats.submissions), (waits, waits));
                assert_eq!(
                    stats.downloaded_bytes,
                    8 + 2 * selected.len() as u64 * width
                );
                for t in both {
                    assert_eq!(t.shape(), [count, 3]);
                    assert_eq!(t.dtype(), $ty);
                    assert!(t.data().iter().eq(&selected));
                }
                assert!(grad.to_cpu()?.data().iter().eq(&expected));
                selected.resize(n * 3, 0.);
                assert!(filtered.padded().to_cpu()?.data().iter().eq(&selected));
                assert_eq!(filtered.filter(&all)?.row_count()?, count);
                assert_eq!(filtered.materialize()?.is_none(), count == 0);
            }
            assert!(rows.filter(&x).is_err());
            assert!(rows.filter_vjp(&keep, &keep).is_err());
            assert!(GpuRows::new(&gpu.$upload(&Tensor::full(&[], 1., $ty)?)?).is_err());
            assert_eq!(rows.more_than(usize::MAX)?.to_cpu()?.item()?, 0.);
        }};
    }
    case!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn active_counts_control_graph_execution_and_reverse_scatter() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($ty:expr,$upload:ident,$forward:ident,$vjp:ident) => {{
            let x = gpu.$upload(&Tensor::new_with_dtype(
                vec![0., 2.25, 3.75, 3.5, 5.],
                [5, 1],
                $ty,
            )?)?;
            let seed = gpu.$upload(&Tensor::full(&[5, 1], 1., $ty)?)?;
            let layer = Linear::new(1, 1, true, &mut Rng::new(3))?;
            layer.to_dtype($ty)?;
            layer.weight.assign(&[2.])?;
            layer.bias.as_ref().unwrap().assign(&[-4.])?;
            let runner = Device::Gpu(&gpu).bind(&layer)?;
            let rows = GpuRows::new(&x)?;
            let before = gpu.transfer_stats();
            let (out, steps) = rows.device_while(
                6,
                |_, r| r.more_than(1),
                |_, v| {
                    let y = runner.$forward(&[v])?.remove(0);
                    Ok((y.clone(), y))
                },
            )?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (steps, stats.submissions, stats.downloaded_bytes),
                (4, 1, 8)
            );
            assert_eq!(out.to_cpu()?.data(), vec![20.]);
            // Across two full windows plus one step the physical shape stays
            // fixed, but each window reuses the on-device selection buffers.
            let countdown = gpu.$upload(&Tensor::new_with_dtype(
                vec![4., 33., 65., 57., 1.],
                [5, 1],
                $ty,
            )?)?;
            let ready = GpuRows::new(&countdown)?;
            let decrement = seed.scale(-1.)?;
            let before = gpu.transfer_stats();
            let (empty, n) = ready.device_until(
                |r| r.more_than(0),
                |v| {
                    let y = v.add(&decrement)?;
                    Ok((y.clone(), y))
                },
            )?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((n, stats.downloaded_bytes, stats.submissions), (65, 24, 3));
            assert_eq!(empty.row_count()?, 0);
            let before = gpu.transfer_stats();
            let dense = empty.to_cpu()?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(dense.shape(), [0, 1]);
            assert_eq!(dense.dtype(), $ty);
            assert_eq!((stats.waits, stats.submissions), (1, 1));
            assert_eq!(empty.padded().to_cpu()?.data(), vec![0.; 5]);

            let run = |schedule: DeviceLoop, target| {
                runner.$vjp(
                    &x,
                    schedule,
                    |_, r| r.more_than(target),
                    |out| Ok(out.clone()),
                    |_| Ok(seed.clone()),
                )
            };
            // Only the final input survives. dy is one even on the padded
            // rows, so a missing inverse permutation affects both gradients.
            for (schedule, reads, submissions) in [
                (DeviceLoop::from(6), 1, 1),
                (DeviceLoop::chunked(2).with_limit(4), 2, 3),
                (DeviceLoop::from(None), 1, 2),
            ] {
                let before = gpu.transfer_stats();
                let (g, n) = run(schedule, 1)?;
                let t = gpu.transfer_stats().since(before);
                assert_eq!(
                    (n, t.waits, t.downloaded_bytes, t.submissions),
                    (4, reads, reads * 8, submissions)
                );
                assert_eq!(g.output.to_cpu()?.data(), vec![20.]);
                assert_eq!(g.input.unwrap().to_cpu()?.data(), vec![0., 0., 0., 0., 16.]);
                for (grad, id) in g.parameters.iter().zip(runner.parameter_ids()) {
                    assert_eq!(
                        grad.as_ref().unwrap().to_cpu()?.item()?,
                        if id == layer.weight.id() { 92. } else { 15. }
                    );
                }
            }
            let (g, n) = run(DeviceLoop::from(Some(0)), 5)?;
            assert_eq!(n, 0);
            assert_eq!(g.output.row_count()?, 5);
            assert_eq!(g.input.unwrap().to_cpu()?.data(), vec![1.; 5]);
            assert!(g.parameters.iter().all(Option::is_none));
            assert!(run(DeviceLoop::from(Some(3)), 1).is_err());
            let (g, n) = runner.$vjp(
                &x,
                None,
                |_, r| r.more_than(0),
                |out| out.scale(0.),
                |_| Ok(seed.clone()),
            )?;
            assert_eq!(n, 1);
            assert_eq!(g.output.to_cpu()?.shape(), [0, 1]);
            assert_eq!(g.input.unwrap().to_cpu()?.data(), vec![0.; 5]);
            assert!(
                g.parameters
                    .iter()
                    .all(|t| t.as_ref().unwrap().to_cpu().unwrap().item().unwrap() == 0.)
            );
        }};
    }
    case!(DType::F32, upload, forward_resident, device_rows_vjp);
    if gpu.supports_cable_f64() {
        case!(
            DType::F64,
            upload_f64,
            forward_resident_f64,
            device_rows_vjp_f64
        );
    }
    Ok(())
}
