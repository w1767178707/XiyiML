use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, GpuSegments};

#[test]
#[ignore = "requires hardware Vulkan"]
fn exact_layouts_share_a_wait_and_enforce_one_total_row_budget() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! check {
        ($dtype:expr, $upload:ident) => {{
            let vector =
                |x: &[f64]| gpu.$upload(&Tensor::new_with_dtype(x.to_vec(), [x.len()], $dtype)?);
            let first = vector(&[2., 4.])?;
            let starts = vector(&[1., 3.])?;
            let none = vector(&[0.])?;
            let last = vector(&[1., 0., 1.])?;
            let requests = [
                (&first, 4, Some(&starts)),
                (&none, 8, None),
                (&last, 1, None),
            ];
            let before = gpu.transfer_stats();
            assert!(GpuSegments::exact_many(&requests[..0], None)?.is_empty());
            let plans = GpuSegments::exact_many(&requests, Some(5))?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.submissions, stats.waits, stats.downloaded_bytes),
                (1, 1, 12)
            );
            let [Some(left), None, Some(right)] = plans.as_slice() else {
                panic!("expected two nonempty plans with an empty one in between");
            };
            assert_eq!((left.capacity(), right.capacity()), (3, 2));
            let x = gpu.$upload(&Tensor::new_with_dtype(
                (1..=8).map(f64::from).collect(),
                [2, 4],
                $dtype,
            )?)?;
            let y = gpu.$upload(&Tensor::new_with_dtype(vec![7., 8., 9.], [3, 1], $dtype)?)?;
            let a = left.pack(&x)?;
            let b = right.pack(&y)?;
            let before = gpu.transfer_stats();
            assert_eq!(a.row_count()?, 3);
            assert_eq!(b.row_count()?, 2);
            let dense = a.materialize()?.unwrap();
            assert_eq!(gpu.transfer_stats().since(before).waits, 0);
            assert_eq!(dense.to_cpu()?.data(), [2., 3., 8.]);
            assert_eq!(b.to_cpu()?.data(), [7., 9.]);
            // The device also needs the corrected count. Filtering the exact
            // rows must discard the host's static knowledge of their length.
            assert_eq!(a.more_than(2)?.to_cpu()?.item()?, 1.);
            let filtered = a.filter(&vector(&[1., 0., 1.])?)?;
            assert_eq!(filtered.row_count()?, 2);
            assert_eq!(filtered.to_cpu()?.data(), [2., 8.]);
            assert_eq!(right.unpack(b.padded())?.to_cpu()?.data(), [7., 0., 9.]);
            assert!(GpuSegments::exact_many(&requests, Some(4)).is_err());
            assert!(GpuSegments::exact_many(&requests[1..2], Some(0))?[0].is_none());
            let invalid = [requests[0], (&last, 1, Some(&starts))];
            assert!(GpuSegments::exact_many(&invalid, None).is_err());
        }};
    }
    check!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        check!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn exact_segments_read_one_word_and_size_payloads_before_packing() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! check {
        ($dtype:expr, $upload:ident) => {{
            let vector =
                |x: [f64; 3]| gpu.$upload(&Tensor::new_with_dtype(x.to_vec(), [3], $dtype)?);
            let starts = vector([1., 0., 3.])?;
            let lengths = vector([2., 0., 9.])?;
            let before = gpu.transfer_stats();
            let plan = GpuSegments::exact(&lengths, 4, Some(&starts), Some(3))?.unwrap();
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.downloaded_bytes, stats.waits), (4, 1));
            assert_eq!(plan.capacity(), 3);
            assert_eq!(plan.truncated().to_cpu()?.item()?, 0.);

            let x = gpu.$upload(&Tensor::new_with_dtype(
                (1..=12).map(f64::from).collect(),
                [3, 4],
                $dtype,
            )?)?;
            let live = plan.pack(&x)?;
            assert_eq!(live.capacity(), 3);
            assert_eq!(live.row_count()?, 3);
            assert_eq!(live.padded().to_cpu()?.data(), [2., 3., 12.]);
            assert_eq!(
                plan.unpack(live.padded())?.to_cpu()?.data(),
                [0., 2., 3., 0., 0., 0., 0., 0., 0., 0., 0., 12.]
            );
            assert!(GpuSegments::exact(&lengths, 4, Some(&starts), Some(2)).is_err());
            assert!(GpuSegments::exact(&vector([0.; 3])?, 4, None, Some(0))?.is_none());
            let full = GpuSegments::exact(&vector([4.; 3])?, 4, None, None)?.unwrap();
            assert_eq!(full.capacity(), 12);
            assert_eq!(full.pack(&x)?.to_cpu()?.data(), x.to_cpu()?.data());
            assert!(
                gpu.bind_replay(|| GpuSegments::exact(&lengths, 4, None, None))
                    .is_err()
            );
        }};
    }
    check!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        check!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn segmented_replay_tracks_lengths_and_keeps_multichannel_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! check {
        ($dtype:expr, $upload:ident) => {{
            let bound =
                |x: [f64; 3]| gpu.$upload(&Tensor::new_with_dtype(x.to_vec(), [3], $dtype)?);
            let mut start = bound([0.; 3])?;
            let mut lengths = bound([4.; 3])?;
            let signal = if $dtype == DType::F64 { 1e-11 } else { 0. };
            let data: Vec<_> = (1..=24).map(|x| f64::from(x) + signal).collect();
            let x = gpu.$upload(&Tensor::new_with_dtype(data.clone(), [3, 4, 2], $dtype)?)?;
            let z = gpu.$upload(&Tensor::new_with_dtype(
                (1..=12).map(f64::from).collect(),
                [3, 4],
                $dtype,
            )?)?;
            let seed = gpu.$upload(&Tensor::new_with_dtype(
                (31..=40).map(f64::from).collect(),
                [5, 2],
                $dtype,
            )?)?;
            let mut replay = gpu.bind_replay(|| {
                let plan = GpuSegments::new(&lengths, 4, Some(&start), Some(5))?;
                let live = plan.pack(&x)?;
                let ids = plan.pack(&z)?;
                let dx = plan.unpack(&seed)?;
                Ok((live, ids, dx, plan.truncated().clone()))
            })?;
            let near = if $dtype == DType::F64 {
                1. - 1e-11
            } else {
                0.99
            };
            for (offsets, counts, rows, overflow) in [
                ([1., 0., 0.], [2., 4., 2.], vec![1, 2, 4, 5, 6], true),
                ([near, 1.5, 3.], [1., 0., f64::INFINITY], vec![0, 11], false),
                ([0., 1., 0.], [0., -1., f64::NAN], vec![], false),
                ([1., 4., 1.], [2.8, 3., 4.], vec![1, 2, 9, 10, 11], false),
            ] {
                start.copy_(&bound(offsets)?)?;
                lengths.copy_(&bound(counts)?)?;
                let before = gpu.transfer_stats();
                let (packed, ids, dx, truncated) = replay.run_steps(2)?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.submissions, stats.downloaded_bytes, stats.waits),
                    (1, 0, 0)
                );
                assert_eq!(packed.row_count()?, rows.len());
                assert_eq!(packed.capacity(), 5);
                assert_eq!(truncated.to_cpu()?.item()?, f64::from(overflow));
                let mut dense = vec![0.; 10];
                let mut grad = vec![0.; 24];
                let mut indices = vec![0.; 5];
                for (i, &row) in rows.iter().enumerate() {
                    indices[i] = (row + 1) as f64;
                    for j in 0..2 {
                        dense[2 * i + j] = data[2 * row + j];
                        grad[2 * row + j] = (31 + 2 * i + j) as f64;
                    }
                }
                assert_eq!(packed.padded().to_cpu()?.data(), dense);
                assert_eq!(ids.padded().to_cpu()?.data(), indices);
                assert_eq!(dx.to_cpu()?.data(), grad);
            }
        }};
    }
    check!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        check!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn segmented_ragged_batches_straddle_scan_lanes_and_guard_shapes() -> Result<()> {
    let gpu = Gpu::new()?;
    let batch = 259;
    let time = 131;
    let lengths = gpu.upload(&Tensor::from_f32_values(
        (0..batch)
            .map(|i| {
                if i == 129 || i == 258 {
                    time as f32
                } else {
                    0.
                }
            })
            .collect(),
        vec![batch],
    )?)?;
    let data: Vec<_> = (0..batch * time).map(|i| i as f32).collect();
    let x = gpu.upload(&Tensor::from_f32_values(data.clone(), vec![batch, time])?)?;
    let plan = GpuSegments::new(&lengths, time, None, Some(2 * time + 1))?;
    let out = plan.pack(&x)?;
    let mut expected = data[129 * time..130 * time].to_vec();
    expected.extend_from_slice(&data[258 * time..]);
    let expected: Vec<_> = expected.into_iter().map(f64::from).collect();
    assert_eq!(out.to_cpu()?.data(), expected);
    let mut seed = vec![1.; 2 * time];
    seed.push(f32::NAN);
    let dy = gpu.upload(&Tensor::from_f32_values(seed, vec![2 * time + 1])?)?;
    let dx = plan.unpack(&dy)?.to_cpu()?.data();
    for (i, v) in dx.iter().enumerate() {
        assert_eq!(*v, f64::from(matches!(i / time, 129 | 258)));
    }
    let full = GpuSegments::prefix(&lengths, time)?;
    assert_eq!(full.pack(&x)?.to_cpu()?.data(), expected);
    assert!(GpuSegments::prefix(&x, time).is_err());
    assert!(GpuSegments::prefix(&lengths, usize::MAX).is_err());
    assert!(GpuSegments::new(&lengths, time, None, Some(0)).is_err());
    assert!(GpuSegments::new(&lengths, time, Some(&dy), None).is_err());
    assert!(plan.pack(&lengths).is_err());
    assert!(plan.unpack(&lengths).is_err());
    Ok(())
}
