use xiyiml::{DType, Result, Tensor, nn::ForwardGraph};
use xiyiml_gpu::{Device, Gpu, GpuRows, GpuWindow, LoopRoute};

#[test]
#[ignore = "requires hardware Vulkan"]
fn exact_window_storage_tracks_growth_and_rejects_overflow_before_copying() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! check {
        ($dtype:expr,$upload:ident) => {{
            let vector = |v: Vec<f64>| {
                let len = v.len();
                gpu.$upload(&Tensor::new_with_dtype(v, [len], $dtype)?)
            };
            let x = vector((1..=12).map(f64::from).collect())?.reshape(&[3, 4])?;
            let y = vector((1..=512).map(f64::from).collect())?;
            let start = vector(vec![0., 1.])?;
            let mut size = vector(vec![1., 2.])?;
            let mut tail = vector(vec![0.])?;
            let mut replay = gpu.bind_replay(|| {
                Ok((
                    GpuWindow::new(&x, &start, &size)?,
                    GpuWindow::prefix(&y, &tail)?,
                ))
            })?;
            let reshape_a = GpuRows::new(&vector(vec![-1., 2.])?)?;
            let reshape_b = GpuRows::new(&vector(vec![-1.])?)?;
            let mut snapshots = Vec::new();
            for (height, count) in [(1, 0), (3, 257), (0, 0), (0, 5)] {
                size.copy_(&vector(vec![height as f64, 2.])?)?;
                tail.copy_(&vector(vec![count as f64])?)?;
                let (a, b) = replay.run()?;
                let windows = [a, b, a];
                let part = &[2., 3., 6., 7., 10., 11.][..height * 2];
                // The rank-one header leaves the following F64 vector
                // four bytes off alignment. Only metadata is downloaded.
                let requests = [(b, &reshape_b), (a, &reshape_a)];
                let before = gpu.transfer_stats();
                let exact =
                    GpuWindow::materialize_as_many(&requests, Some(height * 2 + count as usize))?;
                let s = gpu.transfer_stats().since(before);
                let width = if $dtype == DType::F64 { 8 } else { 4 };
                assert_eq!((s.waits, s.downloaded_bytes), (1, 12 + 3 * width));
                assert_eq!(exact[0].is_none(), count == 0);
                assert_eq!(exact[1].is_none(), height == 0);
                if let Some(v) = &exact[1] {
                    assert_eq!(v.shape(), [height, 2]);
                    snapshots.push((v.clone(), part.to_vec()));
                }
                let mut expected = part.to_vec();
                expected.extend((1..=count).map(f64::from));
                expected.extend_from_slice(part);
                let before = gpu.transfer_stats();
                let packed = GpuWindow::flatten_exact(&windows)?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.downloaded_bytes, stats.uploaded_bytes, stats.waits),
                    (4, 0, 1)
                );
                assert_eq!(stats.submissions, if expected.is_empty() { 1 } else { 2 });
                let before = gpu.transfer_stats();
                let bounded = GpuWindow::flatten_exact_with_limit(&windows, expected.len())?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.downloaded_bytes, stats.uploaded_bytes, stats.waits),
                    (8, 0, 1)
                );
                if expected.is_empty() {
                    assert!(packed.is_none() && bounded.is_none());
                    continue;
                }
                let packed = packed.unwrap();
                assert_eq!(packed.shape(), &[expected.len()]);
                assert_eq!(packed.to_cpu()?.data(), expected);
                assert_eq!(bounded.unwrap().to_cpu()?.data(), expected);
                let before = gpu.transfer_stats();
                assert!(GpuWindow::flatten_exact_with_limit(&windows, expected.len() - 1).is_err());
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.submissions, stats.downloaded_bytes, stats.waits),
                    (1, 8, 1)
                );
                let grads = GpuWindow::flatten_many_vjp(&windows, &packed)?;
                let mut dx = vec![0.; 12];
                for row in 0..height {
                    dx[row * 4 + 1..row * 4 + 3].copy_from_slice(&part[2 * row..2 * row + 2]);
                }
                assert_eq!(grads[0].to_cpu()?.data(), dx);
                assert_eq!(grads[2].to_cpu()?.data(), dx);
                assert!(gpu.batch(|| GpuWindow::flatten_exact(&windows)).is_err());
            }
            for (snapshot, expected) in snapshots {
                assert_eq!(snapshot.to_cpu()?.data(), expected);
            }
        }};
    }
    assert!(GpuWindow::flatten_exact(&[] as &[&GpuWindow]).is_err());
    check!(DType::F32, upload);
    if gpu.supports_cable_f64() {
        check!(DType::F64, upload_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn windows_share_live_storage_and_replay_indirect_copies_and_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! check {
        ($dtype:expr,$upload:ident) => {{
            let vector = |v: Vec<f64>| {
                let len = v.len();
                gpu.$upload(&Tensor::new_with_dtype(v, [len], $dtype)?)
            };
            let x = vector((1..=6).map(f64::from).collect())?.reshape(&[2, 3])?;
            let y = vector(vec![10., 20., 30., 40.])?;
            let start = vector(vec![0., 1.])?;
            let mut size = vector(vec![2., 2.])?;
            let mut n = vector(vec![4.])?;
            let dy = vector((1..=5).map(f64::from).collect())?;
            let mut replay = gpu.bind_replay(|| {
                let a = GpuWindow::new(&x, &start, &size)?;
                let b = GpuWindow::prefix(&y, &n)?;
                let pair = [&a, &b];
                let (packed, truncated) = GpuWindow::flatten_prefix(&pair, 5)?;
                let gradients = GpuWindow::flatten_many_vjp(&pair, &dy)?;
                let all = GpuWindow::flatten_many(&pair)?;
                Ok((packed, truncated, gradients, all))
            })?;
            for (height, width, tail) in [(2, 2, 4), (1, 1, 4), (0, 2, 1), (0, 0, 0), (2, 1, 4)] {
                size.copy_(&vector(vec![height as f64, width as f64])?)?;
                n.copy_(&vector(vec![tail as f64])?)?;
                let before = gpu.transfer_stats();
                let (packed, truncated, gradients, all) = replay.run_steps(2)?;
                let s = gpu.transfer_stats().since(before);
                assert_eq!(
                    (s.submissions, s.uploaded_bytes, s.downloaded_bytes, s.waits),
                    (1, 0, 0, 0)
                );
                let mut expected = vec![];
                let mut dx = vec![0.; 6];
                for i in 0..height {
                    for j in 0..width {
                        let k = i * 3 + j + 1;
                        expected.push((k + 1) as f64);
                        dx[k] = expected.len() as f64;
                    }
                }
                let mut dy_expected = vec![0.; 4];
                for (j, grad) in dy_expected.iter_mut().take(tail).enumerate() {
                    expected.push((j + 1) as f64 * 10.);
                    if expected.len() <= 5 {
                        *grad = expected.len() as f64;
                    }
                }
                assert_eq!(all.capacity(), 10);
                assert_eq!(all.to_cpu()?.data(), expected);
                assert_eq!(truncated.to_cpu()?.item()?, f64::from(expected.len() > 5));
                expected.truncate(5);
                assert_eq!(packed.to_cpu()?.data(), expected);
                expected.resize(5, 0.);
                assert_eq!(packed.padded().to_cpu()?.data(), expected);
                assert_eq!(gradients[0].to_cpu()?.data(), dx);
                assert_eq!(gradients[1].to_cpu()?.data(), dy_expected);
            }
            let wide = vector((1..=261).map(f64::from).collect())?;
            let w = GpuWindow::prefix(&wide, &vector(vec![257.])?)?;
            let triple = [&w, &w, &w];
            let (packed, flag) = GpuWindow::flatten_prefix(&triple, 258)?;
            let mut expected: Vec<_> = (1..=257).map(f64::from).collect();
            expected.push(1.);
            assert_eq!(packed.to_cpu()?.data(), expected);
            assert_eq!(flag.to_cpu()?.item()?, 1.);
            let grads = GpuWindow::flatten_many_vjp(&triple, packed.padded())?;
            assert_eq!(grads[2].to_cpu()?.data(), vec![0.; 261]);
            assert!(GpuWindow::flatten_prefix(&triple, 0).is_err());
            assert!(GpuWindow::flatten_many_vjp(&triple, &x).is_err());
            assert!(GpuWindow::flatten_many_vjp(&[], &dy).is_err());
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
fn multidimensional_windows_replay_pack_and_scatter_on_device() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! check {
        ($dtype:expr,$upload:ident) => {{
            let make = |v: Vec<f64>, shape: &[usize]| {
                gpu.$upload(&Tensor::new_with_dtype(v, shape, $dtype)?)
            };
            let a = |v: [f64; 3]| make(v.to_vec(), &[3]);
            let x = make((0..24).map(f64::from).collect(), &[2, 3, 4])?;
            let dy = make((1..=24).map(f64::from).collect(), &[2, 3, 4])?;
            let mut start = a([1.9, 1., 1.])?;
            let mut len = a([1., 2.5, 2.])?;
            let mut replay = gpu.bind_replay(|| {
                let y = GpuWindow::new(&x, &start, &len)?;
                let flat = y.flatten()?;
                let cond = y.more_than(1, 1)?;
                let dx = y.vjp(&dy)?;
                let dx2 = y.flatten_vjp(&dy.reshape(&[24])?)?;
                Ok((y, flat, cond, dx, dx2))
            })?;
            for (starts, lengths, dims) in [
                ([1.9, 1., 1.], [1., 2.5, 2.], [1, 2, 2]),
                ([0., -0., 0.], [f64::INFINITY; 3], [2, 3, 4]),
                ([0., 0., 0.], [1., f64::NAN, 1.], [1, 0, 1]),
                ([-1., 1., 3.], [3., 7., 9.], [2, 2, 1]),
                ([0., f64::INFINITY, 1.], [1., 1., 2.], [1, 0, 2]),
            ] {
                start.copy_(&a(starts)?)?;
                len.copy_(&a(lengths)?)?;
                let before = gpu.transfer_stats();
                let (w, packed, cond, grad, flat_grad) = replay.run_steps(2)?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.submissions, stats.downloaded_bytes, stats.waits),
                    (1, 0, 0)
                );
                let stats = gpu.transfer_stats();
                assert_eq!(w.shape()?, dims);
                assert_eq!(gpu.transfer_stats().since(stats).downloaded_bytes, 12);
                assert_eq!(cond.to_cpu()?.item()?, f64::from(dims[1] > 1));
                let mut dense = vec![];
                let mut padded = vec![0.; 24];
                let mut grad_padded = vec![0.; 24];
                let mut grad_compact = vec![0.; 24];
                for z in 0..dims[0] {
                    for r in 0..dims[1] {
                        for c in 0..dims[2] {
                            let src = (z + starts[0] as usize) * 12
                                + (r + starts[1] as usize) * 4
                                + c
                                + starts[2] as usize;
                            let dst = z * 12 + r * 4 + c;
                            dense.push(src as f64);
                            padded[dst] = src as f64;
                            grad_padded[src] = (dst + 1) as f64;
                            grad_compact[src] = dense.len() as f64;
                        }
                    }
                }
                assert_eq!(grad.to_cpu()?.data(), grad_padded);
                assert_eq!(flat_grad.to_cpu()?.data(), grad_compact);
                assert_eq!(w.padded().to_cpu()?.data(), padded);
                let before = gpu.transfer_stats();
                let host = w.to_cpu()?;
                let after = gpu.transfer_stats().since(before);
                assert_eq!((after.waits, after.submissions), (1, 1));
                assert_eq!(host.shape(), dims);
                assert_eq!(host.data(), dense);
                let before = gpu.transfer_stats();
                let direct = GpuWindow::crop_exact(&x, &start, &len)?;
                let s = gpu.transfer_stats().since(before);
                assert_eq!((s.waits, s.downloaded_bytes, s.uploaded_bytes), (1, 12, 0));
                assert_eq!(s.submissions, if dense.is_empty() { 1 } else { 2 });
                assert_eq!(direct.is_none(), dense.is_empty());
                if let Some(direct) = direct {
                    assert_eq!(direct.shape(), dims);
                    assert_eq!(direct.to_cpu()?.data(), dense);
                }
                assert_eq!(w.materialize()?.is_none(), dense.is_empty());
                assert_eq!(packed.to_cpu()?.data(), dense);
                dense.resize(24, 0.);
                assert_eq!(packed.padded().to_cpu()?.data(), dense);
            }
            assert!(GpuWindow::prefix(&x, &x).is_err());
            let w = GpuWindow::prefix(&x, &a([1., 1., 2.])?)?;
            assert_eq!(w.to_cpu()?.data(), [0., 1.]);
            let dense = GpuWindow::prefix_exact(&x, &a([1., 2., 2.])?)?.unwrap();
            assert_eq!(dense.to_cpu()?.data(), [0., 1., 4., 5.]);
            let start3 = a([1., 1., 1.])?;
            let len3 = a([4., 1., 2.])?;
            let empty = a([1., 0., 2.])?;
            let vector = x.reshape(&[24])?;
            let len1 = make(vec![3.], &[1])?;
            let inputs = [
                (&x, Some(&start3), &len3),
                (&x, None, &empty),
                (&vector, None, &len1),
            ];
            let before = gpu.transfer_stats();
            assert!(GpuWindow::crop_exact_many(&inputs[..0], None)?.is_empty());
            let crops = GpuWindow::crop_exact_many(&inputs, Some(5))?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.waits, stats.submissions, stats.downloaded_bytes),
                (1, 2, 28)
            );
            let [Some(crop), None, Some(prefix)] = crops.as_slice() else {
                panic!("empty crops must preserve their position");
            };
            assert_eq!(crop.shape(), [1, 1, 2]);
            assert_eq!(crop.to_cpu()?.data(), [17., 18.]);
            assert_eq!(prefix.to_cpu()?.data(), [0., 1., 2.]);
            let before = gpu.transfer_stats();
            assert!(GpuWindow::crop_exact_many(&inputs, Some(4)).is_err());
            assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
            let before = gpu.transfer_stats();
            assert!(GpuWindow::crop_exact_many(&[inputs[0], (&x, None, &len1)], None).is_err());
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
            assert!(
                gpu.batch(|| GpuWindow::crop_exact(&x, &start, &len))
                    .is_err()
            );
            assert!(w.vjp(&len).is_err());
            assert!(w.flatten_vjp(&dy).is_err());
            assert!(w.more_than(3, 0).is_err());
            let big = make((0..32768).map(f64::from).collect(), &[128, 256])?;
            let start = make(vec![1., 5.], &[2])?;
            let size = make(vec![2., 2.], &[2])?;
            let big_window = GpuWindow::new(&big, &start, &size)?;
            let before = gpu.transfer_stats();
            assert_eq!(big_window.to_cpu()?.data(), [261., 262., 517., 518.]);
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.waits, stats.submissions), (2, 2));
            assert_eq!(
                stats.downloaded_bytes,
                if $dtype == DType::F32 { 24 } else { 40 }
            );
            // Exercise two static uniform chunks with no fixed maximum rank.
            let deep = x.reshape(&[vec![1; 60], vec![3, 8]].concat())?;
            let shape = make([vec![1.; 60], vec![2., 2.]].concat(), &[62])?;
            assert_eq!(
                GpuWindow::prefix(&deep, &shape)?
                    .flatten()?
                    .to_cpu()?
                    .data(),
                [0., 1., 8., 9.]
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
fn changing_offsets_cross_step_gradients_read_only_loop_status() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! check {
        ($dtype:expr,$upload:ident,$bind:ident,$vjp:ident) => {{
            let graph = ForwardGraph::build(|g, x| g.add(x, x))?;
            let runner = Device::Gpu(&gpu).$bind(&graph)?;
            let x = gpu.$upload(&Tensor::new_with_dtype(vec![0., 1., 2., 4.], [4], $dtype)?)?;
            let seed = gpu.$upload(&Tensor::full(&[4], 1., $dtype)?)?;
            let before = gpu.transfer_stats();
            let (grad, n) = runner.$vjp(
                &[&x],
                3,
                |_, s| s[0].sum()?.lt_scalar(16.),
                |_, s| {
                    let sum = s[0].sum()?;
                    LoopRoute::new([0]).window(0, sum.scale(0.15)?, sum.scale(0.5)?)
                },
                |_| Ok(vec![seed.clone()]),
            )?;
            let t = gpu.transfer_stats().since(before);
            assert_eq!(
                (n, t.downloaded_bytes, t.submissions, t.waits),
                (2, 8, 1, 1)
            );
            assert_eq!(grad.outputs[0].to_cpu()?.data(), [16., 0., 0., 0.]);
            assert_eq!(
                grad.inputs[0].as_ref().unwrap().to_cpu()?.data(),
                [0., 0., 0., 4.]
            );
            assert!(LoopRoute::new([0]).window(1, seed.clone(), seed).is_err());
        }};
    }
    check!(DType::F32, upload, bind_graph, device_routed_while_vjp);
    if gpu.supports_cable_f64() {
        check!(
            DType::F64,
            upload_f64,
            bind_graph_f64,
            device_routed_while_vjp_f64
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn one_wait_for_mixed_window_batches_and_runtime_rank() -> Result<()> {
    let gpu = Gpu::new()?;
    let tensor = |v: Vec<f64>| {
        let len = v.len();
        gpu.upload(&Tensor::new_with_dtype(v, [len], DType::F32)?)
    };
    let input = tensor((0..12).map(f64::from).collect())?.reshape(&[3, 4])?;
    let prefix = GpuWindow::prefix(&input, &tensor(vec![2., 4.])?)?;
    let middle = GpuWindow::new(&input, &tensor(vec![1., 1.])?, &tensor(vec![2., 2.])?)?;
    let empty = GpuWindow::prefix(&input, &tensor(vec![0., 2.])?)?;
    let before = gpu.transfer_stats();
    assert!(gpu.window_shapes(&[], &[])?.is_empty());
    assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
    let all = [&prefix, &empty, &middle];
    assert_eq!(
        gpu.window_shapes(&all, &[])?,
        [vec![2, 4], vec![0, 2], vec![2, 2]]
    );
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.waits, stats.downloaded_bytes, stats.uploaded_bytes),
        (1, 24, 0)
    );
    let before = gpu.transfer_stats();
    let (live, other) = gpu.materialize_windows(&all, &[])?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (
            stats.waits,
            stats.submissions,
            stats.downloaded_bytes,
            stats.uploaded_bytes
        ),
        (1, 2, 24, 0)
    );
    assert!(other.is_empty());
    assert_eq!(live[0].as_ref().unwrap().shape(), &[2, 4]);
    assert_eq!(
        live[0].as_ref().unwrap().to_cpu()?.data(),
        (0..8).map(f64::from).collect::<Vec<_>>()
    );
    assert!(live[1].is_none());
    assert_eq!(
        live[2].as_ref().unwrap().to_cpu()?.data(),
        [5., 6., 9., 10.]
    );
    assert!(gpu.batch(|| gpu.window_shapes(&all, &[])).is_err());
    let shape = GpuRows::new(&tensor(vec![2., -1., 2.])?)?;
    for (flags, expected) in [
        (vec![0., 1., 0.], vec![4]),
        (vec![1., 1., 0.], vec![2, 2]),
        (vec![1.; 3], vec![2, 1, 2]),
    ] {
        let dims = shape.filter(&tensor(flags)?)?;
        let before = gpu.transfer_stats();
        let dense = middle.materialize_as(&dims)?.unwrap();
        let s = gpu.transfer_stats().since(before);
        assert_eq!((s.waits, s.downloaded_bytes, s.uploaded_bytes), (1, 24, 0));
        assert_eq!(dense.shape(), expected);
        assert_eq!(dense.to_cpu()?.data(), [5., 6., 9., 10.]);
    }
    let scalar = GpuWindow::prefix(&input, &tensor(vec![1., 1.])?)?;
    let none = shape.filter(&tensor(vec![0.; 3])?)?;
    let flat = shape.filter(&tensor(vec![0., 1., 0.])?)?;
    let requests = [
        (&prefix, &shape),
        (&empty, &shape),
        (&middle, &flat),
        (&scalar, &none),
    ];
    let before = gpu.transfer_stats();
    assert!(GpuWindow::materialize_as_many(&requests[..0], None)?.is_empty());
    let live = GpuWindow::materialize_as_many(&requests, Some(13))?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.waits, stats.submissions, stats.downloaded_bytes),
        (1, 2, 88)
    );
    assert_eq!(live[0].as_ref().unwrap().shape(), [2, 2, 2]);
    assert!(live[1].is_none());
    let four = live[2].as_ref().unwrap();
    assert_eq!(four.shape(), [4]);
    assert_eq!(four.to_cpu()?.data(), [5., 6., 9., 10.]);
    assert!(live[3].as_ref().unwrap().shape().is_empty());
    let before = gpu.transfer_stats();
    assert!(GpuWindow::materialize_as_many(&requests, Some(12)).is_err());
    assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
    let before = gpu.transfer_stats();
    assert!(GpuWindow::materialize_as_many(&[requests[0], (&middle, &none)], None).is_err());
    assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
    assert!(
        gpu.batch(|| GpuWindow::materialize_as_many(&requests, None))
            .is_err()
    );
    assert!(scalar.materialize_as(&none)?.unwrap().shape().is_empty());
    assert!(middle.materialize_as(&none).is_err());
    assert!(empty.materialize_as(&shape)?.is_none());
    for bad in [
        vec![0., -1.],
        vec![2.5],
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![-1., -1.],
        vec![3., -1.],
        vec![3.],
        vec![-2.],
        vec![1e9; 4],
    ] {
        assert!(
            middle
                .materialize_as(&GpuRows::new(&tensor(bad)?)?)
                .is_err()
        );
    }
    assert!(middle.materialize_as(&GpuRows::new(&input)?).is_err());
    if gpu.supports_cable_f64() {
        let x = gpu.upload_f64(&Tensor::new(vec![1., 2., 3.], [3])?)?;
        let len = gpu.upload_f64(&Tensor::new(vec![2.], [1])?)?;
        let b = GpuWindow::prefix(&x, &len)?;
        let before = gpu.transfer_stats();
        let (left, right) = gpu.materialize_windows(&[&middle], &[&b])?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                stats.waits,
                stats.submissions,
                stats.downloaded_bytes,
                stats.uploaded_bytes
            ),
            (1, 2, 12, 0)
        );
        assert_eq!(
            left[0].as_ref().unwrap().to_cpu()?.data(),
            [5., 6., 9., 10.]
        );
        assert_eq!(right[0].as_ref().unwrap().to_cpu()?.data(), [1., 2.]);
        let dims = GpuRows::new(&gpu.upload_f64(&Tensor::new(vec![-1.], [1])?)?)?;
        assert_eq!(middle.materialize_as(&dims)?.unwrap().shape(), &[4]);
        let dims = GpuRows::new(&tensor(vec![2., 1.])?)?;
        assert_eq!(b.materialize_as(&dims)?.unwrap().shape(), &[2, 1]);
    }
    Ok(())
}
