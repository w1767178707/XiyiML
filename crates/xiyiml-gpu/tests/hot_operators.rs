use xiyiml::{
    DType, Result, Tensor,
    nn::{self, functional as f},
};
use xiyiml_gpu::{Device, Gpu, InplaceMode};

fn data(shape: &[usize], ty: DType, mul: usize) -> Result<Tensor> {
    Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i: usize| ((i * mul % 71) as f64 - 35.) * 0.07)
            .collect(),
        shape,
        ty,
    )
}

fn close(value: &Tensor, expected: &Tensor) {
    assert_eq!(value.shape(), expected.shape());
    let tol = if value.dtype() == DType::F32 {
        3e-5
    } else {
        2e-11
    };
    for (i, (&a, b)) in value.data().iter().zip(expected.data()).enumerate() {
        assert!(
            (a - b).abs() < tol * (1. + b.abs()),
            "index {i}, {a} vs {b}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn normalized_rows_preserve_strides_and_tail_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! case {
        ($ty:expr,$upload:ident) => {{
            for n in [31, 32, 129, 256, 257, 513] {
                for stride in [1, 3] {
                    let x = data(&[5, n, stride], $ty, 17)?;
                    x.set_requires_grad(true)?;
                    let seed = data(&x.shape(), $ty, 23)?;
                    let a = gpu.$upload(&x)?;
                    let dy = gpu.$upload(&seed)?;
                    for log in [false, true] {
                        let y = if log {
                            f::log_softmax(&x, 1)?
                        } else {
                            f::softmax(&x, 1)?
                        };
                        let dx = y.gradients(std::slice::from_ref(&x), Some(&seed), false)?;
                        let out = if log {
                            a.log_softmax(1)?
                        } else {
                            a.softmax(1)?
                        };
                        let grad = if log {
                            out.log_softmax_vjp(1, &dy)?
                        } else {
                            out.softmax_vjp(1, &dy)?
                        };
                        close(&out.to_cpu()?, &y);
                        close(&grad.to_cpu()?, &dx[0]);
                    }
                }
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
#[ignore = "requires hardware Vulkan"]
fn activation_and_pooling_match_cpu_and_shared_writes_reach_aliases() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    macro_rules! case {
        ($ty:expr,$upload:ident,$bind:ident) => {{
            let input = data(&[3, 5, 34, 38], $ty, 19)?;
            let mut x = gpu.$upload(&input)?;
            let alias = x.clone();
            x.leaky_relu_(0.125)?;
            close(&alias.to_cpu()?, &f::leaky_relu(&input, 0.125)?);
            x.elu_(1.5)?;
            close(
                &alias.to_cpu()?,
                &f::elu(&f::leaky_relu(&input, 0.125)?, 1.5)?,
            );
            macro_rules! check {
                ($m:expr,$shape:expr) => {{
                    let layer = $m;
                    let seed = data($shape, $ty, 11)?;
                    let expected = Device::Cpu.bind(&layer)?.vjp(&[&input], &[&seed])?;
                    let actual = Device::Gpu(&gpu).$bind(&layer)?.vjp(&[&input], &[&seed])?;
                    close(&actual.outputs[0], &expected.outputs[0]);
                    close(
                        actual.inputs[0].as_ref().unwrap(),
                        expected.inputs[0].as_ref().unwrap(),
                    );
                }};
            }
            check!(nn::Gelu, &input.shape());
            check!(nn::MaxPool2d::new([2; 2], [2; 2], [0; 2])?, &[3, 5, 17, 19]);
            check!(nn::AvgPool2d::new([2; 2], [2; 2], [0; 2])?, &[3, 5, 17, 19]);
        }};
    }
    case!(DType::F32, upload, bind);
    if gpu.supports_cable_f64() {
        case!(DType::F64, upload_f64, bind_f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn host_readback_and_repeated_dispatches_keep_one_submission() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    for dtype in [DType::F32, DType::F64] {
        if dtype == DType::F64 && !gpu.supports_cable_f64() {
            continue;
        }
        let x = data(&[3, 7], dtype, 5)?;
        let dy = data(&[3, 7], dtype, 9)?;
        let model = nn::Relu;
        let runner = if dtype == DType::F32 {
            Device::Gpu(&gpu).bind(&model)?
        } else {
            Device::Gpu(&gpu).bind_f64(&model)?
        };
        let before = gpu.transfer_stats();
        let g = runner.vjp(&[&x], &[&dy])?;
        let used = gpu.transfer_stats().since(before);
        assert_eq!((used.submissions, used.waits), (1, 1));
        let cpu = Device::Cpu.bind(&model)?.vjp(&[&x], &[&dy])?;
        macro_rules! repeated {
            ($upload:ident, $forward:ident) => {{
                let input = gpu.$upload(&x)?;
                let before = gpu.transfer_stats();
                let outputs = gpu.compute_host_multi(|| {
                    let v = runner.$forward(&[&input])?;
                    Ok(vec![v[0].clone(), v[0].clone()])
                })?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!((stats.submissions, stats.waits), (1, 1));
                assert_eq!(outputs.len(), 2);
                for output in outputs {
                    assert_eq!(output.dtype(), dtype);
                    close(&output, &cpu.outputs[0]);
                }
            }};
        }
        if dtype == DType::F32 {
            repeated!(upload, forward_resident);
        } else {
            repeated!(upload_f64, forward_resident_f64);
        }
        close(&g.outputs[0], &cpu.outputs[0]);
        close(
            g.inputs[0].as_ref().unwrap(),
            cpu.inputs[0].as_ref().unwrap(),
        );
        let before = gpu.transfer_stats();
        close(&runner.forward_multi(&[&x])?[0], &cpu.outputs[0]);
        assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
    }
    let mut x = gpu.upload(&Tensor::full(&[31], -64., DType::F32)?)?;
    let handle = x.clone();
    let mut program = gpu.bind_replay(|| x.leaky_relu_(0.5))?;
    let before = gpu.transfer_stats();
    program.run_steps(6)?;
    assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
    assert_eq!(handle.to_cpu()?.data(), vec![-1.; 31]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn view_segments_skip_submissions_and_replays_batch_writes() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    let layer = nn::Unflatten::new(1, vec![3, -1])?;
    macro_rules! view {
        ($ty:expr,$upload:ident,$bind:ident,$forward:ident) => {{
            let t = data(&[4, 12], $ty, 5)?;
            let x = gpu.$upload(&t)?;
            let r = Device::Gpu(&gpu).$bind(&layer)?;
            let id = Device::Gpu(&gpu).$bind(&nn::Identity)?;
            let before = gpu.transfer_stats();
            let alias = id.$forward(&[&x])?;
            let result = r.$forward(&[&alias[0]])?;
            assert_eq!(result[0].shape(), &[4, 3, 4]);
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
            close(&result[0].to_cpu()?, &t.reshape(&[4, 3, 4])?);
        }};
    }
    view!(DType::F32, upload, bind, forward_resident);
    if gpu.supports_cable_f64() {
        view!(DType::F64, upload_f64, bind_f64, forward_resident_f64);
    }
    let mut a = gpu.upload(&Tensor::full(&[17], -64., DType::F32)?)?;
    let handle = a.clone();
    let mut mul = gpu.bind_replay(|| a.leaky_relu_(0.5))?;
    let mut read = gpu.bind_replay(|| handle.scale(3.))?;
    let before = gpu.transfer_stats();
    assert!(
        gpu.batch(|| {
            mul.enqueue(2)?;
            read.enqueue(0)?;
            Ok(())
        })
        .is_err()
    );
    assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
    let result = gpu.batch(|| {
        mul.enqueue(3)?;
        let value = read.enqueue(1)?.clone();
        mul.enqueue(1)?;
        Ok(value)
    })?;
    assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
    assert_eq!(result.to_cpu()?.data(), vec![-24.; 17]);
    assert_eq!(handle.to_cpu()?.data(), vec![-4.; 17]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan"]
fn streaming_defers_submissions_without_freezing_iterations() -> Result<()> {
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    macro_rules! check {
        ($ty:expr,$upload:ident) => {{
            let constant = |v| gpu.$upload(&Tensor::full(&[3, 4], v, $ty)?);
            let x = constant(2.)?;
            let y = constant(3.)?;
            let z = constant(5.)?;
            let mut change = constant(-64.)?;
            let alias = change.clone();
            let mut scale = gpu.bind_replay(|| x.scale(4.))?;
            let mut held = None;
            let mut tail = None;
            let before = gpu.transfer_stats();
            gpu.stream(7, 3, |i| {
                assert_eq!(gpu.transfer_stats().since(before).submissions, i as u64 / 3);
                let input = if i % 2 == 0 { &z } else { &y };
                let result = x.sub(input)?;
                if i == 1 {
                    held = Some(result.reshape(&[12])?);
                }
                let a = scale.run()?;
                tail = Some(a.add(input)?);
                Ok(())
            })?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.submissions, stats.downloaded_bytes, stats.waits),
                (3, 0, 0)
            );
            assert_eq!(held.unwrap().to_cpu()?.data(), vec![-1.; 12]);
            assert_eq!(tail.unwrap().to_cpu()?.data(), vec![13.; 12]);
            assert!(gpu.stream(1, 0, |_| Ok(())).is_err());
            assert!(gpu.batch(|| gpu.stream(1, 1, |_| Ok(()))).is_err());
            assert!(gpu.bind_replay(|| scale.run().cloned()).is_err());
            let before = gpu.transfer_stats();
            gpu.stream(0, 3, |_| unreachable!())?;
            let failure = gpu.stream(5, 2, |i| {
                change.leaky_relu_(0.5)?;
                if i == 3 {
                    x.to_cpu()?;
                }
                Ok(())
            });
            assert!(failure.is_err());
            assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
            assert_eq!(alias.to_cpu()?.data(), vec![-16.; 12]);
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
fn automatic_submissions_flush_on_reads_and_preserve_replay_order() -> Result<()> {
    let gpu = Gpu::new()?
        .with_submission_batch_size(3)?
        .with_inplace_mode(InplaceMode::Shared);
    assert!(gpu.clone().with_submission_batch_size(2).is_err());
    assert!(gpu.clone().with_submission_batch_size(0).is_err());
    macro_rules! check {
        ($ty:expr,$upload:ident) => {{
            let mut change = gpu.$upload(&Tensor::full(&[12], -64., $ty)?)?;
            let alias = change.clone();
            let mut rewrite = gpu.bind_replay(|| change.leaky_relu_(0.5))?;
            let before = gpu.transfer_stats();
            rewrite.run()?;
            let held = alias.scale(3.)?;
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
            rewrite.run()?;
            assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
            rewrite.run_steps(2)?;
            assert_eq!(alias.to_cpu()?.data(), vec![-4.; 12]);
            assert_eq!(held.to_cpu()?.data(), vec![-96.; 12]);
            let before = gpu.transfer_stats();
            rewrite.run()?;
            assert!(
                gpu.batch(|| {
                    rewrite.run()?;
                    rewrite.run_steps(0)?;
                    Ok(())
                })
                .is_err()
            );
            assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
            gpu.flush();
            gpu.flush();
            assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
            gpu.stream(3, 2, |_| rewrite.run().map(|_| ()))?;
            let out = alias.scale(2.)?;
            gpu.synchronize()?;
            assert_eq!(gpu.transfer_stats().since(before).submissions, 4);
            assert_eq!(out.to_cpu()?.data(), vec![-0.5; 12]);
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
fn host_rebinding_does_not_overtake_queued_work() -> Result<()> {
    let gpu = Gpu::new()?.with_submission_batch_size(16)?;
    let input = Tensor::full(&[8], 2., DType::F32)?;
    let mut f = gpu.bind_compute_host(&[&input], |xs| Ok(vec![xs[0].scale(3.)?]))?;
    f.replay()?;
    let first = f.snapshot(0)?;
    f.write_input(0, &Tensor::full(&[8], 4., DType::F32)?)?;
    f.replay()?;
    let second = f.snapshot(0)?;
    gpu.clear_operation_cache();
    assert_eq!(first.to_cpu()?.data(), vec![6.; 8]);
    assert_eq!(second.to_cpu()?.data(), vec![12.; 8]);
    Ok(())
}
