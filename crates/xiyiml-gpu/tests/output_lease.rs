use xiyiml::{
    Result, Tensor,
    nn::{self, InterpolationMode, Module},
};
use xiyiml_gpu::Gpu;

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
    for _ in 0..5 {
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
        (10, 0, 0, 0)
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
