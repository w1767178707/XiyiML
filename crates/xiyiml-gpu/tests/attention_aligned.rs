use xiyiml::{
    Result, Tensor,
    nn::{self, AttentionOptions, SdpaBackend},
    random::Rng,
};
use xiyiml_gpu::Gpu;

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn aligned_gradients_preserve_mask_broadcast_and_gqa() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(1988);
    let mut input = |shape: Vec<usize>| {
        Tensor::from_f32_values(
            (0..shape.iter().product::<usize>())
                .map(|_| (rng.uniform() - 0.5) as f32)
                .collect(),
            shape,
        )
    };
    for (grouped, causal, masked) in [
        (true, true, false),
        (true, false, true),
        (false, false, false),
        (false, true, true),
    ] {
        let q = input(vec![1, 4, 96, 64])?;
        let k = input(vec![1, 2, 256, 64])?;
        let v = input(vec![1, 2, 256, 64])?;
        let (q, k, v) = if grouped {
            (q, k, v)
        } else {
            (q, input(vec![2, 1, 256, 64])?, input(vec![2, 1, 256, 64])?)
        };
        for t in [&q, &k, &v] {
            t.set_requires_grad(true)?;
        }
        let mask = masked.then(|| input(vec![1, 256])).transpose()?;
        let opts = AttentionOptions {
            enable_gqa: grouped,
            causal,
            causal_offset: if causal { -7 } else { 0 },
            scale: Some(-0.125),
        };
        let y = nn::with_sdpa_backend(SdpaBackend::Math, || {
            nn::scaled_dot_product_attention_with_options(&q, &k, &v, mask.as_ref(), opts, None)
        })?;
        let dy = input(y.shape())?;
        y.backward_with_grad(&dy.data())?;
        let (a, b, c, d) = (
            gpu.upload(&q)?,
            gpu.upload(&k)?,
            gpu.upload(&v)?,
            gpu.upload(&dy)?,
        );
        let grads = if let Some(mask) = mask {
            gpu.scaled_dot_product_attention_masked_backward(
                &a,
                &b,
                &c,
                &gpu.upload_attention_mask(&mask)?,
                &d,
                opts,
            )?
        } else {
            gpu.scaled_dot_product_attention_backward(&a, &b, &c, &d, opts)?
        };
        for (tensor, out) in [
            (&q, grads.grad_query),
            (&k, grads.grad_key),
            (&v, grads.grad_value),
        ] {
            assert_eq!(tensor.shape(), out.shape());
            for (expected, actual) in tensor.grad().unwrap().into_iter().zip(out.to_cpu()?.data()) {
                assert!(
                    (actual - expected).abs() < 2e-5 * (1. + expected.abs()),
                    "{expected} versus {actual}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn causal_tile_boundaries_and_partial_panels() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(19431);
    let mut input = |shape: Vec<usize>| {
        Tensor::from_f32_values(
            (0..shape.iter().product::<usize>())
                .map(|_| (rng.uniform() - 0.5) as f32)
                .collect(),
            shape,
        )
    };
    for (rows, keys, width, offset) in [
        (96, 256, 64, 0),
        (96, 256, 64, 15),
        (64, 320, 64, -32),
        (64, 1056, 64, 31),
        (48, 193, 12, -1),
        (47, 132, 12, 7),
        (17, 1025, 8, -1),
    ] {
        let q = input(vec![3, rows, width])?;
        let k = input(vec![3, keys, width])?;
        let v = input(vec![3, keys, width])?;
        let dy = input(vec![3, rows, width])?;
        for t in [&q, &k, &v] {
            t.set_requires_grad(true)?;
        }
        let opts = AttentionOptions {
            causal: true,
            causal_offset: offset,
            ..Default::default()
        };
        let y = nn::with_sdpa_backend(SdpaBackend::Math, || {
            nn::scaled_dot_product_attention_with_options(&q, &k, &v, None, opts, None)
        })?;
        y.backward_with_grad(&dy.data())?;
        let grads = gpu.scaled_dot_product_attention_backward(
            &gpu.upload(&q)?,
            &gpu.upload(&k)?,
            &gpu.upload(&v)?,
            &gpu.upload(&dy)?,
            opts,
        )?;
        for (tensor, out) in [
            (&q, grads.grad_query),
            (&k, grads.grad_key),
            (&v, grads.grad_value),
        ] {
            assert_eq!(tensor.shape(), out.shape());
            for (expected, actual) in tensor.grad().unwrap().into_iter().zip(out.to_cpu()?.data()) {
                assert!(
                    (actual - expected).abs() < 2e-5 * (1. + expected.abs()),
                    "{rows} x {keys} x {width} at {offset}, {expected} versus {actual}"
                );
            }
        }
    }
    Ok(())
}
