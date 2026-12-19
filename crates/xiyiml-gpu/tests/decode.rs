use xiyiml::{
    Result, Tensor,
    nn::{self, AttentionOptions, SdpaBackend},
    no_grad,
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuKvCache, GpuTensor};

fn input(rng: &mut Rng, shape: [usize; 4]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|_| rng.normal() as f32)
            .collect(),
        shape.to_vec(),
    )
}

fn close(a: &GpuTensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    for (i, (x, y)) in a.to_cpu()?.data().into_iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() < 3e-5 * (1. + y.abs()),
            "element {i}: {x} != {y}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn chunked_mha_and_gqa_match_cpu_without_history_transfers() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(39);
    for (heads, kv, depth, width, scale) in [
        (3, 3, 7, 11, None),
        (6, 2, 19, 17, Some(0.53)),
        (4, 1, 64, 64, None),
        (2, 1, 9, 131, Some(0.)),
    ] {
        let n = 81;
        let q = input(&mut rng, [2, heads, n, depth])?;
        let k = input(&mut rng, [2, kv, n, depth])?;
        let v = input(&mut rng, [2, kv, n, width])?;
        let options = AttentionOptions {
            causal: true,
            scale,
            enable_gqa: heads != kv,
            ..Default::default()
        };
        let reference = no_grad(|| {
            nn::with_sdpa_backend(SdpaBackend::Math, || {
                nn::scaled_dot_product_attention_with_options(&q, &k, &v, None, options, None)
            })
        })?;
        let (q, k, v) = (gpu.upload(&q)?, gpu.upload(&k)?, gpu.upload(&v)?);
        let mut cache = GpuKvCache::new(&gpu, 2, kv, n + 17, depth, width)?;
        assert!(cache.is_empty());
        let mut output: Option<GpuTensor> = None;
        for count in [1, 3, 67, 5, 4, 1] {
            let chunk = |t: &GpuTensor| t.narrow(2, cache.len(), count);
            let (q, k, v) = (chunk(&q)?, chunk(&k)?, chunk(&v)?);
            let start = gpu.transfer_stats();
            let piece = cache.decode_scaled(&q, &k, &v, scale)?;
            let stats = gpu.transfer_stats().since(start);
            assert_eq!(
                (
                    stats.uploaded_bytes,
                    stats.downloaded_bytes,
                    stats.waits,
                    stats.submissions
                ),
                (0, 0, 0, 1)
            );
            output = Some(if let Some(prev) = output {
                prev.concat(&piece, 2)?
            } else {
                piece
            });
        }
        assert_eq!(cache.len(), n);
        close(&output.unwrap(), &reference)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn split_decode_matches_full_history_and_reuses_last_token() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(89);
    let n = 8195;
    let mut cache = GpuKvCache::new(&gpu, 1, 2, n, 33, 128)?;
    let q = gpu.upload(&input(&mut rng, [1, 4, 3, 33])?)?;
    let k = gpu.upload(&input(&mut rng, [1, 2, n, 33])?)?;
    let v = gpu.upload(&input(&mut rng, [1, 2, n, 128])?)?;
    let options = AttentionOptions {
        enable_gqa: true,
        ..AttentionOptions::causal_lower_right(3, n)?
    };
    let reference = gpu.scaled_dot_product_attention_with_options(&q, &k, &v, options)?;
    let past = n - 3;
    let (pk, pv) = (k.narrow(2, 0, past)?, v.narrow(2, 0, past)?);
    let (next_k, next_v) = (k.narrow(2, past, 3)?, v.narrow(2, past, 3)?);
    let start = gpu.transfer_stats();
    cache.append(&pk, &pv)?;
    let y = cache.decode(&q, &next_k, &next_v)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (
            stats.submissions,
            stats.waits,
            stats.uploaded_bytes,
            stats.downloaded_bytes
        ),
        (2, 0, 0, 0)
    );
    close(&y, &reference.to_cpu()?)?;
    assert!(cache.decode(&q, &next_k, &next_v).is_err());
    assert_eq!(cache.len(), cache.capacity());
    cache.truncate(past)?;
    for i in 0..3 {
        let y = cache.decode(
            &q.narrow(2, i, 1)?,
            &next_k.narrow(2, i, 1)?,
            &next_v.narrow(2, i, 1)?,
        )?;
        close(&y, &reference.narrow(2, i, 1)?.to_cpu()?)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn reset_ignores_old_tail_and_errors_never_advance_the_cursor() -> Result<()> {
    let gpu = Gpu::new()?;
    assert!(GpuKvCache::new(&gpu, 0, 1, 16, 1, 1).is_err());
    assert!(GpuKvCache::new(&gpu, 1, 1, usize::MAX, 1, 1).is_err());
    let mut rng = Rng::new(37);
    for (width, tokens) in [(9, 7), (64, 67)] {
        let mut cache = GpuKvCache::new(&gpu, 1, 2, 96, width, width)?;
        let stale = gpu.upload(&Tensor::from_f32_values(
            vec![f32::NAN; 192 * width],
            vec![1, 2, 96, width],
        )?)?;
        cache.append(&stale, &stale)?;
        cache.clear();
        let x = gpu.upload(&input(&mut rng, [1, 2, tokens, width])?)?;
        let bad = gpu.upload(&input(&mut rng, [1, 3, tokens, width])?)?;
        assert!(cache.truncate(1).is_err());
        assert!(cache.decode(&bad, &x, &x).is_err());
        assert!(cache.decode(&x, &x, &bad).is_err());
        assert!(cache.decode_scaled(&x, &x, &x, Some(f64::NAN)).is_err());
        assert!(gpu.compute(|| cache.decode(&x, &x, &x)).is_err());
        assert!(cache.is_empty());
        let y = cache.decode(&x, &x, &x)?;
        let full = gpu.scaled_dot_product_attention(&x, &x, &x, true)?;
        close(&y, &full.to_cpu()?)?;
    }
    Ok(())
}
