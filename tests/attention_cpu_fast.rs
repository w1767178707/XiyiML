use xiyiml::{Result, Tensor, nn::*, no_grad};

fn input(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 137 + seed) % 541) as f32 / 269.0 - 1.0)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
fn wide_inference_matches_tracked_rows_with_masks_gqa_and_partial_tiles() -> Result<()> {
    let q = input(&[2, 6, 17, 73], 2)?.transpose_dim(-1, -2)?;
    let k = input(&[2, 2, 69, 17], 3)?;
    let v = input(&[2, 2, 24, 69], 4)?.transpose_dim(-1, -2)?;
    q.set_requires_grad(true)?;
    let mask = Tensor::from_bool(
        (0..6 * 73 * 69)
            .map(|i| i % 11 != 1 && i / 69 % 73 != 21)
            .collect(),
        [6, 73, 69],
    )?;
    for (causal, offset, scale) in [(true, -9, -7.0), (false, 0, 0.25), (true, 6, 0.0)] {
        let run = || {
            scaled_dot_product_attention_with_options(
                &q,
                &k,
                &v,
                Some(&mask),
                AttentionOptions {
                    causal,
                    causal_offset: offset,
                    scale: Some(scale),
                    enable_gqa: true,
                },
                None,
            )
        };
        let tracked = run()?;
        let detached = no_grad(run)?;
        assert!(tracked.requires_grad());
        assert!(!detached.requires_grad());
        assert_eq!(detached.data(), tracked.data());
    }
    Ok(())
}

#[test]
fn wide_causal_keeps_nonfinite_value_products() -> Result<()> {
    let q = input(&[32, 16], 1)?;
    let k = input(&[35, 16], 2)?;
    let mut values = vec![1.; 35 * 16];
    values[34 * 16] = f32::INFINITY;
    let v = Tensor::from_f32_values(values, vec![35, 16])?;
    let run = || scaled_dot_product_attention(&q, &k, &v, true);
    let y = run()?;
    let reference = with_sdpa_backend(SdpaBackend::Math, run)?;
    for (a, b) in y.data().into_iter().zip(reference.data()) {
        assert!(a == b || (a.is_nan() && b.is_nan()));
    }
    Ok(())
}

#[test]
fn wide_parallel_rows_preserve_f32_rounding_and_input_order() -> Result<()> {
    let q = input(&[1, 4, 131, 64], 11)?;
    let k = input(&[1, 4, 135, 64], 22)?;
    let v = input(&[1, 4, 135, 64], 33)?;
    v.set_requires_grad(true)?;
    for causal in [false, true] {
        let run = || scaled_dot_product_attention(&q, &k, &v, causal);
        let tracked = run()?;
        assert_eq!(tracked.data(), no_grad(run)?.data());
        tracked.sum()?.backward()?;
        assert!(v.grad().unwrap().iter().all(|x| x.is_finite()));
    }
    Ok(())
}

#[test]
fn wide_grouped_workers_repack_updated_keys_and_values() -> Result<()> {
    let q = input(&[1, 8, 101, 32], 1)?;
    let k = input(&[1, 1, 105, 32], 2)?;
    let v = input(&[1, 1, 105, 32], 3)?;
    q.set_requires_grad(true)?;
    let run = || {
        scaled_dot_product_attention_with_options(
            &q,
            &k,
            &v,
            None,
            AttentionOptions {
                enable_gqa: true,
                causal: true,
                ..Default::default()
            },
            None,
        )
    };
    for seed in [8, 51] {
        k.assign_tensor(&input(&k.shape(), seed)?)?;
        v.assign_tensor(&input(&v.shape(), seed + 7)?)?;
        assert_eq!(run()?.data(), no_grad(run)?.data());
    }
    Ok(())
}

#[test]
fn wide_long_tiles_match_tracked_with_bounded_and_extreme_logits() -> Result<()> {
    let q = input(&[2, 37, 64], 31)?;
    let k = input(&[2, 517, 64], 22)?;
    let v = input(&[2, 517, 32], 9)?;
    v.set_requires_grad(true)?;
    for (scale, offset) in [
        (0.01, None),
        (-1.25, None),
        (0.1, Some(-6)),
        (0.01, Some(473)),
    ] {
        let run = || {
            scaled_dot_product_attention_with_options(
                &q,
                &k,
                &v,
                None,
                AttentionOptions {
                    causal: offset.is_some(),
                    causal_offset: offset.unwrap_or_default(),
                    scale: Some(scale),
                    ..Default::default()
                },
                None,
            )
        };
        let tracked = run()?;
        assert_eq!(no_grad(run)?.data_f32_bits()?, tracked.data_f32_bits()?);
    }
    Ok(())
}

#[test]
fn checkpointed_heads_match_math_gradients_and_masked_tails() -> Result<()> {
    for (d, keys, offset) in [(16, 129, -5), (32, 128, 9), (64, 131, -3), (128, 128, 57)] {
        let q = input(&[1, 2, d, 67], 7)?.transpose_dim(-1, -2)?;
        let k = input(&[1, 1, keys, d], 11)?;
        let v = input(&[1, 1, keys, d], 19)?;
        let mask = Tensor::from_bool(
            (0..67 * keys)
                .map(|i| i / keys != 9 && i % 17 != 2)
                .collect(),
            [67, keys],
        )?;
        let seed = input(&q.shape(), 27)?.data();
        for t in [&q, &k, &v] {
            t.set_requires_grad(true)?;
        }
        let options = AttentionOptions {
            causal: true,
            causal_offset: offset,
            enable_gqa: true,
            scale: Some(-0.125),
        };
        let collect = |backend| -> Result<_> {
            for t in [&q, &k, &v] {
                t.zero_grad();
            }
            let y = with_sdpa_backend(backend, || {
                scaled_dot_product_attention_with_options(&q, &k, &v, Some(&mask), options, None)
            })?;
            y.backward_with_grad(&seed)?;
            Ok([
                y.data(),
                q.grad().unwrap(),
                k.grad().unwrap(),
                v.grad().unwrap(),
            ])
        };
        let auto = collect(SdpaBackend::Auto)?;
        let math = collect(SdpaBackend::Math)?;
        for (actual, expected) in auto.into_iter().zip(math) {
            for (a, b) in actual.into_iter().zip(expected) {
                assert!(
                    (a - b).abs() <= 2e-5 * (1. + b.abs()),
                    "{d} channels {a} versus {b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn causal_recomputation_matches_full_rows_for_empty_and_partial_tiles() -> Result<()> {
    let q = input(&[1, 2, 67, 32], 7)?;
    let k = input(&[1, 1, 131, 32], 11)?;
    let v = input(&k.shape(), 17)?;
    let seed = input(&q.shape(), 23)?.data();
    for t in [&q, &k, &v] {
        t.set_requires_grad(true)?;
    }
    // An explicit all-true mask exercises the full-width replay path.
    let mask = Tensor::from_bool(vec![true; 131], [1, 131])?;
    for offset in [-72, -9, 0, 72] {
        let options = AttentionOptions {
            causal: true,
            causal_offset: offset,
            enable_gqa: true,
            scale: Some(-0.25),
        };
        let run = |mask| -> Result<_> {
            for t in [&q, &k, &v] {
                t.zero_grad();
            }
            let y = scaled_dot_product_attention_with_options(&q, &k, &v, mask, options, None)?;
            y.backward_with_grad(&seed)?;
            Ok([
                y.data(),
                q.grad().unwrap(),
                k.grad().unwrap(),
                v.grad().unwrap(),
            ])
        };
        assert_eq!(run(None)?, run(Some(&mask))?);
    }
    Ok(())
}

#[test]
fn causal_recomputation_retains_nonfinite_suffix_products() -> Result<()> {
    let q = input(&[64, 16], 5)?;
    let k = input(&[128, 16], 9)?;
    let mut values = vec![1.; 128 * 16];
    values[127 * 16] = f32::INFINITY;
    let v = Tensor::from_f32_values(values, vec![128, 16])?;
    q.set_requires_grad(true)?;
    let y = scaled_dot_product_attention(&q, &k, &v, true)?;
    y.backward_with_grad(&vec![1.; 64 * 16])?;
    assert!(q.grad().unwrap().iter().all(|x| x.is_nan()));
    Ok(())
}

#[test]
fn checkpointed_attention_replays_the_original_mask() -> Result<()> {
    let x = input(&[1, 65, 16], 15)?;
    let k = input(&[1, 128, 16], 9)?;
    x.set_requires_grad(true)?;
    let run = |change_mask| -> Result<_> {
        let mask = input(&[65, 128], 1)?;
        x.zero_grad();
        let y = scaled_dot_product_attention_with_options(
            &x,
            &k,
            &k,
            Some(&mask),
            Default::default(),
            None,
        )?;
        if change_mask {
            mask.assign_tensor(&input(&mask.shape(), 33)?)?;
        }
        y.square()?.sum()?.backward()?;
        Ok(x.grad().unwrap())
    };
    assert_eq!(run(false)?, run(true)?);
    Ok(())
}

#[test]
fn checkpointed_backward_preserves_order_for_f32_and_f64_seeds() -> Result<()> {
    // Crossing 64 queries switches from stored probabilities to replay.
    // A zero-gradient suffix must not change any preceding contraction.
    for (d, keys, causal) in [
        (16, 128, false),
        (32, 131, true),
        (64, 136, true),
        (128, 129, false),
        (16, 257, true),
        (32, 515, false),
    ] {
        for extra_precision in [false, true] {
            let run = |rows: usize| -> Result<_> {
                let q = input(&[rows, d], 17)?;
                let k = input(&[keys, d], 5)?;
                let v = input(&[keys, d], 31)?;
                for t in [&q, &k, &v] {
                    t.set_requires_grad(true)?;
                }
                let mut seed = input(&[63, d], 29)?.data();
                if extra_precision {
                    for x in &mut seed {
                        *x /= 3.0;
                    }
                }
                seed.resize(rows * d, 0.);
                let y = scaled_dot_product_attention(&q, &k, &v, causal)?;
                y.backward_with_grad(&seed)?;
                Ok([
                    y.data()[..63 * d].to_vec(),
                    q.grad().unwrap()[..63 * d].to_vec(),
                    k.grad().unwrap(),
                    v.grad().unwrap(),
                ])
            };
            for (actual, expected) in run(67)?.into_iter().zip(run(63)?) {
                for (a, b) in actual.into_iter().zip(expected) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{d} channels {a} versus {b}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn repeated_kv_inference_tracks_views_versions_and_new_queries() -> Result<()> {
    let base = input(&[1, 4, 128, 64], 31)?;
    let k = base.narrow(1, 0, 2)?;
    let v = base.narrow(1, 2, 2)?;
    let run = |query: &Tensor, keys: &Tensor, values: &Tensor| {
        no_grad(|| scaled_dot_product_attention(query, keys, values, false))
    };
    for seed in [7, 29, 73] {
        let q = input(&[1, 2, 128, 64], seed)?;
        let output = run(&q, &k, &v)?;
        assert_eq!(output.data_f32_bits()?, run(&q, &k, &v)?.data_f32_bits()?);
        let updated = input(&q.shape(), seed + 5)?;
        let changed = run(&updated, &k, &v)?;
        assert_eq!(
            changed.data_f32_bits()?,
            run(&updated, &k.copy(), &v.copy())?.data_f32_bits()?
        );
        let swapped = run(&q, &v, &k)?;
        assert_eq!(
            swapped.data_f32_bits()?,
            run(&q, &v.copy(), &k.copy())?.data_f32_bits()?
        );
        let before = run(&q, &k, &v)?;
        run(&q, &k, &v)?;
        base.assign_tensor(&input(&base.shape(), seed + 19)?)?;
        let actual = run(&q, &k, &v)?;
        assert_ne!(before.data_f32_bits()?, actual.data_f32_bits()?);
        assert_eq!(
            actual.data_f32_bits()?,
            run(&q, &k.copy(), &v.copy())?.data_f32_bits()?
        );
    }
    Ok(())
}

#[test]
fn changing_causality_rechecks_nonfinite_values_in_packed_inference() -> Result<()> {
    let q = input(&[64, 16], 7)?;
    let k = input(&[128, 16], 11)?;
    let mut values = vec![1.; 128 * 16];
    values[127 * 16] = f32::INFINITY;
    let v = Tensor::from_f32_values(values, vec![128, 16])?;
    for _ in 0..2 {
        no_grad(|| scaled_dot_product_attention(&q, &k, &v, false))?;
    }
    for _ in 0..3 {
        let out = no_grad(|| scaled_dot_product_attention(&q, &k, &v, true))?;
        for row in out.data().as_chunks::<16>().0 {
            assert!(row[0].is_nan());
            assert!(row[1..].iter().all(|x| x.is_finite()));
        }
    }
    Ok(())
}
