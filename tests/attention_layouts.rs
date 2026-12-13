use xiyiml::{DType, Result, Tensor, nn::*, no_grad, random::Rng};

fn values(shape: &[usize], offset: f64, dtype: DType) -> Result<Tensor> {
    Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| ((i % 23) as f64 - 10.) * 0.037 + offset)
            .collect(),
        shape,
        dtype,
    )
}

fn close(t: &Tensor, tag: &str) {
    let text = include_str!("fixtures/attention_layouts_cpu.txt");
    let line = text
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{tag}=")))
        .unwrap();
    let expected: Vec<f64> = line.split(',').map(|x| x.parse().unwrap()).collect();
    let tol = if t.dtype() == DType::F32 { 4e-6 } else { 3e-13 };
    assert_eq!(t.numel(), expected.len());
    for (i, (a, b)) in t.data().into_iter().zip(expected).enumerate() {
        assert!((a - b).abs() < tol, "{tag} {i}: {a} != {b}");
    }
}

#[test]
fn sequence_first_and_unbatched_layouts_match_native_mha_including_mask_gradients() -> Result<()> {
    for (dtype, dname) in [(DType::F32, "f32"), (DType::F64, "f64")] {
        let layer = MultiheadAttention::new(4, 2, 0., &mut Rng::new(1))?;
        layer.to_dtype(dtype)?;
        for (i, l) in [&layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.out_proj]
            .iter()
            .enumerate()
        {
            l.weight
                .assign(&values(&[4, 4], i as f64 * 0.11, dtype)?.data())?;
            l.bias.as_ref().unwrap().assign(&[0.; 4])?;
        }
        for (batch, layout) in [(1, "unbatched"), (2, "batched")] {
            let input = |time, offset| {
                let shape = if batch == 1 {
                    vec![time, 4]
                } else {
                    vec![time, batch, 4]
                };
                values(&shape, offset, dtype)
            };
            let (q, k, v) = (input(3, 0.1)?, input(4, 0.2)?, input(4, 0.3)?);
            let mask = values(&[batch * 2, 3, 4], -0.2, dtype)?;
            let padding = if batch == 1 {
                values(&[4], 0.4, dtype)?
            } else {
                values(&[batch, 4], 0.4, dtype)?
            };
            for x in [&q, &k, &v, &mask, &padding] {
                x.set_requires_grad(true)?;
            }
            let req = AttentionForward {
                attn_mask: Some(&mask),
                key_padding_mask: Some(&padding),
                weights: AttentionWeights::PerHead,
                causal: false,
            };
            let (y, w) = layer.forward_sequence_first(&q, &k, &v, req)?;
            let w = w.unwrap();
            let tag = format!("{dname}_{layout}");
            close(&y, &format!("{tag}.out"));
            close(&w, &format!("{tag}.weights"));
            if batch == 1 {
                assert_eq!(y.shape(), [3, 4]);
                assert_eq!(w.shape(), [2, 3, 4]);
                let (_, mean) = layer.forward_with_options(
                    &q,
                    &k,
                    &v,
                    AttentionForward {
                        weights: AttentionWeights::Mean,
                        ..req
                    },
                )?;
                assert_eq!(mean.unwrap().data(), w.mean_axis(0, false)?.data());
            } else {
                assert_eq!(y.shape(), [3, 2, 4]);
                assert_eq!(w.shape(), [2, 2, 3, 4]);
            }
            y.square()?.sum()?.add(&w.square()?.sum()?)?.backward()?;
            for (x, field) in [
                (&q, "dq"),
                (&k, "dk"),
                (&v, "dv"),
                (&mask, "dm"),
                (&padding, "dp"),
            ] {
                let grad = Tensor::new_with_dtype(x.grad().unwrap(), x.shape(), dtype)?;
                close(&grad, &format!("{tag}.{field}"));
            }
            let (fast, _) = no_grad(|| {
                layer.forward_sequence_first(
                    &q,
                    &k,
                    &v,
                    AttentionForward {
                        weights: AttentionWeights::None,
                        ..req
                    },
                )
            })?;
            close(&fast, &format!("{tag}.out"));
        }
    }
    Ok(())
}

#[test]
fn streamed_masks_cover_broadcast_axes_and_track_a_sole_trainable_mask() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for dim in [3, 8, 16, 32, 64] {
            let q = values(&[2, 4, 3, dim], 0.1, dtype)?;
            let k = values(&[2, 2, 5, dim], -0.3, dtype)?;
            let v = values(&[2, 2, 5, 7], 0.4, dtype)?;
            q.set_requires_grad(true)?;
            for shape in [
                vec![],
                vec![5],
                vec![3, 1],
                vec![4, 1, 5],
                vec![2, 1, 3, 1],
                vec![2, 4, 3, 5],
            ] {
                let m = values(&shape, -0.1, dtype)?;
                let b = Tensor::from_bool(m.data().iter().map(|&x| x < 0.).collect(), shape)?;
                for mask in [&m, &b] {
                    let options = AttentionOptions {
                        causal: true,
                        causal_offset: -1,
                        enable_gqa: true,
                        scale: Some(-0.65),
                    };
                    let f = || {
                        scaled_dot_product_attention_with_options(
                            &q,
                            &k,
                            &v,
                            Some(mask),
                            options,
                            None,
                        )
                    };
                    assert_eq!(no_grad(f)?.data(), f()?.data());
                }
            }
        }
        let t = values(&[2, 3], 0.2, dtype)?;
        let mask = values(&[2, 2], 0.1, dtype)?;
        mask.set_requires_grad(true)?;
        let y = scaled_dot_product_attention_with_mask(&t, &t, &t, Some(&mask), false, None)?;
        y.sum()?.backward()?;
        assert!(mask.grad().unwrap().iter().any(|g| *g != 0.));
        for bad in [
            Tensor::ones(&[3, 1])?,
            Tensor::ones(&[1, 1, 1])?,
            Tensor::from_i64(vec![1, 2], [2])?,
        ] {
            assert!(
                scaled_dot_product_attention_with_mask(&t, &t, &t, Some(&bad), false, None)
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn cached_flattened_head_masks_match_explicit_layout_and_fail_atomically() -> Result<()> {
    let mut layer = MultiheadAttention::new(4, 2, 0., &mut Rng::new(8))?;
    layer.eval();
    let (mut flat, mut expanded) = (KvCache::new(), KvCache::new());
    let x = values(&[2, 2, 4], 0.2, DType::F64)?;
    for keys in [2, 4] {
        let mask = Tensor::from_bool(
            (0..4 * 2 * keys).map(|n| n % 7 == 2).collect(),
            [4, 2, keys],
        )?;
        let pad = Tensor::from_bool((0..2 * keys).map(|n| n % 5 == 2).collect(), [2, keys])?;
        let reference = layer
            .forward_cached_with_weights(
                &x,
                &mut expanded,
                Some(&mask.reshape(&[2, 2, 2, keys])?),
                Some(&pad),
            )?
            .0;
        let out = layer.forward_cached_masked(&x, &mut flat, Some(&mask), Some(&pad))?;
        assert_eq!(out.data(), reference.data());
        assert_eq!(flat.len(), keys);
    }
    assert!(
        layer
            .forward_cached(&x, &mut flat, Some(&Tensor::ones(&[4, 2, 3])?))
            .is_err()
    );
    assert_eq!(flat.len(), 4);
    Ok(())
}

#[test]
fn longer_masked_gqa_agrees_across_head_partitions() -> Result<()> {
    let q = values(&[2, 4, 64, 16], 0.13, DType::F32)?;
    let k = values(&[2, 2, 65, 16], 0.27, DType::F32)?;
    let v = values(&[2, 2, 65, 16], 0.34, DType::F32)?;
    let mask = Tensor::from_bool(
        (0..2 * 4 * 65).map(|i| i % 65 > i / 65).collect(),
        [2, 4, 1, 65],
    )?;
    q.set_requires_grad(true)?;
    let run = || {
        scaled_dot_product_attention_with_options(
            &q,
            &k,
            &v,
            Some(&mask),
            AttentionOptions {
                enable_gqa: true,
                ..Default::default()
            },
            None,
        )
    };
    assert_eq!(no_grad(run)?.data(), run()?.data());
    Ok(())
}

#[test]
fn short_causal_attention_preserves_masked_and_nonfinite_products() -> Result<()> {
    let (queries, keys) = (5, 7);
    for dtype in [DType::F32, DType::F64] {
        let q = values(&[4, queries, 9], 0.12, dtype)?;
        let k = values(&[2, keys, 9], 0.75, dtype)?;
        let base = values(&[2, keys, 3], -0.4, dtype)?;
        for value in [0.25, f64::NAN, f64::INFINITY] {
            let mut data = base.data();
            data[(keys - 1) * 3] = value;
            let v = Tensor::new_with_dtype(data, base.shape(), dtype)?;
            for bias in [0.375, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
                let mut additive = vec![0.; keys];
                additive[1] = bias;
                let mask = Tensor::new_with_dtype(additive.clone(), [keys], dtype)?;
                for offset in [-2, 0, 3] {
                    let options = AttentionOptions {
                        enable_gqa: true,
                        causal: true,
                        causal_offset: offset,
                        ..Default::default()
                    };
                    let materialized = (0..queries * keys)
                        .map(|i| {
                            let key = i % keys;
                            if key as isize <= (i / keys) as isize + offset {
                                additive[key]
                            } else {
                                f64::NEG_INFINITY
                            }
                        })
                        .collect();
                    let reference_mask =
                        Tensor::new_with_dtype(materialized, [queries, keys], dtype)?;
                    let run = |m: &Tensor, o| {
                        no_grad(|| {
                            scaled_dot_product_attention_with_options(&q, &k, &v, Some(m), o, None)
                        })
                    };
                    let expected = run(
                        &reference_mask,
                        AttentionOptions {
                            enable_gqa: true,
                            ..Default::default()
                        },
                    )?;
                    for (a, b) in run(&mask, options)?.data().into_iter().zip(expected.data()) {
                        assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
                    }
                }
            }
        }
    }
    Ok(())
}
