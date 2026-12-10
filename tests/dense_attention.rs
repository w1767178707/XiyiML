use xiyiml::{DType, Result, Tensor, nn::*, no_grad};

fn input(shape: &[usize], offset: usize, dtype: DType) -> Result<Tensor> {
    let tensor = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| ((i * 17 + offset) % 107) as f64 / 53.0 - 1.0)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    tensor.set_requires_grad(true)?;
    Ok(tensor)
}

fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tolerance * (1.0 + y.abs()),
            "{i}: {x} vs {y}"
        );
    }
}

#[test]
fn grouped_heads_match_explicit_repetition_and_higher_derivatives() -> Result<()> {
    for (dtype, kv_heads, train_scores) in [
        (DType::F64, 1, true),
        (DType::F32, 2, true),
        (DType::F64, 2, false),
    ] {
        let q = input(&[2, 6, 33, 8], 3, dtype)?;
        let k = input(&[2, kv_heads, 37, 8], 5, dtype)?;
        let v = input(&[2, kv_heads, 37, 7], 11, dtype)?;
        let seed = input(&[2, 6, 33, 7], 15, dtype)?;
        q.set_requires_grad(train_scores)?;
        k.set_requires_grad(train_scores)?;
        let keep = Tensor::from_bool(
            (0..6 * 33 * 37)
                .map(|i| i / 37 % 33 != 4 && i % 11 != 0)
                .collect(),
            [6, 33, 37],
        )?;
        let indices = (0..6).map(|h| h / (6 / kv_heads)).collect::<Vec<_>>();
        let run = |repeat: bool, backend| -> Result<_> {
            for x in [&q, &k, &v] {
                x.zero_grad();
            }
            let forward = || {
                let (k, v) = if repeat {
                    (k.index_select(-3, &indices)?, v.index_select(-3, &indices)?)
                } else {
                    (k.clone(), v.clone())
                };
                scaled_dot_product_attention_with_options(
                    &q,
                    &k,
                    &v,
                    Some(&keep),
                    AttentionOptions {
                        enable_gqa: !repeat,
                        causal: true,
                        causal_offset: -2,
                        scale: Some(-0.42),
                    },
                    None,
                )
            };
            let y = with_sdpa_backend(backend, forward)?;
            let eval = with_sdpa_backend(backend, || no_grad(forward))?;
            assert_eq!(y.data(), eval.data());
            let loss = y.mul(&seed)?.square()?.sum()?;
            let wrt = if train_scores { &k } else { &v };
            let hv = loss.hvp(wrt, &wrt.ones_like()?, false)?;
            loss.backward()?;
            Ok([
                y.data(),
                q.grad().unwrap_or_default(),
                k.grad().unwrap_or_default(),
                v.grad().unwrap(),
                hv.data(),
            ])
        };
        let actual = run(false, SdpaBackend::Auto)?;
        let repeated = run(true, SdpaBackend::Auto)?;
        for (a, b) in actual[..4].iter().zip(&repeated[..4]) {
            assert_eq!(a, b);
        }
        for (a, b) in actual.iter().zip(run(true, SdpaBackend::Math)?) {
            close(a, &b, if dtype == DType::F64 { 2e-11 } else { 5e-6 });
        }
    }
    Ok(())
}

#[test]
fn grouped_value_hessian_preserves_the_maximum_supported_rank() -> Result<()> {
    let mut shape = [1; 32];
    shape[29..].copy_from_slice(&[1, 32, 1]);
    let k = Tensor::ones(&shape)?;
    let v = input(&shape, 3, DType::F64)?;
    shape[29] = 2;
    let q = Tensor::ones(&shape)?;
    let run = |backend| -> Result<Tensor> {
        let y = with_sdpa_backend(backend, || {
            scaled_dot_product_attention_with_options(
                &q,
                &k,
                &v,
                None,
                AttentionOptions {
                    enable_gqa: true,
                    ..Default::default()
                },
                None,
            )
        })?;
        y.square()?.sum()?.hvp(&v, &v.ones_like()?, false)
    };
    let actual = run(SdpaBackend::Auto)?;
    assert_eq!(actual.shape(), v.shape());
    assert_eq!(actual.data(), run(SdpaBackend::Math)?.data());
    Ok(())
}

#[test]
fn rectangular_heads_match_math_forward_all_vjps_and_higher_derivatives() -> Result<()> {
    for (dtype, scale, offset) in [
        (DType::F64, 0.27, None),
        (DType::F32, 0.75, Some(-3)),
        (DType::F32, 29., Some(9)),
    ] {
        let q = input(&[2, 35, 8], 5, dtype)?;
        let k = input(&[2, 39, 8], 7, dtype)?;
        let v = input(&[2, 39, 5], 11, dtype)?;
        let seed = input(&[2, 35, 5], 13, dtype)?;
        let dir = input(&q.shape(), 29, dtype)?;
        let options = AttentionOptions {
            scale: Some(scale),
            causal: offset.is_some(),
            causal_offset: offset.unwrap_or(0),
            ..Default::default()
        };
        let forward = || scaled_dot_product_attention_with_options(&q, &k, &v, None, options, None);
        let collect = |backend| -> Result<_> {
            for x in [&q, &k, &v] {
                x.zero_grad();
            }
            let y = with_sdpa_backend(backend, forward)?;
            let eval = with_sdpa_backend(backend, || no_grad(forward))?;
            assert_eq!(y.data(), eval.data());
            let objective = y.mul(&seed)?.sum()?;
            let hv = objective.hvp(&q, &dir, false)?;
            objective.backward()?;
            Ok([
                y.data(),
                q.grad().unwrap(),
                k.grad().unwrap(),
                v.grad().unwrap(),
                hv.data(),
            ])
        };
        let actual = collect(SdpaBackend::Auto)?;
        let expected = collect(SdpaBackend::Math)?;
        let tol = if dtype == DType::F32 { 1e-5 } else { 2e-11 };
        for (a, b) in actual.iter().zip(&expected) {
            close(a, b, tol);
        }
    }
    Ok(())
}

#[test]
fn fused_attention_checks_versions_and_accumulates_a_shared_qkv() -> Result<()> {
    let x = input(&[4, 67, 32], 7, DType::F64)?;
    let result = |backend| -> Result<_> {
        x.zero_grad();
        let y = with_sdpa_backend(backend, || scaled_dot_product_attention(&x, &x, &x, false))?;
        y.square()?.sum()?.backward()?;
        Ok(x.grad().unwrap())
    };
    close(
        &result(SdpaBackend::Auto)?,
        &result(SdpaBackend::Math)?,
        2e-11,
    );
    let pending = scaled_dot_product_attention(&x, &x, &x, false)?.sum()?;
    x.assign(&x.data())?;
    assert!(pending.backward().is_err());
    Ok(())
}

#[test]
fn math_backend_scope_is_thread_local_nested_and_unwind_safe() {
    with_sdpa_backend(SdpaBackend::Math, || {
        let unwound = std::panic::catch_unwind(|| {
            with_sdpa_backend(SdpaBackend::Auto, || {
                assert_eq!(sdpa_backend(), SdpaBackend::Auto);
                panic!("restore scope");
            })
        });
        assert!(unwound.is_err());
        assert_eq!(sdpa_backend(), SdpaBackend::Math);
        assert_eq!(
            std::thread::spawn(sdpa_backend).join().unwrap(),
            SdpaBackend::Auto
        );
    });
    assert_eq!(sdpa_backend(), SdpaBackend::Auto);
}

#[test]
fn masked_long_attention_handles_blocked_rows_and_trainable_additive_masks() -> Result<()> {
    let q = input(&[2, 33, 8], 5, DType::F32)?;
    let k = input(&[2, 37, 8], 7, DType::F32)?;
    let v = input(&[2, 37, 8], 11, DType::F32)?;
    let keep = Tensor::from_bool(
        (0..33 * 37).map(|i| i / 37 != 2 && i % 5 != 0).collect(),
        [33, 37],
    )?;
    let bias = input(&[1, 1, 37], 9, DType::F32)?;
    for mask in [&keep, &bias] {
        let collect = |backend| -> Result<_> {
            for x in [&q, &k, &v, mask] {
                x.zero_grad();
            }
            let y = with_sdpa_backend(backend, || {
                scaled_dot_product_attention_with_mask(&q, &k, &v, Some(mask), true, None)
            })?;
            y.square()?.sum()?.backward()?;
            Ok([
                y.data(),
                q.grad().unwrap(),
                k.grad().unwrap(),
                v.grad().unwrap(),
                mask.grad().unwrap_or_default(),
            ])
        };
        for (a, b) in collect(SdpaBackend::Auto)?
            .iter()
            .zip(collect(SdpaBackend::Math)?)
        {
            close(a, &b, 5e-6);
        }
    }
    Ok(())
}

#[test]
fn tiled_query_and_key_tails_match_math_with_fixed_or_trainable_scores() -> Result<()> {
    for (dim, dtype) in [(8, DType::F32), (16, DType::F64)] {
        let q = input(&[2, 35, dim], 7, dtype)?;
        let k = input(&[2, 37, dim], 9, dtype)?;
        let v = input(&[2, 37, dim], 11, dtype)?;
        let seed = input(&[2, 35, dim], 17, dtype)?;
        let mask = Tensor::from_bool((0..2 * 37).map(|i| i % 5 != 0).collect(), [2, 1, 37])?;
        for train_scores in [true, false] {
            q.set_requires_grad(train_scores)?;
            k.set_requires_grad(train_scores)?;
            let run = |backend| -> Result<_> {
                for x in [&q, &k, &v] {
                    x.zero_grad();
                }
                let y = with_sdpa_backend(backend, || {
                    scaled_dot_product_attention_with_mask(&q, &k, &v, Some(&mask), false, None)
                })?;
                let loss = y.mul(&seed)?.square()?.sum()?;
                let hv = loss.hvp(&v, &v.ones_like()?, false)?;
                loss.backward()?;
                Ok([
                    y.data(),
                    q.grad().unwrap_or_default(),
                    k.grad().unwrap_or_default(),
                    v.grad().unwrap(),
                    hv.data(),
                ])
            };
            let a = run(SdpaBackend::Auto)?;
            let b = run(SdpaBackend::Math)?;
            for (a, b) in a.iter().zip(&b) {
                close(a, b, if dtype == DType::F32 { 4e-6 } else { 2e-11 });
            }
        }
    }
    Ok(())
}

#[test]
fn causal_bias_alignment_matches_rectangular_boolean_masks() -> Result<()> {
    let upper = AttentionOptions::causal_upper_left();
    assert_eq!(
        upper.causal_keep_mask(2, 4)?.data(),
        [1., 0., 0., 0., 1., 1., 0., 0.]
    );
    let lower = AttentionOptions::causal_lower_right(2, 4)?;
    assert_eq!(
        lower.causal_keep_mask(2, 4)?.data(),
        [1., 1., 1., 0., 1., 1., 1., 1.]
    );
    let lower = AttentionOptions::causal_lower_right(4, 2)?;
    assert_eq!(
        lower.causal_keep_mask(4, 2)?.data(),
        [0., 0., 0., 0., 1., 0., 1., 1.]
    );
    assert_eq!(upper.causal_keep_mask(0, 3)?.shape(), [0, 3]);
    assert_eq!(upper.causal_keep_mask(3, 0)?.shape(), [3, 0]);
    assert!(AttentionOptions::causal_lower_right(usize::MAX, 0).is_err());
    let q = input(&[35, 8], 1, DType::F32)?;
    let k = input(&[38, 8], 3, DType::F32)?;
    let v = input(&[38, 8], 5, DType::F32)?;
    let opts = AttentionOptions::causal_lower_right(35, 38)?;
    let y = scaled_dot_product_attention_with_options(&q, &k, &v, None, opts, None)?;
    let explicit = opts.causal_keep_mask(35, 38)?;
    let expected =
        scaled_dot_product_attention_with_mask(&q, &k, &v, Some(&explicit), false, None)?;
    close(&y.data(), &expected.data(), 1e-6);
    Ok(())
}

#[test]
fn bounded_f32_probabilities_match_math_at_range_edges_and_on_fallback() -> Result<()> {
    let q = Tensor::new_with_dtype(vec![1.0; 32], [32, 1], DType::F32)?;
    let v = Tensor::new_with_dtype(
        (0..32 * 32).map(|i| f64::from(i / 32 == i % 32)).collect(),
        [32, 32],
        DType::F32,
    )?;
    let mask = Tensor::from_bool(
        (0..32 * 32).map(|i| i / 32 != 0 && i % 5 != 0).collect(),
        [32, 32],
    )?;
    for bound in [4.0, 4.001, 160.0] {
        let k = Tensor::new_with_dtype(
            (0..32)
                .map(|i| -bound + (2.0 * bound) * f64::from(i) / 31.0)
                .collect(),
            [32, 1],
            DType::F32,
        )?;
        let run = |backend| {
            with_sdpa_backend(backend, || {
                scaled_dot_product_attention_with_mask(&q, &k, &v, Some(&mask), false, None)
            })
        };
        let actual = run(SdpaBackend::Auto)?.data();
        assert_eq!(actual[..32], [0.0; 32]);
        close(&actual, &run(SdpaBackend::Math)?.data(), 3e-8);
    }
    Ok(())
}

#[test]
fn long_f32_tiles_preserve_forward_and_unrounded_upstream_vjp() -> Result<()> {
    // One additional query selects the general rectangular implementation.
    // Its zero upstream gradient leaves K and V gradients unchanged.
    for (t, scale, masked) in [
        (128, 0.125, true),
        (256, 12.0, true),
        (128, 0.5, false),
        (256, -0.5, false),
    ] {
        let heads = if masked { 1 } else { 16 };
        let q = input(&[heads, t, 8], 3, DType::F32)?;
        let k = input(&[heads, t, 8], 7, DType::F32)?;
        let v = input(&[heads, t, 8], 11, DType::F32)?;
        let blocked = Tensor::from_bool((0..t).map(|i| i % 5 != 0).collect(), [1, t])?;
        let seed: Vec<_> = (0..heads * t * 8)
            .map(|i| ((i % 37) as f64 - 13.0) / 19.000000001)
            .collect();
        let run = |extra_query| -> Result<_> {
            for x in [&q, &k, &v] {
                x.zero_grad();
            }
            let query = if extra_query {
                Tensor::concat(&[q.clone(), q.narrow(1, 0, 1)?], 1)?
            } else {
                q.clone()
            };
            let opts = AttentionOptions {
                scale: Some(scale),
                ..Default::default()
            };
            let y = scaled_dot_product_attention_with_options(
                &query,
                &k,
                &v,
                masked.then_some(&blocked),
                opts,
                None,
            )?;
            let y = y.narrow(1, 0, t)?;
            y.backward_with_grad(&seed)?;
            Ok([
                y.data(),
                q.grad().unwrap(),
                k.grad().unwrap(),
                v.grad().unwrap(),
            ])
        };
        for (name, (a, b)) in ["output", "dQ", "dK", "dV"]
            .into_iter()
            .zip(run(false)?.into_iter().zip(run(true)?))
        {
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "T={t}, {name}[{i}]: {x} vs {y}");
            }
        }
    }
    Ok(())
}

#[test]
fn transformer_layer_children_resolve_original_attention_projections() -> Result<()> {
    let mut cfg = TransformerConfig::new(8, 2);
    cfg.feedforward_dim = 16;
    let mut rng = xiyiml::random::Rng::new(17);
    let encoder = TransformerEncoderLayer::new(cfg.clone(), &mut rng)?;
    let decoder = TransformerDecoderLayer::new(cfg, &mut rng)?;
    for (parent, mha) in [
        (&encoder as &dyn Module, &encoder.self_attn),
        (&decoder as &dyn Module, &decoder.self_attn),
    ] {
        let query = get_submodule(parent, "self_attn.q_proj")?;
        assert_eq!(query.parameters()[0].id(), mha.q_proj.parameters()[0].id());
        assert_eq!(
            mha.named_children()
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            ["q_proj", "k_proj", "v_proj", "out_proj", "dropout"]
        );
    }
    assert_eq!(
        get_submodule(&decoder, "cross_attn.out_proj")?.parameters()[0].id(),
        decoder.cross_attn.out_proj.parameters()[0].id()
    );
    Ok(())
}

#[test]
fn short_f32_inference_matches_rectangular_streaming_bits() -> Result<()> {
    let shape = [1, 4, 16, 8];
    for scale in [0.0, -0.5, 0.33, 25.0] {
        let transposed = |offset| input(&[1, 16, 4, 8], offset, DType::F32)?.transpose(1, 2);
        let q = transposed(3)?;
        let k = transposed(5)?;
        let v = transposed(17)?;
        let y = |query: &Tensor| {
            no_grad(|| {
                scaled_dot_product_attention_with_options(
                    query,
                    &k,
                    &v,
                    None,
                    AttentionOptions {
                        scale: Some(scale),
                        ..Default::default()
                    },
                    None,
                )
            })
        };
        let actual = y(&q)?;
        let extra = Tensor::concat(&[q.clone(), q.narrow(2, 0, 1)?], 2)?;
        let expected = y(&extra)?.narrow(2, 0, 16)?;
        assert_eq!(actual.shape(), shape);
        assert_eq!(actual.data_f32_bits()?, expected.data_f32_bits()?);
    }
    let edge = [
        f32::MAX.to_bits(),
        (-f32::MAX).to_bits(),
        1,
        (-0.0_f32).to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0x7fc00123,
        0x7fc00456,
    ];
    for operand in 0..3 {
        let mut inputs = [
            input(&shape, 3, DType::F32)?,
            input(&shape, 5, DType::F32)?,
            input(&shape, 17, DType::F32)?,
        ];
        let mut bits = inputs[operand].data_f32_bits()?;
        bits[..edge.len()].copy_from_slice(&edge);
        inputs[operand] = Tensor::from_f32_bits(bits, shape)?;
        let [q, k, v] = &inputs;
        let eval = |query: &Tensor| no_grad(|| scaled_dot_product_attention(query, k, v, false));
        let extra = Tensor::concat(&[q.clone(), q.narrow(2, 0, 1)?], 2)?;
        let baseline = eval(&extra)?.narrow(2, 0, 16)?;
        let output = eval(q)?;
        for (i, (a, b)) in output
            .data_f32_bits()?
            .into_iter()
            .zip(baseline.data_f32_bits()?)
            .enumerate()
        {
            assert_eq!(a, b, "operand {operand} at {i}");
        }
    }
    let huge = Tensor::new_with_dtype(vec![f64::from(f32::MAX); 512], shape, DType::F32)?;
    let vals = input(&shape, 3, DType::F32)?;
    for scale in [0., 1., -1., f64::MAX] {
        let opts = AttentionOptions {
            scale: Some(scale),
            ..Default::default()
        };
        let eval = |query: &Tensor| {
            no_grad(|| {
                scaled_dot_product_attention_with_options(query, &huge, &vals, None, opts, None)
            })
        };
        let extra = Tensor::concat(&[huge.clone(), huge.narrow(2, 0, 1)?], 2)?;
        assert_eq!(
            eval(&huge)?.data_f32_bits()?,
            eval(&extra)?.narrow(2, 0, 16)?.data_f32_bits()?
        );
    }
    Ok(())
}

#[test]
fn bounded_causal_prefix_matches_full_rows_and_all_gradient_bits() -> Result<()> {
    let neutral = Tensor::new_with_dtype(vec![0.], [1], DType::F32)?;
    for t in [128, 256] {
        let q = input(&[1, t, 8], 3, DType::F32)?;
        let k = input(&[1, t, 8], 11, DType::F32)?;
        let v = input(&[1, t, 8], 21, DType::F32)?;
        let seed: Vec<_> = (0..q.numel())
            .map(|i| (i % 71) as f64 / 81.0 - 0.5)
            .collect();
        for scale in [0., -0.5, 0.5] {
            let options = AttentionOptions {
                causal: true,
                scale: Some(scale),
                ..Default::default()
            };
            let run = |mask: Option<&Tensor>| -> Result<_> {
                for x in [&q, &k, &v] {
                    x.zero_grad();
                }
                let eval =
                    || scaled_dot_product_attention_with_options(&q, &k, &v, mask, options, None);
                let infer = no_grad(eval)?.data_f32_bits()?;
                let y = eval()?;
                assert_eq!(y.data_f32_bits()?, infer);
                y.backward_with_grad(&seed)?;
                Ok((
                    infer,
                    [&q, &k, &v].map(|x| {
                        x.grad()
                            .unwrap()
                            .into_iter()
                            .map(f64::to_bits)
                            .collect::<Vec<_>>()
                    }),
                ))
            };
            assert_eq!(run(None)?, run(Some(&neutral))?);
        }
        // A future infinity must still participate in 0 * infinity.
        let mut bits = v.data_f32_bits()?;
        bits[(t - 1) * 8] = f32::INFINITY.to_bits();
        let v = Tensor::from_f32_bits(bits, [1, t, 8])?;
        let y = no_grad(|| scaled_dot_product_attention(&q, &k, &v, true))?;
        assert!(y.data()[0].is_nan());
    }
    Ok(())
}
