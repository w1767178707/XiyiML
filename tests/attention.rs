use xiyiml::{DType, Result, Tensor, nn::*, no_grad, random::Rng};

fn values(shape: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::new(
        (0..shape.iter().product())
            .map(|i| (i as f64 * 0.17 + offset as f64 * 0.31).sin() * 0.6)
            .collect(),
        shape.to_vec(),
    )
}
fn parameter(shape: &[usize], offset: usize) -> Result<Tensor> {
    let x = values(shape, offset)?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/attention_cpu.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .unwrap()
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() < tol * (1. + b.abs()), "index{i}: {a} vs {b}");
    }
}

#[test]
fn grouped_attention_matches_pytorch_forward_and_all_input_gradients() -> Result<()> {
    for (name, ql, kl, offset, masked, scale) in [
        ("gqa", 3, 5, None, false, None),
        ("gqa_mask", 3, 5, None, true, Some(0.4)),
        ("lower_right", 2, 5, Some(3), false, None),
        ("upper_left", 2, 5, Some(0), false, None),
        ("negative_offset", 3, 2, Some(-1), false, None),
    ] {
        let q = parameter(&[2, 4, ql, 2], 0)?;
        let k = parameter(&[2, 2, kl, 2], 1)?;
        let v = parameter(&[2, 2, kl, 3], 2)?;
        let mask = if masked {
            Some(Tensor::from_bool(
                vec![
                    true, false, true, true, false, false, false, false, false, false, true, true,
                    false, true, true,
                ],
                vec![3, 5],
            )?)
        } else {
            None
        };
        let output = scaled_dot_product_attention_with_options(
            &q,
            &k,
            &v,
            mask.as_ref(),
            AttentionOptions {
                causal: offset.is_some(),
                causal_offset: offset.unwrap_or(0),
                scale,
                enable_gqa: true,
            },
            None,
        )?;
        close(&output.data(), &fixture(&format!("{name}.output")), 1e-10);
        output.square()?.sum()?.backward()?;
        for (label, t) in [("q_grad", q), ("k_grad", k), ("v_grad", v)] {
            close(
                &t.grad().unwrap(),
                &fixture(&format!("{name}.{label}")),
                1e-10,
            );
        }
    }
    Ok(())
}

#[test]
fn different_key_value_dimensions_and_grouped_mha_match_pytorch() -> Result<()> {
    for (name, embed, heads, kv) in [("cross", 4, 2, 2), ("mha_gqa", 8, 4, 2)] {
        let mut config = MultiheadAttentionConfig::grouped_query(embed, heads, kv);
        config.kdim = 3;
        config.vdim = 5;
        let model = MultiheadAttention::with_config(config, &mut Rng::new(7))?;
        let parameters = [
            &model.q_proj.weight,
            &model.k_proj.weight,
            &model.v_proj.weight,
            &model.out_proj.weight,
            model.q_proj.bias.as_ref().unwrap(),
            model.k_proj.bias.as_ref().unwrap(),
            model.v_proj.bias.as_ref().unwrap(),
            model.out_proj.bias.as_ref().unwrap(),
        ];
        for (i, p) in parameters.iter().enumerate() {
            p.assign(&values(&p.shape(), i + 1)?.data())?;
        }
        let q = parameter(&[2, 3, embed], 0)?;
        let k = parameter(&[2, 5, 3], 1)?;
        let v = parameter(&[2, 5, 5], 2)?;
        let output = model.forward_with_weights(&q, &k, &v, None, None, false)?.0;
        close(&output.data(), &fixture(&format!("{name}.output")), 1e-10);
        output.square()?.sum()?.backward()?;
        for (label, t) in [("q_grad", q), ("k_grad", k), ("v_grad", v)] {
            close(
                &t.grad().unwrap(),
                &fixture(&format!("{name}.{label}")),
                1e-10,
            );
        }
        for (i, p) in parameters.iter().enumerate() {
            close(
                &p.grad().unwrap(),
                &fixture(&format!("{name}.param_grad.{i}")),
                1e-10,
            );
        }
    }
    Ok(())
}

#[test]
fn cached_attention_chunks_match_full_causal_and_restore_exactly() -> Result<()> {
    for (dtype, kv) in [(DType::F64, 4), (DType::F64, 2), (DType::F32, 2)] {
        let mut config = MultiheadAttentionConfig::new(8, 4);
        config.kv_heads = kv;
        config.dropout = 0.25;
        let mut model = MultiheadAttention::with_config(config, &mut Rng::new(4))?;
        model.to_dtype(dtype)?;
        model.eval();
        let rng = model.rng_states();
        let input = values(&[2, 5, 8], 0)?.to_dtype(dtype)?;
        let full =
            no_grad(|| model.forward_with_weights(&input, &input, &input, None, None, true))?.0;
        let mut cache = KvCache::with_max_len(5)?;
        let mut chunks = Vec::new();
        chunks.push(model.forward_cached(&input.narrow(1, 0, 1)?, &mut cache, None)?);
        let snapshot = cache.state_dict();
        let mut restored = KvCache::new();
        restored.load_state_dict(&snapshot)?;
        for (start, len) in [(1, 2), (3, 2)] {
            let x = input.narrow(1, start, len)?;
            let output = model.forward_cached(&x, &mut cache, None)?;
            let from_restored = model.forward_cached(&x, &mut restored, None)?;
            assert_eq!(output.data(), from_restored.data());
            assert!(!output.requires_grad());
            chunks.push(output);
        }
        close(
            &Tensor::concat(&chunks, 1)?.data(),
            &full.data(),
            if dtype == DType::F32 { 3e-5 } else { 1e-11 },
        );
        assert_eq!(cache.len(), 5);
        assert_eq!(cache.state_dict().key.unwrap().shape(), [2, kv, 5, 2]);
        assert_eq!(rng, model.rng_states());
        snapshot.key.unwrap().assign(&vec![0.; 2 * kv * 2])?;
        assert_ne!(
            cache.state_dict().key.unwrap().data(),
            vec![0.; 2 * kv * 5 * 2]
        );
    }
    Ok(())
}

#[test]
fn cached_masks_and_failures_preserve_cache_state() -> Result<()> {
    let mut model = MultiheadAttention::new(4, 2, 0.1, &mut Rng::new(2))?;
    let input = values(&[1, 3, 4], 0)?;
    let mut cache = KvCache::with_max_len(3)?;
    assert!(model.forward_cached(&input, &mut cache, None).is_err());
    assert!(cache.is_empty());
    model.eval();
    let prefix = input.narrow(1, 0, 2)?;
    model.forward_cached(&prefix, &mut cache, None)?;
    let saved = cache.state_dict();
    assert!(
        model
            .forward_cached(
                &input.narrow(1, 2, 1)?,
                &mut cache,
                Some(&Tensor::zeros(&[2, 2])?)
            )
            .is_err()
    );
    assert_eq!(cache.len(), 2);
    assert_eq!(
        cache.state_dict().key.unwrap().data(),
        saved.key.as_ref().unwrap().data()
    );
    assert!(model.forward_cached(&prefix, &mut cache, None).is_err());
    assert_eq!(cache.len(), 2);
    let last = input.narrow(1, 2, 1)?;
    let mask = Tensor::from_bool(vec![false, true, false], vec![1, 3])?;
    let output = model.forward_cached(&last, &mut cache, Some(&mask))?;
    let fullmask = Tensor::from_bool(
        vec![false, false, false, false, false, false, false, true, false],
        vec![3, 3],
    )?;
    let full = no_grad(|| {
        model.forward_with_weights(&input, &input, &input, Some(&fullmask), None, true)
    })?
    .0;
    close(&output.data(), &full.narrow(1, 2, 1)?.data(), 1e-11);
    let tracked = parameter(&[1, 1, 4], 1)?;
    let mut empty = KvCache::new();
    assert!(model.forward_cached(&tracked, &mut empty, None).is_err());
    assert!(empty.is_empty());
    let invalid = KvCacheState {
        key: Some(Tensor::ones(&[1, 2, 1, 2])?),
        value: None,
        max_len: None,
    };
    assert!(cache.load_state_dict(&invalid).is_err());
    assert_eq!(cache.len(), 3);
    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.max_len(), Some(3));
    Ok(())
}

#[test]
fn transformer_encoder_and_decoder_cached_execution_matches_full_sequence() -> Result<()> {
    for norm_first in [false, true] {
        let mut config = TransformerConfig::new(4, 2);
        config.feedforward_dim = 7;
        config.dropout = 0.2;
        config.norm_first = norm_first;
        let mut encoder = TransformerEncoder::new(config.clone(), 2, true, &mut Rng::new(6))?;
        encoder.eval();
        let input = values(&[2, 5, 4], 0)?;
        let full = no_grad(|| encoder.forward_masked(&input, None, None, true))?;
        let mut cache = TransformerCache::with_max_len(2, 5)?;
        let mut chunks = Vec::new();
        for (start, len) in [(0, 2), (2, 1), (3, 2)] {
            chunks.push(encoder.forward_cached(
                &input.narrow(1, start, len)?,
                &mut cache,
                None,
                None,
            )?);
        }
        close(&Tensor::concat(&chunks, 1)?.data(), &full.data(), 1e-10);
        assert_eq!(cache.len(), 5);
        let mut decoder = TransformerDecoder::new(config, 2, true, &mut Rng::new(7))?;
        decoder.eval();
        let memory = values(&[2, 3, 4], 1)?;
        let full = no_grad(|| decoder.forward_with_memory(&input, &memory, true))?;
        let mut cache = TransformerCache::new(2);
        let mut chunks = Vec::new();
        for (start, len) in [(0, 1), (1, 3), (4, 1)] {
            chunks.push(decoder.forward_cached_with_memory(
                &input.narrow(1, start, len)?,
                &memory,
                &mut cache,
            )?);
        }
        close(&Tensor::concat(&chunks, 1)?.data(), &full.data(), 1e-10);
        assert_eq!(cache.len(), 5);
    }
    Ok(())
}

#[test]
fn stacked_cache_commit_is_atomic_and_invalid_gqa_is_rejected() -> Result<()> {
    assert!(TransformerCache::with_max_len(0, 0).is_err());
    let multi = MultiheadAttention::with_config(
        MultiheadAttentionConfig::multi_query(8, 4),
        &mut Rng::new(5),
    )?;
    assert_eq!(multi.k_proj.out_features(), 2);
    assert!(
        MultiheadAttention::with_config(
            MultiheadAttentionConfig::grouped_query(8, 4, 3),
            &mut Rng::new(5),
        )
        .is_err()
    );
    let mut config = TransformerConfig::new(4, 2);
    config.feedforward_dim = 6;
    config.dropout = 0.;
    let mut encoder = TransformerEncoder::new(config, 2, true, &mut Rng::new(5))?;
    encoder.eval();
    encoder.norm.as_mut().unwrap().weight = Tensor::ones(&[3])?;
    let mut cache = TransformerCache::new(2);
    assert!(
        encoder
            .forward_cached(&values(&[1, 1, 4], 0)?, &mut cache, None, None)
            .is_err()
    );
    assert!(cache.is_empty());
    let q = Tensor::ones(&[1, 3, 2, 2])?;
    let k = Tensor::ones(&[1, 2, 3, 2])?;
    let v = k.copy();
    assert!(
        scaled_dot_product_attention_with_options(
            &q,
            &k,
            &v,
            None,
            AttentionOptions {
                enable_gqa: true,
                ..Default::default()
            },
            None
        )
        .is_err()
    );
    let q = Tensor::ones(&[1, 2, 2, 2])?;
    let value = Tensor::ones(&[1, 2, 3, 2])?.to_dtype(DType::F32)?;
    assert!(
        scaled_dot_product_attention_with_options(
            &q,
            &k,
            &value,
            None,
            AttentionOptions::default(),
            None
        )
        .is_err()
    );
    let malformed = MultiheadAttentionConfig {
        kv_heads: 3,
        ..MultiheadAttentionConfig::new(8, 4)
    };
    assert!(MultiheadAttention::with_config(malformed, &mut Rng::new(1)).is_err());
    Ok(())
}
