use xiyiml::{DType, Result, Tensor, func::functional_call, nn::*, random::Rng};

fn values(shape: &[usize], offset: usize) -> Vec<f64> {
    (0..shape.iter().product())
        .map(|i| (i as f64 * 0.37 + offset as f64 * 0.13).sin() * 0.6)
        .collect()
}

fn parameter(shape: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::parameter(values(shape, offset), shape.to_vec())
}

fn initialize(layer: &impl Module) -> Result<()> {
    for (key, tensor) in layer.named_parameters() {
        let offset = key.bytes().map(usize::from).sum::<usize>() % 101;
        tensor.assign(&values(&tensor.shape(), offset))?;
    }
    Ok(())
}

fn close(key: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{key}");
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a == b || (b.is_finite() && (a - b).abs() <= 1e-9 * (1. + b.abs())),
            "{key}[{index}]: {a} vs {b}"
        );
    }
}

fn reference(prefix: &str, name: &str, actual: &[f64]) {
    let key = format!("{prefix}.{name}=");
    let expected: Vec<f64> = include_str!("fixtures/transformer_options.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&key))
        .unwrap_or_else(|| panic!("no fixture for {key}"))
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    close(&key, actual, &expected);
}

fn check_gradients(prefix: &str, layer: &impl Module, inputs: &[(&str, Tensor)]) {
    for (key, tensor) in inputs {
        reference(prefix, key, &tensor.grad().unwrap());
    }
    for (key, tensor) in layer.named_parameters() {
        reference(prefix, &key, &tensor.grad().unwrap());
    }
}

#[test]
fn projected_extra_tokens_match_pytorch_masks_weights_and_gradients() -> Result<()> {
    for (name, add_bias_kv, add_zero_attn) in [
        ("both", true, true),
        ("bias", true, false),
        ("zero", false, true),
    ] {
        let model = MultiheadAttention::with_extras(
            MultiheadAttentionConfig {
                kdim: 3,
                vdim: 2,
                bias: name != "bias",
                ..MultiheadAttentionConfig::new(4, 2)
            },
            AttentionExtras {
                add_bias_kv,
                add_zero_attn,
            },
            &mut Rng::new(42),
        )?;
        initialize(&model)?;
        let q = parameter(&[2, 2, 4], 1)?;
        let k = parameter(&[2, 3, 3], 2)?;
        let v = parameter(&[2, 3, 2], 3)?;
        let mask = parameter(&[2, 3], 4)?;
        let pad = Tensor::from_bool(vec![false, true, false, true, true, true], [2, 3])?;
        let (out, weights) = model.forward_with_options(
            &q,
            &k,
            &v,
            AttentionForward {
                attn_mask: Some(&mask),
                key_padding_mask: Some(&pad),
                weights: AttentionWeights::PerHead,
                ..Default::default()
            },
        )?;
        let weights = weights.unwrap();
        reference(name, "out", &out.data());
        reference(name, "weights", &weights.data());
        let fast = model.forward_qkv(&q, &k, &v, Some(&mask), Some(&pad), false)?;
        reference(name, "out", &fast.data());
        let unmasked = model.forward_qkv(&q, &k, &v, None, None, false)?;
        close(
            "cross",
            &model.forward_multi(&[&q, &k, &v])?[0].data(),
            &unmasked.data(),
        );
        for causal in [false, true] {
            let graph = ForwardGraph::build_multi(3, |g, x| {
                Ok(vec![
                    g.multihead_attention(x[0], x[1], x[2], &model, causal)?,
                ])
            })?;
            let got = graph.forward_multi(&[&q, &k, &v])?;
            let expected = model.forward_qkv(&q, &k, &v, None, None, causal)?;
            close("graph cross", &got[0].data(), &expected.data());
            assert_eq!(graph.parameters().len(), model.parameters().len());
            assert_eq!(
                graph.named_parameters().len(),
                model.named_parameters().len()
            );
        }
        assert!(model.forward_multi(&[&q, &k]).is_err());
        out.square()?
            .sum()?
            .add(&weights.square()?.sum()?.scale(0.25)?)?
            .backward()?;
        check_gradients(
            name,
            &model,
            &[("q", q), ("k", k), ("v", v), ("mask", mask)],
        );
        assert_eq!(model.state_dict().contains_key("bias_k"), add_bias_kv);
        assert_eq!(model.state_dict().contains_key("bias_v"), add_bias_kv);
    }
    Ok(())
}

#[test]
fn causal_cache_keeps_only_real_tokens_with_grouped_heads() -> Result<()> {
    let mut layer = MultiheadAttention::with_extras(
        MultiheadAttentionConfig::grouped_query(8, 4, 2),
        AttentionExtras {
            add_bias_kv: true,
            add_zero_attn: true,
        },
        &mut Rng::new(5),
    )?;
    layer.eval();
    layer.to_dtype(DType::F32)?;
    assert_eq!(layer.bias_kv().unwrap()[0].shape(), [1, 1, 4]);
    let x = Tensor::new_with_dtype(values(&[2, 4, 8], 2), [2, 4, 8], DType::F32)?;
    let (expected, weights) = layer.forward_with_weights(&x, &x, &x, None, None, true)?;
    assert_eq!(weights.shape(), [2, 4, 6]);
    let mut cache = KvCache::new();
    for start in [0, 2] {
        let part = x.narrow(1, start, 2)?;
        let (out, w) = layer.forward_cached_with_weights(&part, &mut cache, None, None)?;
        assert_eq!(cache.len(), start + 2);
        assert_eq!(w.shape(), [2, 2, start + 4]);
        for (a, b) in out.data().iter().zip(expected.narrow(1, start, 2)?.data()) {
            assert!((a - b).abs() < 2e-6);
        }
    }
    let wrong = Tensor::full(&[2, 6], 0., DType::F32)?;
    assert!(
        layer
            .forward_qkv(&x, &x, &x, None, Some(&wrong), false)
            .is_err()
    );
    Ok(())
}

#[test]
fn bias_free_transformer_with_silu_matches_pytorch() -> Result<()> {
    let config = TransformerConfig {
        activation: TransformerActivation::Custom(Tensor::silu),
        feedforward_dim: 5,
        dropout: 0.,
        ..TransformerConfig::new(4, 2)
    };
    let model = Transformer::new(config.with_bias(false), 1, 1, &mut Rng::new(14))?;
    initialize(&model)?;
    assert_eq!(model.parameters().len(), 23);
    assert!(
        model
            .named_parameters()
            .iter()
            .all(|(key, _)| key.ends_with(".weight"))
    );
    let source = parameter(&[2, 3, 4], 5)?;
    let target = parameter(&[2, 2, 4], 6)?;
    let out = model.forward_multi(&[&source, &target])?.remove(0);
    reference("transformer", "out", &out.data());
    out.square()?.sum()?.backward()?;
    check_gradients(
        "transformer",
        &model,
        &[("source", source), ("target", target)],
    );
    assert!(model.encoder.layers[0].forward_graph()?.is_none());
    let mut graph = ForwardGraph::new();
    let x = graph.input();
    assert!(
        graph
            .encoder_layer(x, &model.encoder.layers[0], false)
            .is_err()
    );
    assert!(graph.decoder(x, x, &model.decoder, false).is_err());
    assert!(graph.operations().is_empty());
    Ok(())
}

#[test]
fn scale_only_layer_norm_and_custom_encoder_decoder_preserve_state() -> Result<()> {
    let norm = LayerNorm::new(4, 1e-5)?.with_bias(false);
    norm.bias.assign(&[9.; 4])?;
    let x = parameter(&[2, 4], 9)?;
    let z = parameter(&[2, 4], 10)?;
    let state = norm.state_dict();
    assert!(state.contains_key("weight") && !state.contains_key("bias"));
    let expected = functional_call(&norm, &state, &x, true)?.add(&z)?;
    let decoder = ForwardGraph::build_multi(2, |g, xs| Ok(vec![g.add(xs[0], xs[1])?]))?;
    let model = Transformer::from_modules(norm, decoder);
    model.load_state_dict(&model.state_dict())?;
    let out = model.forward_pair(&x, &z)?;
    close("pair", &out.data(), &expected.data());
    assert!(model.state_dict().contains_key("encoder.weight"));
    out.square()?.sum()?.backward()?;
    assert!(model.encoder.weight.grad().is_some());
    assert!(model.encoder.bias.grad().is_none());
    assert!(model.forward_multi(&[&x]).is_err());
    Ok(())
}

#[test]
fn varlen_mixed_gqa_matches_pytorch_per_sequence() -> Result<()> {
    for (name, window_size) in [("full", [-1, -1]), ("window", [1, 1]), ("causal", [-1, 0])] {
        let q = parameter(&[9, 4, 3], 7)?;
        let k = parameter(&[9, 2, 3], 8)?;
        let v = parameter(&[9, 2, 2], 9)?;
        let options = VarlenAttentionOptions {
            enable_gqa: true,
            window_size,
            scale: Some(0.75),
            ..VarlenAttentionOptions::new(&[0, 2, 5, 8, 9], &[0, 4, 6, 8, 9])
        };
        let y = varlen_attn(&q, &k, &v, options)?;
        let (aux, lse) = varlen_attn_with_lse(&q, &k, &v, options)?;
        assert_eq!(y.shape(), [9, 4, 2]);
        assert_eq!(lse.shape(), [4, 9]);
        reference(name, "out", &y.data());
        reference(name, "out", &aux.data());
        reference(name, "lse", &lse.data());
        y.square()?.sum()?.backward()?;
        for (key, t) in [("q", &q), ("k", &k), ("v", &v)] {
            reference(name, key, &t.grad().unwrap());
        }
        lse.sum()?.backward()?;
        assert!(
            q.grad()
                .unwrap()
                .iter()
                .chain(&k.grad().unwrap())
                .all(|x| x.is_finite())
        );
    }
    Ok(())
}

#[test]
fn varlen_cache_respects_pages_valid_prefixes_and_output_validation() -> Result<()> {
    let q = Tensor::new(values(&[3, 2, 2], 7), [3, 2, 2])?;
    let k = Tensor::new(values(&[4, 2, 2, 2], 8), [4, 2, 2, 2])?;
    let v = Tensor::new(values(&[4, 2, 2, 1], 9), [4, 2, 2, 1])?;
    let table = Tensor::from_i64(vec![2, 1, 0, -1], [2, 2])?;
    let mut pages = VarlenAttentionOptions::paged(&[0, 1, 3], &[3, 2], &table);
    pages.window_size = [-1, 0];
    let out = Tensor::zeros(&[3, 2, 1])?;
    varlen_attn_out(&out, &q, &k, &v, pages)?;
    let mut packed = VarlenAttentionOptions::new(&[0, 1, 3], &[0, 4, 6]);
    packed.seqused_k = Some(&[3, 2]);
    packed.window_size = [-1, 0];
    let keys = k.index_select(0, &[2, 1, 0])?.reshape(&[6, 2, 2])?;
    let values = v.index_select(0, &[2, 1, 0])?.reshape(&[6, 2, 1])?;
    let expected = varlen_attn(&q, &keys, &values, packed)?;
    close("pages", &out.data(), &expected.data());
    let snapshot = out.data();
    pages.seqused_k = Some(&[3, 3]);
    assert!(varlen_attn_out(&out, &q, &k, &v, pages).is_err());
    assert_eq!(out.data(), snapshot);
    packed.max_k = Some(2);
    assert!(varlen_attn(&q, &keys, &values, packed).is_err());
    packed.max_k = None;
    q.set_requires_grad(true)?;
    assert!(varlen_attn(&q, &keys, &values, packed).is_err());
    Ok(())
}

#[test]
fn varlen_empty_sequences_and_bad_offsets() -> Result<()> {
    let empty = Tensor::zeros(&[0, 1, 2])?;
    let (y, lse) = varlen_attn_with_lse(
        &empty,
        &empty,
        &empty,
        VarlenAttentionOptions::new(&[0], &[0]),
    )?;
    assert_eq!(y.shape(), [0, 1, 2]);
    assert_eq!(lse.shape(), [1, 0]);
    let q = parameter(&[3, 1, 2], 1)?;
    let k = parameter(&[4, 1, 2], 2)?;
    let v = parameter(&[4, 1, 3], 3)?;
    let o = VarlenAttentionOptions::new(&[0, 0, 2, 3], &[0, 2, 2, 4]);
    let (y, lse) = varlen_attn_with_lse(&q, &k, &v, o)?;
    assert_eq!(&y.data()[..6], &[0.; 6]);
    assert_eq!(&lse.data()[..2], &[f64::NEG_INFINITY; 2]);
    let z = varlen_attn(&q, &k, &v, o)?;
    close("empty", &z.data(), &y.data());
    z.sum()?.backward()?;
    assert_eq!(&q.grad().unwrap()[..4], &[0.; 4]);
    assert_eq!(&v.grad().unwrap()[..6], &[0.; 6]);
    for cu in [&[0, 2, 1, 3], &[1, 1, 2, 3], &[0, 1, 2, 4]] {
        assert!(varlen_attn(&q, &k, &v, VarlenAttentionOptions { cu_seq_q: cu, ..o }).is_err());
    }
    for scale in [0., -1., f64::NAN] {
        assert!(
            varlen_attn(
                &q,
                &k,
                &v,
                VarlenAttentionOptions {
                    scale: Some(scale),
                    ..o
                }
            )
            .is_err()
        );
    }
    assert!(
        varlen_attn(
            &q,
            &k,
            &v,
            VarlenAttentionOptions {
                window_size: [-2, 1],
                ..o
            }
        )
        .is_err()
    );
    Ok(())
}
