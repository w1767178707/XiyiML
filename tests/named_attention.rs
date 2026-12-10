use xiyiml::{DType, Result, Tensor, func::functional_call, nn::*, no_grad, random::Rng};

fn values(shape: &[usize], dtype: DType) -> Result<Tensor> {
    Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| ((i as f64 + 1.) * 0.37).sin())
            .collect(),
        shape,
        dtype,
    )
}

#[test]
fn named_sequential_uses_consistent_functional_checkpoint_and_mode_paths() -> Result<()> {
    let mut model = Sequential::new()
        .add_named(
            "encoder",
            Sequential::new().add_named("dense", Linear::new(2, 3, true, &mut Rng::new(3))?)?,
        )?
        .add_named("norm", BatchNorm1d::new(3, 1e-5, 0.2)?)?
        .add_named("drop", Dropout::new(0., 91)?)?;
    assert_eq!(
        model.iter_named().map(|(n, _)| n).collect::<Vec<_>>(),
        ["encoder", "norm", "drop"]
    );
    assert_eq!(model.get_parameter("encoder.dense.weight")?.shape(), [3, 2]);
    assert!(model.state_dict().contains_key("norm.running_mean"));
    assert_eq!(model.rng_states()[0].0, "drop.rng");
    let rng = model.rng_states();
    model.load_rng_states(&rng)?;
    for bad in ["", "encoder", "a.b"] {
        assert!(model.push_named(bad, Identity).is_err());
    }
    model.get_named_mut("norm").unwrap().eval();
    let modes = model.named_mode_states();
    model.train();
    model.load_mode_states(&modes)?;
    assert!(!model.get_named("norm").unwrap().is_training());
    let mut pure = Sequential::new()
        .add_named("stem", Linear::new(2, 2, true, &mut Rng::new(4))?)?
        .add_named("relu", Relu)?;
    pure.eval();
    let x = values(&[3, 2], DType::F64)?;
    assert_eq!(
        functional_call(&pure, &pure.state_dict(), &x, true)?.data(),
        pure.forward(&x)?.data()
    );
    let mut mixed = Sequential::new().add_named("1", Identity)?.add(Identity);
    mixed.push(Identity);
    assert_eq!(
        mixed.iter_named().map(|(n, _)| n).collect::<Vec<_>>(),
        ["1", "2", "3"]
    );
    Ok(())
}

#[test]
fn intermediate_features_validate_names_before_forward_and_keep_gradients() -> Result<()> {
    let net = Sequential::new()
        .add_named("input", Linear::new(2, 2, true, &mut Rng::new(8))?)?
        .add_named("relu", Relu)?
        .add_named("stats", BatchNorm1d::new(2, 1e-5, 0.1)?)?;
    let x = values(&[3, 2], DType::F64)?;
    let count = net.get_buffer("stats.num_batches_tracked")?;
    assert!(net.forward_intermediates(&x, &["stats", "typo"]).is_err());
    assert!(net.forward_intermediates(&x, &[])?.is_empty());
    let taps = net.forward_intermediates(&x, &["relu", "input", "relu"])?;
    assert_eq!(taps.len(), 2);
    assert_eq!(taps["relu"].data(), taps["input"].relu()?.data());
    assert_eq!(count.data_i64()?, [0]);
    taps["input"].sum()?.backward()?;
    assert_eq!(net.get_parameter("input.bias")?.grad().unwrap(), [3., 3.]);
    net.forward_intermediates(&x, &["stats"])?;
    assert_eq!(count.data_i64()?, [1]);
    Ok(())
}

#[test]
fn output_only_matches_per_head_and_replays_training_dropout() -> Result<()> {
    let mut layer = MultiheadAttention::new(8, 2, 0.25, &mut Rng::new(4))?;
    let x = values(&[2, 4, 8], DType::F64)?;
    for training in [true, false] {
        if training {
            layer.train();
        } else {
            layer.eval();
        }
        let rng = layer.rng_states();
        let mask = Tensor::from_bool(
            vec![false, true, false, false, false, false, true, false],
            [2, 4],
        )?;
        let (ref_out, mean) = layer.forward_with_weights(&x, &x, &x, None, Some(&mask), true)?;
        let after = layer.rng_states();
        layer.load_rng_states(&rng)?;
        let request = AttentionForward {
            key_padding_mask: Some(&mask),
            causal: true,
            weights: AttentionWeights::PerHead,
            ..Default::default()
        };
        let (out, heads) = layer.forward_with_options(&x, &x, &x, request)?;
        let heads = heads.unwrap();
        assert_eq!(out.data(), ref_out.data());
        assert_eq!(heads.shape(), [2, 2, 4, 4]);
        assert_eq!(mean.data(), heads.mean_axis(1, false)?.data());
        layer.load_rng_states(&rng)?;
        let (plain, weights) = layer.forward_with_options(
            &x,
            &x,
            &x,
            AttentionForward {
                weights: AttentionWeights::None,
                ..request
            },
        )?;
        assert!(weights.is_none());
        assert_eq!(plain.data(), out.data());
        assert_eq!(layer.rng_states(), after);
        let a = plain.sum()?.gradients(&layer.parameters(), None, false)?;
        let b = ref_out.sum()?.gradients(&layer.parameters(), None, false)?;
        assert!(a.iter().zip(b).all(|(a, b)| a.data() == b.data()));
    }
    Ok(())
}

#[test]
fn rowwise_attention_matches_materialized_gqa_rectangles_and_extreme_offsets() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let qb = values(&[2, 3, 4, 5], dtype)?;
        qb.set_requires_grad(true)?;
        let q = qb.transpose(1, 2)?;
        let k = values(&[2, 4, 2, 5], dtype)?.transpose(1, 2)?;
        let v = values(&[2, 4, 2, 7], dtype)?.transpose(1, 2)?;
        for offset in [isize::MIN, -1, 0, 1, isize::MAX] {
            let options = AttentionOptions {
                causal: true,
                causal_offset: offset,
                scale: Some(-0.37),
                enable_gqa: true,
            };
            let f = || scaled_dot_product_attention_with_options(&q, &k, &v, None, options, None);
            let reference = f()?;
            let out = no_grad(f)?;
            assert_eq!(out.shape(), [2, 4, 3, 7]);
            assert_eq!(out.data(), reference.data());
            assert!(!out.requires_grad());
        }
    }
    Ok(())
}

#[test]
fn cached_per_head_returns_incremental_lengths_and_agrees_with_output_only() -> Result<()> {
    let mut mha = MultiheadAttention::with_config(
        MultiheadAttentionConfig {
            kv_heads: 1,
            ..MultiheadAttentionConfig::new(8, 4)
        },
        &mut Rng::new(14),
    )?;
    mha.eval();
    let x = values(&[2, 4, 8], DType::F64)?;
    let (mut a, mut b) = (KvCache::new(), KvCache::new());
    for start in [0, 2] {
        let chunk = x.narrow(1, start, 2)?;
        let (out, heads) =
            mha.forward_cached_with_options(&chunk, &mut a, None, None, AttentionWeights::PerHead)?;
        assert_eq!(heads.unwrap().shape(), [2, 4, 2, start + 2]);
        assert_eq!(mha.forward_cached(&chunk, &mut b, None)?.data(), out.data());
        assert_eq!(a.len(), b.len());
    }
    Ok(())
}

#[test]
fn strided_row_reads_preserve_exact_values_and_empty_softmax_gradients() -> Result<()> {
    let tensor = Tensor::from_i64((0..24).map(|x| i64::MAX - x).collect(), [2, 3, 4, 1])?;
    for axes in [[2, 1, 0, 3], [0, 2, 1, 3], [3, 1, 0, 2], [1, 3, 2, 0]] {
        let t = tensor.permute(&axes)?;
        assert_eq!(
            t.data_i64()?,
            (0..t.numel())
                .map(|i| t.value_i64(i))
                .collect::<Result<Vec<_>>>()?
        );
    }
    let expanded = tensor
        .narrow(1, 0, 1)?
        .expand(&[2, 9, 4, 1])?
        .transpose(0, 2)?;
    assert_eq!(
        expanded.data_i64()?,
        (0..expanded.numel())
            .map(|i| expanded.value_i64(i))
            .collect::<Result<Vec<_>>>()?
    );
    for log in [true, false] {
        let x = Tensor::zeros(&[0, usize::MAX, 3])?;
        x.set_requires_grad(true)?;
        for axis in 0..3 {
            let out = if log {
                x.log_softmax(axis)?
            } else {
                x.softmax(axis)?
            };
            assert_eq!(out.shape(), x.shape());
            let seed = Tensor::zeros(&out.shape())?;
            assert!(
                out.gradients(std::slice::from_ref(&x), Some(&seed), true)?[0]
                    .data()
                    .is_empty()
            );
        }
    }
    Ok(())
}
