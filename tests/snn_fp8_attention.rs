use xiyiml::{
    DType, Result, Tensor,
    func::{functional_call, functional_call_with_rng},
    nn::{self, Module},
    random::Rng,
    snn::precision::*,
};

fn tensor(data: Vec<f64>, shape: &[usize]) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(data, shape, DType::F32)?;
    x.set_requires_grad(true)?;
    Ok(x)
}

#[test]
fn grouped_cross_attention_and_ste_match_torch_cpu_float8() -> Result<()> {
    for (name, format) in [("e4", Float8::E4M3Fn), ("e5", Float8::E5M2)] {
        let row = |key: &str| -> Vec<f64> {
            let prefix = format!("{name}.{key}\t");
            include_str!("fixtures/snn_fp8_attention.tsv")
                .lines()
                .find_map(|s| s.strip_prefix(&prefix))
                .unwrap()
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect()
        };
        let check = |key: &str, actual: Vec<f64>| {
            let expected = row(key);
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.into_iter().zip(expected) {
                assert!(
                    (a - b).abs() < 5e-6 * (1. + b.abs()),
                    "{name}.{key} {a} vs {b}"
                );
            }
        };
        let q = tensor(row("q"), &[2, 2, 3, 4])?;
        let k = tensor(row("k"), &[2, 1, 4, 4])?;
        let v = tensor(row("v"), &[2, 1, 4, 4])?;
        let mask = Tensor::from_bool(
            vec![
                true, false, true, false, false, false, false, false, false, true, true, true,
            ],
            [3, 4],
        )?;
        let net = Float8Attention::new(
            2,
            4,
            0.,
            32,
            Recipe {
                format,
                ..Default::default()
            },
        )?;
        assert!(
            net.forward_qkv(&q, &k, &v, None, Default::default())
                .is_err()
        );
        let options = nn::AttentionOptions {
            enable_gqa: true,
            scale: Some(0.75),
            ..Default::default()
        };
        let y = PrecisionPolicy::Bf16.run(|| net.forward_qkv(&q, &k, &v, Some(&mask), options))?;
        assert_eq!(y.dtype(), DType::F32);
        check("out", y.data());
        y.square()?.sum()?.backward()?;
        for (key, t) in [("dq", q), ("dk", k), ("dv", v)] {
            check(key, t.grad().unwrap());
        }
    }
    Ok(())
}

#[test]
fn projected_attention_replays_dropout_preserves_parameters_and_accepts_masks() -> Result<()> {
    let mut rng = Rng::new(35);
    let mut cfg = nn::MultiheadAttentionConfig::multi_query(8, 2);
    cfg.dropout = 0.375;
    let src = nn::MultiheadAttention::with_config(cfg.clone(), &mut rng)?;
    src.to_dtype(DType::F32)?;
    let mut layer = Float8MultiheadAttention::from_mha(&src, 2, cfg.dropout, Recipe::default())?;
    assert_eq!(layer.q_proj.weight.id(), src.q_proj.weight.id());
    let x = tensor((0..48).map(|i| f64::from(i) / 48.).collect(), &[2, 3, 8])?;
    let saved = layer.rng_states();
    let p = layer.state_dict();
    let tmp = functional_call_with_rng(&layer, &p, &x, true, &saved)?;
    assert_eq!(layer.rng_states(), saved);
    let live = layer.forward(&x)?;
    assert_eq!(tmp.output.data(), live.data());
    assert_eq!(layer.rng_states(), tmp.rng_states);
    live.square()?.sum()?.backward()?;
    for t in src.parameters() {
        assert!(t.grad().unwrap().iter().all(|g| g.is_finite()));
    }
    layer.eval();
    let out = layer.forward_qkv(&x, &x, &x, None, nn::AttentionOptions::causal_upper_left())?;
    assert_eq!(out.shape(), [2, 3, 8]);
    assert_eq!(
        functional_call(&layer, &p, &x, true)?.data(),
        layer.forward(&x)?.data()
    );
    let mut net = Float8MultiheadAttention::new(cfg, Recipe::default(), &mut rng)?;
    net.load_state_dict(&p)?;
    net.eval();
    assert_eq!(net.forward(&x)?.data(), layer.forward(&x)?.data());
    Ok(())
}

#[test]
fn packed_weight_cache_invalidates_on_update_and_supports_higher_derivatives() -> Result<()> {
    let linear = nn::Linear::new(2, 1, false, &mut Rng::new(7))?;
    linear.to_dtype(DType::F32)?;
    linear.weight.assign(&[1., 2.])?;
    let x = tensor(vec![2., 3.], &[1, 2])?;
    let mut op = Float8Layer::linear(
        &linear,
        Recipe {
            activation: Scaling::Fixed(1.),
            weight: Scaling::Fixed(1.),
            ..Default::default()
        },
    )?;
    let y = op.forward(&x)?;
    assert_eq!(y.item()?, 8.);
    let dx = y.gradients(std::slice::from_ref(&x), None, true)?;
    assert_eq!(
        dx[0]
            .sum()?
            .gradients(std::slice::from_ref(&linear.weight), None, false)?[0]
            .data(),
        [1., 1.]
    );
    linear.weight.assign(&[3., 4.])?;
    assert_eq!(op.forward(&x)?.item()?, 18.);
    op.weight = tensor(vec![1., 1.], &[1, 2])?;
    assert_eq!(op.forward(&x)?.item()?, 5.);
    op.recipe.weight = Scaling::Fixed(128.);
    op.clear_cache();
    assert_eq!(op.forward(&x)?.item()?, 5.);
    Ok(())
}

#[test]
fn restore_packed_storage_rejects_nonfinite_codes_and_geometry() -> Result<()> {
    let x = tensor(vec![1.; 128], &[2, 64])?;
    for fmt in [Float8::E4M3Fn, Float8::E5M2] {
        for scale in [
            Scaling::TensorWise,
            Scaling::RowWise,
            Scaling::BlockWise1x32,
            Scaling::Fixed(1.),
        ] {
            let m = Float8Matrix::pack(&x, fmt, scale)?;
            let r = Float8Matrix::from_parts(
                m.bytes().to_vec(),
                m.scales().to_vec(),
                m.shape(),
                fmt,
                m.scaling(),
            )?;
            assert_eq!(r.unpack()?.data(), m.unpack()?.data());
            assert_eq!(r.storage_bytes(), 128 + 4 * m.scales().len());
            assert!(
                Float8Matrix::from_parts(
                    vec![255; 128],
                    m.scales().to_vec(),
                    m.shape(),
                    fmt,
                    scale
                )
                .is_err()
            );
            assert!(Float8Matrix::from_parts(vec![], vec![0.], [0, 128], fmt, scale).is_err());
        }
    }
    Ok(())
}
