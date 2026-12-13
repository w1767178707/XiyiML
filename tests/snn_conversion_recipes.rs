use xiyiml::snn::conversion::transformer::qwen2::*;
fn qwen_config() -> Qwen2Config {
    Qwen2Config {
        vocab_size: 9,
        hidden_size: 8,
        intermediate_size: 12,
        layers: 1,
        heads: 2,
        kv_heads: 1,
        rope_theta: 10000.,
        rms_eps: 1e-6,
        tie_embeddings: false,
    }
}
fn qwen_close(t: &Tensor, reference: &[f64]) {
    assert_eq!(t.numel(), reference.len());
    for (i, (&a, &b)) in t.data().iter().zip(reference).enumerate() {
        assert!(
            (a - b).abs() <= 4e-6 * (1. + b.abs()),
            "logit {i}: {a} != {b}"
        )
    }
}

#[test]
fn qwen2_causal_gqa_all_encodings_and_cache_match_reference() -> Result<()> {
    let net = Qwen2::new(qwen_config(), &mut Rng::new(1))?;
    net.to_dtype(DType::F32)?;
    for (name, value) in net.named_parameters() {
        value.assign(&row(&format!("qwen.{name}")))?;
    }
    let x = Tensor::from_i64(vec![1, 2, 4, 0, 5, 3, 1, 6], [2, 4])?;
    let m = Tensor::from_bool(
        vec![false, true, true, true, true, true, true, true],
        [2, 4],
    )?;
    let cfg = Qwen2CalibrationConfig {
        time_steps: 6,
        levels: 4,
        ..Default::default()
    };
    let cal = net.calibrate([(&x, Some(&m))], cfg)?;
    assert_eq!(cal.valid_tokens(), 7);
    let mut scales = cal.scales();
    assert_eq!(scales.len(), 5);
    for value in scales.values_mut() {
        *value = Tensor::full(&value.shape(), 0.21, DType::F32)?;
    }
    let art = net.calibration_from_scales(cfg, &scales, 7)?;
    for (key, mode) in [
        ("exact_td", Qwen2Encoding::ExactTd),
        ("signed_if", Qwen2Encoding::SignedIf(&art)),
        ("qcfs_sg", Qwen2Encoding::QcfsSg(&art)),
    ] {
        let logits = net.logits(&x, Some(&m), mode, None)?;
        let reference = row(&format!("qwen.{key}"));
        qwen_close(&logits, &reference);
        let mut cache = Qwen2Cache::default();
        let mut chunks = vec![];
        for (i, n) in [(0, 2), (2, 1), (3, 1)] {
            let y = net.logits(
                &x.narrow(1, i, n)?,
                Some(&m.narrow(1, i, n)?),
                mode,
                Some(&mut cache),
            )?;
            assert_eq!(cache.tokens(), i + n);
            assert!(!y.requires_grad());
            chunks.push(y);
        }
        qwen_close(&Tensor::concat(&chunks, 1)?, &reference);
        assert!(cache.reorder(&[0, 3]).is_err());
        cache.reorder(&[1, 0, 1])?;
        let token = Tensor::from_i64(vec![2, 2, 2], [3, 1])?;
        let ext = net.logits(&token, None, mode, Some(&mut cache))?;
        close(&ext.select(0, 0)?, &ext.select(0, 2)?.data());
        assert_eq!(cache.tokens(), 5);
        assert!(net.logits(&x, None, mode, Some(&mut cache)).is_err());
        assert_eq!(cache.tokens(), 5);
        cache.clear();
        assert_eq!(cache.tokens(), 0);
        if key == "qcfs_sg" {
            logits.square()?.sum()?.backward()?;
            for (name, parameter) in net.named_parameters() {
                let grad = parameter.grad().unwrap();
                assert!(grad.iter().all(|v| v.is_finite()), "{name}");
                assert!(grad.iter().any(|v| *v != 0.), "{name}");
            }
        }
    }
    assert_eq!(art.statistics().len(), 5);
    Ok(())
}

#[test]
fn qwen2_reservoir_determinism_cache_guards_generation_and_scale_schema() -> Result<()> {
    let net = Qwen2::new(
        Qwen2Config {
            layers: 2,
            tie_embeddings: true,
            ..qwen_config()
        },
        &mut Rng::new(12),
    )?;
    let x = Tensor::from_i64(vec![1, 2, 4, 0, 5, 3, 1, 6], [2, 4])?;
    let config = Qwen2CalibrationConfig {
        time_steps: 5,
        levels: 5,
        quantile: 0.8,
        reservoir_size: 3,
        seed: 7,
    };
    let cal = net.calibrate([(&x, None), (&x, None)], config)?;
    let again = net.calibrate([(&x, None), (&x, None)], config)?;
    assert_eq!(cal.valid_tokens(), 16);
    let mut scales = cal.scales();
    assert_eq!(scales.len(), 9);
    for (k, v) in again.scales() {
        assert_eq!(scales[&k].data(), v.data())
    }
    scales.remove("layer.0.query");
    assert!(net.calibration_from_scales(config, &scales, 16).is_err());
    let mut cache = Qwen2Cache::default();
    let mode = Qwen2Encoding::SignedIf(&cal);
    net.logits(&x, None, mode, Some(&mut cache))?;
    assert!(
        net.logits(&x, None, Qwen2Encoding::ExactTd, Some(&mut cache))
            .is_err()
    );
    assert!(
        net.logits(&x, None, Qwen2Encoding::SignedIf(&again), Some(&mut cache))
            .is_err()
    );
    let mut y = x.clone();
    for _ in 0..3 {
        let next = net.logits(&y, None, mode, None)?.select(1, -1)?.argmax(1)?;
        y = Tensor::concat(
            &[
                y,
                Tensor::from_i64(next.into_iter().map(|v| v as i64).collect(), [2, 1])?,
            ],
            1,
        )?;
    }
    assert_eq!(net.generate(&x, None, mode, 3)?.data_i64()?, y.data_i64()?);
    let p = net.parameters()[0].clone();
    p.assign(&p.data())?;
    assert!(net.logits(&x, None, mode, Some(&mut cache)).is_err());
    assert_eq!(cache.tokens(), 4);
    assert!(
        net.calibrate(
            [(&x, None)],
            Qwen2CalibrationConfig {
                levels: 6,
                ..config
            }
        )
        .is_err()
    );
    assert!(
        net.logits(&Tensor::from_i64(vec![-1], [1, 1])?, None, mode, None)
            .is_err()
    );
    Ok(())
}
use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, Sequential},
    random::Rng,
    snn::conversion::{ConversionGraph, transformer::*},
};

fn row(name: &str) -> Vec<f64> {
    include_str!("fixtures/snn_conversion_recipes.tsv")
        .lines()
        .find_map(|r| r.strip_prefix(&format!("{name}\t")))
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}
fn close(x: &Tensor, y: &[f64]) {
    assert_eq!(x.numel(), y.len());
    for (i, (actual, expected)) in x.data().iter().zip(y).enumerate() {
        assert!(
            (actual - expected).abs() < 2e-10,
            "at {i}: {actual} vs {expected}"
        )
    }
}
fn model() -> Result<nn::MultiheadAttention> {
    let mut model = nn::MultiheadAttention::new(4, 2, 0.1, &mut Rng::new(123))?;
    model.eval();
    for (i, layer) in [&model.q_proj, &model.k_proj, &model.v_proj]
        .iter()
        .enumerate()
    {
        layer
            .weight
            .assign(&row("qkv.weight")[i * 16..i * 16 + 16])?;
        layer
            .bias
            .as_ref()
            .unwrap()
            .assign(&row("qkv.bias")[i * 4..i * 4 + 4])?;
    }
    model.out_proj.weight.assign(&row("proj.weight"))?;
    model
        .out_proj
        .bias
        .as_ref()
        .unwrap()
        .assign(&row("proj.bias"))?;
    Ok(model)
}
fn frames() -> Result<Tensor> {
    Tensor::new(row("input"), [13, 1, 3, 4])
}
fn chunks(plan: &TemporalGraph<'_>, sequence: &Tensor, reference: &[f64]) -> Result<()> {
    let (all, end) = plan.run(std::slice::from_ref(sequence), None)?;
    assert_eq!(end.steps(), 13);
    close(&all, reference);
    let (y, carry) = plan.run(&[sequence.narrow(0, 0, 4)?], None)?;
    let (z, finish) = plan.run(&[sequence.narrow(0, 4, 9)?], Some(&carry))?;
    assert_eq!(finish.steps(), 13);
    close(&Tensor::concat(&[y, z], 0)?, reference);
    close(finish.cumulative_output(), &all.sum_dim(0, false)?.data());
    Ok(())
}

#[test]
fn spike_zip_vit_with_and_without_softmax_matches_cpu_reference() -> Result<()> {
    let m = model()?;
    let x = frames()?;
    let q = SpikeZipThreshold {
        threshold: 0.125,
        levels: 16,
        symmetric: true,
    };
    for softmax in [true, false] {
        let conf = SpikeZipAttention {
            query: q,
            key: q,
            value: q,
            scores: q,
            context: q,
            projection: Some(q),
            bias_steps: 1,
            softmax,
        };
        let op = TemporalGraph::spike_zip_attention(&m, conf, None)?;
        chunks(&op, &x, &row(if softmax { "vit1" } else { "vit0" }))?;
    }
    Ok(())
}

#[test]
fn sta_thresholds_spikes_and_bias_match_cpu_reference() -> Result<()> {
    let m = model()?;
    let x = frames()?;
    let data = [[x.select(0, 0)?], [x.narrow(0, 1, 2)?.sum_dim(0, false)?]];
    for (mode, threshold) in [("max", StaThreshold::Max), ("mse", StaThreshold::Mse)] {
        let mut op = TemporalGraph::new(1)?;
        op.layer("proj", op.input(0)?, &m.out_proj)?;
        let plan = op.calibrate_sta(
            &data,
            StaConfig {
                time_steps: 13,
                threshold,
                spike_linear: true,
                momentum: 0.25,
                ..Default::default()
            },
        )?;
        let (name, scale) = plan.sta_scales().next().unwrap();
        assert_eq!(name, "proj");
        close(&scale, &row(&format!("scale_{mode}")));
        chunks(&plan, &x, &row(&format!("sta_{mode}")))?;
    }
    let mut op = TemporalGraph::new(1)?;
    let idx = op.input(0)?;
    let q = SpikeZipThreshold {
        threshold: 1.,
        levels: 16,
        symmetric: true,
    };
    op.apply("unused", &[idx], StageKind::Other, |v| v[0].relu())?;
    op.layer("proj", idx, &m.out_proj)?;
    let plan = op.spike_zip(&[("unused", q)], 5)?;
    chunks(&plan, &x, &row("affine"))?;
    m.out_proj.weight.assign(&m.out_proj.weight.data())?;
    assert!(plan.run(&[x], None).is_err());
    Ok(())
}

#[test]
fn automatic_encoder_decoder_trace_matches_masked_outputs_and_gradients() -> Result<()> {
    for norm_first in [true, false] {
        let mut cfg = nn::TransformerConfig::new(4, 2);
        cfg.feedforward_dim = 6;
        cfg.norm_first = norm_first;
        cfg.activation = if norm_first {
            nn::TransformerActivation::Gelu
        } else {
            nn::TransformerActivation::Relu
        };
        let mut m = nn::Transformer::new(cfg, 2, 1, &mut Rng::new(6))?;
        assert!(TemporalGraph::transformer(&m, Default::default(), Default::default()).is_err());
        m.eval();
        let pad = Tensor::from_bool(vec![false, false, true], [1, 3])?;
        let src = EncoderMasks {
            padding: Some(&pad),
            ..Default::default()
        };
        let tgt = nn::DecoderMasks {
            memory_padding: Some(&pad),
            causal: true,
            ..Default::default()
        };
        let plan = TemporalGraph::transformer(&m, src, tgt)?;
        assert!(
            plan.stages()
                .any(|(k, ty)| k == "decoder.layers.0.cross_attn" && ty == StageKind::Attention)
        );
        let x = Tensor::parameter(row("input")[0..36].to_vec(), [3, 1, 3, 4])?;
        let z = Tensor::parameter(row("input")[36..60].to_vec(), [3, 1, 2, 4])?;
        let (a, state) = plan.step(&[x.select(0, 0)?, z.select(0, 0)?], None)?;
        let (b, state) = plan.run(&[x.narrow(0, 1, 2)?, z.narrow(0, 1, 2)?], Some(&state))?;
        let seq = Tensor::concat(&[a.unsqueeze(0)?, b], 0)?;
        let total = seq.sum_dim(0, false)?;
        let dense = m.forward_masked(
            &x.sum_dim(0, false)?,
            &z.sum_dim(0, false)?,
            src.mask,
            src.padding,
            src.causal,
            tgt,
        )?;
        close(&total, &dense.data());
        close(state.cumulative_output(), &dense.data());
        assert!(!state.detach().cumulative_output().requires_grad());
        let leaves = [
            x.clone(),
            z.clone(),
            m.encoder.layers[0].linear1.weight.clone(),
            m.decoder.layers[0].cross_attn.v_proj.weight.clone(),
        ];
        let grad = |v: &Tensor| {
            v.mul(&x.select(0, 0)?.narrow(1, 0, 2)?)?
                .sum()?
                .gradients(&leaves, None, false)
        };
        for (i, (a, b)) in grad(&total)?.iter().zip(grad(&dense)?).enumerate() {
            assert!(b.data().iter().any(|v| v.abs() > 1e-8), "gradient {i}");
            close(a, &b.data());
        }
        let plan = plan.calibrate_sta(
            [[x.sum_dim(0, false)?, z.sum_dim(0, false)?]],
            StaConfig {
                threshold: StaThreshold::Max,
                ..Default::default()
            },
        )?;
        assert!(plan.sta_scales().count() >= 13);
        let (a, _) = plan.run(&[x, z], None)?;
        assert!(a.data().iter().all(|v| v.is_finite()));
        assert!(!a.requires_grad());
    }
    Ok(())
}

#[test]
fn residual_graph_and_marked_operations_preserve_shared_values_and_reject_state_mismatch()
-> Result<()> {
    let mut encoder = nn::TransformerEncoder::new(
        nn::TransformerConfig {
            feedforward_dim: 4,
            ..nn::TransformerConfig::new(4, 2)
        },
        1,
        true,
        &mut Rng::new(8),
    )?;
    encoder.eval();
    let mut block = Sequential::new()
        .add(nn::Residual {
            branch: Sequential::new().add(encoder),
        })
        .add(nn::Gelu);
    block.eval();
    let mut graph = ConversionGraph::new();
    let x = graph.input();
    let y = graph.apply("branch", x, &block)?;
    let out = graph.concat(&[x, y, y], 2)?;
    let plan = graph.temporal(out)?;
    let sequence = frames()?;
    let (v, s) = plan.run(std::slice::from_ref(&sequence), None)?;
    close(
        &v.sum_dim(0, false)?,
        &graph.forward(out, &sequence.sum_dim(0, false)?)?.data(),
    );
    let other = TemporalGraph::sequential(&block)?;
    assert!(
        other
            .run(std::slice::from_ref(&sequence), Some(&s))
            .is_err()
    );
    assert!(
        plan.step(&[Tensor::full(&[1, 3, 4], 1., DType::F32)?], Some(&s))
            .is_err()
    );
    assert!(plan.run(&[], None).is_err());
    let mut f = TemporalGraph::new(2)?;
    let (a, b) = (f.input(0)?, f.input(1)?);
    assert!(f.add("bad", a, other.input(0)?).is_err());
    f.apply("product", &[a, b], StageKind::Other, |v| v[0].mul(&v[1]))?;
    let xs = [sequence.clone(), sequence.clone()];
    let (all, before) = f.run(&xs, None)?;
    close(
        &all.sum_dim(0, false)?,
        &sequence.sum_dim(0, false)?.square()?.data(),
    );
    f.add("sum", a, b)?;
    assert!(f.run(&xs, Some(&before)).is_err());
    let mut op = TemporalGraph::new(1)?;
    op.apply("x", &[op.input(0)?], StageKind::Attention, |s| {
        Ok(s[0].clone())
    })?;
    assert!(
        op.calibrate_sta(
            [[sequence]],
            StaConfig {
                time_steps: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    Ok(())
}
