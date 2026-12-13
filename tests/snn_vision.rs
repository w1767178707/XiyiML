use xiyiml::{
    DType, Result, Tensor,
    func::functional_call,
    nn::{Module, ModuleExt, Sequential},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{layer::MultiDimensionalAttention, models::*},
};

fn pattern(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let h = (i as u64 * 7919 + seed as u64 * 617) % 1048576;
            ((h * h % 1048576) as f64 - 524288.) / 524288.
        })
        .collect()
}

fn residual(kind: &str) -> MsResNetConfig {
    let mut cfg = match kind {
        "ms" => MsResNetConfig::ms_resnet18(),
        "maxres" => MsResNetConfig::max_resnet18(),
        _ => {
            let mut cfg = MsResNetConfig::att_ms_resnet18();
            cfg.block = MsBlock::Attention {
                reduction: 1,
                dropout: 0.,
            };
            cfg
        }
    };
    cfg.steps = 3;
    cfg.classes = 3;
    cfg.in_channels = 2;
    cfg.stem_kernel = 3;
    cfg.stem_stride = 1;
    cfg.base_channels = 2;
    cfg.stages = vec![(3, 1), (4, 1), (5, 1)];
    cfg
}
fn sdt(ratio: f64) -> SpikeDrivenTransformerConfig {
    SpikeDrivenTransformerConfig {
        steps: 3,
        in_channels: 2,
        classes: 3,
        dim: 8,
        heads: 2,
        depth: 1,
        mlp_ratio: ratio,
        pooling: [false, true, true, false],
        ..Default::default()
    }
}
fn snas_cell(feedback: bool) -> SnasCellConfig {
    let mut c = SnasCellConfig::new(
        [[0, 2, 3, 1], [1, 0, 2, 4], [4, 3, 0, 2], [3, 0, 1, 0]],
        feedback,
    );
    c.threshold = 0.37;
    c
}

fn dhs_config() -> SpikeDhsConfig {
    SpikeDhsConfig {
        in_channels: 2,
        steps: 2,
        classes: 3,
        width: 1,
        auxiliary: [3, 5],
    }
}

#[derive(Debug)]
struct BothHeads(SpikeDhs);
impl Module for BothHeads {
    fn parameters(&self) -> Vec<Tensor> {
        self.0.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.0.named_parameters()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (y, aux) = self.0.forward_with_aux(x)?;
        Tensor::concat(&[y, aux.unwrap()], 1)
    }
}
fn make(name: &str, rng: &mut Rng) -> Result<(Sequential, Vec<usize>)> {
    let mut shape = vec![2, 3, 2, 9, 7];
    let mut cell = Cell::default();
    cell.config.threshold = 0.31;
    let net = match name {
        "token" | "channel" => {
            shape = vec![2, 3, 4, 7];
            qk_attention(
                4,
                2,
                if name == "token" {
                    QkAxis::Token
                } else {
                    QkAxis::Channel
                },
                cell,
                0.31,
                rng,
            )?
        }
        "driven" | "driven_eval" => {
            shape = vec![2, 3, 4, 3, 4];
            spike_driven_self_attention(4, 2, cell, 0.31, rng)?
        }
        "ms" | "maxres" | "attms" => residual(name).build(rng)?,
        "masnn" => {
            shape = vec![2, 3, 2, 8, 6];
            MasnnConfig {
                steps: 3,
                classes: 3,
                input_size: [8, 6],
                stages: vec![(2, 1), (3, 2)],
                hidden: 7,
                time_reduction: 1,
                channel_reduction: 1,
                ..Default::default()
            }
            .build(rng)?
        }
        "qk" => QkFormerConfig {
            steps: 3,
            in_channels: 2,
            classes: 3,
            dim: 8,
            depths: [1; 3],
            heads: [1, 2, 2],
            mlp_ratio: 2.,
            ..Default::default()
        }
        .build(rng)?,
        "max" | "cifar" => MaxFormerConfig {
            steps: 3,
            in_channels: 2,
            classes: 3,
            dim: 8,
            depths: [1; 3],
            mlp_ratio: 2.,
            ..if name == "max" {
                MaxFormerConfig::default()
            } else {
                MaxFormerConfig::cifar()
            }
        }
        .build(rng)?,
        "sdt1" => sdt(1.).build(rng)?,
        "sdt2" => sdt(2.).build(rng)?,
        "dhs_stem" | "dhs_cell" => {
            let net = if name == "dhs_stem" {
                shape = vec![2, 3, 2, 4, 4];
                SpikeDhs::stem(2, 3, rng)?
            } else {
                shape = vec![2, 3, 3, 4, 4];
                SpikeDhs::cell(2, 1, 3, rng)?
            };
            net.dgs_init_stage()?;
            Sequential::new().add(net)
        }
        "dhs" => {
            shape = vec![2, 2, 32, 32];
            let net = dhs_config().build(rng)?;
            net.dgs_init_stage()?;
            Sequential::new().add(BothHeads(net))
        }
        "forward" | "feedback" => {
            shape = vec![2, 3, 2, 4, 4];
            snas_cell(name == "feedback").build(2, rng)?
        }
        "snas" => {
            shape = vec![2, 2, 8, 8];
            SnasNetConfig {
                steps: 3,
                classes: 3,
                input_size: 8,
                in_channels: 2,
                width: 2,
                hidden: 7,
                dropout: 0.,
                ..SnasNetConfig::cifar100(snas_cell(true))
            }
            .build(rng)?
        }
        _ => panic!("unknown reference {name}"),
    };
    Ok((net, shape))
}
fn reference_values(text: &str) -> Vec<f64> {
    text.split(',').map(|v| v.parse().unwrap()).collect()
}
fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= 2e-7 * (1. + y.abs()))
}
fn check(row: &str) -> Result<()> {
    let mut v = row.split('\t');
    let name = v.next().unwrap();
    let (mut net, shape) = make(name, &mut Rng::new(9))?;
    if name.ends_with("_eval") {
        net.eval();
    }
    for (key, p) in net.named_parameters() {
        let mut center = if key.ends_with(".bias") {
            if name == "masnn" { 0.63 } else { 0.21 }
        } else if p.ndim() == 1 {
            1.05
        } else {
            0.
        };
        if name.starts_with("dhs") {
            if key.contains("_s0.") || key.contains("_s1.") {
                center += 0.07;
            }
            if key.contains("_b0.") || key.contains("_b1.") {
                center -= 0.11;
            }
        }
        let mut values = pattern(p.numel(), p.numel());
        for a in &mut values {
            *a = *a * 0.25 + center;
        }
        p.assign(&values)?;
    }
    let x = Tensor::parameter(pattern(shape.iter().product(), 7), shape)?;
    let y = net.forward(&x)?;
    let target = reference_values(v.next().unwrap());
    assert!(
        close(&y.data(), &target),
        "{name}: output mismatch: {:?} vs {:?}",
        y.data(),
        target
    );
    y.mul(&Tensor::new(pattern(y.numel(), 13), y.shape())?)?
        .sum()?
        .backward()?;
    let expected = reference_values(v.next().unwrap());
    let actual = x.grad().unwrap();
    let delta = actual
        .iter()
        .zip(&expected)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max);
    assert!(
        close(&actual, &expected),
        "{name}: input gradient max absolute error {delta}"
    );
    let mut fingerprints = v.map(reference_values).collect::<Vec<_>>();
    for (key, p) in net.named_parameters() {
        let g = p.grad().unwrap();
        let fingerprint = [
            g.len() as f64,
            g.iter().sum(),
            g.iter().map(|x| x * x).sum(),
            g.iter().zip(pattern(g.len(), 9)).map(|(x, y)| x * y).sum(),
        ];
        let index = fingerprints
            .iter()
            .position(|expected| close(&fingerprint, expected))
            .unwrap_or_else(|| panic!("{name}: no matching gradient for {key} {fingerprint:?}"));
        fingerprints.swap_remove(index);
    }
    assert!(fingerprints.is_empty());
    Ok(())
}
#[test]
fn spikingjelly_independent_attention_forward_and_vjp() -> Result<()> {
    for row in include_str!("fixtures/snn_vision.tsv").lines().take(4) {
        check(row)?;
    }
    Ok(())
}
#[test]
fn spikingjelly_ms_max_att_resnets_and_masnn() -> Result<()> {
    for row in include_str!("fixtures/snn_vision.tsv")
        .lines()
        .skip(4)
        .take(4)
    {
        check(row)?;
    }
    Ok(())
}
#[test]
fn spikingjelly_qkformer_maxformer_and_sdt() -> Result<()> {
    let rows = include_str!("fixtures/snn_vision.tsv")
        .lines()
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 19);
    for row in &rows[8..13] {
        check(row)?;
    }
    Ok(())
}

#[test]
fn spikingjelly_snas_forward_feedback_and_classifier() -> Result<()> {
    for row in include_str!("fixtures/snn_vision.tsv")
        .lines()
        .skip(13)
        .take(3)
    {
        check(row)?;
    }
    let mut bad = snas_cell(true);
    bad.connections[3][0] = 5;
    assert!(bad.build(2, &mut Rng::new(4)).is_err());
    for name in ["forward", "feedback", "snas"] {
        let (mut model, shape) = make(name, &mut Rng::new(2))?;
        model.to_dtype(DType::F32)?;
        model.eval();
        let x = Tensor::new_with_dtype(pattern(shape.iter().product(), 7), shape, DType::F32)?;
        let y = no_grad(|| model.forward(&x))?;
        let z = no_grad(|| functional_call(&model, &model.state_dict(), &x, true))?;
        assert_eq!(y.data(), z.data());
    }
    Ok(())
}

#[test]
fn spikingjelly_dhs_stem_cell_and_both_classifier_heads() -> Result<()> {
    for row in include_str!("fixtures/snn_vision.tsv").lines().skip(16) {
        check(row)?;
    }
    Ok(())
}

#[test]
fn dhs_search_stages_pair_and_checkpoint() -> Result<()> {
    use DgsDirection::*;
    let mut rng = Rng::new(11);
    let mut net = SpikeDhs::cell(2, 1, 4, &mut rng)?;
    net.to_dtype(DType::F32)?;
    net.eval();
    let x = Tensor::new_with_dtype(pattern(2 * 3 * 3 * 4 * 4, 13), [2, 3, 3, 4, 4], DType::F32)?;
    let first = x.narrow(2, 0, 2)?;
    let second = x.narrow(2, 2, 1)?;
    assert!(net.forward_pair(&first, &second.narrow(1, 0, 1)?).is_err());
    let single = no_grad(|| net.forward_pair(&first, &second))?;
    net.requires_grad_(false)?;
    net.dgs_init_stage()?;
    assert!(net.parameters().iter().all(Tensor::requires_grad));
    let trainable = no_grad(|| net.forward(&x))?;
    assert!(close(&trainable.data(), &single.data()));
    let functional = no_grad(|| functional_call(&net, &net.state_dict(), &x, true))?;
    assert_eq!(trainable.data(), functional.data());
    assert!(net.dgs_finish_stage(&[]).is_err());
    net.dgs_finish_stage(&[Larger])?;
    assert!(close(&net.dgs_slopes(), &[3.2]));
    net.dgs_init_stage()?;
    net.dgs_logits()[0].assign(&[-1.2, 0.8, 0.4])?;
    let mut copy = SpikeDhs::cell(2, 1, 4, &mut rng)?;
    copy.to_dtype(DType::F32)?;
    copy.eval();
    copy.load_state_dict(&net.state_dict())?;
    assert_eq!(net.dgs_slopes(), copy.dgs_slopes());
    assert_eq!(
        no_grad(|| net.forward(&x))?.data(),
        no_grad(|| copy.forward(&x))?.data()
    );
    copy.dgs_finish_stage(&[Keep])?;
    for _ in 0..18 {
        copy.dgs_init_stage()?;
        copy.dgs_finish_stage(&[Smaller])?;
    }
    assert!(close(&copy.dgs_slopes(), &[0.2]));
    let mut classifier = dhs_config().build(&mut rng)?;
    classifier.eval();
    let image = Tensor::new(pattern(2 * 32 * 32, 3), [1, 2, 32, 32])?;
    let (y, aux) = no_grad(|| classifier.forward_with_aux(&image))?;
    assert!(aux.is_none());
    assert_eq!(y.shape(), [1, 3]);
    assert_eq!(classifier.dgs_logits().len(), 25);
    Ok(())
}

#[test]
fn dspike_closed_boundary_and_continuous_response() -> Result<()> {
    use xiyiml::snn::Surrogate;
    let x = Tensor::parameter(vec![-0.51, -0.5, -0.1, 0., 0.5, 0.51], [6])?;
    let f = Surrogate::DSpike { alpha: 3. };
    let y = f.spike(&x)?;
    assert_eq!(y.data(), [0., 0., 0., 1., 1., 1.]);
    y.sum()?.backward()?;
    let expected: Vec<f64> = x
        .data()
        .iter()
        .map(|v| {
            if v.abs() > 0.5 {
                0.
            } else {
                1.5 / 1.5_f64.tanh() / (3. * v).cosh().powi(2)
            }
        })
        .collect();
    assert!(close(&x.grad().unwrap(), &expected));
    assert!(close(&f.derivative(&x)?.data(), &expected));
    let smooth = f.primitive(&x)?;
    assert!(close(&smooth.data()[..2], &[0., 0.]));
    assert!(close(&smooth.data()[4..], &[1., 1.]));
    assert!((Surrogate::DSpike { alpha: 0. }).spike(&x).is_err());
    Ok(())
}

#[test]
fn models_accept_static_frames_and_functional_parameters() -> Result<()> {
    for name in [
        "ms", "maxres", "attms", "masnn", "qk", "max", "cifar", "sdt1", "sdt2",
    ] {
        let (mut net, mut shape) = make(name, &mut Rng::new(3))?;
        net.eval();
        net.to_dtype(DType::F32)?;
        shape.remove(1);
        let static_image =
            Tensor::new_with_dtype(pattern(shape.iter().product(), 11), shape, DType::F32)?;
        let y = no_grad(|| net.forward(&static_image))?;
        let frames = static_frames(&static_image, 3)?;
        let explicit = no_grad(|| functional_call(&net, &net.state_dict(), &frames, true))?;
        assert_eq!(y.shape(), [2, 3]);
        assert_eq!(y.data(), explicit.data(), "{name}");
    }
    Ok(())
}
#[test]
fn trainable_threshold_dynamics_and_buffers_survive_export() -> Result<()> {
    let mut cfg = sdt(2.);
    cfg.cell.kind = CellKind::Plif {
        init_tau: 2.,
        decay_input: true,
    };
    cfg.attention_cell = cfg.cell;
    let mut net = cfg.build(&mut Rng::new(71))?;
    let mut opt = Sgd::new(net.trainable_parameters()?, 1e-3)?;
    let x = Tensor::new(pattern(2 * 3 * 2 * 7 * 9, 7), [2, 3, 2, 9, 7])?;
    let y = net.forward(&x)?;
    y.square()?.sum()?.backward()?;
    let params = net
        .named_parameters()
        .into_iter()
        .filter(|(n, _)| n.ends_with(".w"))
        .collect::<Vec<_>>();
    assert!(params.len() >= 10);
    for (name, p) in &params {
        assert!(p.grad().is_some_and(|g| g[0].is_finite()), "{name}");
    }
    let before = params.iter().map(|(_, p)| p.data()).collect::<Vec<_>>();
    opt.step()?;
    assert!(params.iter().zip(before).any(|((_, p), v)| p.data() != v));
    net.eval();
    let path = std::env::temp_dir().join(format!("xiyi-sdt-{}.safetensors", std::process::id()));
    net.save_weights(&path)?;
    let mut target = cfg.build(&mut Rng::new(2))?;
    let loaded = target.load_for_inference(&path);
    std::fs::remove_file(path)?;
    loaded?;
    assert_eq!(
        no_grad(|| net.forward(&x))?.data(),
        no_grad(|| target.forward(&x))?.data()
    );
    Ok(())
}
#[test]
fn attention_axis_subsets_and_validation() -> Result<()> {
    let mut rng = Rng::new(113);
    for bits in 0..8 {
        let flags = std::array::from_fn(|i| bits & (1 << i) != 0);
        let layer = MultiDimensionalAttention::with_axes(3, 4, 1, 1, 3, flags, &mut rng);
        if bits == 0 {
            assert!(layer.is_err());
            continue;
        }
        let layer = layer?;
        let x = Tensor::parameter(pattern(144, 5), [2, 3, 4, 2, 3])?;
        let y = layer.forward(&x)?;
        let z = functional_call(&layer, &layer.state_dict(), &x, true)?;
        assert_eq!(y.data(), z.data());
        y.sum()?.backward()?;
        assert!(layer.parameters().iter().all(|p| p.grad().is_some()));
    }
    assert!(sdt(f64::NAN).build(&mut rng).is_err());
    assert!(sdt(f64::INFINITY).build(&mut rng).is_err());
    assert!(
        MaxFormerConfig {
            dim: usize::MAX,
            ..Default::default()
        }
        .build(&mut rng)
        .is_err()
    );
    assert!(
        QkFormerConfig {
            heads: [1, 0, 1],
            ..Default::default()
        }
        .build(&mut rng)
        .is_err()
    );
    assert!(
        MasnnConfig {
            stages: vec![(1, 0)],
            ..Default::default()
        }
        .build(&mut rng)
        .is_err()
    );
    assert!(
        MsResNetConfig {
            stages: vec![(1, 1); 2],
            ..Default::default()
        }
        .build(&mut rng)
        .is_err()
    );
    assert!(spike_driven_self_attention(5, 2, Cell::default(), 1., &mut rng).is_err());
    assert!(qk_attention(5, 0, QkAxis::Channel, Cell::default(), 0.5, &mut rng).is_err());
    Ok(())
}
