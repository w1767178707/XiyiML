use xiyiml::{
    DType, Result, Tensor,
    func::functional_call,
    nn::{Module, ModuleExt, Sequential},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::models::*,
};

fn pattern(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * 13 + seed * 11) % 37) as f64 - 18.) / 17.)
        .collect()
}
fn moments(t: Vec<f64>) -> Vec<f64> {
    vec![
        t.iter().sum(),
        t.iter().map(|x| x * x).sum(),
        t.iter().zip(pattern(t.len(), 30)).map(|(x, y)| x * y).sum(),
    ]
}
fn close(a: &[f64], b: &str, name: &str) {
    let b = b
        .split(',')
        .map(|v| v.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(a.len(), b.len(), "{name}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() < 2e-8 * (1. + y.abs()),
            "{name} at {i}: {x} != {y}"
        );
    }
}

#[test]
fn spikingjelly_ssa_and_nmnist_forward_and_vjp() -> Result<()> {
    let mut rng = Rng::new(3);
    for row in include_str!("fixtures/snn_models.tsv").lines() {
        let mut parts = row.split('\t');
        let key = parts.next().unwrap();
        let vote = key == "vote";
        let (mut net, shape) = if vote {
            let mut cfg = VotingNetConfig::new(Benchmark::NMnist, 2);
            cfg.hidden = 7;
            cfg.cell.config.threshold = 0.43;
            cfg.readout = Readout::Sequence;
            (cfg.build(&mut rng)?, vec![2, 3, 2, 34, 34])
        } else {
            let mut cell = Cell::default();
            cell.config.threshold = 0.41;
            (
                spiking_self_attention(4, 2, cell, 0.41, &mut rng)?,
                vec![2, 3, 4, 7],
            )
        };
        if key != "ssa_train" {
            net.eval();
        }
        for (i, p) in net.parameters().iter().enumerate() {
            let mut values = pattern(p.numel(), i + 1);
            for x in &mut values {
                *x = *x * 0.35 + if p.ndim() == 1 { 1.1 } else { 0. };
            }
            p.assign(&values)?;
        }
        let x = Tensor::parameter(pattern(shape.iter().product(), 91), shape)?;
        let y = net.forward(&x)?;
        close(&y.data(), parts.next().unwrap(), key);
        y.mul(&Tensor::new(pattern(y.numel(), 18), y.shape())?)?
            .sum()?
            .backward()?;
        for (name, p) in std::iter::once(("input".to_owned(), x)).chain(net.named_parameters()) {
            let g = p.grad().unwrap();
            close(
                &if vote { moments(g) } else { g },
                parts.next().unwrap(),
                &format!("{key} {name}"),
            );
        }
        assert!(parts.next().is_none());
    }
    Ok(())
}
fn exercise(mut net: Sequential, shape: [usize; 5], classes: usize, backward: bool) -> Result<()> {
    let x = Tensor::parameter(pattern(shape.iter().product(), 17), shape)?;
    if backward {
        net.train();
        let y = net.forward(&x)?;
        assert_eq!(y.shape(), [shape[0], classes]);
        y.sum()?.backward()?;
        for (name, t) in net.named_parameters() {
            assert!(
                t.grad().is_some_and(|g| g.iter().all(|v| v.is_finite())),
                "{name}"
            );
        }
        assert!(x.grad().is_some_and(|g| g.iter().all(|v| v.is_finite())));
    }
    net.eval();
    let y = no_grad(|| net.forward(&x))?;
    assert_eq!(y.shape(), [shape[0], classes]);
    let z = no_grad(|| functional_call(&net, &net.state_dict(), &x, true))?;
    assert_eq!(y.data(), z.data());
    Ok(())
}
#[test]
fn residual_depths_sew_projection_modes_and_gradients() -> Result<()> {
    use ResNetDepth::*;
    let rng = &mut Rng::new(1);
    for (depth, connection) in [
        (R18, Connection::PostActivation),
        (R18, Connection::Add),
        (R34, Connection::And),
        (R50, Connection::IAnd),
        (R101, Connection::PostActivation),
        (R152, Connection::Add),
    ] {
        let mut cfg = ResNetConfig::new(depth, connection, 3);
        cfg.width = 1;
        cfg.small_stem = matches!(depth, R18);
        let model = cfg.build(rng)?;
        let convs = model.parameters().iter().filter(|p| p.ndim() == 4).count();
        let expected = match depth {
            R18 => 20,
            R34 => 36,
            R50 => 53,
            R101 => 104,
            R152 => 155,
        };
        assert_eq!(convs, expected);
        exercise(model, [1, 2, 3, 7, 7], 3, matches!(depth, R18 | R50))?;
    }
    let left = Tensor::parameter(vec![0., 0., 1., 1.], [4])?;
    let right = Tensor::parameter(vec![0., 1., 0., 1.], [4])?;
    let y = Connection::IAnd.sew(&left, &right)?;
    assert_eq!(y.data(), [0., 0., 1., 0.]);
    y.sum()?.backward()?;
    assert_eq!(left.grad().unwrap(), [1., 0., 1., 0.]);
    assert_eq!(right.grad().unwrap(), [0., 0., -1., -1.]);
    Ok(())
}
#[test]
fn vision_presets_work_with_nondefault_widths() -> Result<()> {
    let mut rng = Rng::new(75);
    use Benchmark::*;
    for (dataset, c, s, k) in [
        (Mnist, 1, 28, 10),
        (FashionMnist, 1, 28, 10),
        (NMnist, 2, 34, 10),
        (Cifar10, 3, 32, 10),
        (Cifar10Dvs, 2, 128, 10),
        (Dvs128Gesture, 2, 128, 11),
    ] {
        let mut cfg = VotingNetConfig::new(dataset, 1);
        cfg.hidden = 4;
        cfg.votes = 2;
        exercise(
            cfg.build(&mut rng)?,
            [1, 2, c, s, s],
            k,
            matches!(dataset, NMnist),
        )?;
    }
    for depth in [VggDepth::V11, VggDepth::V13, VggDepth::V16, VggDepth::V19] {
        let mut cfg = VggConfig::new(depth, 5);
        cfg.width = 1;
        cfg.pooled_side = 1;
        cfg.hidden = 4;
        cfg.batch_norm = matches!(depth, VggDepth::V13 | VggDepth::V19);
        exercise(
            cfg.build(&mut rng)?,
            [1, 2, 3, 32, 32],
            5,
            matches!(depth, VggDepth::V13),
        )?;
    }
    Ok(())
}
#[test]
fn spikformer_static_inputs_variants_and_invalid_configs() -> Result<()> {
    let mut rng = Rng::new(17);
    for patch_size in [4, 16] {
        let cfg = SpikformerConfig {
            patch_size,
            dim: 8,
            heads: 2,
            depth: 2,
            mlp_ratio: 2,
            ..Default::default()
        };
        exercise(cfg.build(&mut rng)?, [1, 2, 3, 16, 16], 10, true)?;
    }
    let x = Tensor::parameter(vec![1.; 12], [1, 3, 2, 2])?;
    let frames = static_frames(&x, 5)?;
    frames.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [5.; 12]);
    assert!(static_frames(&x, usize::MAX).is_err());
    assert!(spike_attention(&frames, 2, 1.).is_err());
    assert!(spike_attention(&x, 0, 1.).is_err());
    assert!(spiking_self_attention(4, 3, Cell::default(), 1., &mut rng).is_err());
    assert!(
        VotingNetConfig::new(Benchmark::NMnist, usize::MAX)
            .build(&mut rng)
            .is_err()
    );
    Ok(())
}
#[test]
fn plif_training_dtype_rng_replay_and_safetensors() -> Result<()> {
    let mut cfg = VotingNetConfig::new(Benchmark::NMnist, 2);
    cfg.hidden = 12;
    cfg.cell.config.threshold = 0.15;
    let mut net = cfg.build(&mut Rng::new(34))?;
    net.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(
        pattern(2 * 3 * 2 * 34 * 34, 3),
        [2, 3, 2, 34, 34],
        DType::F32,
    )?;
    let mut opt = Sgd::new(net.trainable_parameters()?, 0.05)?;
    let rng = net.rng_states();
    let y = net.forward(&x)?;
    net.load_rng_states(&rng)?;
    let z = net.forward(&x)?;
    assert_eq!(y.data(), z.data());
    z.sum()?.backward()?;
    let w = net.parameters().first().unwrap().clone();
    let before = w.data();
    opt.step()?;
    assert_ne!(before, w.data());
    net.eval();
    let mut dest = cfg.build(&mut Rng::new(41))?;
    dest.to_dtype(DType::F32)?;
    let path = std::env::temp_dir().join(format!("xiyi-vote-{}.safetensors", std::process::id()));
    net.save_weights(&path)?;
    let loaded = dest.load_for_inference(&path);
    std::fs::remove_file(&path)?;
    loaded?;
    assert_eq!(
        no_grad(|| dest.forward(&x))?.data(),
        no_grad(|| net.forward(&x))?.data()
    );
    Ok(())
}
