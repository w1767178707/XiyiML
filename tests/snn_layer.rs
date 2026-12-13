use xiyiml::{
    DType, Result, Tensor, func,
    nn::{self, Module, ModuleExt},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{Neuron, NeuronConfig, layer::*},
};

fn fixture(name: &str) -> Vec<f64> {
    let key = format!("{name}\t");
    include_str!("fixtures/snn_layer.tsv")
        .lines()
        .find_map(|s| s.strip_prefix(&key))
        .unwrap()
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect()
}
fn close(name: &str, x: &Tensor) {
    let expected = fixture(name);
    assert_eq!(x.numel(), expected.len());
    for (actual, want) in x.data().into_iter().zip(expected) {
        assert!(
            (actual - want).abs() <= 2e-10 * (1. + want.abs()),
            "{name}: {actual} vs {want}"
        );
    }
}
fn check(name: &str, layer: &dyn Module, dims: &[usize], second: bool) -> Result<()> {
    let x = Tensor::parameter(fixture(&format!("{name}.x")), dims.to_vec())?;
    let y = layer.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?;
    close(&format!("{name}.y"), &y);
    let mut leaves = vec![x];
    leaves.extend(layer.parameters());
    let seed = Tensor::new(
        (1..=y.numel())
            .map(|i| i as f64 / y.numel() as f64)
            .collect(),
        y.shape(),
    )?;
    let loss = y.mul(&seed)?.sum()?;
    for (j, g) in loss.gradients(&leaves, None, false)?.iter().enumerate() {
        close(&format!("{name}.g{j}"), g);
    }
    if second {
        let mut dot = Tensor::scalar(0.);
        for (j, g) in loss.gradients(&leaves, None, true)?.iter().enumerate() {
            close(&format!("{name}.g{j}"), g);
            dot = dot.add(&g.sum()?)?;
        }
        for (j, h) in dot.gradients(&leaves, None, false)?.iter().enumerate() {
            close(&format!("{name}.h{j}"), h);
        }
    }
    Ok(())
}

#[test]
fn synaptic_current_survives_chunks_and_matches_spikingjelly_hvp() -> Result<()> {
    let fixed = SynapseFilter::new(2.5)?;
    check("fixed", &fixed, &[4, 2], true)?;
    let syn = SynapseFilter::learnable(2.5, DType::F64)?;
    check("plastic", &syn, &[4, 2], true)?;
    let x = Tensor::parameter(fixture("plastic.x"), [4, 2])?;
    let a = syn.multi_step(&x.narrow(0, 0, 2)?)?;
    let b = syn.single_step(&x.select(0, 2)?)?;
    let c = syn.single_step(&x.select(0, 3)?)?;
    let split = Tensor::concat(&[a, b.unsqueeze(0)?, c.unsqueeze(0)?], 0)?;
    close("plastic.y", &split);
    let out = syn.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?;
    let params = [x.clone(), syn.w().unwrap().clone()];
    for (g, h) in split
        .sum()?
        .gradients(&params, None, false)?
        .iter()
        .zip(out.sum()?.gradients(&params, None, false)?)
    {
        for (s, t) in g.data().iter().zip(h.data()) {
            assert!((s - t).abs() < 1e-11);
        }
    }
    let stream = syn.state().unwrap();
    assert!(syn.single_step(&Tensor::zeros(&[1])?).is_err());
    assert!(
        syn.single_step(&Tensor::new(vec![f64::INFINITY, 1.], [2])?)
            .is_err()
    );
    assert_eq!(stream.data(), syn.state().unwrap().data());
    syn.detach_state();
    assert!(!syn.state().unwrap().requires_grad());
    syn.reset();
    assert!(syn.state().is_none());
    assert_eq!(
        no_grad(|| syn.multi_step_with_state(&x, None))?.0.data(),
        out.data()
    );
    assert!(SynapseFilter::new(1.).is_err());
    Ok(())
}

#[test]
fn temporal_normalization_and_attention_match_cpu_references() -> Result<()> {
    let mut rng = Rng::new(5);
    let dims = [3, 1, 2, 1, 2];
    let norm = NeuNorm::new(2, 1, 2, 0.75, false, &mut rng)?;
    norm.w.assign(&fixture("norm.w"))?;
    check("norm", &norm, &dims, true)?;
    let bn = threshold_batch_norm2d(2, 0.5, 1.5, 1e-5, Some(0.2))?;
    check("bn", &bn, &dims, false)?;
    close("bn.mean", &bn.module.running_mean);
    close("bn.var", &bn.module.running_var);
    let x = Tensor::new(fixture("bn.x"), dims)?.transpose(0, 1)?;
    let (_, buffers) = func::functional_call_with_buffers(&bn, &bn.state_dict(), &x, true)?;
    assert_eq!(buffers["num_batches_tracked"].data_i64()?, vec![2]);
    assert_eq!(bn.module.num_batches_tracked.data_i64()?, vec![1]);
    let attention = TemporalWiseAttention::new(3, 1, &mut rng)?;
    let md = MultiDimensionalAttention::new(3, 2, 1, 1, 3, &mut rng)?;
    for (name, layer) in [("att", &attention as &dyn Module), ("md", &md)] {
        for (i, p) in layer.parameters().iter().enumerate() {
            p.assign(&fixture(&format!("{name}.w{i}")))?;
        }
    }
    check("att", &attention, &dims, false)?;
    check("md", &md, &[3, 2, 2, 2, 2], false)?;
    let x = Tensor::new(fixture("md.x"), [3, 2, 2, 2, 2])?.transpose(0, 1)?;
    close(
        "md.y",
        &func::functional_call(&md, &md.state_dict(), &x, true)?.transpose(0, 1)?,
    );
    assert!(attention.multi_step(&Tensor::ones(&[2, 3, 4])?).is_err());
    assert!(TemporalWiseAttention::new(3, 4, &mut rng).is_err());
    assert!(MultiDimensionalAttention::new(3, 2, 1, 1, 5, &mut rng).is_err());
    Ok(())
}

#[test]
fn recurrent_feedback_carries_membrane_and_gradients_across_segments() -> Result<()> {
    let neuron = Neuron::parametric_lif(
        2.5,
        true,
        NeuronConfig {
            threshold: 0.6,
            ..Default::default()
        },
        DType::F64,
    )?;
    let rc = Recurrent::linear_spiking(neuron, 2, true, &mut Rng::new(2))?;
    for (p, key) in rc.parameters().iter().zip(["rc.w", "rc.weight", "rc.bias"]) {
        p.assign(&fixture(key))?;
    }
    check("rc", &rc, &[4, 1, 2], true)?;
    let x = Tensor::parameter(fixture("rc.x"), [4, 1, 2])?;
    let outputs = Tensor::concat(
        &[
            rc.multi_step(&x.narrow(0, 0, 2)?)?,
            rc.multi_step(&x.narrow(0, 2, 2)?)?,
        ],
        0,
    )?;
    close("rc.y", &outputs);
    let seed = Tensor::new((1..=8).map(|i| i as f64 / 8.).collect(), x.shape())?;
    close(
        "rc.g0",
        &outputs
            .mul(&seed)?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0],
    );
    let mut state = rc.state_dict();
    assert!(state.contains_key("cell.w") && state.contains_key("feedback.weight"));
    state.insert("feedback.weight".into(), Tensor::zeros(&[2, 4])?);
    let f = func::functional_call(&rc, &state, &x.transpose(0, 1)?, true)?;
    assert!(f.data().iter().all(|&y| y == 0.));
    rc.detach_state();
    let h = rc.state().unwrap();
    assert!(!h.output.requires_grad() && !h.memory.requires_grad());
    assert!(rc.multi_step(&Tensor::zeros(&[1, 1, 3])?).is_err());
    assert_eq!(h.memory.data(), rc.state().unwrap().memory.data());
    rc.reset();
    assert!(rc.state().is_none());
    let plain = Recurrent::element_wise(nn::Relu, |prev, x| x.sub(prev));
    assert_eq!(
        plain
            .multi_step(&Tensor::new(vec![1., 3., 0., 2.], [4, 1])?)?
            .data(),
        [1., 2., 0., 2.]
    );
    let sr =
        Recurrent::element_wise_spiking(Neuron::srm(Default::default(), DType::F64)?, Tensor::add);
    let srx = x.transpose(0, 1)?;
    assert_eq!(
        sr.forward(&srx)?.data(),
        func::functional_call(&sr, &sr.state_dict(), &srx, true)?.data()
    );
    let pif = Recurrent::element_wise_spiking(Neuron::pif(Default::default())?, Tensor::add);
    assert_eq!(pif.multi_step(&x)?.shape(), x.shape());
    Ok(())
}
#[test]
fn temporal_masks_survive_chunks_and_replay_functional_rng() -> Result<()> {
    let x = Tensor::parameter(vec![1.; 4 * 2 * 16 * 2], [4, 2, 16, 2])?;
    let mut drop = Dropout::channel(0.5, 5)?;
    let initial = drop.rng_states();
    let y = drop.multi_step(&x)?;
    assert!(y.data().contains(&2.));
    for t in 0..4 {
        assert_eq!(y.select(0, t)?.data(), y.select(0, 0)?.data());
    }
    for pair in y.data().as_chunks::<2>().0 {
        assert_eq!(pair[0], pair[1]);
    }
    let rng = drop.rng_states();
    assert_eq!(
        drop.single_step(&x.select(0, 0)?)?.data(),
        y.select(0, 0)?.data()
    );
    assert_eq!(rng, drop.rng_states());
    assert!(drop.multi_step(&Tensor::ones(&[3, 3, 16, 2])?).is_err());
    let f = func::functional_call_with_rng(
        &drop,
        &drop.state_dict(),
        &x.transpose(0, 1)?,
        true,
        &initial,
    )?;
    assert_eq!(f.output.transpose(0, 1)?.data(), y.data());
    assert_eq!(rng, f.rng_states);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), y.data());
    drop.eval();
    assert_eq!(drop.multi_step(&x)?.data(), x.data());
    assert!(drop.mask().is_none());
    assert!(Dropout::new(1., 10).is_err());
    let mut dc = DropConnectLinear::new(16, 4, true, 0.35, true, 7)?.with_relu(false);
    let input = Tensor::ones(&[2, 5, 16])?;
    let before = dc.rng_states();
    let a = dc.forward(&input)?;
    for t in 1..5 {
        assert_eq!(a.select(1, t)?.data(), a.select(1, 0)?.data());
    }
    a.sum()?.backward()?;
    assert!(dc.parameters()[0].grad().unwrap().contains(&0.));
    let sampled = func::functional_call_with_rng(&dc, &dc.state_dict(), &input, true, &before)?;
    assert_eq!(sampled.output.data(), a.data());
    dc.eval();
    assert_eq!(
        dc.forward(&input)?.data(),
        dc.linear.forward(&input)?.scale(0.65)?.data()
    );
    let mut mc = DropConnectLinear::new(16, 4, false, 0.4, false, 23)?.with_samples(32)?;
    mc.eval();
    let before = mc.rng_states();
    let out = mc.forward(&input)?;
    assert!(out.data().iter().all(|&v| v >= 0.));
    mc.load_rng_states(&before)?;
    assert_eq!(mc.forward(&input)?.data(), out.data());
    Ok(())
}

#[test]
fn delay_queue_propagates_gradients_and_handles_long_shifts() -> Result<()> {
    for steps in [0, 1, 4, 8, usize::MAX] {
        let x = Tensor::parameter((1..=12).map(f64::from).collect(), [6, 2])?;
        let layer = Delay::new(steps);
        let full = delay(&x, steps)?;
        let split = Tensor::concat(
            &[
                layer.multi_step(&x.narrow(0, 0, 1)?)?,
                layer.multi_step(&x.narrow(0, 1, 3)?)?,
                layer.multi_step(&x.narrow(0, 4, 2)?)?,
            ],
            0,
        )?;
        assert_eq!(full.data(), split.data());
        assert_eq!(
            full.data(),
            layer.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?.data()
        );
        assert_eq!(layer.state().unwrap().shape()[0], steps.min(6));
        split.sum()?.backward()?;
        let valid = 6usize.saturating_sub(steps) * 2;
        let g = x.grad().unwrap();
        assert!(g[..valid].iter().all(|&v| v == 1.) && g[valid..].iter().all(|&v| v == 0.));
    }
    Ok(())
}

#[test]
fn independent_frame_mapping_voting_training_and_safetensors() -> Result<()> {
    let x = Tensor::parameter((0..24).map(|v| v as f64 / 10.).collect(), [2, 4, 3])?;
    let a = SeqToAnn::new(nn::Linear::new(3, 4, true, &mut Rng::new(31))?);
    let b = MultiStep::new(nn::Linear::new(3, 4, true, &mut Rng::new(31))?);
    assert_eq!(a.forward(&x)?.data(), b.forward(&x)?.data());
    assert_eq!(
        a.forward(&x)?.data(),
        a.multi_step(&x.transpose(0, 1)?)?.transpose(0, 1)?.data()
    );
    let voting = VotingLayer::new(2)?;
    let v = Tensor::parameter(vec![1., 2., 3., 4., 5.], [1, 5])?;
    let y = voting.forward(&v)?;
    assert_eq!(y.data(), [1.5, 3.5]);
    y.sum()?.backward()?;
    assert_eq!(v.grad().unwrap(), [0.5, 0.5, 0.5, 0.5, 0.]);
    fn model(seed: u64) -> Result<nn::Sequential> {
        Ok(nn::Sequential::new()
            .add(SeqToAnn::new(nn::Linear::new(
                3,
                4,
                true,
                &mut Rng::new(seed),
            )?))
            .add(SynapseFilter::learnable(2., DType::F64)?)
            .add(threshold_batch_norm1d(4, 1., 1., 1e-5, None)?)
            .add(TemporalWiseAttention::new(4, 2, &mut Rng::new(seed))?)
            .add(VotingLayer::new(2)?))
    }
    let mut net = model(20)?;
    let mut dest = model(71)?;
    let params = net.trainable_parameters()?;
    let before = params[2].data();
    let mut sgd = Sgd::new(params.clone(), 0.01)?;
    net.forward(&x)?.square()?.sum()?.backward()?;
    sgd.step()?;
    assert_ne!(before, params[2].data());
    net.eval();
    let path = std::env::temp_dir().join(format!(
        "xiyi-snn-layers-{}.safetensors",
        std::process::id()
    ));
    net.save_weights(&path)?;
    let result = dest.load_for_inference(&path);
    std::fs::remove_file(path).unwrap();
    result?;
    assert_eq!(net.forward(&x)?.data(), dest.forward(&x)?.data());
    Ok(())
}
#[test]
fn conductance_recurrence_feeds_back_current_and_preserves_synaptic_drives() -> Result<()> {
    let x = Tensor::parameter(
        [53000., 4., 2., 40., 0., 4., 60., 0., 0.].to_vec(),
        [3, 1, 1, 3],
    )?;
    let rc = Recurrent::linear_spiking(
        Neuron::conductance(Default::default())?,
        1,
        false,
        &mut Rng::new(9),
    )?;
    rc.projection().unwrap().weight.assign(&[1., 300.])?;
    let (s, h) = rc.multi_step_with_state(&x, None)?;
    assert_eq!(s.shape(), [3, 1, 1]);
    assert_eq!(s.data()[0], 1.);
    let base = Neuron::conductance(Default::default())?;
    let mut prior = Tensor::zeros(&[1, 1])?;
    let mut expected = Vec::new();
    for i in 0..3 {
        let frame = x.select(0, i)?;
        let current = frame.select(-1, 0)?.add(&prior.scale(300.)?)?;
        prior = base.single_step(&Tensor::concat(
            &[current.unsqueeze(-1)?, frame.narrow(2, 1, 2)?],
            2,
        )?)?;
        expected.push(prior.clone());
    }
    assert_eq!(s.data(), Tensor::stack(&expected, 0)?.data());
    for (actual, want) in h.memory.iter().zip(base.state().unwrap()) {
        assert_eq!(actual.data(), want.data());
    }
    h.memory[0].sum()?.backward()?;
    assert!(
        x.grad()
            .unwrap()
            .as_chunks::<3>()
            .0
            .iter()
            .all(|row| row[1] != 0. && row[2] != 0.)
    );
    assert!(rc.forward(&Tensor::zeros(&[1, 3, 1, 2])?).is_err());
    Ok(())
}

#[test]
fn monte_carlo_dropconnect_eval_keeps_pathwise_gradients() -> Result<()> {
    let mut layer = DropConnectLinear::new(2, 1, false, 0.3, true, 75)?.with_samples(64)?;
    layer.linear.weight.assign(&[1., 0.5])?;
    layer.eval();
    let state = layer.rng_states();
    let x = Tensor::parameter(vec![2., 1., 0., 0.], [1, 2, 2])?;
    let y = layer.forward(&x)?;
    let loss = y.sum()?;
    let args = [x.clone(), layer.linear.weight.clone()];
    let g = loss.gradients(&args, None, false)?;
    let graph = loss.gradients(&args, None, true)?;
    let h = graph[0].sum()?.gradients(&args, None, false)?;
    assert!(h.iter().flat_map(Tensor::data).all(f64::is_finite));
    assert_eq!(&g[0].data()[2..], &[0., 0.]);
    let mut costs = vec![];
    for v in [2.000001, 1.999999] {
        layer.load_rng_states(&state)?;
        costs.push(
            no_grad(|| layer.forward(&Tensor::new(vec![v, 1., 0., 0.], [1, 2, 2])?))?
                .sum()?
                .item()?,
        );
    }
    assert!((g[0].data()[0] - (costs[0] - costs[1]) / 2e-6).abs() < 1e-7);
    assert!(g[1].data()[0] > 0.);
    Ok(())
}
