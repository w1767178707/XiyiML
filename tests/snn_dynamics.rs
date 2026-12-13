use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module, ModuleExt, Sequential},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{
        ConductanceConfig, Neuron, NeuronConfig, PifConfig, Solver, SpikingCell, SpikingLayer,
        Surrogate,
    },
};

fn train_synapse<C: SpikingCell>(cell: C, drive: &[f64]) -> Result<()> {
    let frame = if drive.len() == 1 {
        vec![2, 5, 1]
    } else {
        vec![2, 5, 1, 3]
    };
    let x = Tensor::new(drive.repeat(10), frame)?;
    let gain = Tensor::parameter(vec![1.], [])?;
    let layer = SpikingLayer::sequence(cell);
    let mut weights = layer.trainable_parameters()?;
    weights.push(gain.clone());
    let mut optimizer = Sgd::new(weights, 0.01)?;
    let output = layer.forward(&x.mul(&gain)?)?;
    assert_eq!(output.shape(), [2, 5, 1]);
    let eval = no_grad(|| layer.forward(&x))?;
    assert_eq!(output.data(), eval.data());
    output.sum()?.backward()?;
    let gradient = gain.grad().unwrap()[0];
    assert!(gradient.is_finite() && gradient != 0., "{layer:?}");
    optimizer.step()?;
    assert_ne!(gain.item()?, 1.);
    Ok(())
}

#[test]
fn sequence_training_reaches_synapses_for_every_family() -> Result<()> {
    let atan = Surrogate::ATan { alpha: 0.05 };
    let cfg = NeuronConfig {
        surrogate: atan,
        ..Default::default()
    };
    train_synapse(Neuron::integrate_and_fire(cfg)?, &[0.5])?;
    train_synapse(Neuron::lif(2., true, cfg)?, &[1.25])?;
    train_synapse(Neuron::parametric_lif(2., true, cfg, DType::F64)?, &[1.25])?;
    train_synapse(Neuron::parametric_if(0.8, cfg, DType::F64)?, &[0.75])?;
    train_synapse(Neuron::qif(Default::default())?, &[0.75])?;
    train_synapse(Neuron::eif(Default::default())?, &[0.75])?;
    train_synapse(Neuron::pif(Default::default())?, &[0.55])?;
    train_synapse(Neuron::srm(Default::default(), DType::F64)?, &[0.8])?;
    train_synapse(
        Neuron::hodgkin_huxley(Default::default())?.with_surrogate(atan)?,
        &[10.],
    )?;
    train_synapse(
        Neuron::wang_buzsaki(Default::default())?.with_surrogate(atan)?,
        &[2.],
    )?;
    train_synapse(
        Neuron::morris_lecar(Default::default())?.with_surrogate(atan)?,
        &[90.],
    )?;
    train_synapse(
        Neuron::morris_lecar_full(Default::default())?.with_surrogate(atan)?,
        &[120.],
    )?;
    train_synapse(
        Neuron::hindmarsh_rose(Default::default())?.with_surrogate(atan)?,
        &[3.25],
    )?;
    train_synapse(
        Neuron::adex(Default::default())?.with_surrogate(atan)?,
        &[800.],
    )?;
    train_synapse(
        Neuron::izhikevich(Default::default())?.with_surrogate(atan)?,
        &[10.],
    )?;
    train_synapse(
        Neuron::ifb(Default::default())?.with_surrogate(atan)?,
        &[1.],
    )?;
    train_synapse(
        Neuron::conductance(Default::default())?.with_surrogate(atan)?,
        &[50., 3., 2.],
    )
}

#[test]
fn conductance_charge_honors_substeps_and_invalid_update_leaves_state_intact() -> Result<()> {
    let unstable = Neuron::conductance(ConductanceConfig {
        dt: 1.,
        ..Default::default()
    })?
    .with_solver(Solver::Euler, 2)?;
    assert!(
        unstable
            .single_step(&Tensor::new(vec![0., 1., 0.], [3])?)
            .is_err()
    );
    assert!(unstable.state().is_none());
    let layer = SpikingLayer::rate(Neuron::conductance(Default::default())?);
    assert!(layer.forward(&Tensor::zeros(&[3, 4])?).is_err());
    let cell = Neuron::conductance(ConductanceConfig {
        dt: 1.,
        tau_exc: 0.2,
        ..Default::default()
    })?
    .with_solver(Solver::Euler, 1)?;
    cell.single_step(&Tensor::new(vec![0., 0., 0.], [3])?)?;
    let before = cell.state().unwrap();
    assert!(
        cell.single_step(&Tensor::new(vec![0., 1., 0.], [3])?)
            .is_err()
    );
    for (prev, now) in before.iter().zip(cell.state().unwrap()) {
        assert_eq!(prev.data(), now.data());
    }
    assert!(cell.multi_step(&Tensor::ones(&[2, 4])?).is_err());
    assert!(
        Neuron::pif(PifConfig {
            capacitance: 0.,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        Neuron::pif(Default::default())?
            .with_solver(Solver::Rk4, 0)
            .is_err()
    );
    let pif = Neuron::pif(Default::default())?.with_solver(Solver::Midpoint, 4)?;
    assert_eq!(pif.single_step(&Tensor::scalar(4.))?.item()?, 4.);
    Ok(())
}

#[test]
fn voltage_on_the_threshold_uses_the_same_integer_powers_for_higher_derivatives() -> Result<()> {
    let cell = Neuron::hodgkin_huxley(xiyiml::snn::HhConfig {
        g_na: 0.,
        g_leak: 0.,
        g_k: 1.,
        e_k: -10.,
        threshold: 0.016452997500000004,
        ..Default::default()
    })?
    .with_solver(Solver::Euler, 1)?;
    let v = Tensor::parameter(vec![0.], [])?;
    let state = [
        v.clone(),
        Tensor::scalar(0.5),
        Tensor::scalar(0.5),
        Tensor::scalar(0.43),
    ];
    let (s, _) = cell.single_step_with_state(&Tensor::scalar(1.), Some(&state))?;
    let grad =
        |graph| -> Result<f64> { s.gradients(std::slice::from_ref(&v), None, graph)?[0].item() };
    assert!((grad(false)? - grad(true)?).abs() < 1e-12);
    Ok(())
}

#[test]
fn state_history_vjp_and_segmented_recurrence_agree_with_individual_steps() -> Result<()> {
    let cell = Neuron::hindmarsh_rose(Default::default())?.with_solver(Solver::Rk4, 2)?;
    let x = Tensor::parameter(vec![3., 4., 2., 3., 4., 1.], [3, 2])?;
    let (s, history) = cell.multi_step_trace(&x, None)?;
    let sum = |s: &Tensor, states: &[Tensor; 3]| -> Result<Tensor> {
        let mut loss = s.sum()?;
        for (i, z) in states.iter().enumerate() {
            loss = loss.add(&z.sum()?.scale((i + 1) as f64)?)?;
        }
        Ok(loss)
    };
    let loss = sum(&s, &history)?;
    let mut other = Tensor::scalar(0.);
    for i in 0..3 {
        let spike = cell.single_step(&x.select(0, i)?)?;
        let state = cell.state().unwrap();
        for (j, z) in state.iter().enumerate() {
            assert_eq!(history[j].select(0, i)?.data(), z.data());
        }
        other = other.add(&sum(&spike, &state)?)?;
    }
    let derivative = |y: &Tensor| -> Result<Tensor> {
        Ok(y.gradients(std::slice::from_ref(&x), None, false)?
            .remove(0))
    };
    for (a, b) in derivative(&loss)?
        .data()
        .iter()
        .zip(derivative(&other)?.data())
    {
        assert!((a - b).abs() < 1e-12);
    }
    cell.detach_state();
    assert!(cell.state().unwrap().iter().all(|t| !t.requires_grad()));
    cell.reset();
    assert!(cell.state().is_none());
    x.assign(&[0.; 6])?;
    assert!(loss.backward().is_err());
    Ok(())
}

#[test]
fn mixed_cells_save_and_load_learned_kernels() -> Result<()> {
    fn model(seed: u64) -> Result<Sequential> {
        let mut rng = Rng::new(seed);
        Ok(Sequential::new()
            .add(Linear::new(2, 3, true, &mut rng)?)
            .add(SpikingLayer::sequence(Neuron::pif(Default::default())?))
            .add(SpikingLayer::rate(Neuron::srm(
                Default::default(),
                DType::F64,
            )?))
            .add(Linear::new(3, 2, true, &mut rng)?))
    }
    let source = model(11)?;
    let mut dest = model(13)?;
    let x = Tensor::ones(&[4, 8, 2])?;
    let mut optimizer = Sgd::new(source.trainable_parameters()?, 0.01)?;
    source.forward(&x)?.sum()?.backward()?;
    optimizer.step()?;
    let path = std::env::temp_dir().join(format!(
        "xiyi-snn-roundtrip-{}.safetensors",
        std::process::id()
    ));
    source.save_weights(&path)?;
    let loaded = dest.load_for_inference(&path);
    std::fs::remove_file(path).unwrap();
    loaded?;
    for (a, b) in source.parameters().iter().zip(dest.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(
        no_grad(|| source.forward(&x))?.data(),
        no_grad(|| dest.forward(&x))?.data()
    );
    Ok(())
}
