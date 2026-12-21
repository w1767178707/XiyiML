use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{HhCable, HhConfig, HhMorphology, HhSynapse, HhTopology, SpikingCell},
};

fn model() -> Result<HhTopology> {
    let mut m = HhMorphology::new();
    m.soma(20.)?;
    m.dendrite(0, 20., 2., 100.)?;
    m.dendrite(0, 30., 1., 100.)?;
    let cell = HhCable::new(m, HhConfig::default(), DType::F64)?
        .with_synapses(vec![HhSynapse {
            v_half: -60.,
            ..HhSynapse::excitatory(2, 0, 0.4)
        }])?
        .with_trainable_geometry()?;
    HhTopology::from_parents(cell, 2, &[Some(0), Some(1), None])?.with_temperature(0.7)
}

#[test]
fn soft_topology_gradients_match_finite_differences_and_projection() -> Result<()> {
    let topology = model()?;
    let x = Tensor::parameter([3., 10., 30.].repeat(6), [6, 3])?;
    assert_eq!(topology.best_index()?, 0);
    topology.logits().assign(&[0.2, 0.5, -0.3])?;
    let a = &topology.candidates()[0];
    let b = &topology.candidates()[1];
    assert_eq!(a.channels().id(), b.channels().id());
    assert_eq!(topology.cell_parameters().len(), 4);
    let objective = || {
        topology
            .multi_step_with_state(&x, None)?
            .0
            .narrow(1, 2, 1)?
            .sum()
    };
    let params = [
        topology.logits(),
        a.channels(),
        a.geometry_log_gains().unwrap(),
        a.synapse_log_gains().unwrap(),
        &x,
    ];
    let grads = objective()?.gradients(&params.map(Clone::clone), None, false)?;
    for (p, g) in params.into_iter().zip(grads) {
        let mut data = p.data();
        assert!(g.data().iter().any(|x| x.abs() > 1e-9));
        for (i, actual) in g.data().into_iter().enumerate() {
            let value = data[i];
            let mut eval = |offset| -> Result<_> {
                data[i] = value + offset;
                p.assign(&data)?;
                no_grad(objective)?.item()
            };
            let expected = (eval(1e-5)? - eval(-1e-5)?) / 2e-5;
            assert!(
                (expected - actual).abs() < 5e-7 * (1. + expected.abs()),
                "{expected} != {actual}"
            );
            data[i] = value;
        }
        p.assign(&data)?;
    }
    let expected = b.multi_step_with_state(&x, None)?.0;
    let hard = topology.into_hard()?;
    assert_eq!(hard.morphology().nodes()[2].parent, Some(1));
    assert_eq!(
        hard.multi_step_with_state(&x, None)?.0.data(),
        expected.data()
    );
    Ok(())
}

#[test]
fn candidate_states_preserve_batch_layout_and_bptt() -> Result<()> {
    let net = model()?;
    let x = Tensor::parameter([0., 2., 14., 5., 9., 12.].repeat(5), [5, 2, 3])?;
    let initial = net.initial_state(&[2])?;
    assert_eq!(initial.shape(), [3, 2, 13]);
    let (y, end) = net.multi_step_with_state(&x, Some(&initial))?;
    let (early, state) = net.single_step_with_state(&x.select(0, 0)?, None)?;
    let (late, tail) = net.multi_step_with_state(&x.narrow(0, 1, 4)?, Some(&state))?;
    assert_eq!(tail.data(), end.data());
    assert_eq!(early.data(), y.select(0, 0)?.data());
    assert_eq!(late.data(), y.narrow(0, 1, 4)?.data());
    let parents = [x.clone(), net.logits().clone()];
    let full = y.sum()?.gradients(&parents, None, false)?;
    let split = early
        .sum()?
        .add(&late.sum()?)?
        .gradients(&parents, None, false)?;
    for (a, b) in full.iter().zip(split) {
        for (p, q) in a.data().into_iter().zip(b.data()) {
            assert!((p - q).abs() < 1e-10);
        }
    }
    assert!(
        net.multi_step_with_state(&x, Some(&tail.select(0, 0)?))
            .is_err()
    );
    assert!(net.with_temperature(0.).is_err());
    Ok(())
}
