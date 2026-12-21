use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{HhCable, HhConfig, HhMorphology, HhSynapse},
};

#[test]
fn discrete_parent_search_preserves_parameters_and_checks_cycles() -> Result<()> {
    let mut tree = HhMorphology::new();
    let soma = tree.soma(18.)?;
    let a = tree.dendrite(soma, 25., 2., 100.)?;
    let b = tree.dendrite(soma, 31., 1.5, 110.)?;
    let tip = tree.dendrite(b, 21., 1.2, 100.)?;
    let mut cell = HhCable::new(tree, HhConfig::default(), DType::F64)?
        .with_trainable_geometry()?
        .with_synapses(vec![HhSynapse::excitatory(tip, soma, 0.7)])?;
    cell.set_compartment_scale(b, 1.2, 1.1, 0.8)?;
    let params = cell.geometry_log_gains().unwrap().clone();
    let values = params.data();
    let x = Tensor::new([0., 0., 5., 0.].repeat(12), [12, 4])?;
    let simulate = |model: &HhCable| no_grad(|| model.multi_step_with_state(&x, None).map(|r| r.0));
    cell.reparent(b, Some(a))?;
    let target = simulate(&cell)?;
    let nodes = cell.morphology().nodes();
    let expected = 1000. / (nodes[b].half_resistance_ohm() + nodes[a].half_resistance_ohm());
    assert_eq!(nodes[b].axial_ms, expected);
    cell.reparent(b, Some(soma))?;
    assert_ne!(simulate(&cell)?.data(), target.data());
    let parent = cell.select_parent(b, &[None, Some(a)], |trial| {
        let diff = simulate(trial)?.sub(&target)?;
        diff.mul(&diff)?.mean()?.item()
    })?;
    assert_eq!(parent, Some(a));
    assert_eq!(cell.morphology().nodes()[tip].parent, Some(b));
    assert_eq!(cell.geometry_log_gains().unwrap().data(), values);
    let original = cell.morphology().clone();
    assert!(
        cell.select_parent(b, &[None, Some(tip)], |_| Ok(1.))
            .is_err()
    );
    assert!(cell.select_parent(b, &[None], |_| Ok(f64::NAN)).is_err());
    assert!(cell.reparent(b, Some(b)).is_err());
    assert!(cell.reparent(soma, None).is_err());
    assert_eq!(cell.morphology(), &original);
    cell.reparent(b, None)?;
    assert_eq!(cell.effective_geometry()?[b].1, 0.);
    cell.multi_step_with_state(&x, None)?.0.sum()?.backward()?;
    assert_eq!(params.grad().unwrap()[3 * b + 2], 0.);
    assert!(params.grad().unwrap()[3 * b].abs() > 1e-10);
    cell.reparent(b, Some(a))?;
    assert_eq!(simulate(&cell)?.data(), target.data());
    Ok(())
}
