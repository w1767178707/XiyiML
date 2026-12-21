use xiyiml::{
    DType, Result,
    snn::{HhCable, HhConfig, HhMorphology, HhSynapse},
};

fn cell() -> Result<HhCable> {
    let mut m = HhMorphology::new();
    let soma = m.soma(20.)?;
    let trunk = m.dendrite(soma, 60., 1.6, 120.)?;
    m.dendrite(trunk, 30., 1.8, 125.)?;
    m.add_compartment(Some(trunk), 2.5e-6, 0.001)?;
    HhCable::new(m, HhConfig::default(), DType::F64)?
        .with_synapses(vec![HhSynapse::excitatory(2, 0, 0.2)])
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-12 * expected.abs(),
        "{actual} != {expected}"
    );
}

#[test]
fn setters_recompute_shared_axial_resistance_and_preserve_geometry_across_rewiring() -> Result<()> {
    let model = cell()?;
    let original = model.effective_geometry()?;
    assert!(model.set_compartment_scale(1, 1.2, 1., 1.).is_err());
    assert!(model.set_synapse_tau(0, 0.7).is_err());
    let model = model.with_trainable_geometry()?;
    model.set_compartment_scale(0, 1.2, 1., 1.)?;
    model.set_compartment_scale(1, 2., 0.5, 0.8)?;
    model.set_compartment_scale(2, 1., 1.5, 1.3)?;
    model.set_compartment_scale(3, 0.5, 1., 2.)?;
    model.set_synapse_tau(0, 0.7)?;
    let model = model.with_trainable_geometry()?;
    let geometry = model.effective_geometry()?;
    let nodes = model.morphology().nodes();
    let trunk = nodes[1].half_resistance_ohm() * 0.5 / 4.;
    let leaf = nodes[2].half_resistance_ohm() * 1.5;
    close(geometry[0].0, original[0].0 * 1.44);
    assert_eq!(geometry[0].1, 0.);
    close(geometry[1].0, original[1].0);
    close(geometry[1].1, 800. / trunk);
    close(geometry[2].0, original[2].0 * 1.5);
    close(geometry[2].1, 1300. / (trunk + leaf));
    close(geometry[3].0, original[3].0 * 0.25);
    close(geometry[3].1, 0.002);
    close(model.synapse_time_constants()?[0], 0.7);
    let model = model.with_synapses(vec![
        HhSynapse::inhibitory(3, 2, 0.6),
        HhSynapse::excitatory(2, 1, 0.5),
    ])?;
    assert_eq!(model.effective_geometry()?, geometry);
    assert_eq!(model.synapse_time_constants()?, [10., 5.]);
    assert_eq!(model.geometry_log_gains().unwrap().shape(), [14]);
    let model = model.with_synapses(vec![])?;
    assert_eq!(model.geometry_log_gains().unwrap().shape(), [12]);
    assert!(model.synapse_time_constants()?.is_empty());
    Ok(())
}

#[test]
fn invalid_changes_are_atomic() -> Result<()> {
    let model = cell()?.with_trainable_geometry()?;
    model.set_synapse_tau(0, 0.3)?;
    let gains = model.geometry_log_gains().unwrap();
    let before = gains.data();
    for invalid in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(model.set_compartment_scale(1, invalid, 1., 1.).is_err());
        assert!(model.set_compartment_scale(1, 1., invalid, 1.).is_err());
        assert!(model.set_compartment_scale(1, 1., 1., invalid).is_err());
        assert!(model.set_synapse_tau(0, invalid).is_err());
    }
    assert!(model.set_compartment_scale(0, 1., 1.2, 1.).is_err());
    assert!(model.set_compartment_scale(0, 1., 1., 1.2).is_err());
    assert!(model.set_compartment_scale(3, 1., 1.2, 1.).is_err());
    assert!(model.set_compartment_scale(4, 1., 1., 1.).is_err());
    assert!(model.set_synapse_tau(1, 1.).is_err());
    assert_eq!(gains.data(), before);
    Ok(())
}
