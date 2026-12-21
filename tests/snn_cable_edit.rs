use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    optim::{Adam, AdamConfig, Optimizer, ParameterGroup, Sgd, SgdConfig},
    snn::{HhCable, HhConfig, HhGatedTree, HhMorphology, HhSolver, HhSynapse, SpikingLayer},
};

fn cable() -> Result<HhCable> {
    let mut m = HhMorphology::new();
    m.soma(20.)?;
    m.dendrite(0, 8., 2., 100.)?;
    m.dendrite(0, 12., 1.5, 100.)?;
    m.dendrite(1, 20., 1., 105.)?;
    m.dendrite(2, 22., 1.3, 110.)?;
    HhCable::new(m, HhConfig::default(), DType::F64)?
        .with_solver(HhSolver::Implicit, 2)?
        .with_synapses(vec![
            HhSynapse::excitatory(3, 0, 0.4),
            HhSynapse::inhibitory(4, 2, 0.7),
            HhSynapse::inhibitory(0, 1, 0.2),
        ])?
        .with_trainable_geometry()
}

#[test]
fn staged_rewire_keeps_source_leaves_independent_and_reuses_unchanged_state() -> Result<()> {
    let original = cable()?;
    let (next, map) = original.edited_topology(|e| e.reparent(3, Some(2)))?;
    assert!(map.preserves_layout());
    assert_eq!(original.morphology().nodes()[3].parent, Some(1));
    assert_eq!(next.morphology().nodes()[3].parent, Some(2));
    let mut values = next.channels().data();
    values[0] += 0.1;
    next.channels().assign(&values)?;
    assert_ne!(next.channels().data()[0], original.channels().data()[0]);
    let input = Tensor::parameter(vec![1.; 30], [3, 2, 5])?;
    let state = original.initial_state(&[2])?;
    assert_eq!(map.remap_input(&input)?.id(), input.id());
    assert_eq!(map.remap_state(&state)?.id(), state.id());
    assert!(map.remap_state(&input).is_err());
    let (_, replaced) = original.edited_topology(|e| {
        e.remove_compartment(4)?;
        e.dendrite(2, 22., 1.3, 110.)?;
        e.add_synapse(HhSynapse::inhibitory(4, 2, 0.7))?;
        Ok(())
    })?;
    assert!(!replaced.preserves_layout());
    assert_eq!(replaced.compartments().len(), original.morphology().len());
    assert_eq!(replaced.synapses().len(), original.synapses().len());
    Ok(())
}

#[test]
fn edits_reindex_branches_parameters_synapses_and_batched_states() -> Result<()> {
    let mut cell = cable()?;
    let mut p = cell.channels().data();
    p[40] = 0.15;
    cell.channels().assign(&p)?;
    cell.synapse_log_gains().unwrap().assign(&[0.1, 0.2, 0.3])?;
    cell.synapse_log_gains().unwrap().set_requires_grad(false)?;
    cell.set_synapse_tau(1, 3.)?;
    cell.set_compartment_scale(4, 1.4, 1.5, 1.1)?;
    let geometry = cell.effective_geometry()?;
    let x = Tensor::parameter((0..30).map(|i| i as f64).collect(), [3, 2, 5])?;
    let (y, tail) = cell.multi_step_with_state(&x, None)?;
    let map = cell.edit_topology(|e| {
        e.remove_subtree(1)?;
        assert_eq!(e.mapping().compartments(), [Some(0), Some(2), Some(4)]);
        let tip = e.dendrite(1, 20., 1., 100.)?;
        e.add_synapse(HhSynapse::excitatory(tip, 0, 0.2))?;
        Ok(())
    })?;
    assert_eq!(map.compartments(), [Some(0), Some(2), Some(4), None]);
    assert_eq!(map.synapses(), [Some(1), None]);
    assert_eq!(cell.synapses()[0].pre, 2);
    assert_eq!(cell.synapses()[0].post, 1);
    assert_eq!(cell.morphology().nodes()[2].parent, Some(1));
    assert_eq!(cell.channels().data()[20], 0.15);
    assert_eq!(cell.channels().data()[33], cell.base().e_na);
    assert_eq!(cell.effective_geometry()?[2], geometry[4]);
    assert!((cell.synapse_time_constants()?[0] - 3.).abs() < 1e-12);
    assert_eq!(cell.synapse_log_gains().unwrap().data(), [0.2, 0.]);
    assert!(!cell.synapse_log_gains().unwrap().requires_grad());
    assert_eq!(cell.solver(), HhSolver::Implicit);
    assert_eq!(cell.substeps(), 2);
    let drive = map.remap_input(&x)?;
    assert_eq!(drive.shape(), [3, 2, 4]);
    assert_eq!(drive.narrow(2, 3, 1)?.data(), vec![0.; 6]);
    let state = map.remap_state(&tail)?;
    assert_eq!(state.shape(), [2, 18]);
    assert_eq!(state.narrow(1, 8, 4)?.data(), tail.narrow(1, 16, 4)?.data());
    assert_eq!(
        state.narrow(1, 16, 1)?.data(),
        tail.narrow(1, 21, 1)?.data()
    );
    assert_eq!(
        state.narrow(1, 12, 4)?.data(),
        cell.initial_state(&[2])?.narrow(1, 12, 4)?.data()
    );
    assert_eq!(state.narrow(1, 17, 1)?.data(), [0., 0.]);
    let z = cell.multi_step_with_state(&drive, Some(&state))?.0;
    z.sum()?.add(&y.sum()?)?.backward()?;
    assert!(x.grad().unwrap().iter().all(|v| v.is_finite()));
    assert!(cell.channels().grad().unwrap()[30].abs() > 0.);
    Ok(())
}

#[test]
fn edit_rollback_and_state_gradient_mask() -> Result<()> {
    let mut cell = cable()?;
    let id = cell.channels().id();
    let before = cell.morphology().clone();
    assert!(cell.edit_topology(|e| e.remove_subtree(0)).is_err());
    assert!(cell.edit_topology(|e| e.remove_compartment(1)).is_err());
    assert!(
        cell.edit_topology(|e| {
            e.remove_subtree(1)?;
            e.reparent(2, Some(2))
        })
        .is_err()
    );
    assert_eq!(cell.morphology(), &before);
    assert_eq!(cell.channels().id(), id);
    let map = cell.edit_topology(|e| {
        e.remove_synapse(1)?;
        e.remove_compartment(3)?;
        e.remove_synapse(0)?;
        e.soma(15.)?;
        Ok(())
    })?;
    assert!(cell.synapse_log_gains().is_none());
    let state = Tensor::parameter(vec![0.; 23], [23])?;
    map.remap_state(&state)?.sum()?.backward()?;
    let mut expected = vec![1.; 23];
    expected[12..16].fill(0.);
    expected[20..].fill(0.);
    assert_eq!(state.grad().unwrap(), expected);
    assert!(map.remap_state(&Tensor::zeros(&[22])?).is_err());
    assert!(map.remap_input(&Tensor::zeros(&[3])?).is_err());
    Ok(())
}

fn update(opt: &mut impl Optimizer) -> Result<()> {
    for p in opt.parameters() {
        p.set_grad((0..p.numel()).map(|j| 0.001 * (j + 1) as f64).collect())?;
    }
    opt.step()
}

#[test]
fn adam_edit_remaps_shared_coordinates_and_packed_moments() -> Result<()> {
    let mut layer = SpikingLayer::sequence(cable()?);
    let parameters = layer.parameters();
    let mut adam = Adam::with_config(
        parameters.clone(),
        AdamConfig {
            amsgrad: true,
            decoupled_weight_decay: true,
            weight_decay: 0.01,
            ..Default::default()
        },
    )?;
    update(&mut adam)?;
    let before = adam.state_dict();
    let map = layer.cell_mut().edit_with_adam(&mut adam, |draft| {
        draft.remove_subtree(1)?;
        draft.soma(20.)?;
        draft.add_synapse(HhSynapse::excitatory(0, 3, 0.1))?;
        Ok(())
    })?;
    let after = adam.state_dict();
    assert!(map.matches_previous_parameters(&parameters));
    assert!(map.matches_parameters(&layer.parameters()));
    assert!(map.matches_parameters(adam.parameters()));
    assert_eq!(after.step, 1);
    assert_eq!(after.parameter_steps, [1, 1, 1]);
    assert_eq!(after.config, before.config);
    let mapping = [
        (0..10)
            .chain(20..30)
            .chain(40..50)
            .map(Some)
            .chain([None; 10])
            .collect::<Vec<_>>(),
        vec![Some(1), None],
        vec![
            Some(0),
            Some(1),
            Some(2),
            Some(6),
            Some(7),
            Some(8),
            Some(12),
            Some(13),
            Some(14),
            None,
            None,
            None,
            Some(16),
            None,
        ],
    ];
    let mut packed = Vec::new();
    for (i, indices) in mapping.iter().enumerate() {
        let mut data = Vec::new();
        for (old, new) in [
            (&before.first_moments, &after.first_moments),
            (&before.second_moments, &after.second_moments),
            (&before.extra_moments, &after.extra_moments),
        ] {
            let expected: Vec<_> = indices
                .iter()
                .map(|j| j.map_or(0., |j| old[i][j]))
                .collect();
            assert_eq!(expected, new[i]);
            data.extend_from_slice(&old[i]);
        }
        packed.push(Tensor::new(data, [3, parameters[i].numel()])?);
    }
    assert!(map.remap_moments(&packed[..2]).is_err());
    for (i, m) in map.remap_moments(&packed)?.iter().enumerate() {
        assert_eq!(
            m.data(),
            [
                &after.first_moments[i][..],
                &after.second_moments[i],
                &after.extra_moments[i]
            ]
            .concat()
        );
    }
    update(&mut adam)?;
    assert_eq!(adam.state_dict().step, 2);
    Ok(())
}

#[test]
fn momentum_resize_preserves_unrelated_leaves_groups_and_frozen_parameters() -> Result<()> {
    let mut layer = SpikingLayer::rate(cable()?);
    let p = layer.parameters();
    p[2].set_requires_grad(false)?;
    let extra = Tensor::parameter(vec![0.1], [1])?;
    let mut opt = Sgd::with_groups(
        vec![
            ParameterGroup::new(vec![p[1].clone()], 0.01, 0.)?,
            ParameterGroup::new(vec![extra.clone(), p[0].clone()], 0.02, 0.001)?,
        ],
        SgdConfig {
            momentum: 0.75,
            ..Default::default()
        },
    )?;
    opt.apply_group_hyperparameters(&[0.03, 0.04], Some(&[0.6, 0.8]))?;
    update(&mut opt)?;
    let before = opt.state_dict();
    layer.cell_mut().edit_with_sgd(&mut opt, |draft| {
        for i in (0..3).rev() {
            draft.remove_synapse(i)?;
        }
        draft.soma(17.)?;
        Ok(())
    })?;
    let second = opt.state_dict();
    assert!(!layer.cell().geometry_log_gains().unwrap().requires_grad());
    assert_eq!(second.parameter_steps, [1, 1]);
    assert_eq!(second.param_groups.len(), 1);
    assert_eq!(second.param_groups[0].parameter_indices, [0, 1]);
    assert_eq!(second.learning_rate, 0.04);
    assert_eq!(opt.group_momentums().unwrap(), [0.8]);
    assert_eq!(opt.parameters()[0].id(), extra.id());
    assert_eq!(second.first_moments[0], before.first_moments[1]);
    assert_eq!(second.first_moments[1][..50], before.first_moments[2]);
    assert_eq!(second.first_moments[1][50..], [0.; 10]);
    layer.cell_mut().edit_with_sgd(&mut opt, |e| {
        e.add_synapse(HhSynapse::excitatory(1, 2, 0.1))?;
        Ok(())
    })?;
    assert_eq!(opt.state_dict().parameter_steps, [1, 1, 0]);
    assert!(opt.state_dict().first_moments[2].is_empty());
    update(&mut opt)?;
    assert_eq!(opt.state_dict().parameter_steps, [2, 2, 1]);
    Ok(())
}

#[test]
fn incompatible_optimizer_edit_rolls_back_both_model_and_optimizer() -> Result<()> {
    let mut cell = cable()?;
    let mut opt = Adam::new(vec![cell.channels().clone()], 0.001)?;
    let id = cell.channels().id();
    let old = opt.state_dict();
    assert!(
        cell.edit_with_adam(&mut opt, |draft| draft.remove_subtree(1))
            .is_err()
    );
    assert_eq!(cell.channels().id(), id);
    assert_eq!(cell.morphology().len(), 5);
    assert_eq!(old, opt.state_dict());
    Ok(())
}

#[test]
fn soft_edges_act_inside_the_physical_solve_and_harden_without_renumbering() -> Result<()> {
    let gates = HhGatedTree::new(cable()?, 0.8)?;
    let logits = [0.5, 0.7, -0.3, 0.1, -0.9];
    gates.logits().assign(&logits)?;
    let keep = gates.probabilities()?.data();
    assert_eq!(keep[0], 0.);
    let expected = cable()?;
    for (i, &p) in keep.iter().enumerate().skip(1) {
        expected.set_compartment_scale(i, 1., 1., p)?;
    }
    let x = Tensor::new((0..75).map(|j| (j % 13) as f64).collect(), [5, 3, 5])?;
    let (y, state) = gates.multi_step_with_state(&x, None)?;
    let (truth, tail) = expected.multi_step_with_state(&x, None)?;
    for (a, b) in y
        .data()
        .iter()
        .chain(state.data().iter())
        .zip(truth.data().iter().chain(tail.data().iter()))
    {
        assert!((a - b).abs() < 1e-11);
    }
    let weight = Tensor::new([0., -0.3, 1., 0.1, 0.7].repeat(15), [5, 3, 5])?;
    y.mul(&weight)?.sum()?.backward()?;
    let grad = gates.logits().grad().unwrap();
    assert_eq!(grad[0], 0.);
    assert!(grad[1..].iter().any(|v| v.abs() > 1e-6));
    for i in 1..5 {
        let f = |delta: f64| -> Result<f64> {
            let mut trial = logits;
            trial[i] += delta;
            gates.logits().assign(&trial)?;
            gates
                .multi_step_with_state(&x, None)?
                .0
                .mul(&weight)?
                .sum()?
                .item()
        };
        let numeric = (f(1e-4)? - f(-1e-4)?) / 2e-4;
        assert!(
            (grad[i] - numeric).abs() < 2e-6,
            "{} vs {}",
            grad[i],
            numeric
        );
    }
    gates.logits().assign(&logits)?;
    let hard = gates.into_hard(0.5)?;
    assert_eq!(
        hard.morphology()
            .nodes()
            .iter()
            .map(|n| n.parent)
            .collect::<Vec<_>>(),
        [None, Some(0), None, Some(1), None]
    );
    let endpoints = |cell: &HhCable| {
        cell.synapses()
            .iter()
            .map(|s| (s.pre, s.post))
            .collect::<Vec<_>>()
    };
    assert_eq!(endpoints(&hard), endpoints(&expected));
    hard.multi_step_with_state(&x, Some(&state))?;
    Ok(())
}

#[test]
fn gates_keep_geometry_optional_and_regularize_only_axial_edges() -> Result<()> {
    let mut tree = HhMorphology::new();
    tree.soma(20.)?;
    tree.add_compartment(Some(0), 1e-5, 0.001)?;
    let make = || HhCable::new(tree.clone(), HhConfig::default(), DType::F64);
    assert!(HhGatedTree::new(make()?, 1.).is_err());
    let g = HhGatedTree::new(make()?, 0.25)?;
    g.probabilities()?.sum()?.backward()?;
    assert_eq!(g.logits().grad().unwrap(), [0., 0.1875]);
    let hard = g.into_hard(0.5)?;
    assert!(hard.geometry_log_gains().is_none());
    assert!(hard.morphology().nodes()[1].parent.is_none());
    Ok(())
}

#[test]
fn edited_projection_moves_sgd_groups_and_resizes_custom_coordinates() -> Result<()> {
    use xiyiml::{
        nn::{ForwardGraph, Linear},
        snn::{HhModelEdit, HhParameterTransfer},
    };
    let layer = SpikingLayer::sequence(HhCable::population(3, HhConfig::default(), DType::F64)?);
    let head = Linear::from_weights(
        Tensor::parameter(vec![1., 2., 3., 4., 5., 6.], [2, 3])?,
        None,
    )?;
    let old = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &layer)?;
        g.apply(y, &head)
    })?;
    // Deliberately use the reverse order of the graph's parameters.
    let mut opt = Sgd::with_groups(
        vec![
            ParameterGroup::new(head.parameters(), 0.1, 0.)?,
            ParameterGroup::new(layer.parameters(), 0.02, 0.)?,
        ],
        SgdConfig {
            momentum: 0.65,
            ..Default::default()
        },
    )?;
    update(&mut opt)?;
    let prior = opt.state_dict();
    let mut change = HhModelEdit::new();
    let (candidate, map) = change.cable(&layer, |tree| {
        tree.remove_compartment(1)?;
        tree.dendrite(0, 32., 1.2, 100.)?;
        tree.add_synapse(HhSynapse::excitatory(0, 1, 0.2))?;
        Ok(())
    })?;
    let resized = change.linear(&head, Some(&map), None)?;
    let values = head.weight.data();
    assert_eq!(
        resized.weight.data(),
        [values[0], values[2], 0., values[3], values[5], 0.]
    );
    let next = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &candidate)?;
        g.apply(y, &resized)
    })?;
    let mut replacement = change.sgd(&old, &next, &opt)?;
    let state = replacement.state_dict();
    let m = &prior.first_moments[0];
    assert_eq!(state.first_moments[2], [m[0], m[2], 0., m[3], m[5], 0.]);
    assert_eq!(state.param_groups[0].parameter_indices, [2]);
    assert_eq!(state.param_groups[1].parameter_indices, [0, 1]);
    assert_eq!(state.parameter_steps, [1, 0, 1]);
    update(&mut replacement)?;
    assert_eq!(replacement.state_dict().parameter_steps, [2, 1, 2]);
    assert_eq!(opt.state_dict().parameter_steps, [1, 1]);
    change.include(&map);
    assert!(change.sgd(&old, &next, &opt).is_err());
    let t = Tensor::parameter((0..9).map(|i| i as f64).collect(), [3, 3])?;
    let mut weights = HhModelEdit::new();
    assert!(weights.parameter(&t, &[Some(&map)], 0.).is_err());
    let new = weights.parameter(&t, &[Some(&map), Some(&map)], -1.)?;
    assert_eq!(new.data(), [0., 2., -1., 6., 8., -1., -1., -1., -1.]);
    assert!(matches!(
        weights.transfers(&[t], &[new])?[0],
        HhParameterTransfer::Resize { .. }
    ));
    Ok(())
}
