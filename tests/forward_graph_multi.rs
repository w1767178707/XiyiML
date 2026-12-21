use xiyiml::{
    DType, Result, Tensor, autograd,
    nn::{ForwardGraph, GraphOp, Linear, Module, Relu, Sequential},
    no_grad,
    random::Rng,
};

#[test]
fn ports_validate_ownership_arity_and_preserve_legacy_slots() -> Result<()> {
    let mut old = ForwardGraph::new();
    assert_eq!(old.output_indices(), [0]);
    let other = old.relu(old.input())?;
    assert_eq!(old.output_indices(), [1]);
    assert!(ForwardGraph::build_multi(0, |_, _| unreachable!()).is_err());
    assert!(ForwardGraph::build_multi(1, |_, _| Ok(vec![])).is_err());
    assert!(ForwardGraph::build_multi(1, |_, _| Ok(vec![other])).is_err());
    let g = ForwardGraph::build_multi(2, |g, x| {
        assert!(g.add(x[0], other).is_err());
        let sum = g.add(x[0], x[1])?;
        Ok(vec![x[1], sum, x[0], sum])
    })?;
    assert_eq!(g.input_count(), 2);
    assert_eq!(g.output_indices(), [1, 2, 0, 2]);
    let a = Tensor::parameter(vec![-2.], [])?;
    let b = Tensor::parameter(vec![4.], [])?;
    assert!(g.forward(&a).is_err());
    assert!(g.forward_multi(&[&a]).is_err());
    assert!(g.forward_multi(&[&a, &b, &b]).is_err());
    assert!(Relu.forward_multi(&[&a, &b]).is_err());
    assert_eq!(Relu.forward_multi(&[&a])?[0].data(), [0.]);
    let again = g.forward_graph()?.unwrap();
    assert_eq!(again.output_indices(), g.output_indices());
    let y = Module::forward_multi(&again, &[&a, &b])?;
    assert_eq!(y[0].id(), b.id());
    assert_eq!(y[1].id(), y[3].id());
    y[1].add(&y[3])?.add(&y[2])?.backward()?;
    assert_eq!(a.grad().unwrap(), [3.]);
    assert_eq!(b.grad().unwrap(), [2.]);
    Ok(())
}

#[test]
fn exported_intermediates_are_not_elided_by_pointwise_or_gate_fusion() -> Result<()> {
    let x = Tensor::full(&[513], 2., DType::F32)?;
    let y = Tensor::full(&[513], 3., DType::F32)?;
    x.set_requires_grad(true)?;
    y.set_requires_grad(true)?;
    let g = ForwardGraph::build_multi(2, |g, p| {
        let a = g.square(p[1])?;
        let b = g.relu(a)?;
        let c = g.affine(b, 2., 1.)?;
        let gate = g.sigmoid(p[0])?;
        let product = g.mul(gate, c)?;
        let residual = g.add(product, p[0])?;
        Ok(vec![residual, b, gate, product])
    })?;
    let out = g.forward_multi(&[&x, &y])?;
    let gate = x.sigmoid()?;
    let b = y.square()?;
    let product = gate.mul(&b.scale(2.)?.add_scalar(1.)?)?;
    for (a, b) in out.iter().zip([product.add(&x)?, b, gate, product]) {
        assert_eq!(a.data(), b.data());
    }
    out[1].sum()?.backward()?;
    assert_eq!(y.grad().unwrap(), vec![6.; 513]);
    assert!(x.grad().is_none());
    Ok(())
}

#[test]
fn full_and_truncated_bptt_preserve_all_readouts_and_terminal_gradients() -> Result<()> {
    let step = ForwardGraph::build_multi(2, |g, p| {
        let memory = g.affine(p[1], 2., 0.)?;
        let next = g.add(p[0], memory)?;
        Ok(vec![next, g.square(next)?, next])
    })?;
    for (truncate, dx, dh) in [
        (None, [47., 23., 11., 5., 2.], 94.),
        (Some(2), [3., 1., 3., 1., 2.], 6.),
        (Some(1), [1., 1., 1., 1., 2.], 2.),
    ] {
        let expanded = step.unrolled(5, 1, truncate)?;
        assert_eq!(expanded.sequence_layout(), Some((5, 1)));
        assert_eq!(expanded.state_indices().len(), 5);
        let detached = expanded
            .operations()
            .iter()
            .filter(|(_, _, op)| matches!(op, GraphOp::Detach))
            .count();
        assert_eq!(detached, truncate.map_or(0, |k| 4 / k));
        let x = Tensor::parameter(vec![1., 2., 3., 4., 5.], [5])?;
        let h = Tensor::parameter(vec![2.], [])?;
        let (mut out, last) = step.unroll(&[&x], &[&h], truncate)?;
        out.extend(last);
        for y in [out, expanded.forward_multi(&[&x, &h])?] {
            x.zero_grad();
            h.zero_grad();
            assert_eq!(y[0].data(), [5., 12., 27., 58., 121.]);
            assert_eq!(y[1].data(), y[0].square()?.data());
            assert_eq!(y[2].data(), [121.]);
            let vjp = autograd::gradients(
                &[y[0].clone(), y[2].clone()],
                &[x.clone(), h.clone()],
                &[Some(&y[0].ones_like()?), None],
                false,
            )?;
            assert_eq!(vjp[0].data(), dx);
            assert_eq!(vjp[1].data(), [dh]);
            y[0].sum()?.add(&y[2])?.backward()?;
            assert_eq!(x.grad().unwrap(), dx);
            assert_eq!(h.grad().unwrap(), [dh]);
        }
    }
    Ok(())
}

#[test]
fn multi_seed_reverse_pass_visits_shared_nodes_once() -> Result<()> {
    use std::{cell::Cell, rc::Rc};
    let x = Tensor::parameter(vec![2., -3.], [2])?;
    let calls = Rc::new(Cell::new(0));
    let count = calls.clone();
    let shared = Tensor::operation(x.data(), x.shape(), vec![x.clone()], move |g| {
        count.set(count.get() + 1);
        Ok(vec![g.to_vec()])
    })?;
    let y = shared.square()?.sum()?;
    let seed = Tensor::new(vec![2., 3.], [2])?;
    let grads = autograd::gradients(
        &[shared.clone(), y, shared],
        std::slice::from_ref(&x),
        &[Some(&seed), None, Some(&seed)],
        false,
    )?;
    assert_eq!(calls.get(), 1);
    assert_eq!(grads[0].data(), [8., 0.]);
    assert!(x.grad().is_none());
    Ok(())
}

#[test]
fn multi_seed_tracks_higher_derivatives_and_rejects_invalid_roots() -> Result<()> {
    let x = Tensor::parameter(vec![2., -3.], [2])?;
    let a = x.square()?;
    let y = a.square()?.sum()?;
    let u = Tensor::parameter(vec![1., -2.], [2])?;
    let v = Tensor::new(vec![3., 1.], [2])?;
    let inputs = [x.clone(), a.clone()];
    let roots = [y.clone(), a.clone(), a.clone()];
    let seeds = [None, Some(&u), Some(&v)];
    for create_graph in [true, false] {
        let g = autograd::gradients(&roots, &inputs, &seeds, create_graph)?;
        assert_eq!(g[0].data(), [48., -102.]);
        assert_eq!(g[1].data(), [12., 17.]);
        assert_eq!(g[0].requires_grad(), create_graph);
        if create_graph {
            let h = g[0]
                .sum()?
                .gradients(&[x.clone(), u.clone()], None, false)?;
            assert_eq!(h[0].data(), [56., 106.]);
            assert_eq!(h[1].data(), [4., -6.]);
        }
    }
    let unused = std::slice::from_ref(&u);
    assert!(autograd::gradients(&roots, unused, &seeds, false).is_err());
    assert!(autograd::gradients_optional(&roots, unused, &seeds, false)?[0].is_none());
    let zeros = autograd::gradients_with_zeros(&roots, unused, &seeds, false)?;
    assert_eq!(zeros[0].data(), [0., 0.]);
    assert!(autograd::gradients(&[], &inputs, &[], false).is_err());
    assert!(autograd::gradients(&roots, &inputs, &seeds[..2], false).is_err());
    assert!(autograd::gradients(&roots, &inputs, &[None; 3], false).is_err());
    assert!(autograd::gradients(&[y], &inputs, &[Some(&u)], false).is_err());
    assert!(autograd::gradients(&[a.detach()], &inputs, &[Some(&u)], false).is_err());
    x.assign(&[1., 2.])?;
    assert!(autograd::gradients(&roots, &inputs, &seeds, false).is_err());
    Ok(())
}

#[test]
fn separate_drives_and_states_remap_ternary_edges_and_share_one_layer() -> Result<()> {
    let linear = Linear::new(1, 1, true, &mut Rng::new(43))?;
    let step = ForwardGraph::build_multi(4, |g, p| {
        let drive = g.apply_named(p[0], "drive", &linear)?;
        let x = g.where_positive(p[1], drive, p[2])?;
        let y = g.add(x, p[3])?;
        Ok(vec![y, x, y])
    })?;
    let expanded = step.unrolled(4, 2, None)?;
    assert_eq!(expanded.layer_name(3), Some("drive"));
    assert_eq!(expanded.parameters().len(), 2);
    assert_eq!(expanded.trainable_parameters()?.len(), 2);
    assert!(expanded.state_dict().keys().eq(step.state_dict().keys()));
    let x = Tensor::parameter(vec![1., -2., 3., 4.], [4, 1])?;
    let mask = Tensor::new(vec![-1., 1., -1., 1.], [4, 1])?;
    let h = Tensor::parameter(vec![0.5], [1])?;
    let c = Tensor::parameter(vec![0.1], [1])?;
    let (mut dynamic, last) = step.unroll(&[&x, &mask], &[&h, &c], None)?;
    dynamic.extend(last);
    let run = || expanded.forward_multi(&[&x, &mask, &h, &c]);
    let static_outputs = run()?;
    for (a, b) in dynamic.iter().zip(&static_outputs) {
        assert_eq!(a.data(), b.data());
    }
    let mut leaves = vec![x.clone(), h.clone(), c.clone()];
    leaves.extend(linear.parameters());
    let report = autograd::gradcheck(|| Ok(run()?.remove(0)), &leaves, Default::default())?;
    assert!(report.passed(), "{report:?}");
    assert!(no_grad(run)?.iter().all(|x| !x.requires_grad()));
    Ok(())
}

#[test]
fn state_only_final_loss_supports_second_derivatives() -> Result<()> {
    let step = ForwardGraph::build_multi(2, |g, p| {
        let z = g.mul(p[0], p[1])?;
        Ok(vec![z])
    })?;
    let x = Tensor::parameter(vec![2., 3.], [2])?;
    let h = Tensor::parameter(vec![5.], [])?;
    let (outputs, last) = step.unroll(&[&x], &[&h], None)?;
    assert!(outputs.is_empty());
    let expanded = step.unrolled(2, 1, None)?;
    for values in [last, expanded.forward_multi(&[&x, &h])?] {
        let objective = values[0].square()?;
        let grad = objective.gradients(std::slice::from_ref(&h), None, true)?;
        grad[0].backward()?;
        assert_eq!(h.grad().unwrap(), [72.]);
        h.zero_grad();
    }
    Ok(())
}

#[test]
fn dynamic_frame_layout_uses_reference_shape_only() -> Result<()> {
    let graph = ForwardGraph::build_multi(2, |g, p| {
        let reference = g.expect_dim(p[1], 1, 2, Some(4))?;
        let x = g.expect_dim(p[0], 0, 1, None)?;
        Ok(vec![g.restore_frames(x, reference)?])
    })?;
    for (b, t) in [(2, 2), (1, 4), (3, 3)] {
        let frames = Tensor::parameter(vec![1.; b * t * 2], [b * t, 2])?;
        let reference = Tensor::parameter(vec![1.; b * t * 3], [b, t, 3])?;
        let y = graph.forward_multi(&[&frames, &reference])?.remove(0);
        assert_eq!(y.shape(), [b, t, 2]);
        y.sum()?.backward()?;
        assert_eq!(frames.grad().unwrap(), frames.data());
        assert!(reference.grad().is_none());
    }
    for r in [&[4][..], &[4, 1], &[1, 5], &[3, 2]] {
        assert!(
            graph
                .forward_multi(&[&Tensor::zeros(&[4])?, &Tensor::zeros(r)?])
                .is_err()
        );
    }
    assert!(ForwardGraph::build(|g, x| g.expect_dim(x, 0, 2, Some(1))).is_err());
    Ok(())
}

#[test]
fn sequence_input_keeps_existing_time_axis_and_named_children() -> Result<()> {
    let layers = Sequential::new()
        .add(Relu)
        .add_named("proj", Linear::new(2, 1, false, &mut Rng::new(8))?)?;
    layers.parameters()[0].assign(&[1., 2.])?;
    let graph = ForwardGraph::build(|g, x| {
        assert!(g.apply_child(x, &layers, "unknown").is_err());
        let seq = g.ensure_sequence(x, 2, 3)?;
        let flat = g.flatten_range(seq, 0, 1)?;
        let relu = g.apply_child(flat, &layers, "0")?;
        let shaped = g.reshape_as(relu, seq)?;
        g.apply_child(shaped, &layers, "proj")
    })?;
    assert!(graph.state_dict().contains_key("proj.weight"));
    let x = Tensor::parameter(vec![1., 2.], [1, 2])?;
    let y = graph.forward(&x)?;
    assert_eq!(y.shape(), [1, 3, 1]);
    assert_eq!(y.data(), [5., 5., 5.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [3., 6.]);
    let frames = Tensor::new(vec![1., -2., -3., 4.], [1, 2, 2])?;
    assert_eq!(graph.forward(&frames)?.data(), [1., 8.]);
    assert!(graph.forward(&Tensor::zeros(&[1])?).is_err());
    assert!(ForwardGraph::build(|g, x| g.ensure_sequence(x, 0, 1)).is_err());
    assert!(ForwardGraph::build(|g, x| g.ensure_sequence(x, 1, 0)).is_err());
    Ok(())
}

#[test]
fn invalid_step_counts_time_axes_and_state_changes_return_errors() -> Result<()> {
    let g = ForwardGraph::build_multi(3, |_, p| Ok(vec![p[0], p[1]]))?;
    let a = Tensor::zeros(&[2, 1])?;
    let b = Tensor::zeros(&[3, 1])?;
    let empty = Tensor::zeros(&[0, 1])?;
    let h = Tensor::zeros(&[1])?;
    assert!(g.unrolled(0, 1, None).is_err());
    assert!(g.unrolled(usize::MAX, 1, None).is_err());
    assert!(g.unrolled(1, 3, None).is_err());
    assert!(g.unrolled(2, 1, Some(0)).is_err());
    assert!(g.unroll(&[&a, &b], &[&h], None).is_err());
    assert!(g.unroll(&[&empty, &empty], &[&h], None).is_err());
    let fixed = g.unrolled(2, 1, None)?;
    assert!(fixed.forward_multi(&[&b, &b, &h]).is_err());
    for invalid in [Tensor::zeros(&[2])?, h.to_dtype(DType::F32)?] {
        assert!(g.unroll(&[&a, &a], &[&invalid], None).is_err());
        assert!(fixed.forward_multi(&[&a, &a, &invalid]).is_err());
    }
    Ok(())
}

#[test]
fn inline_graph_remaps_ports_checks_shapes_and_keeps_aliases() -> Result<()> {
    let child = ForwardGraph::build_multi(3, |g, x| {
        let mask = g.expect_dim(x[0], 0, 2, Some(2))?;
        let value = g.where_positive(mask, x[1], x[2])?;
        let y = g.apply_named(value, "selected", &Relu)?;
        Ok(vec![x[1], y, g.detach(y)?, y])
    })?;
    let foreign = ForwardGraph::new().input();
    let model = ForwardGraph::build_multi(3, |g, x| {
        assert!(g.call_graph(&child, &x[..2]).is_err());
        assert!(g.call_graph(&child, &[x[0], foreign, x[2]]).is_err());
        assert!(g.call_graph(&child.unrolled(2, 0, None)?, x).is_err());
        assert!(g.operations().is_empty());
        let y = g.call_graph(&child, &[x[2], x[1], x[0]])?;
        let z = g.call_module(&child, &[x[2], y[1], x[0]])?;
        Ok(vec![y[0], y[1], y[2], y[3], z[1]])
    })?;
    assert_eq!(model.layer_name(3), Some("selected"));
    assert_eq!(model.layer_name(7), Some("selected_2"));
    let a = Tensor::parameter(vec![2., 3.], [2])?;
    let b = Tensor::parameter(vec![5., 7.], [2])?;
    let mask = Tensor::parameter(vec![-1., 1.], [2])?;
    assert!(
        model
            .forward_multi(&[&a, &b, &Tensor::parameter(vec![1.], [1])?])
            .is_err()
    );
    let y = model.forward_multi(&[&a, &b, &mask])?;
    assert_eq!(y[0].id(), b.id());
    assert_eq!(y[1].id(), y[3].id());
    assert_eq!(y[4].data(), [2., 7.]);
    y[4].add(&y[2])?.sum()?.backward()?;
    assert_eq!(a.grad().unwrap(), [1., 0.]);
    assert_eq!(b.grad().unwrap(), [0., 1.]);
    Ok(())
}

#[test]
fn inline_module_rejects_undeclared_parameters() -> Result<()> {
    #[derive(Debug)]
    struct Partial(Tensor);
    impl Module for Partial {
        fn parameters(&self) -> Vec<Tensor> {
            vec![self.0.clone()]
        }
        fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
            Ok(Some(ForwardGraph::new()))
        }
    }
    let partial = Partial(Tensor::parameter(vec![1.], [])?);
    let mut g = ForwardGraph::new();
    assert!(g.call_module(&partial, &[g.input()]).is_err());
    Ok(())
}
