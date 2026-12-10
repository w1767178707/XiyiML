use std::cell::Cell;
use xiyiml::{
    DType, Error, Result, Tensor,
    func::{self, GradOptions, UnusedInput},
};

fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/function_transforms_cpu.txt")
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{name}=")))
        .unwrap_or_else(|| panic!("missing {name}"))
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() < 2e-9 * (1. + b.abs()),
            "element {i}: {a} != {b}"
        );
    }
}
fn leaf(shape: &[usize], shift: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i % 11) as f64 * 0.13 - 0.4 + shift)
            .collect(),
        shape.to_vec(),
    )
}
fn direction(x: &Tensor, i: usize) -> Result<Tensor> {
    Tensor::new_with_dtype(
        (0..x.numel())
            .map(|j| 0.2 * (j as f64 * 0.31 + i as f64 * 0.27).cos() + 0.07)
            .collect(),
        x.shape(),
        x.dtype(),
    )
}
fn options(argnums: &[usize]) -> GradOptions {
    GradOptions {
        argnums: argnums.to_vec(),
        create_graph: true,
        ..Default::default()
    }
}
fn check(name: &str, outputs: &[Tensor], inputs: &[Tensor]) -> Result<()> {
    let mut loss = Tensor::scalar(0.);
    for (i, y) in outputs.iter().enumerate() {
        close(&y.data(), &fixture(&format!("{name}.out{i}")));
        loss = loss.add(&y.tanh()?.square()?.sum()?)?;
    }
    let gs = loss.gradients_with_zeros(inputs, None, true)?;
    let mut dot = Tensor::scalar(0.);
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &fixture(&format!("{name}.g{i}")));
        dot = dot.add(&g.mul(&direction(&inputs[i], i)?)?.sum()?)?;
    }
    let hs = if dot.requires_grad() {
        dot.gradients_with_zeros(inputs, None, false)?
    } else {
        inputs
            .iter()
            .map(Tensor::zeros_like)
            .collect::<Result<Vec<_>>>()?
    };
    for (i, h) in hs.iter().enumerate() {
        close(&h.data(), &fixture(&format!("{name}.h{i}")));
    }
    Ok(())
}
fn scalar(args: &[Tensor]) -> Result<Tensor> {
    args[0]
        .mul(&args[1])?
        .sin()?
        .sum()?
        .add(&args[1].powf(3.)?.sum()?.scale(0.2)?)
}
fn multi(args: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![
        args[0].mul(&args[1])?.tanh()?,
        args[0].sum_dim(0, false)?.add(&args[1].square()?)?,
    ])
}
fn single(args: &[Tensor]) -> Result<Tensor> {
    func::linear(&args[2], &args[0], Some(&args[1]))?
        .tanh()?
        .sub(&args[3])?
        .square()?
        .mean()
}

#[test]
fn scalar_multi_argument_gradients_and_higher_products_match_torch_func() -> Result<()> {
    let inputs = [leaf(&[2, 3], 0.)?, leaf(&[3], 0.2)?];
    let (value, gs) = func::value_and_grad(scalar, &inputs, &options(&[1, 0]))?;
    close(&value.data(), &fixture("grad.value"));
    check("grad", &gs, &inputs)?;
    let ((value, aux), gs) = func::value_and_grad_with_aux(
        |xs| Ok((scalar(xs)?, vec![xs[0].cos()?])),
        &inputs,
        &options(&[1, 0]),
    )?;
    close(&value.data(), &fixture("grad.value"));
    close(&aux[0].data(), &inputs[0].cos()?.data());
    check("grad", &gs, &inputs)?;
    Ok(())
}

#[test]
fn reusable_multi_output_vjp_and_mixed_hvps_match_torch() -> Result<()> {
    let inputs = [leaf(&[2, 3], 0.)?, leaf(&[3], 0.2)?];
    let (outputs, pullback) = func::vjp(multi, &inputs)?;
    for (i, y) in outputs.iter().enumerate() {
        close(&y.data(), &fixture(&format!("vjp.primal{i}")));
    }
    let seeds = outputs
        .iter()
        .enumerate()
        .map(|(i, y)| direction(y, i))
        .collect::<Result<Vec<_>>>()?;
    let gs = pullback.apply(&seeds, true)?;
    check("vjp", &gs, &inputs)?;
    let other = seeds
        .iter()
        .map(|s| s.scale(0.7))
        .collect::<Result<Vec<_>>>()?;
    for (i, g) in pullback.apply(&other, false)?.iter().enumerate() {
        close(&g.data(), &fixture(&format!("vjp.repeat{i}")));
        assert!(!g.requires_grad());
    }
    assert!(pullback.apply(&seeds[..1], false).is_err());
    let wrong = [seeds[0].flatten()?, seeds[1].clone()];
    assert!(pullback.apply(&wrong, false).is_err());
    let bad_type = seeds
        .iter()
        .map(|s| s.to_dtype(DType::F32))
        .collect::<Result<Vec<_>>>()?;
    assert!(pullback.apply(&bad_type, false).is_err());
    inputs[0].assign(&inputs[0].data())?;
    assert!(pullback.apply(&seeds, false).is_err());
    Ok(())
}

#[test]
fn jacrev_dense_hessian_blocks_and_derivatives_match_torch() -> Result<()> {
    let inputs = [leaf(&[2, 2], 0.)?, leaf(&[2], 0.17)?];
    let js = func::jacrev(
        |xs| xs[0].mul(&xs[1])?.sin()?.add(&xs[1].square()?),
        &inputs,
        &options(&[1, 0]),
    )?;
    assert_eq!(js[0].shape(), [2, 2, 2]);
    assert_eq!(js[1].shape(), [2, 2, 2, 2]);
    check("jac", &js, &inputs)?;
    let inputs = [leaf(&[2, 3], 0.)?, leaf(&[3], 0.2)?];
    let hs = func::hessian(scalar, &inputs, &options(&[0, 1]))?;
    assert_eq!(hs.len(), 2);
    assert_eq!(hs[0][1].shape(), [2, 3, 3]);
    let flat = hs.into_iter().flatten().collect::<Vec<_>>();
    check("hess", &flat, &inputs)?;
    Ok(())
}

#[test]
fn matrix_free_multi_input_jvp_differentiates_primals_and_tangents() -> Result<()> {
    let inputs = [leaf(&[2, 3], 0.)?, leaf(&[3], 0.2)?];
    let tangents = [leaf(&[2, 3], 0.3)?, leaf(&[3], 0.4)?];
    let (values, jv) = func::jvp(multi, &inputs, &tangents, true)?;
    assert_eq!(values.len(), 2);
    check(
        "jvp",
        &jv,
        &[
            inputs[0].clone(),
            inputs[1].clone(),
            tangents[0].clone(),
            tangents[1].clone(),
        ],
    )?;
    let (_, jv) = func::jvp(multi, &inputs, &tangents, false)?;
    assert!(jv.iter().all(|t| !t.requires_grad()));
    assert!(func::jvp(multi, &inputs, &tangents[..1], false).is_err());
    let custom = |xs: &[Tensor]| {
        let n = xs[0].numel();
        Ok(vec![Tensor::operation(
            xs[0].data(),
            xs[0].shape(),
            vec![xs[0].clone()],
            move |g| {
                assert_eq!(g.len(), n);
                Ok(vec![g.to_vec()])
            },
        )?])
    };
    assert!(func::jvp(custom, &inputs[..1], &tangents[..1], false).is_err());
    Ok(())
}

#[test]
fn linearization_reuses_one_forward_and_matches_torch_products() -> Result<()> {
    let inputs = [leaf(&[2, 3], 0.)?, leaf(&[3], 0.2)?];
    let tangents = [leaf(&[2, 3], 0.3)?, leaf(&[3], 0.4)?];
    let calls = Cell::new(0);
    let (outputs, linear, aux) = xiyiml::no_grad(|| {
        func::linearize_with_aux(
            |args| {
                calls.set(calls.get() + 1);
                Ok((multi(args)?, args[1].sum()?))
            },
            &inputs,
        )
    })?;
    let first = xiyiml::no_grad(|| linear.apply(&tangents, true))?;
    let all = [&inputs[..], &tangents[..]].concat();
    check("jvp", &first, &all)?;
    let scaled = tangents
        .iter()
        .map(|v| v.scale(-0.25))
        .collect::<Result<Vec<_>>>()?;
    for (old, new) in first.iter().zip(linear.apply(&scaled, false)?) {
        close(&new.data(), &old.scale(-0.25)?.data());
        assert!(!new.requires_grad());
    }
    assert_eq!(calls.get(), 1);
    close(&aux.data(), &inputs[1].sum()?.data());
    assert!(all.iter().all(|x| x.grad().is_none()));
    assert!(linear.apply(&tangents[..1], false).is_err());
    outputs[0].detach().assign(&outputs[0].data())?;
    assert!(linear.apply(&tangents, false).is_err());
    Ok(())
}

#[test]
fn directional_jacobian_matches_torch_blocks_and_higher_derivatives() -> Result<()> {
    let inputs = [leaf(&[2, 2], 0.)?, leaf(&[2], 0.17)?];
    let f = |xs: &[Tensor]| xs[0].mul(&xs[1])?.sin()?.add(&xs[1].square()?);
    let js = func::jacfwd(f, &inputs, &options(&[1, 0]))?;
    assert_eq!(js[0].shape(), [2, 2, 2]);
    assert_eq!(js[1].shape(), [2, 2, 2, 2]);
    check("jac", &js, &inputs)?;
    let with_metadata = [inputs[0].clone(), Tensor::from_i64(vec![2], [])?];
    let opts = GradOptions::default();
    let (blocks, count) = func::jacfwd_with_aux(
        |x| {
            Ok((
                vec![x[0].to_dtype(DType::F32)?, x[0].sum()?],
                x[1].data_i64()?[0],
            ))
        },
        &with_metadata,
        &opts,
    )?;
    assert_eq!(count, 2);
    assert_eq!(blocks[0][0].dtype(), DType::F32);
    assert_eq!(blocks[0][0].shape(), [2, 2, 2, 2]);
    assert_eq!(
        blocks[0][0].data(),
        (0..16).map(|i| f64::from(i % 5 == 0)).collect::<Vec<_>>()
    );
    assert_eq!(blocks[1][0].data(), vec![1.; 4]);
    let (rev, aux) = func::jacrev_with_aux(|xs| Ok((vec![f(xs)?], xs[1].id())), &inputs, &opts)?;
    assert_ne!(aux, inputs[1].id());
    close(&rev[0][0].data(), &js[1].data());
    Ok(())
}

#[test]
fn directional_transforms_cover_unused_empty_aliased_and_mutated_inputs() -> Result<()> {
    let p = Tensor::parameter(vec![3.], [])?;
    let xs = [p.clone(), p.clone()];
    let both = GradOptions {
        argnums: vec![0, 1],
        ..Default::default()
    };
    let strict = GradOptions {
        unused: UnusedInput::Error,
        ..both.clone()
    };
    let f = |args: &[Tensor]| Ok(vec![args[0].square()?, Tensor::scalar(8.)]);
    let js = func::jacfwd_many(f, &xs, &both)?;
    assert_eq!(js[0][0].item()?, 6.);
    assert_eq!(js[0][1].item()?, 0.);
    assert_eq!(js[1][0].item()?, 0.);
    assert!(func::jacfwd_many(f, &xs, &strict).is_err());
    let empty = [Tensor::zeros(&[0, 2])?];
    let js = func::jacfwd_many(
        |x| Ok(vec![x[0].sum()?, x[0].clone()]),
        &empty,
        &GradOptions::default(),
    )?;
    assert_eq!(js[0][0].shape(), [0, 2]);
    assert_eq!(js[1][0].shape(), [0, 2, 0, 2]);
    let (y, pb, aux) = func::vjp_with_aux(|a| Ok((vec![a[0].mul(&a[1])?], 9)), &xs)?;
    assert_eq!(aux, 9);
    assert_eq!(pb.apply(&[y[0].ones_like()?], false)?[1].item()?, 3.);
    let (ys, dirs, tag) = func::jvp_with_aux(
        |a| Ok((f(a)?, "fit")),
        &xs,
        &[p.ones_like()?, p.zeros_like()?],
        false,
    )?;
    assert_eq!(ys[0].item()?, 9.);
    assert_eq!(dirs[0].item()?, 6.);
    assert_eq!(tag, "fit");
    let (_, linear) = func::linearize(f, &xs)?;
    p.assign(&[7.])?;
    assert!(linear.apply(&xs, false).is_err());
    Ok(())
}

#[test]
fn gauss_newton_product_reuses_residuals_and_tracks_both_factors() -> Result<()> {
    let p = Tensor::parameter(vec![2.0], [])?;
    let v = Tensor::parameter(vec![0.25], [])?;
    let data = Tensor::from_i64(vec![3], [])?;
    // J = [2p, 3]ᵀ. The second derivative of the squared residuals
    // also has a residual-curvature term, excluded from JᵀJ.
    let (_, map) = func::linearize_argnums(
        |x| {
            Ok(vec![
                x[1].square()?,
                x[1].scale(x[0].data_i64()?[0] as f64)?,
            ])
        },
        &[data, p.clone()],
        &[1],
    )?;
    let normal = map
        .normal_product(std::slice::from_ref(&v), true)?
        .remove(0);
    close(&normal.data(), &[6.25]);
    let derivatives = normal.gradients(&[p, v], None, false)?;
    close(&derivatives[0].data(), &[4.]);
    close(&derivatives[1].data(), &[25.]);
    assert_eq!(
        map.apply_transpose(&[Tensor::scalar(2.), Tensor::scalar(-1.)], false)?[0].item()?,
        5.
    );
    Ok(())
}

#[test]
fn empty_output_has_no_jacobian_rows_and_captured_weights_invalidate_both_maps() -> Result<()> {
    let x = [Tensor::parameter(vec![0.5], [])?];
    let opts = GradOptions {
        unused: UnusedInput::Error,
        ..Default::default()
    };
    let empty = |_: &[Tensor]| Tensor::zeros(&[0, 2]);
    assert_eq!(
        func::jacfwd(empty, &x, &opts)?[0].shape(),
        func::jacrev(empty, &x, &opts)?[0].shape()
    );
    let weight = Tensor::scalar(0.25);
    let (_, linear) = func::linearize(|args| Ok(vec![args[0].add(&weight)?]), &x)?;
    weight.assign(&[1.0])?;
    assert!(linear.apply(&x, false).is_err());
    assert!(linear.apply_transpose(&x, false).is_err());
    Ok(())
}

#[test]
fn vmap_of_grad_produces_differentiable_per_sample_parameter_gradients() -> Result<()> {
    let inputs = [
        leaf(&[2, 3], 0.)?,
        leaf(&[2], 0.2)?,
        leaf(&[5, 3], 0.1)?,
        leaf(&[5, 2], 0.05)?,
    ];
    let gs = func::vmap_many(
        |args| func::grad(single, args, &options(&[0, 1])),
        &inputs,
        &[None, None, Some(0), Some(0)],
        &[0, 0],
    )?;
    assert_eq!(gs[0].shape(), [5, 2, 3]);
    assert_eq!(gs[1].shape(), [5, 2]);
    check("persample", &gs, &inputs[..2])?;
    Ok(())
}

#[test]
fn differentiable_optimizer_update_meta_gradient_matches_torch_without_mutation() -> Result<()> {
    let w = leaf(&[2, 3], 0.)?;
    let b = leaf(&[2], 0.2)?;
    let train = [leaf(&[4, 3], 0.1)?.detach(), leaf(&[4, 2], 0.05)?.detach()];
    let query = [leaf(&[3, 3], 0.3)?.detach(), leaf(&[3, 2], -0.1)?.detach()];
    let before = [w.data(), b.data()];
    let versions = [w.version(), b.version()];
    let meta = |args: &[Tensor]| {
        let inputs = [
            args[0].clone(),
            args[1].clone(),
            train[0].clone(),
            train[1].clone(),
        ];
        let gs = func::grad(single, &inputs, &options(&[0, 1]))?;
        single(&[
            args[0].sub(&gs[0].scale(0.15)?)?,
            args[1].sub(&gs[1].scale(0.15)?)?,
            query[0].clone(),
            query[1].clone(),
        ])
    };
    let gs = func::grad(meta, &[w.clone(), b.clone()], &options(&[0, 1]))?;
    check("meta", &gs, &[w.clone(), b.clone()])?;
    assert_eq!([w.data(), b.data()], before);
    assert_eq!([w.version(), b.version()], versions);
    assert!(w.grad().is_none() && b.grad().is_none());
    Ok(())
}

#[test]
fn tuple_vmap_negative_axes_noncontiguous_and_nested_maps_match_torch() -> Result<()> {
    let a = leaf(&[3, 4, 2], 0.)?.transpose(0, 2)?;
    let b = leaf(&[2, 3], 0.2)?;
    let mapped = func::vmap_many(
        |xs| {
            Ok(vec![
                xs[0].mul(&xs[1])?.tanh()?,
                xs[0].add(&xs[1])?.square()?.sum()?,
            ])
        },
        &[a.clone(), b.clone()],
        &[Some(-2), None],
        &[1, -1],
    )?;
    assert_eq!(mapped[0].shape(), [2, 4, 3]);
    assert_eq!(mapped[1].shape(), [4]);
    check("mapped", &mapped, &[a, b])?;
    let x = leaf(&[2, 3, 4], 0.)?;
    let nested = func::vmap(
        |xs| func::vmap(|ys| ys[0].sin()?.sum(), xs, &[Some(0)], 0),
        std::slice::from_ref(&x),
        &[Some(0)],
        0,
    )?;
    check("nested", &[nested], &[x])?;
    Ok(())
}

#[test]
fn aliased_argument_positions_are_independent_partial_derivatives() -> Result<()> {
    let x = leaf(&[3], 0.2)?;
    let gs = func::grad(
        |xs| xs[0].square()?.mul(&xs[1])?.sum(),
        &[x.clone(), x.clone()],
        &options(&[0, 1]),
    )?;
    check("aliased", &gs, &[x])?;
    Ok(())
}

#[test]
fn frozen_inputs_constants_unused_aux_and_grad_mode_have_explicit_semantics() -> Result<()> {
    let frozen = Tensor::new(vec![1., 2., 3.], vec![3])?;
    let version = frozen.version();
    let gradient = xiyiml::no_grad(|| {
        func::grad(
            |xs| xs[0].powf(3.)?.sum(),
            std::slice::from_ref(&frozen),
            &GradOptions::default(),
        )
    })?;
    close(&gradient[0].data(), &[3., 12., 27.]);
    assert!(!gradient[0].requires_grad());
    assert!(!frozen.requires_grad());
    assert_eq!(frozen.version(), version);
    let gs = func::grad(
        |_| Ok(Tensor::scalar(4.)),
        std::slice::from_ref(&frozen),
        &options(&[0]),
    )?;
    close(&gs[0].data(), &[0.; 3]);
    let strict = GradOptions {
        unused: UnusedInput::Error,
        ..options(&[0])
    };
    assert!(
        func::grad(
            |_| Ok(Tensor::scalar(4.)),
            std::slice::from_ref(&frozen),
            &strict
        )
        .is_err()
    );
    let x = leaf(&[3], 0.1)?;
    x.set_grad(vec![4.; 3])?;
    let version = x.version();
    let called = std::rc::Rc::new(Cell::new(false));
    let hook = called.clone();
    let _handle = x.register_post_accumulate_grad_hook(move || hook.set(true));
    func::grad(
        |xs| xs[0].square()?.sum(),
        std::slice::from_ref(&x),
        &options(&[0]),
    )?;
    assert_eq!(x.grad().unwrap(), vec![4.; 3]);
    assert_eq!(x.version(), version);
    assert!(!called.get());
    let (_, pb) = func::vjp(
        |_| Ok(vec![Tensor::new(vec![3., 4.], vec![2])?]),
        std::slice::from_ref(&x),
    )?;
    close(&pb.apply(&[Tensor::ones(&[2])?], true)?[0].data(), &[0.; 3]);
    let j = func::jacrev(
        |_| Tensor::zeros(&[0]),
        std::slice::from_ref(&x),
        &options(&[0]),
    )?;
    assert_eq!(j[0].shape(), [0, 3]);
    let output = xiyiml::no_grad(|| {
        func::vmap(|xs| xs[0].square(), std::slice::from_ref(&x), &[Some(0)], 0)
    })?;
    assert!(!output.requires_grad());
    Ok(())
}

#[test]
fn invalid_pure_function_contracts_shapes_and_empty_batches_fail_clearly() -> Result<()> {
    let x = leaf(&[3], 0.)?;
    assert!(
        func::grad(
            |xs| Ok(xs[0].clone()),
            std::slice::from_ref(&x),
            &options(&[0])
        )
        .is_err()
    );
    for argnums in [vec![], vec![0, 0], vec![1]] {
        assert!(
            func::grad(
                |xs| xs[0].sum(),
                std::slice::from_ref(&x),
                &GradOptions {
                    argnums,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    assert!(
        func::grad(
            |xs| xs[0].sum(),
            &[Tensor::from_i64(vec![1], vec![1])?],
            &options(&[0])
        )
        .is_err()
    );
    let version = x.version();
    assert!(
        func::grad(
            |xs| {
                xs[0].assign(&[1., 2., 3.])?;
                xs[0].sum()
            },
            std::slice::from_ref(&x),
            &options(&[0])
        )
        .is_err()
    );
    assert_eq!(x.version(), version);
    let invoked = Cell::new(false);
    let empty = Tensor::zeros(&[0, 3])?;
    assert!(
        func::vmap(
            |xs| {
                invoked.set(true);
                xs[0].sum()
            },
            &[empty],
            &[Some(0)],
            0
        )
        .is_err()
    );
    assert!(!invoked.get());
    assert!(func::vmap(|xs| Ok(xs[0].clone()), std::slice::from_ref(&x), &[None], 0).is_err());
    assert!(
        func::vmap(
            |xs| Ok(xs[0].clone()),
            std::slice::from_ref(&x),
            &[Some(1)],
            0
        )
        .is_err()
    );
    assert!(
        func::vmap(
            |xs| Ok(xs[0].clone()),
            &[x.clone(), Tensor::zeros(&[2])?],
            &[Some(0), Some(0)],
            0
        )
        .is_err()
    );
    let count = Cell::new(0);
    assert!(
        func::vmap(
            |_| {
                let n = count.get();
                count.set(n + 1);
                Tensor::zeros(&[n])
            },
            std::slice::from_ref(&x),
            &[Some(0)],
            0
        )
        .is_err()
    );
    let reused = Tensor::zeros(&[])?;
    assert!(
        func::vmap(
            |xs| {
                reused.assign(&xs[0].data())?;
                Ok(reused.clone())
            },
            std::slice::from_ref(&x),
            &[Some(0)],
            0
        )
        .is_err()
    );
    let error = func::vmap(
        |_| Err(Error::InvalidArgument("expected probe".into())),
        std::slice::from_ref(&x),
        &[Some(0)],
        0,
    );
    assert!(matches!(error,Err(Error::InvalidArgument(message)) if message=="expected probe"));
    Ok(())
}

#[test]
fn reference_vmap_preserves_integer_bits_and_floating_dtype() -> Result<()> {
    let x = Tensor::from_i64(
        vec![i64::MAX, i64::MIN, 9_007_199_254_740_993, 0],
        vec![2, 2],
    )?;
    let result = func::vmap(
        |xs| Ok(xs[0].clone()),
        std::slice::from_ref(&x),
        &[Some(1)],
        1,
    )?;
    assert_eq!(result.data_i64()?, x.data_i64()?);
    let x = Tensor::new_with_dtype(vec![0.1, 0.3, 0.7, 0.9], vec![2, 2], DType::F32)?;
    let result = func::vmap(|xs| xs[0].sin(), std::slice::from_ref(&x), &[Some(0)], 0)?;
    assert_eq!(result.dtype(), DType::F32);
    assert_eq!(result.data(), x.sin()?.data());
    assert!(func::linear(&Tensor::zeros(&[2])?, &Tensor::zeros(&[3, 4])?, None).is_err());
    assert!(
        func::linear(
            &Tensor::zeros(&[4])?,
            &Tensor::zeros(&[3, 4])?,
            Some(&Tensor::zeros(&[1, 3])?)
        )
        .is_err()
    );
    Ok(())
}
