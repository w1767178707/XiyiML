use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    func::{functional_call, functional_call_with_rng, seeded_rng_states},
    nn::{
        AlphaDropout, BatchNorm1d, ChannelDropout, Dropout, FeatureAlphaDropout, Module, RRelu,
        Sequential, functional as f,
    },
    random::Rng,
};

#[test]
fn vmap_rng_policies_replay_gradients_and_commit_only_after_stack() -> Result<()> {
    use xiyiml::func::{VmapRandomness, vmap_with_rng};
    let x = Tensor::ones(&[3, 8])?;
    x.set_requires_grad(true)?;
    let args = std::slice::from_ref(&x);
    let drop = |xs: &[Tensor], r: &mut Rng| f::dropout(&xs[0], 0.5, true, r);
    let mut rng = Rng::new(3);
    let first = rng.snapshot();
    let mut reference_rng = rng.clone();
    let row = x.select(0, 0)?;
    let expected = f::dropout(&row, 0.5, true, &mut reference_rng)?;
    let y = vmap_with_rng(drop, args, &[Some(0)], 0, &mut rng, VmapRandomness::Same)?;
    assert_eq!(rng.snapshot(), reference_rng.snapshot());
    assert_eq!(y.data(), expected.data().repeat(3));
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), y.data());
    rng.restore(&first)?;
    reference_rng.restore(&first)?;
    let reference = f::dropout(&x, 0.5, true, &mut reference_rng)?;
    let y = vmap_with_rng(
        drop,
        args,
        &[Some(0)],
        1,
        &mut rng,
        VmapRandomness::Different,
    )?;
    assert_eq!(rng.snapshot(), reference_rng.snapshot());
    assert_eq!(y.data(), reference.transpose(0, 1)?.data());
    let before = rng.snapshot();
    assert!(vmap_with_rng(drop, args, &[Some(0)], 0, &mut rng, VmapRandomness::Error).is_err());
    assert_eq!(rng.snapshot(), before);
    let z = vmap_with_rng(
        |xs, _| Ok(xs[0].clone()),
        args,
        &[Some(0)],
        0,
        &mut rng,
        VmapRandomness::Error,
    )?;
    assert_eq!(z.data(), x.data());
    assert!(
        vmap_with_rng(
            drop,
            args,
            &[Some(0)],
            42,
            &mut rng,
            VmapRandomness::Different
        )
        .is_err()
    );
    assert_eq!(rng.snapshot(), before);
    let signs = Tensor::new(vec![1., -1.], [2, 1])?;
    assert!(
        vmap_with_rng(
            |xs, r| f::rrelu(&xs[0], 0.1, 0.3, true, r),
            &[signs],
            &[Some(0)],
            0,
            &mut rng,
            VmapRandomness::Same
        )
        .is_err()
    );
    assert_eq!(rng.snapshot(), before);
    Ok(())
}

#[test]
fn functionals_match_native_pytorch_outputs_gradients_and_hvps_with_the_same_mask() -> Result<()> {
    let fixture: BTreeMap<_, _> = include_str!("fixtures/stochastic_functional_cpu.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut parts = line.split('|');
            let key = parts.next().unwrap();
            let seed = parts.next().unwrap().parse::<u64>().unwrap();
            let values = parts
                .next()
                .unwrap()
                .split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect::<Vec<_>>();
            (key, (seed, values))
        })
        .collect();
    for (dtype, suffix, tol) in [(DType::F32, "f32", 2e-6), (DType::F64, "f64", 2e-12)] {
        for (name, shape) in [
            ("dropout", &[2, 4][..]),
            ("dropout1d", &[4, 2]),
            ("dropout2d", &[2, 2, 2]),
            ("dropout3d", &[4, 1, 1, 2]),
            ("alpha_dropout", &[2, 4]),
            ("feature_alpha_dropout", &[2, 2, 2]),
            ("rrelu", &[2, 4]),
        ] {
            let x = Tensor::new_with_dtype(
                vec![-0.2, 1.2, -1.1, 0., 0.55, -0.6, 2.75, -3.25],
                shape.to_vec(),
                dtype,
            )?;
            x.set_requires_grad(true)?;
            let mut rng = Rng::new(fixture[format!("{name}.{suffix}.output").as_str()].0);
            let y = match name {
                "dropout" => f::dropout(&x, 0.5, true, &mut rng)?,
                "dropout1d" => f::dropout1d(&x, 0.5, true, &mut rng)?,
                "dropout2d" => f::dropout2d(&x, 0.5, true, &mut rng)?,
                "dropout3d" => f::dropout3d(&x, 0.5, true, &mut rng)?,
                "alpha_dropout" => f::alpha_dropout(&x, 0.5, true, &mut rng)?,
                "feature_alpha_dropout" => f::feature_alpha_dropout(&x, 0.5, true, &mut rng)?,
                _ => f::rrelu(&x, 0.2, 0.2, true, &mut rng)?,
            };
            let seed = fixture[format!("{name}.{suffix}.output").as_str()].0;
            let layer = match name {
                "dropout1d" => Some(xiyiml::nn::Dropout1d::new(0.5, seed)?.forward(&x)?),
                "dropout2d" => Some(xiyiml::nn::Dropout2d::new(0.5, seed)?.forward(&x)?),
                "dropout3d" => Some(xiyiml::nn::Dropout3d::new(0.5, seed)?.forward(&x)?),
                _ => None,
            };
            if let Some(layer) = layer {
                assert_eq!(layer.data(), y.data());
                assert_eq!(
                    layer
                        .sum()?
                        .gradients(std::slice::from_ref(&x), None, false)?[0]
                        .data(),
                    y.sum()?.gradients(std::slice::from_ref(&x), None, false)?[0].data()
                );
            }
            let grad = y
                .square()?
                .sum()?
                .gradients(std::slice::from_ref(&x), None, true)?
                .remove(0);
            let hvp = grad
                .sum()?
                .gradients(std::slice::from_ref(&x), None, false)?
                .remove(0);
            for (label, t) in [("output", y), ("grad", grad), ("hvp", hvp)] {
                let key = format!("{name}.{suffix}.{label}");
                let r = &fixture[key.as_str()].1;
                assert_eq!(t.data().len(), r.len());
                for (a, b) in t.data().iter().zip(r) {
                    assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{key}: {a} vs {b}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn private_streams_replay_with_buffers_replacements_and_nested_modules() -> Result<()> {
    let nested = Sequential::new()
        .add_named("drop", Dropout::new(0.25, 41)?)?
        .add_named("channel", ChannelDropout::new(0.25, 43)?)?
        .add_named("alpha", AlphaDropout::new(0.2, 47)?)?
        .add_named("feature", FeatureAlphaDropout::new(0.3, 53)?)?
        .add_named("rrelu", RRelu::new(0.1, 0.35, 59)?)?;
    let model = Sequential::new()
        .add_named("norm", BatchNorm1d::new(2, 1e-5, 0.1)?)?
        .add_named("random", nested)?;
    let states = model.rng_states();
    assert_eq!(states.len(), 5);
    let x = Tensor::parameter((0..32).map(|i| i as f64 / 13. - 1.2).collect(), [4, 2, 4])?;
    let replacement = Tensor::parameter(vec![1.0, 1.0], [2])?;
    let weights = BTreeMap::from([("norm.weight".into(), replacement.scale(1.)?)]);
    let run = |s: &[_]| functional_call_with_rng(&model, &weights, &x, false, s);
    let first = run(&states)?;
    let replay = run(&states)?;
    assert_eq!(first.output.data(), replay.output.data());
    assert_eq!(first.rng_states, replay.rng_states);
    assert_eq!(model.rng_states(), states);
    assert_ne!(first.rng_states, states);
    assert_eq!(
        first.buffers["norm.num_batches_tracked"].data_i64()?,
        vec![1]
    );
    assert_eq!(
        model.state_dict()["norm.num_batches_tracked"].data_i64()?,
        vec![0]
    );
    let mut next_weights = first.buffers.clone();
    next_weights.extend(weights.clone());
    let second = functional_call_with_rng(&model, &next_weights, &x, false, &first.rng_states)?;
    assert_ne!(first.output.data(), second.output.data());
    assert_eq!(
        second.buffers["norm.num_batches_tracked"].data_i64()?,
        vec![2]
    );
    assert_eq!(
        first.buffers["norm.num_batches_tracked"].data_i64()?,
        vec![1]
    );
    first.output.square()?.sum()?.backward()?;
    assert!(replacement.grad().unwrap().iter().any(|g| g.abs() > 1e-9));
    assert!(model.parameters()[0].grad().is_none());
    assert_eq!(model.forward(&x)?.data(), first.output.data());
    assert_eq!(model.rng_states(), first.rng_states);
    assert_eq!(model.forward(&x)?.data(), second.output.data());
    assert_eq!(model.rng_states(), second.rng_states);
    Ok(())
}

#[test]
fn rng_validation_and_late_forward_errors_leave_model_and_callers_unchanged() -> Result<()> {
    let model = Sequential::new()
        .add_named("sample", Dropout::new(0.3, 10)?)?
        .add_named("channel", ChannelDropout::new(0.5, 11)?)?;
    let x = Tensor::ones(&[8, 4])?;
    let original = model.rng_states();
    let external = seeded_rng_states(&model, 42)?;
    assert_eq!(external, seeded_rng_states(&model, 42)?);
    assert_ne!(external, seeded_rng_states(&model, 43)?);
    assert_ne!(external[0].1, external[1].1);
    for mut bad in [
        vec![],
        vec![external[0].clone(), external[0].clone()],
        external.clone(),
    ] {
        if bad == external {
            bad[0].1.spare = Some(f64::NAN);
        }
        // A valid input shape ensures these fail at state validation.
        assert!(
            functional_call_with_rng(
                &model,
                &BTreeMap::new(),
                &Tensor::ones(&[2, 3, 2])?,
                true,
                &bad
            )
            .is_err()
        );
    }
    let saved = external.clone();
    assert!(functional_call_with_rng(&model, &BTreeMap::new(), &x, true, &external).is_err());
    assert_eq!(saved, external);
    assert_eq!(model.rng_states(), original);
    Ok(())
}

#[test]
fn eval_probability_boundaries_and_empty_inputs_consume_no_draws() -> Result<()> {
    let mut model = Sequential::new()
        .add(Dropout::new(1., 1)?)
        .add(RRelu::new(0.1, 0.3, 2)?);
    model.eval();
    let s = model.rng_states();
    let x = Tensor::new(vec![-2., 3.], [1, 2])?;
    let run = functional_call_with_rng(&model, &BTreeMap::new(), &x, true, &s)?;
    assert_eq!(run.output.data(), [-0.4, 3.0]);
    assert_eq!(run.rng_states, s);
    assert_eq!(
        functional_call(&model, &BTreeMap::new(), &x, true)?.data(),
        run.output.data()
    );
    let mut rng = Rng::new(81);
    rng.normal();
    let before = rng.state_dict();
    assert!(f::dropout2d(&x, 0.5, true, &mut rng).is_err());
    assert!(f::dropout(&x, f64::NAN, false, &mut rng).is_err());
    assert_eq!(f::dropout(&x, 1., true, &mut rng)?.data(), [0., 0.]);
    assert_eq!(f::alpha_dropout(&x, 0., true, &mut rng)?.id(), x.id());
    let empty = Tensor::zeros(&[4, 3, 0, 2])?;
    assert_eq!(
        f::dropout3d(&empty, 0.3, true, &mut rng)?.shape(),
        empty.shape()
    );
    assert_eq!(rng.state_dict(), before);
    Ok(())
}
