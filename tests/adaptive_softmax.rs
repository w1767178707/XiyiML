use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    nn::{AdaptiveLogSoftmaxConfig, AdaptiveLogSoftmaxWithLoss, Module},
    optim::{Adam, Optimizer},
    random::Rng,
};

fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/adaptive_softmax_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let (name, data) = line.split_once('|').unwrap();
            (
                name,
                data.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "at {i}: {a} vs {b}"
        );
    }
}
fn values(count: usize, shift: f64) -> Vec<f64> {
    (0..count)
        .map(|i| (((i * 37 + 3) * (i * 73 + 11)) % 883) as f64 * 0.001 - 0.45 + shift)
        .collect()
}
fn config(
    features: usize,
    classes: usize,
    cutoffs: &[usize],
    div: f64,
    bias: bool,
) -> AdaptiveLogSoftmaxConfig {
    AdaptiveLogSoftmaxConfig {
        in_features: features,
        n_classes: classes,
        cutoffs: cutoffs.to_vec(),
        div_value: div,
        head_bias: bias,
    }
}
fn initialized(cfg: AdaptiveLogSoftmaxConfig, dtype: DType) -> Result<AdaptiveLogSoftmaxWithLoss> {
    let model = AdaptiveLogSoftmaxWithLoss::with_config(cfg, &mut Rng::new(31))?;
    model.to_dtype(dtype)?;
    for (i, p) in model.parameters().iter().enumerate() {
        p.assign(&values(p.numel(), i as f64 * 0.03))?;
    }
    Ok(model)
}
fn x_input(rows: usize, features: usize, dtype: DType, noncontiguous: bool) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(values(rows * features, 0.08), vec![rows, features], dtype)?;
    let x = if noncontiguous {
        x.transpose(0, 1)?.copy().transpose(0, 1)?
    } else {
        x
    };
    x.set_requires_grad(true)?;
    Ok(x)
}
fn args(x: &Tensor, model: &AdaptiveLogSoftmaxWithLoss) -> Vec<Tensor> {
    std::iter::once(x.clone())
        .chain(model.parameters())
        .collect()
}

#[test]
fn native_forward_gradients_and_joint_hvp_match_for_every_tail() -> Result<()> {
    let f = fixture();
    for (dtype, suffix, tolerance) in [(DType::F64, "64", 3e-11), (DType::F32, "32", 2e-5)] {
        for bias in [false, true] {
            let name = format!("all{}{suffix}", usize::from(bias));
            let model = initialized(config(16, 13, &[3, 7], 2., bias), dtype)?;
            let x = x_input(6, 16, dtype, bias)?;
            let target = Tensor::from_i64(vec![12, 0, 3, 6, 2, 8], vec![6])?;
            let result = model.forward_with_target(&x, &target)?;
            close(
                &result.output.data(),
                &f[&format!("{name}.out")[..]],
                tolerance,
            );
            close(
                &result.loss.data(),
                &f[&format!("{name}.loss")[..]],
                tolerance,
            );
            let xs = args(&x, &model);
            let objective = result
                .loss
                .add(&result.output.square()?.mean()?.scale(0.17)?)?;
            let gs = objective.gradients(&xs, None, true)?;
            let mut dot = Tensor::new_with_dtype(vec![0.], vec![], dtype)?;
            for (i, g) in gs.iter().enumerate() {
                close(&g.data(), &f[&format!("{name}.g{i}")[..]], tolerance);
                let direction = Tensor::new_with_dtype(
                    (0..g.numel()).map(|j| j as f64 * 0.003 + 0.2).collect(),
                    g.shape(),
                    dtype,
                )?;
                dot = dot.add(&g.mul(&direction)?.sum()?)?;
            }
            let hs = dot.gradients(&xs, None, false)?;
            for (i, h) in hs.iter().enumerate() {
                close(&h.data(), &f[&format!("{name}.h{i}")[..]], tolerance * 2.);
            }
        }
    }
    Ok(())
}

#[test]
fn full_distribution_normalizes_and_gradients_match_native() -> Result<()> {
    let f = fixture();
    for (dtype, suffix, tolerance) in [(DType::F64, "64", 3e-11), (DType::F32, "32", 2e-5)] {
        for bias in [false, true] {
            let name = format!("all{}{suffix}", usize::from(bias));
            let model = initialized(config(16, 13, &[3, 7], 2., bias), dtype)?;
            let x = x_input(6, 16, dtype, true)?;
            let full = model.log_prob(&x)?;
            assert_eq!(full.shape(), [6, 13]);
            close(&full.data(), &f[&format!("{name}.full")[..]], tolerance);
            close(&full.exp()?.sum_axis(1, false)?.data(), &[1.; 6], tolerance);
            let gs = full
                .square()?
                .mean()?
                .gradients(&args(&x, &model), None, false)?;
            for (i, g) in gs.iter().enumerate() {
                close(&g.data(), &f[&format!("{name}.fullg{i}")[..]], tolerance);
            }
            close(&model.forward(&x)?.data(), &full.data(), 0.);
            let predictions = model.predict(&x)?;
            assert_eq!(predictions.dtype(), DType::I64);
            close(&predictions.data(), &f[&format!("{name}.predict")[..]], 0.);
        }
    }
    Ok(())
}

#[test]
fn scalar_target_and_empty_batch_follow_native_shapes_and_loss() -> Result<()> {
    let f = fixture();
    let model = initialized(config(16, 13, &[3, 7], 2., true), DType::F64)?;
    let x = x_input(6, 16, DType::F64, false)?;
    let one = model.forward_with_target(
        &x.narrow(0, 0, 1)?.reshape(&[16])?,
        &Tensor::from_i64(vec![12], vec![])?,
    )?;
    assert!(one.output.shape().is_empty());
    close(&one.output.data(), &f["all164.single"], 3e-11);
    close(&one.loss.data(), &f["all164.singleloss"], 3e-11);
    let empty = Tensor::new(vec![], vec![0, 16])?;
    empty.set_requires_grad(true)?;
    let result = model.forward_with_target(&empty, &Tensor::from_i64(vec![], vec![0])?)?;
    assert_eq!(result.output.shape(), [0]);
    assert!(result.loss.item()?.is_nan());
    assert_eq!(model.log_prob(&empty)?.shape(), [0, 13]);
    assert_eq!(model.predict(&empty)?.shape(), [0]);
    let gs = result
        .loss
        .gradients_optional(&args(&empty, &model), None, false)?;
    assert_eq!(gs[0].as_ref().unwrap().numel(), 0);
    assert!(gs[1].as_ref().unwrap().data().iter().all(|&g| g == 0.));
    assert!(gs.iter().skip(3).all(Option::is_none));
    Ok(())
}

#[test]
fn unused_tails_are_absent_from_training_graph_and_never_evaluated() -> Result<()> {
    let model = initialized(config(16, 13, &[3, 7], 2., false), DType::F64)?;
    let x = x_input(2, 16, DType::F64, false)?;
    let target = Tensor::from_i64(vec![0, 2], vec![2])?;
    for i in 0..2 {
        let (a, b) = model.tail_parameters(i).unwrap();
        a.assign(&vec![f64::NAN; a.numel()])?;
        b.assign(&vec![f64::NAN; b.numel()])?;
    }
    let result = model.forward_with_target(&x, &target)?;
    assert!(result.loss.item()?.is_finite());
    let gs = result
        .loss
        .gradients_optional(&args(&x, &model), None, true)?;
    assert!(gs[0].is_some() && gs[1].is_some());
    assert!(gs.iter().skip(2).all(Option::is_none));
    let model = initialized(config(16, 13, &[3, 7], 2., false), DType::F64)?;
    let second = model.tail_parameters(1).unwrap();
    second.0.assign(&vec![f64::NAN; second.0.numel()])?;
    let result = model.forward_with_target(&x, &Tensor::from_i64(vec![3, 6], vec![2])?)?;
    assert!(result.loss.item()?.is_finite());
    let gs = result
        .loss
        .gradients_optional(&args(&x, &model), None, false)?;
    assert!(gs[2].is_some() && gs[3].is_some());
    assert!(gs[4].is_none() && gs[5].is_none());
    Ok(())
}

#[test]
fn predict_shortlist_cluster_and_mixed_fast_paths_match_native() -> Result<()> {
    let f = fixture();
    let model = initialized(config(2, 6, &[2, 4], 1., false), DType::F64)?;
    model
        .head
        .weight
        .assign(&[2., 0., -2., 0., 0., 3., 0., -3.])?;
    for i in 0..2 {
        model
            .tail_parameters(i)
            .unwrap()
            .0
            .assign(&[1., 0., 0., 1.])?;
    }
    model
        .tail_parameters(0)
        .unwrap()
        .1
        .assign(&[2., 0., -2., 0.])?;
    model
        .tail_parameters(1)
        .unwrap()
        .1
        .assign(&[0., 2., 0., -2.])?;
    let x = Tensor::new(
        vec![3., 0., -3., 0., 0., 3., 0., -3., 0., 0., 1., 3.],
        vec![6, 2],
    )?;
    close(&model.log_prob(&x)?.data(), &f["routing.full"], 3e-12);
    for (name, input) in [
        ("short", x.narrow(0, 0, 2)?),
        ("tail", x.narrow(0, 2, 2)?),
        ("mixed", x.clone()),
    ] {
        close(
            &model.predict(&input)?.data(),
            &f[&format!("routing.{name}")[..]],
            0.,
        );
        assert_eq!(
            model.predict(&input)?.data_i64()?,
            model
                .log_prob(&input)?
                .argmax(1)?
                .into_iter()
                .map(|i| i as i64)
                .collect::<Vec<_>>()
        );
    }
    for p in model.parameters().iter().skip(1) {
        p.assign(&vec![f64::NAN; p.numel()])?;
    }
    close(
        &model.predict(&x.narrow(0, 0, 2)?)?.data(),
        &f["routing.short"],
        0.,
    );
    Ok(())
}

#[test]
fn zero_width_tails_and_float_floor_geometry_match_native() -> Result<()> {
    let f = fixture();
    let model = initialized(config(3, 9, &[2, 5], 4., false), DType::F64)?;
    assert_eq!(model.tail_parameters(0).unwrap().0.shape(), [0, 3]);
    assert_eq!(model.tail_parameters(1).unwrap().1.shape(), [4, 0]);
    let x = x_input(4, 3, DType::F64, false)?;
    let out = model.forward_with_target(&x, &Tensor::from_i64(vec![0, 2, 5, 8], vec![4])?)?;
    close(&out.output.data(), &f["zero.out"], 3e-12);
    close(&out.loss.data(), &f["zero.loss"], 3e-12);
    close(&model.log_prob(&x)?.data(), &f["zero.full"], 3e-12);
    for (i, g) in out
        .loss
        .gradients(&args(&x, &model), None, false)?
        .iter()
        .enumerate()
    {
        close(&g.data(), &f[&format!("zero.g{i}")[..]], 3e-12);
    }
    let fractional = initialized(config(2, 6, &[2, 4], 0.1, false), DType::F64)?;
    assert_eq!(fractional.tail_parameters(0).unwrap().0.shape(), [19, 2]);
    Ok(())
}

#[test]
fn autocast_uses_explicit_f32_fallback_and_retains_gradients() -> Result<()> {
    use xiyiml::amp::{self, AutocastConfig};
    let model = initialized(config(16, 13, &[3, 7], 2., true), DType::F32)?;
    let x = x_input(6, 16, DType::F32, false)?;
    let target = Tensor::from_i64(vec![12, 0, 3, 6, 2, 8], vec![6])?;
    let ordinary = model.forward_with_target(&x, &target)?;
    let ordinary_gradients = ordinary.loss.gradients(&args(&x, &model), None, false)?;
    let (result, full, predictions) = amp::autocast(AutocastConfig::default(), || {
        Ok((
            model.forward_with_target(&x, &target)?,
            model.log_prob(&x)?,
            model.predict(&x)?,
        ))
    })?;
    assert_eq!(result.output.dtype(), DType::F32);
    assert_eq!(result.loss.dtype(), DType::F32);
    assert_eq!(full.dtype(), DType::F32);
    close(&result.output.data(), &ordinary.output.data(), 0.);
    close(&full.data(), &model.log_prob(&x)?.data(), 0.);
    assert_eq!(predictions.data_i64()?, model.predict(&x)?.data_i64()?);
    for (a, b) in result
        .loss
        .gradients(&args(&x, &model), None, false)?
        .iter()
        .zip(ordinary_gradients)
    {
        close(&a.data(), &b.data(), 0.);
    }
    assert!(!amp::is_autocast_enabled());
    Ok(())
}

#[test]
fn zero_width_f32_parameters_migrate_update_and_resume_with_adam() -> Result<()> {
    let cfg = config(3, 9, &[2, 5], 4., false);
    let model = initialized(cfg.clone(), DType::F32)?;
    let mut optimizer = Adam::new(model.parameters(), 0.02)?;
    let x = x_input(4, 3, DType::F32, false)?.detach();
    let target = Tensor::from_i64(vec![0, 2, 5, 8], vec![4])?;
    model.forward_with_target(&x, &target)?.loss.backward()?;
    optimizer.step()?;
    let path =
        std::env::temp_dir().join(format!("xiyiml-adaptive-zero-{}.nfg", std::process::id()));
    checkpoint::save_training_checkpoint(&path, &model, &optimizer)?;
    let restored = initialized(cfg, DType::F32)?;
    let mut other = Adam::new(restored.parameters(), 0.02)?;
    checkpoint::load_training_checkpoint(&path, &restored, &mut other)?;
    for (m, o) in [(&model, &mut optimizer), (&restored, &mut other)] {
        o.zero_grad();
        m.forward_with_target(&x, &target)?.loss.backward()?;
        o.step()?;
    }
    for (a, b) in model.parameters().iter().zip(restored.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(optimizer.state_dict(), other.state_dict());
    std::fs::remove_file(path).map_err(|e| xiyiml::Error::InvalidArgument(e.to_string()))?;
    Ok(())
}

#[test]
fn configuration_targets_dtype_and_shape_errors_are_explicit() -> Result<()> {
    for cfg in [
        config(0, 6, &[2, 4], 2., false),
        config(4, 1, &[1], 2., false),
        config(4, 6, &[], 2., false),
        config(4, 6, &[0, 4], 2., false),
        config(4, 6, &[4, 2], 2., false),
        config(4, 6, &[2, 2], 2., false),
        config(4, 6, &[2, 6], 2., false),
        config(4, 6, &[2, 4], 0., false),
        config(4, 6, &[2, 4], f64::NAN, false),
        config(4, 6, &[2, 4], 1e-300, false),
    ] {
        assert!(AdaptiveLogSoftmaxWithLoss::with_config(cfg, &mut Rng::new(1)).is_err());
    }
    let model = initialized(config(4, 6, &[2, 4], 2., false), DType::F64)?;
    let x = x_input(2, 4, DType::F64, false)?;
    for target in [
        Tensor::from_i64(vec![-1, 0], vec![2])?,
        Tensor::from_i64(vec![0, 6], vec![2])?,
        Tensor::from_i64(vec![0, 1], vec![2, 1])?,
        Tensor::new(vec![0., 1.], vec![2])?,
        Tensor::from_i64(vec![0], vec![])?,
        Tensor::from_i64(vec![0], vec![1])?,
    ] {
        assert!(model.forward_with_target(&x, &target).is_err());
    }
    assert!(model.log_prob(&x.to_dtype(DType::F32)?).is_err());
    assert!(model.log_prob(&x.to_dtype(DType::F16)?).is_err());
    assert!(model.log_prob(&x.reshape(&[4, 2])?).is_err());
    assert!(model.log_prob(&x.narrow(0, 0, 1)?.reshape(&[4])?).is_err());
    assert!(model.predict(&x.reshape(&[1, 2, 4])?).is_err());
    Ok(())
}

#[test]
fn named_registration_optimizer_and_checkpoint_resume_next_update_exactly() -> Result<()> {
    let cfg = config(16, 13, &[3, 7], 2., true);
    let mut model = initialized(cfg.clone(), DType::F64)?;
    assert_eq!(
        model
            .named_parameters()
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>(),
        [
            "head.weight",
            "head.bias",
            "tail.0.0.weight",
            "tail.0.1.weight",
            "tail.1.0.weight",
            "tail.1.1.weight"
        ]
    );
    model.eval();
    assert!(!model.is_training());
    model.train();
    assert!(model.is_training());
    let mut optimizer = Adam::new(model.parameters(), 0.03)?;
    let x = x_input(6, 16, DType::F64, false)?.detach();
    let target = Tensor::from_i64(vec![12, 0, 3, 6, 2, 8], vec![6])?;
    let initial = model.forward_with_target(&x, &target)?.loss.item()?;
    for _ in 0..20 {
        optimizer.zero_grad();
        model.forward_with_target(&x, &target)?.loss.backward()?;
        optimizer.step()?;
    }
    assert!(model.forward_with_target(&x, &target)?.loss.item()? < initial * 0.8);
    let path = std::env::temp_dir().join(format!(
        "xiyiml-adaptive-softmax-{}.nfg",
        std::process::id()
    ));
    checkpoint::save_training_checkpoint(&path, &model, &optimizer)?;
    let restored = AdaptiveLogSoftmaxWithLoss::with_config(cfg, &mut Rng::new(99))?;
    let mut restored_optimizer = Adam::new(restored.parameters(), 0.03)?;
    checkpoint::load_training_checkpoint(&path, &restored, &mut restored_optimizer)?;
    for (m, o) in [
        (&model, &mut optimizer),
        (&restored, &mut restored_optimizer),
    ] {
        o.zero_grad();
        m.forward_with_target(&x, &target)?.loss.backward()?;
        o.step()?;
    }
    for (a, b) in model.parameters().iter().zip(restored.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(optimizer.state_dict(), restored_optimizer.state_dict());
    std::fs::remove_file(path).map_err(|e| xiyiml::Error::InvalidArgument(e.to_string()))?;
    Ok(())
}
