use std::{
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind},
};
use xiyiml::{
    DType, Error, Result, Tensor,
    amp::*,
    checkpoint, loss,
    nn::{BatchNorm1d, Conv2d, Conv2dConfig, ConvNd, ConvNdConfig, LayerNorm, Linear, Module},
    optim::{Adam, Optimizer, Sgd, SgdConfig},
    random::Rng,
};
fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/amp_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (n, v) = l.split_once('|').unwrap();
            (
                n,
                v.split(',')
                    .filter(|v| !v.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{i}: {a} != {b}");
    }
}
fn tensor(v: &[f64], s: &[usize]) -> Result<Tensor> {
    Tensor::new_with_dtype(v.to_vec(), s.to_vec(), DType::F32)
}
fn param(v: &[f64], s: &[usize]) -> Result<Tensor> {
    let t = tensor(v, s)?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn config(dtype: DType) -> AutocastConfig {
    AutocastConfig {
        enabled: true,
        dtype,
    }
}
fn scaler() -> Result<GradScaler> {
    GradScaler::new(GradScalerConfig {
        init_scale: 8.,
        growth_interval: 2,
        ..Default::default()
    })
}

#[test]
fn cpu_autocast_matmul_loss_linear_and_gradient_match_native() -> Result<()> {
    let f = fixture();
    for (name, dtype) in [("bf16", DType::BF16), ("f16", DType::F16)] {
        let a = param(&[-0.3, 0.2, 0.7, 0.5, -0.6, 0.1], &[2, 3])?;
        let b = param(&[0.4, -0.2, 0.8, 0.1, -0.5, 0.6], &[3, 2])?;
        let y = tensor(&[0.2, -0.4, 0.1, 0.3], &[2, 2])?;
        let linear = Linear::new(3, 2, true, &mut Rng::new(1))?;
        linear.to_dtype(DType::F32)?;
        linear.weight.assign_tensor(&b.transpose(0, 1)?)?;
        linear.bias.as_ref().unwrap().assign(&[0.15, -0.12])?;
        let (out, l, affine) = autocast(config(dtype), || {
            let out = a.matmul(&b)?;
            let l = loss::mse(&out, &y)?;
            Ok((out, l, linear.forward(&a)?))
        })?;
        assert_eq!(out.dtype(), dtype);
        assert_eq!(affine.dtype(), dtype);
        assert_eq!(l.dtype(), DType::F32);
        close(&out.data(), &f[&format!("{name}.matmul")[..]], 0.);
        close(&l.data(), &f[&format!("{name}.mse")[..]], 2e-7);
        // This reference Linear composes matmul+add, while native fuses bias.
        close(
            &affine.data(),
            &f[&format!("{name}.linear")[..]],
            if dtype == DType::BF16 { 0.004 } else { 0.0006 },
        );
        let gs = l.gradients(&[a.clone(), b.clone()], None, false)?;
        for (i, g) in gs.iter().enumerate() {
            assert_eq!(g.dtype(), DType::F32);
            close(&g.data(), &f[&format!("{name}.g{i}")[..]], 0.003);
        }
        assert!(a.grad().is_none() && b.grad().is_none());
        assert_eq!(linear.weight.dtype(), DType::F32);
    }
    Ok(())
}

#[test]
fn scoped_state_errors_panics_threads_f64_and_explicit_dtype_are_preserved() -> Result<()> {
    assert!(!is_autocast_enabled());
    assert!(autocast(config(DType::F32), || Ok(())).is_err());
    autocast(config(DType::F16), || {
        assert!(is_autocast_enabled());
        assert_eq!(autocast_dtype(), DType::F16);
        let e: Result<()> = autocast(
            AutocastConfig {
                enabled: false,
                dtype: DType::BF16,
            },
            || Err(Error::InvalidArgument("expected".into())),
        );
        assert!(e.is_err());
        assert!(is_autocast_enabled());
        assert_eq!(autocast_dtype(), DType::F16);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = autocast_value(config(DType::BF16), || panic!("expected"));
            }))
            .is_err()
        );
        assert_eq!(autocast_dtype(), DType::F16);
        std::thread::spawn(|| assert!(!is_autocast_enabled()))
            .join()
            .unwrap();
        let f64 = Tensor::ones(&[2, 2])?;
        assert_eq!(f64.matmul(&f64)?.dtype(), DType::F64);
        let h = tensor(&[1., 2., 3., 4.], &[2, 2])?.to_dtype(DType::BF16)?;
        assert_eq!(h.sum()?.dtype(), DType::BF16);
        assert_eq!(h.mean()?.dtype(), DType::BF16);
        assert_eq!(h.softmax(1)?.dtype(), DType::BF16);
        assert_eq!(h.to_dtype(DType::F64)?.dtype(), DType::F64);
        Ok(())
    })?;
    assert!(!is_autocast_enabled());
    Ok(())
}

#[test]
fn convolutions_norm_buffers_and_cross_entropy_use_cpu_policies() -> Result<()> {
    let f = fixture();
    for (name, dtype) in [("bf16", DType::BF16), ("f16", DType::F16)] {
        let x = tensor(
            &(0..18).map(|i| i as f64 / 16. - 0.5).collect::<Vec<_>>(),
            &[1, 2, 3, 3],
        )?;
        let c = Conv2d::new(
            Conv2dConfig {
                in_channels: 2,
                out_channels: 2,
                kernel_size: [2, 2],
                ..Default::default()
            },
            &mut Rng::new(1),
        )?;
        c.to_dtype(DType::F32)?;
        c.weight
            .assign(&(0..16).map(|i| i as f64 / 32. - 0.2).collect::<Vec<_>>())?;
        c.bias.as_ref().unwrap().assign(&[0.12, -0.08])?;
        let nd = ConvNd::new(ConvNdConfig::new(2, 2, vec![2, 2]), &mut Rng::new(2))?;
        nd.to_dtype(DType::F32)?;
        nd.weight.assign_tensor(&c.weight)?;
        nd.bias
            .as_ref()
            .unwrap()
            .assign_tensor(c.bias.as_ref().unwrap())?;
        let out = autocast(config(dtype), || c.forward(&x))?;
        let outnd = autocast(config(dtype), || nd.forward(&x))?;
        assert_eq!(out.dtype(), dtype);
        close(&out.data(), &f[&format!("{name}.conv")[..]], 0.001);
        assert_eq!(out.data(), outnd.data());
        let h = tensor(&[-0.3, 0.2, 0.7, 0.5, -0.6, 0.1], &[2, 3])?.to_dtype(dtype)?;
        let norm = LayerNorm::new(3, 1e-5)?;
        norm.to_dtype(DType::F32)?;
        let bn = BatchNorm1d::new(3, 1e-5, 0.1)?;
        bn.to_dtype(DType::F32)?;
        let (normalized, ce, bnormalized) = autocast(config(dtype), || {
            Ok((
                norm.forward(&h)?,
                loss::cross_entropy(&h, &[2, 1])?,
                bn.forward(&h)?,
            ))
        })?;
        assert_eq!(normalized.dtype(), dtype);
        assert_eq!(bnormalized.dtype(), dtype);
        assert_eq!(ce.dtype(), DType::F32);
        close(&normalized.data(), &f[&format!("{name}.norm")[..]], 0.002);
        close(&ce.data(), &f[&format!("{name}.ce")[..]], 2e-7);
        assert_eq!(bn.num_batches_tracked.data_i64()?, [1]);
        assert_eq!(bn.running_mean.dtype(), DType::F32);
        let no_affine = BatchNorm1d::new(3, 1e-5, 0.1)?.affine(false);
        no_affine.to_dtype(DType::F32)?;
        assert_eq!(
            autocast(config(dtype), || no_affine.forward(&h))?.dtype(),
            dtype
        );
        let probabilities = h.sigmoid()?;
        assert_eq!(
            autocast(config(dtype), || loss::binary_cross_entropy(
                &probabilities,
                &Tensor::full(&[2, 3], 0.5, dtype)?,
                None,
                loss::Reduction::Mean
            ))?
            .dtype(),
            DType::F32
        );
    }
    Ok(())
}

#[test]
fn scaler_range_binding_and_optimizer_failures_preserve_recoverable_state() -> Result<()> {
    let f = fixture();
    let p = param(&[1.], &[1])?;
    let half = Tensor::full(&[1], 1., DType::F16)?;
    half.set_requires_grad(true)?;
    p.set_grad(vec![8.])?;
    half.set_grad(vec![8.])?;
    let mut mixed = Sgd::new(vec![p.clone(), half], 0.1)?;
    let mut s = scaler()?;
    assert!(s.unscale(&mut mixed, OptimizerKey::new()).is_err());
    assert_eq!(p.grad(), Some(vec![8.]));
    assert!(s.state_dict().is_ok());
    let mut o = Sgd::new(vec![p.clone()], 0.1)?;
    let key = OptimizerKey::new();
    p.assign(&[f64::NAN])?;
    s.unscale(&mut o, key)?;
    let state = o.state_dict();
    assert!(s.step(&mut o, key).is_err());
    assert_eq!(o.state_dict(), state);
    p.assign(&[1.])?;
    assert_eq!(s.step(&mut o, key)?, StepOutcome::Applied);
    s.update()?;
    let before = s.state_dict()?;
    assert!(s.update_with_scale(Some(f64::INFINITY)).is_err());
    assert_eq!(before, s.state_dict()?);
    s.update_with_scale(Some(f64::from(f32::MAX)))?;
    p.set_grad(vec![0.])?;
    s.step(&mut o, key)?;
    s.update()?;
    p.set_grad(vec![0.])?;
    s.step(&mut o, key)?;
    s.update()?;
    assert_eq!(s.get_scale(), f64::from(f32::MAX));
    s.update_with_scale(Some(f64::from(f32::from_bits(1))))?;
    p.set_grad(vec![f64::INFINITY])?;
    s.step(&mut o, key)?;
    assert!(s.update().is_err());
    s.update_with_scale(Some(1.))?;
    assert_eq!(s.get_scale(), 1.);
    for (name, init, growth, backoff, overflow) in [
        ("growth_double_factor", 3., 1.1, 0.5, false),
        ("backoff_double_factor", 1e30, 2., 1e-50, true),
        ("growth_huge_double_factor", 1e-40, 1e40, 0.5, false),
    ] {
        let mut s = GradScaler::new(GradScalerConfig {
            init_scale: init,
            growth_factor: growth,
            backoff_factor: backoff,
            growth_interval: 1,
            ..Default::default()
        })?;
        p.set_grad(vec![if overflow { f64::INFINITY } else { 0. }])?;
        s.step(&mut o, key)?;
        s.update()?;
        close(&[s.get_scale()], &f[name], 0.);
    }
    for dtype in [DType::F16, DType::BF16] {
        let p = Tensor::full(&[], 1., dtype)?;
        p.set_requires_grad(true)?;
        let s = GradScaler::default();
        let scaled = s.scale(&p)?;
        assert_eq!(scaled.dtype(), DType::F32);
        assert_eq!(scaled.item()?, 65536.);
        scaled.backward()?;
        // The F32 scale is cast back to the source dtype by ToCopyBackward;
        // 65536 overflows F16, while it is exactly representable in BF16.
        assert_eq!(
            p.grad(),
            Some(vec![if dtype == DType::F16 {
                f64::INFINITY
            } else {
                65536.
            }])
        );
        let shaped = Tensor::full(&[1], 1., dtype)?;
        assert_eq!(s.scale(&shaped)?.dtype(), dtype);
    }
    Ok(())
}

#[test]
fn dynamic_scale_skips_and_momentum_trajectory_match_native_cpu() -> Result<()> {
    let f = fixture();
    let p = param(&[0.5, -0.2], &[2])?;
    let q = param(&[0.8], &[1])?;
    let mut opt = Sgd::with_config(
        vec![p.clone(), q.clone()],
        SgdConfig {
            learning_rate: 0.1,
            momentum: 0.9,
            ..Default::default()
        },
    )?;
    let mut s = scaler()?;
    let key = OptimizerKey::new();
    for i in 0..8 {
        opt.zero_grad();
        let mut g = vec![0.25 + i as f64 * 0.03, -0.4 + i as f64 * 0.02];
        for v in &mut g {
            *v = f64::from((*v as f32) * (s.get_scale() as f32));
        }
        if [2, 6].contains(&i) {
            g[0] = f64::INFINITY;
        }
        p.set_grad(g)?;
        if i % 2 == 1 {
            s.unscale(&mut opt, key)?;
        }
        let before = opt.state_dict();
        let values = p.data();
        let outcome = s.step(&mut opt, key)?;
        if [2, 6].contains(&i) {
            assert_eq!(outcome, StepOutcome::SkippedNonFinite);
            assert_eq!(before, opt.state_dict());
            assert_eq!(values, p.data());
        } else {
            assert_eq!(outcome, StepOutcome::Applied);
        }
        s.update()?;
        let mut values = p.data();
        values.extend(q.data());
        close(&values, &f[&format!("scaler{i}.parameters")[..]], 2e-7);
        close(&[s.get_scale()], &f[&format!("scaler{i}.scale")[..]], 0.);
        close(
            &[s.growth_tracker() as f64],
            &f[&format!("scaler{i}.tracker")[..]],
            0.,
        );
        close(
            &opt.state_dict().first_moments[0],
            &f[&format!("scaler{i}.momentum")[..]],
            2e-7,
        );
        assert!(q.grad().is_none());
    }
    Ok(())
}

#[test]
fn multi_optimizer_phases_clipping_and_error_paths_are_transactional() -> Result<()> {
    let p = param(&[1., 2.], &[2])?;
    let q = param(&[3.], &[1])?;
    let mut a = Sgd::new(vec![p.clone()], 0.1)?;
    let mut b = Sgd::new(vec![q.clone()], 0.1)?;
    let (ka, kb) = (OptimizerKey::new(), OptimizerKey::new());
    let mut s = scaler()?;
    assert!(s.update().is_err());
    assert!(s.step(&mut a, ka).is_err());
    p.set_grad(vec![24., 32.])?;
    q.set_grad(vec![f64::NAN])?;
    s.unscale(&mut a, ka)?;
    let unchanged = p.grad();
    assert!(s.unscale(&mut a, ka).is_err());
    assert_eq!(unchanged, p.grad());
    assert!(s.state_dict().is_err());
    assert!(s.update().is_err());
    a.clip_grad_norm(1.)?;
    close(&p.grad().unwrap(), &[0.6, 0.8], 2e-7);
    assert_eq!(s.step(&mut a, ka)?, StepOutcome::Applied);
    assert!(s.step(&mut a, ka).is_err());
    assert_eq!(s.step(&mut b, kb)?, StepOutcome::SkippedNonFinite);
    assert_eq!(q.data(), [3.]);
    s.update()?;
    assert_eq!(s.get_scale(), 4.);
    let half = Tensor::full(&[1], 1., DType::F16)?;
    half.set_requires_grad(true)?;
    half.set_grad(vec![8.])?;
    let mut h = Sgd::new(vec![half.clone()], 0.1)?;
    let before = half.grad();
    assert!(s.unscale(&mut h, OptimizerKey::new()).is_err());
    assert_eq!(before, half.grad());
    let old = s.state_dict()?;
    let mut bad = old.clone();
    bad.scale = 0.;
    assert!(s.load_state_dict(&bad).is_err());
    assert_eq!(old, s.state_dict()?);
    let bytes = s.to_bytes()?;
    for i in 0..bytes.len() {
        assert!(GradScaler::from_bytes(&bytes[..i]).is_err());
    }
    let mut corrupt = bytes.clone();
    corrupt[20] ^= 1;
    assert!(GradScaler::from_bytes(&corrupt).is_err());
    assert_eq!(old, GradScaler::from_bytes(&bytes)?.state_dict()?);
    Ok(())
}

fn train_step(
    m: &Linear,
    o: &mut Adam,
    s: &mut GradScaler,
    key: OptimizerKey,
    x: &Tensor,
    y: &Tensor,
) -> Result<()> {
    o.zero_grad();
    let objective = autocast(config(DType::BF16), || loss::mse(&m.forward(x)?, y))?;
    s.scale(&objective)?.backward()?;
    s.unscale(o, key)?;
    o.clip_grad_norm(1.)?;
    assert_eq!(s.step(o, key)?, StepOutcome::Applied);
    s.update()
}
#[test]
fn autocast_scaled_training_and_checkpoint_metadata_resume_exactly() -> Result<()> {
    let m = Linear::new(2, 1, true, &mut Rng::new(1001))?;
    m.to_dtype(DType::F32)?;
    let mut o = Adam::new(m.parameters(), 0.03)?;
    let mut s = scaler()?;
    let key = OptimizerKey::new();
    let x = tensor(&[-0.5, 0.2, -0.2, -0.4, 0.1, 0.5, 0.3, -0.2], &[4, 2])?;
    let y = x.matmul(&tensor(&[0.7, -0.3], &[2, 1])?)?.add_scalar(0.2)?;
    for _ in 0..20 {
        train_step(&m, &mut o, &mut s, key, &x, &y)?;
    }
    let path = std::env::temp_dir().join(format!("xiyiml-amp-{}.nfg", std::process::id()));
    let mut metadata = checkpoint::TrainingMetadata::default();
    metadata.extra.insert("amp/scaler".into(), s.to_bytes()?);
    checkpoint::save_training_checkpoint_with_metadata(&path, &m, &o, &metadata)?;
    let restored = Linear::new(2, 1, true, &mut Rng::new(2))?;
    restored.to_dtype(DType::F32)?;
    let mut ro = Adam::new(restored.parameters(), 0.03)?;
    let state = checkpoint::load_training_checkpoint_with_metadata(&path, &restored, &mut ro)?;
    std::fs::remove_file(path)?;
    let mut rs = GradScaler::from_bytes(&state.extra["amp/scaler"])?;
    let rk = OptimizerKey::new();
    for _ in 0..35 {
        train_step(&m, &mut o, &mut s, key, &x, &y)?;
        train_step(&restored, &mut ro, &mut rs, rk, &x, &y)?;
    }
    assert_eq!(m.weight.data(), restored.weight.data());
    assert_eq!(o.state_dict(), ro.state_dict());
    assert_eq!(s.state_dict()?, rs.state_dict()?);
    assert_eq!(m.weight.dtype(), DType::F32);
    assert!(loss::mse(&m.forward(&x)?, &y)?.item()? < 0.01);
    Ok(())
}

#[test]
fn accumulation_disabled_scaler_and_backward_inside_autocast_are_consistent() -> Result<()> {
    let p = param(&[0.5, -0.3], &[1, 2])?;
    let mut o = Sgd::new(vec![p.clone()], 0.1)?;
    let mut s = scaler()?;
    let key = OptimizerKey::new();
    for _ in 0..2 {
        autocast(config(DType::BF16), || {
            let x = tensor(&[0.2, 0.7], &[2, 1])?;
            let objective = loss::mse(&p.matmul(&x)?, &tensor(&[0.3], &[1, 1])?)?;
            s.scale(&objective)?.backward()
        })?;
    }
    let before = p.grad().unwrap();
    s.unscale(&mut o, key)?;
    close(
        &p.grad().unwrap(),
        &before.iter().map(|v| v / 8.).collect::<Vec<_>>(),
        0.,
    );
    s.step(&mut o, key)?;
    s.update()?;
    let mut disabled = GradScaler::new(GradScalerConfig {
        enabled: false,
        ..Default::default()
    })?;
    assert_eq!(disabled.get_scale(), 1.);
    let l = p.sum()?;
    assert_eq!(disabled.scale(&l)?.id(), l.id());
    o.zero_grad();
    l.backward()?;
    assert_eq!(disabled.step(&mut o, key)?, StepOutcome::Applied);
    disabled.update()?;
    Ok(())
}

#[test]
fn recomputation_restores_forward_autocast_with_rng_buffers_and_higher_derivatives() -> Result<()> {
    use xiyiml::{
        autograd::{CheckpointModule, checkpoint},
        nn::{Dropout, Sequential, Tanh},
    };
    for dtype in [DType::F16, DType::BF16] {
        let a = param(&[0.2, -0.3, 0.4, 0.7], &[2, 2])?;
        let b = param(&[0.3, 0.1, -0.2, 0.5], &[2, 2])?;
        let expected = autocast(config(dtype), || a.matmul(&b))?;
        let replay = autocast(config(dtype), || {
            checkpoint(&[a.clone(), b.clone()], |v| v[0].matmul(&v[1]))
        })?;
        close(&expected.data(), &replay.data(), 0.);
        let eg = expected.to_dtype(DType::F32)?.square()?.sum()?.gradients(
            &[a.clone(), b.clone()],
            None,
            true,
        )?;
        let rg = replay
            .to_dtype(DType::F32)?
            .square()?
            .sum()?
            .gradients(&[a, b], None, true)?;
        for (g, h) in eg.iter().zip(rg) {
            close(&g.data(), &h.data(), 0.);
        }
    }
    let build = || -> Result<Sequential> {
        let mut r = Rng::new(11);
        let m = Sequential::new()
            .add(Linear::new(2, 3, true, &mut r)?)
            .add(BatchNorm1d::new(3, 1e-5, 0.1)?)
            .add(Dropout::new(0.25, 19)?)
            .add(Tanh)
            .add(Linear::new(3, 1, true, &mut r)?);
        m.to_dtype(DType::F32)?;
        Ok(m)
    };
    let ordinary = build()?;
    let recomputed = CheckpointModule::new(build()?);
    let x = param(&[-0.3, 0.2, 0.4, 0.6, 0.2, -0.5, 0.8, 0.1], &[4, 2])?;
    let reference = param(&x.data(), &[4, 2])?;
    let expected = autocast(config(DType::BF16), || ordinary.forward(&reference))?;
    let actual = autocast(config(DType::BF16), || recomputed.forward(&x))?;
    assert_eq!(actual.dtype(), DType::BF16);
    assert_eq!(expected.data(), actual.data());
    let state = recomputed.rng_states();
    let buffers = recomputed
        .named_buffers()
        .into_iter()
        .map(|(n, t)| (n, t.data()))
        .collect::<Vec<_>>();
    let expected_loss = loss::mse(&expected, &Tensor::full(&[4, 1], 0.2, DType::F32)?)?;
    let actual_loss = loss::mse(&actual, &Tensor::full(&[4, 1], 0.2, DType::F32)?)?;
    let mut ei = vec![reference];
    ei.extend(ordinary.parameters());
    let mut ai = vec![x.clone()];
    ai.extend(recomputed.parameters());
    let eg = expected_loss.gradients(&ei, None, true)?;
    let ag = actual_loss.gradients(&ai, None, true)?;
    for (e, a) in eg.iter().zip(&ag) {
        close(&a.data(), &e.data(), 0.);
    }
    let eh = eg[0].sum()?.gradients_with_zeros(&ei, None, false)?;
    let ah = ag[0].sum()?.gradients_with_zeros(&ai, None, false)?;
    for (e, a) in eh.iter().zip(&ah) {
        close(&a.data(), &e.data(), 0.);
    }
    assert_eq!(recomputed.rng_states(), state);
    assert_eq!(
        recomputed
            .named_buffers()
            .into_iter()
            .map(|(n, t)| (n, t.data()))
            .collect::<Vec<_>>(),
        buffers
    );
    autocast(config(DType::F16), || {
        actual_loss.backward()?;
        assert_eq!(autocast_dtype(), DType::F16);
        Ok(())
    })?;
    assert!(!is_autocast_enabled());
    assert_eq!(recomputed.rng_states(), state);
    Ok(())
}
