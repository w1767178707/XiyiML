use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor, checkpoint, loss,
    nn::{Linear, Module},
    optim::*,
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
};
fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/matrix_optimizers_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (n, v) = l.split_once('|').unwrap();
            (
                n,
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "at{i}: {a} != {b}");
    }
}
fn parameter(shape: &[usize], dtype: DType) -> Result<Tensor> {
    let p = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| 0.1 + i as f64 * 0.07)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    p.set_requires_grad(true)?;
    Ok(p)
}
fn gradient(p: &Tensor, t: usize, j: usize) -> Vec<f64> {
    (0..p.numel())
        .map(|i| ((i + t + j) % 7) as f64 * 0.11 - 0.3)
        .collect()
}

#[test]
fn muon_native_bf16_trajectories_cover_shapes_adjustments_nesterov_and_none() -> Result<()> {
    let f = fixture();
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for (shape, name, adjust_lr, nesterov) in [
            ([2, 3], "wide", MuonLrAdjustment::Original, true),
            ([3, 2], "tall", MuonLrAdjustment::MatchRmsAdamw, false),
            ([2, 2], "square", MuonLrAdjustment::SpectralUnclamped, true),
        ] {
            let p = parameter(&shape, dtype)?;
            let mut opt = Muon::with_config(
                vec![p.clone()],
                MuonConfig {
                    learning_rate: 0.02,
                    weight_decay: 0.03,
                    momentum: 0.8,
                    nesterov,
                    adjust_lr,
                    ..Default::default()
                },
            )?;
            for t in 0..5 {
                if t == 2 {
                    p.zero_grad();
                } else {
                    p.set_grad(gradient(&p, t, 0))?;
                }
                opt.step()?;
                // Native Muon uses fused BF16 addmm; this reference may differ
                // by a few BF16 ULPs in its NS direction, never an exact polar.
                close(
                    &p.data(),
                    &f[&format!("muon.{name}{suffix}.{t}.p")[..]],
                    4e-4,
                );
                close(
                    &opt.state_dict().first_moments[0],
                    &f[&format!("muon.{name}{suffix}.{t}.m")[..]],
                    2e-7,
                );
                assert_eq!(
                    opt.state_dict().parameter_steps[0],
                    if t < 2 { t as u64 + 1 } else { t as u64 }
                );
            }
        }
    }
    Ok(())
}
#[test]
fn adafactor_native_factored_vector_scalar_batch_trajectories_match() -> Result<()> {
    let f = fixture();
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let ps = [vec![2, 3], vec![3], vec![], vec![2, 3, 2]]
            .iter()
            .map(|s| parameter(s, dtype))
            .collect::<Result<Vec<_>>>()?;
        let mut opt = Adafactor::with_config(
            ps.clone(),
            AdafactorConfig {
                learning_rate: 0.03,
                weight_decay: 0.02,
                beta2_decay: -0.7,
                epsilon1: Some(1e-5),
                clip_threshold: 1.2,
                ..Default::default()
            },
        )?;
        for t in 0..6 {
            for (j, p) in ps.iter().enumerate() {
                if t == 2 && (j == 0 || j == 2) {
                    p.zero_grad();
                } else {
                    p.set_grad(gradient(p, t, j))?;
                }
            }
            opt.step()?;
            let s = opt.state_dict();
            for (j, p) in ps.iter().enumerate() {
                let tol = if dtype == DType::F64 { 2e-12 } else { 3e-6 };
                close(&p.data(), &f[&format!("ada{suffix}.{t}.p{j}")[..]], tol);
                if p.ndim() >= 2 {
                    close(
                        &s.first_moments[j],
                        &f[&format!("ada{suffix}.{t}.row_var{j}")[..]],
                        tol,
                    );
                    close(
                        &s.second_moments[j],
                        &f[&format!("ada{suffix}.{t}.col_var{j}")[..]],
                        tol,
                    );
                    assert!(s.extra_moments[j].is_empty());
                } else {
                    close(
                        &s.extra_moments[j],
                        &f[&format!("ada{suffix}.{t}.variance{j}")[..]],
                        tol,
                    );
                }
            }
        }
    }
    Ok(())
}
#[test]
fn invalid_state_overflow_and_missing_gradients_are_transactional() -> Result<()> {
    let p = parameter(&[2, 2], DType::F32)?;
    let q = parameter(&[2], DType::F32)?;
    let mut opt = Adafactor::new(vec![p.clone(), q.clone()], 0.1)?;
    p.set_grad(vec![0.2; 4])?;
    q.set_grad(vec![0.3; 2])?;
    opt.step()?;
    let state = opt.state_dict();
    let values = p.data();
    let qvalues = q.data();
    p.set_grad(vec![0.1; 4])?;
    q.set_grad(vec![f64::INFINITY; 2])?;
    assert!(opt.step().is_err());
    assert_eq!(p.data(), values);
    assert_eq!(q.data(), qvalues);
    assert_eq!(opt.state_dict(), state);
    for corrupt in 0..5 {
        let mut bad = state.clone();
        match corrupt {
            0 => bad.first_moments[0].pop(),
            1 => {
                bad.second_moments[0][0] = -1.;
                None
            }
            2 => {
                bad.parameter_steps[0] = u64::MAX;
                None
            }
            3 => {
                bad.param_groups[0].parameter_indices = vec![0, 0];
                None
            }
            _ => {
                bad.config[3] = 0.;
                None
            }
        };
        assert!(opt.load_state_dict(&bad).is_err());
        assert_eq!(opt.state_dict(), state);
    }
    p.zero_grad();
    q.zero_grad();
    opt.step()?;
    assert_eq!(p.data(), values);
    assert_eq!(q.data(), qvalues);
    assert_eq!(opt.state_dict().parameter_steps, state.parameter_steps);
    let mut mu = Muon::new(vec![p.clone()], 0.1)?;
    p.set_grad(vec![1e100; 4])?;
    assert!(mu.step().is_err());
    assert_eq!(p.data(), values);
    assert_eq!(mu.state_dict().step, 0);
    let mut groups = Adafactor::with_groups(
        vec![
            ParameterGroup::new(vec![p.clone()], 0.1, 0.)?,
            ParameterGroup::new(vec![q], 0.2, 0.)?,
        ],
        Default::default(),
    )?;
    assert!(
        groups
            .apply_group_hyperparameters(&[0.4, f64::NAN], None)
            .is_err()
    );
    assert_eq!(groups.parameter_groups()[0].learning_rate, 0.1);
    assert!(
        groups
            .apply_group_hyperparameters(&[0.1, 0.2], Some(&[0.9, 0.9]))
            .is_err()
    );
    Ok(())
}
#[test]
fn aliases_and_schema_configs_are_checked_before_binding() -> Result<()> {
    let p = parameter(&[2, 2], DType::F64)?;
    assert_eq!(
        Muon::new(vec![p.clone(), p.clone()], 0.1)?
            .parameters()
            .len(),
        1
    );
    let alias = p.detach();
    alias.set_requires_grad(true)?;
    assert!(Muon::new(vec![p.clone(), alias], 0.1).is_err());
    assert!(Muon::new(vec![parameter(&[3], DType::F64)?], 0.1).is_err());
    let half = p.to_dtype(DType::F16)?.detach();
    half.set_requires_grad(true)?;
    assert!(Muon::new(vec![half], 0.1).is_err());
    assert!(
        Muon::with_config(
            vec![p.clone()],
            MuonConfig {
                ns_steps: 100,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        Adafactor::with_config(
            vec![p],
            AdafactorConfig {
                beta2_decay: 0.1,
                ..Default::default()
            }
        )
        .is_err()
    );
    Ok(())
}
#[test]
fn checkpoint_roundtrip_replays_next_update_and_lr_scheduler() -> Result<()> {
    for muon in [false, true] {
        let model = Linear::new(3, 2, false, &mut Rng::new(99))?;
        let restored = Linear::new(3, 2, false, &mut Rng::new(100))?;
        let (mut opt, mut schedule): (Box<dyn Optimizer>, LrScheduler) = if muon {
            let opt = Muon::new(model.parameters(), 0.02)?;
            let schedule = LrScheduler::cosine(&opt, 10, 0.001)?;
            (Box::new(opt), schedule)
        } else {
            let opt = Adafactor::new(model.parameters(), 0.1)?;
            let schedule = LrScheduler::cosine(&opt, 10, 0.001)?;
            (Box::new(opt), schedule)
        };
        let mut reload: Box<dyn Optimizer> = if muon {
            Box::new(Muon::new(restored.parameters(), 0.02)?)
        } else {
            Box::new(Adafactor::new(restored.parameters(), 0.1)?)
        };
        for t in 0..3 {
            model.weight.set_grad(gradient(&model.weight, t, 0))?;
            opt.step()?;
        }
        let path = std::env::temp_dir().join(format!(
            "xiyiml-matrix-opt-{}-{muon}.nfg",
            std::process::id()
        ));
        checkpoint::save_training_checkpoint(&path, &model, opt.as_ref())?;
        checkpoint::load_training_checkpoint(&path, &restored, reload.as_mut())?;
        std::fs::remove_file(&path)?;
        assert_eq!(model.weight.data(), restored.weight.data());
        assert_eq!(opt.state_dict(), reload.state_dict());
        for p in [model.weight.clone(), restored.weight.clone()] {
            p.set_grad(gradient(&p, 4, 0))?;
        }
        opt.step()?;
        reload.step()?;
        assert_eq!(model.weight.data(), restored.weight.data());
        assert_eq!(opt.state_dict(), reload.state_dict());
        schedule.step(None)?;
        schedule.apply(opt.as_mut())?;
        assert!(opt.learning_rate().is_finite());
    }
    Ok(())
}
#[test]
fn matrix_optimizers_fit_linear_regression_and_grad_scaler_protocol() -> Result<()> {
    use xiyiml::amp::{GradScaler, GradScalerConfig, OptimizerKey, StepOutcome};
    for muon in [false, true] {
        let model = Linear::new(2, 2, false, &mut Rng::new(1))?;
        let x = Tensor::new(vec![-1., 0., 0., 1., 1., 0., 0., -1.], vec![4, 2])?;
        let y = x.matmul(&Tensor::new(vec![0.5, -0.2, 0.3, 0.7], vec![2, 2])?)?;
        let mut opt: Box<dyn Optimizer> = if muon {
            Box::new(Muon::with_config(
                model.parameters(),
                MuonConfig {
                    learning_rate: 0.02,
                    weight_decay: 0.,
                    ..Default::default()
                },
            )?)
        } else {
            Box::new(Adafactor::new(model.parameters(), 0.2)?)
        };
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 8.,
            ..Default::default()
        })?;
        let key = OptimizerKey::new();
        let before = loss::mse(&model.forward(&x)?, &y)?.item()?;
        for _ in 0..200 {
            opt.zero_grad();
            scaler
                .scale(&loss::mse(&model.forward(&x)?, &y)?)?
                .backward()?;
            assert_eq!(scaler.step(opt.as_mut(), key)?, StepOutcome::Applied);
            scaler.update()?;
        }
        assert!(loss::mse(&model.forward(&x)?, &y)?.item()? < before * 0.01);
    }
    Ok(())
}

#[test]
fn trainer_fit_and_factored_state_size_are_integrated() -> Result<()> {
    use xiyiml::{
        data::TensorDataset,
        train::{self, StepLr, Task, TrainConfig},
    };
    let x = Tensor::new(vec![-1., 0., 0., 1., 1., 0., 0., -1.], vec![4, 2])?;
    let y = x.matmul(&Tensor::new(vec![0.5, -0.2, 0.3, 0.7], vec![2, 2])?)?;
    let dataset = TensorDataset::new(x.clone(), y.clone())?;
    for muon in [false, true] {
        let mut model = Linear::new(2, 2, false, &mut Rng::new(13))?;
        let mut opt: Box<dyn Optimizer> = if muon {
            Box::new(Muon::with_config(
                model.parameters(),
                MuonConfig {
                    learning_rate: 0.03,
                    weight_decay: 0.,
                    ..Default::default()
                },
            )?)
        } else {
            Box::new(Adafactor::new(model.parameters(), 0.2)?)
        };
        let before = loss::mse(&model.forward(&x)?, &y)?.item()?;
        train::fit(
            &mut model,
            opt.as_mut(),
            &dataset,
            Some(&dataset),
            Task::Regression,
            &TrainConfig {
                epochs: 100,
                batch_size: 4,
                shuffle: false,
                restore_best: true,
                scheduler: Some(StepLr {
                    step_size: 50,
                    gamma: 0.5,
                }),
                ..Default::default()
            },
        )?;
        assert!(loss::mse(&model.forward(&x)?, &y)?.item()? < before * 0.05);
    }
    let large = parameter(&[8, 100, 200], DType::F64)?;
    let factored = Adafactor::new(vec![large], 0.1)?.state_dict();
    assert_eq!(factored.first_moments[0].len(), 800);
    assert_eq!(factored.second_moments[0].len(), 1600);
    assert!(factored.extra_moments[0].is_empty());
    let p = parameter(&[2, 2], DType::F32)?;
    let mut opt = Muon::new(vec![p], 0.01)?;
    let mut invalid = opt.state_dict();
    invalid.parameter_steps[0] = 1;
    invalid.step = 1;
    invalid.first_moments[0][0] = 1e100;
    assert!(opt.load_state_dict(&invalid).is_err());
    Ok(())
}

#[test]
fn f32_cpu_autocast_scaler_skips_without_touching_matrix_state() -> Result<()> {
    use xiyiml::amp::{
        self, AutocastConfig, GradScaler, GradScalerConfig, OptimizerKey, StepOutcome,
    };
    for muon in [false, true] {
        let model = Linear::new(2, 2, false, &mut Rng::new(41))?;
        model.to_dtype(DType::F32)?;
        let x = Tensor::new_with_dtype(
            vec![-1., 0., 0., 1., 1., 0., 0., -1.],
            vec![4, 2],
            DType::F32,
        )?;
        let target = x.scale(0.5)?;
        let mut optimizer: Box<dyn Optimizer> = if muon {
            Box::new(Muon::new(model.parameters(), 0.01)?)
        } else {
            Box::new(Adafactor::new(model.parameters(), 0.1)?)
        };
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 128.,
            growth_interval: 2,
            ..Default::default()
        })?;
        let key = OptimizerKey::new();
        for _ in 0..2 {
            optimizer.zero_grad();
            let objective = amp::autocast(AutocastConfig::default(), || {
                loss::mse(&model.forward(&x)?, &target)
            })?;
            assert_eq!(objective.dtype(), DType::F32);
            scaler.scale(&objective)?.backward()?;
            assert_eq!(scaler.step(optimizer.as_mut(), key)?, StepOutcome::Applied);
            scaler.update()?;
        }
        let values = model.weight.data();
        let state = optimizer.state_dict();
        let scale = scaler.get_scale();
        model.weight.set_grad(vec![f64::INFINITY; 4])?;
        assert_eq!(
            scaler.step(optimizer.as_mut(), key)?,
            StepOutcome::SkippedNonFinite
        );
        scaler.update()?;
        assert_eq!(model.weight.data(), values);
        assert_eq!(optimizer.state_dict(), state);
        assert_eq!(scaler.get_scale(), scale * 0.5);
    }
    Ok(())
}
