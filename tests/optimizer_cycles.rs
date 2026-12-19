use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    Result, Tensor, checkpoint,
    data::TensorDataset,
    loss,
    nn::{Dropout, Linear, Module, Sequential, Tanh},
    optim::*,
    random::Rng,
    scheduler::{AnnealStrategy, CyclicConfig, CyclicMode, LrScheduler, OneCycleConfig, Scheduler},
    train::*,
};
fn oracle() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/optimizer_cycles_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (k, v) = l.split_once('=').unwrap();
            (
                k,
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 2e-11 * (1. + b.abs()),
            "{context}[{i}]:{a} !={b}"
        );
    }
}
fn parameters() -> Result<Vec<Tensor>> {
    Ok(vec![
        Tensor::parameter(vec![1., -2., 0.5], vec![3])?,
        Tensor::parameter(vec![-0.4, 0.8, 1.3], vec![3])?,
    ])
}
fn groups(p: &[Tensor], decay: bool) -> Result<Vec<ParameterGroup>> {
    Ok(vec![
        ParameterGroup::new(vec![p[0].clone()], 0.07, if decay { 0.01 } else { 0. })?,
        ParameterGroup::new(vec![p[1].clone()], 0.03, if decay { 0.02 } else { 0. })?,
    ])
}
fn assign_gradients(params: &[Tensor], step: usize) -> Result<()> {
    for (i, p) in params.iter().enumerate() {
        p.zero_grad();
        let absent = if i == 0 { step % 7 == 3 } else { step % 5 == 2 };
        let zero = if i == 0 { step % 6 == 4 } else { step % 6 == 5 };
        if !absent {
            p.set_grad(
                (0..3)
                    .map(|j| {
                        if zero {
                            0.
                        } else {
                            (((step + 1) as f64) * 0.7 + (i * 3 + j) as f64 * 0.4).sin() * 0.3
                        }
                    })
                    .collect(),
            )?;
        }
    }
    Ok(())
}
fn optimizer(name: &str, p: &[Tensor]) -> Result<Box<dyn Optimizer>> {
    let g = groups(p, name != "rprop")?;
    Ok(match name {
        "sgd" => Box::new(Sgd::with_groups(
            g,
            SgdConfig {
                momentum: 0.7,
                dampening: 0.1,
                ..Default::default()
            },
        )?),
        "nesterov" => Box::new(Sgd::with_groups(
            g,
            SgdConfig {
                momentum: 0.9,
                nesterov: true,
                ..Default::default()
            },
        )?),
        "adam" => Box::new(Adam::with_groups(
            g,
            AdamConfig {
                beta1: 0.7,
                beta2: 0.9,
                epsilon: 1e-6,
                amsgrad: true,
                ..Default::default()
            },
        )?),
        "rmsprop" => Box::new(Rmsprop::with_groups(
            g,
            RmspropConfig {
                alpha: 0.8,
                epsilon: 1e-6,
                momentum: 0.5,
                centered: true,
                ..Default::default()
            },
        )?),
        "adamax" => Box::new(Adamax::with_groups(
            g,
            AdamaxConfig {
                beta1: 0.7,
                beta2: 0.9,
                epsilon: 1e-6,
                ..Default::default()
            },
        )?),
        "radam" => Box::new(RAdam::with_groups(
            g,
            RAdamConfig {
                beta1: 0.7,
                beta2: 0.9,
                epsilon: 1e-6,
                ..Default::default()
            },
        )?),
        "nadam" => Box::new(NAdam::with_groups(
            g,
            NAdamConfig {
                beta1: 0.7,
                beta2: 0.9,
                epsilon: 1e-6,
                momentum_decay: 0.004,
                ..Default::default()
            },
        )?),
        "rprop" => Box::new(Rprop::with_groups(
            g,
            RpropConfig {
                eta_minus: 0.4,
                eta_plus: 1.4,
                step_min: 0.001,
                step_max: 0.2,
                ..Default::default()
            },
        )?),
        "asgd" => Box::new(Asgd::with_groups(
            g,
            AsgdConfig {
                lambda: 0.02,
                alpha: 0.6,
                t0: 2.,
                ..Default::default()
            },
        )?),
        _ => panic!("unknown optimizer"),
    })
}
#[test]
fn new_optimizers_and_dynamic_group_momentum_match_native_pytorch_every_update() -> Result<()> {
    let oracle = oracle();
    for name in [
        "sgd", "nesterov", "adam", "rmsprop", "adamax", "radam", "nadam", "rprop", "asgd",
    ] {
        let params = parameters()?;
        let mut optimizer = optimizer(name, &params)?;
        for step in 0..13 {
            let rates = [
                0.07 * 0.9_f64.powi(step as i32),
                0.03 * 0.95_f64.powi(step as i32),
            ];
            let moms = match name {
                "sgd" => [
                    if step < 3 || step == 7 {
                        0.
                    } else {
                        0.8 + 0.01 * (step % 4) as f64
                    },
                    0.65 + 0.02 * (step % 3) as f64,
                ],
                "nesterov" => [0.9, 0.9],
                "rmsprop" => [
                    0.5 + 0.01 * (step % 4) as f64,
                    0.65 + 0.02 * (step % 3) as f64,
                ],
                _ => [
                    0.5 + 0.03 * (step % 4) as f64,
                    0.65 + 0.02 * (step % 3) as f64,
                ],
            };
            let supported = optimizer.group_momentums().is_some();
            optimizer.apply_group_hyperparameters(&rates, supported.then_some(moms.as_slice()))?;
            assign_gradients(&params, step)?;
            optimizer.step()?;
            let state = optimizer.state_dict();
            for (i, p) in params.iter().enumerate() {
                let key = format!("{name}.{step}.p{i}");
                close(&p.data(), &oracle[key.as_str()], &key);
                for (slot, values) in [
                    &state.first_moments[i],
                    &state.second_moments[i],
                    &state.extra_moments[i],
                ]
                .into_iter()
                .enumerate()
                {
                    let key = format!("{name}.{step}.slot{slot}.{i}");
                    if let Some(expected) = oracle.get(key.as_str()) {
                        close(values, expected, &key);
                    }
                }
                if name == "rprop" {
                    for (label, values) in [
                        ("previous", &state.first_moments[i]),
                        ("size", &state.second_moments[i]),
                    ] {
                        let key = format!("{name}.{step}.{label}{i}");
                        close(values, &oracle[key.as_str()], &key);
                    }
                }
                if name == "asgd" {
                    let key = format!("{name}.{step}.average{i}");
                    close(&state.first_moments[i], &oracle[key.as_str()], &key);
                    let key = format!("{name}.{step}.scalar{i}");
                    close(
                        &[state.second_moments[i][0], state.extra_moments[i][0]],
                        &oracle[key.as_str()],
                        &key,
                    );
                }
            }
            let key = format!("{name}.{step}.steps");
            close(
                &state
                    .parameter_steps
                    .iter()
                    .map(|&n| n as f64)
                    .collect::<Vec<_>>(),
                &oracle[key.as_str()],
                &key,
            );
            // Loading each changing group configuration is part of the contract.
            optimizer.load_state_dict(&state)?;
            assert_eq!(optimizer.state_dict(), state);
        }
    }
    Ok(())
}
#[test]
fn momentum_bounds_must_each_match_the_group_count() -> Result<()> {
    let optimizer = Adam::new(vec![Tensor::parameter(vec![1.], [1])?], 0.1)?;
    // The concatenation has the expected length and describes valid bounds,
    // but one of the two ranges is missing.
    let values = [0.7, 0.9];
    for (low, high) in [(&values[..], &[][..]), (&[][..], &values[..])] {
        assert!(
            LrScheduler::one_cycle_groups_with_momentum(
                &optimizer,
                &[0.1],
                OneCycleConfig::new(10),
                low,
                high,
            )
            .is_err()
        );
        assert!(
            LrScheduler::cyclic_groups_with_momentum(
                &optimizer,
                &[0.01],
                &[0.1],
                CyclicConfig::new(3),
                low,
                high,
            )
            .is_err()
        );
    }
    Ok(())
}

fn make_schedule(name: &str, optimizer: &impl Optimizer) -> Result<LrScheduler> {
    let base = [0.7, 0.6];
    let max = [0.95, 0.9];
    if name.starts_with("onecycle") {
        let mut c = OneCycleConfig::new(if name.contains("three") { 18 } else { 16 });
        c.pct_start = 0.25;
        c.div_factor = 10.;
        c.final_div_factor = 100.;
        c.three_phase = name.contains("three");
        if name.contains("linear") {
            c.anneal_strategy = AnnealStrategy::Linear;
        }
        LrScheduler::one_cycle_groups_with_momentum(optimizer, &[0.4, 0.1], c, &base, &max)
    } else {
        let mut c = CyclicConfig::new(3);
        c.step_size_down = 5;
        c.mode = if name.contains("half") {
            CyclicMode::Triangular2
        } else if name.contains("exp") {
            CyclicMode::ExpRange { gamma: 0.93 }
        } else {
            CyclicMode::Triangular
        };
        LrScheduler::cyclic_groups_with_momentum(
            optimizer,
            &[0.01, 0.003],
            &[0.2, 0.07],
            c,
            &base,
            &max,
        )
    }
}
fn check_schedule<O: Optimizer>(name: &str, params: &[Tensor], mut optimizer: O) -> Result<()> {
    let oracle = oracle();
    let mut schedule = make_schedule(name, &optimizer)?;
    schedule.apply(&mut optimizer)?;
    let steps = if name.contains("three") {
        18
    } else if name.starts_with("onecycle") {
        16
    } else {
        15
    };
    for step in 0..=steps {
        for (label, values) in [
            (
                "lrs",
                optimizer
                    .parameter_groups()
                    .iter()
                    .map(|g| g.learning_rate)
                    .collect::<Vec<_>>(),
            ),
            ("moms", optimizer.group_momentums().unwrap()),
        ] {
            let key = format!("{name}.{step}.{label}");
            close(&values, &oracle[key.as_str()], &key);
        }
        for (i, p) in params.iter().enumerate() {
            let key = format!("{name}.{step}.p{i}");
            close(&p.data(), &oracle[key.as_str()], &key);
        }
        let saved = schedule.state_dict();
        let original_config = saved.config.clone();
        let mut restored = make_schedule(name, &optimizer)?;
        restored.load_state_dict(&saved)?;
        assert_eq!(restored.state_dict(), saved);
        if step < steps {
            assign_gradients(params, step)?;
            optimizer.step()?;
            if name.contains("linear") && step + 1 == steps {
                // Native OneCycle linearly extrapolates to a negative *next*
                // LR here. The framework explicitly refuses negative rates.
                let before = schedule.state_dict();
                let opt_before = optimizer.state_dict();
                assert!(schedule.advance(&mut optimizer, None).is_err());
                assert_eq!(schedule.state_dict(), before);
                assert_eq!(optimizer.state_dict(), opt_before);
                for (i, p) in params.iter().enumerate() {
                    let key = format!("{name}.{}.p{i}", step + 1);
                    close(&p.data(), &oracle[key.as_str()], &key);
                }
                break;
            }
            schedule
                .advance(&mut optimizer, None)
                .unwrap_or_else(|e| panic!("{name} after update {}: {e}", step + 1));
            assert_eq!(schedule.state_dict().config, original_config);
        }
    }
    Ok(())
}
#[test]
fn onecycle_and_cyclic_joint_lr_momentum_curves_and_parameter_updates_match_torch() -> Result<()> {
    for name in [
        "onecycle_cos_sgd",
        "onecycle_linear_adam",
        "onecycle_three_adam",
        "cyclic_tri_sgd",
        "cyclic_half_adam",
        "cyclic_exp_sgd",
    ] {
        let p = parameters()?;
        let groups = vec![
            ParameterGroup::new(vec![p[0].clone()], 0.2, 0.)?,
            ParameterGroup::new(vec![p[1].clone()], 0.05, 0.)?,
        ];
        if name.contains("adam") {
            check_schedule(
                name,
                &p,
                Adam::with_groups(
                    groups,
                    AdamConfig {
                        beta2: 0.95,
                        epsilon: 1e-7,
                        amsgrad: true,
                        ..Default::default()
                    },
                )?,
            )?;
        } else {
            check_schedule(
                name,
                &p,
                Sgd::with_groups(
                    groups,
                    SgdConfig {
                        momentum: 0.9,
                        nesterov: true,
                        ..Default::default()
                    },
                )?,
            )?;
        }
    }
    Ok(())
}

#[test]
fn hyperparameter_failures_and_invalid_slot_states_are_transactional() -> Result<()> {
    let p = parameters()?;
    let mut optimizer = optimizer("nesterov", &p)?;
    let original = optimizer.state_dict();
    for (rates, moms) in [
        (vec![0.1], vec![0.8, 0.9]),
        (vec![0.1, 0.2], vec![0.8, f64::NAN]),
        (vec![0.1, 0.2], vec![0., 0.9]),
    ] {
        assert!(
            optimizer
                .apply_group_hyperparameters(&rates, Some(&moms))
                .is_err()
        );
        assert_eq!(optimizer.state_dict(), original);
    }
    optimizer.apply_group_hyperparameters(&[0.1, 0.2], Some(&[0.7, 0.8]))?;
    let valid = optimizer.state_dict();
    let mut bad = valid.clone();
    *bad.config.last_mut().unwrap() = 1.0;
    assert!(optimizer.load_state_dict(&bad).is_err());
    assert_eq!(optimizer.state_dict(), valid);
    let p = parameters()?;
    let rms = Rprop::new(p.clone(), 0.1)?;
    assert!(
        LrScheduler::one_cycle_with_momentum(&rms, 0.2, OneCycleConfig::new(12), 0.7, 0.9).is_err()
    );
    assert!(
        LrScheduler::cyclic_with_momentum(&rms, 0.01, 0.2, CyclicConfig::new(2), 0.7, 0.9).is_err()
    );
    let mut asgd = Asgd::new(p.clone(), 0.1)?;
    assign_gradients(&p, 0)?;
    asgd.step()?;
    let valid = asgd.state_dict();
    let mut bad = valid.clone();
    bad.extra_moments[0][0] = 0.;
    assert!(asgd.load_state_dict(&bad).is_err());
    assert_eq!(asgd.state_dict(), valid);
    let averages = asgd.averaged_parameters()?;
    assert_eq!(averages[0].data(), valid.first_moments[0]);
    averages[0].assign(&[99.; 3])?;
    assert_eq!(asgd.state_dict(), valid);
    let table = xiyiml::sparse::SparseEmbedding::new(5, 2, &mut Rng::new(19))?;
    let sparse = xiyiml::sparse::SparseAdam::new(&table, 0.01)?;
    let before = Optimizer::state_dict(&sparse);
    assert!(
        LrScheduler::one_cycle_with_momentum(&sparse, 0.1, OneCycleConfig::new(12), 0.7, 0.9)
            .is_err()
    );
    assert!(
        LrScheduler::cyclic_with_momentum(&sparse, 0.01, 0.1, CyclicConfig::new(2), 0.7, 0.9)
            .is_err()
    );
    assert_eq!(Optimizer::state_dict(&sparse), before);

    // An empty parameter still has a real update counter, but no momentum data.
    // The original four-value SGD config has no per-group momentum tail here.
    let empty = Tensor::parameter(vec![], vec![0])?;
    let mut empty_sgd = Sgd::with_config(
        vec![empty.clone()],
        SgdConfig {
            momentum: 0.9,
            ..Default::default()
        },
    )?;
    empty.set_grad(vec![])?;
    empty_sgd.step()?;
    let saved = empty_sgd.state_dict();
    assert_eq!(saved.config.len(), 4);
    assert_eq!(saved.parameter_steps, [1]);
    assert!(saved.first_moments[0].is_empty());
    empty_sgd.load_state_dict(&saved)?;
    assert_eq!(empty_sgd.state_dict(), saved);

    // Averaged slots must be representable in the destination parameter dtype.
    let p32 = Tensor::new_with_dtype(vec![1.], vec![1], xiyiml::DType::F32)?;
    p32.set_requires_grad(true)?;
    let mut asgd32 = Asgd::new(vec![p32.clone()], 0.1)?;
    let original = asgd32.state_dict();
    let version = p32.version();
    let mut oversized = original.clone();
    oversized.step = 1;
    oversized.parameter_steps[0] = 1;
    oversized.first_moments[0] = vec![1e100];
    oversized.second_moments[0] = vec![0.01];
    oversized.extra_moments[0] = vec![1.0];
    assert!(asgd32.load_state_dict(&oversized).is_err());
    assert_eq!(asgd32.state_dict(), original);
    assert_eq!(p32.version(), version);
    assert_eq!(p32.data(), [1.]);
    let p64 = Tensor::parameter(vec![1.], vec![1])?;
    let mut asgd64 = Asgd::new(vec![p64.clone()], 0.1)?;
    asgd64.load_state_dict(&oversized)?;
    p64.to_dtype_in_place(xiyiml::DType::F32)?;
    let version = p64.version();
    assert!(asgd64.averaged_parameters().is_err());
    assert_eq!(p64.version(), version);
    assert_eq!(asgd64.state_dict(), oversized);

    // Validate the whole curve, not only its currently positive momentum value.
    let model = FlatModel(parameters()?);
    let mut nesterov = Sgd::with_config(
        model.parameters(),
        SgdConfig {
            momentum: 0.9,
            nesterov: true,
            ..Default::default()
        },
    )?;
    assert!(
        LrScheduler::one_cycle_with_momentum(&nesterov, 0.2, OneCycleConfig::new(12), 0.0, 0.9)
            .is_err()
    );
    let plain = Sgd::with_config(
        model.parameters(),
        SgdConfig {
            momentum: 0.9,
            ..Default::default()
        },
    )?;
    let bad_curve =
        LrScheduler::one_cycle_with_momentum(&plain, 0.2, OneCycleConfig::new(12), 0.0, 0.9)?
            .state_dict();
    let before = nesterov.state_dict();
    assert!(xiyiml::scheduler::apply_state(&mut nesterov, &bad_curve).is_err());
    assert_eq!(nesterov.state_dict(), before);
    nesterov
        .apply_group_hyperparameters(&bad_curve.current_lrs, bad_curve.momentums()?.as_deref())?;
    let before = nesterov.state_dict();
    let versions = model
        .parameters()
        .iter()
        .map(Tensor::version)
        .collect::<Vec<_>>();
    let path = Temp::new();
    let metadata = checkpoint::TrainingMetadata {
        scheduler: Some(bad_curve),
        ..Default::default()
    };
    checkpoint::save_training_checkpoint_with_metadata(&path.0, &model, &nesterov, &metadata)?;
    assert!(
        checkpoint::load_training_checkpoint_with_metadata(&path.0, &model, &mut nesterov).is_err()
    );
    assert_eq!(nesterov.state_dict(), before);
    assert_eq!(
        model
            .parameters()
            .iter()
            .map(Tensor::version)
            .collect::<Vec<_>>(),
        versions
    );
    Ok(())
}

#[test]
fn rprop_initializes_the_first_actual_step_from_the_current_group_rate() -> Result<()> {
    let p = Tensor::parameter(vec![1., -1.], vec![2])?;
    let mut optimizer = Rprop::new(vec![p.clone()], 0.1)?;
    optimizer.step()?;
    optimizer.set_learning_rate(0.025)?;
    p.set_grad(vec![1., -1.])?;
    optimizer.step()?;
    close(
        &p.data(),
        &[0.975, -0.975],
        "first Rprop update after a skipped gradient",
    );
    close(
        &optimizer.state_dict().second_moments[0],
        &[0.025, 0.025],
        "initial Rprop step size",
    );
    Ok(())
}

static TEMP_ID: AtomicU64 = AtomicU64::new(0);
#[derive(Debug)]
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-optimizer-cycles-{}-{}.nfg",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
#[derive(Debug)]
struct FlatModel(Vec<Tensor>);
impl Module for FlatModel {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.mul(&self.0[0])?.add(&self.0[1])
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.0.clone()
    }
}
#[test]
fn rprop_and_asgd_joint_checkpoints_resume_values_slots_and_next_update_exactly() -> Result<()> {
    for name in ["rprop", "asgd"] {
        let model = FlatModel(parameters()?);
        let mut opt = optimizer(name, &model.0)?;
        for step in 0..7 {
            assign_gradients(&model.0, step)?;
            opt.step()?;
        }
        let path = Temp::new();
        checkpoint::save_training_checkpoint(&path.0, &model, &*opt)?;
        let restored = FlatModel(parameters()?);
        for p in &restored.0 {
            p.assign(&[9., 9., 9.])?;
        }
        let mut other = optimizer(name, &restored.0)?;
        checkpoint::load_training_checkpoint(&path.0, &restored, &mut *other)?;
        assert_eq!(opt.state_dict(), other.state_dict());
        for (a, b) in model.0.iter().zip(&restored.0) {
            assert_eq!(a.data(), b.data());
        }
        assign_gradients(&model.0, 7)?;
        assign_gradients(&restored.0, 7)?;
        opt.step()?;
        other.step()?;
        assert_eq!(opt.state_dict(), other.state_dict());
        for (a, b) in model.0.iter().zip(&restored.0) {
            assert_eq!(a.data(), b.data());
        }
    }
    Ok(())
}
fn train_model(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    Ok(Sequential::new()
        .add(Linear::new(1, 3, true, &mut rng)?)
        .add(Tanh)
        .add(Dropout::new(0.2, 13)?)
        .add(Linear::new(3, 1, true, &mut rng)?))
}
fn train_groups(model: &impl Module) -> Result<Vec<ParameterGroup>> {
    let p = model.parameters();
    Ok(vec![
        ParameterGroup::new(p[..2].to_vec(), 0.02, 0.)?,
        ParameterGroup::new(p[2..].to_vec(), 0.01, 0.)?,
    ])
}
fn train_schedule(opt: &impl Optimizer) -> Result<LrScheduler> {
    LrScheduler::one_cycle_groups_with_momentum(
        opt,
        &[0.06, 0.03],
        OneCycleConfig::new(8),
        &[0.7, 0.65],
        &[0.95, 0.9],
    )
}
#[derive(Debug)]
struct StopSave {
    path: PathBuf,
    step: u64,
}
impl TrainingCallback for StopSave {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        opt: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(event.kind, TrainingEventKind::OptimizerStep)
            && event.state.global_step == self.step
        {
            assert_eq!(
                event.scheduler.as_ref().unwrap().momentums()?,
                opt.group_momentums()
            );
            checkpoint::save_training_checkpoint_with_metadata(
                &self.path,
                model,
                opt,
                &checkpoint::TrainingMetadata::from_event(event),
            )?;
            Ok(TrainingControl::Stop)
        } else {
            Ok(TrainingControl::Continue)
        }
    }
}
fn trainer_resume<O: Optimizer>(
    mut reference: Sequential,
    mut opt: O,
    mut interrupted: Sequential,
    mut opt_b: O,
    mut resumed: Sequential,
    mut opt_c: O,
) -> Result<()> {
    let data = TensorDataset::new(
        Tensor::new((0..10).map(|i| i as f64 / 10.).collect(), vec![10, 1])?,
        Tensor::new((0..10).map(|i| i as f64 / 20.).collect(), vec![10, 1])?,
    )?;
    let config = TrainConfig {
        epochs: 4,
        batch_size: 3,
        shuffle: true,
        restore_best: false,
        ..Default::default()
    };
    let mut progress = TrainingState::default();
    let mut schedule = train_schedule(&opt)?;
    {
        let mut options = FitOptions::new(&mut progress);
        options.scheduler = Some(&mut schedule);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.gradient_accumulation_steps = 2;
        fit_with_options(
            &mut reference,
            &mut opt,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    let mut progress_b = TrainingState::default();
    let mut schedule_b = train_schedule(&opt_b)?;
    let path = Temp::new();
    {
        let mut callback = StopSave {
            path: path.0.clone(),
            step: 3,
        };
        let mut options = FitOptions::new(&mut progress_b);
        options.scheduler = Some(&mut schedule_b);
        options.scheduler_interval = SchedulerInterval::OptimizerStep;
        options.gradient_accumulation_steps = 2;
        options.callback = Some(&mut callback);
        fit_with_options(
            &mut interrupted,
            &mut opt_b,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(progress_b.global_step, 3);
    let metadata =
        checkpoint::load_training_checkpoint_with_metadata(&path.0, &resumed, &mut opt_c)?;
    assert_eq!(
        metadata.scheduler.as_ref().unwrap().momentums()?,
        opt_c.group_momentums()
    );
    let mut schedule_c = train_schedule(&opt_c)?;
    schedule_c.load_state_dict(metadata.scheduler.as_ref().unwrap())?;
    let mut progress_c = metadata.training;
    {
        let mut options = FitOptions::new(&mut progress_c);
        options.scheduler = Some(&mut schedule_c);
        options.scheduler_interval = metadata.scheduler_interval;
        options.gradient_accumulation_steps = 2;
        fit_with_options(
            &mut resumed,
            &mut opt_c,
            &data,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(progress_c, progress);
    assert_eq!(opt_c.state_dict(), opt.state_dict());
    assert_eq!(schedule_c.state_dict(), schedule.state_dict());
    assert_eq!(resumed.rng_states(), reference.rng_states());
    for (a, b) in resumed.parameters().iter().zip(reference.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    Ok(())
}
#[test]
fn momentum_and_beta1_schedules_resume_trainer_with_dropout_shuffle_and_accumulation() -> Result<()>
{
    for adam in [false, true] {
        let a = train_model(42)?;
        let b = train_model(42)?;
        let c = train_model(99)?;
        if adam {
            let make = |m: &Sequential| {
                Adam::with_groups(
                    train_groups(m)?,
                    AdamConfig {
                        amsgrad: true,
                        ..Default::default()
                    },
                )
            };
            let (ao, bo, co) = (make(&a)?, make(&b)?, make(&c)?);
            trainer_resume(a, ao, b, bo, c, co)?;
        } else {
            let make = |m: &Sequential| {
                Sgd::with_groups(
                    train_groups(m)?,
                    SgdConfig {
                        momentum: 0.9,
                        nesterov: true,
                        ..Default::default()
                    },
                )
            };
            let (ao, bo, co) = (make(&a)?, make(&b)?, make(&c)?);
            trainer_resume(a, ao, b, bo, c, co)?;
        }
    }
    Ok(())
}
