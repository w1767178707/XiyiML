//! Frozen reference values generated with PyTorch 2.14.0+cpu, float64.
//! NAdam sets default dtype to float64 for its scalar momentum product as well.
use xiyiml::{
    Result, Tensor,
    data::TensorDataset,
    loss::{self, BinaryCrossEntropyOptions, CrossEntropyOptions, Reduction},
    nn::{Linear, Module},
    optim::*,
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
    train::*,
};
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.17} != {expected:.17}"
    );
}
fn fixture(name: &str) -> Vec<Vec<f64>> {
    let row = include_str!("fixtures/training_cpu.tsv")
        .lines()
        .find(|row| row.split('\t').next() == Some(name))
        .expect("known reference fixture");
    row.split('\t')
        .skip(1)
        .map(|column| {
            column
                .split(',')
                .filter(|value| !value.is_empty())
                .map(|value| value.parse().expect("numeric fixture"))
                .collect()
        })
        .collect()
}
#[test]
fn adaptive_optimizers_match_pytorch_eight_step_fixtures() -> Result<()> {
    let references = ["rmsprop", "adagrad", "adadelta", "adamax", "radam", "nadam"]
        .map(|name| fixture(name).remove(0));
    for (kind, reference) in references.iter().enumerate() {
        let p = Tensor::parameter(vec![1.0, -2.0, 0.5], vec![3])?;
        let mut optimizer: Box<dyn Optimizer> = match kind {
            0 => Box::new(Rmsprop::with_config(
                vec![p.clone()],
                RmspropConfig {
                    learning_rate: 0.03,
                    weight_decay: 0.02,
                    alpha: 0.95,
                    momentum: 0.2,
                    centered: true,
                    ..RmspropConfig::default()
                },
            )?),
            1 => Box::new(Adagrad::with_config(
                vec![p.clone()],
                AdagradConfig {
                    learning_rate: 0.03,
                    weight_decay: 0.02,
                    learning_rate_decay: 0.01,
                    initial_accumulator: 0.2,
                    ..AdagradConfig::default()
                },
            )?),
            2 => Box::new(Adadelta::with_config(
                vec![p.clone()],
                AdadeltaConfig {
                    learning_rate: 0.03,
                    weight_decay: 0.02,
                    ..AdadeltaConfig::default()
                },
            )?),
            3 => Box::new(Adamax::with_config(
                vec![p.clone()],
                AdamaxConfig {
                    learning_rate: 0.03,
                    weight_decay: 0.02,
                    ..AdamaxConfig::default()
                },
            )?),
            4 => Box::new(RAdam::with_config(
                vec![p.clone()],
                RAdamConfig {
                    learning_rate: 0.03,
                    weight_decay: 0.02,
                    ..RAdamConfig::default()
                },
            )?),
            _ => Box::new(NAdam::with_config(
                vec![p.clone()],
                NAdamConfig {
                    learning_rate: 0.03,
                    weight_decay: 0.02,
                    ..NAdamConfig::default()
                },
            )?),
        };
        for step in 0..8 {
            let step = f64::from(step);
            p.set_grad(vec![
                0.2 + step * 0.1,
                -0.3 + step * 0.02,
                0.05 - step * 0.03,
            ])?;
            optimizer.step()?;
        }
        for (a, b) in p.data().iter().zip(reference) {
            close(*a, *b, 2e-12);
        }
        let saved = optimizer.state_dict();
        optimizer.load_state_dict(&saved)?;
        assert_eq!(optimizer.state_dict(), saved);
    }
    Ok(())
}
#[test]
fn groups_zero_learning_rates_and_dynamic_unfreeze_are_real() -> Result<()> {
    let a = Tensor::parameter(vec![1.0], vec![1])?;
    let b = Tensor::parameter(vec![2.0], vec![1])?;
    let mut optimizer = Sgd::with_groups(
        vec![
            ParameterGroup::new(vec![a.clone()], 0.0, 0.0)?,
            ParameterGroup::new(vec![b.clone()], 0.1, 0.2)?,
        ],
        SgdConfig::default(),
    )?;
    a.set_grad(vec![1.0])?;
    b.set_grad(vec![1.0])?;
    optimizer.step()?;
    assert_eq!(a.data(), vec![1.0]);
    close(b.item()?, 1.86, 1e-14);
    let c = Tensor::parameter(vec![3.0], vec![1])?;
    optimizer.add_param_group(ParameterGroup::new(vec![c.clone()], 0.2, 0.0)?)?;
    c.set_grad(vec![2.0])?;
    optimizer.step()?;
    close(c.item()?, 2.6, 1e-14);
    assert!(
        optimizer
            .add_param_group(ParameterGroup::new(vec![a], 0.2, 0.0)?)
            .is_err()
    );
    let saved = optimizer.state_dict();
    assert_eq!(saved.param_groups.len(), 3);
    optimizer.load_state_dict(&saved)?;
    optimizer.set_group_learning_rate(0, 0.05)?;
    close(optimizer.learning_rate(), 0.05, 0.0);
    Ok(())
}
#[test]
fn weighted_spatial_smoothed_cross_entropy_matches_pytorch() -> Result<()> {
    let x = Tensor::parameter(
        vec![
            0.2, -0.4, 1.2, 0.7, -0.3, 0.5, 1.1, -0.6, 0.4, 0.9, -0.2, 0.3,
        ],
        vec![2, 3, 2],
    )?;
    let options = CrossEntropyOptions {
        weight: Some(vec![1.0, 2.0, 0.5]),
        ignore_index: Some(-100),
        label_smoothing: 0.15,
        ..CrossEntropyOptions::default()
    };
    let value = loss::cross_entropy_with_options(&x, &[2, -100, 0, 1], &options)?;
    close(value.item()?, fixture("cross_entropy_spatial")[0][0], 1e-14);
    value.backward()?;
    let reference = fixture("cross_entropy_spatial").remove(1);
    for (a, b) in x.grad().unwrap().iter().zip(reference) {
        close(*a, b, 1e-14);
    }
    Ok(())
}
#[test]
fn weighted_bce_matches_pytorch_and_broadcasts_constants() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, -0.4, 1.2, 0.7], vec![2, 2])?;
    let y = Tensor::new(vec![0.1, 0.9, 0.2, 0.7], vec![2, 2])?;
    let options = BinaryCrossEntropyOptions {
        weight: Some(Tensor::new(vec![0.5, 2.0], vec![2])?),
        pos_weight: Some(Tensor::new(vec![2.0, 3.0], vec![2])?),
        ..BinaryCrossEntropyOptions::default()
    };
    let value = loss::binary_cross_entropy_with_logits_options(&x, &y, &options)?;
    close(value.item()?, fixture("bce_logits_weighted")[0][0], 1e-14);
    value.backward()?;
    for (a, b) in x
        .grad()
        .unwrap()
        .iter()
        .zip(fixture("bce_logits_weighted").remove(1))
    {
        close(*a, b, 1e-14);
    }
    Ok(())
}
fn gradcheck(f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
    let values = vec![0.3, -0.6, 1.3, 0.8];
    let x = Tensor::parameter(values.clone(), vec![2, 2])?;
    f(&x)?.backward()?;
    let actual = x.grad().unwrap();
    for i in 0..4 {
        let mut a = values.clone();
        let mut b = values.clone();
        a[i] += 1e-5;
        b[i] -= 1e-5;
        let expected = (f(&Tensor::new(a, vec![2, 2])?)?.item()?
            - f(&Tensor::new(b, vec![2, 2])?)?.item()?)
            / 2e-5;
        close(actual[i], expected, 2e-7);
    }
    Ok(())
}
#[test]
fn additional_losses_have_numerically_valid_gradients() -> Result<()> {
    let target = Tensor::new(vec![0.1, 0.9, 0.2, 0.7], vec![2, 2])?;
    gradcheck(|x| loss::huber_loss(x, &target, 0.7, Reduction::Mean))?;
    gradcheck(|x| loss::smooth_l1_loss(x, &target, 0.7, Reduction::Sum))?;
    gradcheck(|x| loss::kl_div(x, &target, false, Reduction::BatchMean))?;
    gradcheck(|x| loss::poisson_nll_loss(x, &target, true, true, 1e-8, Reduction::Mean))?;
    gradcheck(|x| loss::cosine_embedding_loss(x, &target, &[1.0, -1.0], 0.1, Reduction::Mean))?;
    let distributions = Tensor::new(vec![0.2, 0.8, 0.7, 0.3], vec![2, 2])?;
    gradcheck(|x| {
        loss::cross_entropy_soft_targets(
            x,
            &distributions,
            &CrossEntropyOptions {
                label_smoothing: 0.2,
                weight: Some(vec![0.5, 2.0]),
                ..CrossEntropyOptions::default()
            },
        )
    })?;
    let logp = Tensor::new(vec![-1.0, -2.0, -0.5, -1.5], vec![2, 2])?;
    close(
        loss::nll_loss(&logp, &[0, 1], &CrossEntropyOptions::default())?.item()?,
        1.25,
        1e-15,
    );
    assert_eq!(
        loss::huber_loss(&target, &target, 1.0, Reduction::None)?.shape(),
        vec![2, 2]
    );
    Ok(())
}
#[test]
fn independent_schedules_serialize_and_preserve_group_ratios() -> Result<()> {
    let p = Tensor::parameter(vec![1.0], vec![1])?;
    let q = Tensor::parameter(vec![2.0], vec![1])?;
    let mut opt = Sgd::with_groups(
        vec![
            ParameterGroup::new(vec![p], 0.1, 0.0)?,
            ParameterGroup::new(vec![q], 0.2, 0.0)?,
        ],
        SgdConfig::default(),
    )?;
    let mut step = LrScheduler::step_lr(&opt, 2, 0.5)?;
    step.advance(&mut opt, None)?;
    close(opt.learning_rate(), 0.1, 0.0);
    step.advance(&mut opt, None)?;
    close(opt.learning_rate(), 0.05, 1e-15);
    close(opt.parameter_groups()[1].learning_rate, 0.1, 1e-15);
    let saved = step.state_dict();
    let mut resumed = LrScheduler::step_lr(&opt, 2, 0.5)?;
    resumed.load_state_dict(&saved)?;
    assert_eq!(step.step(None)?, resumed.step(None)?);
    let mut cosine = LrScheduler::cosine(&opt, 2, 0.0)?;
    cosine.advance(&mut opt, None)?;
    cosine.advance(&mut opt, None)?;
    close(opt.learning_rate(), 0.0, 0.0);
    opt.set_learning_rate(0.1)?;
    let mut plateau = LrScheduler::plateau(&opt, 0.5, 0, 0.0, 0.01)?;
    plateau.advance(&mut opt, Some(1.0))?;
    plateau.advance(&mut opt, Some(1.1))?;
    close(opt.learning_rate(), 0.05, 1e-15);
    let mut warmup = LrScheduler::warmup(&opt, 2, 0.2)?;
    warmup.apply(&mut opt)?;
    close(opt.learning_rate(), 0.01, 1e-15);
    warmup.advance(&mut opt, None)?;
    close(opt.learning_rate(), 0.03, 1e-15);
    warmup.advance(&mut opt, None)?;
    close(opt.learning_rate(), 0.05, 1e-15);
    Ok(())
}
#[derive(Debug)]
struct StopAfter {
    step: u64,
}
impl TrainingCallback for StopAfter {
    fn call(
        &mut self,
        event: &TrainingEvent,
        _: &dyn Module,
        _: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        Ok(if event.state.global_step >= self.step {
            TrainingControl::Stop
        } else {
            TrainingControl::Continue
        })
    }
}
#[test]
fn custom_loss_accumulation_and_mid_epoch_resume_match_uninterrupted() -> Result<()> {
    let make = || Linear::new(1, 1, true, &mut Rng::new(42));
    let mut full = make()?;
    let mut resumed = make()?;
    let dataset = TensorDataset::new(
        Tensor::new(vec![-2.0, -1.0, 0.0, 1.0, 2.0], vec![5, 1])?,
        Tensor::new(vec![-3.0, -1.0, 1.0, 3.0, 5.0], vec![5, 1])?,
    )?;
    let mut opt1 = Adam::new(full.parameters(), 0.03)?;
    let mut opt2 = Adam::new(resumed.parameters(), 0.03)?;
    let config = TrainConfig {
        epochs: 5,
        batch_size: 2,
        shuffle: true,
        restore_best: false,
        ..TrainConfig::default()
    };
    let mut state1 = TrainingState::default();
    let mut state2 = TrainingState::default();
    let mut objective = |x: &Tensor, y: &Tensor| loss::huber_loss(x, y, 1.0, Reduction::Mean);
    let mut options = FitOptions::new(&mut state1);
    options.gradient_accumulation_steps = 2;
    fit_with_options(
        &mut full,
        &mut opt1,
        &dataset,
        None,
        &mut objective,
        &config,
        &mut options,
    )?;
    let mut callback = StopAfter { step: 3 };
    let mut options = FitOptions::new(&mut state2);
    options.gradient_accumulation_steps = 2;
    options.callback = Some(&mut callback);
    fit_with_options(
        &mut resumed,
        &mut opt2,
        &dataset,
        None,
        &mut objective,
        &config,
        &mut options,
    )?;
    assert_eq!(state2.global_step, 3);
    assert_eq!(state2.epoch, 1);
    assert_eq!(state2.batch_cursor, 2);
    let mut options = FitOptions::new(&mut state2);
    options.gradient_accumulation_steps = 2;
    fit_with_options(
        &mut resumed,
        &mut opt2,
        &dataset,
        None,
        &mut objective,
        &config,
        &mut options,
    )?;
    for (a, b) in full.parameters().iter().zip(resumed.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(opt1.state_dict(), opt2.state_dict());
    assert_eq!(state1, state2);
    Ok(())
}

#[test]
fn amsgrad_matches_pytorch_and_saves_maximum_moments() -> Result<()> {
    let p = Tensor::parameter(vec![1.0, -2.0], vec![2])?;
    let mut optimizer = Adam::with_config(
        vec![p.clone()],
        AdamConfig {
            learning_rate: 0.03,
            beta2: 0.5,
            amsgrad: true,
            ..AdamConfig::default()
        },
    )?;
    for g in [vec![4.0, -0.2], vec![0.1, -0.1], vec![0.05, -0.01]] {
        p.set_grad(g)?;
        optimizer.step()?;
    }
    for (actual, expected) in p.data().iter().zip(fixture("amsgrad").remove(0)) {
        close(*actual, expected, 2e-14);
    }
    let state = optimizer.state_dict();
    assert_eq!(state.extra_moments.len(), 1);
    assert!(
        state.extra_moments[0]
            .iter()
            .zip(&state.second_moments[0])
            .all(|(maximum, current)| maximum >= current)
    );
    let before = optimizer.state_dict();
    let mut invalid = before.clone();
    invalid.extra_moments[0][0] = 0.0;
    assert!(optimizer.load_state_dict(&invalid).is_err());
    assert_eq!(before, optimizer.state_dict());
    Ok(())
}

#[test]
fn lbfgs_solves_a_nonlinear_objective_and_restores_its_state() -> Result<()> {
    let p = Tensor::parameter(vec![-1.2, 1.0], vec![2])?;
    let mut optimizer = Lbfgs::with_config(
        vec![p.clone()],
        LbfgsConfig {
            max_iterations: 10,
            tolerance_change: 1e-12,
            ..LbfgsConfig::default()
        },
    )?;
    let objective = || {
        let a = p.narrow(0, 0, 1)?;
        let b = p.narrow(0, 1, 1)?;
        a.add_scalar(-1.0)?
            .powf(2.0)?
            .add(&b.sub(&a.powf(2.0)?)?.powf(2.0)?.scale(100.0)?)?
            .sum()
    };
    let mut loss = f64::INFINITY;
    for _ in 0..30 {
        loss = optimizer.step(objective)?;
        if loss < 1e-9 {
            break;
        }
    }
    assert!(
        loss < 1e-7,
        "Rosenbrock loss {loss}, parameters {:?}",
        p.data()
    );
    let saved = optimizer.state_dict();
    let mut resumed = Lbfgs::new(vec![p.clone()], 0.1)?;
    resumed.load_state_dict(&saved)?;
    assert_eq!(resumed.state_dict(), saved);
    let values = p.data();
    let state = resumed.state_dict();
    let mut count = 0;
    let result = resumed.step(|| {
        count += 1;
        if count == 1 {
            p.powf(2.0)?.sum()
        } else {
            Err(xiyiml::Error::InvalidArgument("intentional failure".into()))
        }
    });
    assert!(result.is_err());
    assert_eq!(p.data(), values);
    assert_eq!(resumed.state_dict(), state);
    Ok(())
}

#[test]
fn clipping_values_infinity_norm_and_maximize_are_supported() -> Result<()> {
    let p = Tensor::parameter(vec![1.0, 2.0], vec![2])?;
    let mut optimizer = Sgd::new(vec![p.clone()], 0.1)?;
    p.set_grad(vec![3.0, -4.0])?;
    close(
        optimizer.clip_grad_norm_with_type(2.0, f64::INFINITY)?,
        4.0,
        0.0,
    );
    assert_eq!(p.grad().unwrap(), vec![1.5, -2.0]);
    optimizer.clip_grad_value(1.0)?;
    assert_eq!(p.grad().unwrap(), vec![1.0, -1.0]);
    optimizer.step_maximize()?;
    assert_eq!(p.data(), vec![1.1, 1.9]);
    assert_eq!(p.grad().unwrap(), vec![1.0, -1.0]);
    Ok(())
}

#[test]
fn gaussian_triplet_and_margin_losses_match_pytorch() -> Result<()> {
    let a = Tensor::parameter(vec![0.3, -0.6, 1.3, 0.8], vec![2, 2])?;
    let target = Tensor::new(vec![0.1, 0.9, 0.2, 0.7], vec![2, 2])?;
    let variance = Tensor::parameter(vec![0.8, 1.2], vec![2])?;
    let value = loss::gaussian_nll_loss(&a, &target, &variance, true, 1e-6, Reduction::Mean)?;
    close(value.item()?, 1.393628867907942, 1e-14);
    value.backward()?;
    for (a, b) in a.grad().unwrap().iter().zip([
        0.06249999999999999,
        -0.46875,
        0.22916666666666669,
        0.020833333333333353,
    ]) {
        close(*a, b, 1e-14);
    }
    for (a, b) in variance
        .grad()
        .unwrap()
        .iter()
        .zip([-0.134765625, 0.10243055555555554])
    {
        close(*a, b, 1e-14);
    }
    a.zero_grad();
    let positive = Tensor::new(vec![0.2, 0.1, 0.7, 0.3], vec![2, 2])?;
    let negative = Tensor::new(vec![0.4, 0.7, 1.1, -0.2], vec![2, 2])?;
    let value = loss::triplet_margin_loss(
        &a,
        &positive,
        &negative,
        &loss::TripletMarginOptions {
            swap: true,
            ..loss::TripletMarginOptions::default()
        },
    )?;
    close(value.item()?, 1.1076827308070765, 1e-14);
    value.backward()?;
    for (a, b) in a.grad().unwrap().iter().zip([
        0.07071147007910952,
        -0.494974633692729,
        0.38411058732464626,
        0.3200922628010794,
    ]) {
        close(*a, b, 1e-14);
    }
    let x = Tensor::parameter(vec![0.3, -0.6, 1.3, 0.8, -0.2, 0.5], vec![2, 3])?;
    let value =
        loss::multi_margin_loss(&x, &[2, 0], 2, 1.0, Some(&[0.5, 2.0, 1.0]), Reduction::Mean)?;
    close(value.item()?, 0.040833333333333326, 1e-14);
    value.backward()?;
    for (a, b) in x.grad().unwrap().iter().zip([
        0.0,
        0.0,
        0.0,
        -0.11666666666666665,
        0.0,
        0.11666666666666665,
    ]) {
        close(*a, b, 1e-14);
    }
    x.zero_grad();
    let value = loss::multilabel_margin_loss(&x, &[0, 2, -1, 1, -1, -1], Reduction::Mean)?;
    close(value.item()?, 0.6333333333333334, 1e-14);
    value.backward()?;
    for (a, b) in
        x.grad()
            .unwrap()
            .iter()
            .zip([-1.0 / 6.0, 1.0 / 6.0, 0.0, 1.0 / 6.0, -1.0 / 3.0, 1.0 / 6.0])
    {
        close(*a, b, 1e-14);
    }
    Ok(())
}

#[test]
fn ctc_forward_backward_matches_pytorch_variable_lengths() -> Result<()> {
    let x = Tensor::parameter(
        (0..24).map(|i| (f64::from(i) * 0.7).sin()).collect(),
        vec![4, 2, 3],
    )?;
    let value = loss::ctc_loss(
        &x.log_softmax(2)?,
        &[vec![1, 2], vec![1]],
        &[4, 3],
        &loss::CtcOptions {
            zero_infinity: true,
            ..loss::CtcOptions::default()
        },
    )?;
    close(value.item()?, fixture("ctc_variable")[0][0], 1e-13);
    value.backward()?;
    let expected = fixture("ctc_variable").remove(1);
    for (a, b) in x.grad().unwrap().iter().zip(expected) {
        close(*a, b, 2e-13);
    }
    Ok(())
}

#[test]
fn ctc_zero_infinity_empty_targets_and_empty_input_lengths() -> Result<()> {
    let x = Tensor::parameter(vec![0.0; 12], vec![2, 2, 3])?;
    let logp = x.log_softmax(2)?;
    let value = loss::ctc_loss(
        &logp,
        &[vec![1, 1], vec![]],
        &[2, 0],
        &loss::CtcOptions {
            zero_infinity: true,
            ..loss::CtcOptions::default()
        },
    )?;
    close(value.item()?, 0.0, 0.0);
    value.backward()?;
    assert!(x.grad().unwrap().iter().all(|g| *g == 0.0));
    assert!(
        loss::ctc_loss(
            &logp,
            &[vec![0], vec![]],
            &[2, 2],
            &loss::CtcOptions::default()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn probability_bce_boundaries_and_soft_margin_gradients() -> Result<()> {
    let p = Tensor::parameter(vec![0.0, 1.0], vec![2])?;
    let y = Tensor::new(vec![1.0, 0.0], vec![2])?;
    let value = loss::binary_cross_entropy(&p, &y, None, Reduction::Mean)?;
    close(value.item()?, 100.0, 0.0);
    value.backward()?;
    assert!(p.grad().unwrap().iter().all(|g| g.is_finite()));
    let signs = Tensor::new(vec![1.0, -1.0, 1.0, -1.0], vec![2, 2])?;
    gradcheck(|x| loss::soft_margin_loss(x, &signs, Reduction::Mean))?;
    gradcheck(|x| loss::hinge_embedding_loss(x, &signs, 1.0, Reduction::Mean))?;
    let y = Tensor::new(vec![0.0, 1.0, 1.0, 0.0], vec![2, 2])?;
    gradcheck(|x| loss::multilabel_soft_margin_loss(x, &y, None, Reduction::Mean))?;
    Ok(())
}

#[test]
fn empty_loss_axes_are_validated_without_panics() -> Result<()> {
    let empty = Tensor::zeros(&[2, 0])?;
    let options = CrossEntropyOptions::default();
    assert!(loss::cross_entropy(&empty, &[0, 0]).is_err());
    assert!(loss::cross_entropy_with_options(&empty, &[0, 0], &options).is_err());
    assert!(loss::multi_margin_loss(&empty, &[0, 0], 1, 1.0, None, Reduction::Mean).is_err());
    assert!(loss::multilabel_margin_loss(&empty, &[], Reduction::Mean).is_err());
    assert!(
        loss::triplet_margin_loss(
            &empty,
            &empty,
            &empty,
            &loss::TripletMarginOptions::default()
        )
        .is_err()
    );
    assert!(
        loss::cosine_embedding_loss(&empty, &empty, &[1.0, 1.0], 0.0, Reduction::Mean).is_err()
    );
    let spatial = Tensor::zeros(&[2, 3, 0])?;
    spatial.set_requires_grad(true)?;
    let output = loss::cross_entropy_with_options(
        &spatial,
        &[],
        &CrossEntropyOptions {
            reduction: Reduction::Sum,
            ..Default::default()
        },
    )?;
    assert_eq!(output.item()?, 0.0);
    output.backward()?;
    assert_eq!(spatial.grad(), Some(vec![]));
    Ok(())
}

#[test]
fn per_sample_gaussian_variance_and_f32_bce_match_contracts() -> Result<()> {
    let input = Tensor::parameter(vec![0.3, -0.6, 1.3, 0.8, -0.2, 0.5], vec![2, 3])?;
    let targets = Tensor::new(vec![0.1, 0.9, 0.2, 0.7, 0.2, -0.1], vec![2, 3])?;
    let variance = Tensor::parameter(vec![0.8, 1.2], vec![2])?;
    let value = loss::gaussian_nll_loss(&input, &targets, &variance, true, 1e-6, Reduction::Mean)?;
    close(value.item()?, fixture("gaussian_per_sample")[0][0], 1e-14);
    value.backward()?;
    for (actual, expected) in variance
        .grad()
        .unwrap()
        .iter()
        .zip(fixture("gaussian_per_sample").remove(2))
    {
        close(*actual, expected, 1e-14);
    }
    let p = Tensor::new_with_dtype(vec![0.2, 0.7], vec![2], xiyiml::DType::F32)?;
    let y = Tensor::new_with_dtype(vec![0.0, 1.0], vec![2], xiyiml::DType::F32)?;
    assert_eq!(
        loss::binary_cross_entropy(&p, &y, None, Reduction::Mean)?.dtype(),
        xiyiml::DType::F32
    );
    Ok(())
}

#[test]
fn f32_optimizer_overflow_is_rejected_before_any_parameter_commit() -> Result<()> {
    let a = Tensor::new_with_dtype(vec![1.0], vec![1], xiyiml::DType::F32)?;
    let b = Tensor::new_with_dtype(vec![3e38], vec![1], xiyiml::DType::F32)?;
    a.set_requires_grad(true)?;
    b.set_requires_grad(true)?;
    let mut optimizer = Sgd::new(vec![a.clone(), b.clone()], 1.0)?;
    a.set_grad(vec![0.2])?;
    b.set_grad(vec![-3e38])?;
    let before = optimizer.state_dict();
    let old_a = a.data();
    let old_b = b.data();
    assert!(optimizer.step().is_err());
    assert_eq!(a.data(), old_a);
    assert_eq!(b.data(), old_b);
    assert_eq!(optimizer.state_dict(), before);
    Ok(())
}

#[test]
fn scheduler_failures_and_minimum_rates_do_not_advance_or_raise() -> Result<()> {
    let p = Tensor::parameter(vec![1.0, 2.0], vec![2])?;
    let optimizer = Sgd::new(vec![p], 0.01)?;
    let mut scheduler = LrScheduler::step_lr(&optimizer, 1, 0.5)?;
    let a = Tensor::parameter(vec![1.0], vec![1])?;
    let b = Tensor::parameter(vec![2.0], vec![1])?;
    let mut grouped = Sgd::with_groups(
        vec![
            ParameterGroup::new(vec![a], 0.1, 0.0)?,
            ParameterGroup::new(vec![b], 0.2, 0.0)?,
        ],
        SgdConfig::default(),
    )?;
    let before = scheduler.state_dict();
    let optimizer_before = grouped.state_dict();
    assert!(scheduler.advance(&mut grouped, None).is_err());
    assert_eq!(scheduler.state_dict(), before);
    assert_eq!(grouped.state_dict(), optimizer_before);
    let mut plateau = LrScheduler::plateau(&optimizer, 0.5, 0, 0.0, 0.1)?;
    plateau.step(Some(1.0))?;
    assert_eq!(plateau.step(Some(2.0))?, vec![0.01]);
    Ok(())
}

#[test]
fn legacy_fit_preserves_parameter_group_learning_rate_ratios() -> Result<()> {
    let mut model = Linear::new(1, 1, true, &mut Rng::new(99))?;
    let parameters = model.parameters();
    let mut optimizer = Sgd::with_groups(
        vec![
            ParameterGroup::new(vec![parameters[0].clone()], 0.1, 0.0)?,
            ParameterGroup::new(vec![parameters[1].clone()], 0.2, 0.0)?,
        ],
        SgdConfig::default(),
    )?;
    let dataset = TensorDataset::new(Tensor::ones(&[2, 1])?, Tensor::zeros(&[2, 1])?)?;
    fit(
        &mut model,
        &mut optimizer,
        &dataset,
        None,
        Task::Regression,
        &TrainConfig {
            epochs: 1,
            batch_size: 2,
            scheduler: Some(StepLr {
                step_size: 1,
                gamma: 0.5,
            }),
            ..Default::default()
        },
    )?;
    let groups = optimizer.parameter_groups();
    close(groups[0].learning_rate, 0.05, 0.0);
    close(groups[1].learning_rate, 0.1, 0.0);
    Ok(())
}

#[test]
fn resumed_best_restoration_requires_a_saved_best_snapshot() -> Result<()> {
    let mut model = Linear::new(1, 1, true, &mut Rng::new(99))?;
    let before: Vec<_> = model.parameters().iter().map(Tensor::data).collect();
    let mut optimizer = Sgd::new(model.parameters(), 0.1)?;
    let dataset = TensorDataset::new(Tensor::ones(&[2, 1])?, Tensor::zeros(&[2, 1])?)?;
    let mut state = TrainingState {
        epoch: 1,
        best_validation_loss: Some(0.5),
        ..Default::default()
    };
    let mut options = FitOptions::new(&mut state);
    assert!(
        fit_with_options(
            &mut model,
            &mut optimizer,
            &dataset,
            Some(&dataset),
            &mut |a, b| loss::mse(a, b),
            &TrainConfig {
                epochs: 2,
                ..Default::default()
            },
            &mut options
        )
        .is_err()
    );
    assert_eq!(
        model
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>(),
        before
    );
    Ok(())
}

#[test]
fn loss_reductions_preserve_finite_large_means_and_empty_batch_semantics() -> Result<()> {
    let large = Tensor::parameter(vec![1e308; 4], vec![4])?;
    assert_eq!(loss::mae(&large, &Tensor::zeros(&[4])?)?.item()?, 1e308);
    let input = Tensor::zeros(&[0, 3])?;
    input.set_requires_grad(true)?;
    let value = loss::kl_div(
        &input,
        &Tensor::zeros(&[0, 3])?,
        false,
        Reduction::BatchMean,
    )?;
    assert!(value.item()?.is_nan());
    value.backward()?;
    assert_eq!(input.grad(), Some(vec![]));
    Ok(())
}
