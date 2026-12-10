use std::{cell::RefCell, collections::HashMap, rc::Rc};
use xiyiml::{
    DType, Error, Result, Tensor,
    optim::{Optimizer, Sgd, functional as f},
};

#[test]
fn weighted_square_state_stays_finite_when_unweighted_gradient_square_overflows() -> Result<()> {
    // PyTorch 2.14 CPU single-tensor RMSprop/Adadelta, alpha/rho = 63/64.
    for (dtype, magnitude, expected_square, tolerance) in [
        (DType::F32, 1e20, 1.5625000451184345e38, 2e-7),
        (DType::F64, 1e155, 1.5625e308, 2e-15),
    ] {
        let p = Tensor::full(&[1], 1.0, dtype)?;
        let g = Tensor::full(&[1], magnitude, dtype)?;
        let rms = f::RmspropOptions {
            alpha: (63. / 64.).into(),
            ..Default::default()
        };
        let (next_rms, rms_state) =
            f::rmsprop(&p, Some(&g), &f::RmspropState::new(&p, &rms)?, &rms)?;
        let delta = f::AdadeltaOptions {
            rho: (63. / 64.).into(),
            ..Default::default()
        };
        let (next_delta, delta_state) =
            f::adadelta(&p, Some(&g), &f::AdadeltaState::new(&p)?, &delta)?;
        for state in [rms_state.square_avg, delta_state.square_avg] {
            assert!((state.data()[0] / expected_square - 1.).abs() <= tolerance);
        }
        assert!((next_rms.data()[0] - 0.92).abs() <= tolerance);
        assert!((next_delta.data()[0] - 0.992).abs() <= tolerance);
        assert!((delta_state.acc_delta.data()[0] / 1e-6 - 1.).abs() <= tolerance);
    }
    Ok(())
}

#[test]
fn functional_updates_match_pytorch_trajectories_state_and_hypergradients() -> Result<()> {
    let refs: HashMap<_, Vec<f64>> = include_str!("fixtures/functional_adaptive_cpu.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (key, nums) = line.split_once('|').unwrap();
            (key, nums.split(',').map(|v| v.parse().unwrap()).collect())
        })
        .collect();
    for (dtype, suffix, tol) in [(DType::F32, "f32", 2e-6), (DType::F64, "f64", 2e-13)] {
        for kind in ["adagrad", "adadelta", "rmsprop", "centered"] {
            let check = |name: &str, values: &[f64]| {
                let key = format!("{kind}.{suffix}.{name}");
                let expected = &refs[key.as_str()];
                assert_eq!(expected.len(), values.len());
                for (&a, &b) in values.iter().zip(expected) {
                    assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{key}: {a} vs {b}");
                }
            };
            let original = Tensor::new_with_dtype(vec![0.3, -0.7, 0.9], vec![3], dtype)?;
            original.set_requires_grad(true)?;
            let lr = Tensor::full(&[], 0.031, dtype)?;
            lr.set_requires_grad(true)?;
            let agrad = f::AdagradOptions {
                learning_rate: lr.clone().into(),
                learning_rate_decay: 0.02.into(),
                epsilon: 0.03.into(),
                weight_decay: 0.06.into(),
                maximize: true,
            };
            let delta = f::AdadeltaOptions {
                learning_rate: lr.clone().into(),
                rho: 0.83.into(),
                epsilon: 0.03.into(),
                weight_decay: 0.06.into(),
                maximize: true,
            };
            let rms = f::RmspropOptions {
                learning_rate: lr.clone().into(),
                alpha: 0.83.into(),
                epsilon: 0.03.into(),
                weight_decay: 0.06.into(),
                maximize: true,
                centered: kind == "centered",
                momentum: (kind == "centered").then(|| 0.4.into()),
            };
            let mut p = original.clone();
            let mut sum = f::AdagradState::new(&p, 0.2)?;
            let mut moving = f::AdadeltaState::new(&p)?;
            let mut variance = f::RmspropState::new(&p, &rms)?;
            for i in 0..4 {
                let g = p.scale(0.35)?.add_scalar(0.13 * f64::from(i) - 0.2)?;
                match kind {
                    "adagrad" => (p, sum) = f::adagrad(&p, Some(&g), &sum, &agrad)?,
                    "adadelta" => (p, moving) = f::adadelta(&p, Some(&g), &moving, &delta)?,
                    _ => (p, variance) = f::rmsprop(&p, Some(&g), &variance, &rms)?,
                }
                check(&format!("step{}", i + 1), &p.data());
            }
            match kind {
                "adagrad" => check("sum", &sum.sum.data()),
                "adadelta" => {
                    check("acc_delta", &moving.acc_delta.data());
                    check("square_avg", &moving.square_avg.data());
                }
                _ => {
                    check("square_avg", &variance.square_avg.data());
                    if let Some(g) = variance.grad_avg {
                        check("grad_avg", &g.data());
                    }
                    if let Some(m) = variance.momentum_buffer {
                        check("momentum_buffer", &m.data());
                    }
                }
            }
            p.square()?.sum()?.backward()?;
            check("dp", &original.grad().unwrap());
            check("dlr", &lr.grad().unwrap());
        }
    }
    Ok(())
}

#[test]
fn adaptive_updates_preserve_missing_gradient_initial_graph_and_reject_bad_state() -> Result<()> {
    let p = Tensor::parameter(vec![0.5, 1.0], [2])?;
    let initial = Tensor::parameter(vec![0.4], [])?;
    let state = f::AdagradState::new(&p, initial.clone())?;
    let (unchanged, same) = f::adagrad(&p, None, &state, &Default::default())?;
    assert_eq!(unchanged.id(), p.id());
    assert_eq!(same.sum.id(), state.sum.id());
    assert_eq!(same.step, 0);
    let (updated, state) = f::adagrad(&p, Some(&p), &state, &Default::default())?;
    updated.sum()?.backward()?;
    assert!(initial.grad().unwrap()[0] > 0.0);
    assert!(!state.detached().sum.requires_grad());
    let rms = f::RmspropState::new(&p, &Default::default())?;
    assert!(
        f::rmsprop(
            &p,
            None,
            &rms,
            &f::RmspropOptions {
                centered: true,
                ..Default::default()
            }
        )
        .is_err()
    );
    let delta = f::AdadeltaState::new(&p)?;
    assert!(
        f::adadelta(
            &p,
            None,
            &delta,
            &f::AdadeltaOptions {
                rho: 1.1.into(),
                ..Default::default()
            }
        )
        .is_err()
    );
    let state = f::AdagradState {
        step: u64::MAX,
        ..state
    };
    assert!(f::adagrad(&p, Some(&p), &state, &Default::default()).is_err());
    Ok(())
}

#[test]
fn hooks_preserve_order_removal_checkpoint_and_scheduler_contract() -> Result<()> {
    let p = Tensor::parameter(vec![1.0], [1])?;
    let mut o = Sgd::new(vec![p.clone()], 0.2)?.with_step_hooks();
    let events = Rc::new(RefCell::new(Vec::new()));
    let log = events.clone();
    o.register_step_pre_hook(move |o| {
        log.borrow_mut().push("clip");
        o.clip_grad_value(0.5)
    });
    let log = events.clone();
    let temporary = o.register_step_pre_hook(move |_| {
        log.borrow_mut().push("extra");
        Ok(())
    });
    let log = events.clone();
    o.register_step_post_hook(move |_| {
        log.borrow_mut().push("done");
    });
    p.set_grad(vec![1.0])?;
    o.step()?;
    assert_eq!(&*events.borrow(), &["clip", "extra", "done"]);
    assert_eq!(p.data(), [0.9]);
    temporary.remove();
    temporary.remove();
    let state = o.state_dict();
    o.apply_group_hyperparameters(&[0.1], None)?;
    o.step_maximize()?;
    assert_eq!(p.data(), [0.9500000000000001]);
    assert_eq!(p.grad().unwrap(), [0.5]);
    let veto = o.register_step_pre_hook(|_| Err(Error::InvalidArgument("skip".into())));
    assert!(o.step().is_err());
    veto.remove();
    assert_eq!(o.state_dict().step, 2);
    o.load_state_dict(&state)?;
    assert_eq!(o.learning_rate(), 0.2);
    p.set_requires_grad(false)?;
    assert!(o.step().is_err());
    assert_eq!(
        &*events.borrow(),
        &["clip", "extra", "done", "clip", "done", "clip", "clip"]
    );
    assert_eq!(o.into_inner().state_dict(), state);
    Ok(())
}
