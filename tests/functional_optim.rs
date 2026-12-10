use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor, func,
    optim::functional::{
        self as f, AdamOptions, AdamState, HyperParameter, SgdMomentum, SgdOptions, SgdState,
    },
};
fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/functional_optim_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('|').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|v| !v.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "{i}: {a} != {b}, tol {tol}"
        );
    }
}
fn parameter(data: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let value = Tensor::new_with_dtype(data, shape.to_vec(), dtype)?;
    value.set_requires_grad(true)?;
    Ok(value)
}
#[test]
fn sgd_native_trajectories_include_first_buffer_dampening_nesterov_maximize_and_skips() -> Result<()>
{
    let refs = fixture();
    for dtype in [DType::F64, DType::F32] {
        for kind in ["sgd", "momentum", "nesterov"] {
            let name = format!("{kind}.{}", if dtype == DType::F64 { "f64" } else { "f32" });
            let mut p = parameter(vec![0.3, -0.7, 0.9], &[3], dtype)?;
            let mut state = SgdState::default();
            let options = SgdOptions {
                learning_rate: 0.03.into(),
                weight_decay: 0.07.into(),
                maximize: kind == "nesterov",
                momentum: if kind == "sgd" {
                    None
                } else {
                    Some(SgdMomentum {
                        momentum: 0.8.into(),
                        dampening: if kind == "momentum" {
                            0.15.into()
                        } else {
                            0.0.into()
                        },
                        nesterov: kind == "nesterov",
                    })
                },
            };
            for step in 0..6 {
                let g = Tensor::new_with_dtype(
                    refs[format!("{name}.grad{step}").as_str()].clone(),
                    vec![3],
                    dtype,
                )?;
                let previous_id = p.id();
                let previous_steps = state.step;
                let previous_buffer = state.momentum_buffer.as_ref().map(Tensor::id);
                (p, state) = f::sgd(
                    &p,
                    if step == 2 { None } else { Some(&g) },
                    &state,
                    &options,
                )?;
                close(
                    &p.data(),
                    &refs[format!("{name}.p{step}").as_str()],
                    if dtype == DType::F64 { 1e-12 } else { 2e-6 },
                );
                if let Some(buffer) = &state.momentum_buffer {
                    close(
                        &buffer.data(),
                        &refs[format!("{name}.momentum_buffer{step}").as_str()],
                        2e-6,
                    );
                }
                if step == 2 {
                    assert_eq!(p.id(), previous_id);
                    assert_eq!(state.step, previous_steps);
                    assert_eq!(
                        state.momentum_buffer.as_ref().map(Tensor::id),
                        previous_buffer
                    );
                }
            }
        }
    }
    Ok(())
}
#[test]
fn adam_native_trajectories_cover_coupled_decoupled_amsgrad_maximize_and_skips() -> Result<()> {
    let refs = fixture();
    for dtype in [DType::F64, DType::F32] {
        for kind in ["adam", "adamw", "amsgrad"] {
            let name = format!("{kind}.{}", if dtype == DType::F64 { "f64" } else { "f32" });
            let mut p = parameter(vec![0.3, -0.7, 0.9], &[3], dtype)?;
            let mut state = AdamState::new(&p, kind == "amsgrad")?;
            let options = AdamOptions {
                learning_rate: 0.03.into(),
                weight_decay: 0.07.into(),
                beta1: 0.7.into(),
                beta2: 0.86.into(),
                epsilon: 0.04.into(),
                amsgrad: kind == "amsgrad",
                maximize: kind == "amsgrad",
            };
            for step in 0..6 {
                let g = Tensor::new_with_dtype(
                    refs[format!("{name}.grad{step}").as_str()].clone(),
                    vec![3],
                    dtype,
                )?;
                let previous_id = p.id();
                let previous_step = state.step;
                let previous_m = state.first_moment.id();
                (p, state) = if kind == "adam" {
                    f::adam(
                        &p,
                        if step == 2 { None } else { Some(&g) },
                        &state,
                        &options,
                    )?
                } else {
                    f::adamw(
                        &p,
                        if step == 2 { None } else { Some(&g) },
                        &state,
                        &options,
                    )?
                };
                let tolerance = if dtype == DType::F64 { 1e-12 } else { 3e-6 };
                close(
                    &p.data(),
                    &refs[format!("{name}.p{step}").as_str()],
                    tolerance,
                );
                close(
                    &state.first_moment.data(),
                    &refs[format!("{name}.exp_avg{step}").as_str()],
                    tolerance,
                );
                close(
                    &state.second_moment.data(),
                    &refs[format!("{name}.exp_avg_sq{step}").as_str()],
                    tolerance,
                );
                if let Some(maximum) = &state.max_second_moment {
                    close(
                        &maximum.data(),
                        &refs[format!("{name}.max_exp_avg_sq{step}").as_str()],
                        tolerance,
                    );
                }
                if step == 2 {
                    assert_eq!(p.id(), previous_id);
                    assert_eq!(state.step, previous_step);
                    assert_eq!(state.first_moment.id(), previous_m);
                }
            }
        }
    }
    Ok(())
}
fn meta_arguments(dtype: DType, kind: &str) -> Result<Vec<Tensor>> {
    let mut args = vec![parameter(vec![0.3, -0.7, 0.9], &[3], dtype)?];
    for value in [
        0.06,
        0.05,
        0.7,
        if kind == "momentum" { 0.12 } else { 0.83 },
    ] {
        args.push(parameter(vec![value], &[], dtype)?);
    }
    if kind != "momentum" {
        args.push(parameter(vec![0.04], &[], dtype)?);
    }
    Ok(args)
}
fn meta(args: &[Tensor], kind: &str) -> Result<(Tensor, Tensor)> {
    let mut p = args[0].clone();
    let target = Tensor::new_with_dtype(vec![0.8, -0.2, 0.4], vec![3], p.dtype())?;
    let mut sgd = SgdState::default();
    let mut adam = AdamState::new(&p, kind == "amsgrad")?;
    for _ in 0..3 {
        let inner = p
            .sub(&target)?
            .square()?
            .sum()?
            .scale(0.5)?
            .add(&p.sin()?.sum()?.scale(0.02)?)?;
        let gradient = inner
            .gradients(std::slice::from_ref(&p), None, true)?
            .remove(0);
        if kind == "momentum" {
            (p, sgd) = f::sgd(
                &p,
                Some(&gradient),
                &sgd,
                &SgdOptions {
                    learning_rate: args[1].clone().into(),
                    weight_decay: args[2].clone().into(),
                    maximize: false,
                    momentum: Some(SgdMomentum {
                        momentum: args[3].clone().into(),
                        dampening: args[4].clone().into(),
                        nesterov: false,
                    }),
                },
            )?;
        } else {
            let options = AdamOptions {
                learning_rate: args[1].clone().into(),
                weight_decay: args[2].clone().into(),
                beta1: args[3].clone().into(),
                beta2: args[4].clone().into(),
                epsilon: args[5].clone().into(),
                amsgrad: kind == "amsgrad",
                maximize: false,
            };
            (p, adam) = if kind == "adam" {
                f::adam(&p, Some(&gradient), &adam, &options)?
            } else {
                f::adamw(&p, Some(&gradient), &adam, &options)?
            };
        }
    }
    let mut objective = p
        .sub(&Tensor::new_with_dtype(
            vec![-0.1, 0.5, 0.2],
            vec![3],
            p.dtype(),
        )?)?
        .square()?
        .sum()?;
    if kind == "momentum" {
        objective = objective.add(&sgd.momentum_buffer.unwrap().square()?.sum()?.scale(0.13)?)?;
    } else {
        objective = objective
            .add(&adam.first_moment.square()?.sum()?.scale(0.13)?)?
            .add(&adam.second_moment.square()?.sum()?.scale(0.07)?)?;
        if let Some(maximum) = adam.max_second_moment {
            objective = objective.add(&maximum.square()?.sum()?.scale(0.03)?)?;
        }
    }
    Ok((p, objective))
}
#[test]
fn multi_step_sgd_retains_first_momentum_graph_and_joint_hyper_hvp() -> Result<()> {
    check_meta("momentum")
}
#[test]
fn multi_step_adam_and_adamw_preserve_all_hyperparameter_hvp_paths() -> Result<()> {
    for kind in ["adam", "adamw", "amsgrad"] {
        check_meta(kind)?;
    }
    Ok(())
}
fn check_meta(kind: &str) -> Result<()> {
    let refs = fixture();
    for dtype in [DType::F64, DType::F32] {
        let name = format!(
            "meta.{kind}.{}",
            if dtype == DType::F64 { "f64" } else { "f32" }
        );
        let args = meta_arguments(dtype, kind)?;
        let (p, objective) = meta(&args, kind)?;
        let tolerance = if dtype == DType::F64 { 2e-9 } else { 5e-4 };
        close(&p.data(), &refs[format!("{name}.out").as_str()], tolerance);
        close(
            &objective.data(),
            &refs[format!("{name}.objective").as_str()],
            tolerance,
        );
        let gradients = objective.gradients(&args, None, true)?;
        let mut dot = Tensor::full(&[], 0.0, dtype)?;
        for (i, g) in gradients.iter().enumerate() {
            close(&g.data(), &refs[format!("{name}.g{i}").as_str()], tolerance);
            let v = Tensor::new_with_dtype(
                (0..g.numel())
                    .map(|j| 0.17 + i as f64 * 0.03 + j as f64 * 0.01)
                    .collect(),
                g.shape(),
                dtype,
            )?;
            dot = dot.add(&g.mul(&v)?.sum()?)?;
        }
        for (i, h) in dot.gradients(&args, None, false)?.iter().enumerate() {
            close(
                &h.data(),
                &refs[format!("{name}.h{i}").as_str()],
                tolerance * 2.0,
            );
        }
    }
    Ok(())
}
#[test]
fn hypergradients_match_independent_central_differences() -> Result<()> {
    for kind in ["momentum", "adam", "adamw", "amsgrad"] {
        let args = meta_arguments(DType::F64, kind)?;
        let gradients = meta(&args, kind)?.1.gradients(&args, None, false)?;
        for i in 1..args.len() {
            let epsilon = 1e-5;
            let evaluate = |offset: f64| -> Result<f64> {
                let mut changed = meta_arguments(DType::F64, kind)?;
                changed[i] = parameter(vec![args[i].item()? + offset], &[], DType::F64)?;
                meta(&changed, kind)?.1.item()
            };
            let numeric = (evaluate(epsilon)? - evaluate(-epsilon)?) / (2.0 * epsilon);
            close(&gradients[i].data(), &[numeric], 3e-6);
        }
    }
    Ok(())
}

#[test]
fn invalid_updates_never_change_inputs_and_none_gradient_keeps_state_handles() -> Result<()> {
    let p = parameter(vec![0.2, -0.7], &[2], DType::F64)?;
    let g = parameter(vec![0.4, 0.3], &[2], DType::F64)?;
    let lr = parameter(vec![0.02], &[], DType::F64)?;
    let state = AdamState::new(&p, false)?;
    let snapshots = [
        p.clone(),
        g.clone(),
        lr.clone(),
        state.first_moment.clone(),
        state.second_moment.clone(),
    ]
    .map(|t| (t.data(), t.version(), t.grad()));
    let options = AdamOptions {
        learning_rate: lr.clone().into(),
        weight_decay: 0.1.into(),
        ..Default::default()
    };
    let (unchanged, unchanged_state) = f::adamw(&p, None, &state, &options)?;
    assert_eq!(unchanged.id(), p.id());
    assert_eq!(unchanged_state.first_moment.id(), state.first_moment.id());
    assert_eq!(unchanged_state.step, 0);
    assert!(
        f::adam(
            &p,
            Some(&g),
            &state,
            &AdamOptions {
                beta1: 1.0.into(),
                ..options.clone()
            }
        )
        .is_err()
    );
    assert!(
        f::adam(
            &p,
            Some(&g),
            &state,
            &AdamOptions {
                epsilon: (-1.0).into(),
                ..options.clone()
            }
        )
        .is_err()
    );
    assert!(
        f::adam(
            &p,
            Some(&g),
            &state,
            &AdamOptions {
                amsgrad: true,
                ..options.clone()
            }
        )
        .is_err()
    );
    assert!(
        f::adam(
            &p,
            Some(&Tensor::new(vec![1.0], vec![1])?),
            &state,
            &options
        )
        .is_err()
    );
    assert!(
        f::adam(
            &p,
            Some(&g),
            &state,
            &AdamOptions {
                learning_rate: Tensor::new(vec![0.2], vec![1])?.into(),
                ..options.clone()
            }
        )
        .is_err()
    );
    let mut bad = state.clone();
    bad.second_moment = Tensor::new(vec![-1.0, 0.0], vec![2])?;
    assert!(f::adam(&p, Some(&g), &bad, &options).is_err());
    let mut exhausted = state.clone();
    exhausted.step = 1u64 << 53;
    assert!(f::adam(&p, Some(&g), &exhausted, &options).is_err());
    assert!(
        f::sgd(
            &p,
            Some(&g),
            &SgdState::default(),
            &SgdOptions {
                momentum: Some(SgdMomentum {
                    momentum: 0.0.into(),
                    nesterov: true,
                    ..Default::default()
                }),
                ..Default::default()
            }
        )
        .is_err()
    );
    let current = [
        p.clone(),
        g.clone(),
        lr,
        state.first_moment,
        state.second_moment,
    ];
    for (original, t) in snapshots.iter().zip(current) {
        assert_eq!(t.data(), original.0);
        assert_eq!(t.version(), original.1);
        assert_eq!(t.grad(), original.2);
    }
    let (aliased, _) = f::sgd(
        &p,
        Some(&p),
        &SgdState::default(),
        &SgdOptions {
            learning_rate: 0.1.into(),
            ..Default::default()
        },
    )?;
    close(&aliased.data(), &[0.18, -0.63], 1e-12);
    Ok(())
}

#[test]
fn zero_momentum_tensor_keeps_hypergradient_and_detach_is_explicit() -> Result<()> {
    let p = parameter(vec![0.5], &[1], DType::F64)?;
    let coefficient = parameter(vec![0.0], &[], DType::F64)?;
    let options = SgdOptions {
        learning_rate: 0.1.into(),
        momentum: Some(SgdMomentum {
            momentum: coefficient.clone().into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let (first, state) = f::sgd(&p, Some(&p), &SgdState::default(), &options)?;
    assert!(state.momentum_buffer.as_ref().unwrap().requires_grad());
    let detached = state.detached();
    assert!(!detached.momentum_buffer.as_ref().unwrap().requires_grad());
    let (second, _) = f::sgd(&first, Some(&first), &state, &options)?;
    close(
        &second
            .sum()?
            .gradients(&[coefficient], None, false)?
            .remove(0)
            .data(),
        &[-0.05],
        1e-12,
    );
    let adam = AdamState::new(&p, false)?;
    let (_, adam) = f::adam(&p, Some(&p), &adam, &Default::default())?;
    assert!(adam.first_moment.requires_grad());
    assert!(!adam.detached().first_moment.requires_grad());
    Ok(())
}

#[test]
fn zero_second_moment_keeps_native_sqrt_singularity_without_forward_regularization() -> Result<()> {
    let p = parameter(vec![1.0], &[1], DType::F64)?;
    let gradient = parameter(vec![0.0], &[1], DType::F64)?;
    let state = AdamState::new(&p, false)?;
    let (out, _) = f::adam(&p, Some(&gradient), &state, &Default::default())?;
    close(&out.data(), &[1.0], 0.0);
    assert!(
        out.sum()?
            .gradients(std::slice::from_ref(&gradient), None, false)?
            .remove(0)
            .data()[0]
            .is_nan()
    );
    let (undefined, _) = f::adam(
        &p,
        Some(&gradient),
        &state,
        &AdamOptions {
            epsilon: 0.0.into(),
            ..Default::default()
        },
    )?;
    assert!(undefined.data()[0].is_nan());
    Ok(())
}

#[test]
fn warm_tensor_states_remain_differentiable_and_noncontiguous_parameters_work() -> Result<()> {
    let refs = fixture();
    let args = [
        vec![0.3, -0.7],
        vec![0.4, -0.2],
        vec![0.1, -0.05],
        vec![0.2, 0.4],
        vec![0.25, 0.5],
    ]
    .into_iter()
    .map(|data| parameter(data, &[2], DType::F64))
    .collect::<Result<Vec<_>>>()?;
    let state = AdamState {
        step: 7,
        first_moment: args[2].clone(),
        second_moment: args[3].clone(),
        max_second_moment: Some(args[4].clone()),
    };
    let (out, state) = f::adam(
        &args[0],
        Some(&args[1]),
        &state,
        &AdamOptions {
            learning_rate: 0.03.into(),
            weight_decay: 0.07.into(),
            beta1: 0.7.into(),
            beta2: 0.86.into(),
            epsilon: 0.04.into(),
            amsgrad: true,
            maximize: false,
        },
    )?;
    let objective = out
        .square()?
        .sum()?
        .add(&state.first_moment.square()?.sum()?.scale(0.13)?)?
        .add(&state.second_moment.square()?.sum()?.scale(0.07)?)?
        .add(
            &state
                .max_second_moment
                .unwrap()
                .square()?
                .sum()?
                .scale(0.03)?,
        )?;
    close(&out.data(), &refs["warm.out"], 1e-12);
    close(&objective.data(), &refs["warm.objective"], 1e-12);
    let gradients = objective.gradients(&args, None, true)?;
    let mut dot = Tensor::full(&[], 0.0, DType::F64)?;
    for (i, g) in gradients.iter().enumerate() {
        close(&g.data(), &refs[format!("warm.g{i}").as_str()], 1e-11);
        let direction = Tensor::new(
            (0..g.numel())
                .map(|j| 0.17 + i as f64 * 0.03 + j as f64 * 0.01)
                .collect(),
            g.shape(),
        )?;
        dot = dot.add(&g.mul(&direction)?.sum()?)?;
    }
    for (i, h) in dot.gradients(&args, None, false)?.iter().enumerate() {
        close(&h.data(), &refs[format!("warm.h{i}").as_str()], 1e-10);
    }
    let original = parameter(vec![0.1, 0.2, 0.3, 0.4], &[2, 2], DType::F64)?;
    let strided = original.transpose(0, 1)?;
    assert!(!strided.is_contiguous());
    let (out, _) = f::sgd(
        &strided,
        Some(&strided.square()?),
        &Default::default(),
        &SgdOptions {
            learning_rate: 0.1.into(),
            ..Default::default()
        },
    )?;
    let derivative = out.sum()?.gradients(&[original], None, false)?.remove(0);
    close(&derivative.data(), &[0.98, 0.96, 0.94, 0.92], 1e-12);
    Ok(())
}

#[test]
fn pure_updates_compose_with_vmap_and_accept_empty_parameter_shapes() -> Result<()> {
    let inputs = parameter(vec![0.2, -0.1, 0.5, 0.4], &[2, 2], DType::F64)?;
    let mapped = func::vmap(
        |values| {
            let g = values[0].square()?;
            Ok(f::sgd(
                &values[0],
                Some(&g),
                &SgdState::default(),
                &SgdOptions {
                    learning_rate: 0.2.into(),
                    ..Default::default()
                },
            )?
            .0)
        },
        std::slice::from_ref(&inputs),
        &[Some(0)],
        0,
    )?;
    close(
        &mapped.data(),
        &inputs
            .data()
            .into_iter()
            .map(|v| v - 0.2 * v * v)
            .collect::<Vec<_>>(),
        1e-12,
    );
    let zero = parameter(vec![], &[4, 0], DType::F32)?;
    let (empty, state) = f::adamw(
        &zero,
        Some(&zero),
        &AdamState::new(&zero, true)?,
        &AdamOptions {
            amsgrad: true,
            ..AdamOptions::adamw()
        },
    )?;
    assert_eq!(empty.shape(), vec![4, 0]);
    assert_eq!(state.step, 1);
    assert!(
        f::sgd(
            &zero.to_dtype(DType::F16)?,
            None,
            &Default::default(),
            &Default::default()
        )
        .is_err()
    );
    let invalid_beta = AdamOptions {
        beta2: HyperParameter::Value(1.0 - 1e-10),
        ..Default::default()
    };
    assert!(f::adam(&zero, None, &AdamState::new(&zero, false)?, &invalid_beta).is_err());
    Ok(())
}
