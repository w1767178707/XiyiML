use xiyiml::{
    DType, Result, Tensor,
    optim::{Adam, AdamConfig, Optimizer, ParameterGroup},
};

fn parameter(values: &[f64], dtype: DType) -> Result<Tensor> {
    let p = Tensor::new_with_dtype(values.to_vec(), vec![values.len()], dtype)?;
    p.set_requires_grad(true)?;
    Ok(p)
}

#[test]
fn grouped_adam_matches_scalar_trajectory_with_independent_ages_and_beta_changes() -> Result<()> {
    for (decoupled, amsgrad) in [(false, false), (true, false), (false, true), (true, true)] {
        for dtype in [DType::F64, DType::F32, DType::BF16, DType::F16] {
            let params = [
                parameter(&[1.25, -0.375, 0.0], dtype)?,
                parameter(&[-0.25, 0.5, 2.0], dtype)?,
            ];
            let mut opt = Adam::with_groups(
                vec![
                    ParameterGroup::new(vec![params[0].clone()], 0.03125, 0.125)?,
                    ParameterGroup::new(vec![params[1].clone()], 0.015625, 0.25)?,
                ],
                AdamConfig {
                    beta2: 0.875,
                    epsilon: 0.00001,
                    decoupled_weight_decay: decoupled,
                    amsgrad,
                    ..Default::default()
                },
            )?;
            let mut values: Vec<_> = params.iter().map(Tensor::data).collect();
            let mut m = [[0.0; 3]; 2];
            let mut v = [[0.0; 3]; 2];
            let mut vmax = [[0.0_f64; 3]; 2];
            let mut steps = [0; 2];
            for time in 0..7 {
                let betas = [if time < 4 { 0.85_f64 } else { 0.0 }, 0.91];
                let rates = [0.03125, 0.015625];
                opt.apply_group_hyperparameters(&rates, Some(&betas))?;
                opt.zero_grad();
                for i in 0..2 {
                    if (time + i) % 4 == 1 {
                        continue;
                    }
                    steps[i] += 1;
                    let raw: Vec<_> = (0..3)
                        .map(|j| ((i + 1) * (j + 1) * (time + 3) % 13) as f64 / 16.0 - 0.375)
                        .collect();
                    params[i].set_grad(raw.clone())?;
                    let wd = [0.125, 0.25][i];
                    for (j, &raw) in raw.iter().enumerate() {
                        let value = values[i][j];
                        let g = if decoupled { raw } else { raw + wd * value };
                        let base = if decoupled {
                            value * (1. - rates[i] * wd)
                        } else {
                            value
                        };
                        m[i][j] = betas[i] * m[i][j] + (1. - betas[i]) * g;
                        v[i][j] = 0.875 * v[i][j] + (1. - 0.875) * g * g;
                        vmax[i][j] = vmax[i][j].max(v[i][j]);
                        let second = if amsgrad { vmax[i][j] } else { v[i][j] };
                        let variance = second / (1. - 0.875_f64.powf(steps[i] as f64));
                        let mean = m[i][j] / (1. - betas[i].powf(steps[i] as f64));
                        values[i][j] = base - rates[i] * mean / (variance.sqrt() + 0.00001);
                    }
                    values[i] = Tensor::new_with_dtype(values[i].clone(), vec![3], dtype)?.data();
                }
                opt.step()?;
                let state = opt.state_dict();
                assert_eq!(state.parameter_steps, steps);
                for i in 0..2 {
                    assert_eq!(params[i].data(), values[i]);
                    assert_eq!(state.first_moments[i], m[i]);
                    assert_eq!(state.second_moments[i], v[i]);
                    if amsgrad {
                        assert_eq!(state.extra_moments[i], vmax[i]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn legacy_state_resumes_and_late_overflow_preserves_all_candidates() -> Result<()> {
    let p = parameter(&[0.25], DType::F64)?;
    let q = parameter(&[0.5], DType::F64)?;
    let mut opt = Adam::adamw(vec![p.clone(), q.clone()], 0.003, 0.02)?;
    p.set_grad(vec![0.125])?;
    opt.step()?;
    let mut state = opt.state_dict();
    state.config.truncate(5);
    let a = parameter(&p.data(), DType::F64)?;
    let b = parameter(&q.data(), DType::F64)?;
    let mut restored = Adam::new(vec![a.clone(), b.clone()], 0.1)?;
    restored.load_state_dict(&state)?;
    for (left, right, g) in [(&p, &a, -0.75), (&q, &b, 0.125)] {
        left.set_grad(vec![g])?;
        right.set_grad(vec![g])?;
    }
    opt.step()?;
    restored.step()?;
    assert_eq!(p.data(), a.data());
    assert_eq!(q.data(), b.data());
    assert_eq!(
        opt.state_dict().second_moments,
        restored.state_dict().second_moments
    );
    let state = restored.state_dict();
    let (av, bv) = (a.version(), b.version());
    b.set_grad(vec![f64::MAX])?;
    assert!(restored.step().is_err());
    assert_eq!(restored.state_dict(), state);
    assert_eq!((a.version(), b.version()), (av, bv));
    Ok(())
}
