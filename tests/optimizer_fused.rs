use xiyiml::{
    DType, Result, Tensor, cpu,
    optim::{Adam, AdamConfig, Optimizer, ParameterGroup, Sgd, SgdConfig},
};

fn leaf(dtype: DType, n: usize) -> Result<Tensor> {
    let p = Tensor::full(&[n], 0.125, dtype)?;
    p.set_requires_grad(true)?;
    Ok(p)
}

#[test]
fn plain_sgd_preserves_signed_zero_with_either_sign_of_zero_decay() -> Result<()> {
    let weights = [0., -0., 0., -0., -0.5, 0.5];
    let grad = [0., 0., -0., -0., -0., 0.];
    for dtype in [DType::F32, DType::F64] {
        for weight_decay in [0., -0.] {
            let p = Tensor::new_with_dtype(weights.to_vec(), [weights.len()], dtype)?;
            p.set_requires_grad(true)?;
            p.set_grad(grad.to_vec())?;
            let mut optimizer = Sgd::with_config(
                vec![p.clone()],
                SgdConfig {
                    learning_rate: 0.25,
                    weight_decay,
                    ..Default::default()
                },
            )?;
            optimizer.step()?;
            for ((w, g), result) in weights.into_iter().zip(grad).zip(p.data()) {
                let expected = w - 0.25 * (g + weight_decay * w);
                assert_eq!(result.to_bits(), expected.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn odd_parallel_blocks_match_serial_adam_and_reject_last_lane_overflow() -> Result<()> {
    let old_threads = cpu::num_threads();
    let n = 3 * 131_072 + 5;
    for (dtype, amsgrad) in [(DType::F32, true), (DType::F64, false)] {
        let make = || -> Result<_> {
            let p = leaf(dtype, n)?;
            let q = leaf(dtype, 1)?;
            q.set_grad(vec![0.5])?;
            let opt = Adam::with_config(
                vec![q.clone(), p.clone()],
                AdamConfig {
                    amsgrad,
                    decoupled_weight_decay: !amsgrad,
                    weight_decay: 0.005,
                    ..Default::default()
                },
            )?;
            Ok((q, p, opt))
        };
        let (_, reference, mut serial) = make()?;
        let (q, p, mut parallel) = make()?;
        for t in 0..3 {
            let g: Vec<_> = (0..n).map(|j| ((j + t) % 31) as f64 / 7. - 2.).collect();
            reference.set_grad(g.clone())?;
            p.set_grad(g)?;
            cpu::set_num_threads(1)?;
            serial.step()?;
            cpu::set_num_threads(4)?;
            parallel.step()?;
        }
        assert_eq!(reference.data(), p.data());
        let state = serial.state_dict();
        assert_eq!(state, parallel.state_dict());
        let versions = (q.version(), p.version());
        let mut g = vec![1.; n];
        g[n - 1] = f64::MAX;
        p.set_grad(g)?;
        assert!(parallel.step().is_err());
        assert_eq!(versions, (q.version(), p.version()));
        assert_eq!(state, parallel.state_dict());
        assert_eq!(reference.data(), p.data());
    }
    cpu::set_num_threads(old_threads.min(256))?;
    Ok(())
}

#[test]
fn cached_sgd_keeps_aliases_atomic_across_failure_and_retry() -> Result<()> {
    let n = 4097;
    for momentum in [0., 0.75] {
        let p = leaf(DType::F32, n + 1)?;
        let tail = p.narrow(0, 1, n)?.detach();
        tail.set_requires_grad(true)?;
        let mut opt = Sgd::with_config(
            vec![p.clone(), tail.clone()],
            SgdConfig {
                learning_rate: 0.25,
                momentum,
                nesterov: momentum > 0.,
                ..Default::default()
            },
        )?;
        p.set_grad(vec![1.; n + 1])?;
        let (mut first, mut rest) = (0.125, 0.125);
        let mut velocity = 0.;
        for step in 0..4 {
            if step == 2 {
                let state = opt.state_dict();
                let version = p.version();
                tail.set_grad(vec![1e40; n])?;
                assert!(opt.step().is_err());
                assert_eq!(opt.state_dict(), state);
                assert_eq!(version, p.version());
            }
            tail.set_grad(vec![-1.; n])?;
            opt.step()?;
            velocity = momentum * velocity + 1.;
            first -= 0.25 * (1. + momentum * velocity);
            rest += 0.25 * (1. + momentum * velocity);
            assert_eq!(p.data()[0], first);
            assert_eq!(tail.data(), vec![rest; n]);
        }
    }
    Ok(())
}

#[test]
fn varying_adam_ages_and_skips_match_individual_optimizers() -> Result<()> {
    let config = AdamConfig {
        amsgrad: true,
        weight_decay: 0.125,
        ..Default::default()
    };
    let params: Vec<_> = (0..25)
        .map(|i| leaf([DType::F32, DType::F64, DType::BF16][i % 3], i % 6))
        .collect::<Result<_>>()?;
    let mut grouped = Adam::with_config(params.clone(), config.clone())?;
    let mut references: Vec<_> = params
        .iter()
        .map(|p| Adam::with_config(vec![leaf(p.dtype(), p.numel())?], config.clone()))
        .collect::<Result<_>>()?;
    for t in 0..6 {
        grouped.zero_grad();
        for (i, (p, reference)) in params.iter().zip(&mut references).enumerate() {
            reference.zero_grad();
            if (i / 3 + t) % 4 != 1 {
                let grad = vec![(i + t) as f64 * 0.0625 - 0.25; p.numel()];
                p.set_grad(grad.clone())?;
                reference.parameters()[0].set_grad(grad)?;
            }
            reference.step()?;
        }
        grouped.step()?;
        let state = grouped.state_dict();
        for (i, reference) in references.iter().enumerate() {
            let expected = reference.state_dict();
            assert_eq!(params[i].data(), reference.parameters()[0].data());
            assert_eq!(state.parameter_steps[i], expected.parameter_steps[0]);
            assert_eq!(state.first_moments[i], expected.first_moments[0]);
            assert_eq!(state.second_moments[i], expected.second_moments[0]);
            assert_eq!(state.extra_moments[i], expected.extra_moments[0]);
        }
    }
    Ok(())
}

#[test]
fn warm_sgd_slots_survive_added_groups_and_momentum_pause() -> Result<()> {
    let p = leaf(DType::F32, 5)?;
    let q = leaf(DType::F64, 3)?;
    let mut opt = Sgd::new(vec![p.clone()], 0.25)?;
    p.set_grad(vec![1.; 5])?;
    opt.apply_group_hyperparameters(&[0.25], Some(&[0.5]))?;
    opt.step()?;
    opt.step()?;
    assert_eq!(opt.state_dict().first_moments[0], vec![1.5; 5]);
    opt.add_param_group(ParameterGroup::new(vec![q.clone()], 0.5, 0.)?)?;
    q.set_grad(vec![2.; 3])?;
    opt.apply_group_hyperparameters(&[0.25, 0.5], Some(&[0., 0.25]))?;
    opt.step()?;
    let state = opt.state_dict();
    assert_eq!(state.first_moments, [vec![1.5; 5], vec![2.; 3]]);
    p.set_grad(vec![f64::INFINITY; 5])?;
    assert!(opt.step().is_err());
    assert_eq!(opt.state_dict(), state);
    p.zero_grad();
    opt.step()?;
    assert_eq!(opt.state_dict().parameter_steps, [3, 2]);
    opt.apply_group_hyperparameters(&[0.25, 0.5], Some(&[0.5, 0.]))?;
    p.set_grad(vec![1.; 5])?;
    opt.step()?;
    assert_eq!(
        opt.state_dict().first_moments,
        [vec![1.75; 5], vec![2.5; 3]]
    );
    Ok(())
}
