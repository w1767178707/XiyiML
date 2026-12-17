use xiyiml::{
    Result, Tensor, no_grad,
    optim::{Adam, Optimizer, Sgd, SgdConfig},
    snn::{
        Neuron,
        online::{Fptt, Pass, tbptt},
    },
};

fn close(xs: &[f64], ys: &[f64]) {
    assert_eq!(xs.len(), ys.len());
    for (x, y) in xs.iter().zip(ys) {
        assert!((x - y).abs() < 2e-12, "{x} differs from {y}");
    }
}

#[test]
fn online_trajectories_match_float64_torch_sgd() -> Result<()> {
    // Independent PyTorch CPU run. h = 0.5*h + w*x, per-frame mean squared error.
    let x = Tensor::new(vec![1., 2., 0.5, -1., 3., 1., -2., 1., 0.25, 2.], [5, 2])?;
    let y = Tensor::new(vec![1., 1., 0.5, 0., 1., -1., -2., 0., 0., 1.], [5, 2])?;
    for online in [true, false] {
        let w = Tensor::parameter(vec![0.3, -0.2], [2])?;
        let mut opt = Sgd::new(vec![w.clone()], 0.1)?;
        let mut state = None;
        let step =
            |x: &Tensor, target: &Tensor, state: Option<&Tensor>| -> Result<(Tensor, Tensor)> {
                let prev = state.cloned().unwrap_or(Tensor::zeros(&[2])?);
                let h = prev.scale(0.5)?.add(&x.mul(&w)?)?;
                Ok((h.sub(target)?.square()?.mean()?, h))
            };
        if online {
            let mut f = Fptt::new(&opt, 0.25)?;
            let mut passes = [0; 2];
            let losses = f.train(&mut opt, &x, &y, &mut state, |x, y, s, p| {
                passes[usize::from(p == Pass::Probe)] += 1;
                step(x, y, s)
            })?;
            assert_eq!(passes, [5, 4]);
            close(
                &losses,
                &[
                    1.225,
                    0.0528125,
                    0.45955922070312494,
                    2.131747465448303,
                    0.5499931036760928,
                ],
            );
            close(&w.data(), &[0.6847596946716308, 0.20028240081787108]);
            close(
                &state.as_ref().unwrap().data(),
                &[0.20955671691894523, -0.027653730468750096],
            );
            close(
                &f.running_average()[0].data(),
                &[1.5278390197753913, -0.4614184912109372],
            );
        } else {
            let losses = tbptt(&mut opt, &x, &y, &mut state, 2, step)?;
            close(
                &losses,
                &[
                    1.225,
                    0.02,
                    0.45891249999999995,
                    1.8138031249999997,
                    0.7765362589111329,
                ],
            );
            close(&w.data(), &[0.363751171875, 0.14884999999999998]);
            close(
                &state.as_ref().unwrap().data(),
                &[0.04245312499999998, -0.24550000000000005],
            );
        }
        assert!(!state.unwrap().requires_grad());
        assert!(w.grad().is_none());
    }
    Ok(())
}

#[test]
fn failed_probe_rolls_back_adam_state_and_stream() -> Result<()> {
    let w = Tensor::parameter(vec![0.7], [])?;
    let mut opt = Adam::new(vec![w.clone()], 0.1)?;
    let initial = opt.state_dict();
    let mut f = Fptt::new(&opt, 0.5)?;
    let x = Tensor::ones(&[3])?;
    let mut state = Some(Tensor::scalar(1.));
    let result = f.train(&mut opt, &x, &x, &mut state, |v, _, s, pass| {
        let h = s.unwrap().add(&v.mul(&w)?)?;
        let loss = if pass == Pass::Train {
            h.square()?
        } else {
            h.scale(f64::NAN)?
        };
        Ok((loss, h))
    });
    assert!(result.is_err());
    assert_eq!(initial, opt.state_dict());
    assert_eq!(w.item()?, 0.7);
    assert_eq!(state.unwrap().item()?, 1.);
    assert_eq!(f.running_average()[0].item()?, 0.7);
    assert!(Fptt::new(&opt, 0.).is_err());
    assert!(Fptt::new(&opt, f64::NAN).is_err());
    let mut state = None;
    let bad = |_: &Tensor, _: &Tensor, _: Option<&()>| Ok((w.sub(&w)?.sqrt()?, ()));
    assert!(tbptt(&mut opt, &x, &x, &mut state, 2, bad).is_err());
    assert!(tbptt(&mut opt, &x, &x, &mut state, 0, bad).is_err());
    assert!(no_grad(|| tbptt(&mut opt, &x, &x, &mut state, 1, bad)).is_err());
    assert!(state.is_none());
    assert_eq!(initial, opt.state_dict());
    Ok(())
}

#[test]
fn probe_with_finite_loss_and_bad_gradient_restores_warm_optimizer() -> Result<()> {
    for sliced in [false, true] {
        let full = Tensor::from_f32_values(vec![1., 2., 3., 4., 5.], vec![5])?;
        let w = if sliced {
            full.narrow(0, 1, 3)?.detach()
        } else {
            full.clone()
        };
        w.set_requires_grad(true)?;
        let mut opt = Sgd::with_config(
            vec![w.clone()],
            SgdConfig {
                momentum: 0.87,
                weight_decay: 0.02,
                nesterov: true,
                ..SgdConfig::default()
            },
        )?;
        let mut online = Fptt::new(&opt, 0.3)?;
        let x = Tensor::ones(&[3])?;
        let fit = |_: &Tensor, _: &Tensor, _: Option<&()>, _: Pass| Ok((w.square()?.sum()?, ()));
        online.train(&mut opt, &x, &x, &mut None, fit)?;
        let before = full.data();
        let average = online.running_average()[0].data();
        let moments = opt.state_dict();
        let mut state = None;
        let result = online.train(&mut opt, &x, &x, &mut state, |_, _, _, pass| {
            let loss = if pass == Pass::Train {
                w.square()?.sum()?
            } else {
                assert_ne!(full.data(), before);
                w.sub(&w.detach())?.sqrt()?.sum()?
            };
            Ok((loss, ()))
        });
        assert!(result.is_err());
        assert_eq!(full.data(), before);
        assert_eq!(opt.state_dict(), moments);
        assert_eq!(online.running_average()[0].data(), average);
        assert!(state.is_none() && w.grad().is_none());
        online.train(&mut opt, &x, &x, &mut state, fit)?;
        assert_eq!(opt.state_dict().step, moments.step + 3);
    }
    Ok(())
}

#[test]
fn explicit_spike_state_advances_once_per_frame() -> Result<()> {
    let w = Tensor::parameter(vec![0.3], [])?;
    let mut opt = Sgd::new(vec![w.clone()], 0.01)?;
    let neuron = Neuron::pif(Default::default())?;
    let x = Tensor::ones(&[4])?;
    let mut expected = Vec::new();
    let mut state = None;
    Fptt::new(&opt, 0.25)?.train(&mut opt, &x, &x, &mut state, |x, y, s, pass| {
        let drive = x.mul(&w)?;
        if pass == Pass::Train {
            expected.push(drive.item()?);
        }
        let (event, next) = neuron.single_step_with_state(&drive, s)?;
        Ok((event.sub(y)?.square()?, next))
    })?;
    let (_, actual) = neuron.multi_step_with_state(&Tensor::new(expected, [4])?, None)?;
    for (a, b) in actual.iter().zip(state.unwrap()) {
        assert_eq!(a.data(), b.data());
        assert!(!b.requires_grad());
    }
    assert!(neuron.state().is_none());
    Ok(())
}

#[test]
fn disconnected_fptt_loss_or_probe_cannot_hide_behind_regularization() -> Result<()> {
    for fail in [Pass::Train, Pass::Probe] {
        let w = Tensor::parameter(vec![0.7], [])?;
        let unrelated = Tensor::parameter(vec![1.], [])?;
        let mut opt = Adam::new(vec![w.clone()], 0.01)?;
        let initial = opt.state_dict();
        let mut f = Fptt::new(&opt, 0.5)?;
        let x = Tensor::ones(&[2])?;
        let mut state = None;
        let result = f.train(&mut opt, &x, &x, &mut state, |_, _, _, pass| {
            let loss = if fail == pass {
                unrelated.square()?
            } else {
                w.square()?
            };
            Ok((loss, ()))
        });
        assert!(result.is_err());
        assert!(state.is_none());
        assert_eq!(initial, opt.state_dict());
        assert_eq!(w.item()?, 0.7);
    }
    Ok(())
}

#[test]
fn fptt_f32_retains_tensor_rounding_and_disconnected_penalties() -> Result<()> {
    fn vector(step: usize) -> Result<Tensor> {
        Tensor::from_f32_values(
            (0..19)
                .map(|i| ((i * 83 + step * 11) % 73) as f32 / 37. - 0.87)
                .collect(),
            vec![19],
        )
    }
    let params = vec![vector(0)?, vector(1)?];
    let mut expected = params.iter().map(Tensor::copy).collect::<Vec<_>>();
    let mut averages = expected.iter().map(Tensor::copy).collect::<Vec<_>>();
    for p in &params {
        p.set_requires_grad(true)?;
    }
    let mut opt = Sgd::new(params.clone(), 0.03125)?;
    let alpha = 0.37;
    let mut online = Fptt::new(&opt, alpha)?;
    let x = Tensor::from_f32_values(vec![1., 2., 3., 4., 5.], vec![5, 1])?;
    online.train(&mut opt, &x, &x, &mut None, |v, _, _, pass| {
        let i = v.item()? as usize;
        let seed = vector(i + usize::from(pass == Pass::Probe))?;
        Ok((params[i % 2].mul(&seed)?.sum()?, ()))
    })?;
    let mut prev: Option<Vec<Tensor>> = None;
    for i in 1..=5 {
        let mut probes = Vec::new();
        for j in 0..2 {
            let center = match &prev {
                Some(v) => averages[j].add(&v[j].scale(0.5 / alpha)?)?,
                None => averages[j].clone(),
            };
            let penalty = expected[j].sub(&center)?.scale(alpha / 19.)?;
            let grad = if i % 2 == j {
                vector(i)?.add(&penalty)?
            } else {
                penalty
            };
            expected[j] = expected[j].sub(&grad.scale(0.03125)?)?;
            if i < 5 {
                let probe = if i % 2 == j {
                    vector(i + 1)?
                } else {
                    vector(i)?.scale(0.)?
                };
                averages[j] = expected[j]
                    .add(&averages[j])?
                    .scale(0.5)?
                    .sub(&probe.scale(0.5 / alpha)?)?;
                probes.push(probe);
            }
        }
        prev = Some(probes);
    }
    for j in 0..2 {
        assert_eq!(params[j].data(), expected[j].data());
        assert_eq!(online.running_average()[j].data(), averages[j].data());
    }
    Ok(())
}
