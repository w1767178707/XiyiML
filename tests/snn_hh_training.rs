use xiyiml::{
    DType, Result, Tensor, no_grad,
    optim::{Optimizer, Sgd},
    snn::{HhConfig, HhReadout, Model, Neuron, Solver, SpikingCell, Surrogate, TrainableHh},
};

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol * (1. + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn channel_gradients_match_numerical_derivatives_for_each_integrator() -> Result<()> {
    let input = Tensor::new(vec![10., 2.5, 12., -1., 11., 7., 8., 6.], [4, 2])?;
    let log = [0.1, -0.05, 0.3];
    for solver in [Solver::Euler, Solver::Midpoint, Solver::Rk4] {
        let model = HhConfig {
            capacitance: 1.2,
            rate_scale: 1.75,
            ..Default::default()
        };
        let cell = Neuron::hodgkin_huxley(model)?.with_solver(solver, 2)?;
        let objective = |g: &Tensor| -> Result<Tensor> {
            let (_, [v, m, h, n]) = cell.hh_trace_with_log_gains(&input, None, g)?;
            v.add(&m)?.add(&h)?.add(&n)?.sum()
        };
        let gains = Tensor::parameter(log.to_vec(), [3])?;
        objective(&gains)?.backward()?;
        let dx = gains.grad().unwrap();
        let eps = 1e-5;
        for j in 0..3 {
            let f = |shift| {
                let mut shifted = log;
                shifted[j] += shift;
                objective(&Tensor::new(shifted.to_vec(), [3])?)?.item()
            };
            let fd = (f(eps)? - f(-eps)?) / (2. * eps);
            close(&dx[j..=j], &[fd], 1e-7);
        }
    }
    Ok(())
}

#[test]
fn spike_and_voltage_loss_crosses_chunk_boundary_and_matches_symbolic_replay() -> Result<()> {
    let hh = Neuron::hodgkin_huxley(HhConfig {
        threshold: -64.6,
        ..Default::default()
    })?
    .with_solver(Solver::Rk4, 2)?
    .with_surrogate(Surrogate::ATan { alpha: 0.2 })?;
    let input = Tensor::parameter(vec![10., 11., 12.], [3])?;
    let gains = Tensor::parameter(vec![0.03, -0.1, 0.2], [3])?;
    let mut start = hh.model().initial().map(Tensor::scalar);
    start[0] = Tensor::parameter(vec![-65.], [])?;
    let parents = [input.clone(), gains.clone(), start[0].clone()];
    let (spikes, end) = hh.hh_with_log_gains(&input, Some(&start), &gains)?;
    assert_eq!(spikes.sum()?.item()?, 1.);
    let loss = spikes.sum()?.add(&end[0])?.add(&end[1])?;
    let plain = loss.gradients(&parents, None, false)?;
    let graph = loss.gradients(&parents, None, true)?;
    let (a, mid) = hh.hh_with_log_gains(&input.narrow(0, 0, 1)?, Some(&start), &gains)?;
    let (b, last) = hh.hh_with_log_gains(&input.narrow(0, 1, 2)?, Some(&mid), &gains)?;
    let split = a
        .sum()?
        .add(&b.sum()?)?
        .add(&last[0])?
        .add(&last[1])?
        .gradients(&parents, None, false)?;
    for ((num, sym), part) in plain.iter().zip(graph).zip(split) {
        close(&num.data(), &sym.data(), 1e-10);
        close(&num.data(), &part.data(), 1e-10);
    }
    assert!(hh.state().is_none());
    Ok(())
}

#[test]
fn train_log_gains_from_voltage_and_check_curvature() -> Result<()> {
    let cell = Neuron::hodgkin_huxley(HhConfig::default())?;
    let input = Tensor::full(&[5, 2], 10., DType::F64)?;
    let target = cell.multi_step_trace(&input, None)?.1[0].clone();
    let params = Tensor::parameter(vec![0.2, -0.1, 0.3], [3])?;
    let loss = |g: &Tensor| -> Result<Tensor> {
        let residual = cell.hh_trace_with_log_gains(&input, None, g)?.1[0].sub(&target)?;
        residual.mul(&residual)?.mean()
    };
    let parents = std::slice::from_ref(&params);
    let d = loss(&params)?.gradients(parents, None, true)?.remove(0);
    let dd = d.sum()?.gradients(parents, None, false)?.remove(0);
    let grad = |step| -> Result<Vec<f64>> {
        let p = Tensor::parameter(params.data().iter().map(|x| x + step).collect(), [3])?;
        loss(&p)?.backward()?;
        Ok(p.grad().unwrap())
    };
    let eps = 1e-5;
    let reference: Vec<_> = grad(eps)?
        .iter()
        .zip(grad(-eps)?)
        .map(|(a, b)| (a - b) / (2. * eps))
        .collect();
    close(&dd.data(), &reference, 1e-7);
    let before = no_grad(|| loss(&params))?.item()?;
    let mut opt = Sgd::new(vec![params.clone()], 0.5)?;
    for _ in 0..6 {
        opt.zero_grad();
        loss(&params)?.backward()?;
        opt.step()?;
    }
    assert!(no_grad(|| loss(&params))?.item()? < before);
    Ok(())
}

#[test]
fn gain_checks_and_disabled_channels() -> Result<()> {
    let cell = Neuron::hodgkin_huxley(HhConfig {
        g_na: 0.,
        ..Default::default()
    })?;
    let x = Tensor::ones(&[5, 2])?.transpose(0, 1)?;
    for bad in [
        Tensor::zeros(&[2])?,
        Tensor::zeros(&[3, 1])?,
        Tensor::zeros(&[3])?.to_dtype(DType::F32)?,
        Tensor::new(vec![f64::INFINITY, 0., 1.], [3])?,
        Tensor::new(vec![0., 1e4, 1.], [3])?,
        Tensor::new(vec![0., 1., f64::NAN], [3])?,
    ] {
        assert!(cell.hh_with_log_gains(&x, None, &bad).is_err());
    }
    let gains = Tensor::parameter(vec![0.; 3], [3])?;
    let (s, y) = cell.hh_trace_with_log_gains(&x, None, &gains)?;
    let (s0, y0) = cell.multi_step_trace(&x, None)?;
    assert_eq!(s.data(), s0.data());
    for (actual, expected) in y.iter().zip(y0) {
        assert_eq!(actual.data(), expected.data());
    }
    y[0].sum()?.backward()?;
    assert_eq!(gains.grad().unwrap()[0], 0.);
    Ok(())
}

#[test]
fn single_readout_matches_full_trace_through_second_order() -> Result<()> {
    for mode in [HhReadout::Voltage, HhReadout::Spikes] {
        let hh = Neuron::hodgkin_huxley(HhConfig {
            threshold: -64.6,
            ..Default::default()
        })?
        .with_solver(Solver::Midpoint, 2)?;
        let layer = TrainableHh::new(hh, mode, DType::F64)?;
        let x = Tensor::parameter(vec![10., 11., 12., 8.], [2, 1, 2])?;
        let gains = layer.log_gains();
        gains.assign(&[-0.02, 0.03, 0.1])?;
        let (spikes, [v, ..]) = layer.cell().hh_trace_with_log_gains(&x, None, gains)?;
        let expected = if mode == HhReadout::Spikes { spikes } else { v };
        let actual = layer.forward_sequence(&x, None)?;
        assert_eq!(actual.shape(), x.shape());
        assert_eq!(actual.data(), expected.data());
        let parents = [x.clone(), gains.clone()];
        let loss = actual.sum()?;
        let grads = loss.gradients(&parents, None, false)?;
        let symbolic = loss.gradients(&parents, None, true)?;
        let reference = expected.sum()?.gradients(&parents, None, true)?;
        for i in 0..2 {
            close(&grads[i].data(), &reference[i].data(), 1e-10);
            close(&symbolic[i].data(), &grads[i].data(), 1e-10);
        }
        let second = |g: &Tensor| g.sum()?.gradients(&parents, None, false);
        for (a, b) in second(&symbolic[1])?.iter().zip(second(&reference[1])?) {
            close(&a.data(), &b.data(), 1e-10);
        }
    }
    Ok(())
}

#[test]
fn wide_batch_matches_serial_lanes_including_the_last_partial_stripe() -> Result<()> {
    let hh = Neuron::hodgkin_huxley(HhConfig::default())?
        .with_solver(Solver::Midpoint, 2)?
        .with_surrogate(Surrogate::ATan { alpha: 0.5 })?;
    let steps = 68;
    let width = 133;
    let drive = Tensor::new(
        (0..steps * width)
            .map(|j| 10. + (j % 17) as f64 / 10.)
            .collect(),
        [steps, width],
    )?;
    let gains = Tensor::parameter(vec![0.02, -0.01, 0.04], [3])?;
    let run = |x: &Tensor| -> Result<_> {
        x.set_requires_grad(true)?;
        let (spikes, [v, _, _, n]) = hh.hh_trace_with_log_gains(x, None, &gains)?;
        let loss = spikes.sum()?.add(&v.sum()?)?.add(&n.sum()?)?;
        let grad = loss.gradients(&[x.clone(), gains.clone()], None, false)?;
        Ok((v.data(), grad[0].data(), grad[1].data()))
    };
    let (v, dx, dg) = run(&drive)?;
    let mut sum = [0.; 3];
    for i in 0..width {
        let (row, drow, gain) = run(&drive.select(1, i as isize)?.detach())?;
        for t in 0..steps {
            assert_eq!(row[t], v[t * width + i]);
            assert_eq!(drow[t], dx[t * width + i]);
        }
        for (total, delta) in sum.iter_mut().zip(gain) {
            *total += delta;
        }
    }
    close(&dg, &sum, 1e-10);
    Ok(())
}
