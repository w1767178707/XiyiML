use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{Neuron, NeuronConfig, Reset, Surrogate},
};

#[test]
fn hard_reset_saved_potentials_and_gradients_match_scalar_recurrence() -> Result<()> {
    let (steps, batch, features) = (13, 3, 37);
    let width = batch * features;
    let x = Tensor::from_f32_values(
        (0..steps * width)
            .map(|i| ((i * 37 + 3) % 97) as f32 / 53. - 0.29)
            .collect(),
        vec![steps, features, batch],
    )?
    .transpose(1, 2)?;
    let initial = Tensor::from_f32_values(
        (0..width)
            .map(|i| ((i * 19 + 5) % 71) as f32 / 93. - 0.17)
            .collect(),
        vec![batch, features],
    )?;
    x.set_requires_grad(true)?;
    initial.set_requires_grad(true)?;
    let inputs: Vec<_> = x.data().into_iter().map(|v| v as f32).collect();
    let seed: Vec<_> = (0..inputs.len())
        .map(|i| (i * 73 % 79) as f64 / 53. - 0.71)
        .collect();
    for rest in [0f32, -0., -0.17] {
        let threshold = 0.83f32;
        let cfg = NeuronConfig {
            reset: Reset::Hard(f64::from(rest)),
            threshold: f64::from(threshold),
            surrogate: Surrogate::Sigmoid { alpha: 4. },
            detach_reset: false,
        };
        for tau in [None, Some(2f32), Some(4.), Some(2.71)] {
            let cell = match tau {
                None => Neuron::integrate_and_fire(cfg)?,
                Some(tau) => Neuron::lif(f64::from(tau), true, cfg)?,
            };
            let mut v: Vec<_> = initial.data().into_iter().map(|v| v as f32).collect();
            let mut history = Vec::new();
            let mut spikes = Vec::new();
            for (i, &value) in inputs.iter().enumerate() {
                let m = &mut v[i % width];
                let drive = tau.map_or(value, |tau| (value - (*m - rest)) / tau);
                let h = *m + drive;
                let s = f32::from(h - threshold >= 0.);
                history.push(h);
                spikes.push(f64::from(s));
                *m = h * (1. - s);
                if rest != 0. {
                    *m += s * rest;
                }
            }
            let mut dx = vec![0.; inputs.len()];
            let mut dv = vec![0.; width];
            for i in (0..inputs.len()).rev() {
                let carry = &mut dv[i % width];
                let z = f64::from(history[i] - threshold);
                let sigmoid = 1. / (1. + (-4. * z).exp());
                let slope = 4. * sigmoid * (1. - sigmoid);
                let reset = *carry * f64::from(rest) - *carry * f64::from(history[i]);
                let dh = *carry * (1. - spikes[i]) + (seed[i] + reset) * slope;
                dx[i] = tau.map_or(dh, |tau| dh * f64::from(tau).recip());
                *carry = if tau.is_some() { dh - dx[i] } else { dh };
            }
            x.zero_grad();
            initial.zero_grad();
            let (s, last) = cell.multi_step_with_state(&x, Some(&initial))?;
            let (detached, end) = no_grad(|| cell.multi_step_with_state(&x, Some(&initial)))?;
            assert_eq!(s.data(), spikes);
            assert_eq!(detached.data(), spikes);
            let expected: Vec<_> = v.iter().map(|x| x.to_bits()).collect();
            assert_eq!(last.data_f32_bits()?, expected);
            assert_eq!(end.data_f32_bits()?, expected);
            s.backward_with_grad(&seed)?;
            assert_eq!(x.grad().unwrap(), dx);
            assert_eq!(initial.grad().unwrap(), dv);
        }
    }
    Ok(())
}

#[test]
fn trace_reuse_cannot_change_live_graphs_or_restore_stale_membrane_values() -> Result<()> {
    let shape = [17, 31, 127];
    let len: usize = shape.iter().product();
    let cell = Neuron::lif(2., true, NeuronConfig::default())?;
    let x = Tensor::from_f32_values(
        (0..len)
            .map(|i| ((i * 47 + 9) % 127) as f32 / 57. - 0.3)
            .collect(),
        shape.to_vec(),
    )?;
    x.set_requires_grad(true)?;
    let seed: Vec<_> = (0..len)
        .map(|i| ((i * 61 + 1) % 83) as f64 / 37. - 0.02)
        .collect();
    let run = |y: &Tensor, g: &[f64]| -> Result<Vec<f64>> {
        x.zero_grad();
        y.backward_with_grad(g)?;
        Ok(x.grad().unwrap())
    };
    let (s, v) = cell.multi_step_with_state(&x, None)?;
    let dx_spikes = run(&s, &seed)?;
    let dx_voltage = run(&v, &seed[..v.numel()])?;
    drop(s);
    for dtype in [DType::F32, DType::F64, DType::F32] {
        for value in [-1., 2., f64::NAN, 0.] {
            let other = Tensor::full(&shape, value, dtype)?;
            other.set_requires_grad(true)?;
            let result = cell.multi_step_with_state(&other, None);
            if value.is_nan() {
                assert!(result.is_err());
            } else {
                let (spikes, _) = result?;
                spikes.backward_with_grad(&seed)?;
            }
        }
        let (new, _) = cell.multi_step_with_state(&x, None)?;
        assert_eq!(run(&new, &seed)?, dx_spikes);
        assert_eq!(run(&v, &seed[..v.numel()])?, dx_voltage);
    }
    Ok(())
}
