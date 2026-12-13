use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{EifConfig, Neuron, NeuronConfig, QifConfig, Reset, Surrogate},
};

fn variable(values: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let t = Tensor::new_with_dtype(values, shape.to_vec(), dtype)?;
    t.set_requires_grad(true)?;
    Ok(t)
}

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            (a - b).abs() <= tolerance * (1. + b.abs()),
            "{a} differs from {b}"
        );
    }
}

fn unroll(model: &Neuron, x: &Tensor, initial: &Tensor) -> Result<(Tensor, Tensor)> {
    let mut v = initial.clone();
    let mut spikes = Vec::new();
    for t in 0..x.shape()[0] {
        let (s, next) = model.single_step_with_state(&x.select(0, t as isize)?, Some(&v))?;
        spikes.push(s);
        v = next;
    }
    Ok((Tensor::stack(&spikes, 0)?, v))
}

fn objectives(spikes: &Tensor, voltage: &Tensor) -> Result<[Tensor; 3]> {
    let seed = Tensor::new_with_dtype(
        (0..spikes.numel())
            .map(|i| ((i * 7 % 19) as f64 - 6.) / 8.)
            .collect(),
        spikes.shape(),
        spikes.dtype(),
    )?;
    let s = spikes.mul(&seed)?.sum()?;
    let v = voltage.square()?.sum()?.scale(-0.75)?;
    Ok([s.clone(), v.clone(), s.add(&v)?])
}

#[test]
fn bidirectional_output_seeds_match_explicit_bptt_and_hvp() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F32 { 2e-5 } else { 2e-12 };
        let leaf = variable(
            (0..24).map(|i| ((i * 13 % 29) as f64 - 11.) / 8.).collect(),
            &[4, 3, 2],
            dtype,
        )?;
        let x = leaf.transpose(0, 1)?;
        let v0 = variable(
            (0..8).map(|i| i as f64 / 5. - 0.3).collect(),
            &[4, 2],
            dtype,
        )?;
        let initial = v0.add(&x.select(0, 0)?.scale(0.2)?)?;
        for reset in [Reset::Hard(-0.1875), Reset::Hard(0.), Reset::Soft] {
            for detach_reset in [true, false] {
                for surrogate in [
                    Surrogate::Sigmoid { alpha: 4. },
                    Surrogate::ATan { alpha: 2. },
                ] {
                    let config = NeuronConfig {
                        threshold: 0.6,
                        reset,
                        detach_reset,
                        surrogate,
                    };
                    for cell in [
                        Neuron::integrate_and_fire(config)?,
                        Neuron::lif(2.7, true, config)?,
                        Neuron::lif(2.7, false, config)?,
                        Neuron::parametric_lif(2.7, true, config, dtype)?,
                        Neuron::parametric_lif(2.7, false, config, dtype)?,
                        Neuron::parametric_if(1.125, config, dtype)?,
                        Neuron::qif(QifConfig {
                            neuron: config,
                            ..Default::default()
                        })?,
                        Neuron::eif(EifConfig {
                            neuron: config,
                            ..Default::default()
                        })?,
                    ] {
                        let (s, v) = cell.multi_step_with_state(&x, Some(&initial))?;
                        let (sr, vr) = unroll(&cell, &x, &initial)?;
                        assert_eq!(s.data(), sr.data());
                        assert_eq!(v.data(), vr.data());
                        let mut leaves = vec![leaf.clone(), v0.clone()];
                        leaves.extend(cell.parameters());
                        let losses = objectives(&s, &v)?;
                        let reference = objectives(&sr, &vr)?;
                        for (a, b) in losses.iter().zip(&reference) {
                            let actual = a.gradients(&leaves, None, false)?;
                            let expected = b.gradients(&leaves, None, false)?;
                            for (ag, eg) in actual.iter().zip(&expected) {
                                close(&ag.data(), &eg.data(), tol);
                            }
                        }
                        let hvp = |target: &Tensor| -> Result<Vec<Tensor>> {
                            let g = target.gradients(&leaves, None, true)?;
                            let mut contraction = g[0].sum()?;
                            for (i, t) in g.iter().enumerate().skip(1) {
                                contraction = contraction.add(&t.sum()?.scale(i as f64 * 0.3)?)?;
                            }
                            contraction.gradients_with_zeros(&leaves, None, false)
                        };
                        for (a, b) in hvp(&losses[2])?.iter().zip(hvp(&reference[2])?) {
                            close(&a.data(), &b.data(), tol * 8.);
                        }
                        assert!(leaves.iter().all(|t| t.grad().is_none()));
                        losses[2].backward()?;
                        let actual: Vec<_> = leaves.iter().map(|t| t.grad().unwrap()).collect();
                        for t in &leaves {
                            t.zero_grad();
                        }
                        reference[2].backward()?;
                        for (t, ag) in leaves.iter().zip(actual) {
                            close(&ag, &t.grad().unwrap(), tol);
                            t.zero_grad();
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn backward_detects_external_mutation_and_no_grad_does_not_retain_the_sequence() -> Result<()> {
    for changed in 0..3 {
        let cell = Neuron::parametric_lif(2.4, true, NeuronConfig::default(), DType::F64)?;
        let x = variable(vec![0.5, 1.5, 2.5], &[3, 1], DType::F64)?;
        let v = variable(vec![0.2], &[1], DType::F64)?;
        let (s, final_v) = cell.multi_step_with_state(&x, Some(&v))?;
        let (s0, v0) = no_grad(|| cell.multi_step_with_state(&x, Some(&v)))?;
        assert!(!s0.requires_grad() && !v0.requires_grad());
        let loss = s.sum()?.add(&final_v.sum()?)?;
        let changed = [&x, &v, cell.w().unwrap()][changed];
        changed.assign(&vec![0.; changed.numel()])?;
        assert!(loss.backward().is_err());
        assert!(x.grad().is_none() && v.grad().is_none() && cell.w().unwrap().grad().is_none());
    }
    Ok(())
}

#[test]
fn invalid_parameters_and_nonfinite_states_never_poison_a_stream() -> Result<()> {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let valid = Tensor::full(&[1, 2], 0.25, dtype)?;
        let bad = variable(vec![0., 0., f64::NAN, 1.], &[2, 2], dtype)?;
        let cfg = NeuronConfig::default();
        for cell in [
            Neuron::integrate_and_fire(cfg)?,
            Neuron::lif(2.5, true, cfg)?,
            Neuron::parametric_lif(2.5, false, cfg, dtype)?,
            Neuron::parametric_if(1.25, cfg, dtype)?,
            Neuron::qif(Default::default())?,
            Neuron::eif(Default::default())?,
        ] {
            cell.multi_step(&valid)?;
            let previous = cell.voltage().unwrap();
            assert_eq!(previous.shape(), [2]);
            assert!(cell.multi_step(&bad).is_err());
            assert!(no_grad(|| cell.multi_step(&bad)).is_err());
            assert!(cell.single_step(&bad.select(0, 1)?).is_err());
            if let Some(w) = cell.w() {
                w.assign(&[f64::INFINITY])?;
                assert!(cell.multi_step(&valid).is_err());
                assert!(no_grad(|| cell.multi_step(&valid)).is_err());
            }
            assert_eq!(previous.id(), cell.voltage().unwrap().id());
        }
        if dtype != DType::F64 {
            let limit = NeuronConfig {
                threshold: 1e100,
                reset: Reset::Soft,
                ..cfg
            };
            assert!(
                Neuron::integrate_and_fire(limit)?
                    .multi_step(&valid)
                    .is_err()
            );
            assert!(Neuron::lif(1e100, true, cfg)?.multi_step(&valid).is_err());
        }
    }
    assert!(Neuron::parametric_if(65_504., NeuronConfig::default(), DType::F16).is_err());
    Ok(())
}

#[test]
fn frozen_if_gain_scales_input_gradients_and_preserves_strides() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let cell = Neuron::parametric_if(1.125, NeuronConfig::default(), dtype)?;
        let w = cell.w().unwrap();
        w.set_requires_grad(false)?;
        let x =
            variable(vec![0.5, 1., -0.25, 0.125, 1.25, 0.5], &[2, 3], dtype)?.transpose(0, 1)?;
        let (s, v) = cell.multi_step_with_state(&x, None)?;
        let plain = Neuron::integrate_and_fire(NeuronConfig::default())?;
        let (expected_s, expected_v) = plain.multi_step_with_state(&x.mul(&w.exp()?)?, None)?;
        assert_eq!(s.data(), expected_s.data());
        assert_eq!(v.data(), expected_v.data());
        assert_eq!(no_grad(|| cell.multi_step(&x))?.data(), s.data());
        let args = [x];
        for (a, b) in objectives(&s, &v)?
            .iter()
            .zip(objectives(&expected_s, &expected_v)?)
        {
            let actual = a.gradients(&args, None, false)?;
            let reference = b.gradients(&args, None, false)?;
            close(&actual[0].data(), &reference[0].data(), 1e-6);
        }
    }
    Ok(())
}

#[test]
fn f32_training_and_inference_share_native_lanes_near_thresholds() -> Result<()> {
    let dtype = DType::F32;
    let x = variable(
        (0..119)
            .map(|i| match i % 7 {
                0 => f64::from(1_f32.next_down()),
                1 => f64::from(1_f32.next_up()),
                2 => f64::from(f32::from_bits(1)),
                3 => -0.,
                _ => ((i * 17 % 23) as f64 - 4.) / 17.,
            })
            .collect(),
        &[17, 7],
        dtype,
    )?
    .transpose(0, 1)?;
    let v = variable(vec![-0.; 17], &[17], dtype)?;
    let bits = |t: &Tensor| t.data_f32_bits();
    for reset in [Reset::Hard(-0.1), Reset::Soft] {
        let config = NeuronConfig {
            reset,
            surrogate: Surrogate::SuperSpike { alpha: 2. },
            ..Default::default()
        };
        for cell in [
            Neuron::integrate_and_fire(config)?,
            Neuron::lif(2.7, true, config)?,
            Neuron::parametric_if(1.125, config, dtype)?,
            Neuron::parametric_lif(2.7, false, config, dtype)?,
            Neuron::qif(QifConfig {
                neuron: config,
                ..Default::default()
            })?,
            Neuron::eif(EifConfig {
                neuron: config,
                ..Default::default()
            })?,
        ] {
            let (s, end) = cell.multi_step_with_state(&x, Some(&v))?;
            let (sr, endr) = unroll(&cell, &x, &v)?;
            let (si, endi) = no_grad(|| cell.multi_step_with_state(&x, Some(&v)))?;
            for (a, b, c) in [(&s, &sr, &si), (&end, &endr, &endi)] {
                assert_eq!(bits(a)?, bits(b)?);
                assert_eq!(bits(a)?, bits(c)?);
            }
            let mut args = vec![x.clone(), v.clone()];
            args.extend(cell.parameters());
            let grads = objectives(&s, &end)?[2].gradients(&args, None, false)?;
            let expected = objectives(&sr, &endr)?[2].gradients(&args, None, false)?;
            for (a, b) in grads.iter().zip(expected) {
                close(&a.data(), &b.data(), 2e-5);
            }
        }
    }
    Ok(())
}
