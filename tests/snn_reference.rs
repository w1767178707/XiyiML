use std::collections::BTreeMap;
#[path = "support/snn.rs"]
mod support;
use support::tensor;
use xiyiml::{
    DType, Result, Tensor, no_grad,
    optim::{Optimizer, Sgd},
    snn::{Neuron, NeuronConfig, Reset, Surrogate},
};

fn fixture() -> BTreeMap<&'static str, Vec<Vec<f64>>> {
    support::fixture(include_str!("fixtures/snn_spikingjelly.tsv"))
}

fn close(name: &str, actual: &Tensor, expected: &[f64], dtype: DType) {
    assert_eq!(actual.dtype(), dtype, "{name}");
    let data = actual.data();
    assert_eq!(data.len(), expected.len(), "{name}");
    let atol = if dtype == DType::F64 { 2e-12 } else { 4e-6 };
    for (i, (&a, &e)) in data.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= atol * (1. + e.abs()),
            "{name}[{i}]: {a} vs {e}"
        );
    }
}

fn surrogate(name: &str) -> Surrogate {
    match name {
        "sigmoid" => Surrogate::Sigmoid { alpha: 3.5 },
        "atan" => Surrogate::ATan { alpha: 1.7 },
        _ => panic!("unknown surrogate {name}"),
    }
}

#[test]
fn surrogate_spikes_and_threshold_derivatives_match_spikingjelly() -> Result<()> {
    let reference = fixture();
    for name in ["sigmoid", "atan"] {
        let row = &reference[format!("surrogate/{name}").as_str()];
        let input = tensor(&row[0], &[5], DType::F64, true)?;
        let spike = surrogate(name).spike(&input)?;
        assert_eq!(spike.data(), row[1]);
        assert_eq!(spike.data()[2], 1.);
        let derivative = spike
            .sum()?
            .gradients(std::slice::from_ref(&input), None, true)?;
        close(name, &derivative[0], &row[2], DType::F64);
        let second = derivative[0].sum()?.gradients(&[input], None, false)?;
        close(name, &second[0], &row[3], DType::F64);
    }
    Ok(())
}

#[test]
fn threshold_comparison_uses_the_activation_dtype() -> Result<()> {
    let reference = fixture();
    for (label, dtype) in [
        ("f16", DType::F16),
        ("bf16", DType::BF16),
        ("f32", DType::F32),
        ("f64", DType::F64),
    ] {
        let row = &reference[format!("threshold/{label}").as_str()];
        let cell = Neuron::integrate_and_fire(NeuronConfig {
            threshold: row[0][0],
            ..Default::default()
        })?;
        let input = tensor(&row[1], &[1, 3], dtype, true)?;
        for (spikes, voltage) in [
            cell.multi_step_with_state(&input, None)?,
            no_grad(|| cell.multi_step_with_state(&input, None))?,
        ] {
            assert_eq!(spikes.data(), row[2], "{label} spikes");
            assert_eq!(voltage.data(), row[3], "{label} voltage");
        }
    }
    Ok(())
}

#[test]
fn fixed_lif_charge_at_one_ulp_uses_spikingjelly_training_order() -> Result<()> {
    let data = fixture();
    for (label, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        for (kind, reset) in [
            ("zero", Reset::Hard(0.)),
            ("soft", Reset::Soft),
            ("nonzero", Reset::Hard(-0.25)),
        ] {
            for decay in [false, true] {
                let key = format!("leak/{label}/{kind}/{}", u8::from(decay));
                let row = &data[key.as_str()];
                let cell = Neuron::lif(
                    row[0][0],
                    decay,
                    NeuronConfig {
                        threshold: row[3][0],
                        reset,
                        ..Default::default()
                    },
                )?;
                let x = tensor(&row[1], &[1, 1], dtype, true)?;
                let v = tensor(&row[2], &[1], dtype, true)?;
                let (s, final_v) = cell.multi_step_with_state(&x, Some(&v))?;
                let grads = s.sum()?.add(&final_v.scale(0.25)?.sum()?)?.gradients(
                    &[x.clone(), v.clone()],
                    None,
                    false,
                )?;
                close(&key, &grads[0], &row[6], dtype);
                close(&key, &grads[1], &row[7], dtype);
                for (spikes, voltage) in [
                    (s, final_v),
                    no_grad(|| cell.multi_step_with_state(&x, Some(&v)))?,
                    cell.single_step_with_state(&x.select(0, 0)?, Some(&v))?,
                    no_grad(|| cell.single_step_with_state(&x.select(0, 0)?, Some(&v)))?,
                ] {
                    assert_eq!(spikes.data(), row[4], "{key} spikes");
                    assert_eq!(voltage.data(), row[5], "{key} voltage");
                }
                // At this boundary SpikingJelly eval uses v - v / tau for a hard zero reset;
                // training uses v * (1 - 1 / tau). XiyiML uses the training order in both paths.
                assert_eq!(row[4] != row[8], kind == "zero" && !decay, "{key}");
                assert_eq!(row[5] != row[9], kind == "zero" && !decay, "{key}");
            }
        }
    }
    Ok(())
}

#[test]
fn unrepresentable_initial_reset_fails_before_stream_state_changes() -> Result<()> {
    let reference = fixture();
    for (name, dtype) in [
        ("f16", DType::F16),
        ("bf16", DType::BF16),
        ("f32", DType::F32),
    ] {
        for &value in &reference[format!("overflow/{name}").as_str()][0] {
            let cell = Neuron::integrate_and_fire(NeuronConfig {
                reset: Reset::Hard(value),
                ..Default::default()
            })?;
            let x = tensor(&[1., 1.], &[1, 2], dtype, true)?;
            assert!(cell.multi_step(&x).is_err(), "{name}");
            let v = Tensor::full(&[2], 0., dtype)?;
            assert!(cell.multi_step_with_state(&x, Some(&v)).is_err(), "{name}");
            assert!(cell.voltage().is_none());
            assert!(
                no_grad(|| cell.single_step(&x.select(0, 0)?)).is_err(),
                "{name}"
            );
            assert!(cell.voltage().is_none());
        }
    }
    Ok(())
}

fn trace(cell: &Neuron, x: &Tensor, initial: &Tensor) -> Result<(Tensor, Tensor)> {
    let mut v = initial.clone();
    let mut spikes = Vec::new();
    let mut voltages = Vec::new();
    for sample in x.unbind(0)? {
        let (s, next_v) = cell.single_step_with_state(&sample, Some(&v))?;
        spikes.push(s);
        voltages.push(next_v.clone());
        v = next_v;
    }
    Ok((Tensor::stack(&spikes, 0)?, Tensor::stack(&voltages, 0)?))
}

#[test]
fn plif_sequence_hessian_vector_matches_spikingjelly_autograd() -> Result<()> {
    let reference = fixture();
    let x = tensor(&reference["x"][0], &[4, 2], DType::F64, true)?;
    let initial = tensor(&reference["v0"][0], &[2], DType::F64, true)?;
    let ds = Tensor::from_slice(&reference["ds"][0], &[4, 2])?;
    let dv = Tensor::from_slice(&reference["dv"][0], &[2])?;
    for (name, reset, detach_reset, decay) in [
        ("sigmoid", Reset::Soft, true, false),
        ("atan", Reset::Hard(-0.25), false, true),
    ] {
        let config = NeuronConfig {
            threshold: 0.75,
            reset,
            detach_reset,
            surrogate: surrogate(name),
        };
        let cell = Neuron::parametric_lif(2.5, decay, config, DType::F64)?;
        let (s, v) = cell.multi_step_with_state(&x, Some(&initial))?;
        let leaves = [x.clone(), initial.clone(), cell.w().unwrap().clone()];
        let loss = s.mul(&ds)?.sum()?.add(&v.mul(&dv)?.sum()?)?;
        let g = loss.gradients(&leaves, None, true)?;
        let directional = g[0]
            .mul(&ds)?
            .sum()?
            .add(&g[1].mul(&dv)?.sum()?)?
            .add(&g[2].scale(0.3)?)?;
        let h = directional.gradients(&leaves, None, false)?;
        for (actual, expected) in h.iter().zip(&reference[format!("hvp/{name}").as_str()]) {
            close(name, actual, expected, DType::F64);
        }
    }
    Ok(())
}

#[test]
fn full_sequences_bptt_and_plif_updates_match_spikingjelly() -> Result<()> {
    let data = fixture();
    let mut cases = [0; 3];
    for (&name, row) in &data {
        if !(name.starts_with("f64/") || name.starts_with("f32/")) {
            continue;
        }
        let [precision, family, reset, sg, detach, decay]: [&str; 6] =
            name.split('/').collect::<Vec<_>>().try_into().unwrap();
        let dtype = match precision {
            "f64" => DType::F64,
            "f32" => DType::F32,
            _ => unreachable!(),
        };
        let config = NeuronConfig {
            threshold: 0.75,
            reset: match reset {
                "zero" => Reset::Hard(0.),
                "nonzero" => Reset::Hard(-0.25),
                "soft" => Reset::Soft,
                _ => panic!("{name}"),
            },
            detach_reset: detach == "1",
            surrogate: surrogate(sg),
        };
        let cell = match family {
            "if" => {
                cases[0] += 1;
                Neuron::integrate_and_fire(config)?
            }
            "lif" => {
                cases[1] += 1;
                Neuron::lif(2.5, decay == "1", config)?
            }
            "plif" => {
                cases[2] += 1;
                Neuron::parametric_lif(2.5, decay == "1", config, dtype)?
            }
            _ => panic!("{name}"),
        };
        let x = tensor(&data["x"][0], &[4, 2], dtype, true)?;
        let v0 = tensor(&data["v0"][0], &[2], dtype, true)?;
        let ds = tensor(&data["ds"][0], &[4, 2], dtype, false)?;
        let dv = tensor(&data["dv"][0], &[2], dtype, false)?;
        let (step_spikes, step_volts) = trace(&cell, &x, &v0)?;
        let (sequence, last) = cell.multi_step_with_state(&x, Some(&v0))?;
        assert!(cell.voltage().is_none(), "{name}");
        assert_eq!(sequence.shape(), [4, 2], "{name}");
        assert_eq!(last.shape(), [2], "{name}");
        assert_eq!(step_spikes.data(), row[0], "{name}");
        assert_eq!(sequence.data(), row[0], "{name}");
        close(name, &step_volts, &row[1], dtype);
        close(name, &last, &row[1][6..], dtype);
        let (inference, inference_v) = no_grad(|| cell.multi_step_with_state(&x, Some(&v0)))?;
        assert!(!inference.requires_grad() && !inference_v.requires_grad());
        assert_eq!(inference.data(), row[0], "{name}");
        close(name, &inference_v, &row[1][6..], dtype);
        let mut leaves = vec![x.clone(), v0.clone()];
        leaves.extend(cell.parameters());
        assert_eq!(leaves.len(), if family == "plif" { 3 } else { 2 }, "{name}");
        let objective = |s: &Tensor, v: &Tensor| s.mul(&ds)?.sum()?.add(&v.mul(&dv)?.sum()?);
        let loss = objective(&sequence, &last)?;
        for obj in [
            loss.clone(),
            objective(&step_spikes, &step_volts.select(0, 3)?)?,
        ] {
            let gradients = obj.gradients(&leaves, None, false)?;
            close(name, &gradients[0], &row[2], dtype);
            close(name, &gradients[1], &row[3], dtype);
            if family == "plif" {
                close(name, &gradients[2], &row[4], dtype);
                // SpikingJelly parameterizes w = -ln(tau - 1).
                close(name, &gradients[2].scale(-1. / 1.5)?, &row[5], dtype);
            }
        }
        if family == "plif" {
            let mut optimizer = Sgd::new(cell.parameters(), 0.125)?;
            loss.backward()?;
            optimizer.step()?;
            close(name, cell.w().unwrap(), &row[6], dtype);
            let (updated, trace) = no_grad(|| trace(&cell, &x, &v0))?;
            assert!(!updated.requires_grad());
            assert_eq!(updated.data(), row[7], "{name}");
            close(name, &trace, &row[8], dtype);
        }
    }
    assert_eq!(cases, [13, 25, 25]);
    Ok(())
}

#[test]
fn stateful_streams_start_at_reset_and_can_truncate_bptt() -> Result<()> {
    let config = NeuronConfig {
        threshold: 0.75,
        reset: Reset::Hard(-0.25),
        detach_reset: false,
        surrogate: surrogate("atan"),
    };
    let cell = Neuron::lif(2.5, true, config)?;
    let x = tensor(&fixture()["x"][0], &[4, 2], DType::F64, true)?;
    let v0 = Tensor::from_slice(&[-0.25, -0.25], &[2])?;
    let (expected, expected_v) = trace(&cell, &x, &v0)?;
    for time in 0..4 {
        assert_eq!(
            cell.single_step(&x.select(0, time)?)?.data(),
            expected.select(0, time)?.data()
        );
        close(
            "step voltage",
            &cell.voltage().unwrap(),
            &expected_v.select(0, time)?.data(),
            DType::F64,
        );
    }
    cell.reset();
    assert!(cell.voltage().is_none());
    let first = x.narrow(0, 0, 2)?;
    let second = x.narrow(0, 2, 2)?;
    cell.multi_step(&first)?;
    let before = cell.voltage().unwrap().data();
    cell.detach_state();
    let detached = cell.voltage().unwrap();
    assert!(!detached.requires_grad());
    assert_eq!(detached.data(), before);
    let tail = cell.multi_step(&second)?;
    assert_eq!(tail.data(), expected.narrow(0, 2, 2)?.data());
    let grad = tail.sum()?.gradients(&[x], None, false)?.remove(0).data();
    assert_eq!(grad[..4], [0.; 4]);
    assert!(grad[4..].iter().any(|v| *v != 0.));
    Ok(())
}
