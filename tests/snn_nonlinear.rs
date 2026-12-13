use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module, Sequential},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    safetensors::{self, SafeTensors},
    snn::{EifConfig, Neuron, NeuronConfig, QifConfig, Reset, SpikingLayer, Surrogate},
};
#[path = "support/snn.rs"]
mod support;
use support::tensor;

fn neuron(name: &str, config: NeuronConfig) -> Result<Neuron> {
    match name {
        "qif" => Neuron::qif(QifConfig {
            tau: 2.7,
            v_rest: 0.23,
            v_c: 0.78,
            a0: 0.83,
            neuron: config,
        }),
        "eif" => Neuron::eif(EifConfig {
            tau: 2.7,
            v_rest: 0.23,
            theta_rh: 0.58,
            delta_t: 0.71,
            neuron: config,
        }),
        _ => unreachable!(),
    }
}

fn close(name: &str, t: &Tensor, reference: &[f64], dtype: DType, tolerance: f64) {
    assert_eq!(t.dtype(), dtype, "{name}");
    assert_eq!(t.numel(), reference.len(), "{name}");
    for (i, (v, &e)) in t.data().into_iter().zip(reference).enumerate() {
        assert!(
            (v - e).abs() <= tolerance * (1. + e.abs()),
            "{name}[{i}]: {v} vs {e}"
        );
    }
}

fn run_steps(cell: &Neuron, drive: &Tensor, initial: &Tensor) -> Result<(Tensor, Tensor)> {
    let mut v = initial.clone();
    let mut spikes = Vec::new();
    let mut voltages = Vec::new();
    for frame in drive.unbind(0)? {
        let (s, next) = cell.single_step_with_state(&frame, Some(&v))?;
        spikes.push(s);
        voltages.push(next.clone());
        v = next;
    }
    Ok((Tensor::stack(&spikes, 0)?, Tensor::stack(&voltages, 0)?))
}

#[test]
fn trajectories_synaptic_updates_and_joint_curvature_match_spikingjelly() -> Result<()> {
    let reference = support::fixture(include_str!("fixtures/snn_nonlinear.tsv"));
    let mut count = 0;
    for (&name, row) in &reference {
        if !name.contains('/') {
            continue;
        }
        let [family, precision, reset, surrogate, detach]: [&str; 5] =
            name.split('/').collect::<Vec<_>>().try_into().unwrap();
        let (dtype, tol, grad_tol) = match precision {
            "f64" => (DType::F64, 3e-12, 5e-12),
            "f32" => (DType::F32, 5e-7, 2e-6),
            "f16" => (DType::F16, 0.001, 0.003),
            "bf16" => (DType::BF16, 0.008, 0.02),
            _ => panic!("unknown dtype {precision}"),
        };
        let config = NeuronConfig {
            threshold: 0.85,
            reset: if reset == "soft" {
                Reset::Soft
            } else {
                Reset::Hard(-0.25)
            },
            surrogate: if surrogate == "sigmoid" {
                Surrogate::Sigmoid { alpha: 3.5 }
            } else {
                Surrogate::ATan { alpha: 1.7 }
            },
            detach_reset: detach == "1",
        };
        let cell = neuron(family, config)?;
        assert!(cell.parameters().is_empty() && cell.w().is_none());
        let x = tensor(&reference["x"][0], &[4, 2], dtype, true)?;
        let v0 = tensor(&reference["v0"][0], &[2], dtype, true)?;
        let ds = tensor(&reference["ds"][0], &[4, 2], dtype, false)?;
        let dv = tensor(&reference["dv"][0], &[2], dtype, false)?;
        let w = tensor(&[1.375], &[], dtype, true)?;
        let b = tensor(&[-0.125], &[], dtype, true)?;
        let drive = x.mul(&w)?.add(&b)?;
        let leaves = [x.clone(), v0.clone(), w.clone(), b.clone()];
        let (s, v) = cell.multi_step_with_state(&drive, Some(&v0))?;
        assert_eq!(s.data(), row[0], "{name}");
        close(name, &v, &row[1][6..], dtype, tol);
        for tracked in [true, false] {
            let step = || run_steps(&cell, &drive, &v0);
            let (s, v) = if tracked { step()? } else { no_grad(step)? };
            assert_eq!(s.data(), row[0], "{name}");
            close(name, &v, &row[1], dtype, tol);
        }
        let (fast, final_v) = no_grad(|| cell.multi_step_with_state(&drive, Some(&v0)))?;
        assert!(!fast.requires_grad() && !final_v.requires_grad());
        assert_eq!(fast.data(), row[0], "{name}");
        close(name, &final_v, &row[1][6..], dtype, tol);
        assert!(cell.voltage().is_none());
        let loss = s.mul(&ds)?.sum()?.add(&v.mul(&dv)?.sum()?)?;
        let curvature = row.len() == 16;
        let gradients = loss.gradients(&leaves, None, curvature)?;
        for (i, g) in gradients.iter().enumerate() {
            close(name, g, &row[2 + i], dtype, grad_tol);
        }
        if curvature {
            let direction = gradients[0]
                .mul(&ds)?
                .sum()?
                .add(&gradients[1].mul(&dv)?.sum()?)?
                .add(&gradients[2].scale(0.25)?)?
                .add(&gradients[3].scale(-0.375)?)?;
            let hvp = direction.gradients(&leaves, None, false)?;
            for (i, h) in hvp.iter().enumerate() {
                close(name, h, &row[12 + i], dtype, grad_tol);
            }
        }
        let input_spikes = no_grad(|| cell.multi_step(&drive))?;
        assert_eq!(input_spikes.data(), row[6], "{name}");
        close(name, &cell.voltage().unwrap(), &row[7][6..], dtype, tol);
        cell.reset();
        loss.backward()?;
        Sgd::new(vec![w.clone(), b.clone()], 0.125)?.step()?;
        close(name, &w, &row[8], dtype, tol);
        close(name, &b, &row[9], dtype, tol);
        let (updated, voltages) = no_grad(|| run_steps(&cell, &x.mul(&w)?.add(&b)?, &v0))?;
        assert_eq!(updated.data(), row[10], "{name}");
        close(name, &voltages, &row[11], dtype, grad_tol);
        count += 1;
    }
    assert_eq!(count, 40);
    Ok(())
}

#[test]
fn parameter_domains_defaults_and_dtype_overflow() -> Result<()> {
    let q = QifConfig::default();
    let e = EifConfig::default();
    assert_eq!(q.neuron.reset, Reset::Hard(-0.1));
    assert_eq!(e.neuron, q.neuron);
    for invalid in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(Neuron::qif(QifConfig { a0: invalid, ..q }).is_err());
        assert!(
            Neuron::eif(EifConfig {
                delta_t: invalid,
                ..e
            })
            .is_err()
        );
    }
    assert!(Neuron::qif(QifConfig { tau: 1., ..q }).is_err());
    assert!(Neuron::eif(EifConfig { tau: 1., ..e }).is_err());
    assert!(Neuron::qif(QifConfig { v_c: f64::NAN, ..q }).is_err());
    assert!(
        Neuron::eif(EifConfig {
            theta_rh: f64::INFINITY,
            ..e
        })
        .is_err()
    );
    for reset in [Reset::Hard(0.2), Reset::Hard(1.)] {
        let config = NeuronConfig { reset, ..q.neuron };
        assert!(
            Neuron::qif(QifConfig {
                neuron: config,
                ..q
            })
            .is_err()
        );
        assert!(
            Neuron::eif(EifConfig {
                neuron: config,
                ..e
            })
            .is_err()
        );
    }
    let half = Tensor::full(&[2], 0., DType::F16)?;
    let short = Neuron::qif(QifConfig { v_c: 1e10, ..q })?;
    assert!(short.single_step(&half).is_err() && short.voltage().is_none());
    let rounded = Neuron::eif(EifConfig {
        delta_t: 1e-100,
        ..e
    })?;
    assert!(rounded.single_step(&half).is_err() && rounded.voltage().is_none());
    for cell in [Neuron::qif(q)?, Neuron::eif(e)?] {
        assert!(cell.single_step(&Tensor::from_i64(vec![1], [1])?).is_err());
        assert!(cell.multi_step(&Tensor::zeros(&[0, 2])?).is_err());
        assert_eq!(
            cell.multi_step(&Tensor::zeros(&[2, 0, 3])?)?.shape(),
            [2, 0, 3]
        );
        let id = cell.voltage().unwrap().id();
        assert!(cell.multi_step(&Tensor::zeros(&[2, 3])?).is_err());
        assert_eq!(cell.voltage().unwrap().id(), id);
    }
    Ok(())
}

#[test]
fn nonlinear_network_learns_and_restores_safetensors_for_inference() -> Result<()> {
    let model = |seed| -> Result<Sequential> {
        Ok(Sequential::new()
            .add(Linear::new(1, 1, true, &mut Rng::new(seed))?)
            .add(SpikingLayer::sequence(Neuron::qif(QifConfig::default())?))
            .add(SpikingLayer::rate(Neuron::eif(EifConfig::default())?)))
    };
    let source = model(3)?;
    let target = model(19)?;
    let input = Tensor::from_slice(&[-1., 0.25, 2., 1.5, 0.5, -0.25], &[2, 3, 1])?;
    let params = source.trainable_parameters()?;
    assert_eq!(params.len(), 2);
    let before = params[0].data();
    let loss = source.forward(&input)?.sum()?;
    loss.backward()?;
    Sgd::new(params.clone(), 0.125)?.step()?;
    assert_ne!(params[0].data(), before);
    let bytes = safetensors::encode(&SafeTensors::new(source.state_dict(), Default::default())?)?;
    safetensors::decode(&bytes)?.restore_model(&target)?;
    for (a, b) in source.parameters().iter().zip(target.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(
        no_grad(|| source.forward(&input))?.data(),
        no_grad(|| target.forward(&input))?.data()
    );
    Ok(())
}
