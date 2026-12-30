use xiyiml::{
    DType, Result, Tensor,
    snn::{EifConfig, Neuron, NeuronConfig, QifConfig, Reset, Surrogate},
};
use xiyiml_gpu::{Dynamics, Gpu, GpuNeuron};

fn values(shape: &[usize], shift: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 43 + shift) % 83) as f32 / 32. - 0.75)
            .collect(),
        shape.to_vec(),
    )
}

fn check(actual: &Tensor, expected: &[f64]) {
    let a = actual.data();
    assert_eq!(a.len(), expected.len());
    for (i, (x, y)) in a.iter().zip(expected).enumerate() {
        assert!(
            (x - y).abs() <= 2e-5 * (1. + y.abs()),
            "index {i}: {x} != {y}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn seeded_bptt_matches_autograd() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = values(&[13, 3, 45], 7)?;
    let v = values(&[3, 45], 19)?;
    x.set_requires_grad(true)?;
    v.set_requires_grad(true)?;
    let dy = values(&x.shape(), 9)?;
    let dv = values(&v.shape(), 31)?;
    let (gx, gv, gy, gd) = (
        gpu.upload(&x)?,
        gpu.upload(&v)?,
        gpu.upload(&dy)?,
        gpu.upload(&dv)?,
    );
    for dynamics in [
        Dynamics::If,
        Dynamics::Lif {
            tau: 2.,
            decay_input: true,
        },
        Dynamics::Lif {
            tau: 4.,
            decay_input: false,
        },
    ] {
        for reset in [Reset::Hard(-0.25), Reset::Hard(0.), Reset::Soft] {
            for detach_reset in [false, true] {
                for surrogate in [
                    Surrogate::Sigmoid { alpha: 4. },
                    Surrogate::ATan { alpha: 2. },
                ] {
                    let config = NeuronConfig {
                        threshold: 0.875,
                        reset,
                        detach_reset,
                        surrogate,
                    };
                    let cell = match dynamics {
                        Dynamics::If => Neuron::integrate_and_fire(config)?,
                        Dynamics::Lif { tau, decay_input } => {
                            Neuron::lif(tau, decay_input, config)?
                        }
                    };
                    x.zero_grad();
                    v.zero_grad();
                    let (s, end) = cell.multi_step_with_state(&x, Some(&v))?;
                    s.mul(&dy)?.sum()?.add(&end.mul(&dv)?.sum()?)?.backward()?;
                    let r = gpu.spikes_vjp(&gx, Some(&gv), dynamics, config, &gy, Some(&gd))?;
                    assert_eq!(s.data(), r.spikes.to_cpu()?.data());
                    check(&r.voltage.to_cpu()?, &end.data());
                    check(&r.grad_input.to_cpu()?, &x.grad().unwrap());
                    check(&r.grad_initial.to_cpu()?, &v.grad().unwrap());
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn scan_boundaries_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    let config = NeuronConfig {
        surrogate: Surrogate::Sigmoid { alpha: 4. },
        ..Default::default()
    };
    for cell in [
        Neuron::integrate_and_fire(config)?,
        Neuron::lif(2., true, config)?,
    ] {
        let device = GpuNeuron::from_cpu(&gpu, &cell)?;
        for steps in [31, 32, 33, 65] {
            let x = values(&[steps, 129], 17)?;
            let dy = values(&x.shape(), 23)?;
            x.set_requires_grad(true)?;
            let (spikes, end) = cell.multi_step_with_state(&x, None)?;
            spikes.backward_with_grad(&dy.data())?;
            let out = device.spikes_vjp(&gpu.upload(&x)?, None, &gpu.upload(&dy)?, None)?;
            assert_eq!(out.spikes.to_cpu()?.data(), spikes.data());
            check(&out.voltage.to_cpu()?, &end.data());
            check(&out.grad_input.to_cpu()?, &x.grad().unwrap());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bptt_chunks_and_seed_validation() -> Result<()> {
    let gpu = Gpu::new()?;
    let a = gpu.upload(&values(&[5, 7], 5)?)?;
    let b = gpu.upload(&values(&[10, 7], 5)?)?;
    let run = |x, v, dy, dv| gpu.spikes_vjp(x, v, Dynamics::If, NeuronConfig::default(), dy, dv);
    let head = run(&a, None, &a, None)?;
    let tail = run(&a, Some(&head.voltage), &a, None)?;
    let joined = run(&a, None, &a, Some(&tail.grad_initial))?;
    let data = values(&[5, 7], 5)?.data().repeat(2);
    let full = gpu.upload(&Tensor::from_f32_values(
        data.iter().map(|&x| x as f32).collect(),
        vec![10, 7],
    )?)?;
    let reference = run(&full, None, &full, None)?;
    check(
        &joined.grad_initial.to_cpu()?,
        &reference.grad_initial.to_cpu()?.data(),
    );
    check(
        &reference.grad_input.to_cpu()?,
        &[
            joined.grad_input.to_cpu()?.data(),
            tail.grad_input.to_cpu()?.data(),
        ]
        .concat(),
    );
    assert!(run(&a, None, &b, None).is_err());
    assert!(run(&a, None, &a, Some(&a)).is_err());
    assert!(
        gpu.spikes_vjp(
            &a,
            None,
            Dynamics::If,
            NeuronConfig {
                surrogate: Surrogate::PiecewiseQuadratic { alpha: 1e-60 },
                ..Default::default()
            },
            &a,
            None
        )
        .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn all_surrogates_match_cpu_at_boundaries() -> Result<()> {
    use Surrogate::*;
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(
        vec![-1., 0., 0.5, 0.75, 0.875, 1., 1.125, 1.25, 1.5, 2., 3.],
        vec![1, 11],
    )?;
    x.set_requires_grad(true)?;
    let gx = gpu.upload(&x)?;
    let dy = gpu.upload(&Tensor::from_f32_values(vec![1.; 11], vec![1, 11])?)?;
    for surrogate in [
        DeterministicPass,
        SuperSpike { alpha: 2.5 },
        Rect { alpha: 2. },
        Sigmoid { alpha: 4. },
        ATan { alpha: 3. },
        DSpike { alpha: 2. },
        DSpike { alpha: 1e-9 },
        PiecewiseQuadratic { alpha: 2. },
        PiecewiseExp { alpha: 3.5 },
        SoftSign { alpha: 4. },
        NonzeroSignLogAbs { alpha: 2.5 },
        Erf { alpha: 4. },
        PiecewiseLeakyRelu {
            width: 0.5,
            leak: -0.125,
        },
        NormalizedPiecewiseLeakyRelu {
            width: 0.5,
            leak: -0.125,
        },
        SquarewaveFourier {
            terms: 4,
            period: 4.,
        },
        S2nn {
            alpha: 3.,
            beta: 0.75,
        },
        QPseudoSpike { alpha: 2.5 },
        LeakyKRelu {
            leak: -0.25,
            k: 0.125,
        },
        FakeNumericalGradient { alpha: 10. },
        LogTailedRelu { alpha: 0. },
        LogTailedRelu { alpha: 0.125 },
    ] {
        let cpu = Neuron::integrate_and_fire(NeuronConfig {
            surrogate,
            ..Default::default()
        })?;
        let cell = GpuNeuron::from_cpu(&gpu, &cpu)?;
        x.zero_grad();
        let (s, _) = cpu.multi_step_with_state(&x, None)?;
        s.sum()?.backward()?;
        let out = cell.spikes_vjp(&gx, None, &dy, None)?;
        check(&out.grad_input.to_cpu()?, &x.grad().unwrap());
        assert_eq!(out.spikes.to_cpu()?.data(), s.data());
        assert!(out.grad_w.is_none());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn nonlinear_and_parametric_cells_match_cpu_and_sgd() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = values(&[7, 2, 141], 17)?;
    let init = values(&[2, 141], 28)?.scale(0.25)?;
    let dy = values(&x.shape(), 46)?.scale(0.125)?;
    let dv = values(&init.shape(), 7)?.scale(0.0625)?;
    x.set_requires_grad(true)?;
    init.set_requires_grad(true)?;
    let (gx, gv, gy, gd) = (
        gpu.upload(&x)?,
        gpu.upload(&init)?,
        gpu.upload(&dy)?,
        gpu.upload(&dv)?,
    );
    for reset in [Reset::Soft, Reset::Hard(-0.125), Reset::Hard(0.)] {
        let config = NeuronConfig {
            threshold: 1.125,
            reset,
            ..Default::default()
        };
        for cpu in [
            Neuron::qif(QifConfig {
                tau: 3.,
                v_rest: 0.125,
                v_c: 0.75,
                a0: 0.75,
                neuron: config,
            })?,
            Neuron::eif(EifConfig {
                tau: 3.,
                v_rest: 0.125,
                theta_rh: 0.9,
                delta_t: 0.5,
                neuron: config,
            })?,
            Neuron::parametric_if(0.75, config, DType::F32)?,
            Neuron::parametric_lif(2., true, config, DType::F32)?,
            Neuron::parametric_lif(2., false, config, DType::F32)?,
        ] {
            let mut cell = GpuNeuron::from_cpu(&gpu, &cpu)?;
            let (s, end) = cpu.multi_step_with_state(&x, Some(&init))?;
            let (raster, voltage) = cell.multi_step_with_state(&gx, Some(&gv))?;
            for (i, (a, b)) in s.data().iter().zip(raster.to_cpu()?.data()).enumerate() {
                assert_eq!(*a, b, "{:?} {reset:?} at {i}", cpu.dynamics());
            }
            check(&voltage.to_cpu()?, &end.data());
            let (bits, v) = cell.packed_spikes(&gx, Some(&gv))?;
            assert_eq!(bits, xiyiml::snn::spike_ops::PackedSpikes::pack(&s)?);
            check(&v, &end.data());
            let rate = s.mean_dim(0, false)?;
            let (gr, _) = cell.spike_rate(&gx, Some(&gv))?;
            check(&gr.to_cpu()?, &rate.data());
            let first = gpu.upload(&x.narrow(0, 0, 1)?.reshape(&init.shape())?)?;
            let (single, _) = cell.single_step_with_state(&first, Some(&gv))?;
            assert_eq!(single.shape(), init.shape());
            assert_eq!(single.to_cpu()?.data(), s.narrow(0, 0, 1)?.data());
            for mean in [true, false] {
                x.zero_grad();
                init.zero_grad();
                if let Some(w) = cpu.w() {
                    w.zero_grad();
                }
                let (s, end) = cpu.multi_step_with_state(&x, Some(&init))?;
                let (objective, vjp) = if mean {
                    (
                        s.mean_dim(0, false)?.mul(&dv)?,
                        cell.spike_rate_vjp(&gx, Some(&gv), &gd, Some(&gd))?,
                    )
                } else {
                    (
                        s.mul(&dy)?,
                        cell.spikes_vjp(&gx, Some(&gv), &gy, Some(&gd))?,
                    )
                };
                objective.sum()?.add(&end.mul(&dv)?.sum()?)?.backward()?;
                assert_eq!(s.data(), vjp.spikes.to_cpu()?.data());
                check(&vjp.voltage.to_cpu()?, &end.data());
                check(&vjp.grad_input.to_cpu()?, &x.grad().unwrap());
                check(&vjp.grad_initial.to_cpu()?, &init.grad().unwrap());
                assert_eq!(cpu.w().is_some(), vjp.grad_w.is_some());
                if let Some(w) = cpu.w() {
                    let grad = vjp.grad_w.as_ref().unwrap();
                    let expected = w.grad().unwrap();
                    check(&grad.to_cpu()?, &expected);
                    if !mean {
                        let before = cell.w().unwrap().clone();
                        let old = w.item()?;
                        cell.step(grad, 0.001)?;
                        check(&before.to_cpu()?, &[old]);
                        check(&cell.w().unwrap().to_cpu()?, &[old - 0.001 * expected[0]]);
                        w.assign_tensor(&cell.w().unwrap().to_cpu()?)?;
                        let probe = dy.narrow(0, 0, 1)?;
                        let (next, voltage) = cpu.multi_step_with_state(&probe, None)?;
                        let input = gpu.upload(&probe)?;
                        let (actual, v) = cell.multi_step_with_state(&input, None)?;
                        assert_eq!(actual.to_cpu()?.data(), next.data());
                        check(&v.to_cpu()?, &voltage.data());
                        let trained = cell.spikes_vjp(&input, None, &input, None)?;
                        check(&trained.voltage.to_cpu()?, &voltage.data());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn validates_scalar_weights_and_device_context() -> Result<()> {
    let gpu = Gpu::new()?;
    let state = gpu.upload(&values(&[2], 0)?)?;
    let x = gpu.upload(&values(&[4, 2], 0)?)?;
    let other = Gpu::new()?.upload(&values(&[4, 2], 0)?)?;
    let mut cell = GpuNeuron::parametric_lif(&gpu, 2., false, Default::default())?;
    assert!(cell.step(&state, 0.1).is_err());
    assert!(cell.step(&cell.w().unwrap().clone(), f32::NAN).is_err());
    assert!(cell.multi_step_with_state(&other, None).is_err());
    assert!(cell.spike_rate_vjp(&x, None, &x, None).is_err());
    assert!(cell.spikes_vjp(&x, None, &other, None).is_err());
    let bad = Neuron::parametric_if(1., Default::default(), DType::F64)?;
    assert!(GpuNeuron::from_cpu(&gpu, &bad).is_err());
    assert!(
        GpuNeuron::qif(
            &gpu,
            QifConfig {
                a0: 1e-60,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        GpuNeuron::eif(
            &gpu,
            EifConfig {
                theta_rh: 1e70,
                ..Default::default()
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn standalone_vjp_reuses_live_seeds_and_preserves_retained_siblings() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&values(&[32, 5, 31], 9)?)?;
    let mut seed = gpu.upload(&values(x.shape(), 21)?)?;
    let config = NeuronConfig {
        reset: Reset::Soft,
        ..Default::default()
    };
    let lif = GpuNeuron::lif(&gpu, 2., true, config)?;
    let run = || lif.spikes_vjp(&x, None, &seed, None);
    let first = run()?;
    let expected = first.grad_input.to_cpu()?;
    drop(first);
    let keep = run()?.grad_input;
    let zero = gpu.upload(&Tensor::full(x.shape(), 0., DType::F32)?)?;
    seed.copy_(&zero)?;
    for _ in 0..2 {
        let fresh = lif.spikes_vjp(&x, None, &seed, None)?;
        assert!(fresh.grad_input.to_cpu()?.data().iter().all(|&v| v == 0.));
        assert!(fresh.grad_initial.to_cpu()?.data().iter().all(|&v| v == 0.));
    }
    assert!(expected.data().iter().any(|&v| v != 0.));
    check(&keep.to_cpu()?, &expected.data());
    drop(keep);
    seed.copy_(&gpu.upload(&values(x.shape(), 21)?)?)?;
    let alt = GpuNeuron::lif(
        &gpu,
        2.,
        true,
        NeuronConfig {
            surrogate: Surrogate::ATan { alpha: 2. },
            ..config
        },
    )?;
    let other = alt.spikes_vjp(&x, None, &seed, None)?;
    assert_ne!(other.grad_input.to_cpu()?.data(), expected.data());
    let r = lif.spikes_vjp(&x, None, &seed, None)?;
    check(&r.grad_input.to_cpu()?, &expected.data());
    let bad = seed.reshape(&[32, 31, 5])?;
    assert!(lif.spikes_vjp(&x, None, &bad, None).is_err());
    Ok(())
}
