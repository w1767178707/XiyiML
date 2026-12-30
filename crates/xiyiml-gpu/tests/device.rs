use xiyiml::{
    DType, Result, Tensor, cpu, loss,
    nn::{Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{Neuron, NeuronConfig, Reset},
};
use xiyiml_gpu::{Dynamics, Gpu, GpuMlp, Target};

fn tensor(shape: &[usize]) -> Result<Tensor> {
    let data = (0..shape.iter().product())
        .map(|i| ((i * 13 + 11) % 43) as f64 / 32. - 0.5)
        .collect();
    Tensor::new_with_dtype(data, shape, DType::F32)
}

fn close(a: &Tensor, b: &Tensor, tol: f64) {
    assert_eq!(a.shape(), b.shape());
    for (i, (x, y)) in a.data().into_iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1. + y.abs()),
            "index {i}: {x} vs {y}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn matmul_and_views() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("adapter: {}", gpu.name());
    for (m, k, n) in [(1, 1, 1), (3, 7, 2), (67, 39, 71), (128, 192, 64)] {
        let a = tensor(&[k, m])?.transpose(0, 1)?;
        let b = tensor(&[k, n])?;
        let c = gpu.matmul(&gpu.upload(&a)?, &gpu.upload(&b)?)?;
        close(&c.to_cpu()?, &a.matmul(&b)?, 1e-5);
    }
    Ok(())
}

fn layers() -> Result<[Linear; 3]> {
    let mut rng = Rng::new(72);
    let layers = [
        Linear::new(39, 67, true, &mut rng)?,
        Linear::new(67, 31, false, &mut rng)?,
        Linear::new(31, 7, true, &mut rng)?,
    ];
    for l in &layers {
        l.to_dtype(DType::F32)?;
    }
    Ok(layers)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn f32_forward_backward_and_sgd() -> Result<()> {
    check_training(Gpu::new()?)
}

fn check_training(gpu: Gpu) -> Result<()> {
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        for classification in [false, true] {
            let cpu = layers()?;
            let mirror = layers()?;
            if classification {
                cpu[1].weight.set_requires_grad(false)?;
                cpu[2].bias.as_ref().unwrap().set_requires_grad(false)?;
            }
            let mut net = GpuMlp::from_cpu(&gpu, &cpu.each_ref())?;
            let mut sgd = Sgd::new(
                cpu.iter()
                    .flat_map(Module::parameters)
                    .filter(Tensor::requires_grad)
                    .collect(),
                0.1,
            )?;
            let x = tensor(&[73, 39])?;
            let y = tensor(&[73, 7])?;
            let labels = (0..73).map(|i| i % 7).collect::<Vec<_>>();
            let gx = gpu.upload(&x)?;
            let gy = gpu.upload(&y)?;
            let indices = gpu.class_labels(&labels)?;
            for step in 0..4 {
                sgd.zero_grad();
                let pred = cpu[2].forward(&cpu[1].forward_relu(&cpu[0].forward_relu(&x)?)?)?;
                close(&net.forward(&gx)?.to_cpu()?, &pred, 1e-5);
                let (cost, target) = if classification {
                    (
                        loss::cross_entropy(&pred, &labels)?,
                        if step % 2 == 0 {
                            Target::Classes(&labels)
                        } else {
                            Target::Resident(&indices)
                        },
                    )
                } else {
                    (loss::mse(&pred, &y)?, Target::Mse(&gy))
                };
                close(&net.step(&gx, target, 0.1)?.to_cpu()?, &cost, 1e-5);
                cost.backward()?;
                sgd.step()?;
                net.copy_to(&mirror.each_ref())?;
                for (a, b) in cpu
                    .iter()
                    .flat_map(Module::parameters)
                    .zip(mirror.iter().flat_map(Module::parameters))
                {
                    close(&a, &b, 2e-6);
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn streaming_spikes() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = tensor(&[17, 3, 47])?;
    let first = gpu.upload(&x.narrow(0, 0, 8)?)?;
    let last = gpu.upload(&x.narrow(0, 8, 9)?)?;
    for reset in [Reset::Soft, Reset::Hard(0.), Reset::Hard(-0.25)] {
        let config = NeuronConfig {
            reset,
            threshold: 0.75,
            ..Default::default()
        };
        for d in [
            Dynamics::If,
            Dynamics::Lif {
                tau: 2.,
                decay_input: false,
            },
            Dynamics::Lif {
                tau: 2.,
                decay_input: true,
            },
        ] {
            let cell = match d {
                Dynamics::If => Neuron::integrate_and_fire(config)?,
                Dynamics::Lif { tau, decay_input } => Neuron::lif(tau, decay_input, config)?,
            };
            let (expected, state) = cell.multi_step_with_state(&x, None)?;
            let (left, v) = gpu.spikes(&first, None, d, config)?;
            let (right, v) = gpu.spikes(&last, Some(&v), d, config)?;
            close(&left.to_cpu()?, &expected.narrow(0, 0, 8)?, 0.);
            close(&right.to_cpu()?, &expected.narrow(0, 8, 9)?, 0.);
            close(&v.to_cpu()?, &state, 1e-6);
            let (rate, last) = gpu.spike_rate(&gpu.upload(&x)?, None, d, config)?;
            close(&rate.to_cpu()?, &expected.mean_dim(0, false)?, 1e-6);
            close(&last.to_cpu()?, &state, 1e-6);
            close(
                &rate.reshape(&[141])?.to_cpu()?,
                &expected.mean_dim(0, false)?.reshape(&[141])?,
                1e-6,
            );
            assert!(rate.reshape(&[140]).is_err());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn invalid_inputs_do_not_update_weights() -> Result<()> {
    let gpu = Gpu::new()?;
    let other = Gpu::new()?;
    let layers = layers()?;
    let x = tensor(&[2, 39])?;
    let gx = gpu.upload(&x)?;
    assert!(gpu.upload(&x.to_dtype(DType::F64)?).is_err());
    assert!(gpu.upload(&tensor(&[0, 2])?).is_err());
    assert!(gpu.matmul(&gx, &gx).is_err());
    assert!(
        gpu.matmul(&gx, &other.upload(&x.transpose(0, 1)?)?)
            .is_err()
    );
    assert!(GpuMlp::from_cpu(&gpu, &[]).is_err());
    assert!(GpuMlp::from_cpu(&gpu, &[&layers[1], &layers[0]]).is_err());
    let mut net = GpuMlp::from_cpu(&gpu, &layers.each_ref())?;
    let before = net.forward(&gx)?.to_cpu()?;
    assert!(net.step(&gx, Target::Classes(&[0, 7]), 0.1).is_err());
    assert!(net.step(&gx, Target::Classes(&[0, 0]), f32::NAN).is_err());
    assert!(net.step(&gx, Target::Mse(&gx), 0.1).is_err());
    assert!(net.copy_to(&[&layers[0]]).is_err());
    assert!(
        gpu.spikes(&gx, Some(&gx), Dynamics::If, Default::default())
            .is_err()
    );
    assert!(
        gpu.spikes(
            &gx,
            None,
            Dynamics::Lif {
                tau: 1.,
                decay_input: false
            },
            Default::default()
        )
        .is_err()
    );
    close(&net.forward(&gx)?.to_cpu()?, &before, 0.);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_label_validation_and_aligned_steps() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(12);
    let first = Linear::new(128, 64, true, &mut rng)?;
    let last = Linear::new(64, 64, true, &mut rng)?;
    first.to_dtype(DType::F32)?;
    last.to_dtype(DType::F32)?;
    let mut net = GpuMlp::from_cpu(&gpu, &[&first, &last])?;
    let x = tensor(&[64, 128])?;
    let gx = gpu.upload(&x)?;
    assert!(gpu.class_labels(&[]).is_err());
    for invalid in [&[0; 63][..], &[64; 64][..]] {
        let index = gpu.class_labels(invalid)?;
        assert!(net.step(&gx, Target::Resident(&index), 0.01).is_err());
    }
    let labels = (0..64).collect::<Vec<_>>();
    let other = Gpu::new()?.class_labels(&labels)?;
    assert!(net.step(&gx, Target::Resident(&other), 0.01).is_err());
    let index = gpu.class_labels(&labels)?;
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        let mut sgd = Sgd::new(
            [&first, &last]
                .into_iter()
                .flat_map(Module::parameters)
                .collect(),
            0.01,
        )?;
        for _ in 0..3 {
            sgd.zero_grad();
            let pred = last.forward(&first.forward_relu(&x)?)?;
            close(&net.forward(&gx)?.to_cpu()?, &pred, 1e-5);
            let cost = loss::cross_entropy(&pred, &labels)?;
            close(
                &net.step(&gx, Target::Resident(&index), 0.01)?.to_cpu()?,
                &cost,
                1e-5,
            );
            cost.backward()?;
            sgd.step()?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires every enumerated Vulkan GPU to be usable"]
fn all_adapters_run_the_same_ann_and_spike_gradients() -> Result<()> {
    let adapters = Gpu::adapter_profiles()?;
    assert!(!adapters.is_empty());
    assert!(Gpu::select_adapter(|_| false).is_err());
    let x = tensor(&[9, 3, 47])?;
    x.set_requires_grad(true)?;
    let seed = tensor(&x.shape())?;
    let cell = Neuron::lif(
        2.,
        true,
        NeuronConfig {
            threshold: 0.375,
            reset: Reset::Soft,
            ..Default::default()
        },
    )?;
    let (spikes, voltage) = cell.multi_step_with_state(&x, None)?;
    let gradients = spikes
        .mul(&seed)?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?;
    for (index, card) in adapters.iter().enumerate() {
        println!("Vulkan adapter {index}: {card:?}");
        let gpu = Gpu::at_index(index)?;
        assert_eq!(gpu.name(), card.name);
        assert!(card.compute_limit_error.is_none());
        assert_eq!(gpu.supports_f16(), card.shader_f16);
        assert_eq!(gpu.supports_f64(), card.shader_f64);
        let neuron = xiyiml_gpu::GpuNeuron::from_cpu(&gpu, &cell)?;
        let input = gpu.upload(&x)?;
        let (y, v) = neuron.multi_step_with_state(&input, None)?;
        close(&y.to_cpu()?, &spikes, 0.);
        close(&v.to_cpu()?, &voltage, 1e-6);
        let backward = neuron.spikes_vjp(&input, None, &gpu.upload(&seed)?, None)?;
        close(&backward.grad_input.to_cpu()?, &gradients[0], 2e-5);
        check_training(gpu)?;
        println!(
            "F32 MLP forward/SGD and LIF forward/VJP passed on {}",
            card.name
        );
    }
    if adapters.iter().any(|p| p.shader_f64) {
        assert!(Gpu::select_adapter(|p| p.shader_f64)?.supports_f64());
    }
    Ok(())
}
