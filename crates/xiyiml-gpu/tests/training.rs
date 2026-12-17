use xiyiml::{
    DType, Result, Tensor, cpu, datasets, loss,
    nn::{Linear, Module},
    optim::{Adam, AdamConfig, Optimizer},
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuAdam, GpuMlp, GpuSamples, Target};

fn layers(width: usize, classes: usize) -> Result<[Linear; 2]> {
    let mut rng = Rng::new(872);
    let model = [
        Linear::new(width, 23, false, &mut rng)?,
        Linear::new(23, classes, true, &mut rng)?,
    ];
    for layer in &model {
        layer.to_dtype(DType::F32)?;
    }
    Ok(model)
}

fn features(rows: usize, width: usize) -> Result<Tensor> {
    let data = (0..rows * width)
        .map(|i| ((i * 19 % 67) as f64 - 31.) / 32.)
        .collect();
    Tensor::new_with_dtype(data, [rows, width], DType::F32)
}

fn same(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.data_f32_bits()?, b.data_f32_bits()?);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn adam_variants_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        let x = features(37, 13)?;
        let gx = gpu.upload(&x)?;
        let y = features(37, 7)?;
        let gy = gpu.upload(&y)?;
        let labels = (0..37).map(|i| i % 7).collect::<Vec<_>>();
        for (decoupled, amsgrad) in [(false, false), (false, true), (true, false), (true, true)] {
            let cfg = AdamConfig {
                learning_rate: 0.003,
                weight_decay: 0.03,
                beta1: 0.77,
                beta2: 0.85,
                epsilon: 1e-6,
                decoupled_weight_decay: decoupled,
                amsgrad,
            };
            let net = layers(13, 7)?;
            let mirror = layers(13, 7)?;
            if amsgrad {
                net[0].weight.set_requires_grad(false)?;
            } else if decoupled {
                net[1].weight.set_requires_grad(false)?;
            }
            let mut adam = GpuAdam::new(GpuMlp::from_cpu(&gpu, &net.each_ref())?, cfg.clone())?;
            let mut cpu_opt = Adam::with_config(
                net.iter()
                    .flat_map(Module::parameters)
                    .filter(Tensor::requires_grad)
                    .collect(),
                cfg,
            )?;
            for step in 1..=8 {
                if step == 4 {
                    adam.set_learning_rate(0.0007)?;
                    cpu_opt.set_learning_rate(0.0007)?;
                }
                cpu_opt.zero_grad();
                let pred = net[1].forward(&net[0].forward_relu(&x)?)?;
                let (cost, target) = if step <= 3 {
                    (loss::mse(&pred, &y)?, Target::Mse(&gy))
                } else {
                    (
                        loss::cross_entropy(&pred, &labels)?,
                        Target::Classes(&labels),
                    )
                };
                let actual = adam.step(&gx, target)?.to_cpu()?.item()?;
                assert!((cost.item()? - actual).abs() < 2e-5);
                cost.backward()?;
                cpu_opt.step()?;
                assert_eq!(adam.steps(), step);
                adam.model().copy_to(&mirror.each_ref())?;
                for (a, b) in net
                    .iter()
                    .flat_map(Module::parameters)
                    .zip(mirror.iter().flat_map(Module::parameters))
                {
                    for (left, right) in a.data().into_iter().zip(b.data()) {
                        assert!(
                            (left - right).abs() < 2e-5,
                            "step {step}: {left} vs {right}"
                        );
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_images_match_streaming_with_tail_and_repeats() -> Result<()> {
    let gpu = Gpu::new()?;
    let images = datasets::fashion_mnist_sample(datasets::Split::Test)?;
    let samples = GpuSamples::from_images(&gpu, &images)?;
    assert_eq!(samples.shape(), [images.len(), 784]);
    let layers = layers(784, 10)?;
    let net = || GpuMlp::from_cpu(&gpu, &layers.each_ref());
    let mut a = net()?;
    let mut b = net()?;
    let ids = (0..103).map(|i| (i * 37 + 2) % 79).collect::<Vec<_>>();
    let (x, _) = images.batch(&ids)?;
    let gx = gpu.upload(&x.reshape(&[ids.len(), 784])?)?;
    let original = a.forward(&gx)?;
    let reference = original.to_cpu()?;
    for (batch, lr) in [(3, 0.01), (32, 0.005), (256, 0.002)] {
        let mut expected = 0.;
        for group in ids.chunks(batch) {
            let (x, y) = images.batch(group)?;
            let x = gpu.upload(&x.reshape(&[group.len(), 784])?)?;
            expected += b.step(&x, Target::Classes(&y), lr)?.to_cpu()?.item()? * group.len() as f64;
        }
        let actual = a.train_epoch(&samples, &ids, batch, lr)?;
        assert_eq!(actual, expected / ids.len() as f64);
        let logits = a.predict_batches(&samples, &ids, batch)?.to_cpu()?;
        same(&logits, &b.forward(&gx)?.to_cpu()?)?;
        same(&a.forward(&gx)?.to_cpu()?, &logits)?;
    }
    a.clear_cache();
    same(&reference, &original.to_cpu()?)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_adam_retains_moments_across_submissions() -> Result<()> {
    let gpu = Gpu::new()?;
    let layers = layers(13, 7)?;
    let net = || {
        GpuAdam::new(
            GpuMlp::from_cpu(&gpu, &layers.each_ref())?,
            AdamConfig {
                decoupled_weight_decay: true,
                amsgrad: true,
                weight_decay: 0.02,
                ..Default::default()
            },
        )
    };
    let mut a = net()?;
    let mut b = net()?;
    let x = features(53, 13)?;
    let gx = gpu.upload(&x)?;
    let y = (0..53).map(|i| i % 7).collect::<Vec<_>>();
    let samples = GpuSamples::new(&gx, &y)?;
    let mut ids = (0..143).map(|i| (i * 17) % 53).collect::<Vec<_>>();
    for (batch, lr) in [(4, 0.001), (11, 0.0003)] {
        ids.reverse();
        a.set_learning_rate(lr)?;
        b.set_learning_rate(lr)?;
        let mut expected = 0.;
        for group in ids.chunks(batch) {
            let gx = gpu.upload(&x.index_select(0, group)?)?;
            let labels = group.iter().map(|&i| y[i]).collect::<Vec<_>>();
            expected +=
                b.step(&gx, Target::Classes(&labels))?.to_cpu()?.item()? * group.len() as f64;
        }
        let actual = a.train_epoch(&samples, &ids, batch)?;
        assert_eq!(actual, expected / ids.len() as f64);
        assert_eq!(a.steps(), b.steps());
        same(
            &a.model().forward(&gx)?.to_cpu()?,
            &b.model().forward(&gx)?.to_cpu()?,
        )?;
    }
    assert_eq!(a.steps(), 49);
    let mut net = a.into_model();
    net.step(&gx, Target::Classes(&y), 0.01)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn invalid_epoch_does_not_apply_a_partial_update() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&features(3, 13)?)?;
    let net = layers(13, 7)?;
    let model = || GpuMlp::from_cpu(&gpu, &net.each_ref());
    let mut sgd = model()?;
    let before = sgd.forward(&x)?.to_cpu()?;
    assert!(GpuSamples::new(&x, &[0]).is_err());
    let bad = GpuSamples::new(&x, &[0, 1, 7])?;
    let data = GpuSamples::new(&x, &[0, 1, 2])?;
    assert!(sgd.train_epoch(&bad, &[0, 1, 2], 2, 0.1).is_err());
    assert!(model()?.train_epoch(&bad, &[0, 1], 2, 0.1)?.is_finite());
    assert!(
        sgd.train_epoch(&data, &[0, 1, 2], 2, f32::from_bits(1))
            .is_err()
    );
    assert!(sgd.train_epoch(&data, &[0, 1, 2], 2, f32::NAN).is_err());
    assert!(sgd.predict_batches(&data, &[], 1).is_err());
    assert!(sgd.predict_batches(&data, &[0], 0).is_err());
    assert!(
        GpuAdam::new(
            model()?,
            AdamConfig {
                beta1: 1.,
                ..Default::default()
            }
        )
        .is_err()
    );
    let mut adam = GpuAdam::new(sgd, AdamConfig::default())?;
    assert!(adam.set_learning_rate(f64::NAN).is_err());
    assert!(adam.step(&x, Target::Classes(&[0, 0, 7])).is_err());
    assert!(adam.train_epoch(&data, &[0, 1, 2, 3], 1).is_err());
    assert_eq!(adam.steps(), 0);
    same(&before, &adam.model().forward(&x)?.to_cpu()?)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn single_layer_and_frozen_models() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = features(5, 13)?;
    let gx = gpu.upload(&x)?;
    let [layer, _] = layers(13, 7)?;
    layer.weight.set_requires_grad(false)?;
    let mut frozen = GpuMlp::from_cpu(&gpu, &[&layer])?;
    let output = frozen.forward(&gx)?.to_cpu()?;
    for (a, b) in output.data().into_iter().zip(layer.forward(&x)?.data()) {
        assert!((a - b).abs() < 1e-5);
    }
    assert!(frozen.step(&gx, Target::Classes(&[0; 5]), 0.1).is_err());
    same(&output, &frozen.forward(&gx)?.to_cpu()?)?;
    assert!(GpuAdam::new(frozen, AdamConfig::default()).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn host_batches_match_device_steps_with_changing_shapes_and_rates() -> Result<()> {
    let gpu = Gpu::new()?;
    let layers = layers(13, 7)?;
    let make = || GpuMlp::from_cpu(&gpu, &layers.each_ref());
    let mut a = make()?;
    let mut b = make()?;
    let mut c = GpuAdam::new(make()?, AdamConfig::default())?;
    let mut d = GpuAdam::new(make()?, AdamConfig::default())?;
    for (rows, lr) in [
        (64, 0.025),
        (5, 0.025),
        (64, 0.025),
        (5, 0.001),
        (65, 0.002),
    ] {
        let x = features(13, rows)?.transpose(0, 1)?;
        let gx = gpu.upload(&x)?;
        let labels = (0..rows).map(|i| (i * 5) % 7).collect::<Vec<_>>();
        assert_eq!(
            a.train_batch(&x, &labels, lr)?,
            b.step(&gx, Target::Classes(&labels), lr)?
                .to_cpu()?
                .item()?
        );
        same(&a.predict(&x)?, &b.forward(&gx)?.to_cpu()?)?;
        assert_eq!(
            c.train_batch(&x, &labels)?,
            d.step(&gx, Target::Classes(&labels))?.to_cpu()?.item()?
        );
        same(&c.model().predict(&x)?, &d.model().forward(&gx)?.to_cpu()?)?;
    }
    assert_eq!(c.steps(), 5);
    assert!(c.train_batch(&features(2, 13)?, &[0, 7]).is_err());
    assert_eq!(c.steps(), 5);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn sharing_cached_plans_across_threads_keeps_inputs_and_outputs_independent() -> Result<()> {
    let gpu = Gpu::new()?;
    let layers = layers(13, 7)?;
    let model = GpuMlp::from_cpu(&gpu, &layers.each_ref())?;
    std::thread::scope(|scope| {
        let workers = (0..3)
            .map(|id| {
                let model = &model;
                let gpu = &gpu;
                scope.spawn(move || -> Result<()> {
                    for n in [33, 5, 33, 5, 33] {
                        let x = features(n + id, 13)?.narrow(0, id, n)?;
                        let gx = gpu.upload(&x)?;
                        let logits = model.forward(&gx)?;
                        same(&logits.to_cpu()?, &model.predict(&x)?)?;
                    }
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().unwrap()?;
        }
        Ok(())
    })
}
