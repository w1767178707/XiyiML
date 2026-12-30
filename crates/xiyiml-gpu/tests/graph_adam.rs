use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Module, Sequential, Silu},
    optim::{Adam, AdamConfig, Optimizer},
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Gpu, Target};

fn input(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 83 + 37) % 131) as f32 / 39. - 0.8)
            .collect(),
        shape.to_vec(),
    )
}

fn close(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (i, (a, b)) in actual.data().into_iter().zip(expected.data()).enumerate() {
        assert!(
            (a - b).abs() < 4e-5 * (1. + b.abs()),
            "value {i}: {a} vs {b}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn adam_variants_reuse_parameters_and_respect_frozen_layers() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[7, 4])?;
    let target = input(&[7, 3])?;
    let gx = gpu.upload(&x)?;
    let gt = gpu.upload(&target)?;
    let labels = [1, 2, 0, 1, 2, 0, 2];
    let ids = gpu.class_labels(&labels)?;
    for (amsgrad, decoupled) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut rng = Rng::new(122);
        let h = Linear::new(4, 4, true, &mut rng)?;
        let head = Linear::new(4, 3, true, &mut rng)?;
        let mut g = ForwardGraph::new();
        let a = g.apply(g.input(), &h)?;
        let b = g.apply(a, &h)?;
        let c = g.add(a, b)?;
        g.apply(c, &head)?;
        g.to_dtype(DType::F32)?;
        head.bias.as_ref().unwrap().set_requires_grad(false)?;
        let cfg = AdamConfig {
            learning_rate: 0.002,
            weight_decay: 0.02,
            amsgrad,
            decoupled_weight_decay: decoupled,
            epsilon: 1e-5,
            ..Default::default()
        };
        let mut model = gpu.accelerate_graph(&g)?;
        let mut opt = model.adam(cfg.clone())?;
        let mut cpu = Adam::with_config(g.trainable_parameters()?, cfg)?;
        assert!(gpu.bind_replay(|| opt.step(&gx, Target::Mse(&gt))).is_err());
        assert!(
            gpu.batch(|| opt.step_many(&gx, Target::Mse(&gt), 17))
                .is_err()
        );
        assert!(opt.step(&gx, Target::Classes(&[1, 2])).is_err());
        assert!(opt.set_learning_rate(f64::NAN).is_err());
        head.bias.as_ref().unwrap().set_requires_grad(true)?;
        assert!(opt.step(&gx, Target::Mse(&gt)).is_err());
        head.bias.as_ref().unwrap().set_requires_grad(false)?;
        assert_eq!(opt.steps(), 0);
        for i in 0..6 {
            if i == 2 {
                opt.set_learning_rate(0.0004)?;
                cpu.set_learning_rate(0.0004)?;
            }
            cpu.zero_grad();
            let scores = g.forward(&x)?;
            let (loss, obj) = if i < 3 {
                (loss::mse(&scores, &target)?, Target::Mse(&gt))
            } else {
                (
                    loss::cross_entropy(&scores, &labels)?,
                    Target::Resident(&ids),
                )
            };
            loss.backward()?;
            cpu.step()?;
            close(&opt.step(&gx, obj)?.to_cpu()?, &loss);
        }
        assert_eq!(opt.steps(), 6);
        let expected = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
        opt.model().sync_to_cpu()?;
        for (v, w) in g.parameters().iter().zip(expected) {
            close(v, &w);
        }
        drop(opt);
        let mut fresh = model.adam(Default::default())?;
        assert_eq!(fresh.steps(), 0);
        assert!(fresh.train_batch(&x, &labels)?.is_finite());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_plif_bptt_updates_once_per_step() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(234);
    let h = Linear::new(4, 5, true, &mut rng)?;
    let cell = SpikingLayer::sequence(Neuron::parametric_lif(
        2.4,
        true,
        Default::default(),
        DType::F32,
    )?);
    let mut g = ForwardGraph::new();
    let a = g.apply(g.input(), &h)?;
    let b = g.apply(a, &cell)?;
    let c = g.add(a, b)?;
    let d = g.apply(c, &cell)?;
    let y = g.add(b, d)?;
    g.mean_dim(y, 1, false)?;
    g.to_dtype(DType::F32)?;
    let x = input(&[6, 9, 4])?;
    let labels = [1, 2, 0, 4, 3, 4];
    let cfg = AdamConfig {
        epsilon: 1e-5,
        ..Default::default()
    };
    let mut cpu = Adam::with_config(g.trainable_parameters()?, cfg.clone())?;
    let mut model = gpu.accelerate_graph(&g)?;
    let mut opt = model.adam(cfg)?;
    let batches = gpu.samples(&x, &labels)?.batches(&[0, 1, 2, 3, 4, 5], 6)?;
    let before = gpu.transfer_stats();
    let losses = opt.train_epochs(&batches, 5)?;
    let cost = gpu.transfer_stats().since(before);
    assert_eq!(
        (cost.submissions, cost.downloaded_bytes, cost.waits),
        (1, 0, 0)
    );
    assert_eq!(opt.steps(), 5);
    for value in losses.to_cpu()?.data() {
        cpu.zero_grad();
        let objective = loss::cross_entropy(&g.forward(&x)?, &labels)?;
        assert!((value - objective.item()?).abs() < 3e-5);
        objective.backward()?;
        cpu.step()?;
    }
    let expected = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
    opt.model().sync_to_cpu()?;
    for (a, b) in g.parameters().iter().zip(expected) {
        close(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_adam_tail_regression_matches_individual_updates() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[8, 4])?;
    let y = input(&[8, 3])?;
    let batches = gpu
        .regression(&x, &y)?
        .batches(&(0..8).collect::<Vec<_>>(), 3)?;
    for mlp in [false, true] {
        let mut rng = Rng::new(451);
        let mut net = Sequential::new().add(Linear::new(4, 6, false, &mut rng)?);
        if mlp {
            net = net.add(xiyiml::nn::Relu);
        } else {
            net = net.add(Silu);
        }
        let net = net.add(Linear::new(6, 3, true, &mut rng)?);
        net.to_dtype(DType::F32)?;
        let mut full = gpu.accelerate(&net)?;
        let mut reference = gpu.accelerate(&net)?;
        let mut opt = full.adam(Default::default())?;
        let mut check = reference.adam(Default::default())?;
        assert!(opt.fit(&batches, 0).is_err());
        for epoch in opt.fit(&batches, 4)? {
            let mut total = 0.;
            for (i, n) in [(0, 3), (3, 3), (6, 2)] {
                let gx = gpu.upload(&x.narrow(0, i, n)?)?;
                let gy = gpu.upload(&y.narrow(0, i, n)?)?;
                total += check.step(&gx, Target::Mse(&gy))?.to_cpu()?.item()? * n as f64;
            }
            assert!((epoch - total / 8.).abs() < 1e-5);
        }
        assert_eq!(opt.steps(), 12);
        close(&opt.model().predict(&x)?, &check.model().predict(&x)?);
    }
    Ok(())
}
