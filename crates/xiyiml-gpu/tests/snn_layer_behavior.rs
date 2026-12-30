use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Module, StepMode},
    snn::{
        functional::{self as cpu, Kernel, SimilarityLoss},
        layer::{SpikeCountToBinary, TemporalBinSum},
        normalization::TemporalEffectiveBatchNorm,
        quantize::Quantizer as Q,
    },
};
use xiyiml_gpu::{Gpu, losses};

fn near(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1. + y.abs()), "{i}: {x} vs {y}");
    }
}

fn vjp<M: Module + 'static>(gpu: &Gpu, layer: &M, x: &Tensor) -> Result<()> {
    x.set_requires_grad(true)?;
    x.zero_grad();
    let y = layer.forward(x)?;
    let dy = Tensor::from_f32_values(
        (0..y.numel()).map(|i| (i as f32 + 1.) / 8.).collect(),
        y.shape(),
    )?;
    y.backward_with_grad(&dy.data())?;
    let mut graph = ForwardGraph::new();
    graph.apply(graph.input(), layer)?;
    let model = gpu.accelerate_graph(&graph)?;
    let (gx, gd) = (gpu.upload(x)?, gpu.upload(&dy)?);
    let actual = model.forward(&gx)?.to_cpu()?;
    assert_eq!(actual.shape(), y.shape());
    near(&actual.data(), &y.data(), 3e-5);
    let result = model.vjp(&[&gx], &[&gd])?;
    let grad = result.inputs[0].as_ref().unwrap().to_cpu()?;
    near(&grad.data(), &x.grad().unwrap(), 5e-5);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn time_layout_and_ste_graph_vjp() -> Result<()> {
    let gpu = Gpu::new()?;
    for (mode, shape) in [
        (StepMode::TimeMajor, [3, 2, 2]),
        (StepMode::BatchFirst, [2, 3, 2]),
        (StepMode::TimeLast, [2, 2, 3]),
    ] {
        let x = Tensor::from_f32_values((0..12).map(|v| v as f32 / 4.).collect(), shape.to_vec())?;
        let mut a = SpikeCountToBinary::new(2)?.always_convert(true);
        let mut b = TemporalBinSum::new(2)?.always_convert(true);
        let mut norm = TemporalEffectiveBatchNorm::new(3, 2)?;
        norm.to_dtype(DType::F32)?;
        norm.eval();
        norm.scale.assign(&[1.25, -0.5, 2.])?;
        a.set_step_mode(mode);
        b.set_step_mode(mode);
        norm.set_step_mode(mode);
        vjp(&gpu, &a, &x)?;
        vjp(&gpu, &b, &x)?;
        vjp(&gpu, &norm, &x)?;
    }
    let x = Tensor::from_f32_slice(&[-0.75, -0.5, 0.125, 0.25, 0.5, 0.75, 1.5], &[1, 7])?;
    for q in [
        Q::Round,
        Q::Floor,
        Q::Ceil,
        Q::Step(0.5),
        Q::KBit(3),
        Q::Clamp {
            min: -0.5,
            max: 0.75,
        },
    ] {
        vjp(&gpu, &q, &x)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn pairwise_losses_and_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_slice(
        &[0.125, 0.5, 0.25, 0.75, 0.25, 0.125, 0.25, 0.5, 0.625],
        &[3, 3],
    )?;
    x.set_requires_grad(true)?;
    let labels = Tensor::from_f32_slice(&[0.75, 0.25, 0.5, 0.5, 0.05, 0.95], &[3, 2])?;
    let (gx, gy) = (gpu.upload(&x)?, gpu.upload(&labels)?);
    let classes = Tensor::from_f32_slice(&[1., 0., 0., 0., 1., 0., 0., 0., 1.], &[3, 3])?;
    let gc = gpu.upload(&classes)?;
    for k in [
        Kernel::Linear,
        Kernel::Polynomial(3),
        Kernel::Gaussian(1.25),
        Kernel::Sigmoid(0.75),
    ] {
        let cpu = cpu::kernel_dot_product(&x, &x, k)?;
        near(
            &cpu.data(),
            &losses::kernel_dot_product(&gx, &gx, k)?.to_cpu()?.data(),
            1e-5,
        );
        for loss in [SimilarityLoss::Mse, SimilarityLoss::L1, SimilarityLoss::Bce] {
            let (target, gt) = if matches!(loss, SimilarityLoss::Bce) {
                (&classes, &gc)
            } else {
                (&labels, &gy)
            };
            x.zero_grad();
            let expected = cpu::spike_similar_loss(&x, target, k, loss)?;
            expected.backward()?;
            let before = gpu.transfer_stats();
            let (actual, grads) = losses::spike_similar_loss(&gx, gt, k, loss)?;
            let delta = gpu.transfer_stats().since(before);
            assert_eq!((delta.uploaded_bytes, delta.downloaded_bytes), (0, 0));
            near(&expected.data(), &actual.to_cpu()?.data(), 2e-4);
            near(&x.grad().unwrap(), &grads[0].to_cpu()?.data(), 5e-4);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn poisson_shared_graph_and_replay_consume_one_stream() -> Result<()> {
    use xiyiml::snn::encoding::PoissonEncoder;
    use xiyiml_gpu::GpuTrainingState;
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_slice(
        &[
            -1., 0., 0.25, 0.75, 1., 1.5, 0.51, 0.24, 0.87, 0.09, 0.28, 0.53,
        ],
        &[2, 6],
    )?;
    let left = PoissonEncoder::new(27);
    let right = PoissonEncoder::new(27);
    let mut g = ForwardGraph::new();
    let a = g.apply(g.input(), &right)?;
    let b = g.apply(g.input(), &right)?;
    g.concat(a, b, 1)?;
    let mut dev = gpu.accelerate_graph(&g)?;
    let sample = || Tensor::concat(&[left.forward(&x)?, left.forward(&x)?], 1);
    let expected = Tensor::stack(&[sample()?, sample()?, sample()?], 0)?;
    let actual = dev.predict_many(&[x.clone(), x.clone(), x.clone()])?;
    assert_eq!(actual.data(), expected.data());
    dev.sync_to_cpu()?;
    assert_eq!(left.state(), right.state());
    let path = std::env::temp_dir().join(format!("xiyi-bernoulli-{}.ckpt", std::process::id()));
    assert!(dev.ema(0.9).is_err());
    let stateless = Q::Round;
    let empty = gpu.accelerate(&stateless)?;
    assert!(empty.ema(0.9).is_err());
    assert!(
        empty
            .save_checkpoint(&path, &GpuTrainingState::default())
            .is_err()
    );
    dev.save_checkpoint(&path, &GpuTrainingState::default())?;
    let expected = sample()?;
    assert_eq!(dev.predict(&x)?.data(), expected.data());
    let restored = dev.load_checkpoint(&path);
    let _ = std::fs::remove_file(&path);
    let _state = restored?;
    assert_eq!(dev.predict(&x)?.data(), expected.data());
    dev.sync_to_cpu()?;
    assert_eq!(left.state(), right.state());
    Ok(())
}
