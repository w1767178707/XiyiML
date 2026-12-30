use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ForwardGraph, Module, StepMode},
    random::Rng,
    snn::{
        layer::{MultiStep, SpikeCountToBinary, TemporalBinSum},
        normalization::{BatchNormThroughTime, TemporalEffectiveBatchNorm},
    },
};
use xiyiml_gpu::{Gpu, Target};

fn close(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    if a.dtype() == DType::I64 {
        assert_eq!(a.data_i64()?, b.data_i64()?);
    } else {
        for (x, y) in a.data().into_iter().zip(b.data()) {
            assert!((x - y).abs() < 5e-5 * (1. + y.abs()), "{x} vs {y}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cached_slots_follow_live_mode_in_both_directions() -> Result<()> {
    fn check<M: Module + Copy + 'static>(gpu: &Gpu, mut layer: M) -> Result<()> {
        layer.set_step_mode(StepMode::TimeLast);
        let mut reference = layer;
        let mut graph = ForwardGraph::new();
        graph.apply(graph.input(), &layer)?;
        let mut model = gpu.accelerate_graph(&graph)?;
        let x = Tensor::from_f32_slice(&[0., 1., 2., 2., 0., 1.], &[2, 1, 3])?;
        let gx = gpu.upload(&x)?;
        x.set_requires_grad(true)?;
        for train in [true, false, false, true] {
            let before = gpu.transfer_stats();
            model.set_training(train)?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (
                    stats.uploaded_bytes,
                    stats.downloaded_bytes,
                    stats.submissions,
                    stats.waits
                ),
                (0, 0, 0, 0)
            );
            assert_eq!(model.is_training(), train);
            assert!(layer.is_training());
            if train {
                reference.train()
            } else {
                reference.eval()
            }
            x.zero_grad();
            let y = reference.forward(&x)?;
            close(&model.predict(&x)?, &y)?;
            let dy = Tensor::full(&y.shape(), 1., DType::F32)?;
            y.backward_with_grad(&dy.data())?;
            let result = model.vjp(&[&gx], &[&gpu.upload(&dy)?])?;
            let dx = result.inputs[0].as_ref().unwrap().to_cpu()?;
            assert_eq!(dx.data(), x.grad().unwrap());
        }
        Ok(())
    }
    let gpu = Gpu::new()?;
    for always in [false, true] {
        check(&gpu, SpikeCountToBinary::new(2)?.always_convert(always))?;
        check(&gpu, TemporalBinSum::new(2)?.always_convert(always))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn eval_pauses_stream_and_sync_preserves_training_draws() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = nn::Dropout::new(0.5, 43)?;
    let reference = nn::Dropout::new(0.5, 43)?;
    layer.eval();
    let mut model = gpu.accelerate(&layer)?;
    let x = Tensor::full(&[3, 13], 1., DType::F32)?;
    close(&model.predict(&x)?, &x)?;
    for _ in 0..3 {
        model.train()?;
        close(&model.predict(&x)?, &reference.forward(&x)?)?;
        model.eval()?;
        close(&model.predict(&x)?, &x)?;
        model.sync_to_cpu()?;
        assert_eq!(reference.rng_states(), layer.rng_states());
        assert!(!layer.is_training());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tracked_statistics_and_random_layers_survive_eval_and_resume() -> Result<()> {
    fn check<M: Module + 'static>(
        gpu: &Gpu,
        make: impl Fn() -> Result<M>,
        shape: &[usize],
    ) -> Result<()> {
        let (mut layer, mut reference) = (make()?, make()?);
        for m in [&mut layer, &mut reference] {
            m.to_dtype(DType::F32)?;
            m.eval();
        }
        let mut model = gpu.accelerate(&layer)?;
        let x = Tensor::from_f32_values(
            (0..shape.iter().product())
                .map(|i| ((i * 37) % 23) as f32 / 7. - 1.)
                .collect(),
            shape.to_vec(),
        )?;
        for train in [false, true, false, true, false] {
            if train {
                reference.train()
            } else {
                reference.eval()
            }
            model.set_training(train)?;
            close(&model.predict(&x)?, &reference.forward(&x)?)?;
            model.sync_to_cpu()?;
            assert_eq!(reference.rng_states(), layer.rng_states());
            for ((name, a), (key, b)) in layer.named_buffers().iter().zip(reference.named_buffers())
            {
                assert_eq!(name, &key);
                close(a, &b)?;
            }
        }
        Ok(())
    }
    let gpu = Gpu::new()?;
    check(&gpu, || nn::BatchNorm1d::new(2, 1e-5, 0.1), &[4, 2])?;
    check(
        &gpu,
        || {
            nn::InstanceNorm1d::new(2, 1e-4)?
                .track_running_stats(true)
                .momentum(0.15)
        },
        &[4, 2, 3],
    )?;
    check(&gpu, || nn::RRelu::new(0.1, 0.3, 665), &[3, 7])?;
    check(
        &gpu,
        || {
            let mut cfg = nn::RecurrentConfig::new(3, 4);
            cfg.dropout = 0.3;
            cfg.num_layers = 2;
            nn::Gru::new(cfg, &mut Rng::new(77))
        },
        &[2, 3, 3],
    )?;
    check(
        &gpu,
        || {
            Ok(MultiStep::new(nn::BatchNorm2d::with_momentum(
                2, 1e-5, None,
            )?))
        },
        &[2, 3, 2, 2, 2],
    )?;
    check(
        &gpu,
        || {
            let mut m = TemporalEffectiveBatchNorm::new(3, 2)?;
            m.set_step_mode(StepMode::TimeMajor);
            Ok(m)
        },
        &[3, 4, 2],
    )?;
    check(
        &gpu,
        || {
            let mut m = BatchNormThroughTime::new(3, 2)?;
            m.set_step_mode(StepMode::TimeMajor);
            Ok(m)
        },
        &[3, 4, 2],
    )?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn adam_keeps_updated_parameters_moments_and_checkpoint_mode() -> Result<()> {
    let gpu = Gpu::new()?;
    let source = nn::Sequential::new()
        .add(nn::Dropout::new(0.25, 31)?)
        .add(nn::Linear::new(3, 2, true, &mut Rng::new(17))?);
    source.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate(&source)?;
    let mut opt = model.adam(Default::default())?;
    let x = Tensor::full(&[4, 3], 1., DType::F32)?;
    let gx = gpu.upload(&x)?;
    let target = gpu.upload(&Tensor::full(&[4, 2], 4., DType::F32)?)?;
    let path = std::env::temp_dir().join(format!("xiyi-live-mode-{}.nfg", std::process::id()));
    opt.eval()?;
    let baseline = opt.model().predict(&x)?;
    opt.train()?;
    opt.step(&gx, Target::Mse(&target))?;
    opt.eval()?;
    assert!(!opt.is_training());
    let updated = opt.model().predict(&x)?;
    assert_ne!(baseline.data(), updated.data());
    opt.save_checkpoint(&path, &Default::default())?;
    opt.train()?;
    assert!(opt.load_checkpoint(&path).is_err());
    assert_eq!(opt.steps(), 1);
    opt.step(&gx, Target::Mse(&target))?;
    opt.eval()?;
    let expected = opt.model().predict(&x)?;
    let _ = opt.load_checkpoint(&path)?;
    std::fs::remove_file(path).unwrap();
    close(&opt.model().predict(&x)?, &updated)?;
    opt.train()?;
    opt.step(&gx, Target::Mse(&target))?;
    opt.eval()?;
    assert_eq!(opt.steps(), 2);
    close(&opt.model().predict(&x)?, &expected)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn hybrid_failure_is_atomic() -> Result<()> {
    #[derive(Debug)]
    struct Host;
    impl Module for Host {
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            x.add(x)
        }
        fn parameters(&self) -> Vec<Tensor> {
            vec![]
        }
    }
    let gpu = Gpu::new()?;
    let source = nn::Sequential::new()
        .add(nn::Dropout::new(1., 42)?)
        .add(Host);
    let mut model = gpu.hybrid(&source)?;
    assert!(model.eval().is_err());
    assert!(model.is_training());
    let x = Tensor::full(&[4, 3], 1., DType::F32)?;
    close(&model.predict(&x)?, &source.forward(&x)?)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn registered_kernel_requires_its_own_mode_contract() -> Result<()> {
    use xiyiml_gpu::{GpuOperator, GpuRegistry, GpuTensor};
    #[derive(Debug)]
    struct Custom(bool);
    impl Module for Custom {
        fn parameters(&self) -> Vec<Tensor> {
            vec![]
        }
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            x.scale(0.5)
        }
    }
    impl GpuOperator for Custom {
        fn mode_independent(&self) -> bool {
            self.0
        }
        fn frame_local(&self) -> bool {
            true
        }
        fn forward(&self, x: &GpuTensor, _: &[GpuTensor]) -> Result<GpuTensor> {
            x.scale(0.5)
        }
        fn backward(
            &self,
            _: &GpuTensor,
            _: &GpuTensor,
            dy: &GpuTensor,
            _: &[GpuTensor],
        ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
            Ok((dy.scale(0.5)?, vec![]))
        }
    }
    let gpu = Gpu::new()?;
    let mut graph = ForwardGraph::new();
    let slots = SpikeCountToBinary::new(2)?;
    let y = graph.apply(graph.input(), &slots)?;
    graph.apply(y, &Custom(true))?;
    let x = Tensor::full(&[2, 1, 1], 1., DType::F32)?;
    for declared in [false, true] {
        let mut registry = GpuRegistry::default();
        registry.register(move |_: &Custom| Ok(Custom(declared)))?;
        let mut model = gpu.accelerate_graph_with(&graph, &registry)?;
        assert_eq!(model.eval().is_ok(), declared);
        assert_eq!(model.predict(&x)?.shape()[0], if declared { 4 } else { 2 });
    }
    Ok(())
}
