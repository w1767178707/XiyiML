use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, Target, TransferStats};

fn data(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 43 + 7) % 123) as f32 / 31. - 2.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    if a.dtype() == DType::I64 {
        assert_eq!(a.data_i64().unwrap(), b.data_i64().unwrap());
        return;
    }
    for (x, y) in a.data().into_iter().zip(b.data()) {
        assert!((x - y).abs() <= 4e-5 * (1. + y.abs()), "{x} vs {y}");
    }
}

fn check(gpu: &Gpu, layer: impl Module + 'static, shape: &[usize]) -> Result<()> {
    layer.to_dtype(DType::F32)?;
    let fast = layer.accelerate(gpu)?;
    let x = data(shape)?;
    close(&fast.predict(&x)?, &layer.forward(&x)?);
    let states = layer.named_buffers();
    let expected = states.iter().map(|(_, v)| v.copy()).collect::<Vec<_>>();
    fast.sync_to_cpu()?;
    for ((_, v), w) in states.iter().zip(&expected) {
        close(v, w);
    }
    Ok(())
}

use xiyiml::snn::normalization::{
    BatchNormThroughTime as Bntt, TemporalEffectiveBatchNorm as Tebn, TemporalNormConfig,
};
fn training(norm: impl Module + 'static, gpu: &Gpu) -> Result<()> {
    let mut rng = Rng::new(74);
    let proj = nn::Linear::new(3, 3, true, &mut rng)?;
    let head = nn::Linear::new(24, 3, true, &mut rng)?;
    let mut graph = nn::ForwardGraph::new();
    let x = graph.apply(graph.input(), &proj)?;
    let h = graph.apply(x, &norm)?;
    let y = graph.reshape(h, &[-1, 24])?;
    graph.apply(y, &head)?;
    graph.to_dtype(DType::F32)?;
    let mut fast = gpu.accelerate_graph(&graph)?;
    let mut opt = Sgd::new(graph.parameters(), 0.01)?;
    let labels = [2, 0, 1, 0];
    let x = data(&[4, 4, 2, 3])?;
    let gx = gpu.upload(&x)?;
    let target = gpu.class_labels(&labels)?;
    assert!(fast.step(&gx, Target::Classes(&[3; 4]), 0.01).is_err());
    for i in 0..4 {
        let z = x.add_scalar(0.2 * i as f64)?;
        opt.zero_grad();
        let expected = loss::cross_entropy(&graph.forward(&z)?, &labels)?;
        expected.backward()?;
        opt.step()?;
        let gz = gpu.upload(&z)?;
        let before = gpu.transfer_stats();
        let actual = fast.step(&gz, Target::Resident(&target), 0.01)?;
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(&actual.to_cpu()?, &expected);
    }
    let params = graph
        .parameters()
        .into_iter()
        .chain(norm.named_buffers().into_iter().map(|(_, v)| v))
        .collect::<Vec<_>>();
    let copies = params.iter().map(Tensor::copy).collect::<Vec<_>>();
    fast.sync_to_cpu()?;
    for (v, w) in params.iter().zip(&copies) {
        close(v, w);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn sequence_shapes_modes_and_running_statistics() -> Result<()> {
    let gpu = Gpu::new()?;
    for affine in [true, false] {
        for track_running_stats in [true, false] {
            let cfg = TemporalNormConfig {
                affine,
                track_running_stats,
                ..Default::default()
            };
            let l = Tebn::with_config(3, 4, cfg)?;
            check(&gpu, l, &[2, 3, 4, 2, 2, 3])?;
            for (mode, s) in [
                (nn::StepMode::BatchFirst, vec![4, 3, 4]),
                (nn::StepMode::TimeLast, vec![2, 4, 5, 2, 3]),
                (nn::StepMode::TimeMajor, vec![3, 2, 4, 2]),
            ] {
                let mut n = Bntt::with_config(5, 4, cfg)?;
                n.set_step_mode(mode);
                check(&gpu, n, &s)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn learned_scales_and_frame_weights_train_without_readback() -> Result<()> {
    let gpu = Gpu::new()?;
    for train in [true, false] {
        let mut te = Tebn::new(4, 2)?;
        te.scale.assign(&[0., -0.5, 0.4, 0.75])?;
        te.set_training(train);
        training(te, &gpu)?;
        let mut bt = Bntt::new(5, 2)?;
        bt.set_training(train);
        training(bt, &gpu)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn invalid_frames_do_not_advance_state() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut norm = Bntt::new(3, 2)?;
    norm.to_dtype(DType::F32)?;
    let plan = norm.accelerate(&gpu)?;
    for s in [vec![2, 4, 2], vec![2, 3, 3], vec![1, 3, 2], vec![2, 3]] {
        assert!(plan.predict(&data(&s)?).is_err());
    }
    plan.sync_to_cpu()?;
    for (_, t) in norm.named_buffers() {
        if t.dtype() == DType::I64 {
            assert_eq!(t.data_i64()?, [0]);
        }
    }
    drop(plan);
    norm.set_step_mode(nn::StepMode::Single);
    assert!(norm.accelerate(&gpu).is_err());
    Ok(())
}
