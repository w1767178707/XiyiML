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
            .map(|i| ((i * 41 + 13) % 97) as f32 / 32. - 1.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (a, b) in actual.data().iter().zip(expected.data()) {
        assert!((a - b).abs() <= 5e-5 * (1. + b.abs()), "{a} vs {b}");
    }
}

fn forward(gpu: &Gpu, layer: impl Module + 'static, shape: &[usize]) -> Result<()> {
    layer.to_dtype(DType::F32)?;
    let x = data(shape)?;
    let fast = layer.accelerate(gpu)?;
    close(&fast.predict(&x)?, &layer.forward(&x)?);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn groups_and_instance_shapes() -> Result<()> {
    let gpu = Gpu::new()?;
    for affine in [false, true] {
        forward(
            &gpu,
            nn::GroupNorm::new(2, 4, 1e-4)?.affine(affine),
            &[3, 4, 2, 5],
        )?;
        forward(
            &gpu,
            nn::GroupNorm::new(1, 4, 1e-4)?.affine(affine),
            &[2, 4],
        )?;
        forward(
            &gpu,
            nn::InstanceNorm1d::new(4, 1e-5)?.affine(affine),
            &[4, 9],
        )?;
        forward(
            &gpu,
            nn::InstanceNorm2d::new(4, 1e-5)?.affine(affine),
            &[3, 4, 5, 2],
        )?;
        forward(
            &gpu,
            nn::InstanceNorm3d::new(4, 1e-5)?.affine(affine),
            &[4, 2, 3, 4],
        )?;
    }
    let layer = nn::InstanceNorm2d::new(4, 1e-5)?;
    let f = layer.accelerate(&gpu)?;
    for shape in [&[3, 4, 1, 1][..], &[3, 5, 2, 2], &[4, 5]] {
        assert!(f.predict(&data(shape)?).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_groups_and_running_instances() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(80);
    let proj = nn::Linear::new(6, 6, true, &mut rng)?;
    let head = nn::Linear::new(24, 3, true, &mut rng)?;
    let group = nn::GroupNorm::new(2, 4, 1e-4)?;
    let mut layer = nn::InstanceNorm1d::new(4, 1e-4)?
        .affine(true)
        .track_running_stats(true)
        .momentum(0.15)?;
    let x = data(&[3, 4, 6])?;
    let labels = [1, 0, 2];
    let input = gpu.upload(&x)?;
    let classes = gpu.class_labels(&labels)?;
    for training in [true, false] {
        layer.set_training(training);
        let mut graph = nn::ForwardGraph::new();
        let h = graph.apply(graph.input(), &proj)?;
        let a = graph.apply(h, &group)?;
        let h = graph.apply(h, &layer)?;
        let b = graph.apply(h, &group)?;
        let sum = graph.add(a, b)?;
        let flat = graph.reshape(sum, &[-1, 24])?;
        graph.apply(flat, &head)?;
        graph.to_dtype(DType::F32)?;
        let mut fast = gpu.accelerate_graph(&graph)?;
        let mut opt = Sgd::new(graph.parameters(), 0.01)?;
        for _ in 0..3 {
            opt.zero_grad();
            let expected = loss::cross_entropy(&graph.forward(&x)?, &labels)?;
            expected.backward()?;
            opt.step()?;
            let start = gpu.transfer_stats();
            let value = fast.step(&input, Target::Resident(&classes), 0.01)?;
            assert_eq!(
                gpu.transfer_stats().since(start),
                TransferStats {
                    submissions: 1,
                    ..Default::default()
                }
            );
            close(&value.to_cpu()?, &expected);
        }
        let state = graph
            .parameters()
            .into_iter()
            .chain([layer.running_mean.clone(), layer.running_var.clone()])
            .collect::<Vec<_>>();
        let expected = state.iter().map(Tensor::copy).collect::<Vec<_>>();
        if training {
            layer.running_mean.assign(&[9.; 4])?;
            layer.running_var.assign(&[8.; 4])?;
        }
        fast.sync_to_cpu()?;
        for (v, w) in state.iter().zip(expected) {
            close(v, &w);
        }
    }
    close(
        &layer.accelerate(&gpu)?.predict(&data(&[4, 1])?)?,
        &layer.forward(&data(&[4, 1])?)?,
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn reused_non_affine_stats_are_updated_in_order() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = nn::InstanceNorm1d::new(4, 1e-4)?
        .affine(false)
        .track_running_stats(true)
        .momentum(0.15)?;
    layer.set_training(true);
    let mut graph = nn::ForwardGraph::new();
    let value = graph.apply(graph.input(), &layer)?;
    graph.apply(value, &layer)?;
    graph.to_dtype(DType::F32)?;
    let x = data(&[3, 4, 6])?;
    let fast = gpu.accelerate_graph(&graph)?;
    close(&fast.predict(&x)?, &graph.forward(&x)?);
    let mean = layer.running_mean.copy();
    let var = layer.running_var.copy();
    fast.sync_to_cpu()?;
    close(&mean, &layer.running_mean);
    close(&var, &layer.running_var);
    Ok(())
}
