use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuMlp, Target, TransferStats};

fn data(dims: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..dims.iter().product())
            .map(|i| ((i * 73 + seed) % 101) as f32 / 128. - 0.375)
            .collect(),
        dims.to_vec(),
    )
}

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (i, (x, y)) in a.data().into_iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() < 3e-5 * (1. + y.abs()),
            "index {i}: {x} vs {y}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tiled_products_and_epilogues() -> Result<()> {
    let gpu = Gpu::new()?;
    for [m, n, k] in [
        [1, 10, 4],
        [15, 7, 36],
        [32, 128, 256],
        [32, 10, 128],
        [32, 10, 127],
        [256, 32, 32],
        [512, 32, 64],
        [513, 32, 64],
        [64, 128, 16],
        [128, 64, 48],
        [128, 128, 80],
        [65, 72, 68],
        [66, 64, 64],
        [127, 68, 68],
        [129, 68, 68],
        [36, 36, 4],
        [97, 124, 8],
        [161, 132, 28],
        [247, 248, 512],
        [513, 516, 68],
        [129, 71, 67],
        [33, 71, 1],
        [64, 65, 8],
        [65, 63, 9],
        [67, 129, 15],
        [123, 129, 17],
        [173, 257, 513],
        [512, 256, 1024],
        [256, 512, 256],
    ] {
        let a = data(&[m, k], 1)?;
        let b = data(&[k, n], 2)?;
        let bias = data(&[n], 4)?;
        let reference = a.matmul(&b)?;
        let x = gpu.upload(&a)?;
        let y = gpu.upload(&b)?;
        let w = gpu.upload(&b.transpose(0, 1)?)?;
        let d = gpu.upload(&bias)?;
        let start = gpu.transfer_stats();
        let out = x.matmul(&y)?;
        let fused = x.linear_relu(&w, Some(&d))?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        close(&out.to_cpu()?, &reference);
        close(&fused.to_cpu()?, &reference.add(&bias)?.relu()?);
        close(&x.linear(&w, None)?.to_cpu()?, &reference);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn odd_batch_hidden_grad_and_weight_updates() -> Result<()> {
    let gpu = Gpu::new()?;
    check_updates(&gpu, 68, 72, 76)?;
    check_updates(&gpu, 65, 67, 71)
}

fn check_updates(gpu: &Gpu, input: usize, hidden: usize, classes: usize) -> Result<()> {
    let mut rng = Rng::new(13);
    let layers = [
        Linear::new(input, hidden, true, &mut rng)?,
        Linear::new(hidden, classes, false, &mut rng)?,
    ];
    for l in &layers {
        l.to_dtype(DType::F32)?;
    }
    let refs = layers.each_ref();
    let mut model = GpuMlp::from_cpu(gpu, &refs)?;
    let params = layers
        .iter()
        .flat_map(Module::parameters)
        .collect::<Vec<_>>();
    let mut opt = Sgd::new(params.clone(), 0.01)?;
    for rows in [7, 10, 32, 65, 66, 67, 79, 97, 128] {
        let x = data(&[rows, input], rows)?;
        let y = (0..rows).map(|i| i % classes).collect::<Vec<_>>();
        opt.zero_grad();
        let logits = layers[1].forward(&layers[0].forward_relu(&x)?)?;
        let loss = loss::cross_entropy(&logits, &y)?;
        loss.backward()?;
        opt.step()?;
        let batch = gpu.upload(&x)?;
        close(&model.forward(&batch)?.to_cpu()?, &logits);
        let update = model.step(&batch, Target::Classes(&y), 0.01)?;
        close(&update.to_cpu()?, &loss);
    }
    let expected = params.iter().map(Tensor::copy).collect::<Vec<_>>();
    model.copy_to(&refs)?;
    for (a, b) in params.iter().zip(expected) {
        close(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn batched_tiles_broadcast_and_both_input_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    for (a, b) in [
        ([2, 3, 64, 64], [2, 3, 64, 64]),
        ([2, 1, 256, 256], [1, 2, 256, 512]),
        ([1, 1, 67, 68], [2, 3, 68, 72]),
        ([2, 3, 67, 68], [1, 1, 68, 72]),
        ([1, 3, 67, 68], [2, 1, 68, 72]),
    ] {
        let x = data(&a, 9)?;
        let y = data(&b, 17)?;
        let z = gpu.matmul(&gpu.upload(&x)?, &gpu.upload(&y)?)?;
        close(&z.to_cpu()?, &x.matmul(&y)?);
    }
    let mut rng = Rng::new(77);
    let left = Linear::new(64, 68, false, &mut rng)?;
    let right = Linear::new(64, 72, false, &mut rng)?;
    for shared in [false, true] {
        let mut graph = ForwardGraph::new();
        let a = graph.apply_named(graph.input(), "left", &left)?;
        let b = graph.apply_named(graph.input(), "right", &right)?;
        let a = if shared {
            graph.mean_dim(a, 0, true)?
        } else {
            a
        };
        let z = graph.matmul(a, b)?;
        graph.mean_dim(z, 1, false)?;
        graph.to_dtype(DType::F32)?;
        let mut net = gpu.accelerate_graph(&graph)?;
        let mut opt = Sgd::new(graph.parameters(), 0.01)?;
        let x = data(&[3, 68, 64], 6)?;
        let labels = [5, 7, 14];
        opt.zero_grad();
        let expected = graph.forward(&x)?;
        let cost = loss::cross_entropy(&expected, &labels)?;
        cost.backward()?;
        opt.step()?;
        let params = graph
            .parameters()
            .iter()
            .map(Tensor::copy)
            .collect::<Vec<_>>();
        close(&net.predict(&x)?, &expected);
        assert!((net.train_batch(&x, &labels, 0.01)? - cost.item()?).abs() < 1e-4);
        net.sync_to_cpu()?;
        for (a, b) in graph.parameters().iter().zip(params) {
            close(a, &b);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn wide_plain_and_cross_broadcast() -> Result<()> {
    let gpu = Gpu::new()?;
    for (left, right) in [
        (vec![1024, 264], vec![264, 1024]),
        (vec![1024, 256], vec![256, 2048]),
        (vec![2, 1, 512, 264], vec![1, 4, 264, 512]),
        (vec![4, 1024, 256], vec![256, 512]),
        (vec![4, 512, 272], vec![272, 1024]),
        (vec![2, 512, 280], vec![2, 280, 2048]),
    ] {
        let a = data(&left, 31)?;
        let b = data(&right, 63)?;
        let expected = a.matmul(&b)?;
        let actual = gpu.upload(&a)?.matmul(&gpu.upload(&b)?)?.to_cpu()?;
        assert_eq!(expected.shape(), actual.shape());
        assert!(expected.data() == actual.data());
    }
    Ok(())
}
