use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{AttentionOptions, ForwardGraph, Linear, Module, Silu},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target, TransferStats};

fn close(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (a, b) in actual.data().iter().zip(expected.data()) {
        assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} vs {b}");
    }
}
fn data(shape: &[usize], i: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|j| ((j * 113 + i * 17) % 97) as f32 / 61. - 0.7)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn named_attention_classifier() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(3);
    let qkv = Linear::new(8, 24, true, &mut rng)?;
    let head = Linear::new(8, 4, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let x = g.input();
    let proj = g.apply_named(x, "qkv", &qkv)?;
    let mut parts = vec![];
    for start in [0, 8, 16] {
        let h = g.narrow(proj, 2, start, 8)?;
        let h = g.reshape(h, &[-1, 5, 2, 4])?;
        parts.push(g.permute(h, &[0, 2, 1, 3])?);
    }
    let y = g.scaled_dot_product_attention(
        parts[0],
        parts[1],
        parts[2],
        AttentionOptions {
            causal: true,
            ..Default::default()
        },
    )?;
    let y = g.permute(y, &[0, 2, 1, 3])?;
    let y = g.reshape(y, &[-1, 5, 8])?;
    let y = g.add(x, y)?;
    let y = g.mean_dim(y, 1, false)?;
    g.apply_named(y, "head", &head)?;
    g.to_dtype(DType::F32)?;
    let mut fast = gpu.accelerate_graph(&g)?;
    let mut opt = Sgd::new(g.parameters(), 0.015)?;
    let mut saved = vec![];
    for (i, rows) in [4, 4, 2, 4, 2, 4].into_iter().enumerate() {
        let input = data(&[rows, 5, 8], i)?;
        let labels = (0..rows).map(|j| (i + j) % 4).collect::<Vec<_>>();
        opt.zero_grad();
        let y = g.forward(&input)?;
        let loss = loss::cross_entropy(&y, &labels)?;
        loss.backward()?;
        opt.step()?;
        let gx = gpu.upload(&input)?;
        let target = gpu.class_labels(&labels)?;
        let start = gpu.transfer_stats();
        let out = fast.forward(&gx)?;
        let value = fast.step(&gx, Target::Resident(&target), 0.015)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        saved.push((out, y, value, loss));
    }
    fast.clear_cache();
    for (out, y, value, loss) in saved {
        close(&out.to_cpu()?, &y);
        close(&value.to_cpu()?, &loss);
    }
    let expected = g.parameters().iter().map(|p| p.copy()).collect::<Vec<_>>();
    fast.sync_to_cpu()?;
    for (a, b) in g.parameters().iter().zip(expected) {
        close(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cached_targets_freeze_and_shapes() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(15);
    let layer = Linear::new(5, 3, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let a = g.apply(g.input(), &layer)?;
    let a = g.apply(a, &Silu)?;
    let positive = g.affine(a, 0.08, 1.2)?;
    let b = g.sqrt(positive)?;
    let b = g.rsqrt(b)?;
    let b = g.log(b)?;
    let b = g.exp(b)?;
    let b = g.cos(b)?;
    let b = g.sin(b)?;
    let b = g.square(b)?;
    let b = g.abs(b)?;
    let c = g.mean_dim(b, 1, true)?;
    let c = g.expand(c, &[4, 3])?;
    g.add(a, c)?;
    g.to_dtype(DType::F32)?;
    let mut fast = gpu.accelerate_graph(&g)?;
    for (i, lr) in [0.01, 0.01, 0.02, 0.02, 0.02, 0.02].into_iter().enumerate() {
        layer.weight.set_requires_grad(i != 3)?;
        let x = data(&[4, 5], i)?;
        let gx = gpu.upload(&x)?;
        let before = no_grad(|| g.forward(&x))?;
        let bad = [0, 0, 0, 3];
        assert!(fast.step(&gx, Target::Classes(&bad), lr).is_err());
        close(&fast.predict(&x)?, &before);
        let mut opt = Sgd::new(g.trainable_parameters()?, lr as f64)?;
        opt.zero_grad();
        let y = g.forward(&x)?;
        let labels = [i % 3, 1, 0, 1];
        let truth = data(&[4, 3], i)?;
        let gt = gpu.upload(&truth)?;
        let (cost, target) = if i < 4 {
            (loss::cross_entropy(&y, &labels)?, Target::Classes(&labels))
        } else {
            (loss::mse(&y, &truth)?, Target::Mse(&gt))
        };
        cost.backward()?;
        opt.step()?;
        let loss = fast.step(&gx, target, lr)?;
        close(&loss.to_cpu()?, &cost);
        close(&fast.predict(&x)?, &no_grad(|| g.forward(&x))?);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn multiple_epochs_one_readback() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(42);
    let proj = Linear::new(5, 7, true, &mut rng)?;
    let head = Linear::new(7, 3, true, &mut rng)?;
    let mut graph = ForwardGraph::new();
    let hidden = graph.apply(graph.input(), &proj)?;
    let hidden = graph.apply(hidden, &Silu)?;
    graph.apply(hidden, &head)?;
    graph.to_dtype(DType::F32)?;
    let x = data(&[13, 5], 8)?;
    let labels = (0..13).map(|i| i % 3).collect::<Vec<_>>();
    let batches = gpu
        .samples(&x, &labels)?
        .batches(&(0..13).rev().collect::<Vec<_>>(), 3)?;
    let mut net = gpu.accelerate_graph(&graph)?;
    let mut baseline = gpu.accelerate_graph(&graph)?;
    let epochs = 9;
    let before = gpu.transfer_stats();
    assert!(batches.fit(&mut net, 0, 0.02).is_err());
    let means = batches.fit(&mut net, epochs, 0.02)?;
    assert_eq!(
        gpu.transfer_stats().since(before),
        TransferStats {
            uploaded_bytes: 0,
            downloaded_bytes: 36,
            waits: 1,
            submissions: 4
        }
    );
    for mean in means {
        let expected = batches.train_epoch(&mut baseline, 0.02)?;
        assert!((mean - expected).abs() < 2e-6);
    }
    assert_eq!(net.predict(&x)?.data(), baseline.predict(&x)?.data());
    Ok(())
}
