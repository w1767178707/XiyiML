use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Module, Sequential, Silu},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target};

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
fn products_views_and_broadcasts() -> Result<()> {
    let gpu = Gpu::new()?;
    for (a, b) in [
        (vec![7], vec![7]),
        (vec![7], vec![3, 7, 4]),
        (vec![2, 5, 7], vec![7]),
        (vec![17, 19], vec![4, 19, 23]),
        (vec![2, 3, 2, 5], vec![5, 9]),
        (vec![2, 1, 17, 19], vec![3, 19, 21]),
        (vec![2, 1, 1, 7, 3, 4], vec![3, 1, 4, 5]),
        (vec![2, 64, 16], vec![16, 128]),
        (vec![1, 64, 256], vec![256, 64]),
        (vec![2, 1, 64, 80], vec![3, 80, 128]),
        (vec![3, 68, 72], vec![2, 1, 72, 76]),
        (vec![2, 256, 256], vec![2, 256, 256]),
    ] {
        let x = data(&a, 1)?;
        let y = data(&b, 43)?;
        let (gx, gy) = (gpu.upload(&x)?, gpu.upload(&y)?);
        let before = gpu.transfer_stats();
        let z = gx.matmul(&gy)?;
        assert_eq!(gpu.transfer_stats().since(before).submissions, 1);
        close(&z.to_cpu()?, &x.matmul(&y)?);
    }
    for [m, n, k] in [[64, 128, 16], [128, 64, 48], [64, 64, 64], [68, 76, 68]] {
        let x = data(&[2, m, k], 1)?;
        let y = data(&[2, n, k], 2)?;
        let z = gpu.upload(&x)?.matmul_transposed(&gpu.upload(&y)?)?;
        close(&z.to_cpu()?, &x.bmm(&y.transpose(1, 2)?)?);
    }
    let a = gpu.upload(&data(&[2, 3, 4], 12)?)?;
    let b = gpu.upload(&data(&[2, 4, 3], 2)?)?;
    close(&a.bmm(&b)?.to_cpu()?, &a.to_cpu()?.bmm(&b.to_cpu()?)?);
    assert!(a.bmm(&b.narrow(0, 0, 1)?).is_err());
    assert!(a.matmul(&gpu.upload(&data(&[3, 4, 2], 5)?)?).is_err());
    assert!(a.matmul(&a).is_err());
    assert!(a.matmul(&gpu.upload(&data(&[], 1)?)?).is_err());
    Ok(())
}

fn check_steps(gpu: &Gpu, g: &ForwardGraph<'_>, x: &Tensor) -> Result<()> {
    g.to_dtype(DType::F32)?;
    let mut fast = gpu.accelerate_graph(g)?;
    assert!(fast.supports_training());
    let mut opt = Sgd::new(g.parameters(), 0.01)?;
    let labels = [2, 0, 1];
    let gx = gpu.upload(x)?;
    let classes = gpu.class_labels(&labels)?;
    for _ in 0..4 {
        opt.zero_grad();
        let out = g.forward(x)?;
        let loss = loss::cross_entropy(&out, &labels)?;
        loss.backward()?;
        opt.step()?;
        let start = gpu.transfer_stats();
        let y = fast.forward(&gx)?;
        let l = fast.step(&gx, Target::Resident(&classes), 0.01)?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
            (0, 0, 0)
        );
        close(&y.to_cpu()?, &out);
        close(&l.to_cpu()?, &loss);
    }
    let want = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
    fast.sync_to_cpu()?;
    for (dst, src) in g.parameters().iter().zip(&want) {
        close(dst, src);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn batched_gradient_tiles_cover_partial_rows_and_columns() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(509);
    let left = Linear::new(13, 19, false, &mut rng)?;
    let right = Linear::new(13, 37, false, &mut rng)?;
    let input = data(&[3, 19, 13], 43)?;
    for shared in [false, true] {
        let mut g = ForwardGraph::new();
        let a = g.apply_named(g.input(), "left", &left)?;
        let b = g.apply_named(g.input(), "right", &right)?;
        let b = if shared { g.mean_dim(b, 0, true)? } else { b };
        let z = g.matmul(a, b)?;
        g.mean_dim(z, 1, false)?;
        check_steps(&gpu, &g, &input)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tied_layer_and_broadcast_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(82);
    let w = Linear::new(4, 4, true, &mut rng)?;
    let head = Linear::new(4, 3, true, &mut rng)?;
    let input = data(&[3, 2, 4], 18)?;
    let mut g = ForwardGraph::new();
    let x = g.apply_named(g.input(), "proj", &w)?;
    let h = g.apply(x, &Silu)?;
    let y = g.apply(h, &w)?;
    let shared = g.mean_dim(y, 0, false)?;
    let keys = g.transpose(shared, 0, 1)?;
    let a = g.matmul(x, keys)?;
    let z = g.matmul(a, y)?;
    let pooled = g.mean_dim(z, 1, false)?;
    g.apply_named(pooled, "head", &head)?;
    check_steps(&gpu, &g, &input)?;
    let mut v = ForwardGraph::new();
    let x = v.apply(v.input(), &w)?;
    let h = v.mean_dim(x, 0, false)?;
    let h = v.mean_dim(h, 0, false)?;
    let ht = v.transpose(x, 1, 2)?;
    let left = v.matmul(h, ht)?;
    let right = v.matmul(x, h)?;
    let y = v.concat(left, right, 1)?;
    v.apply(y, &head)?;
    check_steps(&gpu, &v, &input)
}

#[derive(Debug)]
struct UserLayer;
impl Module for UserLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.scale(0.7)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn graph_fallback_reuses_branch_inputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut g = ForwardGraph::new();
    let x = g.input();
    let t = g.apply_named(x, "user", &UserLayer)?;
    let a = g.square(t)?;
    let b = g.apply(a, &UserLayer)?;
    let c = g.apply(a, &UserLayer)?;
    let d = g.add(b, c)?;
    g.add(d, a)?;
    let x = data(&[3, 4], 11)?;
    assert!(
        gpu.accelerate_graph(&g)
            .unwrap_err()
            .to_string()
            .contains("graph.user")
    );
    let mut net = gpu.hybrid_graph(&g)?;
    assert_eq!(net.cpu_layers().len(), 3);
    assert!(net.cpu_layers()[0].contains("graph.user"));
    assert!(!net.supports_training());
    let start = gpu.transfer_stats();
    let out = net.predict(&x)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(stats.downloaded_bytes, 2 * 48);
    assert_eq!(stats.uploaded_bytes, 3 * 48);
    close(&out, &g.forward(&x)?);
    close(&net.forward(&gpu.upload(&x)?)?.to_cpu()?, &out);
    assert!(net.train_batch(&x, &[1, 0, 0], 0.1).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_regression_and_accuracy() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(33);
    let model = Sequential::new()
        .add(Linear::new(3, 9, true, &mut rng)?)
        .add(Silu)
        .add(Linear::new(9, 5, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let x = data(&[8, 3], 13)?;
    let y = data(&[8, 5], 3)?;
    let mut a = gpu.accelerate(&model)?;
    let mut b = gpu.accelerate(&model)?;
    let order = [6, 5, 0, 1, 6, 4, 2];
    let batches = gpu.regression(&x, &y)?.batches(&order, 3)?;
    assert!(batches.accuracy(&a).is_err());
    let start = gpu.transfer_stats();
    let means = batches.fit(&mut a, 3, 0.007)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
        (0, 12, 1)
    );
    for history in means {
        let mut loss = 0.;
        for chunk in order.chunks(3) {
            let rows = |t: &Tensor| -> Result<Tensor> {
                let width = t.shape()[1];
                let data = t.data();
                Tensor::from_f32_values(
                    chunk
                        .iter()
                        .flat_map(|&i| data[i * width..(i + 1) * width].iter().map(|v| *v as f32))
                        .collect(),
                    vec![chunk.len(), width],
                )
            };
            let gx = gpu.upload(&rows(&x)?)?;
            let gy = gpu.upload(&rows(&y)?)?;
            loss += b.step(&gx, Target::Mse(&gy), 0.007)?.to_cpu()?.item()? * chunk.len() as f64;
        }
        assert!((history - loss / order.len() as f64).abs() < 2e-6);
    }
    close(&a.predict(&x)?, &b.predict(&x)?);
    let wrong = gpu.regression(&x, &x)?.batches(&order, 3)?;
    assert!(wrong.fit(&mut a, 2, 0.007).is_err());
    close(&a.predict(&x)?, &b.predict(&x)?);
    let labels = [1, 0, 3, 2, 1, 1, 0, 2];
    let many = order.repeat(9);
    let eval = gpu.samples(&x, &labels)?.batches(&many, 3)?;
    let predictions = eval.predict(&a)?.argmax(1)?;
    assert_eq!(predictions, eval.predict_classes(&a)?);
    let correct = predictions
        .iter()
        .zip(&many)
        .filter(|(p, i)| **p == labels[**i])
        .count();
    let start = gpu.transfer_stats();
    let score = eval.accuracy(&a)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(score, correct as f64 / many.len() as f64);
    assert_eq!(
        (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
        (0, 4, 1)
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_dense_freeze_and_tail() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(3, 4, true, &mut Rng::new(12))?;
    layer.to_dtype(DType::F32)?;
    let mut fast = gpu.accelerate(&layer)?;
    let mut check = gpu.accelerate(&layer)?;
    let x = data(&[11, 3], 12)?;
    let y = data(&[11, 4], 5)?;
    let batches = gpu
        .regression(&x, &y)?
        .batches(&(0..11).collect::<Vec<_>>(), 4)?;
    for flag in [true, false, true] {
        layer.weight.set_requires_grad(flag)?;
        let previous = layer.weight.data();
        let history = batches.fit(&mut fast, 3, 0.02)?;
        for mean in history {
            let reference = batches.train_epoch(&mut check, 0.02)?;
            assert!((reference - mean).abs() < 2e-6);
        }
        close(&fast.predict(&x)?, &check.predict(&x)?);
        fast.sync_to_cpu()?;
        assert_eq!(previous != layer.weight.data(), flag);
    }
    layer.weight.set_requires_grad(false)?;
    layer.bias.as_ref().unwrap().set_requires_grad(false)?;
    assert!(!fast.supports_training());
    assert!(fast.train_batch(&x, &[1; 11], 0.01).is_err());
    fast.sync_to_cpu()?;
    Ok(())
}
