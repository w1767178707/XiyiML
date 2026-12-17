use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, ForwardGraph, Linear, Module},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::Gpu;

fn input(shape: &[usize], salt: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| (((i * 31 + i / 11 + salt) % 97) as f32 - 48.) / 128.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (i, (x, y)) in actual.data().into_iter().zip(expected.data()).enumerate() {
        assert!(
            (x - y).abs() < 3e-5 * (1. + y.abs()),
            "element {i} got {x}, expected {y}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn transposed_matmul_checks_shapes_and_batch_broadcast() -> Result<()> {
    let gpu = Gpu::new()?;
    for (left, right) in [
        (vec![3, 7], vec![5, 7]),
        (vec![2, 13, 31], vec![2, 17, 31]),
        (vec![5, 9, 32], vec![11, 32]),
        (vec![2, 1, 4, 19], vec![1, 3, 6, 19]),
    ] {
        let x = input(&left, 7)?;
        let y = input(&right, 2)?;
        let d = right.len();
        let expected = x.matmul(&y.transpose(d - 2, d - 1)?)?;
        let z = gpu.upload(&x)?.matmul_transposed(&gpu.upload(&y)?)?;
        close(&z.to_cpu()?, &expected);
    }
    let x = gpu.upload(&input(&[2, 5, 19], 1)?)?;
    let vector = gpu.upload(&input(&[19], 3)?)?;
    assert!(x.matmul_transposed(&vector).is_err());
    assert!(vector.matmul_transposed(&x).is_err());
    for shape in [[2, 7, 21], [3, 7, 19]] {
        assert!(
            x.matmul_transposed(&gpu.upload(&input(&shape, 0)?)?)
                .is_err()
        );
    }
    let mut g = ForwardGraph::new();
    let rhs = g.narrow(g.input(), 2, 0, 7)?;
    let t = g.transpose(rhs, 1, 2)?;
    let scores = g.matmul(g.input(), t)?;
    g.mean_dim(scores, -2, false)?;
    assert!(gpu.accelerate_graph(&g)?.forward(&x).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn projected_scores_reductions_tails_and_fallbacks() -> Result<()> {
    let gpu = Gpu::new()?;
    for (batch, m, n, k, mean, dim, keep) in [
        (3, 7, 19, 13, true, 1, false),
        (5, 16, 16, 32, true, -2, true),
        (2, 1, 5, 35, false, 1, true),
        (2, 15, 33, 17, false, -2, false),
        (2, 17, 23, 9, true, 1, true),
        (1, 10, 17, 5, false, -2, false),
        (3, 6, 19, 13, false, -1, true),
    ] {
        let x = input(&[batch, n, k], m)?;
        let mut g = ForwardGraph::new();
        let q = g.narrow(g.input(), 1, 0, m)?;
        let t = g.transpose(g.input(), 2, 1)?;
        let scores = g.matmul(q, t)?;
        if mean {
            g.mean_dim(scores, dim, keep)?;
        } else {
            g.sum_dim(scores, dim, keep)?;
        }
        let expected = no_grad(|| g.forward(&x))?;
        let net = gpu.accelerate_graph(&g)?;
        assert_eq!(net.fusion_report().transposed_products, 1);
        let gx = gpu.upload(&x)?;
        close(&net.forward(&gx)?.to_cpu()?, &expected);
        let mut plan = net.bind_inference(&gx)?;
        plan.replay()?;
        close(&plan.into_output()?.to_cpu()?, &expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_transpose_and_score_consumers_keep_their_values() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[3, 7, 19], 6)?;
    for share_transpose in [true, false] {
        let mut g = ForwardGraph::new();
        let y = g.relu(g.input())?;
        let t = g.transpose(y, 1, 2)?;
        let scores = g.matmul(g.input(), t)?;
        let first = g.mean_dim(scores, 1, false)?;
        let second = if share_transpose {
            let other = g.matmul(y, t)?;
            g.sum_dim(other, 1, false)?
        } else {
            g.sum_dim(scores, -2, false)?
        };
        g.add(first, second)?;
        let net = gpu.accelerate_graph(&g)?;
        assert_eq!(
            net.fusion_report().transposed_products,
            usize::from(!share_transpose)
        );
        close(&net.predict(&x)?, &g.forward(&x)?);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_projection_sgd_matches_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(3706);
    let projection = Linear::new(13, 13, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let q = g.apply(g.input(), &projection)?;
    let h = g.apply(q, &nn::Silu)?;
    let k = g.apply(h, &projection)?;
    let t = g.transpose(k, 1, 2)?;
    let scores = g.matmul(q, t)?;
    g.mean_dim(scores, 1, false)?;
    g.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate_graph(&g)?;
    assert_eq!(net.fusion_report().transposed_products, 1);
    let mut opt = Sgd::new(projection.parameters(), 0.025)?;
    for salt in [19, 41] {
        let x = input(&[4, 11, 13], salt)?;
        let labels = [0, 4, 9, 10];
        opt.zero_grad();
        let logits = g.forward(&x)?;
        close(&net.predict(&x)?, &logits);
        let cost = loss::cross_entropy(&logits, &labels)?;
        cost.backward()?;
        opt.step()?;
        let expected = projection
            .parameters()
            .iter()
            .map(Tensor::copy)
            .collect::<Vec<_>>();
        let actual = net.train_batch(&x, &labels, 0.025)?;
        assert!((actual - cost.item()?).abs() < 1e-4);
        net.sync_to_cpu()?;
        for (a, b) in projection.parameters().iter().zip(expected) {
            close(a, &b);
        }
    }
    Ok(())
}
