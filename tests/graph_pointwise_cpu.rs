use xiyiml::{Result, Tensor, nn::ForwardGraph, no_grad};

fn compare(graph: &ForwardGraph<'_>, x: &Tensor) -> Result<()> {
    // The profiler deliberately executes each primitive separately.
    let (eager, _) = xiyiml::profiler::profile(Default::default(), || graph.forward(x))?;
    let fused = no_grad(|| graph.forward(x))?;
    assert_eq!(fused.shape(), eager.shape());
    assert!(!fused.requires_grad());
    assert_eq!(eager.data_f32_bits()?, fused.data_f32_bits()?);
    Ok(())
}

#[test]
fn shared_branches_match_eager_gradients_and_curvature() -> Result<()> {
    let x = Tensor::from_f32_values(
        (0..8195).map(|i| ((i % 127) as f32 - 61.) / 40.).collect(),
        vec![5, 1639],
    )?;
    x.set_requires_grad(true)?;
    let seed = x.detach().add_scalar(0.2)?;
    let g = ForwardGraph::build(|g, x| {
        let a = g.relu(x)?;
        let b = g.silu(x)?;
        let c = g.logaddexp(a, b)?;
        let d = g.logaddexp2(b, a)?;
        let e = g.hypot(c, d)?;
        let h = g.powf(e, 1.5)?;
        let h = g.mul(h, h)?;
        let s = g.log1p(h)?;
        g.add(s, x)
    })?;
    let inputs = std::slice::from_ref(&x);
    let evaluate = || -> Result<_> {
        let y = g.forward(&x)?;
        let first = y.gradients(inputs, Some(&seed), false)?;
        let tracked = y.gradients(inputs, Some(&seed), true)?;
        let second = tracked[0].gradients(inputs, Some(&seed), false)?;
        Ok([
            y.data(),
            first[0].data(),
            tracked[0].data(),
            second[0].data(),
        ])
    };
    let (eager, _) = xiyiml::profiler::profile(Default::default(), evaluate)?;
    for (actual, expected) in evaluate()?.into_iter().zip(eager) {
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() <= 3e-6 * (1. + b.abs()), "{a} vs {b}");
        }
    }
    let out = g.forward(&x)?;
    x.assign(&vec![0.; x.numel()])?;
    assert!(out.backward_with_grad(&seed.data()).is_err());
    Ok(())
}

#[test]
fn builder_honors_output_and_rejects_foreign_values() -> Result<()> {
    let g = ForwardGraph::build(|g, x| {
        let y = g.square(x)?;
        g.neg(y)?;
        Ok(y)
    })?;
    let t = Tensor::from_f32_values(vec![-2.; 513], vec![513])?;
    assert_eq!(g.forward(&t)?.data(), vec![4.; 513]);
    assert!(ForwardGraph::build(|_, _| Ok(g.input())).is_err());
    Ok(())
}

#[test]
fn tiled_graph_preserves_rounding_at_each_node() -> Result<()> {
    let values = (0..407 * 27)
        .map(|i| ((i * 13 % 419) as f32 - 210.) / 15.)
        .collect();
    let x = Tensor::from_f32_values(values, vec![407, 27])?.transpose(0, 1)?;
    let mut g = ForwardGraph::new();
    let a = g.relu(g.input())?;
    let b = g.silu(g.input())?;
    let c = g.logaddexp(a, b)?;
    let d = g.logaddexp2(b, a)?;
    let e = g.hypot(c, d)?;
    g.powf(e, 1.5)?;
    compare(&g, &x)?;
    let mut chain = ForwardGraph::new();
    let a = chain.affine(chain.input(), 0.501, 0.1)?;
    let b = chain.silu(a)?;
    let c = chain.square(b)?;
    let d = chain.log1p(c)?;
    let e = chain.tanh(d)?;
    chain.affine(e, 0.75, -0.1)?;
    compare(&chain, &x)
}

#[test]
fn fanout_across_unfused_op_preserves_live_intermediates() -> Result<()> {
    let x = Tensor::from_f32_values(
        (0..1279).map(|i| i as f32 / 61. - 10.).collect(),
        vec![1279],
    )?;
    x.set_requires_grad(true)?;
    let mut g = ForwardGraph::new();
    let shared = g.sigmoid(g.input())?;
    let a = g.tanh(shared)?;
    let b = g.affine(a, 3.2, 0.6)?;
    let c = g.square(b)?;
    let d = g.sin(c)?;
    let y = g.add(d, shared)?;
    let mut v = g.mul(y, a)?;
    for _ in 0..21 {
        v = g.tanh(v)?;
    }
    compare(&g, &x)?;
    g.forward(&x)?.sum()?.backward()?;
    assert!(x.grad().unwrap().iter().all(|v| v.is_finite()));
    Ok(())
}
