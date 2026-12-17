use xiyiml::{Result, Tensor, nn::ForwardGraph};
#[test]
fn stable_pairwise_ops_and_activations_track_input_gradients() -> Result<()> {
    let mut graph = ForwardGraph::new();
    let input = graph.input();
    let a = graph.powf(input, 3.)?;
    let b = graph.mean_dim(input, 1, true)?;
    let c = graph.logaddexp(a, b)?;
    let d = graph.logaddexp2(input, c)?;
    let h = graph.hypot(d, b)?;
    let h = graph.relu(h)?;
    let h = graph.silu(h)?;
    let h = graph.mish(h)?;
    let h = graph.gelu(h)?;
    let h = graph.gelu_tanh(h)?;
    let h = graph.relu6(h)?;
    let h = graph.tanh(h)?;
    graph.sigmoid(h)?;
    let run = |v: Vec<f64>| -> Result<Tensor> {
        let x = Tensor::new(v, vec![2, 3])?;
        graph.forward(&x)
    };
    let data = vec![-2., -0.2, 0., 1., 1.25, 0.5];
    let x = Tensor::new(data.clone(), vec![2, 3])?;
    x.set_requires_grad(true)?;
    let y = graph.forward(&x)?;
    y.backward_with_grad(&[1.; 6])?;
    for (i, g) in x.grad().unwrap().iter().enumerate() {
        let mut a = data.clone();
        let mut b = data.clone();
        a[i] += 1e-5;
        b[i] -= 1e-5;
        let delta =
            (run(a)?.data().iter().sum::<f64>() - run(b)?.data().iter().sum::<f64>()) / 2e-5;
        assert!((delta - g).abs() < 2e-6, "{g} vs {delta}");
    }
    Ok(())
}
