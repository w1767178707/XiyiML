use xiyiml::{
    Result, Tensor,
    nn::{self, Module},
    random::Rng,
};

#[test]
fn dynamic_attention_heads_preserve_layout_and_gradients() -> Result<()> {
    let mut g = nn::ForwardGraph::new();
    assert!(g.split_heads(g.input(), 0).is_err());
    let split = g.split_heads(g.input(), 3)?;
    g.merge_heads(split)?;
    for dims in [vec![5, 12], vec![4, 7, 12]] {
        let input = Tensor::parameter(
            (0..dims.iter().product())
                .map(|i| i as f64 * 0.013)
                .collect(),
            dims,
        )?;
        let output = g.forward(&input)?;
        assert_eq!(input.shape(), output.shape());
        assert_eq!(input.data(), output.data());
        output.sum()?.backward()?;
        assert!(input.grad().unwrap().iter().all(|&x| x == 1.));
    }
    assert!(
        g.forward(&Tensor::from_f32_values(vec![0.; 10], vec![2, 5])?)
            .is_err()
    );
    Ok(())
}

#[test]
fn encoder_graph_agrees_with_native_for_variable_lengths() -> Result<()> {
    let mut rng = Rng::new(74);
    let mut cfg = nn::TransformerConfig::new(8, 2);
    cfg.feedforward_dim = 13;
    cfg.norm_first = true;
    cfg.dropout = 0.;
    let layer = nn::TransformerEncoderLayer::new(cfg, &mut rng)?;
    let graph = layer.forward_graph()?.unwrap();
    for t in [3, 7] {
        let x = Tensor::parameter((0..t * 16).map(|_| rng.uniform()).collect(), vec![2, t, 8])?;
        let y = layer.forward(&x)?;
        let result = graph.forward(&x)?;
        assert_eq!(y.shape(), result.shape());
        for (a, b) in y.data().iter().zip(result.data()) {
            assert!((a - b).abs() < 1e-9);
        }
    }
    Ok(())
}
