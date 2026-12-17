use xiyiml::{
    DType, Result, Tensor,
    nn::{AttentionOptions, ForwardGraph, Linear, Module},
    random::Rng,
};

#[test]
fn named_layers_and_attention_values() -> Result<()> {
    let mut rng = Rng::new(4);
    let proj = Linear::new(3, 3, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let x = g.input();
    let y = g.apply_named(x, "projection", &proj)?;
    assert!(g.apply_named(y, "projection", &proj).is_err());
    assert!(
        g.scaled_dot_product_attention(y, y, ForwardGraph::new().input(), Default::default())
            .is_err()
    );
    let z = g.scaled_dot_product_attention(
        y,
        y,
        y,
        AttentionOptions {
            causal: true,
            ..Default::default()
        },
    )?;
    let s = g.narrow(z, 1, 0, 1)?;
    let b = g.expand(s, &[1, 2, 3])?;
    g.add(b, y)?;
    g.to_dtype(DType::F32)?;
    assert!(g.state_dict().contains_key("projection.weight"));
    let input = Tensor::from_f32_values(vec![1., 0., -1., 2., 1., 0.], vec![1, 2, 3])?;
    let out = g.forward(&input)?;
    let h = proj.forward(&input)?;
    let expected = h.add(&h.narrow(1, 0, 1)?)?;
    assert_eq!(out.data(), expected.data());
    out.sum()?.backward()?;
    assert!(g.parameters().iter().all(|p| p.grad().is_some()));
    Ok(())
}
