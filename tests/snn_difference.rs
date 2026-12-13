use xiyiml::{
    Result, Tensor,
    nn::{self, Module},
    random::Rng,
    snn::difference::{self, TemporalDifference},
};

fn close(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    for (a, b) in x.data().iter().zip(y.data()) {
        assert!((a - b).abs() < 1e-10 * (1. + b.abs()), "{a} vs {b}")
    }
}
fn values() -> Result<Tensor> {
    Tensor::parameter(
        (0..24)
            .map(|i| ((i * 17 % 41) as f64 - 20.) / 30.)
            .collect(),
        [3, 1, 2, 4],
    )
}
#[test]
fn cumulative_outputs_include_bias_once_and_stream_across_chunks() -> Result<()> {
    let layer = nn::Linear::new(4, 3, true, &mut Rng::new(3))?;
    let td = TemporalDifference::new(layer);
    let x = values()?;
    let a = td.single_step(&x.select(0, 0)?)?;
    let b = td.multi_step(&x.narrow(0, 1, 2)?)?;
    let y = Tensor::concat(&[a.unsqueeze(0)?, b], 0)?;
    let batch = td.forward(&x.transpose(0, 1)?)?;
    close(&y, &batch.transpose(0, 1)?);
    for t in 1..=3 {
        let sum = |z: &Tensor| z.narrow(0, 0, t)?.sum_dim(0, false);
        close(&sum(&y)?, &td.module.forward(&sum(&x)?)?);
    }
    let prior = td.state().unwrap().output;
    assert!(td.single_step(&Tensor::ones(&[2, 2, 4])?).is_err());
    close(&td.state().unwrap().output, &prior);
    td.detach_state()?;
    assert!(!td.state().unwrap().output.requires_grad());
    td.reset();
    assert!(td.state().is_none());
    y.sum()?.backward()?;
    assert_eq!(td.module.bias.as_ref().unwrap().grad().unwrap(), [2.; 3]);
    Ok(())
}
#[test]
fn nonlinear_projection_preserves_first_and_second_gradient_paths() -> Result<()> {
    let td = TemporalDifference::new(nn::Softmax::new(2));
    let x = values()?;
    let (y, _) = td.multi_step_with_state(&x, None)?;
    let loss = y.sum_dim(0, false)?.square()?.sum()?;
    let direct = x.sum_dim(0, false)?.softmax(2)?.square()?.sum()?;
    let gradients = |f: &Tensor| f.gradients(std::slice::from_ref(&x), None, true);
    let g = gradients(&loss)?;
    let reference = gradients(&direct)?;
    close(&g[0], &reference[0]);
    let hvp = |g: &Tensor| {
        g.square()?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)
    };
    close(&hvp(&g[0])?[0], &hvp(&reference[0])?[0]);
    Ok(())
}
#[test]
fn coupled_products_and_cross_attention_match_integrated_inputs() -> Result<()> {
    let x = values()?;
    let k = values()?.scale(-0.2)?;
    let v = values()?.add_scalar(0.37)?;
    let sx = x.sum_dim(0, false)?;
    let sk = k.sum_dim(0, false)?;
    let sv = v.sum_dim(0, false)?;
    let (p, _) = difference::product(&x, &k, None)?;
    close(&p.sum_dim(0, false)?, &sx.mul(&sk)?);
    let (p, _) = difference::matmul(&x, &k.transpose(2, 3)?, None)?;
    close(&p.sum_dim(0, false)?, &sx.matmul(&sk.transpose(1, 2)?)?);
    let (a, _) = difference::attention(
        [&x, &k, &v],
        None,
        None,
        nn::AttentionOptions::causal_upper_left(),
    )?;
    close(
        &a.sum_dim(0, false)?,
        &nn::scaled_dot_product_attention(&sx, &sk, &sv, true)?,
    );
    let layer = nn::MultiheadAttention::new(4, 2, 0., &mut Rng::new(18))?;
    let (b, _) = difference::multihead(&layer, [&x, &k, &v], None, None, None, true)?;
    let expected = layer.forward_qkv(&sx, &sk, &sv, None, None, true)?;
    close(&b.sum_dim(0, false)?, &expected);
    b.sum()?.backward()?;
    assert!(x.grad().unwrap().iter().any(|v| v.abs() > 0.));
    assert!(layer.parameters().iter().all(|p| p.grad().is_some()));
    assert!(difference::product(&x, &v.narrow(0, 0, 2)?, None).is_err());
    Ok(())
}
