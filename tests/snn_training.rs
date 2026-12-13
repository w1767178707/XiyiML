use xiyiml::{
    DType, Result, Tensor, func,
    nn::Module,
    snn::{Neuron, NeuronConfig, SpikingLayer},
};

fn parametric() -> Result<Neuron> {
    Neuron::parametric_lif(2.5, true, NeuronConfig::default(), DType::F64)
}

#[test]
fn stacked_batch_first_layers_match_an_explicit_recurrence() -> Result<()> {
    let input = Tensor::parameter(vec![3., 0., 1.5, 0., 4., -0.5], [2, 3, 1])?;
    let sequence = SpikingLayer::sequence(parametric()?);
    let rate = SpikingLayer::rate(Neuron::integrate_and_fire(NeuronConfig::default())?);
    let observed = rate.forward(&sequence.forward(&input)?)?;
    assert_eq!(observed.shape(), [2, 1]);
    let t_major = input.transpose(0, 1)?;
    let first = parametric()?;
    let second = Neuron::integrate_and_fire(NeuronConfig::default())?;
    let expected = second
        .multi_step(&first.multi_step(&t_major)?)?
        .mean_dim(0, false)?;
    assert_eq!(observed.data(), expected.data());
    let actual_grad = observed.sum()?.gradients(
        &[input.clone(), sequence.parameters()[0].clone()],
        None,
        false,
    )?;
    let expected_grad =
        expected
            .sum()?
            .gradients(&[input.clone(), first.w().unwrap().clone()], None, false)?;
    for (actual, expected) in actual_grad.iter().zip(expected_grad) {
        assert_eq!(actual.data(), expected.data());
        assert!(actual.data().iter().any(|v| v.is_finite() && *v != 0.));
    }
    assert_eq!(
        observed.data(),
        rate.forward(&sequence.forward(&input)?)?.data()
    );
    Ok(())
}

#[test]
fn rate_layer_uses_replacement_weights_and_resets_each_batch() -> Result<()> {
    let layer = SpikingLayer::rate(parametric()?);
    let weights = layer.named_parameters();
    assert_eq!(weights.len(), 1);
    assert_eq!(weights[0].0, "w");
    let x = Tensor::from_slice(&[2., 2., 2., 2.], &[1, 4, 1])?;
    let own = layer.forward(&x)?.item()?;
    let replacement = Tensor::parameter(vec![4.], [])?;
    let state = [(String::from("w"), replacement.clone())].into();
    let alternate = func::functional_call(&layer, &state, &x, true)?;
    assert_ne!(alternate.item()?, own);
    alternate.sum()?.backward()?;
    assert!(
        replacement
            .grad()
            .is_some_and(|g| g[0].is_finite() && g[0] != 0.)
    );
    assert!(weights[0].1.grad().is_none());
    assert_eq!(layer.forward(&x)?.item()?, own);
    assert!(layer.forward(&Tensor::zeros(&[3])?).is_err());
    assert!(layer.forward(&Tensor::zeros(&[2, 0, 3])?).is_err());
    Ok(())
}
