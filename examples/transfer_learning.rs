//! Train an encoder, transfer its named weights, then fit a new regression head.
use xiyiml::{
    Result, Tensor,
    nn::{Criterion, Linear, Module, ModuleExt, MseLoss, Sequential},
    optim::{Optimizer, Sgd},
    random::Rng,
    train::{predict_batched, with_eval},
};

fn fit(
    model: &impl Module,
    input: &Tensor,
    targets: &Tensor,
    criterion: &impl Criterion,
    steps: usize,
) -> Result<()> {
    let mut optimizer = Sgd::new(model.trainable_parameters()?, 0.25)?;
    for _ in 0..steps {
        optimizer.zero_grad();
        criterion
            .forward(&model.forward(input)?, targets)?
            .backward()?;
        optimizer.step()?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut features = Vec::new();
    let mut coordinates = Vec::new();
    let mut scores = Vec::new();
    for x in [-1., 0., 1.] {
        for y in [-1., 0., 1.] {
            features.extend([x, y]);
            coordinates.extend([x + y, x - y]);
            scores.push(3. * x - 2. * y + 0.5);
        }
    }
    let input = Tensor::new(features, [9, 2])?;
    let criterion = MseLoss::default();
    let mut rng = Rng::new(120);
    let encoder = Linear::new(2, 2, true, &mut rng)?;
    fit(
        &encoder,
        &input,
        &Tensor::new(coordinates, [9, 2])?,
        &criterion,
        100,
    )?;

    let mut model = Sequential::new()
        .add(Linear::new(2, 2, true, &mut rng)?)
        .add(Linear::new(2, 1, true, &mut rng)?);
    // The standalone encoder now lives at index zero in the destination model.
    let weights = encoder
        .try_state_dict()?
        .into_iter()
        .map(|(name, tensor)| (format!("0.{name}"), tensor))
        .collect();
    let report = model.load_state_dict_partial(&weights)?;
    assert_eq!(report.missing_keys, ["1.bias", "1.weight"]);
    assert!(report.unexpected_keys.is_empty());
    println!("New head parameters: {:?}", report.missing_keys);
    model.get(0).expect("encoder layer").requires_grad_(false)?;
    let weight = model.get_parameter("0.weight")?;
    let bias = model.get_parameter("0.bias")?;
    let frozen_values = (weight.data(), bias.data());
    assert_eq!(frozen_values.0, encoder.get_parameter("weight")?.data());
    assert_eq!(frozen_values.1, encoder.get_parameter("bias")?.data());
    let summary = model.parameter_summary()?;
    assert_eq!((summary.trainable_elements, summary.elements), (3, 9));

    let targets = Tensor::new(scores, [9, 1])?;
    let initial = with_eval(&mut model, |m| {
        criterion.forward(&m.forward(&input)?, &targets)?.item()
    })?;
    fit(&model, &input, &targets, &criterion, 60)?;
    let final_loss = with_eval(&mut model, |m| {
        criterion.forward(&m.forward(&input)?, &targets)?.item()
    })?;
    assert!(final_loss < initial * 1e-6);
    assert_eq!((weight.data(), bias.data()), frozen_values);
    assert!(weight.grad().is_none() && bias.grad().is_none());

    let held_out = Tensor::new(vec![0.5, 0.25, -0.5, 0.75, 0.25, -0.75], [3, 2])?;
    let expected = Tensor::new(vec![1.5, -2.5, 2.75], [3, 1])?;
    let prediction = predict_batched(&mut model, &held_out, 2)?;
    let test_loss = criterion.forward(&prediction, &expected)?.item()?;
    assert!(test_loss < 1e-10);
    assert_eq!(prediction.shape(), [3, 1]);
    assert!(model.is_training());
    println!(
        "Trainable elements: {}/{}. Training MSE: {initial:.3e} -> {final_loss:.3e}. Held-out MSE: {test_loss:.3e}.",
        summary.trainable_elements, summary.elements,
    );
    Ok(())
}
