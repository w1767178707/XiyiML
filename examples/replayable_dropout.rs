//! Compare two parameter settings with the same dropout draw, then advance the stream.
use std::collections::BTreeMap;
use xiyiml::{
    Result, Tensor,
    func::{functional_call_with_rng, seeded_rng_states},
    nn::{Dropout, Linear, Module, Sequential},
    random::Rng,
};

fn main() -> Result<()> {
    let model = Sequential::new()
        .add_named("drop", Dropout::new(0.4, 17)?)?
        .add_named("head", Linear::new(3, 1, false, &mut Rng::new(19))?)?;
    let live = model.rng_states();
    let start = seeded_rng_states(&model, 23)?;
    let x = Tensor::new((1..=18).map(|v| f64::from(v) / 18.0).collect(), [6, 3])?;
    let weight = Tensor::parameter(vec![0.25, -0.75, 0.5], [1, 3])?;
    let params = BTreeMap::from([("head.weight".into(), weight.clone())]);
    let run = |states: &[_]| functional_call_with_rng(&model, &params, &x, true, states);
    let first = run(&start)?;
    let replay = run(&start)?;
    assert_eq!(first.output.data(), replay.output.data());
    let next = run(&first.rng_states)?;
    assert_ne!(first.output.data(), next.output.data());
    let doubled = BTreeMap::from([("head.weight".into(), weight.scale(2.)?)]);
    let paired = functional_call_with_rng(&model, &doubled, &x, true, &start)?;
    assert_eq!(paired.output.data(), first.output.scale(2.)?.data());
    first.output.square()?.mean()?.backward()?;
    let grad = weight
        .grad()
        .expect("replacement participates in the objective");
    assert!(grad.iter().any(|v| v.abs() > 0.0));
    assert_eq!(model.rng_states(), live);
    assert!(model.parameters()[0].grad().is_none());
    println!(
        "Replay matched all {} predictions. Replacement weight gradient {grad:.5?}",
        x.shape()[0]
    );
    Ok(())
}
