//! Convert selected float layers of a named CPU model for dynamic INT8 inference.
use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module, Relu, Sequential},
    no_grad,
    quantization::{DynamicLinearConfig, quantize_dynamic},
    random::Rng,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(51);
    let encoder = Sequential::new()
        .add_named("projection", Linear::new(32, 64, true, &mut rng)?)?
        .add_named("activation", Relu)?;
    let mut model = Sequential::new()
        .add_named("encoder", encoder)?
        .add_named("head", Linear::new(64, 3, true, &mut rng)?)?;
    model.to_dtype(DType::F32)?;
    model.eval();

    let input = Tensor::new_with_dtype(
        (0..8 * 32).map(|_| rng.normal()).collect(),
        [8, 32],
        DType::F32,
    )?;
    let predict = |model: &Sequential| no_grad(|| model.forward(&input));
    let baseline = predict(&model)?;
    let report = quantize_dynamic(
        &mut model,
        &DynamicLinearConfig::default().only(["encoder"]),
    )?;
    let prediction = predict(&model)?;
    let max_error = baseline
        .data()
        .into_iter()
        .zip(prediction.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);

    for layer in report.converted {
        println!(
            "{} weight payload {} -> {} bytes",
            layer.path, layer.floating_weight_bytes, layer.packed_weight_bytes
        );
    }
    println!(
        "Retained {}. Maximum absolute output difference {max_error:.6}",
        report.preserved.join(", ")
    );
    assert!(max_error < 0.02);
    assert_eq!(predict(&model)?.data(), prediction.data());
    Ok(())
}
