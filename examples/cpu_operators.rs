use xiyiml::{
    DType, Result, Tensor,
    nn::{
        DataParallel, Gru, Linear, Module, RecurrentConfig, RnnBase,
        functional::{LowPrecisionFormat, Scale, ScaledOperand, relu_, scaled_mm},
    },
    random::Rng,
};

fn classifier() -> Result<Linear> {
    Linear::new(2, 1, true, &mut Rng::new(41))
}

fn main() -> Result<()> {
    let batch = Tensor::parameter(vec![-1.0, 2.0, 3.0, 0.5], vec![2, 2])?;
    let mut features = batch.scale(1.0)?;
    relu_(&mut features)?;
    let model = DataParallel::new(classifier()?, 2, classifier)?;
    let scores = model.forward(&features)?;
    scores.sum()?.backward()?;
    println!(
        "Scores {:?}, input gradient {:?}",
        scores.data(),
        batch.grad()
    );

    let encoder = Gru::new(RecurrentConfig::new(2, 3), &mut Rng::new(5))?;
    let sequence = features.reshape(&[1, 2, 2])?;
    let (_, hidden) = encoder.sequence(&sequence, None)?;
    println!("GRU state {:?}", hidden.shape());

    let scales = [Scale::tensor(0.5)];
    let row = ScaledOperand::new(&[0x38, 0x40], &[1, 2], LowPrecisionFormat::E4M3Fn, &scales)?;
    let score = scaled_mm(&row, &row.transpose(), None, DType::F32)?;
    println!("FP8 dot product {}", score.item()?);
    Ok(())
}
