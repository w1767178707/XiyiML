//! Train a token classifier on valid rows and restore padded predictions on demand.
use xiyiml::{
    Result, Tensor, loss,
    nn::{Embedding, Linear, Module, PaddingSide, RaggedBatch, Sequential},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

fn main() -> Result<()> {
    let ids = Tensor::from_i64(vec![1, 4, 2, 5, 3, 6], [6])?;
    let tokens = RaggedBatch::new(ids, vec![0, 2, 2, 5, 6])?;
    let targets = tokens
        .values()
        .data_i64()?
        .into_iter()
        .map(|id| (id % 2) as usize)
        .collect::<Vec<_>>();
    let mut rng = Rng::new(27);
    let model = Sequential::new()
        .add(Embedding::new(7, 4, &mut rng)?)
        .add(Linear::new(4, 2, true, &mut rng)?);
    let mut optimizer = Adam::new(model.parameters(), 0.05)?;
    let objective = || loss::cross_entropy(&model.forward(tokens.values())?, &targets);
    let initial = no_grad(|| objective()?.item())?;
    for _ in 0..40 {
        optimizer.zero_grad();
        objective()?.backward()?;
        optimizer.step()?;
    }
    let logits = tokens.with_values(no_grad(|| model.forward(tokens.values()))?)?;
    let final_loss = loss::cross_entropy(logits.values(), &targets)?.item()?;
    let padded = logits.to_padded(true, 0., None, PaddingSide::Right)?;
    let mask = logits.key_padding_mask(None, PaddingSide::Right)?;
    assert!(final_loss < initial * 0.1);
    assert_eq!(logits.get(1)?.shape(), [0, 2]);
    assert_eq!(padded.shape(), [4, 3, 2]);
    assert_eq!(
        mask.data_bool()?.iter().filter(|&&x| !x).count(),
        targets.len()
    );
    println!(
        "Trained on {} tokens across {} sequences. Loss {initial:.4} -> {final_loss:.4}.",
        targets.len(),
        tokens.batch_size()
    );
    println!(
        "Original lengths {:?}, padded logits {:?}, attention mask {:?}.",
        tokens.lengths(),
        padded.shape(),
        mask.shape()
    );
    Ok(())
}
