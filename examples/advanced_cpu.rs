//! Variable-length training, incremental GQA, sparse updates and matrix-free AD.
use xiyiml::{
    DType, Result, Tensor,
    nn::*,
    no_grad,
    random::Rng,
    sparse::{CooTensor, SparseAdam, SparseEmbedding},
};
fn main() -> Result<()> {
    let mut rng = Rng::new(2027);
    let input = Tensor::parameter((0..12).map(|i| i as f64 / 12.).collect(), vec![2, 3, 2])?;
    let gru = Gru::new(RecurrentConfig::new(2, 4), &mut rng)?;
    let packed = pack_padded_sequence(&input, &[3, 1], true, false)?;
    let (output, hidden) = gru.forward_packed(&packed, None)?;
    let (padded, lengths) = pad_packed_sequence(&output, true, 0.0, Some(3))?;
    padded.square()?.sum()?.backward()?;
    assert_eq!(lengths, vec![3, 1]);
    assert_eq!(padded.shape(), [2, 3, 4]);
    assert!(input.grad().is_some());
    println!(
        "Packed GRU: {} valid rows; output {:?}; hidden {:?}",
        packed.data.shape()[0],
        padded.shape(),
        hidden.shape()
    );

    let mut config = MultiheadAttentionConfig::new(8, 4);
    config.kv_heads = 2;
    let mut attention = MultiheadAttention::with_config(config, &mut rng)?;
    attention.eval();
    let tokens = Tensor::randn(&[1, 5, 8], DType::F64, &mut rng)?;
    let full =
        no_grad(|| attention.forward_with_weights(&tokens, &tokens, &tokens, None, None, true))?.0;
    let mut cache = KvCache::with_max_len(5)?;
    let mut incremental = Vec::new();
    for time in 0..5 {
        incremental.push(attention.forward_cached(
            &tokens.narrow(1, time, 1)?,
            &mut cache,
            None,
        )?);
    }
    let streamed = Tensor::concat(&incremental, 1)?;
    let max_error = full
        .data()
        .iter()
        .zip(streamed.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(max_error < 1e-10);
    assert_eq!(cache.len(), 5);
    println!(
        "GQA cached decoding: {} tokens, max error={max_error:.2e}",
        cache.len()
    );

    let values = Tensor::parameter(vec![1., 2., 3.], vec![3])?;
    let sparse = CooTensor::new(
        vec![vec![0, 1, 1], vec![0, 0, 2]],
        values.clone(),
        vec![2, 3],
    )?;
    let result = sparse.matmul(&Tensor::ones(&[3, 1])?)?;
    assert_eq!(result.data(), vec![1., 5.]);
    result.square()?.sum()?.backward()?;
    assert_eq!(values.grad().unwrap(), vec![2., 10., 10.]);
    let embedding = SparseEmbedding::new(1000, 4, &mut rng)?;
    let mut optimizer = SparseAdam::new(&embedding, 0.01)?;
    for _ in 0..5 {
        optimizer.zero_grad();
        embedding
            .lookup(&[2, 4, 2, 9])?
            .square()?
            .mean()?
            .backward()?;
        optimizer.step()?;
    }
    assert_eq!(optimizer.allocated_rows(), 3);
    println!(
        "SparseAdam: moments allocated for {} of 1000 rows",
        optimizer.allocated_rows()
    );

    let x = Tensor::parameter(vec![0.5; 20_000], vec![20_000])?;
    let direction = Tensor::ones(&[20_000])?;
    let product = x.powf(3.0)?.sum()?.hvp(&x, &direction, false)?;
    assert!(product.data().iter().all(|&v| v == 3.0));
    println!(
        "Matrix-free Hessian-vector product: {} parameters",
        product.numel()
    );
    Ok(())
}
