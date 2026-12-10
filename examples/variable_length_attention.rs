//! Train on sequences of unequal length, mask padding, and observe successful updates.
use std::{cell::Cell, rc::Rc};
use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{
        Linear, Module, MultiheadAttention, PaddingSide, key_padding_mask_from_lengths,
        pad_sequence,
    },
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

struct Batch {
    features: Tensor,
    ignore: Tensor,
    targets: Tensor,
}

fn batch(seed: u64, count: usize, padding: f64) -> Result<Batch> {
    let mut rng = Rng::new(seed);
    let lengths: Vec<_> = (0..count).map(|i| 1 + i * 3 % 7).collect();
    let mut sequences = Vec::with_capacity(count);
    let mut targets = Vec::with_capacity(count);
    for &length in &lengths {
        let values: Vec<_> = (0..4 * length).map(|_| 2.0 * rng.uniform() - 1.0).collect();
        // The label depends on every valid token and ignores the padding.
        let total: f64 = values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| v[0] - 0.5 * v[1])
            .sum();
        targets.push(total / length as f64);
        sequences.push(Tensor::new_with_dtype(values, [length, 4], DType::F32)?);
    }
    Ok(Batch {
        features: pad_sequence(&sequences, true, padding)?,
        ignore: key_padding_mask_from_lengths(&lengths, None, PaddingSide::Right)?,
        targets: Tensor::new_with_dtype(targets, [count, 1], DType::F32)?,
    })
}

fn predict(attention: &MultiheadAttention, head: &Linear, batch: &Batch) -> Result<Tensor> {
    let x = &batch.features;
    let mixed = attention.forward_qkv(x, x, x, None, Some(&batch.ignore), false)?;
    head.forward(&mixed.narrow(1, 0, 1)?.squeeze(Some(1))?)
}

fn main() -> Result<()> {
    let train = batch(31, 32, 0.0)?;
    let held_out = batch(37, 14, 0.0)?;
    let mut rng = Rng::new(43);
    let mut attention = MultiheadAttention::new(4, 2, 0.0, &mut rng)?;
    let head = Linear::new(4, 1, true, &mut rng)?;
    attention.to_dtype(DType::F32)?;
    head.to_dtype(DType::F32)?;
    let mut params = attention.trainable_parameters()?;
    params.extend(head.trainable_parameters()?);
    let mut optimizer = Adam::new(params, 0.025)?.with_step_hooks();
    optimizer.register_step_pre_hook(|o| o.clip_grad_norm(1.0).map(|_| ()));
    let updates = Rc::new(Cell::new(0));
    let counter = updates.clone();
    let observer = optimizer.register_step_post_hook(move |_| counter.set(counter.get() + 1));
    let evaluate = |a: &MultiheadAttention, b: &Batch| {
        no_grad(|| loss::mse(&predict(a, &head, b)?, &b.targets)?.item())
    };
    let initial = evaluate(&attention, &held_out)?;
    attention.train();
    for _ in 0..120 {
        optimizer.zero_grad();
        loss::mse(&predict(&attention, &head, &train)?, &train.targets)?.backward()?;
        optimizer.step()?;
    }
    observer.remove();
    attention.eval();
    let final_loss = evaluate(&attention, &held_out)?;
    // Reconstruct exactly the same examples with a different padding sentinel.
    let repadded = batch(37, 14, 9.0)?;
    let difference = no_grad(|| {
        predict(&attention, &head, &held_out)?.sub(&predict(&attention, &head, &repadded)?)
    })?;
    let padding_error = difference
        .data()
        .into_iter()
        .map(f64::abs)
        .fold(0.0, f64::max);
    println!(
        "{} updates, held-out MSE {initial:.6} -> {final_loss:.6}, padding max error {padding_error:.2e}",
        updates.get()
    );
    assert_eq!(updates.get(), 120);
    assert!(final_loss < 0.1 * initial && padding_error < 1e-5);
    Ok(())
}
