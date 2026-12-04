use crate::{Error, Result, Tensor, nn::Module, no_grad};
use std::{
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};

/// Run a gradient-disabled callback in evaluation mode, then restore every
/// registered child's previous mode, including when the callback errors or unwinds.
pub fn with_eval<M: Module + ?Sized, T>(
    model: &mut M,
    action: impl FnOnce(&M) -> Result<T>,
) -> Result<T> {
    let modes = model.named_mode_states();
    model.validate_mode_states(&modes)?;
    let result = catch_unwind(AssertUnwindSafe(|| {
        model.eval();
        no_grad(|| action(model))
    }));
    let restored = model.load_mode_states(&modes);
    match result {
        Ok(value) => restored.and(value),
        Err(panic) => resume_unwind(panic),
    }
}

/// Stream predictions in input order along axis zero. Each output must preserve
/// its chunk's batch length, feature shape and dtype. An empty input runs once so
/// the model determines its output shape. Callbacks receive detached handles.
pub fn for_each_prediction<M: Module + ?Sized>(
    model: &mut M,
    input: &Tensor,
    batch_size: usize,
    mut visit: impl FnMut(Range<usize>, &Tensor) -> Result<()>,
) -> Result<()> {
    let rows = *input
        .shape()
        .first()
        .ok_or_else(|| Error::InvalidShape("prediction needs a batch axis".into()))?;
    if batch_size == 0 {
        return Err(Error::InvalidArgument(
            "prediction batch size must be positive".into(),
        ));
    }
    with_eval(model, |model| {
        let mut features = None;
        let mut start = 0;
        loop {
            let len = batch_size.min(rows - start);
            let chunk = if len == rows {
                input.clone()
            } else {
                input.narrow(0, start, len)?
            };
            let output = model.forward(&chunk)?.detach();
            let shape = output.shape();
            if shape.first() != Some(&len) {
                return Err(Error::InvalidShape(
                    "prediction must preserve the batch axis".into(),
                ));
            }
            let signature = features.get_or_insert_with(|| (shape[1..].to_vec(), output.dtype()));
            if shape[1..] != signature.0 || output.dtype() != signature.1 {
                return Err(Error::InvalidShape(
                    "inconsistent prediction shape or dtype between batches".into(),
                ));
            }
            let end = start + len;
            visit(start..end, &output)?;
            if end == rows {
                return Ok(());
            }
            start = end;
        }
    })
}

/// Collect streamed predictions into a tensor with the original batch length.
/// For large outputs, use [`for_each_prediction`] to consume each chunk directly.
pub fn predict_batched<M: Module + ?Sized>(
    model: &mut M,
    input: &Tensor,
    batch_size: usize,
) -> Result<Tensor> {
    let mut result = None;
    for_each_prediction(model, input, batch_size, |range, output| {
        collect_chunk(&mut result, input.shape()[0], &range, output)
    })?;
    Ok(result.expect("empty inputs also produce one chunk"))
}

fn collect_chunk(
    result: &mut Option<Tensor>,
    rows: usize,
    range: &Range<usize>,
    chunk: &Tensor,
) -> Result<()> {
    if result.is_none() {
        if range.len() == rows {
            *result = Some(chunk.clone());
            return Ok(());
        }
        let mut shape = chunk.shape();
        shape[0] = rows;
        *result = Some(Tensor::full(&shape, 0., chunk.dtype())?);
    }
    result
        .as_ref()
        .expect("allocated above")
        .narrow(0, range.start, range.len())?
        .assign_tensor(chunk)
}

/// Predict the largest `k` logits and their I64 indices for each position in
/// `[N, C, ...]` model outputs. Both results are shaped `[N, k, ...]`.
/// Each chunk is reduced before collecting. Equal scores retain class order.
pub fn predict_topk<M: Module + ?Sized>(
    model: &mut M,
    input: &Tensor,
    batch_size: usize,
    k: usize,
) -> Result<(Tensor, Tensor)> {
    let (mut scores, mut classes) = (None, None);
    for_each_prediction(model, input, batch_size, |range, output| {
        let (values, indices) = output.topk(k, 1, true)?;
        let rows = input.shape()[0];
        collect_chunk(&mut scores, rows, &range, &values)?;
        collect_chunk(&mut classes, rows, &range, &indices)
    })?;
    Ok((
        scores.expect("at least one chunk"),
        classes.expect("at least one chunk"),
    ))
}

/// Predict I64 class indices for logits shaped `[N, C, ...]` in evaluation
/// mode. Each minibatch is reduced before reading the next one, so only its
/// logits and the final `[N, ...]` class map need to fit in memory.
pub fn predict_classes<M: Module + ?Sized>(
    model: &mut M,
    input: &Tensor,
    batch_size: usize,
) -> Result<Tensor> {
    let mut labels = Vec::new();
    let mut shape = Vec::new();
    for_each_prediction(model, input, batch_size, |range, output| {
        let indices = output.argmax(1)?;
        if range.start == 0 {
            shape = output.shape();
            shape.remove(1);
            shape[0] = input.shape()[0];
        }
        labels.extend(indices.into_iter().map(|i| i as i64));
        Ok(())
    })?;
    Tensor::from_i64(labels, shape)
}
