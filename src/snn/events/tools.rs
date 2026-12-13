use crate::{
    Error, Result, Tensor,
    func::FunctionalState,
    nn::{self, Module},
    random::{Rng, RngState},
};
use std::{cell::RefCell, collections::BTreeMap};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Uniform subset of time indices, shared across the whole batch and kept in order.
pub fn random_temporal_delete(
    x: &Tensor,
    remain: usize,
    batch_first: bool,
    rng: &mut Rng,
) -> Result<Tensor> {
    let axis = usize::from(batch_first);
    let t = x
        .shape()
        .get(axis)
        .copied()
        .ok_or_else(|| invalid("missing time axis"))?;
    if remain > t {
        return Err(invalid(
            "cannot retain more frames than the sequence contains",
        ));
    }
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(remain)
        .map_err(|_| invalid("temporal sample is too large"))?;
    let mut next = rng.clone();
    for i in 0..t {
        let needed = remain - indices.len();
        if needed == 0 {
            break;
        }
        if needed == t - i {
            indices.extend(i..t);
            break;
        }
        if next.index(t - i)? < needed {
            indices.push(i);
        }
    }
    let out = x.index_select(axis as isize, &indices)?;
    *rng = next;
    Ok(out)
}

/// Samples on every forward call. Save rng_states for exact replay.
#[derive(Debug)]
pub struct RandomTemporalDelete {
    remain: usize,
    batch_first: bool,
    rng: RefCell<Rng>,
}
impl RandomTemporalDelete {
    pub fn new(remain: usize, batch_first: bool, seed: u64) -> Self {
        Self {
            remain,
            batch_first,
            rng: RefCell::new(Rng::new(seed)),
        }
    }
}
impl Module for RandomTemporalDelete {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        random_temporal_delete(x, self.remain, self.batch_first, &mut self.rng.borrow_mut())
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        vec![("temporal_delete".into(), self.rng.borrow().state_dict())]
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(s)?;
        self.rng.borrow_mut().load_state_dict(&s[0].1)
    }
}

/// Per-class index split. The first ceil(ratio * count) entries in each class
/// go to training. Supply a seed to shuffle within classes before splitting.
pub fn split_to_train_test_set(
    train_ratio: f64,
    labels: &[i64],
    num_classes: usize,
    seed: Option<u64>,
) -> Result<(Vec<usize>, Vec<usize>)> {
    if !(0.0..=1.0).contains(&train_ratio) || num_classes == 0 {
        return Err(invalid(
            "expected a train ratio in [0,1] and a positive class count",
        ));
    }
    let mut grouped = BTreeMap::<usize, Vec<usize>>::new();
    for (i, &label) in labels.iter().enumerate() {
        let label = usize::try_from(label)
            .ok()
            .filter(|&v| v < num_classes)
            .ok_or_else(|| invalid("label outside class range"))?;
        grouped.entry(label).or_default().push(i);
    }
    let (mut train, mut test) = (Vec::new(), Vec::new());
    let mut rng = seed.map(Rng::new);
    for indices in grouped.values_mut() {
        if let Some(rng) = &mut rng {
            rng.shuffle(indices);
        }
        let n = (indices.len() as f64 * train_ratio).ceil() as usize;
        train.extend_from_slice(&indices[..n]);
        test.extend_from_slice(&indices[n..]);
    }
    Ok((train, test))
}

/// Zero-padded [batch, time, ...], Int64 labels and Int64 lengths.
pub fn pad_sequence_collate(batch: &[(Tensor, i64)]) -> Result<(Tensor, Tensor, Tensor)> {
    let (sequences, labels): (Vec<_>, Vec<_>) = batch.iter().cloned().unzip();
    let padded = nn::pad_sequence(&sequences, true, 0.)?;
    let lengths = sequences.iter().map(|x| x.shape()[0] as i64).collect();
    Ok((
        padded,
        Tensor::from_i64(labels, [batch.len()])?,
        Tensor::from_i64(lengths, [batch.len()])?,
    ))
}

/// Boolean [time, batch] mask. True at valid positions, including when the
/// requested time horizon truncates a longer sample.
pub fn padded_sequence_mask(lengths: &Tensor, time: Option<usize>) -> Result<Tensor> {
    if lengths.ndim() != 1 {
        return Err(invalid("lengths must be an Int64 vector"));
    }
    let lengths = lengths.data_i64()?;
    if lengths.iter().any(|&n| n < 0) {
        return Err(invalid("negative sequence length"));
    }
    let steps = match time {
        Some(n) => n,
        None => usize::try_from(
            *lengths
                .iter()
                .max()
                .ok_or_else(|| invalid("cannot infer time from empty lengths"))?,
        )
        .map_err(|_| invalid("length exceeds platform limit"))?,
    };
    let n = steps
        .checked_mul(lengths.len())
        .ok_or_else(|| invalid("mask size overflows"))?;
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .map_err(|_| invalid("mask is too large"))?;
    if n > 0 {
        for t in 0..steps {
            data.extend(lengths.iter().map(|&v| (t as u64) < v as u64));
        }
    }
    Tensor::from_bool(data, [steps, lengths.len()])
}
