//! Differentiable variable-length sequences in timestep-major packed storage.
use crate::{DType, Error, Result, Tensor};
mod ragged;
pub use ragged::RaggedBatch;

/// A packed batch contains only valid timesteps, ordered by descending length.
/// `sorted_indices[sorted]` identifies the original example; `unsorted_indices`
/// is its inverse. Both permutations are absent when sorting was enforced.
#[derive(Clone, Debug)]
pub struct PackedSequence {
    pub data: Tensor,
    pub batch_sizes: Vec<usize>,
    pub sorted_indices: Option<Vec<usize>>,
    pub unsorted_indices: Option<Vec<usize>>,
}

impl PackedSequence {
    pub fn new(
        data: Tensor,
        batch_sizes: Vec<usize>,
        sorted_indices: Option<Vec<usize>>,
        unsorted_indices: Option<Vec<usize>>,
    ) -> Result<Self> {
        let packed = Self {
            data,
            batch_sizes,
            sorted_indices,
            unsorted_indices,
        };
        packed.validate()?;
        Ok(packed)
    }

    /// Validate public metadata before consuming externally constructed batches.
    pub fn validate(&self) -> Result<()> {
        let shape = self.data.shape();
        if shape.is_empty()
            || self.batch_sizes.is_empty()
            || self.batch_sizes.contains(&0)
            || self.batch_sizes.windows(2).any(|w| w[0] < w[1])
        {
            return Err(Error::InvalidShape(
                "packed data needs a sample axis and nonempty, nonincreasing positive batch sizes"
                    .into(),
            ));
        }
        let count = self
            .batch_sizes
            .iter()
            .try_fold(0usize, |a, &b| a.checked_add(b))
            .ok_or_else(|| Error::InvalidShape("packed row count overflows".into()))?;
        if shape[0] != count {
            return Err(Error::InvalidShape(
                "packed row count disagrees with batch sizes".into(),
            ));
        }
        // Consumers build row indexes and sample lengths even when trailing
        // feature axes have zero width.
        super::checked_elements(&[count])?;
        match (&self.sorted_indices, &self.unsorted_indices) {
            (None, None) => {}
            (Some(sorted), Some(unsorted)) => {
                let batch = self.batch_sizes[0];
                if sorted.len() != batch || unsorted.len() != batch {
                    return Err(Error::InvalidArgument(
                        "packed permutation length mismatch".into(),
                    ));
                }
                let mut seen = vec![false; batch];
                for (position, &original) in sorted.iter().enumerate() {
                    if original >= batch || seen[original] || unsorted[original] != position {
                        return Err(Error::InvalidArgument(
                            "packed permutations must be inverse bijections".into(),
                        ));
                    }
                    seen[original] = true;
                }
            }
            _ => {
                return Err(Error::InvalidArgument(
                    "packed sorted and unsorted indices must be supplied together".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn batch_size(&self) -> usize {
        self.batch_sizes.first().copied().unwrap_or(0)
    }
    pub fn time_steps(&self) -> usize {
        self.batch_sizes.len()
    }
    pub fn lengths(&self) -> Result<Vec<usize>> {
        self.validate()?;
        Ok(self.original_lengths())
    }

    fn original_lengths(&self) -> Vec<usize> {
        let mut lengths = vec![0; self.batch_size()];
        let mut previous = lengths.len();
        for (time, &active) in self.batch_sizes.iter().enumerate() {
            lengths[active..previous].fill(time);
            previous = active;
        }
        lengths[..previous].fill(self.time_steps());
        match &self.unsorted_indices {
            Some(indices) => indices.iter().map(|&i| lengths[i]).collect(),
            None => lengths,
        }
    }

    fn sorted_position(&self, sample: usize) -> usize {
        self.unsorted_indices
            .as_ref()
            .map_or(sample, |order| order[sample])
    }

    /// Select the final valid timestep of each sample in original batch order.
    /// For a bidirectional RNN this returns the last output in time, including
    /// its reverse-direction component at that time.
    pub fn last_valid(&self) -> Result<Tensor> {
        self.validate()?;
        let offsets = row_offsets(&self.batch_sizes);
        let rows: Vec<_> = self
            .original_lengths()
            .into_iter()
            .enumerate()
            .map(|(sample, length)| offsets[length - 1] + self.sorted_position(sample))
            .collect();
        self.data.gather_rows(&rows)
    }

    pub fn with_data(&self, data: Tensor) -> Result<Self> {
        Self::new(
            data,
            self.batch_sizes.clone(),
            self.sorted_indices.clone(),
            self.unsorted_indices.clone(),
        )
    }
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        self.with_data(self.data.to_dtype(dtype)?)
    }
    pub fn detach(&self) -> Result<Self> {
        self.with_data(self.data.detach())
    }
}

/// Return the inverse of a zero-based permutation. Reject repeats and gaps.
pub fn invert_permutation(order: &[usize]) -> Result<Vec<usize>> {
    let mut inverse = vec![usize::MAX; order.len()];
    for (position, &original) in order.iter().enumerate() {
        if original >= order.len() || inverse[original] != usize::MAX {
            return Err(Error::InvalidArgument(
                "indices must form a permutation".into(),
            ));
        }
        inverse[original] = position;
    }
    Ok(inverse)
}

// Callers validate that the summed sizes fit the data row axis.
fn row_offsets(sizes: &[usize]) -> Vec<usize> {
    let mut position = 0;
    sizes
        .iter()
        .map(|&size| {
            let offset = position;
            position += size;
            offset
        })
        .collect()
}

struct PackingOrder {
    order: Vec<usize>,
    batch_sizes: Vec<usize>,
}

impl PackingOrder {
    fn new(lengths: &[usize], enforce_sorted: bool) -> Result<Self> {
        if lengths.is_empty() || lengths.contains(&0) {
            return Err(Error::InvalidArgument(
                "packing needs nonempty sequences".into(),
            ));
        }
        let mut order: Vec<_> = (0..lengths.len()).collect();
        if enforce_sorted {
            if lengths.windows(2).any(|w| w[0] < w[1]) {
                return Err(Error::InvalidArgument(
                    "enforce_sorted requires descending sequence lengths".into(),
                ));
            }
        } else {
            order.sort_by_key(|&i| std::cmp::Reverse(lengths[i]));
        }
        let time = lengths[order[0]];
        super::checked_elements(&[time])?;
        let mut batch_sizes = Vec::with_capacity(time);
        let mut active = order.len();
        for t in 0..time {
            while lengths[order[active - 1]] <= t {
                active -= 1;
            }
            batch_sizes.push(active);
        }
        Ok(Self { order, batch_sizes })
    }

    fn finish(self, data: Tensor, enforce_sorted: bool) -> Result<PackedSequence> {
        let (order, inverse) = if enforce_sorted {
            (None, None)
        } else {
            let inverse = invert_permutation(&self.order)?;
            (Some(self.order), Some(inverse))
        };
        PackedSequence::new(data, self.batch_sizes, order, inverse)
    }
}

/// Pack `[batch,time,...]` or `[time,batch,...]` padded values. Lengths must be
/// positive and at most the padded time dimension. Extra padded time is ignored.
pub fn pack_padded_sequence(
    input: &Tensor,
    lengths: &[usize],
    batch_first: bool,
    enforce_sorted: bool,
) -> Result<PackedSequence> {
    pack_padded_sequence_with_side(
        input,
        lengths,
        batch_first,
        enforce_sorted,
        PaddingSide::Right,
    )
}

/// Pack padded data using the side chosen by the collator. Left padding is
/// skipped before reading each sample's first valid timestep.
pub fn pack_padded_sequence_with_side(
    input: &Tensor,
    lengths: &[usize],
    batch_first: bool,
    enforce_sorted: bool,
    side: PaddingSide,
) -> Result<PackedSequence> {
    let shape = input.shape();
    if shape.len() < 2 {
        return Err(Error::InvalidShape(
            "padded sequence needs time and batch axes".into(),
        ));
    }
    let (batch, time) = if batch_first {
        (shape[0], shape[1])
    } else {
        (shape[1], shape[0])
    };
    if lengths.len() != batch || lengths.iter().any(|&n| n > time) {
        return Err(Error::InvalidArgument(
            "one positive length within the time dimension is required per sample".into(),
        ));
    }
    let layout = PackingOrder::new(lengths, enforce_sorted)?;
    let count = lengths
        .iter()
        .try_fold(0usize, |n, &len| n.checked_add(len))
        .ok_or_else(|| Error::InvalidShape("packed row count overflows".into()))?;
    let mut packed_shape = vec![count];
    packed_shape.extend_from_slice(&shape[2..]);
    let size = super::checked_elements(&packed_shape)?;
    let mut elements = Vec::with_capacity(size);
    if size > 0 {
        let width = size / count;
        for (t, &active) in layout.batch_sizes.iter().enumerate() {
            for &sample in &layout.order[..active] {
                let position = side.start(time, lengths[sample]) + t;
                let row = if batch_first {
                    sample * time + position
                } else {
                    position * batch + sample
                };
                elements.extend(row * width..(row + 1) * width);
            }
        }
    }
    layout.finish(input.take_map(elements, packed_shape)?, enforce_sorted)
}

/// Pack right-padded data with lengths from a rank-one CPU I64 tensor.
/// This accepts strided lengths directly from a data loader.
pub fn pack_padded_sequence_tensor(
    input: &Tensor,
    lengths: &Tensor,
    batch_first: bool,
    enforce_sorted: bool,
) -> Result<PackedSequence> {
    pack_padded_sequence_tensor_with_side(
        input,
        lengths,
        batch_first,
        enforce_sorted,
        PaddingSide::Right,
    )
}
/// Pack CPU I64 tensor lengths using the collator's padding side.
pub fn pack_padded_sequence_tensor_with_side(
    input: &Tensor,
    lengths: &Tensor,
    batch_first: bool,
    enforce_sorted: bool,
    side: PaddingSide,
) -> Result<PackedSequence> {
    pack_padded_sequence_with_side(
        input,
        &tensor_lengths(lengths)?,
        batch_first,
        enforce_sorted,
        side,
    )
}

fn tensor_lengths(lengths: &Tensor) -> Result<Vec<usize>> {
    if lengths.ndim() != 1 {
        return Err(Error::InvalidShape(
            "lengths must have shape [batch]".into(),
        ));
    }
    lengths
        .data_i64()?
        .into_iter()
        .map(|len| {
            usize::try_from(len)
                .map_err(|_| Error::InvalidArgument("invalid sequence length".into()))
        })
        .collect()
}

/// Restore padded values and lengths in the original example order.
pub fn pad_packed_sequence(
    sequence: &PackedSequence,
    batch_first: bool,
    padding_value: f64,
    total_length: Option<usize>,
) -> Result<(Tensor, Vec<usize>)> {
    pad_packed_sequence_with_side(
        sequence,
        batch_first,
        padding_value,
        total_length,
        PaddingSide::Right,
    )
}

/// Restore a packed batch with the requested side, fill value, and time dimension.
/// The first tuple element uses the requested layout and the second lists the
/// original sample lengths.
pub fn pad_packed_sequence_with_side(
    sequence: &PackedSequence,
    batch_first: bool,
    padding_value: f64,
    total_length: Option<usize>,
    side: PaddingSide,
) -> Result<(Tensor, Vec<usize>)> {
    pad_packed_impl(
        sequence,
        batch_first,
        Padding::Number(padding_value),
        total_length,
        side,
    )
}

/// Pad packed rows using an exact scalar of the data dtype. Floating scalar
/// gradients accumulate from the padding elements.
pub fn pad_packed_sequence_with_value(
    sequence: &PackedSequence,
    batch_first: bool,
    padding: &Tensor,
    total_length: Option<usize>,
    side: PaddingSide,
) -> Result<(Tensor, Vec<usize>)> {
    pad_packed_impl(
        sequence,
        batch_first,
        Padding::Scalar(padding),
        total_length,
        side,
    )
}

fn pad_packed_impl(
    sequence: &PackedSequence,
    batch_first: bool,
    padding: Padding<'_>,
    total_length: Option<usize>,
    side: PaddingSide,
) -> Result<(Tensor, Vec<usize>)> {
    sequence.validate()?;
    let lengths = sequence.original_lengths();
    let offsets = row_offsets(&sequence.batch_sizes);
    let data = pad_rows(
        &sequence.data,
        &lengths,
        batch_first,
        padding,
        total_length,
        side,
        |sample, t| offsets[t] + sequence.sorted_position(sample),
    )?;
    Ok((data, lengths))
}

fn pad_rows(
    values: &Tensor,
    lengths: &[usize],
    batch_first: bool,
    padding: Padding<'_>,
    total_length: Option<usize>,
    side: PaddingSide,
    source_row: impl Fn(usize, usize) -> usize,
) -> Result<Tensor> {
    padding.validate(values.dtype())?;
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let time = total_length.unwrap_or(longest);
    if time < longest {
        return Err(Error::InvalidArgument(
            "total length is shorter than the longest sequence".into(),
        ));
    }
    let batch = lengths.len();
    let data_shape = values.shape();
    let mut shape = if batch_first {
        vec![batch, time]
    } else {
        vec![time, batch]
    };
    shape.extend_from_slice(&data_shape[1..]);
    let size = super::checked_elements(&shape)?;
    if shape.len() > 32 {
        return Err(Error::InvalidShape(
            "padded output exceeds tensor rank limit".into(),
        ));
    }
    if size == 0 {
        return padding
            .with_zero_gradient(values)?
            .take_map(Vec::new(), shape);
    }
    let valid_rows = data_shape[0];
    // A single constant row supplies every padding position. A single gather
    // then routes gradients from valid positions into packed storage.
    let data = if time * batch == valid_rows {
        padding.with_zero_gradient(values)?
    } else {
        let mut padding_shape = data_shape;
        padding_shape[0] = 1;
        Tensor::concat(
            &[
                values.clone(),
                padding.block(&padding_shape, values.dtype())?,
            ],
            0,
        )?
    };
    let mut rows = vec![valid_rows; time * batch];
    for (sample, &length) in lengths.iter().enumerate() {
        let first = side.start(time, length);
        for t in 0..length {
            let row = if batch_first {
                sample * time + first + t
            } else {
                (first + t) * batch + sample
            };
            rows[row] = source_row(sample, t);
        }
    }
    data.gather_rows(&rows)?.reshape(&shape)
}

#[derive(Clone, Copy)]
enum Padding<'a> {
    Number(f64),
    Scalar(&'a Tensor),
}
impl Padding<'_> {
    // A trainable fill is an explicit input to the operation even when the
    // batch has no padding. Concatenating an empty view keeps its zero gradient
    // without multiplying the fill by zero (it can be NaN or infinite).
    fn with_zero_gradient(self, values: &Tensor) -> Result<Tensor> {
        if let Self::Scalar(fill) = self
            && fill.requires_grad()
            && crate::is_grad_enabled()
        {
            let mut shape = values.shape();
            shape[0] = 0;
            return Tensor::concat(&[values.clone(), fill.expand(&shape)?], 0);
        }
        Ok(values.clone())
    }
    fn validate(self, dtype: DType) -> Result<()> {
        if let Self::Scalar(x) = self
            && (x.ndim() != 0 || x.dtype() != dtype)
        {
            return Err(Error::InvalidArgument(
                "padding must be a scalar tensor matching the sequence dtype".into(),
            ));
        }
        Ok(())
    }
    fn block(self, shape: &[usize], dtype: DType) -> Result<Tensor> {
        match self {
            Self::Number(v) => Tensor::full(shape, v, dtype),
            Self::Scalar(x) => x.expand(shape),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PaddingSide {
    Left,
    #[default]
    Right,
}

impl PaddingSide {
    fn start(self, time: usize, length: usize) -> usize {
        match self {
            Self::Left => time - length,
            Self::Right => 0,
        }
    }
}

/// Stack differently sized `[time,...]` tensors, padding on the right.
pub fn pad_sequence(sequences: &[Tensor], batch_first: bool, padding_value: f64) -> Result<Tensor> {
    pad_sequence_with_side(sequences, batch_first, padding_value, PaddingSide::Right)
}

pub fn pad_sequence_with_side(
    sequences: &[Tensor],
    batch_first: bool,
    padding_value: f64,
    side: PaddingSide,
) -> Result<Tensor> {
    pad_sequence_impl(sequences, batch_first, Padding::Number(padding_value), side)
}

/// Pad a list with an exact, same-dtype scalar (including I64 and Bool).
/// A trainable floating scalar participates in autograd at padded positions.
pub fn pad_sequence_with_value(
    sequences: &[Tensor],
    batch_first: bool,
    padding: &Tensor,
    side: PaddingSide,
) -> Result<Tensor> {
    pad_sequence_impl(sequences, batch_first, Padding::Scalar(padding), side)
}

fn pad_sequence_impl(
    sequences: &[Tensor],
    batch_first: bool,
    padding: Padding<'_>,
    side: PaddingSide,
) -> Result<Tensor> {
    let (template, dtype) = sequence_template(sequences)?;
    padding.validate(dtype)?;
    let time = sequences
        .iter()
        .map(|s| s.shape()[0])
        .max()
        .expect("nonempty");
    let mut output_shape = vec![sequences.len(), time];
    output_shape.extend_from_slice(&template[1..]);
    super::checked_elements(&output_shape)?;
    if output_shape.len() > 32 {
        return Err(Error::InvalidShape(
            "padding increases tensor rank above 32".into(),
        ));
    }
    let mut blocks = Vec::with_capacity(sequences.len());
    let mut any_padding = false;
    for sequence in sequences {
        let mut padding_shape = template.clone();
        padding_shape[0] = time - sequence.shape()[0];
        if padding_shape[0] == 0 {
            blocks.push(sequence.clone());
        } else {
            any_padding = true;
            let padding = padding.block(&padding_shape, dtype)?;
            blocks.push(Tensor::concat(
                &match side {
                    PaddingSide::Left => [padding, sequence.clone()],
                    PaddingSide::Right => [sequence.clone(), padding],
                },
                0,
            )?);
        }
    }
    let output = Tensor::stack(&blocks, 0)?;
    let output = if any_padding {
        output
    } else {
        padding.with_zero_gradient(&output)?
    };
    if batch_first {
        Ok(output)
    } else {
        output.transpose(0, 1)
    }
}

fn sequence_template(sequences: &[Tensor]) -> Result<(Vec<usize>, DType)> {
    let first = sequences
        .first()
        .ok_or_else(|| Error::InvalidArgument("expected a nonempty sequence list".into()))?;
    let shape = first.shape();
    if shape.is_empty()
        || sequences
            .iter()
            .any(|s| s.shape().get(1..) != Some(&shape[1..]) || s.dtype() != first.dtype())
    {
        return Err(Error::InvalidShape(
            "sequences need matching trailing shapes and dtypes".into(),
        ));
    }
    Ok((shape, first.dtype()))
}

/// Pack a list of nonempty sequences directly, allocating storage only for
/// valid timesteps. Sorting is stable, including ties.
pub fn pack_sequence(sequences: &[Tensor], enforce_sorted: bool) -> Result<PackedSequence> {
    sequence_template(sequences)?;
    let lengths: Vec<_> = sequences.iter().map(|s| s.shape()[0]).collect();
    let layout = PackingOrder::new(&lengths, enforce_sorted)?;
    let data = Tensor::concat(sequences, 0)?;
    let offsets = row_offsets(&lengths);
    pack_values(&data, &offsets, layout, enforce_sorted)
}

fn pack_values(
    data: &Tensor,
    offsets: &[usize],
    layout: PackingOrder,
    enforce_sorted: bool,
) -> Result<PackedSequence> {
    super::checked_elements(&[data.shape()[0]])?;
    let mut rows = Vec::with_capacity(data.shape()[0]);
    for (t, &active) in layout.batch_sizes.iter().enumerate() {
        rows.extend(
            layout.order[..active]
                .iter()
                .map(|&sample| offsets[sample] + t),
        );
    }
    layout.finish(data.gather_rows(&rows)?, enforce_sorted)
}

/// Recover individual sequences in original input order without constructing a padded batch.
pub fn unpack_sequence(sequence: &PackedSequence) -> Result<Vec<Tensor>> {
    let (values, lengths) = packed_to_values(sequence)?;
    values.split_with_sizes(&lengths, 0)
}

fn packed_to_values(sequence: &PackedSequence) -> Result<(Tensor, Vec<usize>)> {
    sequence.validate()?;
    let lengths = sequence.original_lengths();
    let offsets = row_offsets(&sequence.batch_sizes);
    let mut rows = Vec::with_capacity(sequence.data.shape()[0]);
    for (sample, &len) in lengths.iter().enumerate() {
        let sorted = sequence.sorted_position(sample);
        rows.extend(offsets[..len].iter().map(|offset| offset + sorted));
    }
    Ok((sequence.data.gather_rows(&rows)?, lengths))
}

/// Strip right padding from a batch, allowing empty sequences. Returned tensors
/// are views into the input in original batch order.
pub fn unpad_sequence(input: &Tensor, lengths: &[usize], batch_first: bool) -> Result<Vec<Tensor>> {
    unpad_sequence_with_side(input, lengths, batch_first, PaddingSide::Right)
}

/// Strip right padding using lengths read from a rank-one I64 tensor.
pub fn unpad_sequence_tensor(
    input: &Tensor,
    lengths: &Tensor,
    batch_first: bool,
) -> Result<Vec<Tensor>> {
    unpad_sequence_tensor_with_side(input, lengths, batch_first, PaddingSide::Right)
}
/// Recover left- or right-padded sequences using rank-one CPU I64 lengths.
pub fn unpad_sequence_tensor_with_side(
    input: &Tensor,
    lengths: &Tensor,
    batch_first: bool,
    side: PaddingSide,
) -> Result<Vec<Tensor>> {
    unpad_sequence_with_side(input, &tensor_lengths(lengths)?, batch_first, side)
}

/// Recover sequences padded on the left or right, optionally from time-major input.
pub fn unpad_sequence_with_side(
    input: &Tensor,
    lengths: &[usize],
    batch_first: bool,
    side: PaddingSide,
) -> Result<Vec<Tensor>> {
    let shape = input.shape();
    let batch_axis = usize::from(!batch_first);
    if shape.len() < 2 || shape[batch_axis] != lengths.len() {
        return Err(Error::InvalidShape(
            "expected a batch and time axis and one length per sample".into(),
        ));
    }
    let time = shape[1 - batch_axis];
    if lengths.iter().any(|&len| len > time) {
        return Err(Error::InvalidArgument(
            "sequence length exceeds padded time".into(),
        ));
    }
    lengths
        .iter()
        .enumerate()
        .map(|(i, &len)| {
            input
                .select(batch_axis as isize, i as isize)?
                .narrow(0, side.start(time, len), len)
        })
        .collect()
}

/// Create a `[batch, time]` boolean key-padding mask in original sample order.
/// True entries exclude padding in multi-head attention. An omitted total
/// length uses the longest input length, or zero for an empty batch.
pub fn key_padding_mask_from_lengths(
    lengths: &[usize],
    total_length: Option<usize>,
    side: PaddingSide,
) -> Result<Tensor> {
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let time = total_length.unwrap_or(longest);
    if time < longest {
        return Err(Error::InvalidArgument(
            "mask is shorter than the longest sequence".into(),
        ));
    }
    let shape = vec![lengths.len(), time];
    let mut mask = vec![true; super::checked_elements(&shape)?];
    for (sample, &len) in lengths.iter().enumerate() {
        let start = sample * time + side.start(time, len);
        mask[start..start + len].fill(false);
    }
    Tensor::from_bool(mask, shape)
}
