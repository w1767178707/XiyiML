use super::{
    PackedSequence, PackingOrder, Padding, PaddingSide, key_padding_mask_from_lengths, pack_values,
    packed_to_values, pad_rows, sequence_template, tensor_lengths,
};
use crate::{Error, Result, Tensor};
use std::rc::Rc;

/// A sample-major jagged batch. Sample `i` occupies `values[offsets[i]..offsets[i+1]]`.
/// Repeated offsets represent empty samples. The values tensor retains its
/// layout, dtype and autograd history; offsets are immutable indexing metadata.
#[derive(Clone, Debug)]
pub struct RaggedBatch {
    values: Tensor,
    offsets: Rc<Vec<usize>>,
}

impl RaggedBatch {
    /// Construct without copying values, including strided views. The first
    /// offset must be zero and the last must equal the number of value rows.
    pub fn new(values: Tensor, offsets: Vec<usize>) -> Result<Self> {
        if values.ndim() == 0
            || offsets.first() != Some(&0)
            || offsets.last() != values.shape().first()
            || offsets.windows(2).any(|p| p[0] > p[1])
        {
            return Err(Error::InvalidShape(
                "ragged offsets must cover the value rows in nondecreasing order from zero".into(),
            ));
        }
        Ok(Self {
            values,
            offsets: Rc::new(offsets),
        })
    }

    /// Accept rank-one CPU I64 offsets, including noncontiguous metadata tensors.
    pub fn from_offsets_tensor(values: Tensor, offsets: &Tensor) -> Result<Self> {
        Self::new(values, tensor_lengths(offsets)?)
    }

    pub fn from_sequences(sequences: &[Tensor]) -> Result<Self> {
        sequence_template(sequences)?;
        let offsets = offsets_from_lengths(sequences.iter().map(|x| x.shape()[0]))?;
        Self::new(Tensor::concat(sequences, 0)?, offsets)
    }

    /// Copy valid timesteps from dense storage in original sample order.
    /// Zero lengths and an empty batch are valid.
    pub fn from_padded(
        input: &Tensor,
        lengths: &[usize],
        batch_first: bool,
        side: PaddingSide,
    ) -> Result<Self> {
        let shape = input.shape();
        let batch_axis = usize::from(!batch_first);
        if shape.len() < 2 || shape[batch_axis] != lengths.len() {
            return Err(Error::InvalidShape(
                "padded batch needs one length per sample".into(),
            ));
        }
        let time = shape[1 - batch_axis];
        if lengths.iter().any(|&len| len > time) {
            return Err(Error::InvalidArgument(
                "sequence length exceeds padded time".into(),
            ));
        }
        let offsets = offsets_from_lengths(lengths.iter().copied())?;
        let rows = *offsets.last().expect("initial zero offset");
        let mut values_shape = vec![rows];
        values_shape.extend_from_slice(&shape[2..]);
        let size = super::super::checked_elements(&values_shape)?;
        let mut map = Vec::with_capacity(size);
        if size != 0 {
            let width = size / rows;
            for (sample, &len) in lengths.iter().enumerate() {
                let start = side.start(time, len);
                for t in start..start + len {
                    let row = if batch_first {
                        sample * time + t
                    } else {
                        t * lengths.len() + sample
                    };
                    map.extend(row * width..(row + 1) * width);
                }
            }
        }
        Self::new(input.take_map(map, values_shape)?, offsets)
    }

    pub fn from_padded_tensor(
        input: &Tensor,
        lengths: &Tensor,
        batch_first: bool,
        side: PaddingSide,
    ) -> Result<Self> {
        Self::from_padded(input, &tensor_lengths(lengths)?, batch_first, side)
    }

    /// Convert timestep-major packed rows to sample-major values in original order.
    pub fn from_packed(packed: &PackedSequence) -> Result<Self> {
        let (values, lengths) = packed_to_values(packed)?;
        Self::new(values, offsets_from_lengths(lengths)?)
    }
    pub fn values(&self) -> &Tensor {
        &self.values
    }
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }
    pub fn batch_size(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn lengths(&self) -> Vec<usize> {
        self.offsets.windows(2).map(|p| p[1] - p[0]).collect()
    }
    pub fn offsets_tensor(&self) -> Result<Tensor> {
        metadata_tensor(&self.offsets)
    }
    pub fn lengths_tensor(&self) -> Result<Tensor> {
        metadata_tensor(&self.lengths())
    }

    /// Share existing offsets while replacing the feature tensor, such as
    /// after applying an embedding or affine transform to every valid row.
    pub fn with_values(&self, values: Tensor) -> Result<Self> {
        if values.shape().first() != self.offsets.last() {
            return Err(Error::InvalidShape(
                "replacement values must preserve the ragged row count".into(),
            ));
        }
        Ok(Self {
            values,
            offsets: Rc::clone(&self.offsets),
        })
    }

    /// Borrow an individual sample as a tensor view into the values storage.
    pub fn get(&self, index: usize) -> Result<Tensor> {
        if index >= self.batch_size() {
            return Err(Error::InvalidArgument(
                "ragged sample index is outside the batch".into(),
            ));
        }
        self.values.narrow(
            0,
            self.offsets[index],
            self.offsets[index + 1] - self.offsets[index],
        )
    }
    pub fn unbind(&self) -> Result<Vec<Tensor>> {
        self.values.split_with_sizes(&self.lengths(), 0)
    }

    /// Convert to the RNN packed layout. Packing requires at least one sample
    /// and every length must be positive, as in PyTorch's pack_sequence.
    pub fn to_packed(&self, enforce_sorted: bool) -> Result<PackedSequence> {
        let layout = PackingOrder::new(&self.lengths(), enforce_sorted)?;
        pack_values(&self.values, &self.offsets, layout, enforce_sorted)
    }

    pub fn to_padded(
        &self,
        batch_first: bool,
        padding_value: f64,
        total_length: Option<usize>,
        side: PaddingSide,
    ) -> Result<Tensor> {
        self.pad(
            batch_first,
            Padding::Number(padding_value),
            total_length,
            side,
        )
    }
    pub fn to_padded_with_value(
        &self,
        batch_first: bool,
        padding: &Tensor,
        total_length: Option<usize>,
        side: PaddingSide,
    ) -> Result<Tensor> {
        self.pad(batch_first, Padding::Scalar(padding), total_length, side)
    }
    fn pad(
        &self,
        batch_first: bool,
        padding: Padding<'_>,
        total_length: Option<usize>,
        side: PaddingSide,
    ) -> Result<Tensor> {
        pad_rows(
            &self.values,
            &self.lengths(),
            batch_first,
            padding,
            total_length,
            side,
            |sample, t| self.offsets[sample] + t,
        )
    }
    /// True denotes padding, in the `[batch,time]` layout used by attention.
    pub fn key_padding_mask(
        &self,
        total_length: Option<usize>,
        side: PaddingSide,
    ) -> Result<Tensor> {
        key_padding_mask_from_lengths(&self.lengths(), total_length, side)
    }
}

fn offsets_from_lengths(lengths: impl IntoIterator<Item = usize>) -> Result<Vec<usize>> {
    let mut offsets = vec![0usize];
    let mut total = 0usize;
    for n in lengths {
        total = total
            .checked_add(n)
            .ok_or_else(|| Error::InvalidShape("ragged row count overflows".into()))?;
        offsets.push(total);
    }
    Ok(offsets)
}

fn metadata_tensor(values: &[usize]) -> Result<Tensor> {
    let data = values
        .iter()
        .map(|&n| {
            i64::try_from(n)
                .map_err(|_| Error::InvalidArgument("sequence metadata exceeds I64".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::from_i64(data, [values.len()])
}
