//! Mixed basic/advanced indexing. Index values are discrete, never differentiated.
use super::*;

/// Python-style index components for [`Tensor::index_with`].
/// Basic integer/slice/new-axis indexing returns a view. Integer arrays and
/// boolean masks return a copy, with broadcasted advanced axes placed together.
#[derive(Clone, Debug)]
pub enum TensorIndex {
    All,
    Int(isize),
    Slice {
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    },
    Tensor(Tensor),
    Bool(bool),
    NewAxis,
    Ellipsis,
}

impl From<isize> for TensorIndex {
    fn from(value: isize) -> Self {
        Self::Int(value)
    }
}
impl From<bool> for TensorIndex {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}
impl From<&Tensor> for TensorIndex {
    fn from(value: &Tensor) -> Self {
        Self::Tensor(value.clone())
    }
}

fn consumed(index: &TensorIndex) -> Result<usize> {
    Ok(match index {
        TensorIndex::NewAxis | TensorIndex::Ellipsis | TensorIndex::Bool(_) => 0,
        TensorIndex::Tensor(t) if t.dtype() == DType::Bool => t.ndim(),
        TensorIndex::Tensor(t) if t.dtype() != DType::I64 => {
            return Err(Error::InvalidArgument(
                "tensor indices must use I64 or Bool dtype".into(),
            ));
        }
        _ => 1,
    })
}

fn normalized_indices(indices: &[TensorIndex], rank: usize) -> Result<Vec<TensorIndex>> {
    if indices
        .iter()
        .filter(|i| matches!(i, TensorIndex::Ellipsis))
        .count()
        > 1
    {
        return Err(Error::InvalidArgument(
            "only one ellipsis is allowed".into(),
        ));
    }
    let used = indices.iter().try_fold(0usize, |n, i| {
        n.checked_add(consumed(i)?)
            .ok_or_else(|| Error::InvalidShape("index rank overflow".into()))
    })?;
    if used > rank {
        return Err(Error::InvalidShape("too many tensor indices".into()));
    }
    let mut result = Vec::new();
    let has_ellipsis = indices.iter().any(|i| matches!(i, TensorIndex::Ellipsis));
    for index in indices {
        if matches!(index, TensorIndex::Ellipsis) {
            result.extend(std::iter::repeat_n(TensorIndex::All, rank - used));
        } else {
            result.push(index.clone());
        }
    }
    if !has_ellipsis {
        result.extend(std::iter::repeat_n(TensorIndex::All, rank - used));
    }
    Ok(result)
}

fn boolean_scalar(value: bool) -> Result<Tensor> {
    Tensor::from_i64(
        if value { vec![0] } else { vec![] },
        vec![usize::from(value)],
    )
}

/// Apply basic components first, retaining the advanced index for each axis.
fn prepare(input: &Tensor, indices: &[TensorIndex]) -> Result<(Tensor, Vec<Option<Tensor>>)> {
    let indices = normalized_indices(indices, input.ndim())?;
    let mut view = input.clone();
    let mut axes = Vec::new();
    let mut axis = 0;
    for index in indices {
        match index {
            TensorIndex::All => {
                axes.push(None);
                axis += 1;
            }
            TensorIndex::Int(i) => view = view.select(axis as isize, i)?,
            TensorIndex::Slice { start, end, step } => {
                view = view.slice(axis as isize, start, end, step)?;
                axes.push(None);
                axis += 1;
            }
            TensorIndex::NewAxis => {
                view = view.unsqueeze(axis as isize)?;
                axes.push(None);
                axis += 1;
            }
            TensorIndex::Bool(value) => {
                view = view.unsqueeze(axis as isize)?;
                axes.push(Some(boolean_scalar(value)?));
                axis += 1;
            }
            TensorIndex::Tensor(t) if t.dtype() == DType::Bool && t.ndim() == 0 => {
                view = view.unsqueeze(axis as isize)?;
                axes.push(Some(boolean_scalar(t.data_bool()?[0])?));
                axis += 1;
            }
            TensorIndex::Tensor(t) if t.dtype() == DType::Bool => {
                if view.shape()[axis..axis + t.ndim()] != t.shape() {
                    return Err(Error::InvalidShape(
                        "boolean mask must match the dimensions it consumes".into(),
                    ));
                }
                for column in t.nonzero_tuple()? {
                    axes.push(Some(column));
                    axis += 1;
                }
            }
            TensorIndex::Tensor(t) if t.ndim() == 0 => {
                let i = isize::try_from(t.data_i64()?[0])
                    .map_err(|_| Error::InvalidArgument("scalar index out of range".into()))?;
                view = view.select(axis as isize, i)?;
            }
            TensorIndex::Tensor(t) => {
                axes.push(Some(t));
                axis += 1;
            }
            TensorIndex::Ellipsis => unreachable!("ellipsis was expanded"),
        }
    }
    Ok((view, axes))
}

fn advanced_map(input: &Tensor, axes: &[Option<Tensor>]) -> Result<(Vec<usize>, Vec<usize>)> {
    let positions = axes
        .iter()
        .enumerate()
        .filter_map(|(a, t)| t.as_ref().map(|_| a))
        .collect::<Vec<_>>();
    let first = positions[0];
    let last = *positions.last().expect("at least one advanced axis");
    let adjacent = last - first + 1 == positions.len();
    let shape = input.shape();
    let broadcast = axes
        .iter()
        .flatten()
        .try_fold(Vec::new(), |s, t| broadcast_shape(&s, &t.shape()))?;
    let bcount = elements(&broadcast)?;
    let insertion = if adjacent { first } else { 0 };
    let mut output = Vec::new();
    let mut basic_output_axes = vec![0; axes.len()];
    for (a, t) in axes.iter().enumerate() {
        if output.len() == insertion {
            output.extend_from_slice(&broadcast);
        }
        if t.is_none() {
            basic_output_axes[a] = output.len();
            output.push(shape[a]);
        }
    }
    if output.len() == insertion {
        output.extend_from_slice(&broadcast);
    }
    let count = elements(&output)?;
    // Empty selections have no addresses to validate or dereference.
    if count == 0 {
        return Ok((Vec::new(), output));
    }
    let mut expanded = Vec::with_capacity(axes.len());
    for (a, index) in axes.iter().enumerate() {
        let Some(index) = index else {
            expanded.push(None);
            continue;
        };
        let data = index.data_i64()?;
        let offsets = broadcast_map(&broadcast, &index.shape());
        let values = offsets
            .into_iter()
            .map(|i| {
                let raw = data[i];
                let value = if raw < 0 {
                    usize::try_from(raw.unsigned_abs())
                        .ok()
                        .and_then(|v| shape[a].checked_sub(v))
                } else {
                    usize::try_from(raw).ok()
                };
                value
                    .filter(|&v| v < shape[a])
                    .ok_or_else(|| Error::InvalidArgument("advanced index out of range".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        debug_assert_eq!(values.len(), bcount);
        expanded.push(Some(values));
    }
    let os = strides(&output);
    let bs = strides(&broadcast);
    let source = strides(&shape);
    let map = (0..count)
        .map(|i| {
            let b = (0..broadcast.len())
                .map(|j| (i / os[insertion + j] % broadcast[j]) * bs[j])
                .sum::<usize>();
            expanded
                .iter()
                .enumerate()
                .map(|(a, values)| {
                    let c = values.as_ref().map_or_else(
                        || i / os[basic_output_axes[a]] % shape[a],
                        |values| values[b],
                    );
                    c * source[a]
                })
                .sum()
        })
        .collect();
    Ok((map, output))
}

impl Tensor {
    /// Mixed basic and advanced indexing. Masks consume matching input axes;
    /// separated advanced axes move to the front, adjacent ones stay in place.
    /// Positive slice steps match PyTorch. Basic-only results share storage.
    pub fn index_with(&self, indices: &[TensorIndex]) -> Result<Self> {
        let (view, axes) = prepare(self, indices)?;
        if axes.iter().all(Option::is_none) {
            return Ok(view);
        }
        let (map, shape) = advanced_map(&view, &axes)?;
        view.take_map(map, shape)
    }

    /// Functional indexed update using the same mixed indexing as `index_with`.
    /// Values broadcast to the selected shape. Duplicate overwrites are rejected;
    /// accumulation sums duplicates. The input and all storage aliases stay intact.
    pub fn index_put_with(
        &self,
        indices: &[TensorIndex],
        values: &Tensor,
        accumulate: bool,
    ) -> Result<Self> {
        if values.dtype() != self.dtype() {
            return Err(Error::InvalidArgument(
                "indexed value dtype mismatch".into(),
            ));
        }
        let logical = Self::from_i64((0..self.numel()).map(|i| i as i64).collect(), self.shape())?;
        let selected = logical.index_with(indices)?;
        let source = values.expand(&selected.shape())?;
        self.flatten()?
            .index_put(&[selected.flatten()?], &source.flatten()?, accumulate)?
            .reshape(&self.shape())
    }

    /// Row-major nonzero coordinates, including I64 values without a float cast.
    /// A scalar returns shape `[1, 0]` or `[0, 0]`.
    pub fn nonzero(&self) -> Result<Self> {
        let matches = self.nonzero_positions()?;
        elements(&[matches.len(), self.ndim()])?;
        let s = self.shape();
        let st = strides(&s);
        let data = matches
            .iter()
            .flat_map(|&i| {
                let (s, st) = (&s, &st);
                (0..s.len()).map(move |a| (i / st[a] % s[a]) as i64)
            })
            .collect();
        Self::from_i64(data, vec![matches.len(), self.ndim()])
    }

    /// One I64 vector per input axis; scalars follow PyTorch's one-axis convention.
    pub fn nonzero_tuple(&self) -> Result<Vec<Self>> {
        if self.ndim() == 0 {
            return self.reshape(&[1])?.nonzero_tuple();
        }
        let matches = self.nonzero_positions()?;
        let s = self.shape();
        let st = strides(&s);
        (0..s.len())
            .map(|a| {
                Self::from_i64(
                    matches.iter().map(|&i| (i / st[a] % s[a]) as i64).collect(),
                    vec![matches.len()],
                )
            })
            .collect()
    }

    fn nonzero_positions(&self) -> Result<Vec<usize>> {
        Ok(if self.dtype() == DType::I64 {
            self.data_i64()?
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v != 0).then_some(i))
                .collect()
        } else {
            self.data()
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v != 0.).then_some(i))
                .collect()
        })
    }

    /// Replace true mask positions, in row-major order, from a flattened source.
    /// Input/mask broadcast; unused source suffixes receive zero gradient.
    pub fn masked_scatter(&self, mask: &Tensor, source: &Tensor) -> Result<Self> {
        if mask.dtype() != DType::Bool || source.dtype() != self.dtype() {
            return Err(Error::InvalidArgument(
                "masked_scatter needs a Bool mask and matching source dtype".into(),
            ));
        }
        let shape = broadcast_shape(&self.shape(), &mask.shape())?;
        let expanded_mask = mask.expand(&shape)?.flatten()?;
        let positions = expanded_mask.nonzero_tuple()?.remove(0);
        let count = positions.numel();
        if count > source.numel() {
            return Err(Error::InvalidShape(
                "masked_scatter source is too short".into(),
            ));
        }
        self.expand(&shape)?
            .flatten()?
            .index_put(&[positions], &source.flatten()?.narrow(0, 0, count)?, false)?
            .reshape(&shape)
    }

    /// Gather from the flattened input; output has the integer index shape.
    pub fn take(&self, indices: &Tensor) -> Result<Self> {
        self.flatten()?.index(std::slice::from_ref(indices))
    }

    /// Gather with broadcasting along all dimensions except the selected axis.
    /// With `dim=None`, both input and index are flattened before gathering.
    pub fn take_along_dim(&self, indices: &Tensor, dim: Option<isize>) -> Result<Self> {
        let Some(dim) = dim else {
            return self.flatten()?.gather(0, &indices.flatten()?);
        };
        let rank = self.ndim();
        let axis = if dim < 0 { rank as isize + dim } else { dim };
        if axis < 0 || axis as usize >= rank || indices.ndim() != rank {
            return Err(Error::InvalidShape(
                "take_along_dim rank/axis mismatch".into(),
            ));
        }
        let axis = axis as usize;
        let mut is = self.shape();
        let mut ix = indices.shape();
        is[axis] = 1;
        ix[axis] = 1;
        let common = broadcast_shape(&is, &ix)?;
        is = common.clone();
        ix = common;
        is[axis] = self.shape()[axis];
        ix[axis] = indices.shape()[axis];
        self.expand(&is)?
            .gather(axis as isize, &indices.expand(&ix)?)
    }
}
