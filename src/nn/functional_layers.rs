//! Stateless neural operators over caller-owned parameters. Convolution reuses
//! the module kernel without initializing, replacing or mutating any parameter.
use super::{ConvNd, ConvNdConfig, Module, checked_elements};
use crate::{DType, Error, Result, Tensor};

pub use crate::func::linear;

/// Spatial options for explicit-parameter convolutions. Padding is symmetric
/// zero padding; string padding modes and nonzero padding modes are not used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvOptions<const D: usize> {
    pub stride: [usize; D],
    pub padding: [usize; D],
    pub dilation: [usize; D],
    pub groups: usize,
}
impl<const D: usize> Default for ConvOptions<D> {
    fn default() -> Self {
        Self {
            stride: [1; D],
            padding: [0; D],
            dilation: [1; D],
            groups: 1,
        }
    }
}

/// Explicit-parameter transposed convolution spatial options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvTransposeOptions<const D: usize> {
    pub stride: [usize; D],
    pub padding: [usize; D],
    pub output_padding: [usize; D],
    pub dilation: [usize; D],
    pub groups: usize,
}
impl<const D: usize> Default for ConvTransposeOptions<D> {
    fn default() -> Self {
        Self {
            stride: [1; D],
            padding: [0; D],
            output_padding: [0; D],
            dilation: [1; D],
            groups: 1,
        }
    }
}

fn convolution(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvTransposeOptions<3>,
    dimensions: usize,
    transposed: bool,
) -> Result<Tensor> {
    let shape = weight.shape();
    if shape.len() != dimensions + 2 || shape.contains(&0) {
        return Err(Error::InvalidShape(
            "functional convolution weight must have positive [channels,channels,spatial...] shape"
                .into(),
        ));
    }
    let channels = if transposed {
        (
            shape[0],
            shape[1]
                .checked_mul(options.groups)
                .ok_or_else(|| Error::InvalidShape("convolution channel size overflows".into()))?,
        )
    } else {
        (
            shape[1]
                .checked_mul(options.groups)
                .ok_or_else(|| Error::InvalidShape("convolution channel size overflows".into()))?,
            shape[0],
        )
    };
    let mut config = ConvNdConfig::new(channels.0, channels.1, shape[2..].to_vec());
    config.stride = options.stride[..dimensions].to_vec();
    config.padding = options.padding[..dimensions].to_vec();
    config.dilation = options.dilation[..dimensions].to_vec();
    config.output_padding = options.output_padding[..dimensions].to_vec();
    config.groups = options.groups;
    config.transposed = transposed;
    config.bias = bias.is_some();
    let conv = ConvNd::from_tensors(config, weight.clone(), bias.cloned())?;
    let shape = input.shape();
    if !(dimensions + 1..=dimensions + 2).contains(&shape.len())
        || shape[shape.len() - dimensions..].contains(&0)
    {
        return Err(Error::InvalidShape(
            "functional convolution requires [N,C,spatial...] or [C,spatial...] with nonempty spatial axes"
                .into(),
        ));
    }
    conv.forward(input)
}

macro_rules! convolutions {
    ($ordinary:ident, $transpose:ident, $dim:literal) => {
        /// Convolution with explicit differentiable weights and optional bias.
        /// Accepts both batched and unbatched inputs; parameters are not mutated.
        pub fn $ordinary(
            input: &Tensor,
            weight: &Tensor,
            bias: Option<&Tensor>,
            options: ConvOptions<$dim>,
        ) -> Result<Tensor> {
            let mut expanded = ConvTransposeOptions::<3>::default();
            expanded.stride[..$dim].copy_from_slice(&options.stride);
            expanded.padding[..$dim].copy_from_slice(&options.padding);
            expanded.dilation[..$dim].copy_from_slice(&options.dilation);
            expanded.groups = options.groups;
            convolution(input, weight, bias, expanded, $dim, false)
        }
        /// Transposed convolution with explicit differentiable parameters.
        /// `output_padding` resolves output shape and does not add output zeros.
        pub fn $transpose(
            input: &Tensor,
            weight: &Tensor,
            bias: Option<&Tensor>,
            options: ConvTransposeOptions<$dim>,
        ) -> Result<Tensor> {
            let mut expanded = ConvTransposeOptions::<3>::default();
            expanded.stride[..$dim].copy_from_slice(&options.stride);
            expanded.padding[..$dim].copy_from_slice(&options.padding);
            expanded.output_padding[..$dim].copy_from_slice(&options.output_padding);
            expanded.dilation[..$dim].copy_from_slice(&options.dilation);
            expanded.groups = options.groups;
            convolution(input, weight, bias, expanded, $dim, true)
        }
    };
}
convolutions!(conv1d, conv_transpose1d, 1);
convolutions!(conv2d, conv_transpose2d, 2);
convolutions!(conv3d, conv_transpose3d, 3);

fn norm_state(
    input: &Tensor,
    shape: &[usize],
    parameters: &[Option<&Tensor>],
    eps: f64,
) -> Result<DType> {
    if !input.dtype().is_floating() || !eps.is_finite() || eps < 0.0 {
        return Err(Error::InvalidArgument(
            "functional normalization requires floating input and finite nonnegative epsilon"
                .into(),
        ));
    }
    let work = if matches!(input.dtype(), DType::F16 | DType::BF16) {
        DType::F32
    } else {
        input.dtype()
    };
    for parameter in parameters.iter().flatten() {
        if parameter.shape() != shape
            || (parameter.dtype() != input.dtype() && parameter.dtype() != work)
        {
            return Err(Error::InvalidArgument(
                "functional normalization parameters must have the specified shape and input dtype (or F32 for half input)"
                    .into(),
            ));
        }
    }
    Ok(work)
}

#[path = "norm_rows.rs"]
mod norm_rows;

/// Population-variance normalization over positive trailing dimensions.
/// Affine parameters may be non-leaves and remain part of the derivative graph.
/// Half inputs accumulate in F32 and return the input dtype.
pub fn layer_norm(
    input: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    norm_rows::apply(input, normalized_shape, weight, bias, Some(eps), true)
}

/// Group normalization over `[N,C,spatial...]`, with independent affine options.
/// Spatial dimensions must be nonempty; the native per-group sample-size check
/// is retained. No running statistics are read or modified.
pub fn group_norm(
    input: &Tensor,
    num_groups: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    let shape = input.shape();
    if shape.len() < 2
        || num_groups == 0
        || shape[1] == 0
        || !shape[1].is_multiple_of(num_groups)
        || shape[2..].contains(&0)
    {
        return Err(Error::InvalidShape(
            "group norm requires [N,C,spatial...], positive groups dividing C and nonempty spatial axes"
                .into(),
        ));
    }
    let group_size = checked_elements(&shape[1..])? / num_groups;
    if shape[0].checked_mul(group_size).is_none_or(|n| n == 1) {
        return Err(Error::InvalidShape(
            "group norm requires more than one value per channel across batch and spatial axes"
                .into(),
        ));
    }
    let work = norm_state(input, &[shape[1]], &[weight, bias], eps)?;
    let grouped = input
        .to_dtype(work)?
        .reshape(&[shape[0], num_groups, group_size])?;
    let mut output =
        norm_rows::apply(&grouped, &[group_size], None, None, Some(eps), true)?.reshape(&shape)?;
    let mut channel_shape = vec![1; shape.len()];
    channel_shape[1] = shape[1];
    if let Some(weight) = weight {
        output = output.mul(&weight.to_dtype(work)?.reshape(&channel_shape)?)?;
    }
    if let Some(bias) = bias {
        output = output.add(&bias.to_dtype(work)?.reshape(&channel_shape)?)?;
    }
    output.to_dtype(input.dtype())
}

/// RMS normalization. `None` uses the computation dtype’s epsilon, i.e.
/// F32 for half and single-precision inputs, F64 for double precision.
pub fn rms_norm(
    input: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    eps: Option<f64>,
) -> Result<Tensor> {
    norm_rows::apply(input, normalized_shape, weight, None, eps, false)
}

/// Padding suppresses gradients while retaining the stored values. A negative
/// padding_idx names a row from the end of the vocabulary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmbeddingOptions {
    pub padding_idx: Option<isize>,
    pub scale_grad_by_freq: bool,
}

pub(super) fn embedding_padding(index: isize, rows: usize) -> Result<usize> {
    let row = if index < 0 {
        rows as i128 + index as i128
    } else {
        index as i128
    };
    if !(0..rows as i128).contains(&row) {
        return Err(Error::InvalidArgument(
            "padding_idx outside vocabulary".into(),
        ));
    }
    Ok(row as usize)
}

pub(super) fn embedding_indices(input: &Tensor, rows: usize) -> Result<Vec<usize>> {
    if input.dtype() != DType::I64 || input.requires_grad() {
        return Err(Error::InvalidArgument(
            "embedding indices must be I64".into(),
        ));
    }
    input
        .data_i64()?
        .into_iter()
        .map(|i| {
            usize::try_from(i)
                .ok()
                .filter(|&row| row < rows)
                .ok_or_else(|| Error::InvalidArgument("embedding index outside vocabulary".into()))
        })
        .collect()
}

pub(super) fn validate_embedding_norm(limit: f64, p: f64) -> Result<()> {
    if limit.is_nan() || limit == f64::NEG_INFINITY || p.is_nan() {
        return Err(Error::InvalidArgument(
            "invalid embedding max_norm or norm_type".into(),
        ));
    }
    Ok(())
}

fn row_norm(row: &[f64], p: f64) -> f64 {
    if p == 0. {
        return row.iter().filter(|&&x| x != 0.).count() as f64;
    }
    if row.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    // Normalize by the largest magnitude for positive p and the smallest
    // for negative p, keeping all the powered terms within [0, 1].
    let scale = if p < 0. {
        row.iter().fold(f64::INFINITY, |a, x| a.min(x.abs()))
    } else {
        row.iter().fold(0.0_f64, |a, x| a.max(x.abs()))
    };
    if p.is_infinite() || scale == 0. || !scale.is_finite() {
        return scale;
    }
    scale
        * row
            .iter()
            .map(|x| (x.abs() / scale).powf(p))
            .sum::<f64>()
            .powf(1. / p)
}

/// Clip each referenced row once, including a selected padding row. Detached
/// views share storage and version counters with the caller's table.
pub(super) fn renorm_embedding(weight: &Tensor, ids: &[usize], limit: f64, p: f64) -> Result<()> {
    validate_embedding_norm(limit, p)?;
    if ids.is_empty() || weight.numel() == 0 || limit == f64::INFINITY {
        return Ok(());
    }
    let table = weight.detach();
    table.validate_assignment(table.numel())?;
    for index in ids
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
    {
        let row = table.narrow(0, index, 1)?;
        let mut values = row.data();
        let norm = row_norm(&values, p);
        if norm > limit {
            let scale = limit / (norm + 1e-7);
            for value in &mut values {
                *value *= scale;
            }
            row.assign(&values)?;
        }
    }
    Ok(())
}

/// Lookup arbitrary-shaped I64 indices without mutating the caller's table.
pub fn embedding(input: &Tensor, weight: &Tensor, options: EmbeddingOptions) -> Result<Tensor> {
    embedding_impl(input, weight, options, None)
}

/// Apply PyTorch's no-grad max_norm update to selected rows before lookup.
/// The table is updated in place. Use Tensor::copy first if its original values
/// are still needed by an earlier operation's backward pass.
pub fn embedding_with_max_norm(
    input: &Tensor,
    weight: &Tensor,
    options: EmbeddingOptions,
    max_norm: f64,
    norm_type: f64,
) -> Result<Tensor> {
    embedding_impl(input, weight, options, Some((max_norm, norm_type)))
}

pub(super) fn embedding_impl(
    input: &Tensor,
    weight: &Tensor,
    options: EmbeddingOptions,
    max_norm: Option<(f64, f64)>,
) -> Result<Tensor> {
    let shape = weight.shape();
    let &[rows, features] = shape.as_slice() else {
        return Err(Error::InvalidShape("embedding requires a matrix".into()));
    };
    let padding = options
        .padding_idx
        .map(|i| embedding_padding(i, rows))
        .transpose()?;
    let indices = embedding_indices(input, rows)?;
    let mut output_shape = input.shape();
    output_shape.push(features);
    crate::tensor::elements(&output_shape)?;
    embedding_lookup(
        &indices,
        weight,
        padding,
        options.scale_grad_by_freq,
        max_norm,
    )?
    .reshape(&output_shape)
}

/// Backward scales repeated rows by frequency, but PyTorch's
/// embedding_dense_double_backward uses an unscaled gather for the seed.
pub(super) fn embedding_lookup(
    indices: &[usize],
    weight: &Tensor,
    padding: Option<usize>,
    scale_grad_by_freq: bool,
    max_norm: Option<(f64, f64)>,
) -> Result<Tensor> {
    let shape = weight.shape();
    let &[rows, features] = shape.as_slice() else {
        return Err(Error::InvalidShape("embedding requires a matrix".into()));
    };
    if !weight.dtype().is_floating() || indices.iter().any(|&i| i >= rows) {
        return Err(Error::InvalidArgument(
            "invalid embedding weight dtype or token".into(),
        ));
    }
    let output_shape = vec![indices.len(), features];
    crate::tensor::elements(&output_shape)?;
    if let Some((limit, p)) = max_norm {
        renorm_embedding(weight, indices, limit, p)?;
    }
    if (padding.is_none() && !scale_grad_by_freq)
        || !weight.requires_grad()
        || !crate::is_grad_enabled()
    {
        return weight.gather_rows(indices);
    }
    let mut counts = std::collections::HashMap::new();
    if scale_grad_by_freq {
        for &index in indices {
            *counts.entry(index).or_insert(0usize) += 1;
        }
    }
    // Suppress the entire padding edge, including nonfinite incoming seeds.
    let active = std::rc::Rc::new(
        indices
            .iter()
            .enumerate()
            .filter(|&(_, &row)| Some(row) != padding)
            .map(|(position, &row)| {
                let factor = if scale_grad_by_freq {
                    1. / counts[&row] as f64
                } else {
                    1.
                };
                (position, row, factor)
            })
            .collect::<Vec<_>>(),
    );
    let numeric = active.clone();
    let dtype = weight.dtype();
    let size = weight.numel();
    let values = crate::no_grad(|| weight.gather_rows(indices))?.data();
    Tensor::operation_with_graph(
        values,
        output_shape,
        vec![weight.clone()],
        move |g| {
            let mut dw = vec![0.; size];
            for &(pos, row, factor) in numeric.iter() {
                let target = &mut dw[row * features..(row + 1) * features];
                for (dst, &src) in target
                    .iter_mut()
                    .zip(&g[pos * features..(pos + 1) * features])
                {
                    *dst += src * factor;
                }
            }
            Ok(vec![dw])
        },
        move |g| {
            let work = if matches!(dtype, DType::F16 | DType::BF16) {
                DType::F64
            } else {
                dtype
            };
            let positions = active.iter().map(|x| x.0).collect::<Vec<_>>();
            let rows = active.iter().map(|x| x.1).collect::<Vec<_>>();
            let selected = g.to_dtype(work)?.gather_rows(&positions)?;
            let base = Tensor::full(&shape, 0., work)?;
            let unscaled = base.index_add(0, &rows, &selected, 1.)?;
            let output = if scale_grad_by_freq && !rows.is_empty() && features != 0 {
                let factors = Tensor::new_with_dtype(
                    active.iter().map(|x| x.2).collect(),
                    [rows.len(), 1],
                    work,
                )?;
                let scaled =
                    crate::no_grad(|| base.index_add(0, &rows, &selected.mul(&factors)?, 1.))?;
                Tensor::operation_with_graph(
                    scaled.data(),
                    shape.clone(),
                    vec![unscaled],
                    |g| Ok(vec![g.to_vec()]),
                    |g| Ok(vec![g.clone()]),
                )?
            } else {
                unscaled
            };
            Ok(vec![output.to_dtype(dtype)?])
        },
    )
}
