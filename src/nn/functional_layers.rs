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
    let unbatched = input.ndim() == dimensions + 1;
    let input = if unbatched {
        input.unsqueeze(0)?
    } else {
        input.clone()
    };
    if input.ndim() != dimensions + 2 || input.shape()[2..].contains(&0) {
        return Err(Error::InvalidShape(
            "functional convolution requires [N,C,spatial...] or [C,spatial...] with nonempty spatial axes"
                .into(),
        ));
    }
    let output = conv.forward(&input)?;
    if unbatched {
        output.squeeze(Some(0))
    } else {
        Ok(output)
    }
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

fn trailing_axes(input: &Tensor, shape: &[usize]) -> Result<Vec<usize>> {
    if shape.is_empty()
        || shape.contains(&0)
        || shape.len() > input.ndim()
        || input.shape()[input.ndim() - shape.len()..] != *shape
    {
        return Err(Error::InvalidShape(
            "normalized shape must be nonempty, positive and match the input trailing axes".into(),
        ));
    }
    checked_elements(shape)?;
    Ok((input.ndim() - shape.len()..input.ndim()).collect())
}
fn mean_axes(input: &Tensor, axes: &[usize]) -> Result<Tensor> {
    axes.iter()
        .try_fold(input.clone(), |value, &axis| value.mean_axis(axis, true))
}
fn centered_norm(input: &Tensor, axes: &[usize], eps: f64) -> Result<Tensor> {
    let centered = input.sub(&mean_axes(input, axes)?)?;
    centered.div(
        &mean_axes(&centered.square()?, axes)?
            .add_scalar(eps)?
            .sqrt()?,
    )
}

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
    let axes = trailing_axes(input, normalized_shape)?;
    let work = norm_state(input, normalized_shape, &[weight, bias], eps)?;
    let mut output = centered_norm(&input.to_dtype(work)?, &axes, eps)?;
    if let Some(weight) = weight {
        output = output.mul(&weight.to_dtype(work)?)?;
    }
    if let Some(bias) = bias {
        output = output.add(&bias.to_dtype(work)?)?;
    }
    output.to_dtype(input.dtype())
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
    let mut output = centered_norm(&grouped, &[2], eps)?.reshape(&shape)?;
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

/// RMS normalization. `None` selects machine epsilon of the input dtype,
/// including the input half dtype when F32 intermediates are used.
pub fn rms_norm(
    input: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    eps: Option<f64>,
) -> Result<Tensor> {
    let axes = trailing_axes(input, normalized_shape)?;
    let eps = eps.unwrap_or(input.dtype().epsilon().unwrap_or(f64::NAN));
    let work = norm_state(input, normalized_shape, &[weight], eps)?;
    let input_work = input.to_dtype(work)?;
    let mut output = input_work.div(
        &mean_axes(&input_work.square()?, &axes)?
            .add_scalar(eps)?
            .sqrt()?,
    )?;
    if let Some(weight) = weight {
        output = output.mul(&weight.to_dtype(work)?)?;
    }
    output.to_dtype(input.dtype())
}

/// Functional embedding intentionally has no max_norm mutation or sparse-grad
/// mode. A negative padding_idx names a row from the end of the vocabulary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmbeddingOptions {
    pub padding_idx: Option<isize>,
    pub scale_grad_by_freq: bool,
}

/// Lookup arbitrary-shaped I64 indices without mutating the caller's table.
/// Padding rows are returned as stored but receive zero gradient. Frequency
/// scaling affects the gradient only, following PyTorch's embedding convention.
/// Its higher-order rule follows native `embedding_dense_backward`: the VJP
/// is frequency scaled, but its derivative with respect to its incoming seed
/// is an unscaled gather. This is a custom-gradient convention, not the
/// mathematical derivative of the forward lookup when frequency scaling is on.
pub fn embedding(input: &Tensor, weight: &Tensor, options: EmbeddingOptions) -> Result<Tensor> {
    let shape = weight.shape();
    if input.dtype() != DType::I64
        || !weight.dtype().is_floating()
        || shape.len() != 2
        || shape.contains(&0)
    {
        return Err(Error::InvalidArgument(
            "embedding requires I64 indices and a positive [vocabulary,features] floating table"
                .into(),
        ));
    }
    let [rows, features] = [shape[0], shape[1]];
    let padding = options
        .padding_idx
        .map(|index| {
            let index = if index < 0 {
                rows as i128 + index as i128
            } else {
                index as i128
            };
            if index < 0 || index >= rows as i128 {
                Err(Error::InvalidArgument(
                    "padding_idx outside vocabulary".into(),
                ))
            } else {
                Ok(index as usize)
            }
        })
        .transpose()?;
    let indices = input
        .data_i64()?
        .into_iter()
        .map(|index| {
            if index < 0 || index as u128 >= rows as u128 {
                Err(Error::InvalidArgument(
                    "embedding index outside vocabulary".into(),
                ))
            } else {
                Ok(index as usize)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut output_shape = input.shape();
    output_shape.push(features);
    checked_elements(&output_shape)?;
    if padding.is_none() && !options.scale_grad_by_freq {
        return weight.index_select(0, &indices)?.reshape(&output_shape);
    }
    let mut counts = std::collections::HashMap::new();
    for &index in &indices {
        *counts.entry(index).or_insert(0usize) += 1;
    }
    let mut edges = Vec::with_capacity(indices.len() * features);
    for &index in &indices {
        let coefficient = if Some(index) == padding {
            0.0
        } else if options.scale_grad_by_freq {
            1.0 / counts[&index] as f64
        } else {
            1.0
        };
        for feature in 0..features {
            edges.push(if coefficient == 0.0 {
                Vec::new()
            } else {
                vec![(index * features + feature, coefficient)]
            });
        }
    }
    let values = weight.index_select(0, &indices)?.data();
    let edges = std::rc::Rc::new(edges);
    let numeric_edges = edges.clone();
    let numeric_shape = shape.clone();
    let dtype = weight.dtype();
    let adjoint = move |g: &Tensor, edges: &super::higher::Edges| -> Result<Tensor> {
        // A zero padding coefficient must not turn a nonfinite upstream seed
        // into NaN in the suppressed row, so omit those edges entirely.
        let work = if matches!(dtype, DType::F16 | DType::BF16) {
            DType::F64
        } else {
            dtype
        };
        let g = g.to_dtype(work)?;
        let scaled = super::higher::linear_adjoint(&g, edges, &numeric_shape)?;
        let output = if options.scale_grad_by_freq {
            // Native embedding_dense_double_backward has no frequency
            // argument. Preserve that VJP convention without subtracting
            // potentially nonfinite scaled/unscaled values in a STE formula.
            let unscaled_edges = edges
                .iter()
                .map(|row| row.iter().map(|&(i, _)| (i, 1.0)).collect())
                .collect();
            let unscaled = super::higher::linear_adjoint(&g, &unscaled_edges, &numeric_shape)?;
            Tensor::operation_with_dtype(
                scaled.data(),
                scaled.shape(),
                work,
                vec![unscaled],
                |g| Ok(vec![g.to_vec()]),
            )?
            .with_graph_backward(|g| Ok(vec![g.clone()]))
        } else {
            scaled
        };
        output.to_dtype(dtype)
    };
    let numeric_adjoint = adjoint.clone();
    let graph_shape = output_shape.clone();
    Tensor::operation_with_dtype(
        values,
        output_shape,
        dtype,
        vec![weight.clone()],
        move |g| {
            crate::no_grad(|| {
                Ok(vec![
                    numeric_adjoint(
                        &Tensor::new_with_dtype(g.to_vec(), graph_shape.clone(), dtype)?,
                        &numeric_edges,
                    )?
                    .data(),
                ])
            })
        },
    )
    .map(|output| output.with_graph_backward(move |g| Ok(vec![adjoint(g, &edges)?])))
}
