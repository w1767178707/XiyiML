//! Import the tensor-only FX subset exported by tools/snn_bridge.py.
//! No Python interpreter or executable object is used when loading a model.
use super::{Calibration, ConversionGraph, Converted, Node, invalid};
use crate::{
    DType, Result, Tensor,
    nn::{self, Module, Sequential},
};
use std::path::Path;
use xiyiml_cpu_ann::safetensors::{self, SafeTensors};

#[derive(Debug)]
enum Stage {
    Apply(usize, Sequential),
    Add(usize, usize),
    Concat(usize, Vec<usize>),
    Function(FxOp, Vec<usize>),
}

#[derive(Debug, Clone, Copy)]
pub(super) enum FxOp {
    Sub,
    Mul,
    Scale(f64),
    Shift(f64),
    Resize {
        mode: usize,
        size: Option<[usize; 2]>,
        relative: bool,
    },
    Select {
        query: usize,
        axis: usize,
        comparison: usize,
        value: f64,
    },
}

impl FxOp {
    // All imported branches are pure tensor operations. Keep both branches
    // available to calibration and evaluate the predicate on each new input.
    pub(super) fn forward<'a>(&self, get: impl Fn(usize) -> &'a Tensor) -> Result<Tensor> {
        let x = get(0);
        match *self {
            Self::Sub => x.sub(get(1)),
            Self::Mul => x.mul(get(1)),
            Self::Scale(a) => x.scale(a),
            Self::Shift(a) => x.add_scalar(a),
            Self::Resize {
                mode,
                size,
                relative,
            } => {
                if x.ndim() != 4 {
                    return Err(invalid("external 2D resize requires NCHW"));
                }
                let dims = match size {
                    None => {
                        let shape = get(1).shape();
                        if shape.len() != 4 {
                            return Err(invalid("resize reference must be NCHW"));
                        }
                        [shape[2], shape[3]]
                    }
                    Some([h, w]) if relative => {
                        let shape = x.shape();
                        let mul = |n: usize, k| {
                            n.checked_mul(k)
                                .ok_or_else(|| invalid("resize size overflow"))
                        };
                        [mul(shape[2], h)?, mul(shape[3], w)?]
                    }
                    Some(dims) => dims,
                };
                let method = if mode == 0 {
                    nn::InterpolationMode::Nearest
                } else {
                    nn::InterpolationMode::Bilinear
                };
                nn::interpolate(x, &dims, method, mode == 2)
            }
            Self::Select {
                query,
                axis,
                comparison,
                value,
            } => {
                let (yes, no) = (get(1), get(2));
                if yes.shape() != no.shape() || yes.dtype() != no.dtype() {
                    return Err(invalid(
                        "conditional branches must have identical shape and dtype",
                    ));
                }
                let observed = match query {
                    0 => x.mean()?.item()?,
                    1 => x.sum()?.item()?,
                    _ => {
                        let n = axis / 2;
                        let d = if axis.is_multiple_of(2) {
                            n
                        } else {
                            x.ndim()
                                .checked_sub(n)
                                .ok_or_else(|| invalid("invalid predicate axis"))?
                        };
                        *x.shape()
                            .get(d)
                            .ok_or_else(|| invalid("invalid predicate axis"))?
                            as f64
                    }
                };
                let threshold = if query < 2 && x.dtype() == DType::F32 {
                    value as f32 as f64
                } else {
                    value
                };
                let take = match comparison {
                    0 => observed > threshold,
                    1 => observed >= threshold,
                    2 => observed < threshold,
                    3 => observed <= threshold,
                    4 => observed == threshold,
                    _ => observed != threshold,
                };
                Ok(if take { yes } else { no }.clone())
            }
        }
    }
}

// Scalar attributes occupy two unsigned words to retain F64 bits without
// losing the integer-only grammar of the existing graph format.
fn number(lo: usize, hi: usize) -> Result<f64> {
    if lo > u32::MAX as usize || hi > u32::MAX as usize {
        return Err(invalid("invalid scalar words"));
    }
    let n = f64::from_bits((lo as u64) | ((hi as u64) << 32));
    if !n.is_finite() {
        return Err(invalid("nonfinite scalar attribute"));
    }
    Ok(n)
}

fn convolution<const D: usize>(
    weight: Tensor,
    bias: Option<Tensor>,
    args: &[usize],
) -> Result<nn::ConfiguredConv<D>> {
    let [mode, same, groups, dims @ ..] = args else {
        return Err(invalid("incomplete convolution options"));
    };
    if dims.len() != 3 * D || *same > 1 || (*same == 1 && dims[D..2 * D].iter().any(|&x| x != 0)) {
        return Err(invalid("invalid convolution options"));
    }
    let padding_mode = match mode {
        0 => nn::ConvPaddingMode::Zeros,
        1 => nn::ConvPaddingMode::Reflect,
        2 => nn::ConvPaddingMode::Replicate,
        3 => nn::ConvPaddingMode::Circular,
        _ => return Err(invalid("invalid convolution padding mode")),
    };
    let array = |offset| std::array::from_fn(|i| dims[offset + i]);
    nn::ConfiguredConv::from_parameters(
        weight,
        bias,
        nn::ConfiguredConvOptions {
            stride: array(0),
            dilation: array(2 * D),
            groups: *groups,
            padding_mode,
            padding: if *same == 1 {
                nn::ConvPadding::Same
            } else {
                nn::ConvPadding::Symmetric(array(D))
            },
        },
    )
}

/// Snapshot of a single-input evaluation graph. Node zero is the input.
/// The final record is the output. Edges may only refer to earlier values.
#[derive(Debug)]
pub struct ExternalAnn(Vec<Stage>);
const KEY: &str = "xiyiml.ann.v1";

impl ExternalAnn {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_weights(safetensors::load(path)?)
    }
    pub fn from_weights(mut file: SafeTensors) -> Result<Self> {
        let spec = file
            .metadata
            .remove(KEY)
            .ok_or_else(|| invalid("missing xiyiml.ann.v1 graph metadata"))?;
        if let Some(first) = file.tensors.values().next() {
            let dtype = first.dtype();
            if !matches!(dtype, DType::F32 | DType::F64)
                || file.tensors.values().any(|t| {
                    t.dtype() != dtype
                        || !t
                            .cpu_read(
                                |x| x.iter().all(|v| v.is_finite()),
                                |x| x.iter().all(|v| v.is_finite()),
                            )
                            .unwrap_or(false)
                })
            {
                return Err(invalid(
                    "external ANN tensors must be finite and uniformly F32 or F64",
                ));
            }
        }
        let mut stages = Vec::new();
        for (idx, line) in spec.lines().enumerate() {
            let id = idx + 1;
            let fail = || crate::Error::Format(format!("invalid external ANN node {id}"));
            let mut fields = line.split_ascii_whitespace();
            let kind = fields.next().ok_or_else(fail)?;
            let args = fields
                .map(|s| s.parse::<usize>().map_err(|_| fail()))
                .collect::<Result<Vec<_>>>()?;
            let (&input, opts) = args.split_first().ok_or_else(fail)?;
            if input >= id {
                return Err(fail());
            }
            let function = match (kind, opts) {
                ("sub" | "mul", [rhs]) if *rhs < id => Some((
                    if kind == "sub" { FxOp::Sub } else { FxOp::Mul },
                    vec![input, *rhs],
                )),
                ("mul_scalar" | "add_scalar" | "sub_scalar", [lo, hi]) => {
                    let n = number(*lo, *hi)?;
                    let op = match kind {
                        "mul_scalar" => FxOp::Scale(n),
                        "sub_scalar" => FxOp::Shift(-n),
                        _ => FxOp::Shift(n),
                    };
                    Some((op, vec![input]))
                }
                ("resize_like", [other, mode]) if *other < id && *mode <= 2 => Some((
                    FxOp::Resize {
                        mode: *mode,
                        size: None,
                        relative: false,
                    },
                    vec![input, *other],
                )),
                ("resize" | "resize_by", [mode, h, w]) if *mode <= 2 && *h > 0 && *w > 0 => Some((
                    FxOp::Resize {
                        mode: *mode,
                        size: Some([*h, *w]),
                        relative: kind == "resize_by",
                    },
                    vec![input],
                )),
                ("cond", [yes, no, query, axis, comparison, lo, hi])
                    if *yes < id
                        && *no < id
                        && *query <= 2
                        && *comparison <= 5
                        && *axis <= 127
                        && *axis != 1
                        && (*query == 2 || *axis == 0) =>
                {
                    let value = number(*lo, *hi)?;
                    if *query == 2 && value.fract() != 0. {
                        return Err(fail());
                    }
                    Some((
                        FxOp::Select {
                            query: *query,
                            axis: *axis,
                            comparison: *comparison,
                            value,
                        },
                        vec![input, *yes, *no],
                    ))
                }
                _ => None,
            };
            if let Some((op, sources)) = function {
                stages.push(Stage::Function(op, sources));
                continue;
            }
            match (kind, opts) {
                ("add", [rhs]) if *rhs < id => {
                    stages.push(Stage::Add(input, *rhs));
                    continue;
                }
                ("cat", [axis, rest @ ..])
                    if !rest.is_empty()
                        && rest.iter().all(|&v| v < id)
                        && *axis > 0
                        && *axis < isize::MAX as usize =>
                {
                    stages.push(Stage::Concat(
                        *axis,
                        std::iter::once(input).chain(rest.iter().copied()).collect(),
                    ));
                    continue;
                }
                _ => (),
            }
            let mut seq = Sequential::new();
            match (kind, opts) {
                ("relu", []) => {
                    seq.push(nn::Relu);
                }
                ("relu6", []) => {
                    seq.push(nn::Relu6);
                }
                ("flatten", [dim]) if *dim > 0 => {
                    seq.push(nn::Flatten::new(*dim));
                }
                ("adaptive_avg", [h, w]) => {
                    seq.push(nn::AdaptiveAvgPool2d::new([*h, *w])?);
                }
                ("maxpool", [h, w, y, x, a, b]) => {
                    seq.push(nn::MaxPool2d::new([*h, *w], [*y, *x], [*a, *b])?);
                }
                ("avgpool", [h, w, y, x, a, b, include]) if *include <= 1 => {
                    seq.push(
                        nn::AvgPool2d::new([*h, *w], [*y, *x], [*a, *b])?
                            .count_include_pad(*include == 1),
                    );
                }
                ("adaptive", [maximum, dims @ ..]) if *maximum <= 1 => {
                    seq.push(nn::AdaptivePoolNd::new(dims.to_vec(), *maximum == 1)?);
                }
                ("shuffle", [groups]) => {
                    seq.push(nn::ChannelShuffle::new(*groups)?);
                }
                ("pixel_shuffle", [k]) => {
                    seq.push(nn::PixelShuffle::new(*k)?);
                }
                ("pixel_unshuffle", [k]) => {
                    seq.push(nn::PixelUnshuffle::new(*k)?);
                }
                ("unflatten", [dim, dims @ ..])
                    if *dim > 0
                        && *dim <= isize::MAX as usize
                        && dims.iter().all(|&n| n > 0 && n <= isize::MAX as usize) =>
                {
                    seq.push(nn::Unflatten::new(
                        *dim as isize,
                        dims.iter().map(|&n| n as isize).collect(),
                    )?);
                }
                ("batch_norm", [rank, lo, hi]) => {
                    let eps = number(*lo, *hi)?;
                    let mut take = |name: &str| file.tensors.remove(&format!("{id}.{name}"));
                    let mean = take("mean").ok_or_else(fail)?;
                    let var = take("var").ok_or_else(fail)?;
                    let w = take("weight");
                    let b = take("bias");
                    if mean.ndim() != 1
                        || mean.numel() == 0
                        || var.shape() != mean.shape()
                        || w.is_some() != b.is_some()
                        || w.iter().chain(&b).any(|v| v.shape() != mean.shape())
                        || var.data().iter().any(|&v| v < 0.)
                    {
                        return Err(fail());
                    }
                    macro_rules! norm {
                        ($layer:ty) => {{
                            let layer = <$layer>::new(mean.numel(), eps, 0.1)?.affine(w.is_some());
                            layer.to_dtype(mean.dtype())?;
                            layer.running_mean.assign_tensor(&mean)?;
                            layer.running_var.assign_tensor(&var)?;
                            if let (Some(weight), Some(bias)) = (&w, &b) {
                                layer.weight.assign_tensor(weight)?;
                                layer.bias.assign_tensor(bias)?;
                            }
                            seq.push(layer);
                        }};
                    }
                    match rank {
                        1 => norm!(nn::BatchNorm1d),
                        2 => norm!(nn::BatchNorm2d),
                        3 => norm!(nn::BatchNorm3d),
                        _ => return Err(fail()),
                    }
                }
                ("linear" | "conv" | "conv_nd", _) => {
                    let weight = file
                        .tensors
                        .remove(&format!("{id}.weight"))
                        .ok_or_else(fail)?;
                    let bias = file.tensors.remove(&format!("{id}.bias"));
                    match (kind, opts) {
                        ("linear", []) => {
                            seq.push(nn::Linear::from_weights(weight, bias)?);
                        }
                        ("conv_nd", [rank, args @ ..]) => {
                            match rank {
                                1 => seq.push(convolution::<1>(weight, bias, args)?),
                                2 => seq.push(convolution::<2>(weight, bias, args)?),
                                3 => seq.push(convolution::<3>(weight, bias, args)?),
                                _ => return Err(fail()),
                            };
                        }
                        ("conv", [sy, sx, py, px, dy, dx, groups]) => {
                            let options = nn::ConfiguredConvOptions {
                                stride: [*sy, *sx],
                                padding: nn::ConvPadding::Symmetric([*py, *px]),
                                dilation: [*dy, *dx],
                                groups: *groups,
                                ..Default::default()
                            };
                            seq.push(nn::ConfiguredConv2d::from_parameters(
                                weight, bias, options,
                            )?);
                        }
                        _ => return Err(fail()),
                    }
                }
                _ => return Err(fail()),
            }
            seq.eval();
            stages.push(Stage::Apply(input, seq));
        }
        if stages.is_empty() || !file.tensors.is_empty() {
            return Err(invalid("empty graph or unused external ANN tensors"));
        }
        Ok(Self(stages))
    }

    /// Access the native graph for incremental calibration and temporal conversion.
    pub fn graph(&self) -> Result<(ConversionGraph<'_>, Node)> {
        let mut g = ConversionGraph::new();
        let mut values = vec![g.input()];
        for stage in &self.0 {
            let result = match stage {
                Stage::Apply(i, layer) => {
                    g.apply(format!("fx{}", values.len()), values[*i], layer)?
                }
                Stage::Function(op, sources) => {
                    g.external(*op, &sources.iter().map(|&i| values[i]).collect::<Vec<_>>())?
                }
                Stage::Add(i, j) => g.add(values[*i], values[*j])?,
                Stage::Concat(axis, indices) => g.concat(
                    &indices.iter().map(|&i| values[i]).collect::<Vec<_>>(),
                    *axis,
                )?,
            };
            values.push(result);
        }
        Ok((g, values[self.0.len()]))
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (g, out) = self.graph()?;
        g.forward(out, x)
    }
    pub fn convert(&self, samples: &Tensor, calibration: Calibration) -> Result<Converted<'_>> {
        let (g, out) = self.graph()?;
        g.convert(out, samples, calibration)
    }
}
