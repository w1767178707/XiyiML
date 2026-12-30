//! Data-only inference graphs. One versioned program lives in SafeTensors metadata.
use super::{ForwardGraph, GraphFunction as F, GraphOp, Module};
use crate::{
    Error, Result, Tensor,
    nn::{self, Linear},
    safetensors::{self, SafeTensors},
};
use std::{collections::BTreeMap, path::Path, str::FromStr};

mod runtime;
pub use runtime::{SequenceArchive, SequenceBackend, SequenceBlock, SequenceChild, SequenceResult};

const KEY: &str = "xiyiml.graph";
const MAX_SLOTS: usize = 65_536;
const MAX_RANK: usize = 32;

fn invalid(reason: &str) -> Error {
    Error::Format(format!("graph exchange: {reason}"))
}

fn number<T: FromStr>(s: &str) -> Result<T> {
    s.parse().map_err(|_| invalid("invalid numeric field"))
}

fn flag(s: &str) -> Result<bool> {
    match s {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(invalid("expected 0 or 1")),
    }
}

fn slot(s: &str, limit: usize) -> Result<usize> {
    let index = number(s)?;
    if index >= limit {
        return Err(invalid("operand must refer to an earlier slot"));
    }
    Ok(index)
}

fn dim(s: &str) -> Result<usize> {
    slot(s, MAX_RANK)
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

fn dimensions<T: std::fmt::Display>(items: &[T]) -> String {
    items
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

fn resize_line(input: usize, layer: &nn::Upsample) -> Result<String> {
    use nn::InterpolationMode::*;
    let mode = match layer.mode {
        Nearest => "nearest",
        NearestExact => "nearest-exact",
        Linear => "linear",
        Bilinear => "bilinear",
        Trilinear => "trilinear",
        Bicubic => "bicubic",
        _ => return Err(invalid("unsupported interpolation mode")),
    };
    Ok(format!(
        "resize {input} {mode} {} {}",
        u8::from(layer.align_corners),
        dimensions(&layer.output_size)
    ))
}

fn resize(mode: &str, align: &str, dims: &[&str]) -> Result<nn::Upsample> {
    use nn::InterpolationMode::*;
    let align_corners = flag(align)?;
    let mode = match (mode, dims.len()) {
        ("nearest", 1..=3) if !align_corners => Nearest,
        ("nearest-exact", 1..=3) if !align_corners => NearestExact,
        ("linear", 1) => Linear,
        ("bilinear", 2) => Bilinear,
        ("trilinear", 3) => Trilinear,
        ("bicubic", 2) => Bicubic,
        _ => return Err(invalid("invalid interpolation mode, alignment or rank")),
    };
    let output_size = dims
        .iter()
        .map(|s| number::<usize>(s))
        .collect::<Result<Vec<_>>>()?;
    if output_size.contains(&0)
        || output_size
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .is_none_or(|n| n > 32 << 20)
    {
        return Err(invalid("invalid interpolation size"));
    }
    Ok(nn::Upsample {
        output_size,
        mode,
        align_corners,
    })
}

#[derive(Debug)]
enum Node {
    Layer(usize),
    MaxPool(nn::MaxPool2d),
    AvgPool(nn::AvgPool2d),
    Op(GraphOp<'static>),
}

/// Owned, inference-only ANN graph and weights. Execute with [Module::forward_multi],
/// borrow a [ForwardGraph] via [Self::graph], or call `gpu.accelerate(&model)`.
/// The file carries ordered input/output slots and no executable code.
#[derive(Debug)]
pub struct GraphArchive {
    inputs: usize,
    outputs: Vec<usize>,
    ops: Vec<(usize, Option<usize>, Node)>,
    layers: nn::Sequential,
}

impl ForwardGraph<'_> {
    /// Atomically save the portable ANN subset plus its weights in one
    /// SafeTensors file. Unsupported operators fail before the file is opened.
    pub fn save_exchange(&self, path: impl AsRef<Path>) -> Result<()> {
        if self.sequence.is_some() || self.inputs.saturating_add(self.ops.len()) > MAX_SLOTS {
            return Err(invalid("expected a bounded, non-recurrent graph"));
        }
        let mut text = format!("xiyi-v1 {}\n", self.inputs);
        let mut weights = BTreeMap::new();
        let mut assigned = BTreeMap::new();
        for (i, (x, b, op)) in self.ops.iter().enumerate() {
            let binary = |name: &str| {
                b.map(|rhs| format!("{name} {x} {rhs}"))
                    .ok_or_else(|| invalid("missing second operand"))
            };
            let instruction = match op {
                GraphOp::Layer(layer, any) => {
                    let mut register = || -> Result<String> {
                        // Deduplicate repeated calls to the same live layer.
                        let key = std::ptr::from_ref(*any).cast::<()>();
                        if let Some(name) = assigned.get(&key) {
                            return Ok(String::clone(name));
                        }
                        let name = self
                            .layer_name(i + 1)
                            .map_or_else(|| (i + 1).to_string(), str::to_owned);
                        if !valid_name(&name) {
                            return Err(invalid("unsupported layer name"));
                        }
                        let tensors = layer
                            .named_parameters()
                            .into_iter()
                            .chain(layer.named_buffers());
                        for (key, value) in tensors {
                            if key != "num_batches_tracked"
                                && weights.insert(format!("{name}.{key}"), value).is_some()
                            {
                                return Err(invalid("duplicate layer name"));
                            }
                        }
                        assigned.insert(key, name.clone());
                        Ok(name)
                    };
                    if let Some(l) = any.downcast_ref::<Linear>() {
                        format!(
                            "linear {x} {} {} {} {}",
                            register()?,
                            l.in_features(),
                            l.out_features(),
                            u8::from(l.bias.is_some())
                        )
                    } else if let Some(norm) = any.downcast_ref::<nn::GroupNorm>() {
                        if !norm.has_affine() {
                            return Err(invalid("expected GroupNorm with scale and bias"));
                        }
                        format!(
                            "group_norm {x} {} {} {}",
                            register()?,
                            norm.groups(),
                            norm.eps()
                        )
                    } else if let Some(norm) = any.downcast_ref::<nn::LayerNorm>() {
                        if !norm.has_affine() {
                            return Err(invalid("expected LayerNorm with scale"));
                        }
                        format!(
                            "layer_norm {x} {} {} {}",
                            register()?,
                            u8::from(norm.has_bias()),
                            norm.eps()
                        )
                    } else if let Some(norm) = any.downcast_ref::<nn::RmsNorm>() {
                        format!("rms_norm {x} {} 0 {}", register()?, norm.eps())
                    } else if let Some(conv) = any.downcast_ref::<nn::Conv2d>() {
                        let c = conv.config();
                        format!(
                            "conv2d {x} {} {} {} {} {} {} {} {} {}",
                            register()?,
                            c.in_channels,
                            c.out_channels,
                            u8::from(c.bias),
                            c.groups,
                            dimensions(&c.kernel_size),
                            dimensions(&c.stride),
                            dimensions(&c.padding),
                            dimensions(&c.dilation)
                        )
                    } else if let Some(bn) = any.downcast_ref::<nn::BatchNorm2d>() {
                        if bn.is_training()
                            || !bn.tracks_running_stats()
                            || bn.parameters().is_empty()
                        {
                            return Err(invalid(
                                "expected affine BatchNorm2d in eval mode with running statistics",
                            ));
                        }
                        format!(
                            "batch_norm2d {x} {} {} {}",
                            register()?,
                            bn.num_features(),
                            bn.eps()
                        )
                    } else if let Some(pool) = any.downcast_ref::<nn::MaxPool2d>() {
                        let (k, s, p) = pool.pool_config();
                        format!(
                            "max_pool2d {x} {} {} {}",
                            dimensions(&k),
                            dimensions(&s),
                            dimensions(&p)
                        )
                    } else if let Some(pool) = any.downcast_ref::<nn::AvgPool2d>() {
                        let (k, s, p, include) = pool.pool_config();
                        format!(
                            "avg_pool2d {x} {} {} {} {}",
                            dimensions(&k),
                            dimensions(&s),
                            dimensions(&p),
                            u8::from(include)
                        )
                    } else if let Some(layer) = any.downcast_ref::<nn::Upsample>() {
                        resize_line(*x, layer)?
                    } else if let Some(layer) = any.downcast_ref::<nn::Flatten>() {
                        format!("flatten {x} {} -1", layer.start_dim())
                    } else {
                        let name = if any.is::<nn::Relu>() {
                            "relu"
                        } else if any.is::<nn::Sigmoid>() {
                            "sigmoid"
                        } else if any.is::<nn::Tanh>() {
                            "tanh"
                        } else if any.is::<nn::Silu>() {
                            "silu"
                        } else if any.is::<nn::Gelu>() {
                            "gelu"
                        } else if any.is::<nn::Identity>() {
                            "identity"
                        } else {
                            return Err(invalid("unsupported layer"));
                        };
                        format!("{name} {x}")
                    }
                }
                GraphOp::WherePositive { otherwise } => {
                    format!("{} {otherwise}", binary("where")?)
                }
                GraphOp::Function(f) => match f {
                    F::Interpolate(layer) => resize_line(*x, layer)?,
                    F::Select(d, i) => format!("select {x} {d} {i}"),
                    F::Narrow(d, start, count) if *count > 0 => {
                        format!("narrow {x} {d} {start} {count}")
                    }
                    F::Expand(shape) => format!("expand {x} {}", dimensions(shape)),
                    F::Tile(repeats) => format!("tile {x} {}", dimensions(repeats)),
                    F::Unsqueeze(d) => format!("unsqueeze {x} {d}"),
                    F::Squeeze(Some(d)) => format!("squeeze {x} {d}"),
                    F::ExpectDim(d, n, Some(high)) if n == high => {
                        format!("expect_dim {x} {d} {n}")
                    }
                    F::LogSoftmax(d) => format!("log_softmax {x} {d}"),
                    F::Amin(d, k) => format!("amin {x} {d} {}", u8::from(*k)),
                    F::Amax(d, k) => format!("amax {x} {d} {}", u8::from(*k)),
                    F::LogSumExp(d, k) => format!("logsumexp {x} {d} {}", u8::from(*k)),
                    F::Powf(v) if v.is_finite() => format!("powf {x} {v}"),
                    F::Clamp(a, b) if a.is_finite() && b.is_finite() && a <= b => {
                        format!("clamp {x} {a} {b}")
                    }
                    F::Cumsum(d) => format!("cumsum {x} {d}"),
                    F::Tril(k) => format!("tril {x} {k}"),
                    F::Triu(k) => format!("triu {x} {k}"),
                    F::Pad(pads, mode) => {
                        let (tag, value) = match *mode {
                            nn::PaddingMode::Constant(v) => ("constant", v),
                            nn::PaddingMode::Reflect => ("reflect", 0.),
                            nn::PaddingMode::Replicate => ("replicate", 0.),
                            nn::PaddingMode::Circular => ("circular", 0.),
                        };
                        format!("pad {x} {tag} {value} {}", dimensions(pads))
                    }
                    F::Minimum => binary("minimum")?,
                    F::Maximum => binary("maximum")?,
                    F::Abs => format!("abs {x}"),
                    F::Neg => format!("neg {x}"),
                    F::Floor => format!("floor {x}"),
                    F::Ceil => format!("ceil {x}"),
                    F::Round => format!("round {x}"),
                    F::Sign => format!("sign {x}"),
                    F::Exp => format!("exp {x}"),
                    F::Log => format!("log {x}"),
                    F::Sqrt => format!("sqrt {x}"),
                    F::Reciprocal => format!("reciprocal {x}"),
                    F::Erf => format!("erf {x}"),
                    F::Sin => format!("sin {x}"),
                    F::Cos => format!("cos {x}"),
                    F::Tan => format!("tan {x}"),
                    F::Asin => format!("asin {x}"),
                    F::Acos => format!("acos {x}"),
                    F::Atan => format!("atan {x}"),
                    F::Sinh => format!("sinh {x}"),
                    F::Cosh => format!("cosh {x}"),
                    F::Asinh => format!("asinh {x}"),
                    F::Acosh => format!("acosh {x}"),
                    F::Atanh => format!("atanh {x}"),
                    F::Add => binary("add")?,
                    F::Sub => binary("sub")?,
                    F::Mul => binary("mul")?,
                    F::Div => binary("div")?,
                    F::Matmul => binary("matmul")?,
                    F::Concat(d) => format!("{} {d}", binary("concat")?),
                    F::Affine(a, c) => format!("affine {x} {a} {c}"),
                    F::Transpose(a, b) => format!("transpose {x} {a} {b}"),
                    F::FlattenRange(a, b) => format!("flatten {x} {a} {b}"),
                    F::Reshape(d) => format!("reshape {x} {}", dimensions(d)),
                    F::Permute(d) => format!("permute {x} {}", dimensions(d)),
                    F::Softmax(d) => format!("softmax {x} {d}"),
                    F::Sum(d, k) => format!("sum {x} {d} {}", u8::from(*k)),
                    F::Mean(d, k) => format!("mean {x} {d} {}", u8::from(*k)),
                    _ => return Err(invalid("unsupported function")),
                },
                _ => return Err(invalid("unsupported operation")),
            };
            text.push_str(&instruction);
            text.push('\n');
        }
        text.push_str("outputs ");
        text.push_str(&dimensions(&self.outputs));
        let archive = SafeTensors {
            tensors: weights,
            metadata: BTreeMap::from([(KEY.to_owned(), text)]),
        };
        // Parse the same representation on both paths so a successful export
        // cannot encode invalid shapes, weights or arguments.
        GraphArchive::decode(archive.clone())?;
        safetensors::save(path, &archive)
    }
}

fn spatial(a: &str, b: &str, padding: bool) -> Result<[usize; 2]> {
    let dims = [number(a)?, number(b)?];
    let bounds = if padding { 0..=64 } else { 1..=4096 };
    if !dims.iter().all(|v| bounds.contains(v)) {
        return Err(invalid("spatial parameter outside exchange limits"));
    }
    Ok(dims)
}

fn decode_layer(
    layers: &mut nn::Sequential,
    archive: &mut SafeTensors,
    op: &str,
    name: &str,
    args: &[&str],
) -> Result<()> {
    let mut take = |key| {
        archive
            .tensors
            .remove(&format!("{name}.{key}"))
            .ok_or_else(|| invalid("missing layer parameter or buffer"))
    };
    let weight = take("weight")?;
    match (op, args) {
        ("linear", &[n, m, bias]) => {
            let layer =
                Linear::from_weights(weight, flag(bias)?.then(|| take("bias")).transpose()?)?;
            if layer.in_features() != number::<usize>(n)?
                || layer.out_features() != number::<usize>(m)?
            {
                return Err(invalid("linear signature and weights disagree"));
            }
            layers.insert_layer(name.into(), layer);
        }
        ("conv2d", &[n, m, bias, groups, kh, kw, sh, sw, ph, pw, dh, dw]) => {
            let c = nn::Conv2dConfig {
                in_channels: number(n)?,
                out_channels: number(m)?,
                groups: number(groups)?,
                bias: flag(bias)?,
                kernel_size: spatial(kh, kw, false)?,
                stride: spatial(sh, sw, false)?,
                padding: spatial(ph, pw, true)?,
                dilation: spatial(dh, dw, false)?,
            };
            let bias = c.bias.then(|| take("bias")).transpose()?;
            layers.insert_layer(name.into(), nn::Conv2d::from_weights(c, weight, bias)?);
        }
        ("batch_norm2d", &[channels, eps]) => {
            let channels = number::<usize>(channels)?;
            let eps = number::<f64>(eps)?;
            let bias = take("bias")?;
            let mean = take("running_mean")?;
            let var = take("running_var")?;
            if !(1..=MAX_SLOTS).contains(&channels)
                || !matches!(weight.dtype(), crate::DType::F32 | crate::DType::F64)
                || [&weight, &bias, &mean, &var].iter().any(|t| {
                    t.shape_ref() != [channels] || t.dtype() != weight.dtype() || !t.all_finite()
                })
                || var.data().iter().any(|v| *v < 0.0)
                || (weight.dtype() == crate::DType::F32
                    && (!((eps as f32).is_finite()) || eps as f32 <= 0.))
            {
                return Err(invalid(
                    "invalid BatchNorm2d parameters or running statistics",
                ));
            }
            let bn = nn::BatchNorm2d::new(channels, eps, 0.1)?;
            bn.to_dtype(weight.dtype())?;
            for (target, source) in [
                (&bn.weight, weight),
                (&bn.bias, bias),
                (&bn.running_mean, mean),
                (&bn.running_var, var),
            ] {
                target.set_requires_grad(false)?;
                target.assign_tensor(&source)?;
            }
            layers.insert_layer(name.into(), bn);
        }
        ("layer_norm" | "rms_norm" | "group_norm", &[option, eps]) => {
            let eps = number::<f64>(eps)?;
            let shape = weight.shape();
            if shape.is_empty()
                || shape.len() > MAX_RANK
                || shape.contains(&0)
                || !eps.is_finite()
                || eps <= 0.
                || (weight.dtype() == crate::DType::F32
                    && (!(eps as f32).is_finite() || eps as f32 <= 0.))
            {
                return Err(invalid("invalid normalization shape or epsilon"));
            }
            let assign = |target: &Tensor, value: &Tensor| -> Result<()> {
                if value.shape() != shape || value.dtype() != weight.dtype() {
                    return Err(invalid("normalization parameter mismatch"));
                }
                target.set_requires_grad(false)?;
                target.assign_tensor(value)
            };
            if op == "group_norm" {
                if shape.len() != 1 {
                    return Err(invalid("expected a channel vector for GroupNorm"));
                }
                let norm = nn::GroupNorm::new(number(option)?, shape[0], eps)?;
                norm.to_dtype(weight.dtype())?;
                assign(&norm.weight, &weight)?;
                assign(&norm.bias, &take("bias")?)?;
                layers.insert_layer(name.into(), norm);
            } else if op == "layer_norm" {
                let has_bias = flag(option)?;
                let norm = nn::LayerNorm::with_shape(&shape, eps)?.with_bias(has_bias);
                norm.to_dtype(weight.dtype())?;
                assign(&norm.weight, &weight)?;
                if has_bias {
                    assign(&norm.bias, &take("bias")?)?;
                }
                layers.insert_layer(name.into(), norm);
            } else {
                if flag(option)? {
                    return Err(invalid("RMSNorm has no additive bias"));
                }
                let norm = nn::RmsNorm::with_shape(&shape, eps)?;
                norm.to_dtype(weight.dtype())?;
                assign(&norm.weight, &weight)?;
                layers.insert_layer(name.into(), norm);
            }
        }
        _ => return Err(invalid("invalid layer arguments")),
    }
    Ok(())
}

impl GraphArchive {
    /// Load a bounded SafeTensors file. Operator names and arities, topology,
    /// weights and explicit dimensions are checked before returning a model.
    /// Like any model, execution still needs memory for the chosen input shapes.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::decode(safetensors::load(path)?)
    }

    fn decode(mut archive: SafeTensors) -> Result<Self> {
        let text = archive
            .metadata
            .remove(KEY)
            .ok_or_else(|| invalid("missing graph metadata"))?;
        if !text.is_ascii() {
            return Err(invalid("expected ASCII program"));
        }
        let mut lines = text.lines();
        let inputs = number::<usize>(
            lines
                .next()
                .and_then(|s| s.strip_prefix("xiyi-v1 "))
                .ok_or_else(|| invalid("unknown version"))?,
        )?;
        if !(1..=MAX_SLOTS).contains(&inputs) {
            return Err(invalid("invalid input count"));
        }
        let last = lines
            .next_back()
            .and_then(|s| s.strip_prefix("outputs "))
            .ok_or_else(|| invalid("missing outputs"))?;
        let mut ops = Vec::new();
        let mut layers = nn::Sequential::new();
        layers.eval();
        let mut names = BTreeMap::new();
        // Only propagate known NCHW channel counts through shape-preserving
        // nodes. Inputs, arithmetic with broadcasting and reshapes remain dynamic.
        let mut channels = vec![None; inputs];
        for line in lines {
            let limit = inputs + ops.len();
            if limit >= MAX_SLOTS || line.len() > 1024 {
                return Err(invalid("program exceeds limits"));
            }
            let args = line.split_ascii_whitespace().collect::<Vec<_>>();
            let [op, input, tail @ ..] = args.as_slice() else {
                return Err(invalid("truncated operation"));
            };
            let x = slot(input, limit)?;
            let mut other = None;
            let function = |f| Node::Op(GraphOp::Function(f));
            let node = match (*op, tail) {
                (
                    "linear" | "conv2d" | "batch_norm2d" | "layer_norm" | "rms_norm" | "group_norm",
                    &[name, ref params @ ..],
                ) if valid_name(name) => {
                    let id = if let Some((kind, signature, index)) = names.get(name) {
                        if kind != op || signature != params {
                            return Err(invalid("inconsistent shared layer signature"));
                        }
                        *index
                    } else {
                        let index = layers.len();
                        decode_layer(&mut layers, &mut archive, op, name, params)?;
                        names.insert(name, (*op, params.to_vec(), index));
                        index
                    };
                    Node::Layer(id)
                }
                ("max_pool2d", [kh, kw, sh, sw, ph, pw]) => Node::MaxPool(nn::MaxPool2d::new(
                    spatial(kh, kw, false)?,
                    spatial(sh, sw, false)?,
                    spatial(ph, pw, true)?,
                )?),
                ("avg_pool2d", [kh, kw, sh, sw, ph, pw, include]) => Node::AvgPool(
                    nn::AvgPool2d::new(
                        spatial(kh, kw, false)?,
                        spatial(sh, sw, false)?,
                        spatial(ph, pw, true)?,
                    )?
                    .count_include_pad(flag(include)?),
                ),
                ("relu", []) => Node::Op(GraphOp::Layer(&nn::Relu, &nn::Relu)),
                ("sigmoid", []) => Node::Op(GraphOp::Layer(&nn::Sigmoid, &nn::Sigmoid)),
                ("tanh", []) => Node::Op(GraphOp::Layer(&nn::Tanh, &nn::Tanh)),
                ("silu", []) => Node::Op(GraphOp::Layer(&nn::Silu, &nn::Silu)),
                ("gelu", []) => Node::Op(GraphOp::Layer(&nn::Gelu, &nn::Gelu)),
                ("identity", []) => Node::Op(GraphOp::Layer(&nn::Identity, &nn::Identity)),
                ("where", [yes, no]) => {
                    other = Some(slot(yes, limit)?);
                    Node::Op(GraphOp::WherePositive {
                        otherwise: slot(no, limit)?,
                    })
                }
                ("expect_dim", [d, n]) => {
                    let n = number::<usize>(n)?;
                    if !(1..=MAX_SLOTS).contains(&n) {
                        return Err(invalid("invalid fixed dimension"));
                    }
                    function(F::ExpectDim(dim(d)?, n, Some(n)))
                }
                ("resize", [mode, align, dims @ ..]) => {
                    function(F::Interpolate(resize(mode, align, dims)?))
                }
                ("select", [d, i]) => function(F::Select(axis(d)?, number(i)?)),
                ("narrow", [d, start, len]) => {
                    let (start, len) = (number::<usize>(start)?, number::<usize>(len)?);
                    if len == 0
                        || start
                            .checked_add(len)
                            .is_none_or(|v| v > isize::MAX as usize)
                    {
                        return Err(invalid("invalid narrow range"));
                    }
                    function(F::Narrow(dim(d)?, start, len))
                }
                ("expand" | "tile", args) if !args.is_empty() && args.len() <= MAX_RANK => {
                    let shape = args
                        .iter()
                        .map(|d| number::<usize>(d))
                        .collect::<Result<Vec<_>>>()?;
                    let cap = if *op == "expand" { 32 << 20 } else { MAX_SLOTS };
                    if shape.contains(&0)
                        || shape
                            .iter()
                            .try_fold(1usize, |a, b| a.checked_mul(*b))
                            .is_none_or(|n| n > cap)
                    {
                        return Err(invalid("invalid or excessive expand shape or tile repeats"));
                    }
                    function(if *op == "expand" {
                        F::Expand(shape)
                    } else {
                        F::Tile(shape)
                    })
                }
                ("squeeze", [d]) => function(F::Squeeze(Some(axis(d)?))),
                ("unsqueeze", [d]) => function(F::Unsqueeze(axis(d)?)),
                ("log_softmax", [d]) => function(F::LogSoftmax(dim(d)?)),
                ("amin", [d, k]) => function(F::Amin(axis(d)?, flag(k)?)),
                ("amax", [d, k]) => function(F::Amax(axis(d)?, flag(k)?)),
                ("logsumexp", [d, k]) => function(F::LogSumExp(axis(d)?, flag(k)?)),
                ("cumsum", [d]) => function(F::Cumsum(axis(d)?)),
                ("tril" | "triu", [k]) => {
                    let offset = number::<isize>(k)?;
                    if offset.unsigned_abs() > i32::MAX as usize {
                        return Err(invalid("excessive triangle offset"));
                    }
                    function(if *op == "tril" {
                        F::Tril(offset)
                    } else {
                        F::Triu(offset)
                    })
                }
                ("pad", [mode, value, widths @ ..])
                    if !widths.is_empty()
                        && widths.len().is_multiple_of(2)
                        && widths.len() <= 2 * MAX_RANK =>
                {
                    let fill = number::<f64>(value)?;
                    let mode = match *mode {
                        "constant" if fill.is_finite() => nn::PaddingMode::Constant(fill),
                        "reflect" if fill == 0. => nn::PaddingMode::Reflect,
                        "replicate" if fill == 0. => nn::PaddingMode::Replicate,
                        "circular" if fill == 0. => nn::PaddingMode::Circular,
                        _ => return Err(invalid("invalid padding mode or fill")),
                    };
                    let pads = widths
                        .iter()
                        .map(|x| number::<isize>(x))
                        .collect::<Result<Vec<_>>>()?;
                    if pads.iter().any(|x| x.unsigned_abs() > 4096)
                        || pads
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .try_fold(1usize, |n, p| {
                                n.checked_mul(1 + p[0].max(0) as usize + p[1].max(0) as usize)
                            })
                            .is_none_or(|n| n > 1 << 20)
                    {
                        return Err(invalid("excessive padding"));
                    }
                    function(F::Pad(pads, mode))
                }
                ("abs", []) => function(F::Abs),
                ("neg", []) => function(F::Neg),
                ("floor", []) => function(F::Floor),
                ("ceil", []) => function(F::Ceil),
                ("round", []) => function(F::Round),
                ("sign", []) => function(F::Sign),
                ("exp", []) => function(F::Exp),
                ("log", []) => function(F::Log),
                ("sqrt", []) => function(F::Sqrt),
                ("reciprocal", []) => function(F::Reciprocal),
                ("erf", []) => function(F::Erf),
                ("sin", []) => function(F::Sin),
                ("cos", []) => function(F::Cos),
                ("tan", []) => function(F::Tan),
                ("asin", []) => function(F::Asin),
                ("acos", []) => function(F::Acos),
                ("atan", []) => function(F::Atan),
                ("sinh", []) => function(F::Sinh),
                ("cosh", []) => function(F::Cosh),
                ("asinh", []) => function(F::Asinh),
                ("acosh", []) => function(F::Acosh),
                ("atanh", []) => function(F::Atanh),
                ("add" | "sub" | "mul" | "div" | "minimum" | "maximum" | "matmul", [b]) => {
                    other = Some(slot(b, limit)?);
                    function(match *op {
                        "add" => F::Add,
                        "sub" => F::Sub,
                        "mul" => F::Mul,
                        "div" => F::Div,
                        "minimum" => F::Minimum,
                        "maximum" => F::Maximum,
                        _ => F::Matmul,
                    })
                }
                ("concat", [b, d]) => {
                    other = Some(slot(b, limit)?);
                    function(F::Concat(dim(d)?))
                }
                ("softmax", [d]) => function(F::Softmax(dim(d)?)),
                ("transpose", [a, b]) => function(F::Transpose(dim(a)?, dim(b)?)),
                ("powf", [e]) => {
                    let e = number::<f64>(e)?;
                    if !e.is_finite() {
                        return Err(invalid("non-finite exponent"));
                    }
                    function(F::Powf(e))
                }
                ("clamp", [a, b]) => {
                    let (a, b) = (number::<f64>(a)?, number::<f64>(b)?);
                    if !a.is_finite() || !b.is_finite() || a > b {
                        return Err(invalid("invalid bounds"));
                    }
                    function(F::Clamp(a, b))
                }
                ("affine", [a, b]) => {
                    let (a, b) = (number::<f64>(a)?, number::<f64>(b)?);
                    if !a.is_finite() || !b.is_finite() {
                        return Err(invalid("non-finite affine"));
                    }
                    function(F::Affine(a, b))
                }
                ("flatten", [a, b]) => function(F::FlattenRange(axis(a)?, axis(b)?)),
                ("sum", [d, k]) => function(F::Sum(axis(d)?, flag(k)?)),
                ("mean", [d, k]) => function(F::Mean(axis(d)?, flag(k)?)),
                ("reshape", args) if args.len() <= MAX_RANK => {
                    let d = args
                        .iter()
                        .map(|a| number::<isize>(a))
                        .collect::<Result<Vec<_>>>()?;
                    if d.iter().any(|&v| v < -1 || v == 0)
                        || d.iter().filter(|&&v| v == -1).count() > 1
                        || d.iter()
                            .filter(|&&v| v > 0)
                            .try_fold(1isize, |a, b| a.checked_mul(*b))
                            .is_none()
                    {
                        return Err(invalid("invalid reshape dimensions"));
                    }
                    function(F::Reshape(d))
                }
                ("permute", args) if args.len() <= MAX_RANK => {
                    let order = args.iter().map(|a| dim(a)).collect::<Result<Vec<_>>>()?;
                    let mut sorted = order.clone();
                    sorted.sort_unstable();
                    if !sorted.into_iter().eq(0..args.len()) {
                        return Err(invalid("invalid permutation"));
                    }
                    function(F::Permute(order))
                }
                _ => return Err(invalid("unsupported operation or arity")),
            };
            let known = match (*op, tail) {
                ("conv2d", [_, n, m, ..]) | ("batch_norm2d", [_, n, m]) => {
                    let expected = number::<usize>(n)?;
                    if channels[x].is_some_and(|c| c != expected) {
                        return Err(invalid("inconsistent NCHW channels"));
                    }
                    Some(if *op == "conv2d" {
                        number(m)?
                    } else {
                        expected
                    })
                }
                (
                    "max_pool2d" | "avg_pool2d" | "relu" | "sigmoid" | "tanh" | "silu" | "gelu"
                    | "identity" | "affine" | "softmax" | "resize",
                    _,
                ) => channels[x],
                _ => None,
            };
            channels.push(known);
            ops.push((x, other, node));
        }
        if !archive.tensors.is_empty() {
            return Err(invalid("unused weights"));
        }
        let outputs = last
            .split_ascii_whitespace()
            .take(MAX_SLOTS + 1)
            .map(|s| slot(s, inputs + ops.len()))
            .collect::<Result<Vec<_>>>()?;
        if outputs.is_empty() || outputs.len() > MAX_SLOTS {
            return Err(invalid("invalid output count"));
        }
        Ok(Self {
            inputs,
            outputs,
            ops,
            layers,
        })
    }

    /// Borrow the model's layers as a reusable graph, preserving shared weights.
    pub fn graph(&self) -> ForwardGraph<'_> {
        let mut g = ForwardGraph {
            inputs: self.inputs,
            outputs: self.outputs.clone(),
            ..ForwardGraph::new()
        };
        for &(x, other, ref node) in &self.ops {
            let op = match node {
                Node::Layer(i) => {
                    let (name, layer) = &self.layers.layers[*i];
                    g.names.insert(g.ops.len() + 1, name.clone());
                    GraphOp::Layer(layer.as_ref(), layer.as_ref())
                }
                Node::MaxPool(p) => GraphOp::Layer(p, p),
                Node::AvgPool(p) => GraphOp::Layer(p, p),
                Node::Op(op) => op.clone(),
            };
            g.ops.push((x, other, op));
        }
        g
    }
}

fn axis(s: &str) -> Result<isize> {
    let d = number::<isize>(s)?;
    if !(-32..32).contains(&d) {
        return Err(invalid("invalid axis"));
    }
    Ok(d)
}

impl Module for GraphArchive {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        Ok(Some(self.graph()))
    }

    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.layers.named_children()
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.layers.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.layers.named_parameters()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.layers.named_buffers()
    }
}
