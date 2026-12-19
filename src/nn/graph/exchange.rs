//! Data-only inference graphs. One versioned program lives in SafeTensors metadata.
use super::{ForwardGraph, GraphFunction as F, GraphOp, Module};
use crate::{
    Error, Result, Tensor,
    nn::{self, Linear},
    safetensors::{self, SafeTensors},
};
use std::{collections::BTreeMap, path::Path, str::FromStr};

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
                GraphOp::Function(f) => match f {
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
                ("linear" | "conv2d" | "batch_norm2d", &[name, ref params @ ..])
                    if valid_name(name) =>
                {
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
                ("add" | "sub" | "mul" | "div" | "matmul", [b]) => {
                    other = Some(slot(b, limit)?);
                    function(match *op {
                        "add" => F::Add,
                        "sub" => F::Sub,
                        "mul" => F::Mul,
                        "div" => F::Div,
                        _ => F::Matmul,
                    })
                }
                ("concat", [b, d]) => {
                    other = Some(slot(b, limit)?);
                    function(F::Concat(dim(d)?))
                }
                ("softmax", [d]) => function(F::Softmax(dim(d)?)),
                ("transpose", [a, b]) => function(F::Transpose(dim(a)?, dim(b)?)),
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
                    | "identity" | "affine" | "softmax",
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
