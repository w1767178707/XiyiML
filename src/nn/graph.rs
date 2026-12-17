mod fusion;
mod pointwise;
use super::Module;
use crate::{Error, Result, Tensor};
use std::{
    any::Any,
    sync::atomic::{AtomicUsize, Ordering},
};

/// A value belongs to exactly one forward graph. Copy it to feed multiple branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphValue {
    graph: usize,
    index: usize,
}

#[derive(Clone, Debug)]
pub enum GraphFunction {
    Add,
    Sub,
    Mul,
    Div,
    Matmul,
    SplitHeads(usize),
    MergeHeads,
    Concat(usize),
    Affine(f64, f64),
    Reshape(Vec<isize>),
    Transpose(usize, usize),
    Sum(isize, bool),
    Mean(isize, bool),
    Permute(Vec<usize>),
    Expand(Vec<usize>),
    Flip(Vec<isize>),
    Roll(Vec<isize>, Vec<isize>),
    Rot90(isize, [isize; 2]),
    Repeat(Vec<usize>),
    Tile(Vec<usize>),
    RepeatInterleave(usize, Option<isize>),
    Diff(usize, isize),
    Select(isize, isize),
    Unsqueeze(isize),
    Squeeze(Option<isize>),
    Narrow(usize, usize, usize),
    Square,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Sin,
    Cos,
    Abs,
    HeavyTail,
    Mamba3Rotary(bool),
    Reciprocal,
    Floor,
    Ceil,
    Round,
    Sign,
    Trunc,
    Frac,
    Neg,
    Exp2,
    Log2,
    Log10,
    Log1p,
    Expm1,
    Tan,
    Atan,
    Sinh,
    Cosh,
    Erf,
    Asin,
    Acos,
    Asinh,
    Acosh,
    Atanh,
    Minimum,
    Maximum,
    Atan2,
    Flow(super::ScalarFlow),
    LogAddExp,
    LogAddExp2,
    Hypot,
    Powf(f64),
    Amax(isize, bool),
    Amin(isize, bool),
    Var(isize, usize, bool),
    Std(isize, usize, bool),
    LogSumExp(isize, bool),
    Softmax(usize),
    LogSoftmax(usize),
    Softmin(isize),
    Glu(isize),
    Pad(Vec<isize>, super::PaddingMode),
    Interpolate(super::Upsample),
    InterpolateAntialias([usize; 2], super::InterpolationMode, bool),
    Tanhshrink,
    Cumsum(isize),
    Cumprod(isize),
    LogCumSumExp(isize),
    MaxFirst(isize, bool),
    MinFirst(isize, bool),
    ExpectRank(usize),
    FlattenRange(isize, isize),
    Tril(isize),
    Triu(isize),
    Diagonal(isize, isize, isize),
    DiagEmbed(isize, isize, isize),
    Clamp(f64, f64),
}

#[derive(Clone, Debug)]
pub enum GraphOp<'a> {
    Layer(&'a dyn Module, &'a dyn Any),
    Function(GraphFunction),
    WherePositive {
        otherwise: usize,
    },
    Mamba3Angles {
        prior: Option<usize>,
    },
    Mamba3Coefficients {
        trap: usize,
    },
    Attention {
        value: usize,
        options: super::AttentionOptions,
    },
    MaskedAttention {
        value: usize,
        options: super::AttentionOptions,
        mask: Tensor,
    },
}

/// A single-input, single-output program. Index 0 is the input, the last value is the output.
#[derive(Debug)]
pub struct ForwardGraph<'a> {
    id: usize,
    ops: Vec<(usize, Option<usize>, GraphOp<'a>)>,
    names: std::collections::BTreeMap<usize, String>,
}

impl Default for ForwardGraph<'_> {
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! binary {
    ($($name:ident : $op:ident),*) => {$(
        pub fn $name(&mut self, a: GraphValue, b: GraphValue) -> Result<GraphValue> {
            self.push(a, Some(b), GraphOp::Function(GraphFunction::$op))
        }
    )*};
}

macro_rules! activation {
    ($($method:ident : $layer:ident),* $(,)?) => {$(
        pub fn $method(&mut self, x: GraphValue) -> Result<GraphValue> {
            self.apply(x, &super::$layer)
        }
    )*};
}

macro_rules! unary {
    ($($name:ident : $op:ident),*) => {$(
        pub fn $name(&mut self, x:GraphValue) -> Result<GraphValue> {
            self.push(x,None,GraphOp::Function(GraphFunction::$op))
        }
    )*};
}

impl<'a> ForwardGraph<'a> {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            ops: Vec::new(),
            names: Default::default(),
        }
    }
    pub fn input(&self) -> GraphValue {
        GraphValue {
            graph: self.id,
            index: 0,
        }
    }
    /// Build a borrowed model from a closure. The returned value selects the
    /// output. All recorded operations still run in order, including state updates.
    pub fn build(define: impl FnOnce(&mut Self, GraphValue) -> Result<GraphValue>) -> Result<Self> {
        let mut graph = Self::new();
        let input = graph.input();
        let output = define(&mut graph, input)?;
        if output.graph != graph.id || output.index != graph.ops.len() {
            graph.apply(output, &super::Identity)?;
        }
        Ok(graph)
    }

    /// Explicit checkpoint name, if provided, for a one-based operation index.
    pub fn layer_name(&self, index: usize) -> Option<&str> {
        self.names.get(&index).map(String::as_str)
    }
    pub fn operations(&self) -> &[(usize, Option<usize>, GraphOp<'a>)] {
        &self.ops
    }
    fn push(
        &mut self,
        a: GraphValue,
        b: Option<GraphValue>,
        op: GraphOp<'a>,
    ) -> Result<GraphValue> {
        if a.graph != self.id || b.is_some_and(|x| x.graph != self.id) {
            return Err(Error::InvalidArgument(
                "cannot mix values from different forward graphs".into(),
            ));
        }
        self.ops.push((a.index, b.map(|x| x.index), op));
        Ok(GraphValue {
            graph: self.id,
            index: self.ops.len(),
        })
    }
    pub fn apply<M: Module + 'static>(
        &mut self,
        x: GraphValue,
        module: &'a M,
    ) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Layer(module, module))
    }

    /// Supply a stable checkpoint prefix for a borrowed layer. The graph's input has index 0.
    pub fn apply_named<M: Module + 'static>(
        &mut self,
        x: GraphValue,
        name: impl Into<String>,
        module: &'a M,
    ) -> Result<GraphValue> {
        let name = name.into();
        if name.is_empty()
            || name.contains('.')
            || name.chars().all(|c| c.is_ascii_digit())
            || self.names.values().any(|n| *n == name)
        {
            return Err(Error::InvalidArgument(
                "layer name must be unique, nonnumeric and contain no dots".into(),
            ));
        }
        let value = self.apply(x, module)?;
        self.names.insert(value.index, name);
        Ok(value)
    }
    binary!(add:Add, sub:Sub, mul:Mul, div:Div, matmul:Matmul);
    binary!(minimum:Minimum, maximum:Maximum, atan2:Atan2);
    binary!(logaddexp:LogAddExp, logaddexp2:LogAddExp2, hypot:Hypot);
    activation!(relu:Relu, sigmoid:Sigmoid, tanh:Tanh, silu:Silu, gelu:Gelu,
        gelu_tanh:GeluTanh, mish:Mish, relu6:Relu6);

    pub fn flow(
        &mut self,
        state: GraphValue,
        drive: GraphValue,
        flow: &super::ScalarFlow,
    ) -> Result<GraphValue> {
        self.push(
            state,
            Some(drive),
            GraphOp::Function(GraphFunction::Flow(flow.clone())),
        )
    }
    pub fn where_positive(
        &mut self,
        mask: GraphValue,
        yes: GraphValue,
        no: GraphValue,
    ) -> Result<GraphValue> {
        if no.graph != self.id {
            return Err(Error::InvalidArgument("cannot mix graphs".into()));
        }
        self.push(
            mask,
            Some(yes),
            GraphOp::WherePositive {
                otherwise: no.index,
            },
        )
    }
    pub fn powf(&mut self, x: GraphValue, exponent: f64) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Powf(exponent)))
    }
    unary!(square:Square, exp:Exp, log:Log, sqrt:Sqrt, rsqrt:Rsqrt, sin:Sin, cos:Cos, abs:Abs);
    unary!(reciprocal:Reciprocal, floor:Floor, ceil:Ceil, round:Round, sign:Sign);
    unary!(trunc:Trunc, frac:Frac, neg:Neg, exp2:Exp2, log2:Log2, log10:Log10);
    unary!(log1p:Log1p, expm1:Expm1, tan:Tan, atan:Atan, sinh:Sinh, cosh:Cosh, erf:Erf);
    unary!(asin:Asin, acos:Acos, asinh:Asinh, acosh:Acosh, atanh:Atanh);
    unary!(heavy_tail_activation:HeavyTail, tanhshrink:Tanhshrink);

    pub fn mamba3_angles(
        &mut self,
        raw: GraphValue,
        dt: GraphValue,
        prior: Option<GraphValue>,
    ) -> Result<GraphValue> {
        if prior.is_some_and(|p| p.graph != self.id) {
            return Err(Error::InvalidArgument(
                "angular state belongs to another graph".into(),
            ));
        }
        self.push(
            raw,
            Some(dt),
            GraphOp::Mamba3Angles {
                prior: prior.map(|p| p.index),
            },
        )
    }
    pub fn mamba3_coefficients(
        &mut self,
        adt: GraphValue,
        dt: GraphValue,
        trap: GraphValue,
    ) -> Result<GraphValue> {
        if trap.graph != self.id {
            return Err(Error::InvalidArgument(
                "trapezoid logit belongs to another graph".into(),
            ));
        }
        self.push(
            adt,
            Some(dt),
            GraphOp::Mamba3Coefficients { trap: trap.index },
        )
    }
    pub fn mamba3_rotary(
        &mut self,
        x: GraphValue,
        angles: GraphValue,
        mimo: bool,
    ) -> Result<GraphValue> {
        self.push(
            x,
            Some(angles),
            GraphOp::Function(GraphFunction::Mamba3Rotary(mimo)),
        )
    }
    pub fn amax(&mut self, x: GraphValue, dim: isize, keep: bool) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Amax(dim, keep)))
    }
    pub fn amin(&mut self, x: GraphValue, dim: isize, keep: bool) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Amin(dim, keep)))
    }
    pub fn var_dim(
        &mut self,
        x: GraphValue,
        dim: isize,
        correction: usize,
        keep: bool,
    ) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Var(dim, correction, keep)),
        )
    }
    pub fn std_dim(
        &mut self,
        x: GraphValue,
        dim: isize,
        correction: usize,
        keep: bool,
    ) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Std(dim, correction, keep)),
        )
    }
    pub fn logsumexp(&mut self, x: GraphValue, dim: isize, keep: bool) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::LogSumExp(dim, keep)),
        )
    }
    pub fn softmax(&mut self, x: GraphValue, axis: usize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Softmax(axis)))
    }
    pub fn log_softmax(&mut self, x: GraphValue, axis: usize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::LogSoftmax(axis)))
    }
    pub fn softmin(&mut self, x: GraphValue, axis: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Softmin(axis)))
    }
    pub fn pad(
        &mut self,
        x: GraphValue,
        padding: &[isize],
        mode: super::PaddingMode,
    ) -> Result<GraphValue> {
        if !padding.len().is_multiple_of(2) {
            return Err(crate::Error::InvalidArgument(
                "padding requires pairs of extents".into(),
            ));
        }
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Pad(padding.to_vec(), mode)),
        )
    }
    pub fn interpolate(
        &mut self,
        x: GraphValue,
        output_size: &[usize],
        mode: super::InterpolationMode,
        align_corners: bool,
    ) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Interpolate(super::Upsample {
                output_size: output_size.to_vec(),
                mode,
                align_corners,
            })),
        )
    }
    pub fn interpolate_antialias(
        &mut self,
        x: GraphValue,
        size: [usize; 2],
        mode: super::InterpolationMode,
        align_corners: bool,
    ) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::InterpolateAntialias(
                size,
                mode,
                align_corners,
            )),
        )
    }
    pub fn glu(&mut self, x: GraphValue, axis: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Glu(axis)))
    }
    pub fn flip(&mut self, x: GraphValue, dims: &[isize]) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Flip(dims.to_vec())),
        )
    }
    pub fn roll(&mut self, x: GraphValue, shifts: &[isize], dims: &[isize]) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Roll(shifts.to_vec(), dims.to_vec())),
        )
    }
    pub fn rot90(&mut self, x: GraphValue, k: isize, dims: [isize; 2]) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Rot90(k, dims)))
    }
    pub fn repeat(&mut self, x: GraphValue, repeats: &[usize]) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Repeat(repeats.to_vec())),
        )
    }
    pub fn tile(&mut self, x: GraphValue, dims: &[usize]) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Tile(dims.to_vec())),
        )
    }
    pub fn repeat_interleave(
        &mut self,
        x: GraphValue,
        repeats: usize,
        dim: Option<isize>,
    ) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::RepeatInterleave(repeats, dim)),
        )
    }
    pub fn diff(&mut self, x: GraphValue, order: usize, dim: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Diff(order, dim)))
    }
    pub fn select(&mut self, x: GraphValue, dim: isize, index: isize) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Select(dim, index)),
        )
    }
    pub fn unsqueeze(&mut self, x: GraphValue, dim: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Unsqueeze(dim)))
    }
    pub fn squeeze(&mut self, x: GraphValue, dim: Option<isize>) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Squeeze(dim)))
    }
    /// Check an input layout without fixing the batch size or spatial extents.
    pub fn expect_rank(&mut self, x: GraphValue, rank: usize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::ExpectRank(rank)))
    }
    pub fn flatten_range(&mut self, x: GraphValue, start: isize, end: isize) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::FlattenRange(start, end)),
        )
    }
    /// Unlike amax, send the entire gradient to the first maximum.
    pub fn max_first(&mut self, x: GraphValue, dim: isize, keep: bool) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::MaxFirst(dim, keep)),
        )
    }
    pub fn min_first(&mut self, x: GraphValue, dim: isize, keep: bool) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::MinFirst(dim, keep)),
        )
    }
    pub fn diagonal(
        &mut self,
        x: GraphValue,
        offset: isize,
        dim1: isize,
        dim2: isize,
    ) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Diagonal(offset, dim1, dim2)),
        )
    }
    pub fn diag_embed(
        &mut self,
        x: GraphValue,
        offset: isize,
        dim1: isize,
        dim2: isize,
    ) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::DiagEmbed(offset, dim1, dim2)),
        )
    }
    pub fn tril(&mut self, x: GraphValue, offset: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Tril(offset)))
    }
    pub fn triu(&mut self, x: GraphValue, offset: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Triu(offset)))
    }
    pub fn cumprod(&mut self, x: GraphValue, dim: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Cumprod(dim)))
    }
    pub fn logcumsumexp(&mut self, x: GraphValue, dim: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::LogCumSumExp(dim)))
    }
    pub fn cumsum(&mut self, x: GraphValue, dim: isize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Cumsum(dim)))
    }
    pub fn clamp(&mut self, x: GraphValue, min: f64, max: f64) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Clamp(min, max)))
    }
    pub fn permute(&mut self, x: GraphValue, axes: &[usize]) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Permute(axes.to_vec())),
        )
    }
    pub fn expand(&mut self, x: GraphValue, shape: &[usize]) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Expand(shape.to_vec())),
        )
    }
    pub fn narrow(
        &mut self,
        x: GraphValue,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Narrow(axis, start, len)),
        )
    }
    /// Apply attention to three branches of this graph, with optional causal or grouped queries.
    pub fn scaled_dot_product_attention(
        &mut self,
        query: GraphValue,
        key: GraphValue,
        value: GraphValue,
        options: super::AttentionOptions,
    ) -> Result<GraphValue> {
        self.attention_node(query, key, value, None, options)
    }

    /// Snapshot a constant boolean keep mask or floating additive bias.
    /// The mask broadcasts to the attention scores and receives no gradient.
    pub fn scaled_dot_product_attention_masked(
        &mut self,
        query: GraphValue,
        key: GraphValue,
        value: GraphValue,
        mask: &Tensor,
        options: super::AttentionOptions,
    ) -> Result<GraphValue> {
        if mask.requires_grad()
            || !(mask.dtype() == crate::DType::Bool || mask.dtype().is_floating())
        {
            return Err(Error::InvalidArgument(
                "expected a constant boolean or floating attention mask".into(),
            ));
        }
        self.attention_node(query, key, value, Some(mask), options)
    }

    fn attention_node(
        &mut self,
        query: GraphValue,
        key: GraphValue,
        value: GraphValue,
        mask: Option<&Tensor>,
        options: super::AttentionOptions,
    ) -> Result<GraphValue> {
        if value.graph != self.id {
            return Err(Error::InvalidArgument(
                "attention value belongs to another graph".into(),
            ));
        }
        let value = value.index;
        self.push(
            query,
            Some(key),
            match mask {
                Some(mask) => GraphOp::MaskedAttention {
                    value,
                    options,
                    mask: mask.copy(),
                },
                None => GraphOp::Attention { value, options },
            },
        )
    }
    pub fn concat(&mut self, a: GraphValue, b: GraphValue, axis: usize) -> Result<GraphValue> {
        self.push(a, Some(b), GraphOp::Function(GraphFunction::Concat(axis)))
    }
    pub fn affine(&mut self, x: GraphValue, scale: f64, offset: f64) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Affine(scale, offset)),
        )
    }
    pub fn reshape(&mut self, x: GraphValue, shape: &[isize]) -> Result<GraphValue> {
        self.push(
            x,
            None,
            GraphOp::Function(GraphFunction::Reshape(shape.to_vec())),
        )
    }
    /// Split the final feature axis and place heads before the sequence axis.
    pub fn split_heads(&mut self, x: GraphValue, heads: usize) -> Result<GraphValue> {
        if heads == 0 || heads > isize::MAX as usize {
            return Err(Error::InvalidShape("invalid head count".into()));
        }
        self.push(x, None, GraphOp::Function(GraphFunction::SplitHeads(heads)))
    }
    pub fn merge_heads(&mut self, x: GraphValue) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::MergeHeads))
    }

    pub fn transpose(&mut self, x: GraphValue, a: usize, b: usize) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Transpose(a, b)))
    }
    pub fn sum_dim(&mut self, x: GraphValue, dim: isize, keep: bool) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Sum(dim, keep)))
    }
    pub fn mean_dim(&mut self, x: GraphValue, dim: isize, keep: bool) -> Result<GraphValue> {
        self.push(x, None, GraphOp::Function(GraphFunction::Mean(dim, keep)))
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        use GraphFunction::*;
        let mut tape = Vec::with_capacity(self.ops.len() + 1);
        tape.push(input.clone());
        let uses = self.consumers();
        let pointwise = !crate::profiler::is_enabled() && !crate::amp::is_autocast_enabled();
        let mut index = 0;
        while index < self.ops.len() {
            let (i, j, op) = &self.ops[index];
            let fused = if pointwise && self.ops.len() - index >= 3 {
                self.pointwise(index, &uses, &tape[*i])
            } else {
                None
            };
            if let Some(result) = fused.or_else(|| match op {
                GraphOp::Layer(layer, any) if uses[index + 1] == 1 => {
                    self.try_fuse(index, *layer, *any, &uses, &tape)
                }
                _ => None,
            }) {
                let (out, count) = result?;
                // Preserve graph indices without retaining private intermediate tensors.
                index += count;
                tape.resize(index, input.clone());
                tape.push(out);
                continue;
            }
            index += 1;
            let x = &tape[*i];
            let y = || &tape[j.unwrap()];
            let out = match op {
                GraphOp::Layer(layer, _) => layer.forward(x)?,
                GraphOp::WherePositive { otherwise } => {
                    super::flow::where_positive(x, y(), &tape[*otherwise])?
                }
                GraphOp::Mamba3Coefficients { trap } => {
                    super::mamba3::mamba3_coefficients(x, y(), &tape[*trap])?
                }
                GraphOp::Mamba3Angles { prior } => {
                    super::mamba3::mamba3_angles(x, y(), prior.map(|i| &tape[i]))?
                }
                GraphOp::Attention { value, options }
                | GraphOp::MaskedAttention { value, options, .. } => {
                    super::scaled_dot_product_attention_with_options(
                        x,
                        y(),
                        &tape[*value],
                        if let GraphOp::MaskedAttention { mask, .. } = op {
                            Some(mask)
                        } else {
                            None
                        },
                        *options,
                        None,
                    )?
                }
                GraphOp::Function(f) => match f {
                    SplitHeads(h) => {
                        let r = x.ndim();
                        if !(2..=3).contains(&r) {
                            return Err(Error::InvalidShape(
                                "attention projection expects [T,C] or [B,T,C]".into(),
                            ));
                        }
                        x.unflatten(-1, &[*h as isize, -1])?
                            .transpose(r - 2, r - 1)?
                    }
                    MergeHeads => {
                        let r = x.ndim();
                        if !(3..=4).contains(&r) {
                            return Err(Error::InvalidShape(
                                "expected [..., heads, time, features]".into(),
                            ));
                        }
                        let t = x.transpose(r - 3, r - 2)?;
                        let mut shape = t.shape();
                        let d = shape.pop().unwrap();
                        shape[r - 2] = shape[r - 2]
                            .checked_mul(d)
                            .ok_or_else(|| Error::InvalidShape("head dimension overflow".into()))?;
                        t.reshape(&shape)?
                    }
                    Permute(axes) => x.permute(axes)?,
                    Expand(shape) => x.expand(shape)?,
                    Flip(ds) => x.flip(ds)?,
                    Roll(s, d) => x.roll(s, d)?,
                    Rot90(k, d) => x.rot90(*k, *d)?,
                    Repeat(r) => x.repeat(r)?,
                    Tile(d) => x.tile(d)?,
                    RepeatInterleave(n, d) => x.repeat_interleave(
                        &Tensor::from_i64(
                            vec![i64::try_from(*n).map_err(|_| {
                                Error::InvalidShape("repeat count overflow".into())
                            })?],
                            vec![],
                        )?,
                        *d,
                    )?,
                    Diff(n, d) => x.diff(*n, *d, None, None)?,
                    Select(d, i) => x.select(*d, *i)?,
                    Unsqueeze(d) => x.unsqueeze(*d)?,
                    Squeeze(d) => x.squeeze(*d)?,
                    Narrow(axis, start, len) => x.narrow(*axis, *start, *len)?,
                    HeavyTail => super::mamba3::heavy_tail_activation(x)?,
                    Mamba3Rotary(mimo) => super::mamba3::mamba3_rotary(x, y(), *mimo)?,
                    Square => x.square()?,
                    Exp => x.exp()?,
                    Log => x.log()?,
                    Sqrt => x.sqrt()?,
                    Rsqrt => x.rsqrt()?,
                    Sin => x.sin()?,
                    Cos => x.cos()?,
                    Abs => x.abs()?,
                    Reciprocal => x.reciprocal()?,
                    Floor => x.floor()?,
                    Ceil => x.ceil()?,
                    Round => x.round()?,
                    Sign => x.sign()?,
                    Trunc => x.trunc()?,
                    Frac => x.frac()?,
                    Neg => x.neg()?,
                    Exp2 => x.exp2()?,
                    Log2 => x.log2()?,
                    Log10 => x.log10()?,
                    Log1p => x.log1p()?,
                    Expm1 => x.expm1()?,
                    Tan => x.tan()?,
                    Atan => x.atan()?,
                    Sinh => x.sinh()?,
                    Cosh => x.cosh()?,
                    Erf => x.erf()?,
                    Asin => x.asin()?,
                    Acos => x.acos()?,
                    Asinh => x.asinh()?,
                    Acosh => x.acosh()?,
                    Atanh => x.atanh()?,
                    Minimum => x.minimum(y())?,
                    Maximum => x.maximum(y())?,
                    Atan2 => x.atan2(y())?,
                    Flow(flow) => flow.forward(x, y())?,
                    LogAddExp => x.logaddexp(y())?,
                    LogAddExp2 => x.logaddexp2(y())?,
                    Hypot => x.hypot(y())?,
                    Powf(p) => x.powf(*p)?,
                    Amax(dim, keep) => x.amax(*dim, *keep)?,
                    Amin(dim, keep) => x.amin(*dim, *keep)?,
                    Var(dim, correction, keep) => x.var_dim(*dim, *correction, *keep)?,
                    Std(dim, correction, keep) => x.std_dim(*dim, *correction, *keep)?,
                    LogSumExp(dim, keep) => x.logsumexp(*dim, *keep)?,
                    Softmax(axis) => x.softmax(*axis)?,
                    LogSoftmax(axis) => x.log_softmax(*axis)?,
                    Softmin(dim) => super::functional::softmin(x, *dim)?,
                    Glu(dim) => super::functional::glu(x, *dim)?,
                    Pad(padding, mode) => super::pad(x, padding, *mode)?,
                    Interpolate(layer) => layer.forward(x)?,
                    InterpolateAntialias(size, mode, align) => {
                        super::interpolate_antialias(x, *size, *mode, *align)?
                    }
                    Tanhshrink => super::functional::tanhshrink(x)?,
                    Cumsum(dim) => x.cumsum(*dim)?,
                    Cumprod(d) => x.cumprod(*d)?,
                    LogCumSumExp(d) => x.logcumsumexp(*d)?,
                    MaxFirst(d, keep) => x.max_first(*d, *keep)?,
                    MinFirst(d, keep) => x.min_first(*d, *keep)?,
                    ExpectRank(rank) => {
                        if x.ndim() != *rank {
                            return Err(Error::InvalidShape(format!(
                                "expected rank {rank}, got {}",
                                x.ndim()
                            )));
                        }
                        x.clone()
                    }
                    FlattenRange(a, b) => x.flatten_range(*a, *b)?,
                    Tril(k) => x.tril(*k)?,
                    Triu(k) => x.triu(*k)?,
                    Diagonal(k, a, b) => x.diagonal(*k, *a, *b)?,
                    DiagEmbed(k, a, b) => x.diag_embed(*k, *a, *b)?,
                    Clamp(min, max) => x.clamp(*min, *max)?,
                    Add => x.add(y())?,
                    Sub => x.sub(y())?,
                    Mul => x.mul(y())?,
                    Div => x.div(y())?,
                    Matmul => x.matmul(y())?,
                    Concat(axis) => Tensor::concat(&[x.clone(), y().clone()], *axis)?,
                    Affine(s, b) => x.scale(*s)?.add_scalar(*b)?,
                    Reshape(shape) => x.reshape_infer(shape)?,
                    Transpose(a, b) => x.transpose(*a, *b)?,
                    Sum(axis, keep) => x.sum_dim(*axis, *keep)?,
                    Mean(axis, keep) => x.mean_dim(*axis, *keep)?,
                },
            };
            tape.push(out);
        }
        Ok(tape.pop().unwrap())
    }
}

impl Module for ForwardGraph<'_> {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        Ok(Some(ForwardGraph {
            ops: self.ops.clone(),
            names: self.names.clone(),
            ..ForwardGraph::new()
        }))
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        ForwardGraph::forward(self, input)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.ops
            .iter()
            .filter_map(|(_, _, op)| match op {
                GraphOp::Layer(m, _) => Some(m.parameters()),
                _ => None,
            })
            .flatten()
            .collect()
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.ops
            .iter()
            .enumerate()
            .filter_map(|(i, (_, _, op))| {
                let GraphOp::Layer(m, _) = op else {
                    return None;
                };
                Some((
                    self.layer_name(i + 1)
                        .map(str::to_owned)
                        .unwrap_or_else(|| (i + 1).to_string()),
                    *m,
                ))
            })
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_children()
            .into_iter()
            .flat_map(|(name, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(key, t)| (format!("{name}.{key}"), t))
            })
            .collect()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.named_children()
            .into_iter()
            .flat_map(|(name, m)| {
                m.named_buffers()
                    .into_iter()
                    .map(move |(key, t)| (format!("{name}.{key}"), t))
            })
            .collect()
    }
    fn validate_initialized(&self) -> Result<()> {
        for (_, module) in self.named_children() {
            module.validate_initialized()?;
        }
        Ok(())
    }
}
