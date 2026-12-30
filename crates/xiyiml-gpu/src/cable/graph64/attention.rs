//! Attention is expanded at run time because head counts and causal diagonals
//! can depend on each call's query and key lengths. All scores stay on device.
use super::*;

#[derive(Debug, Clone)]
pub(super) struct Spec {
    options: nn::AttentionOptions,
    mask: Option<V>,
    bias: bool,
    zero: bool,
}

impl Spec {
    pub(super) fn checkpoint_config(&self) -> (String, Option<&V>) {
        (
            format!("attention/{:?}/{}/{}", self.options, self.bias, self.zero),
            self.mask.as_ref(),
        )
    }
}

impl<'a> Model64<'a> {
    pub(super) fn random_layer(&self, any: &'a dyn Any) -> Result<Option<random64::Random<'a>>> {
        // The same dropout can appear both as a layer and inside multiple
        // attention nodes. Use one stream, advancing once per actual draw.
        if let Some(d) = any.downcast_ref::<nn::Dropout>() {
            for k in &self.kernels {
                if let Some(random64::Random::Drop(existing)) = k.op.random()
                    && existing.belongs_to(d)
                {
                    return Ok(Some(random64::Random::Drop(existing.clone())));
                }
            }
        }
        random64::Random::lower(&self.gpu, any)
    }

    pub(super) fn attention(
        &mut self,
        x: usize,
        y: Option<usize>,
        op: &GraphOp<'a>,
        slots: &[usize],
    ) -> Result<usize> {
        let (value, options, mask, dropout, extras) = match op {
            GraphOp::Attention { value, options } => (*value, *options, None, None, None),
            GraphOp::MaskedAttention {
                value,
                options,
                mask,
            } => (*value, *options, Some(mask), None, None),
            GraphOp::ConfiguredAttention {
                value,
                options,
                mask,
                dropout,
                extras,
            } => (
                *value,
                *options,
                mask.as_ref(),
                self.random_layer(*dropout)?,
                *extras,
            ),
            _ => unreachable!(),
        };
        if (!options.causal && options.causal_offset != 0)
            || options.scale.is_some_and(|s| !s.is_finite())
        {
            return Err(invalid("invalid F64 attention scale or causal offset"));
        }
        let mask = mask.map(|t| upload_mask(&self.gpu, t)).transpose()?;
        let zero = extras.is_some_and(|l| l.adds_zero_attention());
        let params = extras
            .and_then(|l| l.bias_kv())
            .map(|pair| pair.to_vec())
            .unwrap_or_default();
        let weights = params
            .iter()
            .map(|w| self.gpu.upload_cable_f64(w))
            .collect::<Result<_>>()?;
        let spec = Spec {
            options,
            mask,
            bias: !params.is_empty(),
            zero,
        };
        let block = local::Block {
            kind: local::Kind::Attention(spec),
            weights,
            dropout,
        };
        self.push_ports(x, y, Some(slots[value]), Op::Local(Box::new(block)), params)
    }
}

fn upload_mask(gpu: &Gpu, mask: &Tensor) -> Result<V> {
    if mask.requires_grad() {
        return Err(invalid("F64 attention graph masks must be constant"));
    }
    match mask.dtype() {
        DType::Bool => {
            let values = mask
                .data_bool()?
                .into_iter()
                .map(|keep| if keep { 0. } else { f64::NEG_INFINITY })
                .collect();
            gpu.upload_cable_f64(&Tensor::new_with_dtype(values, mask.shape(), DType::F64)?)
        }
        DType::F32 => gpu.upload_cable_f64(&mask.to_dtype(DType::F64)?),
        DType::F64 => gpu.upload_cable_f64(mask),
        _ => Err(invalid("F64 attention masks must be Bool, F32 or F64")),
    }
}

// Transfer just two coordinate vectors. Generate the dense triangular mask by
// broadcasting on the GPU, keeping appended (learned or zero) positions visible.
fn causal(gpu: &Gpu, m: usize, n: usize, offset: isize, extra: usize) -> Result<V> {
    let offset = offset.clamp(-(m as isize), n as isize);
    let rows = (0..m).map(|i| i as f64 + offset as f64).collect();
    let keys = (0..n + extra)
        .map(|i| if i < n { i as f64 } else { -(m as f64) })
        .collect();
    let row = gpu.upload_cable_f64(&Tensor::new_with_dtype(rows, [m, 1], DType::F64)?)?;
    let col = gpu.upload_cable_f64(&Tensor::new_with_dtype(keys, [1, n + extra], DType::F64)?)?;
    let blocked = gpu.upload_cable_f64(&Tensor::full(&[1], f64::NEG_INFINITY, DType::F64)?)?;
    col.binary(9, &row)?
        .choose64(&blocked, &V::allocate(gpu, &[1])?)
}

impl Spec {
    pub(super) fn expand<'a>(
        &self,
        p: &mut Model64<'a>,
        inputs: &mut Vec<V>,
        dropout: Option<&random64::Random<'a>>,
        modifier: Option<&'a ForwardGraph<'a>>,
    ) -> Result<usize> {
        let [q, k, v] = [0, 1, 2].map(|i| inputs[i].shape().to_vec());
        let ([qb @ .., m, d], [kb @ .., n, kd], [vb @ .., vn, _]) =
            (q.as_slice(), k.as_slice(), v.as_slice())
        else {
            return Err(invalid("attention expects rank >= 2"));
        };
        if kd != d || n != vn {
            return Err(invalid("attention Q/K widths or K/V lengths differ"));
        }
        let opts = self.options;
        let groups = if opts.enable_gqa {
            let (Some(h), Some(a), Some(b)) = (qb.last(), kb.last(), vb.last()) else {
                return Err(invalid("grouped attention requires explicit heads"));
            };
            if a != b || !h.is_multiple_of(*a) {
                return Err(invalid("invalid GQA head counts"));
            }
            *h / *a
        } else {
            1
        };
        let mut key_batch = kb.to_vec();
        if let Some(heads) = key_batch.last_mut() {
            *heads *= groups;
        }
        let mut scores = map::broadcast_params(0, qb, &key_batch)?.0;
        let extra = usize::from(self.bias) + usize::from(self.zero);
        scores.extend([*m, *n + extra]);
        p.gpu.check_cable_shape(&scores)?;
        let mut mask = if opts.causal {
            Some(causal(&p.gpu, *m, *n, opts.causal_offset, extra)?)
        } else {
            None
        };
        if let Some(bias) = &self.mask {
            if extra != 0 || map::broadcast_params(0, &scores, bias.shape())?.0 != scores {
                return Err(invalid("attention mask does not broadcast to scores"));
            }
            mask = Some(if let Some(causal) = mask {
                causal.binary(8, bias)?
            } else {
                bias.clone()
            });
        }
        let mask = mask.map(|mask| {
            inputs.push(mask);
            inputs.len() - 1
        });
        let zeros = inputs.len();
        if self.zero {
            for src in [&k, &v] {
                let mut shape = src.clone();
                shape[src.len() - 2] = 1;
                inputs.push(V::allocate(&p.gpu, &shape)?);
            }
        }
        p.inputs = inputs.len();
        let mut prepare = |shape: Vec<usize>, index: usize| {
            let axis = shape.len() - 2;
            let mut slot = 1 + index;
            if self.bias {
                let Some(&heads) = shape[..axis].last() else {
                    return Err(invalid("bias_kv requires explicit heads"));
                };
                let mut one = shape.clone();
                one[axis] = 1;
                let bias = p.reshape(3 + index, &[heads, 1, shape[axis + 1]])?;
                let bias = p.one(bias, Op::Shape(F::Expand(one)))?;
                slot = p.two(slot, bias, Op::Concat(axis))?;
            }
            if self.zero {
                slot = p.two(slot, zeros + index, Op::Concat(axis))?;
            }
            if groups > 1 {
                // Broadcast KV across the query groups in the matrix kernel.
                // Its reverse sums over that singleton axis.
                slot = p.one(slot, Op::Unsqueeze(axis as isize))?;
            }
            Ok(slot)
        };
        let rank = k.len() + usize::from(groups > 1);
        let key = prepare(k, 0)?;
        let value = prepare(v, 1)?;
        let grouped = |shape: &[usize]| {
            let mut dims = shape.to_vec();
            let axis = dims.len() - 3;
            dims[axis] /= groups;
            dims.insert(axis + 1, groups);
            dims
        };
        let q = if groups > 1 {
            p.reshape(0, &grouped(&q))?
        } else {
            0
        };
        let kt = p.one(key, Op::Transpose(rank - 2, rank - 1))?;
        let mut logits = p.two(q, kt, Op::Matrix)?;
        if groups > 1 {
            logits = p.reshape(logits, &scores)?;
        }
        let scale = opts.scale.unwrap_or_else(|| 1. / (*d as f64).sqrt());
        if scale != 1. {
            logits = p.one(logits, Op::Point(4, scale, 0.))?;
        }
        if let Some(graph) = modifier {
            if graph.input_count() != 1 || graph.output_indices().len() != 1 {
                return Err(invalid(
                    "F64 score modifier requires a single input and output",
                ));
            }
            logits = p.compile_at(graph.forward_graph()?, None, None, vec![logits])?[0];
            logits = p.one(logits, Op::Shape(F::ExpectRank(scores.len())))?;
            for (dim, &size) in scores.iter().enumerate() {
                logits = p.one(logits, Op::Shape(F::ExpectDim(dim, size, Some(size))))?;
            }
        }
        if let Some(mask) = mask {
            logits = p.two(logits, mask, Op::Binary(8))?;
        }
        let weights = p.one(logits, Op::MaskedSoftmax)?;
        let weights = p.dropout(weights, dropout)?;
        if groups > 1 {
            let grouped_weights = p.reshape(weights, &grouped(&scores))?;
            let out = p.two(grouped_weights, value, Op::Matrix)?;
            p.one(out, Op::Shape(F::FlattenRange(-4, -3)))
        } else {
            p.two(weights, value, Op::Matrix)
        }
    }
}

use crate::attention_ext::{Flex, FlexAttentionGrad};

impl Gpu {
    /// Upload an F64 additive mask. Boolean masks use true for kept entries.
    pub fn upload_attention_mask_f64(&self, mask: &Tensor) -> Result<GpuTensor64> {
        upload_mask(self, mask)
    }
    /// Reuse one block mask over many attention calls.
    pub fn upload_block_mask_f64(&self, mask: &nn::BlockMask) -> Result<GpuTensor64> {
        self.check_cable_shape(&mask.shape())?;
        self.upload_attention_mask_f64(&mask.to_keep_mask()?)
    }

    /// F64 attention with optional grouped heads and a differentiable score graph.
    /// The graph consumes scaled scores of shape [batch, heads, queries, keys]
    /// and must preserve their shape. The additive mask is applied afterwards.
    pub fn flex_attention_f64(
        &self,
        q: &GpuTensor64,
        k: &GpuTensor64,
        v: &GpuTensor64,
        score_mod: Option<&ForwardGraph<'_>>,
        mask: Option<&GpuTensor64>,
        options: nn::AttentionOptions,
    ) -> Result<GpuTensor64> {
        self.segment(|| {
            let (plan, tape) = self.flex_pass64([q, k, v], score_mod, mask, options, false)?;
            Ok(tape.values[plan.outputs[0]].clone())
        })
    }

    /// Differentiate a single F64 attention pass including score-graph parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn flex_attention_backward_f64(
        &self,
        q: &GpuTensor64,
        k: &GpuTensor64,
        v: &GpuTensor64,
        grad: &GpuTensor64,
        score_mod: Option<&ForwardGraph<'_>>,
        mask: Option<&GpuTensor64>,
        options: nn::AttentionOptions,
    ) -> Result<FlexAttentionGrad<GpuTensor64>> {
        self.segment(|| {
            let (plan, tape) = self.flex_pass64([q, k, v], score_mod, mask, options, true)?;
            let mut g = plan.backward(&tape, std::slice::from_ref(grad))?;
            let mut take = |i: usize| {
                g.inputs[i]
                    .take()
                    .map_or_else(|| V::allocate(self, tape.values[i].shape()), Ok)
            };
            Ok(FlexAttentionGrad {
                attention: AttentionGrad {
                    grad_query: take(0)?,
                    grad_key: take(1)?,
                    grad_value: take(2)?,
                },
                score_parameters: g.weights,
            })
        })
    }

    fn flex_pass64<'a>(
        &self,
        qkv: [&V; 3],
        modifier: Option<&'a ForwardGraph<'a>>,
        mask: Option<&V>,
        options: nn::AttentionOptions,
        training: bool,
    ) -> Result<(Model64<'a>, Tape<'a>)> {
        Flex::new(self, qkv, options, mask, modifier.is_some())?;
        let source: &dyn Module = if let Some(graph) = modifier {
            graph
        } else {
            &nn::Identity
        };
        let mut plan = Model64::blank(self, source);
        let spec = Spec {
            options,
            mask: mask.cloned(),
            bias: false,
            zero: false,
        };
        let mut inputs = qkv.into_iter().cloned().collect();
        let out = spec.expand(&mut plan, &mut inputs, None, modifier)?;
        plan.outputs.push(out);
        let tape = plan.forward(&inputs, training)?;
        Ok((plan, tape))
    }
}
