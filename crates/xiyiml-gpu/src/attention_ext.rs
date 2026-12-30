//! Packed sequences and structured masks for device attention.
use super::*;
use crate::cable::CableTensor;

#[derive(Debug, Default)]
pub(super) struct Pipelines {
    packed: [std::sync::OnceLock<[ComputePipeline; 3]>; 2],
}

use xiyiml::nn::{self, VarlenAttentionOptions};

fn shape_error() -> Error {
    Error::InvalidShape(
        "packed attention requires compatible floating Q/K/V, heads, offsets and valid cache extents"
            .into(),
    )
}

fn offsets(cu: &[usize], total: usize) -> bool {
    cu.first() == Some(&0) && cu.last() == Some(&total) && cu.windows(2).all(|p| p[0] <= p[1])
}

fn interval(
    i: usize,
    len: usize,
    other: usize,
    [left, right]: [isize; 2],
    base: usize,
) -> [u32; 2] {
    let center = i as i128 + other as i128 - len as i128;
    let edge = |x: i128| (base + x.clamp(0, other as i128) as usize) as u32;
    [
        if left == -1 {
            base as u32
        } else {
            edge(center - left as i128)
        },
        if right == -1 {
            (base + other) as u32
        } else {
            edge(center + right as i128 + 1)
        },
    ]
}

/// A packed attention layout. Sequence lengths and window boundaries are metadata;
/// token values, normalizers and gradients never leave the device.
#[derive(Debug)]
struct Packed {
    shape: [usize; 3],
    logs: [usize; 2],
    layout: Buffer,
    cfg: [u32; 16],
}

impl Packed {
    fn new<T: CableTensor>(
        gpu: &Gpu,
        [q, k, v]: [&T; 3],
        o: VarlenAttentionOptions<'_>,
        backward: bool,
    ) -> Result<Self> {
        for x in [q, k, v] {
            x.check(gpu)?;
            if x.token_info().is_some() {
                return Err(shape_error());
            }
        }
        let &[total, hq, d] = q.shape() else {
            return Err(shape_error());
        };
        let paged = o.block_table.is_some();
        let rank = if paged { 4 } else { 3 };
        if !offsets(o.cu_seq_q, total)
            || k.shape().len() != rank
            || v.shape().len() != rank
            || k.shape()[..rank - 1] != v.shape()[..rank - 1]
            || k.shape()[rank - 1] != d
            || o.window_size.iter().any(|&n| n < -1)
        {
            return Err(shape_error());
        }
        let hk = k.shape()[rank - 2];
        let width = v.shape()[rank - 1];
        let scale = o.scale.unwrap_or(1. / (d as f64).sqrt());
        let scale = if T::DOUBLE {
            scale
        } else {
            f64::from(scale as f32)
        };
        let bits = if T::DOUBLE {
            scale.to_bits()
        } else {
            u64::from((scale as f32).to_bits())
        };
        if !hq.is_multiple_of(hk)
            || (hq != hk && !o.enable_gqa)
            || !scale.is_finite()
            || scale <= 0.
        {
            return Err(shape_error());
        }
        if backward && o.seqused_k.is_some() {
            return Err(invalid("KV cache lengths and pages are inference-only"));
        }
        let batch = o.cu_seq_q.len() - 1;
        if o.seqused_k.is_some_and(|u| u.len() != batch) {
            return Err(shape_error());
        }
        let ks = k.shape();
        let pages = match (o.block_table, o.cu_seq_k) {
            (None, Some(cu)) if cu.len() == batch + 1 && offsets(cu, ks[0]) => None,
            (Some(table), None) if o.seqused_k.is_some() && table.dtype() == xiyiml::DType::I64 => {
                let shape = table.shape();
                if shape.len() != 2 || shape[0] != batch {
                    return Err(shape_error());
                }
                Some((table.data_i64()?, shape[1]))
            }
            _ => return Err(shape_error()),
        };
        let shape = [total, hq, width];
        gpu.bytes(&shape)?;
        let extra = if paged {
            o.seqused_k
                .unwrap()
                .iter()
                .try_fold(0usize, |a, &b| a.checked_add(b))
                .ok_or_else(shape_error)?
        } else if backward {
            2 * ks[0]
        } else {
            0
        };
        let count = (2 * total).checked_add(extra).ok_or_else(shape_error)?;
        gpu.bytes(&[count])?;
        let mut spans = vec![0u32; count];
        let mut virtual_base = 0;
        for (sample, pair) in o.cu_seq_q.windows(2).enumerate() {
            let nq = pair[1] - pair[0];
            let (base, capacity) = if let Some(cu) = o.cu_seq_k {
                (cu[sample], cu[sample + 1] - cu[sample])
            } else {
                (
                    virtual_base,
                    pages
                        .as_ref()
                        .unwrap()
                        .1
                        .checked_mul(ks[1])
                        .ok_or_else(shape_error)?,
                )
            };
            let nk = o.seqused_k.map_or(capacity, |u| u[sample]);
            if nk > capacity || o.max_q.is_some_and(|m| m < nq) || o.max_k.is_some_and(|m| m < nk) {
                return Err(shape_error());
            }
            if let Some((table, stride)) = &pages {
                for j in 0..nk {
                    let page = table[sample * stride + j / ks[1]];
                    if page < 0 || page as usize >= ks[0] {
                        return Err(shape_error());
                    }
                    spans[total * 2 + base + j] = (page as usize * ks[1] + j % ks[1]) as u32;
                }
                virtual_base += nk;
            }
            for j in 0..nq {
                let i = 2 * (pair[0] + j);
                spans[i..i + 2].copy_from_slice(&interval(j, nq, nk, o.window_size, base));
            }
            if backward {
                let [l, r] = o.window_size;
                for j in 0..nk {
                    let i = 2 * (total + base + j);
                    spans[i..i + 2].copy_from_slice(&interval(j, nk, nq, [r, l], pair[0]));
                }
            }
        }
        Ok(Self {
            shape,
            logs: [hq, total],
            layout: gpu.init(&spans, Usage::STORAGE),
            cfg: [
                total as u32,
                hq as u32,
                ks[0] as u32,
                hk as u32,
                d as u32,
                width as u32,
                0,
                paged as u32,
                (total * hq) as u32,
                (width as u32).div_ceil(64),
                0,
                0,
                bits as u32,
                (bits >> 32) as u32,
                0,
                0,
            ],
        })
    }

    fn forward<T: CableTensor>(&self, gpu: &Gpu, [q, k, v]: [&T; 3]) -> Result<(T, T)> {
        let y = T::allocate(gpu, &self.shape)?;
        let logs = T::allocate(gpu, &self.logs)?;
        let p = gpu.packed_kernels::<T>()?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &p[0],
                &self.cfg,
                &[
                    q.buffer(),
                    k.buffer(),
                    v.buffer(),
                    &self.layout,
                    y.buffer(),
                    logs.buffer(),
                ],
                packed_grid(&self.cfg),
            )
        })?;
        Ok((y, logs))
    }
}

fn packed_grid(cfg: &[u32; 16]) -> [u32; 2] {
    let groups = cfg[8] * cfg[9];
    [groups.min(65535), groups.div_ceil(65535)]
}

impl Gpu {
    fn packed_kernels<T: CableTensor>(&self) -> Result<&[ComputePipeline; 3]> {
        self.cached_program(
            &self.0.attention_ext.packed[usize::from(T::DOUBLE)],
            ["packed_forward", "packed_stats", "packed_backward"],
            &[],
            if T::DOUBLE{
                concat!(include_str!("hh_real64.wgsl"),"\n",include_str!("cable/math64.wgsl"),
                "\nfn packed_log(x:Real)->Real{return log64(x);}\n",include_str!("attention_ext.wgsl"))
            }else{
                concat!("alias Real=f32;alias R2=vec2f;fn real_exp(x:f32)->f32{return exp(x);}fn packed_log(x:f32)->f32{return log(x);}\n",include_str!("attention_ext.wgsl"))
            },
        )
    }

    /// Attend within packed sequences in [tokens, heads, width] order. Supports
    /// grouped-query heads, lower-right windows and inference-only paged KV.
    pub fn varlen_attn(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        options: VarlenAttentionOptions<'_>,
    ) -> Result<GpuTensor> {
        Ok(self.varlen_attn_with_lse(q, k, v, options)?.0)
    }

    /// Also return a [heads, tokens] log-sum-exp. Empty rows have zero output
    /// and negative-infinite log-sum-exp.
    pub fn varlen_attn_with_lse(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        options: VarlenAttentionOptions<'_>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        Packed::new(self, [q, k, v], options, false)?.forward(self, [q, k, v])
    }

    /// Gradients for packed Q, K and V, including an optional log-sum-exp seed.
    /// The per-query and per-key gathers require no attention matrix or atomics.
    pub fn varlen_attn_backward(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        grad: &GpuTensor,
        grad_lse: Option<&GpuTensor>,
        options: VarlenAttentionOptions<'_>,
    ) -> Result<AttentionGrad> {
        self.packed_backward(q, k, v, grad, grad_lse, options)
    }

    /// Double-precision packed attention with optional GQA, windows and paged KV.
    pub fn varlen_attn_f64(
        &self,
        q: &GpuTensor64,
        k: &GpuTensor64,
        v: &GpuTensor64,
        options: VarlenAttentionOptions<'_>,
    ) -> Result<GpuTensor64> {
        Ok(self.varlen_attn_with_lse_f64(q, k, v, options)?.0)
    }

    /// Return F64 packed readouts and [heads, tokens] log-sum-exp.
    pub fn varlen_attn_with_lse_f64(
        &self,
        q: &GpuTensor64,
        k: &GpuTensor64,
        v: &GpuTensor64,
        options: VarlenAttentionOptions<'_>,
    ) -> Result<(GpuTensor64, GpuTensor64)> {
        Packed::new(self, [q, k, v], options, false)?.forward(self, [q, k, v])
    }

    /// F64 adjoints of packed readouts and optional log-sum-exp.
    pub fn varlen_attn_backward_f64(
        &self,
        q: &GpuTensor64,
        k: &GpuTensor64,
        v: &GpuTensor64,
        grad: &GpuTensor64,
        grad_lse: Option<&GpuTensor64>,
        options: VarlenAttentionOptions<'_>,
    ) -> Result<AttentionGrad<GpuTensor64>> {
        self.packed_backward(q, k, v, grad, grad_lse, options)
    }

    fn packed_backward<T: CableTensor>(
        &self,
        q: &T,
        k: &T,
        v: &T,
        grad: &T,
        grad_lse: Option<&T>,
        options: VarlenAttentionOptions<'_>,
    ) -> Result<AttentionGrad<T>> {
        let plan = Packed::new(self, [q, k, v], options, true)?;
        grad.check(self)?;
        if grad.shape() != plan.shape || grad.token_info().is_some() {
            return Err(shape_error());
        }
        if let Some(dl) = grad_lse {
            dl.check(self)?;
            if dl.shape() != plan.logs || dl.token_info().is_some() {
                return Err(shape_error());
            }
        }
        let dq = T::allocate(self, q.shape())?;
        let dk = T::allocate(self, k.shape())?;
        let dv = T::allocate(self, v.shape())?;
        let mut cfg = plan.cfg;
        cfg[11] = grad_lse.is_some() as u32;
        let stats = T::allocate(self, &[cfg[8] as usize, 2])?;
        let p = self.packed_kernels::<T>()?;
        self.segment(|| {
            let (y, logs) = plan.forward(self, [q, k, v])?;
            self.record(|enc| {
                self.dispatch(
                    enc,
                    &p[1],
                    &cfg,
                    &[
                        y.buffer(),
                        grad.buffer(),
                        logs.buffer(),
                        grad_lse.map_or(logs.buffer(), |x| x.buffer()),
                        stats.buffer(),
                    ],
                    grid_128(cfg[8] as usize),
                )?;
                for (kv, out) in [(false, &dq), (true, &dk)] {
                    let width = if kv { cfg[4].max(cfg[5]) } else { cfg[4] };
                    cfg[8] = if kv { cfg[2] * cfg[3] } else { cfg[0] * cfg[1] };
                    cfg[9] = width.div_ceil(64);
                    cfg[10] = kv as u32;
                    self.dispatch(
                        enc,
                        &p[2],
                        &cfg,
                        &[
                            q.buffer(),
                            k.buffer(),
                            v.buffer(),
                            &plan.layout,
                            stats.buffer(),
                            grad.buffer(),
                            out.buffer(),
                            dv.buffer(),
                        ],
                        packed_grid(&cfg),
                    )?;
                }
                Ok(())
            })
        })?;
        Ok(AttentionGrad {
            grad_query: dq,
            grad_key: dk,
            grad_value: dv,
        })
    }
}

/// Q/K/V gradients and any learned score-modifier parameter gradients.
#[derive(Debug)]
pub struct FlexAttentionGrad<T = GpuTensor> {
    pub attention: AttentionGrad<T>,
    pub score_parameters: Vec<Option<T>>,
}

pub(crate) struct Flex {
    groups: usize,
    scale: f64,
    output: [usize; 4],
}
impl Flex {
    pub(crate) fn new<T: CableTensor>(
        gpu: &Gpu,
        [q, k, v]: [&T; 3],
        options: nn::AttentionOptions,
        mask: Option<&T>,
        modified: bool,
    ) -> Result<Self> {
        let (&[b, h, m, d], &[bk, hk, n, dk], &[bv, hv, nv, width]) =
            (q.shape(), k.shape(), v.shape())
        else {
            return Err(invalid("flex attention expects rank-four Q/K/V"));
        };
        for t in [q, k, v].into_iter().chain(mask) {
            t.check(gpu)?;
            if t.token_info().is_some() {
                return Err(invalid("flex attention requires floating tensors"));
            }
        }
        if b != bk
            || b != bv
            || d != dk
            || n != nv
            || hk != hv
            || !h.is_multiple_of(hk)
            || h != hk && !options.enable_gqa
        {
            return Err(Error::InvalidShape(
                "incompatible flex attention dimensions".into(),
            ));
        }
        if let Some(t) = mask {
            let &[bm, hm, qm, km] = t.shape() else {
                return Err(invalid("expected rank-four block mask"));
            };
            if ![1, b].contains(&bm) || ![1, h].contains(&hm) || qm != m || km != n {
                return Err(Error::InvalidShape(
                    "block mask does not fit attention scores".into(),
                ));
            }
        }
        let scale = options.scale.unwrap_or(1. / (d as f64).sqrt());
        if !scale.is_finite()
            || (!T::DOUBLE && !(scale as f32).is_finite())
            || (!options.causal && options.causal_offset != 0)
            || (modified || mask.is_some()) && (options.causal || options.causal_offset != 0)
        {
            return Err(invalid("use a block mask for causality and a finite scale"));
        }
        gpu.bytes(&[b, h, m, width])?;
        Ok(Self {
            groups: h / hk,
            scale,
            output: [b, h, m, width],
        })
    }
    // A singleton axis broadcasts KV heads, avoiding a copy under GQA.
    fn product(&self, left: &GpuTensor, right: &GpuTensor, transpose: bool) -> Result<GpuTensor> {
        let x = left.group_heads(self.groups, false)?;
        let y = right.group_heads(self.groups, true)?;
        let z = if transpose {
            x.matmul_transposed(&y)?
        } else {
            x.matmul(&y)?
        };
        z.ungroup_heads(self.groups)
    }
    fn shared_grad(&self, left: &GpuTensor, right: &GpuTensor) -> Result<GpuTensor> {
        let full = left.transpose(2, 3)?.matmul(right)?;
        if self.groups == 1 {
            Ok(full)
        } else {
            full.group_heads(self.groups, false)?.sum_dim(2, false)
        }
    }
    fn probabilities(
        &self,
        raw: &GpuTensor,
        transformed: &GpuTensor,
        mask: Option<&GpuTensor>,
    ) -> Result<GpuTensor> {
        raw.gpu.check(transformed)?;
        if transformed.shape() != raw.shape() || transformed.tokens.is_some() {
            return Err(invalid("score modifier must preserve the F32 score shape"));
        }
        let logits = if let Some(mask) = mask {
            transformed.add(mask)?
        } else {
            transformed.clone()
        };
        // Softmax alone yields NaN when every key was masked. Detect the empty
        // rows using their maximum and select a zero distribution for them.
        let valid = logits.max_dim(-1, true)?.affine(1., f32::MAX)?;
        valid.where_positive(&logits.softmax(3)?, &raw.gpu.allocate(&[])?)
    }
}

impl Gpu {
    /// Upload a reusable additive mask. Singleton batch/head axes stay shared.
    /// The mask is stored densely, including entries from discarded blocks.
    pub fn upload_block_mask(&self, mask: &nn::BlockMask) -> Result<GpuTensor> {
        self.bytes(&mask.shape())?;
        self.upload_attention_mask(&mask.to_keep_mask()?)
    }

    /// Apply a shape-preserving accelerated model to scaled `[B,H,Q,K]` scores
    /// before applying the mask from [Gpu::upload_block_mask]. Omit the modifier
    /// to use the existing tiled SDPA kernels without materializing scores.
    pub fn flex_attention(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        score_mod: Option<&Accelerated<'_>>,
        mask: Option<&GpuTensor>,
        options: nn::AttentionOptions,
    ) -> Result<GpuTensor> {
        let layout = Flex::new(self, [q, k, v], options, mask, score_mod.is_some())?;
        let Some(modify) = score_mod else {
            return if let Some(mask) = mask {
                self.scaled_dot_product_attention_masked(q, k, v, mask, options)
            } else {
                self.scaled_dot_product_attention_with_options(q, k, v, options)
            };
        };
        self.segment(|| {
            let raw = layout.product(q, k, true)?.scale(layout.scale as f32)?;
            let scores = modify.forward(&raw)?;
            let prob = layout.probabilities(&raw, &scores, mask)?;
            layout.product(&prob, v, false)
        })
    }

    /// Compute one flex-attention VJP. The modifier is evaluated once within
    /// this call, so the probability and modifier gradients share its tape.
    #[allow(clippy::too_many_arguments)]
    pub fn flex_attention_backward(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        grad: &GpuTensor,
        score_mod: Option<&Accelerated<'_>>,
        mask: Option<&GpuTensor>,
        options: nn::AttentionOptions,
    ) -> Result<FlexAttentionGrad> {
        let layout = Flex::new(self, [q, k, v], options, mask, score_mod.is_some())?;
        self.check(grad)?;
        if grad.tokens.is_some() || grad.shape() != layout.output {
            return Err(invalid("flex output gradient shape mismatch"));
        }
        let Some(modify) = score_mod else {
            let attention = if let Some(mask) = mask {
                self.scaled_dot_product_attention_masked_backward(q, k, v, mask, grad, options)?
            } else {
                self.scaled_dot_product_attention_backward(q, k, v, grad, options)?
            };
            return Ok(FlexAttentionGrad {
                attention,
                score_parameters: vec![],
            });
        };
        let raw = self.segment(|| layout.product(q, k, true)?.scale(layout.scale as f32))?;
        let (grad_value, mut grads) = modify.vjp_with(&[&raw], |outputs| {
            let [scores] = outputs else {
                return Err(invalid("expected one score modifier output"));
            };
            let prob = layout.probabilities(&raw, scores, mask)?;
            let dp = layout.product(grad, v, true)?;
            Ok((
                layout.shared_grad(&prob, grad)?,
                vec![prob.softmax_vjp(3, &dp)?],
            ))
        })?;
        self.segment(|| {
            let ds = match grads.inputs.pop().flatten() {
                Some(ds) => ds.scale(layout.scale as f32)?,
                None => self.allocate(raw.shape())?,
            };
            Ok(FlexAttentionGrad {
                attention: AttentionGrad {
                    grad_query: layout.product(&ds, k, false)?,
                    grad_key: layout.shared_grad(&ds, q)?,
                    grad_value,
                },
                score_parameters: grads.parameters,
            })
        })
    }
}
