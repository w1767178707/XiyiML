//! Packed sample-major CPU attention. Adjacent samples with equal lengths
//! share a single SDPA call without padding the batch to its longest sequence.
use super::{AttentionOptions, scaled_dot_product_attention_with_options};
use crate::nn::transformer::{attention_scores_with_options, safe_attention_softmax};
use crate::{DType, Error, Result, Tensor};

/// Cumulative token boundaries are zero-based, with one end sentinel.
/// Repeated offsets represent empty sequences. Shape metadata stays on the host.
#[derive(Clone, Copy, Debug)]
pub struct VarlenAttentionOptions<'a> {
    pub cu_seq_q: &'a [usize],
    pub cu_seq_k: Option<&'a [usize]>,
    /// Optional maximum sequence lengths. Inferred from offsets when omitted.
    pub max_q: Option<usize>,
    pub max_k: Option<usize>,
    pub scale: Option<f64>,
    /// Inclusive left and right distances from the lower-right diagonal.
    /// -1 denotes an unlimited side. Use `[-1, 0]` for causal attention.
    pub window_size: [isize; 2],
    pub enable_gqa: bool,
    /// Valid prefix lengths in preallocated KV cache slots. Inference only.
    pub seqused_k: Option<&'a [usize]>,
    /// I64 physical page indices `[batch, max_pages]`. Inference only.
    pub block_table: Option<&'a Tensor>,
}

impl<'a> VarlenAttentionOptions<'a> {
    pub fn new(cu_seq_q: &'a [usize], cu_seq_k: &'a [usize]) -> Self {
        Self {
            cu_seq_q,
            cu_seq_k: Some(cu_seq_k),
            max_q: None,
            max_k: None,
            scale: None,
            window_size: [-1, -1],
            enable_gqa: false,
            seqused_k: None,
            block_table: None,
        }
    }

    /// K and V use `[pages, page_size, kv_heads, width]` storage.
    pub fn paged(cu_seq_q: &'a [usize], seqused_k: &'a [usize], block_table: &'a Tensor) -> Self {
        Self {
            cu_seq_k: None,
            seqused_k: Some(seqused_k),
            block_table: Some(block_table),
            ..Self::new(cu_seq_q, &[])
        }
    }
}

/// Attend within corresponding packed sequences. Q, K and V have layout
/// `[total_tokens, heads, width]`. The result follows Q with V's final width.
pub fn varlen_attn(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: VarlenAttentionOptions<'_>,
) -> Result<Tensor> {
    Ok(run(query, key, value, options, false)?.0)
}

/// Also return differentiable log-sum-exp values shaped `[query_heads, total_queries]`.
/// A fully masked row has zero output and log-sum-exp of negative infinity.
pub fn varlen_attn_with_lse(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: VarlenAttentionOptions<'_>,
) -> Result<(Tensor, Tensor)> {
    let (y, lse) = run(query, key, value, options, true)?;
    Ok((y, lse.expect("requested LSE")))
}

/// Write to an existing inference buffer. The destination is unchanged on error.
pub fn varlen_attn_out(
    out: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: VarlenAttentionOptions<'_>,
) -> Result<()> {
    if out.requires_grad()
        || [query, key, value].iter().any(|x| {
            x.storage_id() == out.storage_id() || (crate::is_grad_enabled() && x.requires_grad())
        })
    {
        return Err(Error::InvalidArgument(
            "varlen_attn_out needs an independent inference buffer and untracked inputs".into(),
        ));
    }
    out.assign_tensor(&varlen_attn(query, key, value, options)?)
}

fn shape_error() -> Error {
    Error::InvalidShape("varlen attention requires matching floating packed Q/K/V, compatible heads and valid sequence boundaries".into())
}

fn bounds(offsets: &[usize], tokens: usize) -> Result<()> {
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&tokens)
        || offsets.windows(2).any(|p| p[0] > p[1])
    {
        return Err(shape_error());
    }
    Ok(())
}

enum KvLayout<'a> {
    Packed(&'a [usize]),
    Paged {
        table: Vec<i64>,
        stride: usize,
        capacity: usize,
    },
}

impl<'a> KvLayout<'a> {
    fn new(o: VarlenAttentionOptions<'a>, n: usize, ks: &[usize]) -> Result<Self> {
        match (o.cu_seq_k, o.block_table) {
            (Some(offsets), None) if offsets.len() == n + 1 => {
                bounds(offsets, ks[0])?;
                Ok(Self::Packed(offsets))
            }
            (None, Some(t)) if o.seqused_k.is_some() && ks[1] > 0 => {
                let &[batch, stride] = t.shape_ref() else {
                    return Err(shape_error());
                };
                if batch != n || t.dtype() != DType::I64 {
                    return Err(shape_error());
                }
                Ok(Self::Paged {
                    table: t.data_i64()?,
                    stride,
                    capacity: stride.checked_mul(ks[1]).ok_or_else(shape_error)?,
                })
            }
            _ => Err(Error::InvalidShape(
                "supply packed KV offsets or a page table with valid KV lengths".into(),
            )),
        }
    }

    fn capacity(&self, i: usize) -> usize {
        match self {
            Self::Packed(cu) => cu[i + 1] - cu[i],
            Self::Paged { capacity, .. } => *capacity,
        }
    }

    fn tokens(&self, i: usize, len: usize, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let (table, stride) = match self {
            Self::Packed(cu) => return Ok((k.narrow(0, cu[i], len)?, v.narrow(0, cu[i], len)?)),
            Self::Paged { table, stride, .. } => (table, *stride),
        };
        let ks = k.shape_ref();
        let count = len.div_ceil(ks[1]);
        // Ignore unused page slots, which may contain negative sentinels.
        let pages = table[i * stride..i * stride + count]
            .iter()
            .map(|&p| {
                usize::try_from(p)
                    .ok()
                    .filter(|&p| p < ks[0])
                    .ok_or_else(|| Error::InvalidShape("invalid KV page index".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let gather = |x: &Tensor| {
            x.index_select(0, &pages)?
                .reshape(&[count * ks[1], ks[2], x.shape_ref()[3]])?
                .narrow(0, 0, len)
        };
        Ok((gather(k)?, gather(v)?))
    }
}

fn run(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    o: VarlenAttentionOptions<'_>,
    lse: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let &[total, hq, dim] = q.shape_ref() else {
        return Err(shape_error());
    };
    bounds(o.cu_seq_q, total)?;
    let n = o.cu_seq_q.len() - 1;
    let ks = k.shape_ref();
    let vs = v.shape_ref();
    let rank = if o.block_table.is_some() { 4 } else { 3 };
    if ks.len() != rank
        || vs.len() != rank
        || ks[..rank - 1] != vs[..rank - 1]
        || ks[rank - 1] != dim
        || dim == 0
        || vs[rank - 1] == 0
        || !q.dtype().is_floating()
        || q.dtype() != k.dtype()
        || q.dtype() != v.dtype()
    {
        return Err(shape_error());
    }
    let (hk, dv) = (ks[rank - 2], vs[rank - 1]);
    if hq == 0 || hk == 0 || !hq.is_multiple_of(hk) || (hq != hk && !o.enable_gqa) {
        return Err(shape_error());
    }
    if o.window_size.iter().any(|&w| w < -1) || o.scale.is_some_and(|s| !s.is_finite() || s <= 0.) {
        return Err(Error::InvalidArgument(
            "varlen attention needs a positive finite scale and window bounds >= -1".into(),
        ));
    }
    if let Some(used) = o.seqused_k {
        if used.len() != n {
            return Err(shape_error());
        }
        if crate::is_grad_enabled() && [q, k, v].iter().any(|t| t.requires_grad()) {
            return Err(Error::Autograd(
                "KV cache lengths and pages are inference-only".into(),
            ));
        }
    }
    let layout = KvLayout::new(o, n, ks)?;
    let mut lengths = Vec::with_capacity(n);
    for (i, q_seq) in o.cu_seq_q.windows(2).enumerate() {
        let q_len = q_seq[1] - q_seq[0];
        let capacity = layout.capacity(i);
        let k_len = o.seqused_k.map_or(capacity, |u| u[i]);
        if k_len > capacity
            || o.max_q.is_some_and(|m| q_len > m)
            || o.max_k.is_some_and(|m| k_len > m)
        {
            return Err(shape_error());
        }
        lengths.push((q_len, k_len));
    }

    let mut outputs = Vec::new();
    let mut sums = Vec::new();
    let mut i = 0;
    while i < n {
        let (ql, kl) = lengths[i];
        let mut end = i + 1;
        while o.seqused_k.is_none() && end < n && lengths[end] == (ql, kl) {
            end += 1;
        }
        let batch = end - i;
        let query = q.narrow(0, o.cu_seq_q[i], batch * ql)?;
        let (key, value) = layout.tokens(i, batch * kl, k, v)?;
        let query = query.reshape(&[batch, ql, hq, dim])?.transpose(1, 2)?;
        let key = key.reshape(&[batch, kl, hk, dim])?.transpose(1, 2)?;
        let value = value.reshape(&[batch, kl, hk, dv])?.transpose(1, 2)?;
        let (settings, mask) = window(o, ql, kl)?;
        let output = if lse {
            let (out, log) = with_lse(&query, &key, &value, mask.as_ref(), settings)?;
            sums.push(log.transpose(0, 1)?.reshape(&[hq, batch * ql])?);
            out
        } else {
            scaled_dot_product_attention_with_options(
                &query,
                &key,
                &value,
                mask.as_ref(),
                settings,
                None,
            )?
        };
        outputs.push(output.transpose(1, 2)?.reshape(&[batch * ql, hq, dv])?);
        i = end;
    }
    if n == 0 {
        let empty = q
            .reshape(&[0, hq, dv])?
            .add(&k.narrow(0, 0, 0)?.sum()?)?
            .add(&v.narrow(0, 0, 0)?.sum()?)?;
        return Ok((empty, lse.then(|| q.reshape(&[hq, 0])).transpose()?));
    }
    let join = |mut xs: Vec<Tensor>, axis| {
        if xs.len() == 1 {
            Ok(xs.remove(0))
        } else {
            Tensor::concat(&xs, axis)
        }
    };
    Ok((join(outputs, 0)?, lse.then(|| join(sums, 1)).transpose()?))
}

fn window(
    o: VarlenAttentionOptions<'_>,
    q: usize,
    k: usize,
) -> Result<(AttentionOptions, Option<Tensor>)> {
    let mut options = AttentionOptions {
        scale: o.scale,
        enable_gqa: o.enable_gqa,
        ..Default::default()
    };
    let mask = match o.window_size {
        [-1, -1] => None,
        [-1, 0] => {
            options = AttentionOptions {
                scale: o.scale,
                enable_gqa: o.enable_gqa,
                ..AttentionOptions::causal_lower_right(q, k)?
            };
            None
        }
        [left, right] => {
            let len = super::super::checked_elements(&[q, k])?;
            let mut allowed = vec![false; len];
            for (i, row) in allowed.chunks_mut(k.max(1)).enumerate() {
                let center = i as i128 + k as i128 - q as i128;
                let start = if left < 0 {
                    0
                } else {
                    (center - left as i128).clamp(0, k as i128) as usize
                };
                let end = if right < 0 {
                    k
                } else {
                    (center + right as i128 + 1).clamp(0, k as i128) as usize
                };
                row[start..end].fill(true);
            }
            Some(Tensor::from_bool(allowed, [q, k])?)
        }
    };
    Ok((options, mask))
}

fn with_lse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    options: AttentionOptions,
) -> Result<(Tensor, Tensor)> {
    let (hq, hk) = (q.shape_ref()[1], k.shape_ref()[1]);
    let (k, v) = if hq != hk {
        let indices: Vec<_> = (0..hq).map(|i| i / (hq / hk)).collect();
        (k.index_select(1, &indices)?, v.index_select(1, &indices)?)
    } else {
        (k.clone(), v.clone())
    };
    let scores = attention_scores_with_options(q, &k, mask, options)?;
    let out = safe_attention_softmax(&scores)?.matmul(&v)?;
    let lse = if scores.numel() == 0 {
        scores.logsumexp(-1, false)?
    } else {
        // Avoid differentiating log(0) on rows with no permitted keys.
        let valid = scores.amax(-1, true)?.isfinite()?;
        let safe = Tensor::where_cond(&valid, &scores, &Tensor::full(&[], 0., scores.dtype())?)?;
        Tensor::where_cond(
            &valid,
            &safe.logsumexp(-1, true)?,
            &Tensor::full(&[], f64::NEG_INFINITY, scores.dtype())?,
        )?
        .squeeze(Some(-1))?
    };
    Ok((out, lse))
}
