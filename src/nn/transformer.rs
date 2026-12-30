//! Batch-first attention and transformer building blocks with explicit masks.
use super::{
    AttentionOptions, Dropout, LayerNorm, Linear, Module, mode_children, own_mode,
    prefix_mode_states, rng_children, state_children,
};
use crate::{
    Error, Result, Tensor,
    random::{Rng, RngState},
    tensor::DType,
};
mod cache;
mod dense_attention;
mod encoder_decoder;
mod extra_tokens;
mod scores;
mod streaming;
pub use cache::{KvCache, KvCacheState, TransformerCache};
pub use encoder_decoder::Transformer;
pub use extra_tokens::AttentionExtras;

fn mask_values(mask: &Tensor, keep_true: bool, dtype: DType) -> Result<Tensor> {
    if mask.dtype() == DType::Bool {
        Tensor::new_with_dtype(
            mask.data()
                .into_iter()
                .map(|x| {
                    if (x != 0.0) == keep_true {
                        0.0
                    } else {
                        f64::NEG_INFINITY
                    }
                })
                .collect(),
            mask.shape(),
            dtype,
        )
    } else if mask.dtype().is_floating() {
        mask.to_dtype(dtype)
    } else {
        Err(Error::InvalidArgument(
            "attention masks must have a boolean or floating dtype".into(),
        ))
    }
}

fn attention_probabilities_with_options(
    query: &Tensor,
    key: &Tensor,
    mask: Option<&Tensor>,
    options: AttentionOptions,
) -> Result<Tensor> {
    safe_attention_softmax(&attention_scores_with_options(query, key, mask, options)?)
}

pub(super) fn attention_scores_with_options(
    query: &Tensor,
    key: &Tensor,
    mask: Option<&Tensor>,
    options: AttentionOptions,
) -> Result<Tensor> {
    let qs = query.shape();
    let ks = key.shape();
    if qs.len() < 2 || ks.len() < 2 || qs[qs.len() - 1] != ks[ks.len() - 1] || qs[qs.len() - 1] == 0
    {
        return Err(Error::InvalidShape(
            "attention Q/K dimensions mismatch".into(),
        ));
    }
    if query.dtype() != key.dtype() || !query.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "attention Q/K need the same floating dtype".into(),
        ));
    }
    if options.scale.is_some_and(|s| !s.is_finite())
        || (!options.causal && options.causal_offset != 0)
    {
        return Err(Error::InvalidArgument(
            "attention scale must be finite and causal offset requires causality".into(),
        ));
    }
    let dots = if let Some(result) = scores::try_query_key(query, key) {
        result?
    } else {
        query.matmul(&key.transpose(ks.len() - 2, ks.len() - 1)?)?
    };
    let scale = options
        .scale
        .unwrap_or(1.0 / (qs[qs.len() - 1] as f64).sqrt());
    let causal_offset = options.causal.then_some(options.causal_offset);
    let scores = if let Some(mask) = mask {
        let scaled = scores::scale_scores(&dots, scale, None)?;
        let mask = mask_values(mask, true, scaled.dtype())?.expand(&scaled.shape())?;
        let masked = scaled.add(&mask)?;
        if causal_offset.is_some() {
            scores::scale_scores(&masked, 1., causal_offset)?
        } else {
            masked
        }
    } else {
        scores::scale_scores(&dots, scale, causal_offset)?
    };
    Ok(scores)
}

/// Attention's all-masked rows use the constant-zero extension of softmax.
/// Recompute from the parent in the graph VJP so derivatives of every order
/// retain the scores graph without an output-to-itself reference cycle.
pub(super) fn safe_attention_softmax(scores: &Tensor) -> Result<Tensor> {
    let shape = scores.shape();
    let k = shape[shape.len() - 1];
    if k == 0 {
        return scores.reshape(&shape);
    }
    let mut probs = vec![0.0; scores.numel()];
    scores.with_f64_data(|data| {
        for (row, output) in data.chunks_exact(k).zip(probs.chunks_exact_mut(k)) {
            crate::tensor::softmax_row(row, output, false, true);
        }
    });
    if !crate::is_grad_enabled() || !scores.requires_grad() {
        return Tensor::new_with_dtype(probs, shape, scores.dtype());
    }
    let saved = probs.clone();
    let graph_scores = scores.clone();
    Tensor::operation_with_graph(
        probs,
        shape,
        vec![scores.clone()],
        move |g| {
            let mut dx = vec![0.0; saved.len()];
            for ((y, gy), out) in saved.chunks(k).zip(g.chunks(k)).zip(dx.chunks_mut(k)) {
                let sum = y.iter().zip(gy).map(|(a, b)| a * b).sum::<f64>();
                for ((x, y), g) in out.iter_mut().zip(y).zip(gy) {
                    *x = y * (g - sum);
                }
            }
            Ok(vec![dx])
        },
        move |g| {
            let p = safe_attention_softmax(&graph_scores)?;
            let dot = g.mul(&p)?.sum_axis(g.ndim() - 1, true)?;
            Ok(vec![p.mul(&g.sub(&dot)?)?])
        },
    )
}

/// SDPA boolean masks use true=allowed; floating masks are added to the scores.
/// Fully masked rows produce zeros. Causality works for rectangular Q/K lengths.
pub fn scaled_dot_product_attention_with_mask(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
    dropout: Option<&Dropout>,
) -> Result<Tensor> {
    attention_with_options(
        query,
        key,
        value,
        mask,
        AttentionOptions {
            causal,
            ..Default::default()
        },
        dropout,
    )
}

pub(super) fn attention_with_options(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    mask: Option<&Tensor>,
    options: AttentionOptions,
    dropout: Option<&Dropout>,
) -> Result<Tensor> {
    let qs = query.shape();
    let ks = key.shape();
    let vs = value.shape();
    if ks.len() < 2 || vs.len() < 2 || ks[ks.len() - 2] != vs[vs.len() - 2] {
        return Err(Error::InvalidShape("attention K/V lengths mismatch".into()));
    }
    if query.dtype() != value.dtype()
        || key.dtype() != value.dtype()
        || !query.dtype().is_floating()
    {
        return Err(Error::InvalidArgument(
            "attention inputs need the same floating dtype".into(),
        ));
    }
    if super::sdpa_backend() == super::SdpaBackend::Auto && dropout.is_none_or(|d| !d.is_active()) {
        if let Some(result) = dense_attention::try_forward(query, key, value, mask, options) {
            return result;
        }
        if let Some(result) = streaming::try_attention(query, key, value, mask, options) {
            return result;
        }
    }
    let (key, value) = if options.enable_gqa {
        if qs.len() < 3 || ks.len() < 3 || vs.len() < 3 {
            return Err(Error::InvalidShape(
                "GQA requires explicit head dimensions".into(),
            ));
        }
        let qh = qs[qs.len() - 3];
        let kh = ks[ks.len() - 3];
        let vh = vs[vs.len() - 3];
        if kh == 0 || qh == 0 || kh != vh || !qh.is_multiple_of(kh) {
            return Err(Error::InvalidShape(
                "Q heads must be a positive multiple of equal K/V heads".into(),
            ));
        }
        let group = qh / kh;
        let indices: Vec<_> = (0..qh).map(|i| i / group).collect();
        (
            key.index_select(-3, &indices)?,
            value.index_select(-3, &indices)?,
        )
    } else {
        (key.clone(), value.clone())
    };
    let probs = attention_probabilities_with_options(query, &key, mask, options)?;
    let probs = if let Some(d) = dropout {
        d.forward(&probs)?
    } else {
        probs
    };
    probs.matmul(&value)
}

/// Optional post-dropout attention coefficients returned by a multi-head layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionWeights {
    #[default]
    None,
    /// Return `[batch, query, key]` or `[query,key]` for unbatched input.
    Mean,
    /// Return `[batch, heads, query, key]` or `[heads,query,key]` for unbatched input.
    PerHead,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AttentionForward<'a> {
    /// Boolean true blocks a position, following MultiheadAttention conventions.
    pub attn_mask: Option<&'a Tensor>,
    pub key_padding_mask: Option<&'a Tensor>,
    pub causal: bool,
    pub weights: AttentionWeights,
}

/// Multi-head attention on `[batch, time, embed_dim]` tensors.
#[derive(Clone, Debug)]
pub struct MultiheadAttentionConfig {
    pub embed_dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub kdim: usize,
    pub vdim: usize,
    pub dropout: f64,
    pub bias: bool,
}
impl MultiheadAttentionConfig {
    pub fn new(embed_dim: usize, heads: usize) -> Self {
        Self {
            embed_dim,
            heads,
            kv_heads: heads,
            kdim: embed_dim,
            vdim: embed_dim,
            dropout: 0.0,
            bias: true,
        }
    }

    /// Share each key/value head among a contiguous group of query heads.
    /// `MultiheadAttention::with_config` validates divisibility at construction.
    pub fn grouped_query(embed_dim: usize, heads: usize, kv_heads: usize) -> Self {
        Self {
            kv_heads,
            ..Self::new(embed_dim, heads)
        }
    }

    /// Use a single key/value head shared by all query heads.
    pub fn multi_query(embed_dim: usize, heads: usize) -> Self {
        Self::grouped_query(embed_dim, heads, 1)
    }
}

#[derive(Debug)]
pub struct MultiheadAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    bias_kv: Option<[Tensor; 2]>,
    add_zero_attn: bool,
    dropout: Dropout,
    embed_dim: usize,
    heads: usize,
    kv_heads: usize,
    kdim: usize,
    vdim: usize,
    training: bool,
}
impl MultiheadAttention {
    pub fn num_heads(&self) -> usize {
        self.heads
    }

    pub fn num_kv_heads(&self) -> usize {
        self.kv_heads
    }

    pub fn new(embed_dim: usize, heads: usize, dropout: f64, rng: &mut Rng) -> Result<Self> {
        Self::with_config(
            MultiheadAttentionConfig {
                dropout,
                ..MultiheadAttentionConfig::new(embed_dim, heads)
            },
            rng,
        )
    }
    pub fn with_config(config: MultiheadAttentionConfig, rng: &mut Rng) -> Result<Self> {
        Self::with_extras(config, AttentionExtras::default(), rng)
    }
    /// Append optional learned and zero attention tokens after the K/V projections.
    pub fn with_extras(
        config: MultiheadAttentionConfig,
        extras: AttentionExtras,
        rng: &mut Rng,
    ) -> Result<Self> {
        let MultiheadAttentionConfig {
            embed_dim,
            heads,
            kv_heads,
            kdim,
            vdim,
            dropout,
            bias,
        } = config;
        if heads == 0
            || embed_dim == 0
            || !embed_dim.is_multiple_of(heads)
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || kdim == 0
            || vdim == 0
        {
            return Err(Error::InvalidArgument(
                "attention dimensions must be positive; embed_dim divisible by heads and Q heads divisible by KV heads".into(),
            ));
        }
        Ok(Self {
            q_proj: Linear::new(embed_dim, embed_dim, bias, rng)?,
            k_proj: Linear::new(kdim, kv_heads * (embed_dim / heads), bias, rng)?,
            v_proj: Linear::new(vdim, kv_heads * (embed_dim / heads), bias, rng)?,
            out_proj: Linear::new(embed_dim, embed_dim, bias, rng)?,
            dropout: Dropout::new(dropout, rng.next_u64())?,
            bias_kv: extras.init_bias(kv_heads * (embed_dim / heads), rng)?,
            add_zero_attn: extras.add_zero_attn,
            embed_dim,
            heads,
            kv_heads,
            kdim,
            vdim,
            training: true,
        })
    }
    /// MHA masks use PyTorch MHA semantics: boolean true=blocked (unlike SDPA).
    /// Attention masks support `[L,S]`, `[N*H,L,S]`, and shapes broadcastable
    /// to `[N,H,L,S]`. Padding masks are `[N,S]` or `[S]` for unbatched input.
    pub fn forward_with_weights(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attn_mask: Option<&Tensor>,
        key_padding_mask: Option<&Tensor>,
        causal: bool,
    ) -> Result<(Tensor, Tensor)> {
        let (out, weights) = self.forward_with_options(
            query,
            key,
            value,
            AttentionForward {
                attn_mask,
                key_padding_mask,
                causal,
                weights: AttentionWeights::Mean,
            },
        )?;
        Ok((out, weights.expect("mean weights requested")))
    }
    /// Compute only the attended output for self- or cross-attention.
    pub fn forward_qkv(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attn_mask: Option<&Tensor>,
        key_padding_mask: Option<&Tensor>,
        causal: bool,
    ) -> Result<Tensor> {
        Ok(self
            .forward_with_options(
                query,
                key,
                value,
                AttentionForward {
                    attn_mask,
                    key_padding_mask,
                    causal,
                    ..Default::default()
                },
            )?
            .0)
    }
    pub fn forward_with_options(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        request: AttentionForward<'_>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if query.ndim() == 2 {
            if key.ndim() != 2 || value.ndim() != 2 {
                return Err(Error::InvalidShape(
                    "unbatched attention expects rank-two Q, K and V".into(),
                ));
            }
            let padding = request
                .key_padding_mask
                .map(|m| m.unsqueeze(0))
                .transpose()?;
            let (out, weights) = self.forward_with_options(
                &query.unsqueeze(0)?,
                &key.unsqueeze(0)?,
                &value.unsqueeze(0)?,
                AttentionForward {
                    key_padding_mask: padding.as_ref(),
                    ..request
                },
            )?;
            return Ok((
                out.squeeze(Some(0))?,
                weights.map(|w| w.squeeze(Some(0))).transpose()?,
            ));
        }
        let AttentionForward {
            attn_mask,
            key_padding_mask,
            causal,
            weights,
        } = request;
        let qs = query.shape();
        let ks = key.shape();
        let vs = value.shape();
        if qs.len() != 3
            || ks.len() != 3
            || vs.len() != 3
            || qs[0] != ks[0]
            || ks[0] != vs[0]
            || ks[1] != vs[1]
            || qs[2] != self.embed_dim
            || ks[2] != self.kdim
            || vs[2] != self.vdim
        {
            return Err(Error::InvalidShape(
                "multihead attention expects compatible batch-first rank-three inputs".into(),
            ));
        }
        let dim = self.embed_dim / self.heads;
        let project = |layer: &Linear, x: &Tensor, heads: usize| -> Result<Tensor> {
            layer
                .forward(x)?
                .reshape(&[x.shape()[0], x.shape()[1], heads, dim])?
                .transpose(1, 2)
        };
        let q = project(&self.q_proj, query, self.heads)?;
        let k = project(&self.k_proj, key, self.kv_heads)?;
        let v = project(&self.v_proj, value, self.kv_heads)?;
        let mask = self.combined_mask(
            attn_mask,
            key_padding_mask,
            [qs[0], qs[1], ks[1]],
            q.dtype(),
        )?;
        self.projected_attention(
            [&q, &k, &v],
            mask.as_ref(),
            AttentionOptions {
                causal,
                ..Default::default()
            },
            weights,
            Some(&self.dropout),
        )
    }
    /// Self-attention with shared Q/K/V input and explicit mask or weight options.
    pub fn forward_self_with_options(
        &self,
        input: &Tensor,
        request: AttentionForward<'_>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.forward_with_options(input, input, input, request)
    }
    /// PyTorch sequence-first input layout `[time,batch,feature]`. Unbatched
    /// inputs use `[time,feature]`. Returned weights retain batch-first layout.
    pub fn forward_sequence_first(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        request: AttentionForward<'_>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if query.ndim() == 2 {
            return self.forward_with_options(query, key, value, request);
        }
        if [query, key, value].iter().any(|x| x.ndim() != 3) {
            return Err(Error::InvalidShape(
                "sequence-first attention expects rank-three Q, K and V".into(),
            ));
        }
        let (out, weights) = self.forward_with_options(
            &query.transpose(0, 1)?,
            &key.transpose(0, 1)?,
            &value.transpose(0, 1)?,
            request,
        )?;
        Ok((out.transpose(0, 1)?, weights))
    }
    fn combined_mask(
        &self,
        attn: Option<&Tensor>,
        padding: Option<&Tensor>,
        [batch, queries, keys]: [usize; 3],
        dtype: DType,
    ) -> Result<Option<Tensor>> {
        let attn = attn
            .map(|m| -> Result<Tensor> {
                let converted = mask_values(m, false, dtype)?;
                if m.ndim() == 3
                    && batch
                        .checked_mul(self.heads)
                        .is_some_and(|n| m.shape() == [n, queries, keys])
                {
                    converted.reshape(&[batch, self.heads, queries, keys])
                } else {
                    Ok(converted)
                }
            })
            .transpose()?;
        let Some(padding) = padding else {
            return Ok(attn);
        };
        if padding.shape() != [batch, keys] {
            return Err(Error::InvalidShape(
                "attention padding mask must cover all keys in each batch".into(),
            ));
        }
        let padding = mask_values(padding, false, dtype)?.reshape(&[batch, 1, 1, keys])?;
        Ok(Some(if let Some(mask) = attn {
            mask.add(&padding)?
        } else {
            padding
        }))
    }
    fn projected_attention(
        &self,
        [q, k, v]: [&Tensor; 3],
        mask: Option<&Tensor>,
        mut options: AttentionOptions,
        weights: AttentionWeights,
        dropout: Option<&Dropout>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        options.enable_gqa = self.kv_heads != self.heads;
        // Append once per call, keeping cached K/V limited to real sequence positions.
        let extended;
        let (k, v, mask) = if self.has_extra_tokens() {
            extended = self.append_tokens(q, k, v, mask, options)?;
            options.causal = false;
            options.causal_offset = 0;
            (&extended.0, &extended.1, extended.2.as_ref())
        } else {
            (k, v, mask)
        };
        let (attended, weights) = if weights == AttentionWeights::None {
            (
                attention_with_options(q, k, v, mask, options, dropout)?,
                None,
            )
        } else {
            let (k, v) = if options.enable_gqa {
                let group = self.heads / self.kv_heads;
                let indices: Vec<_> = (0..self.heads).map(|i| i / group).collect();
                (k.index_select(1, &indices)?, v.index_select(1, &indices)?)
            } else {
                (k.clone(), v.clone())
            };
            let p = attention_probabilities_with_options(q, &k, mask, options)?;
            let p = if let Some(dropout) = dropout {
                dropout.forward(&p)?
            } else {
                p
            };
            let output = p.matmul(&v)?;
            let w = if weights == AttentionWeights::Mean {
                p.mean_axis(1, false)?
            } else {
                p
            };
            (output, Some(w))
        };
        let shape = q.shape();
        let merged = attended
            .transpose(1, 2)?
            .reshape(&[shape[0], shape[2], self.embed_dim])?;
        Ok((self.out_proj.forward(&merged)?, weights))
    }
    /// Incremental causal self-attention. The cache stores projected K/V only.
    /// This explicit inference API requires eval mode, returns detached output,
    /// and advances the cache only after the full operation succeeds. Clear the
    /// cache after changing model weights or beginning an unrelated sequence.
    pub fn forward_cached(
        &self,
        input: &Tensor,
        cache: &mut KvCache,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_cached_masked(input, cache, attn_mask, None)
    }
    pub fn forward_cached_masked(
        &self,
        input: &Tensor,
        cache: &mut KvCache,
        attn_mask: Option<&Tensor>,
        key_padding_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        Ok(self
            .forward_cached_with_options(
                input,
                cache,
                attn_mask,
                key_padding_mask,
                AttentionWeights::None,
            )?
            .0)
    }
    /// Masks use MHA conventions (boolean true=blocked) and address all keys,
    /// including cached positions. Padding mask shape is `[batch,past+chunk]`.
    pub fn forward_cached_with_weights(
        &self,
        input: &Tensor,
        cache: &mut KvCache,
        attn_mask: Option<&Tensor>,
        key_padding_mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (out, weights) = self.forward_cached_with_options(
            input,
            cache,
            attn_mask,
            key_padding_mask,
            AttentionWeights::Mean,
        )?;
        Ok((out, weights.expect("mean weights requested")))
    }
    pub fn forward_cached_with_options(
        &self,
        input: &Tensor,
        cache: &mut KvCache,
        attn_mask: Option<&Tensor>,
        key_padding_mask: Option<&Tensor>,
        weights: AttentionWeights,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if self.training {
            return Err(Error::InvalidArgument(
                "cached attention is inference-only; call eval first".into(),
            ));
        }
        if input.requires_grad()
            || attn_mask.is_some_and(Tensor::requires_grad)
            || key_padding_mask.is_some_and(Tensor::requires_grad)
        {
            return Err(Error::Autograd(
                "cached inference does not accept gradient-tracked inputs or masks".into(),
            ));
        }
        if self.kdim != self.embed_dim || self.vdim != self.embed_dim {
            return Err(Error::InvalidArgument(
                "cached self-attention requires kdim and vdim equal to embed_dim".into(),
            ));
        }
        let s = input.shape();
        if s.len() != 3 || s[2] != self.embed_dim || s[1] == 0 {
            return Err(Error::InvalidShape(
                "cached attention expects nonempty [batch,time,embed_dim] input".into(),
            ));
        }
        crate::no_grad(|| {
            let dim = self.embed_dim / self.heads;
            let project = |layer: &Linear, heads: usize| {
                layer
                    .forward(input)?
                    .reshape(&[s[0], s[1], heads, dim])?
                    .transpose(1, 2)
            };
            let q = project(&self.q_proj, self.heads)?;
            let k = project(&self.k_proj, self.kv_heads)?;
            let v = project(&self.v_proj, self.kv_heads)?;
            let past = cache.len();
            let (k, v) = cache.prepare_append(&k, &v)?;
            let total = k.shape()[2];
            let mask =
                self.combined_mask(attn_mask, key_padding_mask, [s[0], s[1], total], q.dtype())?;
            let result = self.projected_attention(
                [&q, &k, &v],
                mask.as_ref(),
                AttentionOptions {
                    causal: true,
                    causal_offset: past as isize,
                    ..Default::default()
                },
                weights,
                None,
            )?;
            cache.commit(k, v);
            Ok(result)
        })
    }
    fn children(&self) -> [(&str, &dyn Module); 5] {
        [
            ("q_proj", &self.q_proj),
            ("k_proj", &self.k_proj),
            ("v_proj", &self.v_proj),
            ("out_proj", &self.out_proj),
            ("dropout", &self.dropout),
        ]
    }
}
impl Module for MultiheadAttention {
    fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        match inputs {
            [x] => Ok(vec![self.forward(x)?]),
            [q, k, v] => Ok(vec![self.forward_qkv(q, k, v, None, None, false)?]),
            _ => Err(Error::InvalidArgument(
                "attention expects one input or a query, key and value".into(),
            )),
        }
    }

    fn forward_graph(&self) -> Result<Option<super::ForwardGraph<'_>>> {
        let mut g = super::ForwardGraph::new();
        let x = g.input();
        g.multihead_attention(x, x, x, self, false)?;
        Ok(Some(g))
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.children()
            .into_iter()
            .map(|(name, module)| (name.to_owned(), module))
            .collect()
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        for (name, module) in self.children() {
            module.validate_state_dict(&state_children(state, name))?;
        }
        Ok(())
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        Ok(self
            .forward_self_with_options(input, AttentionForward::default())?
            .0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut parameters: Vec<_> = self
            .children()
            .into_iter()
            .flat_map(|(p, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(n, t)| (format!("{p}.{n}"), t))
            })
            .collect();
        if let Some([k, v]) = &self.bias_kv {
            parameters.extend([("bias_k".into(), k.clone()), ("bias_v".into(), v.clone())]);
        }
        parameters
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.dropout
            .rng_states()
            .into_iter()
            .map(|(n, s)| (format!("dropout.{n}"), s))
            .collect()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(s)?;
        self.dropout.load_rng_states(&rng_children(s, "dropout"))
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        let mut states = vec![(String::new(), self.training)];
        for (prefix, module) in self.children() {
            states.extend(prefix_mode_states(prefix, module.named_mode_states()));
        }
        states
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        self.training = own_mode(states);
        let children: [(&str, &mut dyn Module); 5] = [
            ("q_proj", &mut self.q_proj),
            ("k_proj", &mut self.k_proj),
            ("v_proj", &mut self.v_proj),
            ("out_proj", &mut self.out_proj),
            ("dropout", &mut self.dropout),
        ];
        for (prefix, module) in children {
            module.load_mode_states(&mode_children(states, prefix))?;
        }
        Ok(())
    }
    fn train(&mut self) {
        self.training = true;
        self.dropout.train();
    }
    fn eval(&mut self) {
        self.training = false;
        self.dropout.eval();
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub enum TransformerActivation {
    #[default]
    Relu,
    Gelu,
    /// Eager activation implemented using differentiable tensor operations.
    Custom(fn(&Tensor) -> Result<Tensor>),
}
impl TransformerActivation {
    fn apply(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Relu => x.relu(),
            Self::Gelu => x.gelu(),
            Self::Custom(f) => f(x),
        }
    }
}
#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub embed_dim: usize,
    pub heads: usize,
    pub feedforward_dim: usize,
    pub dropout: f64,
    pub norm_first: bool,
    pub layer_norm_eps: f64,
    pub activation: TransformerActivation,
}
impl TransformerConfig {
    pub fn new(embed_dim: usize, heads: usize) -> Self {
        Self {
            embed_dim,
            heads,
            feedforward_dim: 2048,
            dropout: 0.1,
            norm_first: false,
            layer_norm_eps: 1e-5,
            activation: TransformerActivation::Relu,
        }
    }

    /// Set the bias policy on attention, feed-forward layers and all layer norms.
    pub fn with_bias(self, bias: bool) -> TransformerOptions {
        TransformerOptions { config: self, bias }
    }
}

/// Construction options shared by individual layers, stacks and the full model.
/// Existing TransformerConfig values retain their original bias-enabled behavior.
#[derive(Clone, Debug)]
pub struct TransformerOptions {
    pub config: TransformerConfig,
    pub bias: bool,
}
impl From<TransformerConfig> for TransformerOptions {
    fn from(config: TransformerConfig) -> Self {
        config.with_bias(true)
    }
}
impl TransformerOptions {
    fn attention(&self, rng: &mut Rng) -> Result<MultiheadAttention> {
        let c = &self.config;
        MultiheadAttention::with_config(
            MultiheadAttentionConfig {
                bias: self.bias,
                dropout: c.dropout,
                ..MultiheadAttentionConfig::new(c.embed_dim, c.heads)
            },
            rng,
        )
    }
    fn norm(&self) -> Result<LayerNorm> {
        Ok(LayerNorm::new(self.config.embed_dim, self.config.layer_norm_eps)?.with_bias(self.bias))
    }
}
#[derive(Debug)]
pub struct TransformerEncoderLayer {
    pub self_attn: MultiheadAttention,
    pub linear1: Linear,
    pub linear2: Linear,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    dropout: Dropout,
    dropout1: Dropout,
    dropout2: Dropout,
    config: TransformerConfig,
    training: bool,
}
impl TransformerEncoderLayer {
    fn supports_graph(&self) -> bool {
        !matches!(self.config.activation, TransformerActivation::Custom(_))
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn new(config: impl Into<TransformerOptions>, rng: &mut Rng) -> Result<Self> {
        let options = config.into();
        let c = &options.config;
        Ok(Self {
            self_attn: options.attention(rng)?,
            linear1: Linear::new(c.embed_dim, c.feedforward_dim, options.bias, rng)?,
            linear2: Linear::new(c.feedforward_dim, c.embed_dim, options.bias, rng)?,
            norm1: options.norm()?,
            norm2: options.norm()?,
            dropout: Dropout::new(c.dropout, rng.next_u64())?,
            dropout1: Dropout::new(c.dropout, rng.next_u64())?,
            dropout2: Dropout::new(c.dropout, rng.next_u64())?,
            config: options.config,
            training: true,
        })
    }
    fn feedforward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.linear1.forward(x)?;
        let x = self.config.activation.apply(&x)?;
        self.dropout2
            .forward(&self.linear2.forward(&self.dropout.forward(&x)?)?)
    }
    pub fn forward_masked(
        &self,
        input: &Tensor,
        mask: Option<&Tensor>,
        padding: Option<&Tensor>,
        causal: bool,
    ) -> Result<Tensor> {
        self.encode(input, |x| {
            self.self_attn.forward_qkv(x, x, x, mask, padding, causal)
        })
    }

    fn encode(
        &self,
        input: &Tensor,
        attention: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        if self.config.norm_first {
            let a = attention(&self.norm1.forward(input)?)?;
            let x = input.add(&self.dropout1.forward(&a)?)?;
            x.add(&self.feedforward(&self.norm2.forward(&x)?)?)
        } else {
            let a = attention(input)?;
            let x = self
                .norm1
                .forward(&input.add(&self.dropout1.forward(&a)?)?)?;
            self.norm2.forward(&x.add(&self.feedforward(&x)?)?)
        }
    }
    /// Incremental causal inference over a new chunk, with all-key masks.
    pub fn forward_cached(
        &self,
        input: &Tensor,
        cache: &mut KvCache,
        mask: Option<&Tensor>,
        padding: Option<&Tensor>,
    ) -> Result<Tensor> {
        if self.training || input.requires_grad() {
            return Err(Error::InvalidArgument(
                "cached encoder inference requires eval mode and untracked input".into(),
            ));
        }
        crate::no_grad(|| {
            let mut next = cache.clone();
            let output = self.encode(input, |x| {
                self.self_attn
                    .forward_cached_masked(x, &mut next, mask, padding)
            })?;
            *cache = next;
            Ok(output)
        })
    }
    fn children(&self) -> [(&str, &dyn Module); 8] {
        [
            ("self_attn", &self.self_attn),
            ("linear1", &self.linear1),
            ("linear2", &self.linear2),
            ("norm1", &self.norm1),
            ("norm2", &self.norm2),
            ("dropout", &self.dropout),
            ("dropout1", &self.dropout1),
            ("dropout2", &self.dropout2),
        ]
    }
    fn children_mut(&mut self) -> Vec<(&str, &mut dyn Module)> {
        vec![
            ("self_attn", &mut self.self_attn),
            ("linear1", &mut self.linear1),
            ("linear2", &mut self.linear2),
            ("norm1", &mut self.norm1),
            ("norm2", &mut self.norm2),
            ("dropout", &mut self.dropout),
            ("dropout1", &mut self.dropout1),
            ("dropout2", &mut self.dropout2),
        ]
    }
}

macro_rules! transformer_layer_state {
    () => {
        fn named_children(&self) -> Vec<(String, &dyn Module)> {
            self.children()
                .into_iter()
                .map(|(name, module)| (name.to_owned(), module))
                .collect()
        }
        fn validate_state_dict(
            &self,
            state: &std::collections::BTreeMap<String, Tensor>,
        ) -> Result<()> {
            for (name, module) in self.children() {
                module.validate_state_dict(&state_children(state, name))?;
            }
            Ok(())
        }
        fn parameters(&self) -> Vec<Tensor> {
            self.named_parameters()
                .into_iter()
                .map(|(_, t)| t)
                .collect()
        }
        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            self.children()
                .into_iter()
                .flat_map(|(p, m)| {
                    m.named_parameters()
                        .into_iter()
                        .map(move |(n, t)| (format!("{p}.{n}"), t))
                })
                .collect()
        }
        fn rng_states(&self) -> Vec<(String, RngState)> {
            self.children()
                .into_iter()
                .flat_map(|(p, m)| {
                    m.rng_states()
                        .into_iter()
                        .map(move |(n, t)| (format!("{p}.{n}"), t))
                })
                .collect()
        }
        fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
            self.validate_rng_states(s)?;
            for (p, m) in self.children() {
                m.load_rng_states(&rng_children(s, p))?;
            }
            Ok(())
        }
        fn named_mode_states(&self) -> Vec<(String, bool)> {
            let mut states = vec![(String::new(), self.training)];
            for (prefix, module) in self.children() {
                states.extend(prefix_mode_states(prefix, module.named_mode_states()));
            }
            states
        }
        fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
            self.validate_mode_states(states)?;
            self.training = own_mode(states);
            for (prefix, module) in self.children_mut() {
                module.load_mode_states(&mode_children(states, prefix))?;
            }
            Ok(())
        }
    };
}

impl Module for TransformerEncoderLayer {
    fn forward_graph(&self) -> Result<Option<super::ForwardGraph<'_>>> {
        if !self.supports_graph() {
            return Ok(None);
        }
        let mut g = super::ForwardGraph::new();
        g.encoder_layer(g.input(), self, false)?;
        Ok(Some(g))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_masked(x, None, None, false)
    }
    transformer_layer_state!();
    fn train(&mut self) {
        self.training = true;
        self.self_attn.train();
        self.dropout.train();
        self.dropout1.train();
        self.dropout2.train();
    }
    fn eval(&mut self) {
        self.training = false;
        self.self_attn.eval();
        self.dropout.eval();
        self.dropout1.eval();
        self.dropout2.eval();
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

#[derive(Debug)]
pub struct TransformerDecoderLayer {
    pub self_attn: MultiheadAttention,
    pub cross_attn: MultiheadAttention,
    pub linear1: Linear,
    pub linear2: Linear,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub norm3: LayerNorm,
    dropout: Dropout,
    residual: [Dropout; 3],
    config: TransformerConfig,
    training: bool,
}
/// All decoder attention masks in one reusable options value.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecoderMasks<'a> {
    pub target_mask: Option<&'a Tensor>,
    pub memory_mask: Option<&'a Tensor>,
    pub target_padding: Option<&'a Tensor>,
    pub memory_padding: Option<&'a Tensor>,
    pub causal: bool,
}
impl TransformerDecoderLayer {
    fn supports_graph(&self) -> bool {
        !matches!(self.config.activation, TransformerActivation::Custom(_))
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn new(config: impl Into<TransformerOptions>, rng: &mut Rng) -> Result<Self> {
        let options = config.into();
        let c = &options.config;
        Ok(Self {
            self_attn: options.attention(rng)?,
            cross_attn: options.attention(rng)?,
            linear1: Linear::new(c.embed_dim, c.feedforward_dim, options.bias, rng)?,
            linear2: Linear::new(c.feedforward_dim, c.embed_dim, options.bias, rng)?,
            norm1: options.norm()?,
            norm2: options.norm()?,
            norm3: options.norm()?,
            dropout: Dropout::new(c.dropout, rng.next_u64())?,
            residual: [
                Dropout::new(c.dropout, rng.next_u64())?,
                Dropout::new(c.dropout, rng.next_u64())?,
                Dropout::new(c.dropout, rng.next_u64())?,
            ],
            config: options.config,
            training: true,
        })
    }
    pub fn forward_with_memory(
        &self,
        target: &Tensor,
        memory: &Tensor,
        masks: DecoderMasks<'_>,
    ) -> Result<Tensor> {
        self.decode(target, memory, masks, None)
    }

    fn decode(
        &self,
        target: &Tensor,
        memory: &Tensor,
        masks: DecoderMasks<'_>,
        mut cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let DecoderMasks {
            target_mask,
            memory_mask,
            target_padding,
            memory_padding,
            causal,
        } = masks;
        let mut x = target.clone();
        let norms = [&self.norm1, &self.norm2, &self.norm3];
        for (stage, norm) in norms.iter().enumerate() {
            let n = if self.config.norm_first {
                norm.forward(&x)?
            } else {
                x.clone()
            };
            let y = match stage {
                0 => match cache.as_deref_mut() {
                    Some(cache) => self.self_attn.forward_cached_masked(
                        &n,
                        cache,
                        target_mask,
                        target_padding,
                    )?,
                    None => self.self_attn.forward_qkv(
                        &n,
                        &n,
                        &n,
                        target_mask,
                        target_padding,
                        causal,
                    )?,
                },
                1 => self.cross_attn.forward_qkv(
                    &n,
                    memory,
                    memory,
                    memory_mask,
                    memory_padding,
                    false,
                )?,
                _ => {
                    let y = self.linear1.forward(&n)?;
                    let y = self.config.activation.apply(&y)?;
                    self.linear2.forward(&self.dropout.forward(&y)?)?
                }
            };
            x = x.add(&self.residual[stage].forward(&y)?)?;
            if !self.config.norm_first {
                x = norm.forward(&x)?;
            }
        }
        Ok(x)
    }
    /// Causal incremental decoder inference. Self-attention K/V are cached;
    /// encoder-memory projections are recomputed. `masks.causal` must be true.
    pub fn forward_cached_with_memory(
        &self,
        target: &Tensor,
        memory: &Tensor,
        cache: &mut KvCache,
        masks: DecoderMasks<'_>,
    ) -> Result<Tensor> {
        if self.training
            || target.requires_grad()
            || memory.requires_grad()
            || !masks.causal
            || [
                masks.target_mask,
                masks.target_padding,
                masks.memory_mask,
                masks.memory_padding,
            ]
            .into_iter()
            .flatten()
            .any(Tensor::requires_grad)
        {
            return Err(Error::InvalidArgument(
                "cached decoder requires eval mode, untracked inputs/masks and causal=true".into(),
            ));
        }
        crate::no_grad(|| {
            let mut next = cache.clone();
            let x = self.decode(target, memory, masks, Some(&mut next))?;
            *cache = next;
            Ok(x)
        })
    }
    fn children(&self) -> [(&str, &dyn Module); 11] {
        [
            ("self_attn", &self.self_attn),
            ("cross_attn", &self.cross_attn),
            ("linear1", &self.linear1),
            ("linear2", &self.linear2),
            ("norm1", &self.norm1),
            ("norm2", &self.norm2),
            ("norm3", &self.norm3),
            ("dropout", &self.dropout),
            ("residual0", &self.residual[0]),
            ("residual1", &self.residual[1]),
            ("residual2", &self.residual[2]),
        ]
    }
    fn children_mut(&mut self) -> Vec<(&str, &mut dyn Module)> {
        let [residual0, residual1, residual2] = &mut self.residual;
        vec![
            ("self_attn", &mut self.self_attn),
            ("cross_attn", &mut self.cross_attn),
            ("linear1", &mut self.linear1),
            ("linear2", &mut self.linear2),
            ("norm1", &mut self.norm1),
            ("norm2", &mut self.norm2),
            ("norm3", &mut self.norm3),
            ("dropout", &mut self.dropout),
            ("residual0", residual0),
            ("residual1", residual1),
            ("residual2", residual2),
        ]
    }
}
impl Module for TransformerDecoderLayer {
    fn forward_graph(&self) -> Result<Option<super::ForwardGraph<'_>>> {
        if !self.supports_graph() {
            return Ok(None);
        }
        super::ForwardGraph::build_multi(2, |g, ports| {
            Ok(vec![g.decoder_layer(ports[0], ports[1], self, false)?])
        })
        .map(Some)
    }

    fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        let [target, memory] = inputs else {
            return Err(Error::InvalidArgument(
                "decoder layer expects target and memory".into(),
            ));
        };
        Ok(vec![self.forward_with_memory(
            target,
            memory,
            DecoderMasks::default(),
        )?])
    }

    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        Err(Error::InvalidArgument(
            "decoder requires explicit memory; use forward_with_memory".into(),
        ))
    }
    transformer_layer_state!();
    fn train(&mut self) {
        self.training = true;
        self.self_attn.train();
        self.cross_attn.train();
        self.dropout.train();
        for d in &mut self.residual {
            d.train();
        }
    }
    fn eval(&mut self) {
        self.training = false;
        self.self_attn.eval();
        self.cross_attn.eval();
        self.dropout.eval();
        for d in &mut self.residual {
            d.eval();
        }
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

#[derive(Debug)]
pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
    pub norm: Option<LayerNorm>,
    training: bool,
}
impl TransformerEncoder {
    pub fn new(
        config: impl Into<TransformerOptions>,
        layers: usize,
        final_norm: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        if layers == 0 {
            return Err(Error::InvalidArgument(
                "transformer requires at least one layer".into(),
            ));
        }
        let config = config.into();
        let norm = final_norm.then(|| config.norm()).transpose()?;
        Ok(Self {
            layers: (0..layers)
                .map(|_| TransformerEncoderLayer::new(config.clone(), rng))
                .collect::<Result<_>>()?,
            norm,
            training: true,
        })
    }
    pub fn forward_masked(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        padding: Option<&Tensor>,
        causal: bool,
    ) -> Result<Tensor> {
        let x = self.layers.iter().try_fold(x.clone(), |x, m| {
            m.forward_masked(&x, mask, padding, causal)
        })?;
        if let Some(n) = &self.norm {
            n.forward(&x)
        } else {
            Ok(x)
        }
    }
    /// Causal inference with one transactional cache per encoder layer.
    pub fn forward_cached(
        &self,
        input: &Tensor,
        cache: &mut TransformerCache,
        mask: Option<&Tensor>,
        padding: Option<&Tensor>,
    ) -> Result<Tensor> {
        if self.training || input.requires_grad() {
            return Err(Error::InvalidArgument(
                "cached encoder requires eval mode and untracked input".into(),
            ));
        }
        cache.validate(self.layers.len())?;
        crate::no_grad(|| {
            let mut next = cache.clone();
            let mut x = input.clone();
            for (layer, state) in self.layers.iter().zip(&mut next.layers) {
                x = layer.forward_cached(&x, state, mask, padding)?;
            }
            if let Some(norm) = &self.norm {
                x = norm.forward(&x)?;
            }
            *cache = next;
            Ok(x)
        })
    }
}

macro_rules! transformer_stack_state {
    () => {
        fn validate_state_dict(
            &self,
            state: &std::collections::BTreeMap<String, Tensor>,
        ) -> Result<()> {
            for (i, module) in self.layers.iter().enumerate() {
                module.validate_state_dict(&state_children(state, &format!("layers.{i}")))?;
            }
            if let Some(norm) = &self.norm {
                norm.validate_state_dict(&state_children(state, "norm"))?;
            }
            Ok(())
        }
        fn parameters(&self) -> Vec<Tensor> {
            self.named_parameters()
                .into_iter()
                .map(|(_, t)| t)
                .collect()
        }
        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            let mut p = self
                .layers
                .iter()
                .enumerate()
                .flat_map(|(i, m)| {
                    m.named_parameters()
                        .into_iter()
                        .map(move |(n, t)| (format!("layers.{i}.{n}"), t))
                })
                .collect::<Vec<_>>();
            if let Some(n) = &self.norm {
                p.extend(
                    n.named_parameters()
                        .into_iter()
                        .map(|(n, t)| (format!("norm.{n}"), t)),
                );
            }
            p
        }
        fn rng_states(&self) -> Vec<(String, RngState)> {
            self.layers
                .iter()
                .enumerate()
                .flat_map(|(i, m)| {
                    m.rng_states()
                        .into_iter()
                        .map(move |(n, t)| (format!("layers.{i}.{n}"), t))
                })
                .collect()
        }
        fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
            self.validate_rng_states(s)?;
            for (i, m) in self.layers.iter().enumerate() {
                m.load_rng_states(&rng_children(s, &format!("layers.{i}")))?;
            }
            Ok(())
        }
        fn named_mode_states(&self) -> Vec<(String, bool)> {
            let mut states = vec![(String::new(), self.training)];
            for (i, module) in self.layers.iter().enumerate() {
                states.extend(prefix_mode_states(
                    &format!("layers.{i}"),
                    module.named_mode_states(),
                ));
            }
            if let Some(norm) = &self.norm {
                states.extend(prefix_mode_states("norm", norm.named_mode_states()));
            }
            states
        }
        fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
            self.validate_mode_states(states)?;
            self.training = own_mode(states);
            for (i, module) in self.layers.iter_mut().enumerate() {
                module.load_mode_states(&mode_children(states, &format!("layers.{i}")))?;
            }
            if let Some(norm) = &mut self.norm {
                norm.load_mode_states(&mode_children(states, "norm"))?;
            }
            Ok(())
        }
        fn train(&mut self) {
            self.training = true;
            for m in &mut self.layers {
                m.train();
            }
        }
        fn eval(&mut self) {
            self.training = false;
            for m in &mut self.layers {
                m.eval();
            }
        }
        fn is_training(&self) -> bool {
            self.training
        }
    };
}

impl Module for TransformerEncoder {
    fn forward_graph(&self) -> Result<Option<super::ForwardGraph<'_>>> {
        let mut g = super::ForwardGraph::new();
        let mut x = g.input();
        for layer in &self.layers {
            x = g.apply(x, layer)?;
        }
        if let Some(norm) = &self.norm {
            g.apply(x, norm)?;
        }
        Ok(Some(g))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_masked(x, None, None, false)
    }
    transformer_stack_state!();
}

#[derive(Debug)]
pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
    pub norm: Option<LayerNorm>,
    training: bool,
}
impl TransformerDecoder {
    pub fn new(
        config: impl Into<TransformerOptions>,
        layers: usize,
        final_norm: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        if layers == 0 {
            return Err(Error::InvalidArgument(
                "transformer requires at least one layer".into(),
            ));
        }
        let config = config.into();
        let norm = final_norm.then(|| config.norm()).transpose()?;
        Ok(Self {
            layers: (0..layers)
                .map(|_| TransformerDecoderLayer::new(config.clone(), rng))
                .collect::<Result<_>>()?,
            norm,
            training: true,
        })
    }
    pub fn forward_with_memory(
        &self,
        target: &Tensor,
        memory: &Tensor,
        causal: bool,
    ) -> Result<Tensor> {
        self.forward_masked(
            target,
            memory,
            DecoderMasks {
                causal,
                ..Default::default()
            },
        )
    }
    pub fn forward_masked(
        &self,
        target: &Tensor,
        memory: &Tensor,
        masks: DecoderMasks<'_>,
    ) -> Result<Tensor> {
        let x = self.layers.iter().try_fold(target.clone(), |x, m| {
            m.forward_with_memory(&x, memory, masks)
        })?;
        if let Some(n) = &self.norm {
            n.forward(&x)
        } else {
            Ok(x)
        }
    }
    /// Incremental causal decoding; the same encoder memory must be supplied at
    /// each step. Position embeddings, if used, are managed by the caller.
    pub fn forward_cached_with_memory(
        &self,
        target: &Tensor,
        memory: &Tensor,
        cache: &mut TransformerCache,
    ) -> Result<Tensor> {
        if self.training || target.requires_grad() || memory.requires_grad() {
            return Err(Error::InvalidArgument(
                "cached decoder requires eval mode and untracked inputs".into(),
            ));
        }
        cache.validate(self.layers.len())?;
        crate::no_grad(|| {
            let mut next = cache.clone();
            let mut x = target.clone();
            for (layer, state) in self.layers.iter().zip(&mut next.layers) {
                x = layer.forward_cached_with_memory(
                    &x,
                    memory,
                    state,
                    DecoderMasks {
                        causal: true,
                        ..Default::default()
                    },
                )?;
            }
            if let Some(norm) = &self.norm {
                x = norm.forward(&x)?;
            }
            *cache = next;
            Ok(x)
        })
    }
}
impl Module for TransformerDecoder {
    fn forward_graph(&self) -> Result<Option<super::ForwardGraph<'_>>> {
        if self.layers.iter().any(|layer| !layer.supports_graph()) {
            return Ok(None);
        }
        super::ForwardGraph::build_multi(2, |g, ports| {
            Ok(vec![g.decoder(ports[0], ports[1], self, false)?])
        })
        .map(Some)
    }

    fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        let [target, memory] = inputs else {
            return Err(Error::InvalidArgument(
                "decoder expects target and memory".into(),
            ));
        };
        Ok(vec![self.forward_with_memory(target, memory, false)?])
    }
    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        Err(Error::InvalidArgument(
            "decoder requires explicit memory".into(),
        ))
    }
    transformer_stack_state!();
}

impl<'a> super::ForwardGraph<'a> {
    /// Project Q, K and V using the original parameters and a dynamic sequence length.
    pub fn multihead_attention(
        &mut self,
        query: super::GraphValue,
        key: super::GraphValue,
        value: super::GraphValue,
        layer: &'a MultiheadAttention,
        causal: bool,
    ) -> Result<super::GraphValue> {
        let q = self.apply(query, &layer.q_proj)?;
        let k = self.apply(key, &layer.k_proj)?;
        let v = self.apply(value, &layer.v_proj)?;
        let q = self.split_heads(q, layer.heads)?;
        let k = self.split_heads(k, layer.kv_heads)?;
        let v = self.split_heads(v, layer.kv_heads)?;
        let out = self.attention_node(
            [q, k, v],
            None,
            super::AttentionOptions {
                causal,
                enable_gqa: layer.heads != layer.kv_heads,
                ..Default::default()
            },
            Some(&layer.dropout),
            layer.has_extra_tokens().then_some(layer),
        )?;
        let out = self.merge_heads(out)?;
        self.apply(out, &layer.out_proj)
    }

    fn apply_dropout(
        &mut self,
        x: super::GraphValue,
        layer: &'a Dropout,
    ) -> Result<super::GraphValue> {
        if layer.is_active() {
            self.apply(x, layer)
        } else {
            Ok(x)
        }
    }

    fn feed_forward(
        &mut self,
        input: super::GraphValue,
        one: &'a Linear,
        two: &'a Linear,
        act: TransformerActivation,
        dropout: &'a Dropout,
    ) -> Result<super::GraphValue> {
        let h = self.apply(input, one)?;
        let h = match act {
            TransformerActivation::Relu => self.apply(h, &super::Relu)?,
            TransformerActivation::Gelu => self.apply(h, &super::Gelu)?,
            TransformerActivation::Custom(_) => {
                return Err(Error::InvalidArgument(
                    "custom Transformer activations require eager execution".into(),
                ));
            }
        };
        let h = self.apply_dropout(h, dropout)?;
        self.apply(h, two)
    }

    pub fn encoder_layer(
        &mut self,
        mut x: super::GraphValue,
        layer: &'a TransformerEncoderLayer,
        causal: bool,
    ) -> Result<super::GraphValue> {
        let c = &layer.config;
        if !layer.supports_graph() {
            return Err(Error::InvalidArgument(
                "encoder graphs require a built-in activation".into(),
            ));
        }
        for (i, norm) in [&layer.norm1, &layer.norm2].into_iter().enumerate() {
            let h = if c.norm_first {
                self.apply(x, norm)?
            } else {
                x
            };
            let y = if i == 0 {
                self.multihead_attention(h, h, h, &layer.self_attn, causal)?
            } else {
                self.feed_forward(
                    h,
                    &layer.linear1,
                    &layer.linear2,
                    c.activation,
                    &layer.dropout,
                )?
            };
            let y = self.apply_dropout(y, [&layer.dropout1, &layer.dropout2][i])?;
            x = self.add(x, y)?;
            if !c.norm_first {
                x = self.apply(x, norm)?;
            }
        }
        Ok(x)
    }

    /// Add a decoder with an explicit memory branch and optional causal self-attention.
    pub fn decoder(
        &mut self,
        mut x: super::GraphValue,
        memory: super::GraphValue,
        decoder: &'a TransformerDecoder,
        causal: bool,
    ) -> Result<super::GraphValue> {
        if decoder.layers.iter().any(|layer| !layer.supports_graph()) {
            return Err(Error::InvalidArgument(
                "decoder graphs require a built-in activation".into(),
            ));
        }
        for layer in &decoder.layers {
            x = self.decoder_layer(x, memory, layer, causal)?;
        }
        if let Some(norm) = &decoder.norm {
            x = self.apply(x, norm)?;
        }
        Ok(x)
    }

    /// Append one target-memory decoder layer with optional causal self-attention.
    pub fn decoder_layer(
        &mut self,
        mut x: super::GraphValue,
        memory: super::GraphValue,
        layer: &'a TransformerDecoderLayer,
        causal: bool,
    ) -> Result<super::GraphValue> {
        if !layer.supports_graph() {
            return Err(Error::InvalidArgument(
                "decoder graphs require a built-in activation".into(),
            ));
        }
        let c = &layer.config;
        for (i, norm) in [&layer.norm1, &layer.norm2, &layer.norm3]
            .into_iter()
            .enumerate()
        {
            let h = if c.norm_first {
                self.apply(x, norm)?
            } else {
                x
            };
            let y = match i {
                0 => self.multihead_attention(h, h, h, &layer.self_attn, causal)?,
                1 => self.multihead_attention(h, memory, memory, &layer.cross_attn, false)?,
                _ => self.feed_forward(
                    h,
                    &layer.linear1,
                    &layer.linear2,
                    c.activation,
                    &layer.dropout,
                )?,
            };
            let y = self.apply_dropout(y, &layer.residual[i])?;
            x = self.add(x, y)?;
            if !c.norm_first {
                x = self.apply(x, norm)?;
            }
        }
        Ok(x)
    }
}
