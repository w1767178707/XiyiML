//! Offline layerwise Qwen2 conversion. Weights use the standard causal-LM names.
mod calibration;
mod hf;

use super::{invalid, next_id, validate};
use crate::{
    DType, Result, Tensor,
    nn::{
        self, Embedding, Linear, Module, RmsNorm,
        functional::{RotaryLayout, rotary_embedding},
    },
    no_grad,
    random::Rng,
};
pub use calibration::{Qwen2Calibration, Qwen2CalibrationConfig};

#[derive(Debug, Clone, Copy)]
pub struct Qwen2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub rope_theta: f64,
    pub rms_eps: f64,
    pub tie_embeddings: bool,
}

#[derive(Debug)]
struct Layer {
    input: RmsNorm,
    post: RmsNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

#[derive(Debug)]
pub struct Qwen2 {
    id: usize,
    cfg: Qwen2Config,
    embedding: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    head: Option<Linear>,
}

#[derive(Debug, Copy, Clone, Default)]
pub enum Qwen2Encoding<'a> {
    #[default]
    ExactTd,
    SignedIf(&'a Qwen2Calibration),
    QcfsSg(&'a Qwen2Calibration),
}
impl Qwen2Encoding<'_> {
    fn key(self) -> (usize, bool) {
        match self {
            Self::ExactTd => (0, false),
            Self::SignedIf(c) => (c.id, false),
            Self::QcfsSg(c) => (c.id, true),
        }
    }
    fn encode(self, index: usize, x: &Tensor, valid: &Tensor) -> Result<Tensor> {
        match self {
            Self::ExactTd => Ok(x.clone()),
            Self::SignedIf(c) => c.encoders[index]
                .encode_with_mask(&x.select(0, -1)?, Some(valid))?
                .cumsum(0),
            Self::QcfsSg(c) => c.encoders[index]
                .reconstruct(&x.select(0, 0)?)?
                .unsqueeze(0),
        }
    }
}

/// Inference cache. Keys and values are the final cumulative KV states, without a time axis.
#[derive(Debug, Clone, Default)]
pub struct Qwen2Cache {
    model: usize,
    versions: Vec<u64>,
    mode: (usize, bool),
    keep: Option<Tensor>,
    entries: Vec<(Tensor, Tensor)>,
}
impl Qwen2Cache {
    pub fn tokens(&self) -> usize {
        self.keep.as_ref().map_or(0, |k| k.shape()[1])
    }
    pub fn clear(&mut self) {
        *self = Self::default();
    }
    pub fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        let Some(mask) = &self.keep else {
            return Err(invalid("empty cache"));
        };
        if indices.is_empty() || indices.iter().any(|&i| i >= mask.shape()[0]) {
            return Err(invalid("invalid cache indices"));
        }
        let keep = mask.index_select(0, indices)?;
        let entries = self
            .entries
            .iter()
            .map(|(k, v)| Ok((k.index_select(0, indices)?, v.index_select(0, indices)?)))
            .collect::<Result<Vec<_>>>()?;
        self.entries = entries;
        self.keep = Some(keep);
        Ok(())
    }
}

fn project(x: &Tensor, heads: usize) -> Result<Tensor> {
    let [t, b, n, d] = x.shape()[..] else {
        return Err(invalid("expected [T,B,S,D]"));
    };
    x.reshape(&[t, b, n, heads, d / heads])?.transpose(2, 3)
}
fn merge(x: &Tensor) -> Result<Tensor> {
    let d = x.shape();
    x.transpose(2, 3)?.reshape(&[d[0], d[1], d[3], d[2] * d[4]])
}

impl Qwen2Config {
    fn validate(self) -> Result<()> {
        let cfg = self;
        let d = cfg.hidden_size;
        if cfg.vocab_size == 0
            || cfg.intermediate_size == 0
            || !cfg.rms_eps.is_finite()
            || cfg.rms_eps <= 0.
            || cfg.layers == 0
            || cfg.layers > isize::MAX as usize / size_of::<Layer>()
            || d == 0
            || cfg.heads == 0
            || cfg.kv_heads == 0
            || !d.is_multiple_of(cfg.heads)
            || !(d / cfg.heads).is_multiple_of(2)
            || !cfg.heads.is_multiple_of(cfg.kv_heads)
            || !cfg.rope_theta.is_finite()
            || cfg.rope_theta <= 0.
        {
            return Err(invalid(
                "invalid Qwen2 dimensions, RMS epsilon or RoPE base",
            ));
        }
        Ok(())
    }
}

impl Qwen2 {
    pub fn new(cfg: Qwen2Config, rng: &mut Rng) -> Result<Self> {
        cfg.validate()?;
        let d = cfg.hidden_size;
        let kv = d / cfg.heads * cfg.kv_heads;
        let mid = cfg.intermediate_size;
        let embedding = Embedding::new(cfg.vocab_size, d, rng)?;
        let norm = || RmsNorm::new(d, cfg.rms_eps);
        let mut layers = Vec::new();
        for _ in 0..cfg.layers {
            layers.push(Layer {
                input: norm()?,
                post: norm()?,
                query: Linear::new(d, d, true, rng)?,
                key: Linear::new(d, kv, true, rng)?,
                value: Linear::new(d, kv, true, rng)?,
                out: Linear::new(d, d, false, rng)?,
                gate: Linear::new(d, mid, false, rng)?,
                up: Linear::new(d, mid, false, rng)?,
                down: Linear::new(mid, d, false, rng)?,
            })
        }
        let head = if cfg.tie_embeddings {
            None
        } else {
            Some(Linear::new(d, cfg.vocab_size, false, rng)?)
        };
        Ok(Self {
            id: next_id(),
            cfg,
            embedding,
            layers,
            norm: norm()?,
            head,
        })
    }
    pub fn config(&self) -> Qwen2Config {
        self.cfg
    }

    /// `ids` and `keep` describe only the current chunk. True denotes a valid token.
    /// Cache updates are transactional and disable gradient tracking.
    pub fn logits(
        &self,
        ids: &Tensor,
        keep: Option<&Tensor>,
        mode: Qwen2Encoding<'_>,
        cache: Option<&mut Qwen2Cache>,
    ) -> Result<Tensor> {
        let inference = matches!(mode, Qwen2Encoding::SignedIf(_)) || cache.is_some();
        let run = || self.execute(ids, keep, mode, cache, |_, _, _| Ok(()));
        if inference { no_grad(run) } else { run() }
    }

    fn execute(
        &self,
        ids: &Tensor,
        mask: Option<&Tensor>,
        mode: Qwen2Encoding<'_>,
        cache: Option<&mut Qwen2Cache>,
        mut observe: impl FnMut(usize, &Tensor, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let [b, n] = ids.shape()[..] else {
            return Err(invalid("expected [batch,tokens]"));
        };
        if b == 0 || n == 0 || ids.dtype() != DType::I64 {
            return Err(invalid("expected nonempty I64 token IDs"));
        }
        if let Qwen2Encoding::QcfsSg(c) | Qwen2Encoding::SignedIf(c) = mode
            && c.widths != self.widths()
        {
            return Err(invalid("calibration does not match Qwen2 configuration"));
        }
        let valid = match mask {
            Some(m) if m.dtype() == DType::Bool && m.shape() == [b, n] => m.copy(),
            Some(_) => return Err(invalid("expected a boolean mask matching token IDs")),
            None => Tensor::from_bool(vec![true; b * n], [b, n])?,
        };
        if !valid.data_bool()?.iter().any(|&x| x) {
            return Err(invalid("empty token mask"));
        }
        let previous = cache.as_deref().filter(|s| s.keep.is_some());
        let versions = if cache.is_some() {
            self.parameters()
                .iter()
                .map(Tensor::version)
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let (past, keep) = if let Some(c) = previous {
            let prefix = c.keep.as_ref().expect("populated cache");
            if c.model != self.id
                || c.mode != mode.key()
                || c.versions != versions
                || prefix.shape()[0] != b
            {
                return Err(invalid("stale or incompatible KV cache"));
            }
            (
                c.tokens(),
                Tensor::concat(&[prefix.clone(), valid.clone()], 1)?,
            )
        } else {
            (0, valid.clone())
        };
        let cfg = self.cfg;
        let head_dim = cfg.hidden_size / cfg.heads;
        let mut pos = Vec::new();
        for row in keep.data_bool()?.chunks_exact(past + n) {
            let mut count = 0;
            for (i, &on) in row.iter().enumerate() {
                if i >= past {
                    pos.push(if on { count } else { 0 })
                }
                if on {
                    count += 1
                }
            }
        }
        let embedding = self.embedding.forward(ids)?;
        let dtype = embedding.dtype();
        let mut sin = Vec::new();
        let mut cos = Vec::new();
        let frequencies = (0..head_dim / 2)
            .map(|j| cfg.rope_theta.powf(-(2. * j as f64) / head_dim as f64))
            .collect::<Vec<_>>();
        for i in pos {
            for omega in &frequencies {
                let (s, c) = (i as f64 * omega).sin_cos();
                sin.push(s);
                cos.push(c);
            }
        }
        let dims = [b, 1, n, head_dim / 2];
        let cos = Tensor::new_with_dtype(cos, dims, dtype)?;
        let sin = Tensor::new_with_dtype(sin, dims, dtype)?;
        let rotate =
            |x: &Tensor, h| rotary_embedding(&project(x, h)?, &cos, &sin, RotaryLayout::SplitHalf);
        let mut encode = |index, x: &Tensor| {
            observe(index, x, &valid)?;
            mode.encode(index, x, &valid)
        };
        // Exact and surrogate encodings have no increments after the first frame.
        let mut hidden = encode(0, &embedding.unsqueeze(0)?)?;
        let allowed = keep.reshape(&[b, 1, 1, past + n])?;
        let mut options = nn::AttentionOptions::causal_lower_right(n, past + n)?;
        options.enable_gqa = cfg.heads != cfg.kv_heads;
        let mut entries = Vec::new();
        let acc = if dtype == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        for (i, l) in self.layers.iter().enumerate() {
            let h = l.input.forward(&hidden)?;
            let q = merge(&rotate(&l.query.forward(&h)?, cfg.heads)?)?;
            let k = merge(&rotate(&l.key.forward(&h)?, cfg.kv_heads)?)?;
            let q = project(&encode(1 + 4 * i, &q)?, cfg.heads)?;
            let k = project(&encode(2 + 4 * i, &k)?, cfg.kv_heads)?;
            let v = project(&encode(3 + 4 * i, &l.value.forward(&h)?)?, cfg.kv_heads)?;
            let blend = |x: Tensor, old: Option<&Tensor>| -> Result<Tensor> {
                match old {
                    None => Ok(x),
                    Some(saved) => {
                        let mut size = saved.shape();
                        size.insert(0, x.shape()[0]);
                        Tensor::concat(&[saved.unsqueeze(0)?.expand(&size)?, x], 3)
                    }
                }
            };
            let k = blend(k, previous.map(|p| &p.entries[i].0))?;
            let v = blend(v, previous.map(|p| &p.entries[i].1))?;
            if cache.is_some() {
                entries.push((k.select(0, -1)?.copy(), v.select(0, -1)?.copy()))
            }
            let attended = nn::scaled_dot_product_attention_with_options(
                &q.to_dtype(acc)?,
                &k.to_dtype(acc)?,
                &v.to_dtype(acc)?,
                Some(&allowed),
                options,
                None,
            )?;
            hidden = hidden.add(&l.out.forward(&merge(&attended.to_dtype(dtype)?)?)?)?;
            let h = l.post.forward(&hidden)?;
            let mid = l.gate.forward(&h)?.silu()?.mul(&l.up.forward(&h)?)?;
            hidden = hidden.add(&l.down.forward(&encode(4 + 4 * i, &mid)?)?)?;
        }
        let h = self.norm.forward(&hidden.select(0, -1)?)?;
        let weight = self
            .head
            .as_ref()
            .map_or(&self.embedding.weight, |l| &l.weight);
        let logits = h
            .to_dtype(acc)?
            .matmul(&weight.to_dtype(acc)?.transpose(0, 1)?)?;
        validate(&logits)?;
        if let Some(save) = cache {
            *save = Qwen2Cache {
                model: self.id,
                versions,
                mode: mode.key(),
                keep: Some(keep),
                entries,
            }
        }
        Ok(logits)
    }

    /// Greedy generation including the original prompt. Use left padding and a matching keep mask.
    pub fn generate(
        &self,
        ids: &Tensor,
        mask: Option<&Tensor>,
        mode: Qwen2Encoding<'_>,
        new_tokens: usize,
    ) -> Result<Tensor> {
        let mut cache = Qwen2Cache::default();
        let mut logits = self.logits(ids, mask, mode, Some(&mut cache))?;
        if let Some(m) = mask
            && m.select(1, -1)?.data_bool()?.contains(&false)
        {
            return Err(invalid("generation requires a valid final token"));
        }
        let mut out = vec![ids.clone()];
        for i in 0..new_tokens {
            let next = logits
                .select(1, -1)?
                .argmax(1)?
                .into_iter()
                .map(|x| x as i64)
                .collect::<Vec<_>>();
            let next = Tensor::from_i64(next, [ids.shape()[0], 1])?;
            if i + 1 < new_tokens {
                logits = self.logits(&next, None, mode, Some(&mut cache))?;
            }
            out.push(next);
        }
        Tensor::concat(&out, 1)
    }
}

impl Module for Qwen2 {
    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        self.logits(ids, None, Qwen2Encoding::ExactTd, None)
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        let mut out: Vec<(String, &dyn Module)> =
            vec![("model.embed_tokens".into(), &self.embedding)];
        for (i, l) in self.layers.iter().enumerate() {
            let parts: [(&str, &dyn Module); 9] = [
                ("input_layernorm", &l.input),
                ("post_attention_layernorm", &l.post),
                ("self_attn.q_proj", &l.query),
                ("self_attn.k_proj", &l.key),
                ("self_attn.v_proj", &l.value),
                ("self_attn.o_proj", &l.out),
                ("mlp.gate_proj", &l.gate),
                ("mlp.up_proj", &l.up),
                ("mlp.down_proj", &l.down),
            ];
            for (name, layer) in parts {
                out.push((format!("model.layers.{i}.{name}"), layer))
            }
        }
        out.push(("model.norm".into(), &self.norm));
        if let Some(head) = &self.head {
            out.push(("lm_head".into(), head))
        }
        out
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_children()
            .into_iter()
            .flat_map(|(name, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(k, v)| (format!("{name}.{k}"), v))
            })
            .collect()
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
}
