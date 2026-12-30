use super::super::hf::{Weights, field};
use super::*;
use std::path::Path;
use xiyiml_cpu_ann::safetensors::{SafeTensorFile, SafeTensorLimits};

impl Qwen2 {
    /// Load a local HF Qwen2ForCausalLM checkpoint bundled by tools/snn_bridge.py.
    pub fn load_hf(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_hf_with_limits(path, SafeTensorLimits::default())
    }

    /// Override the default SafeTensors size limits for trusted large models.
    pub fn load_hf_with_limits(path: impl AsRef<Path>, limits: SafeTensorLimits) -> Result<Self> {
        let file = SafeTensorFile::open_with_limits(path, limits)?;
        let mut spec = file
            .metadata()
            .get("xiyiml.qwen2.v1")
            .ok_or_else(|| invalid("missing Qwen2 metadata"))?
            .split_ascii_whitespace();
        let cfg = Qwen2Config {
            vocab_size: field(spec.next())?,
            hidden_size: field(spec.next())?,
            intermediate_size: field(spec.next())?,
            layers: field(spec.next())?,
            heads: field(spec.next())?,
            kv_heads: field(spec.next())?,
            rope_theta: field(spec.next())?,
            rms_eps: field(spec.next())?,
            tie_embeddings: field(spec.next())?,
        };
        if spec.next().is_some() {
            return Err(invalid("trailing Qwen2 metadata"));
        }
        Self::from_hf_file(cfg, file)
    }

    /// Direct import of one HF SafeTensors file with an explicit configuration.
    /// Tied embeddings use one stored matrix (no duplicate lm_head.weight).
    pub fn from_hf_file(cfg: Qwen2Config, file: SafeTensorFile) -> Result<Self> {
        cfg.validate()?;
        if cfg
            .layers
            .checked_mul(12)
            .and_then(|n| n.checked_add(2 + usize::from(!cfg.tie_embeddings)))
            != Some(file.tensors().len())
        {
            return Err(invalid("unexpected number of Qwen2 tensors"));
        }
        let d = cfg.hidden_size;
        let mid = cfg.intermediate_size;
        let kv = d / cfg.heads * cfg.kv_heads;
        let mut w = Weights::new(file)?;
        let norm = |w: &mut Weights, name: &str| -> Result<RmsNorm> {
            let mut norm = RmsNorm::new(d, cfg.rms_eps)?;
            norm.weight = w.checked(&format!("{name}.weight"), &[d])?;
            Ok(norm)
        };
        let embedding = Embedding::from_pretrained(
            w.checked("model.embed_tokens.weight", &[cfg.vocab_size, d])?,
            false,
        )?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let base = format!("model.layers.{i}");
            layers.push(Layer {
                input: norm(&mut w, &format!("{base}.input_layernorm"))?,
                post: norm(&mut w, &format!("{base}.post_attention_layernorm"))?,
                query: w.linear(&format!("{base}.self_attn.q_proj"), d, d, true)?,
                key: w.linear(&format!("{base}.self_attn.k_proj"), d, kv, true)?,
                value: w.linear(&format!("{base}.self_attn.v_proj"), d, kv, true)?,
                out: w.linear(&format!("{base}.self_attn.o_proj"), d, d, false)?,
                gate: w.linear(&format!("{base}.mlp.gate_proj"), d, mid, false)?,
                up: w.linear(&format!("{base}.mlp.up_proj"), d, mid, false)?,
                down: w.linear(&format!("{base}.mlp.down_proj"), mid, d, false)?,
            });
        }
        Ok(Self {
            id: next_id(),
            cfg,
            embedding,
            layers,
            norm: norm(&mut w, "model.norm")?,
            head: if cfg.tie_embeddings {
                None
            } else {
                Some(w.linear("lm_head", d, cfg.vocab_size, false)?)
            },
        })
    }
}
