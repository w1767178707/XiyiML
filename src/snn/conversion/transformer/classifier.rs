//! Import two standard Hugging Face encoder classification heads for temporal conversion.
use super::{
    EncoderMasks, StageKind, TemporalGraph,
    hf::{Weights, field},
    invalid,
};
use crate::{
    Result, Tensor,
    nn::{self, Module},
    random::Rng,
};
use std::path::Path;
use xiyiml_cpu_ann::safetensors::{SafeTensorFile, SafeTensorLimits};

#[derive(Debug)]
enum Input {
    Image {
        size: usize,
        projection: nn::Conv2d,
        cls: Tensor,
        positions: Tensor,
    },
    Text {
        pad: i64,
        words: nn::Embedding,
        positions: nn::Embedding,
        token_type: Tensor,
        pool: nn::Linear,
    },
}

/// Offline evaluation and layerwise temporal conversion for standard ViT / RoBERTa classifiers.
#[derive(Debug)]
pub struct HfClassifier {
    input: Input,
    norm: nn::LayerNorm,
    blocks: Vec<nn::TransformerEncoderLayer>,
    head: nn::Linear,
}

fn load_norm(w: &mut Weights, name: &str, d: usize, eps: f64) -> Result<nn::LayerNorm> {
    let weight = w.checked(&format!("{name}.weight"), &[d])?;
    let mut layer = nn::LayerNorm::new(d, eps)?;
    layer.weight = weight;
    layer.bias = w.checked(&format!("{name}.bias"), &[d])?;
    Ok(layer)
}

impl HfClassifier {
    /// Read the file produced by tools/snn_bridge.py::export_hf_classifier.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_limits(path, SafeTensorLimits::default())
    }

    pub fn load_with_limits(path: impl AsRef<Path>, limits: SafeTensorLimits) -> Result<Self> {
        let file = SafeTensorFile::open_with_limits(path, limits)?;
        let metadata = file
            .metadata()
            .get("xiyiml.classifier.v1")
            .ok_or_else(|| invalid("missing HF classifier metadata"))?
            .clone();
        let mut spec = metadata.split_ascii_whitespace();
        let (prefix, vision, extras) = match spec.next() {
            Some("vit") => ("vit", true, 8),
            Some("roberta") => ("roberta", false, 9),
            _ => return Err(invalid("unsupported HF classifier")),
        };
        let d: usize = field(spec.next())?;
        let mid: usize = field(spec.next())?;
        let count: usize = field(spec.next())?;
        let heads: usize = field(spec.next())?;
        let eps: f64 = field(spec.next())?;
        let labels: usize = field(spec.next())?;
        if [d, mid, count, heads, labels].contains(&0)
            || !d.is_multiple_of(heads)
            || !eps.is_finite()
            || eps <= 0.
            || count.checked_mul(16).and_then(|n| n.checked_add(extras))
                != Some(file.tensors().len())
        {
            return Err(invalid("invalid HF classifier config or tensor count"));
        }
        let mut w = Weights::new(file)?;
        let mut rng = Rng::new(0);
        let (input, norm, head) = if vision {
            let size: usize = field(spec.next())?;
            let patch: usize = field(spec.next())?;
            let channels: usize = field(spec.next())?;
            if size == 0 || patch == 0 || channels == 0 || !size.is_multiple_of(patch) {
                return Err(invalid("invalid patch grid"));
            }
            let tokens = (size / patch)
                .checked_pow(2)
                .and_then(|x| x.checked_add(1))
                .ok_or_else(|| invalid("invalid image size"))?;
            let name = "vit.embeddings.patch_embeddings.projection";
            let weight = w.checked(&format!("{name}.weight"), &[d, channels, patch, patch])?;
            let mut projection = nn::Conv2d::new(
                nn::Conv2dConfig {
                    in_channels: channels,
                    out_channels: d,
                    kernel_size: [patch; 2],
                    stride: [patch; 2],
                    ..Default::default()
                },
                &mut rng,
            )?;
            projection.weight = weight;
            projection.bias = Some(w.checked(&format!("{name}.bias"), &[d])?);
            (
                Input::Image {
                    size,
                    projection,
                    cls: w.checked("vit.embeddings.cls_token", &[1, 1, d])?,
                    positions: w.checked("vit.embeddings.position_embeddings", &[1, tokens, d])?,
                },
                load_norm(&mut w, "vit.layernorm", d, eps)?,
                w.linear("classifier", d, labels, true)?,
            )
        } else {
            let vocab: usize = field(spec.next())?;
            let positions: usize = field(spec.next())?;
            let types: usize = field(spec.next())?;
            let pad: usize = field(spec.next())?;
            if types == 0 || pad >= vocab || pad >= positions {
                return Err(invalid("invalid token embedding dimensions"));
            }
            (
                Input::Text {
                    pad: pad as i64,
                    words: nn::Embedding::from_pretrained(
                        w.checked("roberta.embeddings.word_embeddings.weight", &[vocab, d])?,
                        true,
                    )?,
                    positions: nn::Embedding::from_pretrained(
                        w.checked(
                            "roberta.embeddings.position_embeddings.weight",
                            &[positions, d],
                        )?,
                        true,
                    )?,
                    token_type: w
                        .checked(
                            "roberta.embeddings.token_type_embeddings.weight",
                            &[types, d],
                        )?
                        .select(0, 0)?,
                    pool: w.linear("classifier.dense", d, d, true)?,
                },
                load_norm(&mut w, "roberta.embeddings.LayerNorm", d, eps)?,
                w.linear("classifier.out_proj", d, labels, true)?,
            )
        };
        if spec.next().is_some() {
            return Err(invalid("trailing classifier metadata"));
        }
        let cfg = nn::TransformerConfig {
            embed_dim: d,
            heads,
            feedforward_dim: mid,
            dropout: 0.,
            norm_first: vision,
            layer_norm_eps: eps,
            activation: nn::TransformerActivation::Gelu,
        };
        let mut blocks = Vec::with_capacity(count);
        for i in 0..count {
            let path = format!("{prefix}.encoder.layer.{i}");
            let (attn, n1, n2) = if vision {
                ("attention.attention", "layernorm_before", "layernorm_after")
            } else {
                (
                    "attention.self",
                    "attention.output.LayerNorm",
                    "output.LayerNorm",
                )
            };
            let linear1 = w.linear(&format!("{path}.intermediate.dense"), d, mid, true)?;
            let q = w.linear(&format!("{path}.{attn}.query"), d, d, true)?;
            let mut block = nn::TransformerEncoderLayer::new(cfg.clone(), &mut rng)?;
            block.linear1 = linear1;
            block.linear2 = w.linear(&format!("{path}.output.dense"), mid, d, true)?;
            block.norm1 = load_norm(&mut w, &format!("{path}.{n1}"), d, eps)?;
            block.norm2 = load_norm(&mut w, &format!("{path}.{n2}"), d, eps)?;
            block.self_attn.q_proj = q;
            block.self_attn.k_proj = w.linear(&format!("{path}.{attn}.key"), d, d, true)?;
            block.self_attn.v_proj = w.linear(&format!("{path}.{attn}.value"), d, d, true)?;
            block.self_attn.out_proj =
                w.linear(&format!("{path}.attention.output.dense"), d, d, true)?;
            block.eval();
            blocks.push(block);
        }
        Ok(Self {
            input,
            norm,
            blocks,
            head,
        })
    }

    /// Return the floating point temporal input plus an optional blocked-token mask.
    /// Text uses token type zero and derives positions and padding from pad_token_id.
    pub fn prepare(&self, input: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        match &self.input {
            Input::Image {
                size, projection, ..
            } => {
                let [batch, c, h, w] = input.shape()[..] else {
                    return Err(invalid("expected [N,C,H,W]"));
                };
                if batch == 0 || c != projection.config().in_channels || h != *size || w != *size {
                    return Err(invalid("unexpected ViT image shape"));
                }
                Ok((input.clone(), None))
            }
            Input::Text {
                pad,
                words,
                positions,
                token_type,
                ..
            } => {
                let [b, n] = input.shape()[..] else {
                    return Err(invalid("expected [N,S] token ids"));
                };
                if b == 0 || n == 0 {
                    return Err(invalid("empty RoBERTa input"));
                }
                let ids = input.data_i64()?;
                let mut pos = Vec::with_capacity(ids.len());
                let mut mask = Vec::with_capacity(ids.len());
                for row in ids.chunks_exact(n) {
                    let mut p = *pad;
                    for id in row {
                        mask.push(id == pad);
                        pos.push(if id == pad {
                            *pad
                        } else {
                            p += 1;
                            p
                        });
                    }
                    if p == *pad {
                        return Err(invalid("fully padded RoBERTa row"));
                    }
                }
                let x = words
                    .forward(input)?
                    .add(token_type)?
                    .add(&positions.forward(&Tensor::from_i64(pos, [b, n])?)?)?;
                Ok((x, Some(Tensor::from_bool(mask, [b, n])?)))
            }
        }
    }

    /// Trace individual encoder layers for STA, SpikeZIP or exact temporal execution.
    pub fn temporal<'a>(&'a self, padding: Option<&'a Tensor>) -> Result<TemporalGraph<'a>> {
        let mut g = TemporalGraph::new(1)?;
        let x = g.input(0)?;
        let mut x = match &self.input {
            Input::Image {
                projection,
                cls,
                positions,
                ..
            } => {
                if padding.is_some() {
                    return Err(invalid("ViT does not take a padding mask"));
                }
                let patches = g.layer("patches", x, projection)?;
                g.tracked.extend([cls.clone(), positions.clone()]);
                g.apply("embedding", &[patches], StageKind::Other, move |v| {
                    let patches = v[0].flatten_range(2, 3)?.transpose(1, 2)?;
                    let size = patches.shape();
                    let cls = cls.expand(&[size[0], 1, size[2]])?;
                    Tensor::concat(&[cls, patches], 1)?.add(positions)
                })?
            }
            Input::Text { .. } => g.layer("embedding.norm", x, &self.norm)?,
        };
        let masks = EncoderMasks {
            padding,
            ..Default::default()
        };
        for (i, block) in self.blocks.iter().enumerate() {
            x = g.trace_encoder_layer(&format!("encoder.{i}"), x, block, masks)?;
        }
        if matches!(self.input, Input::Image { .. }) {
            x = g.layer("norm", x, &self.norm)?;
        }
        let mut x = g.apply("cls", &[x], StageKind::Other, |v| v[0].select(1, 0))?;
        if let Input::Text { pool, .. } = &self.input {
            let h = g.layer("dense", x, pool)?;
            x = g.apply("activation", &[h], StageKind::Other, |v| v[0].tanh())?;
        }
        g.layer("classifier", x, &self.head)?;
        Ok(g)
    }

    pub fn logits(&self, input: &Tensor) -> Result<Tensor> {
        let (x, padding) = self.prepare(input)?;
        self.temporal(padding.as_ref())?.dense(&[x])
    }
}
