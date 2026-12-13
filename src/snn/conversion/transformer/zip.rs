use super::{Encoder, StageKind, Stbif, TemporalGraph, check_eval, invalid, next_id};
use crate::{Result, Tensor, nn::MultiheadAttention};

/// One bounded ternary quantizer, including the calibrated step amplitude.
#[derive(Debug, Clone, Copy)]
pub struct SpikeZipThreshold {
    pub threshold: f64,
    pub levels: usize,
    pub symmetric: bool,
}
#[derive(Debug, Clone, Copy)]
pub struct SpikeZipAttention {
    pub query: SpikeZipThreshold,
    pub key: SpikeZipThreshold,
    pub value: SpikeZipThreshold,
    pub scores: SpikeZipThreshold,
    pub context: SpikeZipThreshold,
    pub projection: Option<SpikeZipThreshold>,
    pub bias_steps: usize,
    pub softmax: bool,
}

pub(super) struct Context {
    heads: usize,
    kv: usize,
    logits: usize,
    value: usize,
}
impl Context {
    // Normalize *before* multiplication. Reordering changes STBIF decisions at ties.
    pub(super) fn increment(
        &self,
        now: &[super::Encoded],
        previous: Option<&super::TemporalState>,
    ) -> Result<Tensor> {
        let a = &now[self.logits].encoded;
        let v = &now[self.value].encoded;
        let da = super::delta(a, previous.map(|p| &p.history[self.logits].encoded))?;
        let dv = super::delta(v, previous.map(|p| &p.history[self.value].encoded))?;
        let v = heads(v, self.kv, self.heads)?;
        let dv = heads(&dv, self.kv, self.heads)?;
        let len = Tensor::new_with_dtype(vec![v.shape()[2] as f64], [], v.dtype())?;
        let a = a.div(&len)?;
        let da = da.div(&len)?;
        a.matmul(&dv)?.add(&da.matmul(&v)?)?.sub(&da.matmul(&dv)?)
    }
}

fn heads(x: &Tensor, heads: usize, target: usize) -> Result<Tensor> {
    let [b, n, d] = x.shape()[..] else {
        return Err(invalid("expected [batch,tokens,channels]"));
    };
    if !d.is_multiple_of(heads) {
        return Err(invalid("invalid attention width"));
    }
    let y = x.reshape(&[b, n, heads, d / heads])?.transpose(1, 2)?;
    if heads == target {
        return Ok(y);
    }
    y.unsqueeze(2)?
        .expand(&[b, heads, target / heads, n, d / heads])?
        .reshape(&[b, target, n, d / heads])
}

impl<'a> TemporalGraph<'a> {
    /// Assign bounded ternary encoders by stage name. Spread ordinary affine bias over
    /// the first `bias_steps` increments, including across chunk boundaries.
    pub fn spike_zip(
        mut self,
        thresholds: &[(&str, SpikeZipThreshold)],
        bias_steps: usize,
    ) -> Result<Self> {
        if self.emitted != 0 || self.inference_only || thresholds.is_empty() || bias_steps == 0 {
            return Err(invalid("invalid SpikeZIP settings"));
        }
        for (name, v) in thresholds {
            let stage = self
                .stages
                .iter_mut()
                .find(|s| s.name == *name)
                .ok_or_else(|| invalid("SpikeZIP target missing"))?;
            if stage.encode.is_some() {
                return Err(invalid("duplicate SpikeZIP target"));
            }
            stage.encode = Some(Encoder::Zip(Stbif::new(
                v.threshold,
                v.levels,
                v.symmetric,
            )?));
            self.emitted += 1;
        }
        self.id = next_id();
        self.calibrated = self.tracked.iter().map(Tensor::version).collect();
        self.bias_steps = Some(bias_steps);
        self.inference_only = true;
        Ok(self)
    }
    /// Self-attention with quantized Q, K, V, probabilities and contexts.
    /// Supplying a projection threshold enables the ViT output projection.
    /// `mask` is an additive logit mask broadcastable to `[B,H,L,L]`.
    pub fn spike_zip_attention(
        model: &'a MultiheadAttention,
        config: SpikeZipAttention,
        mask: Option<&'a Tensor>,
    ) -> Result<Self> {
        check_eval(model)?;
        let mut graph = Self::new(1)?;
        let input = graph.input(0)?;
        if let Some(m) = mask {
            graph.tracked.push(m.clone());
        }
        let q = graph.layer("query", input, &model.q_proj)?;
        let k = graph.layer("key", input, &model.k_proj)?;
        let v = graph.layer("value", input, &model.v_proj)?;
        let n = model.num_heads();
        let kv = model.num_kv_heads();
        let softmax = config.softmax;
        if mask.is_some_and(|m| !m.dtype().is_floating()) || (!softmax && mask.is_some()) {
            return Err(invalid("SpikeZIP additive mask requires softmax"));
        }
        let logits = graph.apply("scores", &[q, k], StageKind::Other, move |s| {
            let q = heads(&s[0], n, n)?;
            let k = heads(&s[1], kv, n)?;
            let l = q
                .matmul(&k.transpose(2, 3)?)?
                .scale(1. / (q.shape()[3] as f64).sqrt())?;
            let masked = if let Some(m) = mask {
                let y = l.add(m)?;
                if y.shape() != l.shape() || y.dtype() != l.dtype() {
                    return Err(invalid("incompatible SpikeZIP mask"));
                }
                y
            } else {
                l
            };
            if softmax {
                masked.softmax(3)
            } else {
                Ok(masked)
            }
        })?;
        let context = graph.apply("context", &[logits, v], StageKind::Other, move |s| {
            let v = heads(&s[1], kv, n)?;
            let y = s[0].matmul(&v)?;
            if softmax {
                Ok(y)
            } else {
                y.scale(1. / (v.shape()[2] as f64))
            }
        })?;
        if !softmax {
            graph.stages.last_mut().expect("context").context = Some(Context {
                heads: n,
                kv,
                logits: logits.index - 1,
                value: v.index - 1,
            });
        }
        let y = graph.apply("merge", &[context], StageKind::Other, |s| {
            let d = s[0].shape();
            s[0].transpose(1, 2)?.reshape(&[d[0], d[2], d[1] * d[3]])
        })?;
        let mut targets = vec![
            ("query", config.query),
            ("key", config.key),
            ("value", config.value),
            ("scores", config.scores),
            ("context", config.context),
        ];
        if let Some(v) = config.projection {
            graph.layer("projection", y, &model.out_proj)?;
            targets.push(("projection", v));
        }
        graph.spike_zip(&targets, config.bias_steps)
    }
}
