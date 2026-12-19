use super::*;

/// The projections arrive as [B,T,L,C]; L can differ between Q and K/V.
pub(crate) fn attention_graph(
    g: &mut nn::ForwardGraph<'_>,
    q: nn::GraphValue,
    k: nn::GraphValue,
    v: nn::GraphValue,
    heads: usize,
    scale: f64,
) -> Result<nn::GraphValue> {
    let q = g.split_heads(q, heads)?;
    let k = g.split_heads(k, heads)?;
    let v = g.split_heads(v, heads)?;
    let kt = g.transpose(k, 3, 4)?;
    let kv = g.matmul(kt, v)?;
    let interaction = g.matmul(q, kv)?;
    let merged = g.merge_heads(interaction)?;
    g.affine(merged, scale, 0.)
}

/// Evaluate `(V Kᵀ) Q` for `[batch,time,3*channels,tokens]` in Q,K,V order.
/// The intermediate matrix is head_dim squared, independent of token count.
pub fn spike_attention(qkv: &Tensor, heads: usize, scale: f64) -> Result<Tensor> {
    let shape = qkv.shape();
    let [b, t, channels, l] = *shape.as_array::<4>().ok_or_else(invalid)?;
    let groups = product(&[3, heads])?;
    if shape.contains(&0)
        || !channels.is_multiple_of(groups)
        || !scale.is_finite()
        || !qkv.dtype().is_floating()
    {
        return Err(invalid());
    }
    let d = channels / groups;
    let flat = product(&[b, t, heads])?;
    let parts = qkv.reshape(&[b * t, 3, heads * d * l])?;
    let split = |index| parts.select(1, index)?.reshape(&[flat, d, l]);
    let q = split(0)?;
    let k = split(1)?;
    let v = split(2)?;
    v.bmm(&k.transpose(1, 2)?)?
        .bmm(&q)?
        .scale(scale)?
        .reshape(&[b, t, heads * d, l])
}

#[derive(Debug)]
pub(super) struct Attention {
    pub(super) heads: usize,
    pub(super) scale: f64,
}
impl Module for Attention {
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        nn::ForwardGraph::build(|g, x| {
            let x = g.expect_rank(x, 4)?;
            let x = g.transpose(x, 2, 3)?;
            let qkv = g.split_heads(x, 3)?;
            let q = g.select(qkv, 2, 0)?;
            let k = g.select(qkv, 2, 1)?;
            let v = g.select(qkv, 2, 2)?;
            let y = attention_graph(g, q, k, v, self.heads, self.scale)?;
            g.transpose(y, 2, 3)
        })
        .map(Some)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        spike_attention(x, self.heads, self.scale)
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

fn project(i: usize, o: usize, cell: Cell, rng: &mut Rng) -> Result<Sequential> {
    let mut cfg = nn::ConvNdConfig::new(i, o, [1]);
    cfg.bias = false;
    Ok(Sequential::new()
        .add(SeqToAnn::new(nn::Conv1d::new(cfg, rng)?))
        .add(SeqToAnn::new(nn::BatchNorm1d::new(o, 1e-5, 0.1)?))
        .add(cell.layer()?))
}

/// Spikformer multi-head self-attention on `[batch,time,channels,tokens]`.
pub fn spiking_self_attention(
    dim: usize,
    heads: usize,
    cell: Cell,
    attention_threshold: f64,
    rng: &mut Rng,
) -> Result<Sequential> {
    if heads == 0 || !dim.is_multiple_of(heads) || !attention_threshold.is_finite() {
        return Err(invalid());
    }
    let qkv = product(&[dim, 3])?;
    let mut attention = cell;
    attention.config.threshold = attention_threshold;
    Sequential::new()
        .add_named("qkv", project(dim, qkv, cell, rng)?)?
        .add(Attention {
            heads,
            scale: 0.125,
        })
        .add(attention.layer()?)
        .add_named("projection", project(dim, dim, cell, rng)?)
}
#[derive(Debug)]
struct MeanTokens;
impl Module for MeanTokens {
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        nn::ForwardGraph::build(|g, x| g.mean_dim(x, -1, false)).map(Some)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mean_dim(-1, false)
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpikformerConfig {
    pub in_channels: usize,
    pub classes: usize,
    pub patch_size: usize,
    pub dim: usize,
    pub heads: usize,
    pub depth: usize,
    pub mlp_ratio: usize,
    pub cell: Cell,
    pub attention_threshold: f64,
    pub readout: Readout,
}
impl Default for SpikformerConfig {
    fn default() -> Self {
        Self {
            in_channels: 3,
            classes: 10,
            patch_size: 4,
            dim: 384,
            heads: 12,
            depth: 4,
            mlp_ratio: 4,
            cell: Cell::default(),
            attention_threshold: 0.5,
            readout: Readout::Mean,
        }
    }
}
impl SpikformerConfig {
    pub fn build(self, rng: &mut Rng) -> Result<Sequential> {
        let d = self.dim;
        if d < 8
            || self.heads == 0
            || !d.is_multiple_of(self.heads)
            || self.depth == 0
            || !matches!(self.patch_size, 4 | 16)
            || !self.attention_threshold.is_finite()
        {
            return Err(invalid());
        }
        let hidden = product(&[d, self.mlp_ratio])?;
        product(&[self.depth, d, hidden])?;
        product(&[self.classes, d])?;
        let mut input = self.in_channels;
        let mut net = Sequential::new().add(ImageInput {
            channels: input,
            side: None,
            minimum: 1,
        });
        for (stage, out) in [d / 8, d / 4, d / 2, d].into_iter().enumerate() {
            net.push(conv(input, out, 3, 1, false, rng)?)
                .push(norm(out)?);
            if self.patch_size == 16 || stage >= 2 {
                net.push(pool(3)?);
            }
            net.push(self.cell.layer()?);
            input = out;
        }
        let position = Sequential::new()
            .add(conv(d, d, 3, 1, false, rng)?)
            .add(norm(d)?)
            .add(self.cell.layer()?);
        net.push(nn::Residual { branch: position })
            .push(nn::Flatten::new(3));
        for i in 0..self.depth {
            let attn =
                spiking_self_attention(d, self.heads, self.cell, self.attention_threshold, rng)?;
            let mlp = Sequential::new()
                .add(project(d, hidden, self.cell, rng)?)
                .add(project(hidden, d, self.cell, rng)?);
            net.push_named(format!("attention{i}"), nn::Residual { branch: attn })?;
            net.push_named(format!("mlp{i}"), nn::Residual { branch: mlp })?;
        }
        initialize(
            net.add(MeanTokens)
                .add(nn::Linear::new(d, self.classes, true, rng)?)
                .add(self.readout),
            Initialization::Spikformer,
            rng,
        )
    }
}
