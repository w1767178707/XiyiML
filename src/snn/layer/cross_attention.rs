use super::{Module, Result, Rng, Tensor, invalid};
use crate::{
    nn::{ForwardGraph, GraphValue, Linear},
    snn::{
        SpikingLayer,
        models::{Cell, attention_graph},
    },
};

/// Multi-head spike attention without softmax. The defaults follow the
/// Spikformer scale and readout threshold used by `snn::models`.
#[derive(Debug, Clone, Copy)]
pub struct SpikingCrossAttentionConfig {
    /// Query, projected and output width.
    pub embed_dim: usize,
    /// Input width of the key/value stream.
    pub memory_dim: usize,
    pub heads: usize,
    pub bias: bool,
    pub scale: f64,
    /// Each projection gets a separate neuron, including its own PLIF parameter.
    pub cell: Cell,
    /// Applied to the scaled interaction before the output projection.
    pub attention_cell: Cell,
}

impl SpikingCrossAttentionConfig {
    pub fn new(embed_dim: usize, heads: usize) -> Self {
        let mut attention_cell = Cell::default();
        attention_cell.config.threshold = 0.5;
        Self {
            embed_dim,
            memory_dim: embed_dim,
            heads,
            bias: true,
            scale: 0.125,
            cell: Cell::default(),
            attention_cell,
        }
    }
}

/// Trainable spike-based cross-attention on batch-first token sequences.
///
/// Query is `[B,T,Lq,D]`, memory is `[B,T,Lkv,C]`. Each call starts fresh.
/// Spiking dynamics run along T independently per token. At each time and
/// head, `Q (Kᵀ V)` uses a head-width-square intermediate instead of an
/// `Lq × Lkv` score matrix. Batch and time axes broadcast at the contraction
/// after spiking. The final linear projection produces analog features.
///
/// Pass query and memory to [Self::forward_cross] or [Module::forward_multi].
/// The same two-input graph runs through `gpu.accelerate(&layer)` on GPU.
/// Use [Self::append] for a branch of a larger model. The CPU convenience
/// [Module::forward] reuses the same stream and needs equal input widths.
#[derive(Debug)]
pub struct SpikingCrossAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    q_spike: SpikingLayer,
    k_spike: SpikingLayer,
    v_spike: SpikingLayer,
    attn_spike: SpikingLayer,
    heads: usize,
    scale: f64,
}

impl SpikingCrossAttention {
    pub fn new(embed_dim: usize, heads: usize, rng: &mut Rng) -> Result<Self> {
        Self::with_config(SpikingCrossAttentionConfig::new(embed_dim, heads), rng)
    }

    pub fn with_config(c: SpikingCrossAttentionConfig, rng: &mut Rng) -> Result<Self> {
        let d = c.embed_dim;
        if d == 0 || c.memory_dim == 0 || c.heads == 0 || !d.is_multiple_of(c.heads) {
            return Err(invalid(
                "spiking attention needs positive widths and a head count dividing embed_dim",
            ));
        }
        if !c.scale.is_finite() {
            return Err(invalid("spiking attention needs a finite scale"));
        }
        Ok(Self {
            q_spike: c.cell.layer()?,
            k_spike: c.cell.layer()?,
            v_spike: c.cell.layer()?,
            attn_spike: c.attention_cell.layer()?,
            q_proj: Linear::new(d, d, c.bias, rng)?,
            k_proj: Linear::new(c.memory_dim, d, c.bias, rng)?,
            v_proj: Linear::new(c.memory_dim, d, c.bias, rng)?,
            out_proj: Linear::new(d, d, c.bias, rng)?,
            heads: c.heads,
            scale: c.scale,
        })
    }

    /// The graph borrows the registered parameters and accepts dynamic token lengths.
    pub fn graph(&self) -> Result<ForwardGraph<'_>> {
        ForwardGraph::build_multi(2, |g, x| Ok(vec![self.append(g, x[0], x[1], "")?]))
    }

    pub fn forward_cross(&self, query: &Tensor, memory: &Tensor) -> Result<Tensor> {
        let mut outputs = self.graph()?.forward_multi(&[query, memory])?;
        Ok(outputs.swap_remove(0))
    }

    /// Add this block to a user graph. Supply a unique checkpoint prefix
    /// such as `"decoder_"` for each invocation in the same graph.
    pub fn append<'a>(
        &'a self,
        g: &mut ForwardGraph<'a>,
        query: GraphValue,
        memory: GraphValue,
        prefix: &str,
    ) -> Result<GraphValue> {
        let query = g.expect_rank(query, 4)?;
        let memory = g.expect_rank(memory, 4)?;
        let mut project = |x, name, layer: &'a Linear, cell: &'a SpikingLayer| {
            let x = g.apply_named(x, format!("{prefix}{name}_proj"), layer)?;
            g.apply_named(x, format!("{prefix}{name}_spike"), cell)
        };
        let q = project(query, "q", &self.q_proj, &self.q_spike)?;
        let k = project(memory, "k", &self.k_proj, &self.k_spike)?;
        let v = project(memory, "v", &self.v_proj, &self.v_spike)?;
        let scaled = attention_graph(g, q, k, v, self.heads, self.scale)?;
        let spikes = g.apply_named(scaled, format!("{prefix}attn_spike"), &self.attn_spike)?;
        g.apply_named(spikes, format!("{prefix}out_proj"), &self.out_proj)
    }
}

impl Module for SpikingCrossAttention {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_cross(x, x)
    }

    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        self.graph().map(Some)
    }

    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("q_proj".into(), &self.q_proj),
            ("q_spike".into(), &self.q_spike),
            ("k_proj".into(), &self.k_proj),
            ("k_spike".into(), &self.k_spike),
            ("v_proj".into(), &self.v_proj),
            ("v_spike".into(), &self.v_spike),
            ("attn_spike".into(), &self.attn_spike),
            ("out_proj".into(), &self.out_proj),
        ]
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.named_children()
            .into_iter()
            .flat_map(|(_, m)| m.parameters())
            .collect()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_children()
            .into_iter()
            .flat_map(|(path, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(n, t)| (format!("{path}.{n}"), t))
            })
            .collect()
    }
}
