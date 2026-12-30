use super::super::Surrogate;
use super::*;
use crate::snn::layer::SequenceSteps;
mod dhs;
mod formers;
pub use dhs::{DgsControl, DgsDirection, FixedSpikeDhs, SpikeDhs, SpikeDhsConfig, SpikeDhsGraph};
mod snas;
pub use formers::{MaxFormerConfig, QkFormerConfig, SpikeDrivenTransformerConfig};
pub use snas::{SnasCellConfig, SnasNetConfig};

#[derive(Debug)]
struct Input {
    channels: usize,
    steps: SequenceSteps,
    size: Option<[usize; 2]>,
}
impl Module for Input {
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        nn::ForwardGraph::build(|g, x| {
            let x = g.ensure_sequence(x, 4, self.steps.get())?;
            let x = g.expect_dim(x, 2, self.channels, Some(self.channels))?;
            if let Some([h, w]) = self.size {
                let x = g.expect_dim(x, 1, self.steps.get(), Some(self.steps.get()))?;
                let x = g.expect_dim(x, 3, h, Some(h))?;
                g.expect_dim(x, 4, w, Some(w))
            } else {
                Ok(x)
            }
        })
        .map(Some)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = if x.ndim() == 4 {
            static_frames(x, self.steps.get())?
        } else {
            x.clone()
        };
        let dims = x.shape();
        if dims.len() != 5
            || dims.contains(&0)
            || dims[2] != self.channels
            || !x.dtype().is_floating()
            || self
                .size
                .is_some_and(|hw| dims[3..] != hw || dims[1] != self.steps.get())
        {
            return Err(Error::InvalidShape("vision input must match configured [batch,time,channels,height,width] or [batch,channels,height,width]".into()));
        }
        Ok(x)
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}
fn input(channels: usize, steps: usize, size: Option<[usize; 2]>) -> Result<Sequential> {
    product(&[channels, steps])?;
    Sequential::new().add_named(
        "input",
        Input {
            channels,
            steps: SequenceSteps::new(steps)?,
            size,
        },
    )
}

#[derive(Clone, Copy, Debug)]
pub enum QkAxis {
    Token,
    Channel,
}

#[derive(Debug)]
enum Path {
    Snas(SnasCellConfig, usize, Option<snas::Unroll>),
    Sum,
    Tokens,
    QueryKey { heads: usize, axis: QkAxis },
    Driven,
}
#[derive(Debug)]
pub(super) struct Branch {
    pub(super) layers: Sequential,
    path: Path,
}
impl Branch {
    fn graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        let mut g = nn::ForwardGraph::new();
        let x = g.input();
        let layers = &self.layers;
        match self.path {
            Path::Snas(config, channels, ref unroll) => {
                return config.graph(channels, layers, unroll.as_ref());
            }
            Path::Sum => {
                let y = g.apply_child(x, layers, "main")?;
                let skip = g.apply_child(x, layers, "shortcut")?;
                g.add(y, skip)?;
            }
            Path::Tokens => {
                let x = g.expect_rank(x, 5)?;
                let tokens = g.flatten_range(x, 3, 4)?;
                let y = g.apply_child(tokens, layers, "tokens")?;
                g.reshape_as(y, x)?;
            }
            Path::QueryKey { heads, axis } => {
                let x = g.expect_rank(x, 4)?;
                let x = g.transpose(x, 2, 3)?;
                let qk = g.split_heads(x, 2)?;
                let q = g.select(qk, 2, 0)?;
                let k = g.select(qk, 2, 1)?;
                let q = g.split_heads(q, heads)?;
                let k = g.split_heads(k, heads)?;
                // Layout here is [B,T,H,L,D], transposed from [B,T,H,D,L].
                let sum = g.sum_dim(
                    q,
                    match axis {
                        QkAxis::Token => 4,
                        QkAxis::Channel => 3,
                    },
                    true,
                )?;
                let gate = g.apply_child(sum, layers, "gate")?;
                let y = g.mul(gate, k)?;
                let y = g.merge_heads(y)?;
                g.transpose(y, 2, 3)?;
            }
            Path::Driven => {
                let x = g.expect_rank(x, 5)?;
                let u = g.apply_child(x, layers, "input")?;
                let q = g.apply_child(u, layers, "query")?;
                let k = g.apply_child(u, layers, "key")?;
                let v = g.apply_child(u, layers, "value")?;
                let kv = g.mul(k, v)?;
                let kv = g.flatten_range(kv, 3, 4)?;
                let kv = g.sum_dim(kv, 3, true)?;
                let gate = g.apply_child(kv, layers, "gate")?;
                let gate = g.unsqueeze(gate, 4)?;
                let y = g.mul(q, gate)?;
                let y = g.apply_child(y, layers, "projection")?;
                g.add(y, x)?;
            }
        }
        Ok(Some(g))
    }

    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let apply = |name: &str, input: &Tensor| apply_named(&self.layers, state, name, input);
        match self.path {
            Path::Snas(config, channels, ref unroll) => {
                if unroll
                    .as_ref()
                    .is_some_and(|f| x.shape().get(1) != Some(&f.steps.get()))
                {
                    return Err(invalid());
                }
                config.run(channels, x, apply)
            }
            Path::Sum => apply("main", x)?.add(&apply("shortcut", x)?),
            Path::Tokens => {
                let shape = x.shape();
                let [b, t, d, h, w] = *shape.as_array::<5>().ok_or_else(invalid)?;
                apply("tokens", &x.reshape(&[b, t, d, h * w])?)?.reshape(&shape)
            }
            Path::QueryKey { heads, axis } => {
                let [b, t, c, l] = *x.shape().as_array::<4>().ok_or_else(invalid)?;
                let d = c / heads / 2;
                let part = |k| x.narrow(2, k * c / 2, c / 2)?.reshape(&[b, t, heads, d, l]);
                let axis = match axis {
                    QkAxis::Token => 3,
                    QkAxis::Channel => 4,
                };
                let gate = apply("gate", &part(0)?.sum_dim(axis, true)?)?;
                gate.mul(&part(1)?)?.reshape(&[b, t, c / 2, l])
            }
            Path::Driven => {
                let [b, t, c, h, w] = *x.shape().as_array::<5>().ok_or_else(invalid)?;
                let u = apply("input", x)?;
                let q = apply("query", &u)?;
                let k = apply("key", &u)?;
                let v = apply("value", &u)?;
                // Token reduction is independent for every channel in every head.
                let kv = k.mul(&v)?.reshape(&[b, t, c, h * w])?.sum_dim(3, true)?;
                let gate = apply("gate", &kv)?.reshape(&[b, t, c, 1, 1])?;
                apply("projection", &q.mul(&gate)?)?.add(x)
            }
        }
    }
}
impl_branch_module!(Branch);
fn sum(main: Sequential, shortcut: Sequential) -> Result<Branch> {
    let layers = Sequential::new()
        .add_named("main", main)?
        .add_named("shortcut", shortcut)?;
    Ok(Branch {
        layers,
        path: Path::Sum,
    })
}
fn tokens(branch: Sequential) -> Result<Branch> {
    let layers = Sequential::new().add_named("tokens", branch)?;
    Ok(Branch {
        layers,
        path: Path::Tokens,
    })
}
fn projection(i: usize, o: usize, bias: bool, rng: &mut Rng) -> Result<Sequential> {
    let mut cfg = nn::ConvNdConfig::new(i, o, [1]);
    cfg.bias = bias;
    Ok(Sequential::new()
        .add(SeqToAnn::new(nn::Conv1d::new(cfg, rng)?))
        .add(SeqToAnn::new(nn::BatchNorm1d::new(o, 1e-5, 0.1)?)))
}
fn check_heads(dim: usize, heads: usize) -> Result<()> {
    if dim == 0 || heads == 0 || !dim.is_multiple_of(heads) {
        return Err(invalid());
    }
    Ok(())
}
fn threshold(mut cell: Cell, level: f64) -> Result<SpikingLayer> {
    if !level.is_finite() {
        return Err(invalid());
    }
    cell.config.threshold = level;
    cell.layer()
}

/// QKFormer attention on batch-first `[B,T,C,L]` token sequences.
pub fn qk_attention(
    dim: usize,
    heads: usize,
    axis: QkAxis,
    cell: Cell,
    attention_threshold: f64,
    rng: &mut Rng,
) -> Result<Sequential> {
    check_heads(dim, heads)?;
    let layers = Sequential::new().add_named("gate", threshold(cell, attention_threshold)?)?;
    let qk = projection(dim, product(&[2, dim])?, false, rng)?.add(cell.layer()?);
    Sequential::new()
        .add_named("qk", qk)?
        .add(Branch {
            layers,
            path: Path::QueryKey { heads, axis },
        })
        .add_named(
            "projection",
            projection(dim, dim, false, rng)?.add(cell.layer()?),
        )
}

/// Spike-driven spatial attention including its residual on `[B,T,C,H,W]`.
pub fn spike_driven_self_attention(
    dim: usize,
    heads: usize,
    cell: Cell,
    attention_threshold: f64,
    rng: &mut Rng,
) -> Result<Sequential> {
    check_heads(dim, heads)?;
    let mut layers = Sequential::new().add_named("input", cell.layer()?)?;
    for path in ["query", "key", "value"] {
        layers.push_named(
            path,
            Sequential::new()
                .add(conv(dim, dim, 1, 1, false, rng)?)
                .add(norm(dim)?)
                .add(cell.layer()?),
        )?;
    }
    layers.push_named("gate", threshold(cell, attention_threshold)?)?;
    layers.push_named(
        "projection",
        Sequential::new()
            .add(conv(dim, dim, 1, 1, true, rng)?)
            .add(norm(dim)?),
    )?;
    Ok(Sequential::new().add(Branch {
        layers,
        path: Path::Driven,
    }))
}
fn lif(tau: f64, level: f64, alpha: f64) -> Cell {
    Cell {
        kind: CellKind::Lif {
            tau,
            decay_input: false,
        },
        config: NeuronConfig {
            threshold: level,
            detach_reset: true,
            surrogate: Surrogate::Rect { alpha },
            ..Default::default()
        },
    }
}
fn standard_cell() -> Cell {
    Cell {
        config: NeuronConfig::default(),
        ..Default::default()
    }
}
fn scaled_norm(channels: usize, scale: f64) -> Result<SeqToAnn<nn::BatchNorm2d>> {
    let layer = norm(channels)?;
    if scale != 1. {
        layer.module.weight.assign(&vec![scale; channels])?;
    }
    Ok(layer)
}

#[derive(Debug, Clone, Copy)]
pub enum MsBlock {
    Membrane,
    Max,
    Attention { reduction: usize, dropout: f64 },
}
#[derive(Debug, Clone)]
pub struct MsResNetConfig {
    pub steps: usize,
    pub in_channels: usize,
    pub classes: usize,
    pub base_channels: usize,
    pub stem_kernel: usize,
    pub stem_stride: usize,
    pub stem_pool: bool,
    /// Three or four pairs of (stage width, block count).
    pub stages: Vec<(usize, usize)>,
    pub block: MsBlock,
    pub cell: Cell,
}
impl Default for MsResNetConfig {
    fn default() -> Self {
        Self::ms_resnet18()
    }
}
impl MsResNetConfig {
    pub fn ms_resnet18() -> Self {
        Self {
            steps: 6,
            in_channels: 3,
            classes: 1000,
            base_channels: 64,
            stem_kernel: 7,
            stem_stride: 2,
            stem_pool: false,
            stages: vec![(64, 2), (128, 2), (256, 2), (512, 2)],
            block: MsBlock::Membrane,
            cell: lif(4. / 3., 0.5, 2.),
        }
    }
    pub fn ms_resnet34() -> Self {
        Self {
            stages: vec![(64, 3), (128, 4), (256, 6), (512, 3)],
            ..Self::ms_resnet18()
        }
    }
    pub fn max_resnet18() -> Self {
        Self {
            steps: 4,
            classes: 10,
            stem_kernel: 3,
            stem_stride: 1,
            stages: vec![(128, 3), (256, 3), (512, 2)],
            block: MsBlock::Max,
            cell: Cell::default(),
            ..Self::ms_resnet18()
        }
    }
    pub fn att_ms_resnet18() -> Self {
        Self {
            steps: 1,
            block: MsBlock::Attention {
                reduction: 8,
                dropout: 0.2,
            },
            cell: lif(4. / 3., 0.5, 1.),
            ..Self::ms_resnet18()
        }
    }
    pub fn build(&self, rng: &mut Rng) -> Result<Sequential> {
        use super::super::layer::MultiDimensionalAttention;
        if !(3..=4).contains(&self.stages.len()) || self.classes == 0 {
            return Err(invalid());
        }
        for &(c, n) in &self.stages {
            product(&[n, c, c, 9])?;
            if let MsBlock::Attention { reduction, dropout } = self.block
                && (reduction == 0 || c < reduction || !(0. ..=1.).contains(&dropout))
            {
                return Err(invalid());
            }
        }
        let mut net = input(self.in_channels, self.steps, None)?;
        let max = matches!(self.block, MsBlock::Max);
        let attn = matches!(self.block, MsBlock::Attention { .. });
        let first = if max { 1. } else { 0.5 };
        let last = match self.block {
            MsBlock::Membrane => 0.,
            MsBlock::Max => 1.,
            MsBlock::Attention { .. } => 0.1,
        };
        let mut prev = self.base_channels;
        net.push(conv(
            self.in_channels,
            prev,
            self.stem_kernel,
            self.stem_stride,
            false,
            rng,
        )?)
        .push(scaled_norm(prev, first)?);
        if self.stem_pool {
            net.push(pool(3)?);
        }
        for (i, &(out, n)) in self.stages.iter().enumerate() {
            for j in 0..n {
                let stride = if j == 0 && (i != 0 || !max) { 2 } else { 1 };
                let transition = max && stride == 2;
                let mut main = Sequential::new()
                    .add(self.cell.layer()?)
                    .add(conv(
                        prev,
                        out,
                        3,
                        if transition { 1 } else { stride },
                        false,
                        rng,
                    )?)
                    .add(scaled_norm(out, first)?);
                if transition {
                    main.push(pool(3)?);
                }
                main.push(self.cell.layer()?)
                    .push(conv(out, out, 3, 1, false, rng)?)
                    .push(scaled_norm(out, last)?);
                if let MsBlock::Attention { reduction, .. } = self.block {
                    main.push(MultiDimensionalAttention::with_axes(
                        self.steps,
                        out,
                        1,
                        reduction,
                        3,
                        [false, true, true],
                        rng,
                    )?);
                }
                let mut skip = Sequential::new();
                if stride != 1 || prev != out {
                    if attn && stride == 2 {
                        let mut cfg = nn::PoolConfig::new([2; 2]);
                        cfg.ceil_mode = true;
                        skip.push(SeqToAnn::new(nn::PoolNd::avg(cfg)?));
                    }
                    skip.push(conv(
                        prev,
                        out,
                        1,
                        if attn { 1 } else { stride },
                        false,
                        rng,
                    )?)
                    .push(scaled_norm(out, first)?);
                }
                net.push_named(format!("layer{}_{}", i + 1, j), sum(main, skip)?)?;
                prev = out;
            }
        }
        net.push(self.cell.layer()?)
            .push(avg(1)?)
            .push(nn::Flatten::new(2));
        if let MsBlock::Attention { dropout, .. } = self.block {
            net.push(Readout::Mean)
                .push(nn::Dropout::new(dropout, rng.next_u64())?);
        }
        net.push_named("head", nn::Linear::new(prev, self.classes, true, rng)?)?;
        if !attn {
            net.push(Readout::Mean);
        }
        Ok(net)
    }
}

#[derive(Debug, Clone)]
pub struct MasnnConfig {
    pub steps: usize,
    pub in_channels: usize,
    pub classes: usize,
    pub input_size: [usize; 2],
    /// (output channels, spatial pooling factor) per stage.
    pub stages: Vec<(usize, usize)>,
    pub hidden: usize,
    pub time_reduction: usize,
    pub channel_reduction: usize,
    pub cell: Cell,
}
impl Default for MasnnConfig {
    fn default() -> Self {
        Self::dvs128_gesture()
    }
}
impl MasnnConfig {
    pub fn dvs128_gesture() -> Self {
        Self {
            steps: 60,
            in_channels: 2,
            classes: 11,
            input_size: [32; 2],
            stages: vec![(64, 1), (128, 2), (128, 2)],
            hidden: 256,
            time_reduction: 5,
            channel_reduction: 8,
            cell: lif(10. / 7., 0.3, 2.),
        }
    }
    pub fn build(&self, rng: &mut Rng) -> Result<Sequential> {
        use super::super::layer::{MultiDimensionalAttention, TemporalWiseAttention};
        let [mut h, mut w] = self.input_size;
        if self.stages.is_empty()
            || self.time_reduction == 0
            || self.steps < self.time_reduction
            || self.channel_reduction == 0
        {
            return Err(invalid());
        }
        for &(out, k) in &self.stages {
            if out < self.channel_reduction
                || k == 0
                || !h.is_multiple_of(k)
                || !w.is_multiple_of(k)
            {
                return Err(invalid());
            }
            h /= k;
            w /= k;
        }
        product(&[h, w, self.hidden])?;
        product(&[self.classes, self.hidden])?;
        let mut prev = self.in_channels;
        let mut net = input(prev, self.steps, Some(self.input_size))?;
        for &(out, k) in &self.stages {
            net.push(conv(prev, out, 3, 1, true, rng)?).push(norm(out)?);
            if k > 1 {
                net.push(SeqToAnn::new(nn::AvgPool2d::new([k; 2], [k; 2], [0; 2])?));
            }
            net.push(MultiDimensionalAttention::new(
                self.steps,
                out,
                self.time_reduction,
                self.channel_reduction,
                3,
                rng,
            )?)
            .push(self.cell.layer()?);
            prev = out;
        }
        net.push(nn::Flatten::new(2));
        let mut n = product(&[prev, h, w])?;
        for out in [self.hidden, self.classes] {
            net.push(nn::Linear::new(n, out, true, rng)?)
                .push(SeqToAnn::new(nn::BatchNorm1d::new(out, 1e-5, 0.1)?))
                .push(TemporalWiseAttention::new(
                    self.steps,
                    self.time_reduction,
                    rng,
                )?)
                .push(nn::Relu)
                .push(self.cell.layer()?);
            n = out;
        }
        Ok(net.add(Readout::Mean))
    }
}
