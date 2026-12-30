//! Trainable vision networks. Inputs use [batch, time, channels, height, width].
use super::{
    Neuron, NeuronConfig, SpikingLayer,
    layer::{Dropout, SeqToAnn, VotingLayer},
};
use crate::{
    DType, Error, Result, Tensor,
    func::FunctionalState,
    nn::{self, Module, Sequential},
    random::Rng,
};

// All branch wrappers store their registered children in the same Sequential.
macro_rules! delegate_layer_state {
    () => {
        fn parameters(&self) -> Vec<Tensor> {
            self.layers.parameters()
        }
        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            self.layers.named_parameters()
        }
        fn named_buffers(&self) -> Vec<(String, Tensor)> {
            self.layers.named_buffers()
        }
        fn named_children(&self) -> Vec<(String, &dyn Module)> {
            self.layers.named_children()
        }
        fn named_mode_states(&self) -> Vec<(String, bool)> {
            self.layers.named_mode_states()
        }
        fn load_mode_states(&mut self, s: &[(String, bool)]) -> Result<()> {
            self.layers.load_mode_states(s)
        }
        fn train(&mut self) {
            self.layers.train()
        }
        fn eval(&mut self) {
            self.layers.eval()
        }
        fn is_training(&self) -> bool {
            self.layers.is_training()
        }
    };
}

macro_rules! impl_branch_module {
    ($name:ident) => {
        impl Module for $name {
            fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
                self.graph()
            }
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.run(x, None)
            }
            fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
                self.run(x, Some(s))
            }
            delegate_layer_state!();
        }
    };
}

mod factory;
mod ottt_vgg;
mod residual;
pub use ottt_vgg::{OtttVggConfig, OtttVggLayout};
mod transformer;
mod vision;
pub use residual::{Connection, ResNetConfig, ResNetDepth};
pub(super) use transformer::attention_graph;
pub use transformer::{SpikformerConfig, spike_attention, spiking_self_attention};
pub use vision::{
    DgsControl, DgsDirection, FixedSpikeDhs, SpikeDhs, SpikeDhsConfig, SpikeDhsGraph,
};
pub use vision::{
    MasnnConfig, MsBlock, MsResNetConfig, QkAxis, qk_attention, spike_driven_self_attention,
};
pub use vision::{MaxFormerConfig, QkFormerConfig, SpikeDrivenTransformerConfig};
pub use vision::{SnasCellConfig, SnasNetConfig};

enum Initialization {
    Vgg,
    ResNet,
    Spikformer,
}
fn initialize(net: Sequential, mode: Initialization, rng: &mut Rng) -> Result<Sequential> {
    use nn::init::{self, FanMode, Nonlinearity};
    for (name, p) in net.named_parameters() {
        match (&mode, p.ndim()) {
            (Initialization::Spikformer, 2..) => init::trunc_normal(&p, 0., 0.02, -2., 2., rng)?,
            (_, 4) => init::kaiming_normal(&p, FanMode::FanOut, Nonlinearity::Relu, rng)?,
            (Initialization::Vgg, 2) => init::normal(&p, 0., 0.01, rng)?,
            (Initialization::Vgg | Initialization::Spikformer, 1) if name.ends_with(".bias") => {
                init::zeros(&p)?
            }
            _ => {}
        }
    }
    Ok(net)
}

fn invalid() -> Error {
    Error::InvalidArgument("invalid spiking model configuration or input".into())
}
fn apply_named(
    layers: &Sequential,
    state: Option<&FunctionalState<'_>>,
    name: &str,
    input: &Tensor,
) -> Result<Tensor> {
    let layer = layers.get_named(name).ok_or_else(invalid)?;
    match state {
        Some(s) => layer.forward_with_state(input, &s.child(name)),
        None => layer.forward(input),
    }
}

fn product(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n > 0 && n <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(invalid)
}

/// Repeat a static image along the time axis, preserving its gradient.
pub fn static_frames(images: &Tensor, steps: usize) -> Result<Tensor> {
    if images.ndim() != 4 || !images.dtype().is_floating() {
        return Err(invalid());
    }
    let mut shape = images.shape();
    shape.insert(1, steps);
    product(&shape)?;
    images.unsqueeze(1)?.expand(&shape)
}

#[derive(Clone, Copy, Debug)]
pub enum CellKind {
    If,
    Lif { tau: f64, decay_input: bool },
    Plif { init_tau: f64, decay_input: bool },
}
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub kind: CellKind,
    pub config: NeuronConfig,
}
impl Default for Cell {
    fn default() -> Self {
        Self {
            kind: CellKind::Lif {
                tau: 2.,
                decay_input: true,
            },
            config: NeuronConfig {
                detach_reset: true,
                ..Default::default()
            },
        }
    }
}
impl Cell {
    pub fn layer(self) -> Result<SpikingLayer> {
        let neuron = match self.kind {
            CellKind::If => Neuron::integrate_and_fire(self.config)?,
            CellKind::Lif { tau, decay_input } => Neuron::lif(tau, decay_input, self.config)?,
            CellKind::Plif {
                init_tau,
                decay_input,
            } => Neuron::parametric_lif(init_tau, decay_input, self.config, DType::F64)?,
        };
        Ok(SpikingLayer::sequence(neuron))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Readout {
    Sequence,
    Mean,
}
impl Module for Readout {
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        nn::ForwardGraph::build(|g, x| {
            let x = g.expect_rank(x, 3)?;
            match self {
                Self::Mean => g.mean_dim(x, 1, false),
                Self::Sequence => Ok(x),
            }
        })
        .map(Some)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() != 3 || x.shape().contains(&0) || !x.dtype().is_floating() {
            return Err(invalid());
        }
        match self {
            Self::Mean => x.mean_dim(1, false),
            Self::Sequence => Ok(x.clone()),
        }
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[derive(Debug)]
struct ImageInput {
    channels: usize,
    side: Option<usize>,
    minimum: usize,
}
impl Module for ImageInput {
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        nn::ForwardGraph::build(|g, x| {
            let x = g.expect_rank(x, 5)?;
            let x = g.expect_dim(x, 2, self.channels, Some(self.channels))?;
            let min = self.side.unwrap_or(self.minimum);
            let x = g.expect_dim(x, 3, min, self.side)?;
            g.expect_dim(x, 4, min, self.side)
        })
        .map(Some)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.shape();
        if dims.len() != 5
            || dims.contains(&0)
            || dims[2] != self.channels
            || dims[3].min(dims[4]) < self.minimum
            || self.side.is_some_and(|s| dims[3..] != [s, s])
            || !x.dtype().is_floating()
        {
            return Err(Error::InvalidShape(
                "expected nonempty [batch,time,channels,height,width] matching the vision model"
                    .into(),
            ));
        }
        Ok(x.clone())
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}
fn conv(
    i: usize,
    o: usize,
    k: usize,
    s: usize,
    bias: bool,
    rng: &mut Rng,
) -> Result<SeqToAnn<nn::Conv2d>> {
    let config = nn::Conv2dConfig {
        in_channels: i,
        out_channels: o,
        kernel_size: [k; 2],
        stride: [s; 2],
        padding: [k / 2; 2],
        bias,
        ..Default::default()
    };
    Ok(SeqToAnn::new(nn::Conv2d::new(config, rng)?))
}
fn norm(c: usize) -> Result<SeqToAnn<nn::BatchNorm2d>> {
    Ok(SeqToAnn::new(nn::BatchNorm2d::new(c, 1e-5, 0.1)?))
}
fn pool(k: usize) -> Result<SeqToAnn<nn::MaxPool2d>> {
    Ok(SeqToAnn::new(nn::MaxPool2d::new(
        [k; 2],
        [2; 2],
        [usize::from(k == 3); 2],
    )?))
}
fn avg(side: usize) -> Result<SeqToAnn<nn::AdaptiveAvgPool2d>> {
    Ok(SeqToAnn::new(nn::AdaptiveAvgPool2d::new([side; 2])?))
}

#[derive(Debug, Clone, Copy)]
pub enum Benchmark {
    Mnist,
    FashionMnist,
    NMnist,
    Cifar10,
    Cifar10Dvs,
    Dvs128Gesture,
}
#[derive(Debug, Clone, Copy)]
pub struct VotingNetConfig {
    pub dataset: Benchmark,
    pub channels: usize,
    pub hidden: usize,
    pub votes: usize,
    pub dropout: f64,
    pub cell: Cell,
    pub readout: Readout,
}
impl VotingNetConfig {
    pub fn new(dataset: Benchmark, channels: usize) -> Self {
        Self {
            dataset,
            channels,
            hidden: if matches!(dataset, Benchmark::Cifar10Dvs | Benchmark::Dvs128Gesture) {
                512
            } else {
                2048
            },
            votes: 10,
            dropout: 0.5,
            cell: Cell {
                kind: CellKind::Plif {
                    init_tau: 2.,
                    decay_input: true,
                },
                ..Default::default()
            },
            readout: Readout::Mean,
        }
    }
    pub fn build(self, rng: &mut Rng) -> Result<Sequential> {
        let (mut input, side, stages, repeats, classes) = match self.dataset {
            Benchmark::Mnist | Benchmark::FashionMnist => (1, 28, 2, 1, 10),
            Benchmark::NMnist => (2, 34, 2, 1, 10),
            Benchmark::Cifar10 => (3, 32, 2, 3, 10),
            Benchmark::Cifar10Dvs => (2, 128, 4, 1, 10),
            Benchmark::Dvs128Gesture => (2, 128, 5, 1, 11),
        };
        let c = self.channels;
        let flat = product(&[c, side >> stages, side >> stages])?;
        let outputs = product(&[classes, self.votes])?;
        product(&[flat, self.hidden])?;
        if !(0. ..1.).contains(&self.dropout) {
            return Err(invalid());
        }
        let mut net = Sequential::new().add_named(
            "input",
            ImageInput {
                channels: input,
                side: Some(side),
                minimum: 1,
            },
        )?;
        for _ in 0..stages {
            for _ in 0..repeats {
                net.push(conv(input, c, 3, 1, false, rng)?)
                    .push(norm(c)?)
                    .push(self.cell.layer()?);
                input = c;
            }
            net.push(pool(2)?);
        }
        net.push(nn::Flatten::new(2));
        for (i, o) in [(flat, self.hidden), (self.hidden, outputs)] {
            net.push(Dropout::new(self.dropout, rng.next_u64())?)
                .push(nn::Linear::new(i, o, true, rng)?)
                .push(self.cell.layer()?);
        }
        Ok(net.add(VotingLayer::new(self.votes)?).add(self.readout))
    }
}

#[derive(Debug, Clone, Copy)]
pub enum VggDepth {
    V11,
    V13,
    V16,
    V19,
}
impl VggDepth {
    fn counts(self) -> [usize; 5] {
        match self {
            Self::V11 => [1, 1, 2, 2, 2],
            Self::V13 => [2; 5],
            Self::V16 => [2, 2, 3, 3, 3],
            Self::V19 => [2, 2, 4, 4, 4],
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct VggConfig {
    pub depth: VggDepth,
    pub batch_norm: bool,
    pub in_channels: usize,
    pub classes: usize,
    pub width: usize,
    pub pooled_side: usize,
    pub hidden: usize,
    pub dropout: f64,
    pub cell: Cell,
    pub readout: Readout,
}
impl VggConfig {
    pub fn new(depth: VggDepth, classes: usize) -> Self {
        Self {
            depth,
            batch_norm: false,
            in_channels: 3,
            classes,
            width: 64,
            pooled_side: 7,
            hidden: 4096,
            dropout: 0.5,
            cell: Cell::default(),
            readout: Readout::Mean,
        }
    }
    pub fn build(self, rng: &mut Rng) -> Result<Sequential> {
        let counts = self.depth.counts();
        let flat = product(&[self.width, 8, self.pooled_side, self.pooled_side])?;
        product(&[flat, self.hidden])?;
        product(&[self.classes, self.hidden])?;
        if !(0. ..1.).contains(&self.dropout) {
            return Err(invalid());
        }
        let mut input = self.in_channels;
        let mut net = Sequential::new().add(ImageInput {
            channels: input,
            side: None,
            minimum: 32,
        });
        for (count, multiplier) in counts.into_iter().zip([1, 2, 4, 8, 8]) {
            let output = self.width * multiplier;
            for _ in 0..count {
                net.push(conv(input, output, 3, 1, true, rng)?);
                if self.batch_norm {
                    net.push(norm(output)?);
                }
                net.push(self.cell.layer()?);
                input = output;
            }
            net.push(pool(2)?);
        }
        net.push(avg(self.pooled_side)?).push(nn::Flatten::new(2));
        for dim in [flat, self.hidden] {
            net.push(nn::Linear::new(dim, self.hidden, true, rng)?)
                .push(self.cell.layer()?)
                .push(Dropout::new(self.dropout, rng.next_u64())?);
        }
        initialize(
            net.add(nn::Linear::new(self.hidden, self.classes, true, rng)?)
                .add(self.readout),
            Initialization::Vgg,
            rng,
        )
    }
}
