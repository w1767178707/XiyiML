use super::*;
use crate::snn::layer::{FrameBatchNorm2d, LifStep, MultiStep, stack_frames};
use nn::{ForwardGraph, GraphValue};

#[derive(Debug)]
pub(super) struct Unroll {
    pub(super) steps: SequenceSteps,
    feedback: Option<Box<LifStep>>,
}

const EDGES: [(usize, usize, &str); 12] = [
    (0, 1, "e01"),
    (0, 2, "e02"),
    (1, 2, "e12"),
    (0, 3, "e03"),
    (1, 3, "e13"),
    (2, 3, "e23"),
    (1, 0, "e10"),
    (2, 0, "e20"),
    (3, 0, "e30"),
    (2, 1, "e21"),
    (3, 1, "e31"),
    (3, 2, "e32"),
];

/// Four-node SNAS cell. Entries `connections[source][target]` encode zero (0),
/// identity (1), spiking 1×1 or 3×3 convolution (2 or 3), and average pool (4).
/// The lower triangle supplies one-step delayed feedback when enabled.
#[derive(Debug, Clone, Copy)]
pub struct SnasCellConfig {
    pub connections: [[u8; 4]; 4],
    pub feedback: bool,
    pub tau: f64,
    pub threshold: f64,
}

impl SnasCellConfig {
    pub(super) fn graph<'a>(
        self,
        channels: usize,
        layers: &'a Sequential,
        unroll: Option<&'a Unroll>,
    ) -> Result<Option<ForwardGraph<'a>>> {
        let feedback = unroll.and_then(|u| u.feedback.as_deref());
        if self.feedback && feedback.is_none() {
            return Ok(None);
        }
        ForwardGraph::build(|g, x| {
            let x = g.expect_rank(x, 5)?;
            let x = g.expect_dim(x, 2, channels, Some(channels))?;
            let steps = unroll.map_or(1, |u| u.steps.get());
            let x = if unroll.is_some() {
                g.expect_dim(x, 1, steps, Some(steps))?
            } else {
                x
            };
            let mut voltage = [None; 12];
            let mut delayed = [None; 3];
            let mut frames = Vec::new();
            for t in 0..steps {
                let mut edge = |g: &mut ForwardGraph<'a>, id: usize, input: GraphValue| {
                    let (i, j, name) = EDGES[id];
                    let op = self.connections[i][j];
                    if op == 0 {
                        return g.affine(input, 0., 0.);
                    }
                    if op == 1 {
                        return Ok(input);
                    }
                    let Some(f) = feedback else {
                        return g.apply_child(input, layers, name);
                    };
                    let index = layers
                        .iter_named()
                        .position(|(n, _)| n == name)
                        .ok_or_else(invalid)?;
                    if op == 4 {
                        return g.apply(
                            input,
                            layers.get_as::<nn::AvgPool2d>(index).ok_or_else(invalid)?,
                        );
                    }
                    let (spikes, v) = f.append(g, input, voltage[id])?;
                    voltage[id] = Some(v);
                    g.apply(
                        spikes,
                        layers.get_as::<Sequential>(index).ok_or_else(invalid)?,
                    )
                };
                let mut nodes = [x; 4];
                if feedback.is_some() {
                    nodes[0] = g.select(x, 1, t as isize)?;
                }
                let mut next = [None; 3];
                for target in 0..4 {
                    if target > 0 {
                        let start = (target - 1) * target / 2;
                        let mut sum = edge(g, start, nodes[0])?;
                        for (i, &source) in nodes[..target].iter().enumerate().skip(1) {
                            let y = edge(g, start + i, source)?;
                            sum = g.add(sum, y)?;
                        }
                        nodes[target] = sum;
                    }
                    if let Some(Some(prev)) = delayed.get(target) {
                        nodes[target] = g.add(nodes[target], *prev)?;
                    }
                }
                if feedback.is_none() {
                    return Ok(nodes[3]);
                }
                // Execute the last frame's feedback too. Its BN buffers are observable.
                for (id, &(i, j, _)) in EDGES.iter().enumerate().skip(6) {
                    let y = edge(g, id, nodes[i])?;
                    next[j] = Some(if let Some(sum) = next[j] {
                        g.add(sum, y)?
                    } else {
                        y
                    });
                }
                delayed = next;
                frames.push(nodes[3]);
            }
            stack_frames(g, &frames)
        })
        .map(Some)
    }

    pub fn new(connections: [[u8; 4]; 4], feedback: bool) -> Self {
        Self {
            connections,
            feedback,
            tau: 2.,
            threshold: 1.,
        }
    }

    fn neuron(self) -> Result<Neuron> {
        Neuron::lif(self.tau, true, self.neuron_config())
    }

    fn neuron_config(self) -> NeuronConfig {
        NeuronConfig {
            threshold: self.threshold,
            detach_reset: true,
            surrogate: Surrogate::ATan { alpha: 2. },
            ..Default::default()
        }
    }

    /// Input and output have shape `[batch, time, channels, height, width]`.
    /// Each forward call starts with fresh feedback and membrane states.
    pub fn build(self, channels: usize, rng: &mut Rng) -> Result<Sequential> {
        self.build_inner(channels, None, rng)
    }

    /// Compile a cell for a fixed number of steps, including recurrent edges.
    pub fn build_unrolled(
        self,
        channels: usize,
        steps: usize,
        rng: &mut Rng,
    ) -> Result<Sequential> {
        product(&[steps, channels])?;
        self.build_dynamic(channels, &SequenceSteps::new(steps)?, rng)
    }

    /// Share the length with per-frame normalizers and feedback edges.
    pub fn build_dynamic(
        self,
        channels: usize,
        steps: &SequenceSteps,
        rng: &mut Rng,
    ) -> Result<Sequential> {
        product(&[steps.get(), channels])?;
        self.build_inner(channels, Some(steps), rng)
    }

    fn build_inner(
        self,
        channels: usize,
        steps: Option<&SequenceSteps>,
        rng: &mut Rng,
    ) -> Result<Sequential> {
        product(&[channels, channels, 9])?;
        self.neuron()?;
        let mut layers = Sequential::new();
        let count = if self.feedback { 12 } else { 6 };
        for &(i, j, name) in &EDGES[..count] {
            match self.connections[i][j] {
                0 | 1 => (),
                k @ (2 | 3) => {
                    let k = if k == 2 { 1 } else { 3 };
                    let layer = conv(channels, channels, k, 1, false, rng)?;
                    let bn = norm(channels)?.module;
                    let op = if self.feedback {
                        Sequential::new().add(layer.module).add(bn)
                    } else {
                        let seq = Sequential::new()
                            .add(SpikingLayer::sequence(self.neuron()?))
                            .add(layer);
                        match steps {
                            Some(n) => seq.add(FrameBatchNorm2d::dynamic(bn, n)),
                            None => seq.add(MultiStep::new(bn)),
                        }
                    };
                    layers.push_named(name, op)?;
                }
                4 => {
                    let pool = nn::AvgPool2d::new([3; 2], [1; 2], [1; 2])?;
                    if self.feedback {
                        layers.push_named(name, pool)?;
                    } else {
                        layers.push_named(name, SeqToAnn::new(pool))?;
                    }
                }
                _ => return Err(invalid()),
            }
        }
        let unroll = match steps {
            Some(steps) => Some(Unroll {
                steps: steps.clone(),
                feedback: self
                    .feedback
                    .then(|| LifStep::new(self.tau, true, self.neuron_config()).map(Box::new))
                    .transpose()?,
            }),
            None => None,
        };
        Ok(Sequential::new().add(Branch {
            layers,
            path: Path::Snas(self, channels, unroll),
        }))
    }

    pub(super) fn run(
        self,
        channels: usize,
        x: &Tensor,
        apply: impl Fn(&str, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let shape = x.shape();
        if shape.len() != 5
            || shape.contains(&0)
            || shape[2] != channels
            || !x.dtype().is_floating()
        {
            return Err(invalid());
        }
        let neuron = self.neuron()?;
        let mut states: [Option<Tensor>; 12] = std::array::from_fn(|_| None);
        let mut edge = |idx: usize, x: &Tensor| -> Result<Tensor> {
            let (i, j, name) = EDGES[idx];
            match self.connections[i][j] {
                0 => x.scale(0.),
                1 => Ok(x.clone()),
                2 | 3 if self.feedback => {
                    let (spikes, voltage) =
                        neuron.single_step_with_state(x, states[idx].as_ref())?;
                    states[idx] = Some(voltage);
                    apply(name, &spikes)
                }
                _ => apply(name, x),
            }
        };
        let mut delayed: Option<[Tensor; 3]> = None;
        let mut output = Vec::with_capacity(if self.feedback { shape[1] } else { 0 });
        for t in 0..shape[1] {
            let add_delayed = |i: usize, x: Tensor| match &delayed {
                Some(prev) => x.add(&prev[i]),
                None => Ok(x),
            };
            let a = if self.feedback {
                add_delayed(0, x.select(1, t as isize)?)?
            } else {
                x.clone()
            };
            let b = add_delayed(1, edge(0, &a)?)?;
            let c = add_delayed(2, edge(1, &a)?.add(&edge(2, &b)?)?)?;
            let d = edge(3, &a)?.add(&edge(4, &b)?)?.add(&edge(5, &c)?)?;
            if !self.feedback {
                return Ok(d);
            }
            delayed = Some([
                edge(6, &b)?.add(&edge(7, &c)?)?.add(&edge(8, &d)?)?,
                edge(9, &c)?.add(&edge(10, &d)?)?,
                edge(11, &d)?,
            ]);
            output.push(d);
        }
        Tensor::stack(&output, 1)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SnasNetConfig {
    pub cell: SnasCellConfig,
    pub input_size: usize,
    pub in_channels: usize,
    pub width: usize,
    pub stem_stride: usize,
    pub second_pool: usize,
    pub hidden: usize,
    pub classes: usize,
    pub votes: usize,
    pub steps: usize,
    pub dropout: f64,
}
impl SnasNetConfig {
    pub fn cifar10(cell: SnasCellConfig) -> Self {
        Self {
            cell,
            input_size: 32,
            in_channels: 3,
            width: 256,
            stem_stride: 1,
            second_pool: 2,
            hidden: 1024,
            classes: 10,
            votes: 10,
            steps: 4,
            dropout: 0.5,
        }
    }
    pub fn cifar100(cell: SnasCellConfig) -> Self {
        Self {
            width: 128,
            classes: 100,
            votes: 5,
            ..Self::cifar10(cell)
        }
    }
    pub fn tiny_imagenet(cell: SnasCellConfig) -> Self {
        Self {
            input_size: 64,
            classes: 200,
            stem_stride: 2,
            hidden: 4096,
            ..Self::cifar100(cell)
        }
    }
    /// Static images `[B,C,H,W]` are encoded by the stem once. Returns `[B,classes]`.
    pub fn build(self, rng: &mut Rng) -> Result<Sequential> {
        self.build_dynamic(&SequenceSteps::new(self.steps)?, rng)
    }
    /// For a static image the handle controls the simulation length.
    /// This replaces the preset's fixed `steps` for this model only.
    pub fn build_dynamic(self, steps: &SequenceSteps, rng: &mut Rng) -> Result<Sequential> {
        use nn::init::{self, FanMode, Nonlinearity};
        let c = self.width;
        let k = self.second_pool;
        product(&[steps.get(), self.stem_stride, self.in_channels, c, 9])?;
        let d = product(&[c, 2])?;
        product(&[k, k])?;
        let res = self.input_size.div_ceil(self.stem_stride);
        let side = res / 2 / k;
        let features = product(&[d, side, side])?;
        let out = product(&[self.classes, self.votes])?;
        product(&[features, self.hidden])?;
        product(&[out, self.hidden])?;
        let dropout = Dropout::new(self.dropout, rng.next_u64())?;
        let lif = || self.cell.neuron().map(SpikingLayer::sequence);
        let mut net = Sequential::new()
            .add(StaticInput(self.in_channels, self.input_size))
            .add(conv(self.in_channels, c, 3, self.stem_stride, false, rng)?.module)
            .add(norm(c)?.module)
            .add(Input {
                channels: c,
                steps: steps.clone(),
                size: Some([res; 2]),
            })
            .add_named("cell1", self.cell.build_dynamic(c, steps, rng)?)?
            .add(FrameBatchNorm2d::dynamic(norm(c)?.module, steps))
            .add(lif()?)
            .add(conv(c, d, 3, 1, false, rng)?)
            .add(FrameBatchNorm2d::dynamic(norm(d)?.module, steps))
            .add(SeqToAnn::new(nn::AvgPool2d::new([2; 2], [2; 2], [0; 2])?))
            .add_named("cell2", self.cell.build_dynamic(d, steps, rng)?)?
            .add(FrameBatchNorm2d::dynamic(norm(d)?.module, steps))
            .add(lif()?)
            .add(SeqToAnn::new(nn::AvgPool2d::new([k; 2], [k; 2], [0; 2])?))
            .add(nn::Flatten::new(2))
            .add(dropout)
            .add(nn::Linear::new(features, self.hidden, false, rng)?)
            .add(lif()?)
            .add(nn::Linear::new(self.hidden, out, true, rng)?);
        net.push(VotingLayer::new(self.votes)?).push(Readout::Mean);
        for (name, p) in net.named_parameters() {
            match p.ndim() {
                4 => init::kaiming_uniform(&p, FanMode::FanIn, Nonlinearity::LeakyRelu(2.), rng)?,
                2 => init::normal(&p, 0., 0.01, rng)?,
                1 if name.ends_with(".bias") => init::zeros(&p)?,
                _ => (),
            }
        }
        Ok(net)
    }
}

#[derive(Debug)]
struct StaticInput(usize, usize);
impl Module for StaticInput {
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        nn::ForwardGraph::build(|g, x| {
            let x = g.expect_rank(x, 4)?;
            let x = g.expect_dim(x, 1, self.0, Some(self.0))?;
            let x = g.expect_dim(x, 2, self.1, Some(self.1))?;
            g.expect_dim(x, 3, self.1, Some(self.1))
        })
        .map(Some)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let shape = x.shape();
        if shape.len() != 4
            || shape[0] == 0
            || shape[1..] != [self.0, self.1, self.1]
            || !x.dtype().is_floating()
        {
            return Err(invalid());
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
