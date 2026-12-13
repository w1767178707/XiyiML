use super::*;
use crate::snn::layer::MultiStep;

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
    pub fn new(connections: [[u8; 4]; 4], feedback: bool) -> Self {
        Self {
            connections,
            feedback,
            tau: 2.,
            threshold: 1.,
        }
    }

    fn neuron(self) -> Result<Neuron> {
        Neuron::lif(
            self.tau,
            true,
            NeuronConfig {
                threshold: self.threshold,
                detach_reset: true,
                surrogate: Surrogate::ATan { alpha: 2. },
                ..Default::default()
            },
        )
    }

    /// Input and output have shape `[batch, time, channels, height, width]`.
    /// Each forward call starts with fresh feedback and membrane states.
    pub fn build(self, channels: usize, rng: &mut Rng) -> Result<Sequential> {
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
                        Sequential::new()
                            .add(SpikingLayer::sequence(self.neuron()?))
                            .add(layer)
                            .add(MultiStep::new(bn))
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
        Ok(Sequential::new().add(Branch {
            layers,
            path: Path::Snas(self, channels),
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
        use nn::init::{self, FanMode, Nonlinearity};
        let c = self.width;
        let k = self.second_pool;
        product(&[self.steps, self.stem_stride, self.in_channels, c, 9])?;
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
                steps: self.steps,
                size: Some([res; 2]),
            })
            .add_named("cell1", self.cell.build(c, rng)?)?
            .add(MultiStep::new(norm(c)?.module))
            .add(lif()?)
            .add(conv(c, d, 3, 1, false, rng)?)
            .add(MultiStep::new(norm(d)?.module))
            .add(SeqToAnn::new(nn::AvgPool2d::new([2; 2], [2; 2], [0; 2])?))
            .add_named("cell2", self.cell.build(d, rng)?)?
            .add(MultiStep::new(norm(d)?.module))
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
