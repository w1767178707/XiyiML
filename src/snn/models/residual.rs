use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Connection {
    /// Sum analog branches, then apply a spiking neuron.
    PostActivation,
    Add,
    And,
    IAnd,
}
impl Connection {
    /// Combine already spiking inputs in the specified order.
    pub fn sew(self, left: &Tensor, right: &Tensor) -> Result<Tensor> {
        if left.shape() != right.shape()
            || left.dtype() != right.dtype()
            || !left.dtype().is_floating()
        {
            return Err(invalid());
        }
        match self {
            Self::Add => left.add(right),
            Self::And => left.mul(right),
            Self::IAnd => left.mul(&right.neg()?.add_scalar(1.)?),
            Self::PostActivation => Err(invalid()),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ResNetDepth {
    R18,
    R34,
    R50,
    R101,
    R152,
}
impl ResNetDepth {
    fn blocks(self) -> ([usize; 4], bool) {
        match self {
            Self::R18 => ([2; 4], false),
            Self::R34 => ([3, 4, 6, 3], false),
            Self::R50 => ([3, 4, 6, 3], true),
            Self::R101 => ([3, 4, 23, 3], true),
            Self::R152 => ([3, 8, 36, 3], true),
        }
    }
}

#[derive(Debug)]
struct Block {
    layers: Sequential,
    connection: Connection,
    bottleneck: bool,
}
impl Block {
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let apply = |name: &str, input: &Tensor| -> Result<Tensor> {
            let layer = self.layers.get_named(name).ok_or_else(invalid)?;
            match state {
                None => layer.forward(input),
                Some(s) => layer.forward_with_state(input, &s.child(name)),
            }
        };
        let y = apply("branch", x)?;
        let skip = if self.layers.get_named("projection").is_some() {
            apply("projection", x)?
        } else {
            x.clone()
        };
        if self.connection == Connection::PostActivation {
            return apply("spike", &skip.add(&y)?);
        }
        // SpikingJelly uses reversed SEW arguments for its bottleneck blocks.
        if self.bottleneck {
            self.connection.sew(&y, &skip)
        } else {
            self.connection.sew(&skip, &y)
        }
    }
}
impl Module for Block {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(s))
    }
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
}
#[derive(Debug, Clone, Copy)]
pub struct ResNetConfig {
    pub depth: ResNetDepth,
    pub connection: Connection,
    pub in_channels: usize,
    pub classes: usize,
    pub width: usize,
    pub small_stem: bool,
    pub cell: Cell,
    pub readout: Readout,
}
impl ResNetConfig {
    pub fn new(depth: ResNetDepth, connection: Connection, classes: usize) -> Self {
        Self {
            depth,
            connection,
            in_channels: 3,
            classes,
            width: 64,
            small_stem: false,
            cell: Cell::default(),
            readout: Readout::Mean,
        }
    }
    pub fn build(self, rng: &mut Rng) -> Result<Sequential> {
        let (counts, bottleneck) = self.depth.blocks();
        let expansion = if bottleneck { 4 } else { 1 };
        let sew = self.connection != Connection::PostActivation;
        product(&[self.width, 8, expansion, self.classes])?;
        let mut net = Sequential::new().add(ImageInput {
            channels: self.in_channels,
            side: None,
            minimum: 1,
        });
        let mut input = self.width;
        let (k, stride) = if self.small_stem { (3, 1) } else { (7, 2) };
        net.push(conv(self.in_channels, input, k, stride, false, rng)?)
            .push(norm(input)?)
            .push(self.cell.layer()?);
        if !self.small_stem {
            net.push(pool(3)?);
        }
        for (stage, count) in counts.into_iter().enumerate() {
            let width = self.width << stage;
            let output = width * expansion;
            for block in 0..count {
                let stride = if stage > 0 && block == 0 { 2 } else { 1 };
                let mut branch = Sequential::new();
                if bottleneck {
                    branch
                        .push(conv(input, width, 1, 1, false, rng)?)
                        .push(norm(width)?)
                        .push(self.cell.layer()?);
                }
                branch
                    .push(conv(
                        if bottleneck { width } else { input },
                        width,
                        3,
                        stride,
                        false,
                        rng,
                    )?)
                    .push(norm(width)?)
                    .push(self.cell.layer()?)
                    .push(conv(
                        width,
                        output,
                        if bottleneck { 1 } else { 3 },
                        1,
                        false,
                        rng,
                    )?)
                    .push(norm(output)?);
                if sew {
                    branch.push(self.cell.layer()?);
                }
                let mut layers = Sequential::new().add_named("branch", branch)?;
                if stride != 1 || input != output {
                    let mut projection = Sequential::new()
                        .add(conv(input, output, 1, stride, false, rng)?)
                        .add(norm(output)?);
                    if sew {
                        projection.push(self.cell.layer()?);
                    }
                    layers.push_named("projection", projection)?;
                }
                if !sew {
                    layers.push_named("spike", self.cell.layer()?)?;
                }
                net.push_named(
                    format!("layer{}_{}", stage + 1, block),
                    Block {
                        layers,
                        connection: self.connection,
                        bottleneck,
                    },
                )?;
                input = output;
            }
        }
        initialize(
            net.add(avg(1)?)
                .add(nn::Flatten::new(2))
                .add(nn::Linear::new(input, self.classes, true, rng)?)
                .add(self.readout),
            Initialization::ResNet,
            rng,
        )
    }
}
