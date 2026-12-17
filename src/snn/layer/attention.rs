use super::*;

fn max_along(x: &Tensor, dim: isize) -> Result<Tensor> {
    x.max_first(dim, true)
}

/// Shared two-layer gate over time, applied to average and maximum pooled features.
#[derive(Debug)]
pub struct TemporalWiseAttention {
    steps: usize,
    down: nn::Linear,
    up: nn::Linear,
}
impl TemporalWiseAttention {
    pub fn new(steps: usize, reduction: usize, rng: &mut Rng) -> Result<Self> {
        if reduction == 0 || steps < reduction {
            return Err(invalid("attention reduction must be in 1..=steps"));
        }
        Ok(Self {
            steps,
            down: nn::Linear::new(steps, steps / reduction, false, rng)?,
            up: nn::Linear::new(steps / reduction, steps, false, rng)?,
        })
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.forward(&x.transpose(0, 1)?)?.transpose(0, 1)
    }
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let mut dims = sequence(x)?;
        if !matches!(dims.len(), 3 | 5) || dims[1] != self.steps || !x.dtype().is_floating() {
            return Err(shape(
                "temporal attention requires [batch,time,features] or [batch,time,channels,height,width]",
            ));
        }
        let flat = x.reshape(&[dims[0], dims[1], x.numel() / dims[0] / dims[1]])?;
        let down = state.map(|s| s.child("down"));
        let up = state.map(|s| s.child("up"));
        let gate = |v: &Tensor| {
            apply(
                &self.up,
                &apply(&self.down, v, down.as_ref())?.relu()?,
                up.as_ref(),
            )
        };
        let avg = gate(&flat.mean_dim(2, false)?)?;
        let peak = gate(&max_along(&flat, 2)?.squeeze(Some(2))?)?;
        dims[2..].fill(1);
        x.mul(&avg.add(&peak)?.sigmoid()?.reshape(&dims)?)
    }
}
macro_rules! attention_module {
    ($name:ident $(, $graph:item)?) => {
        impl Module for $name {
            $($graph)?
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.run(x, None)
            }
            fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
                self.run(x, Some(s))
            }
            fn named_children(&self) -> Vec<(String, &dyn Module)> {
                self.gates()
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.gates()
                    .into_iter()
                    .flat_map(|(_, m)| m.parameters())
                    .collect()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.gates()
                    .into_iter()
                    .flat_map(|(path, m)| {
                        m.named_parameters()
                            .into_iter()
                            .map(move |(n, t)| (format!("{path}.{n}"), t))
                    })
                    .collect()
            }
        }
    };
}
impl TemporalWiseAttention {
    fn gates(&self) -> Vec<(String, &dyn Module)> {
        vec![("down".into(), &self.down), ("up".into(), &self.up)]
    }
}
attention_module!(TemporalWiseAttention);

/// Sequential gates over time, channels and the spatial grid.
#[derive(Debug)]
pub struct MultiDimensionalAttention {
    temporal: Option<TemporalWiseAttention>,
    channel: Option<TemporalWiseAttention>,
    spatial: Option<nn::Conv2d>,
}
impl MultiDimensionalAttention {
    fn gates(&self) -> Vec<(String, &dyn Module)> {
        let mut children: Vec<(String, &dyn Module)> = Vec::new();
        if let Some(m) = &self.temporal {
            children.push(("temporal".into(), m));
        }
        if let Some(m) = &self.channel {
            children.push(("channel".into(), m));
        }
        if let Some(m) = &self.spatial {
            children.push(("spatial".into(), m));
        }
        children
    }
    pub fn new(
        steps: usize,
        channels: usize,
        time_reduction: usize,
        channel_reduction: usize,
        kernel: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::with_axes(
            steps,
            channels,
            time_reduction,
            channel_reduction,
            kernel,
            [true; 3],
            rng,
        )
    }
    /// Enable temporal, channel and spatial gates independently, in that order.
    pub fn with_axes(
        steps: usize,
        channels: usize,
        time_reduction: usize,
        channel_reduction: usize,
        kernel: usize,
        axes: [bool; 3],
        rng: &mut Rng,
    ) -> Result<Self> {
        if !axes.contains(&true) {
            return Err(invalid("at least one attention axis must be enabled"));
        }
        if !matches!(kernel, 3 | 7) {
            return Err(invalid("spatial kernel must be 3 or 7"));
        }
        Ok(Self {
            temporal: axes[0]
                .then(|| TemporalWiseAttention::new(steps, time_reduction, rng))
                .transpose()?,
            channel: axes[1]
                .then(|| TemporalWiseAttention::new(channels, channel_reduction, rng))
                .transpose()?,
            spatial: axes[2]
                .then(|| {
                    nn::Conv2d::new(
                        nn::Conv2dConfig {
                            in_channels: 2,
                            out_channels: 1,
                            kernel_size: [kernel; 2],
                            padding: [kernel / 2; 2],
                            bias: false,
                            ..Default::default()
                        },
                        rng,
                    )
                })
                .transpose()?,
        })
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.forward(&x.transpose(0, 1)?)?.transpose(0, 1)
    }
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let s = sequence(x)?;
        if s.len() != 5 || !x.dtype().is_floating() {
            return Err(shape(
                "spatial attention expects [batch,time,channels,height,width]",
            ));
        }
        let mut z = x.clone();
        if let Some(temporal) = &self.temporal {
            z = apply(temporal, &z, state.map(|s| s.child("temporal")).as_ref())?;
        }
        if let Some(channel) = &self.channel {
            z = apply(
                channel,
                &z.transpose(1, 2)?,
                state.map(|s| s.child("channel")).as_ref(),
            )?
            .transpose(1, 2)?;
        }
        let Some(spatial) = &self.spatial else {
            return z.relu();
        };
        let grid = z.reshape(&[s[0], s[1] * s[2], s[3], s[4]])?;
        let pooled = Tensor::concat(&[grid.mean_dim(1, true)?, max_along(&grid, 1)?], 1)?;
        let score = apply(spatial, &pooled, state.map(|s| s.child("spatial")).as_ref())?
            .sigmoid()?
            .unsqueeze(1)?;
        z.mul(&score)?.relu()
    }
}
attention_module!(
    MultiDimensionalAttention,
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        let mut g = nn::ForwardGraph::new();
        let mut z = g.expect_rank(g.input(), 5)?;
        if let Some(time) = &self.temporal {
            z = g.apply_named(z, "temporal", time)?;
        }
        if let Some(channel) = &self.channel {
            let channels = g.transpose(z, 1, 2)?;
            let gated = g.apply_named(channels, "channel", channel)?;
            z = g.transpose(gated, 1, 2)?;
        }
        if let Some(spatial) = &self.spatial {
            let grid = g.flatten_range(z, 1, 2)?;
            let mean = g.mean_dim(grid, 1, true)?;
            let peak = g.max_first(grid, 1, true)?;
            let pooled = g.concat(mean, peak, 1)?;
            let score = g.apply_named(pooled, "spatial", spatial)?;
            let gate = g.sigmoid(score)?;
            let aligned = g.unsqueeze(gate, 1)?;
            z = g.mul(z, aligned)?;
        }
        g.relu(z)?;
        Ok(Some(g))
    }
);
