use super::{CpuProcessGroup, Result, Tensor, agree, invalid, replicate, shard_range, sum_shards};
use crate::{
    func::FunctionalState,
    nn::{
        self, Module, StepMode,
        functional::{self, ConvOptions},
    },
};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelMode {
    /// Partition output channels. Input gradients are summed on backward.
    Colwise,
    /// Consume partitioned input channels. Sum outputs, then add replicated bias.
    Rowwise,
}

fn channels(group: &CpuProcessGroup, n: usize) -> Result<Range<usize>> {
    if n == 0 || !n.is_multiple_of(group.world_size()) {
        return Err(invalid("channel count must divide evenly between ranks"));
    }
    shard_range(n, group.rank(), group.world_size())
}

fn copy_part(source: &Tensor, part: &Range<usize>, axis: usize) -> Result<Tensor> {
    let value = source.detach().narrow(axis, part.start, part.len())?.copy();
    value.set_requires_grad(source.requires_grad())?;
    Ok(value)
}

fn frames(
    mode: StepMode,
    x: &Tensor,
    spatial: usize,
    f: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let single = mode == StepMode::Single;
    if x.ndim() != spatial + if single { 2 } else { 3 } || x.numel() == 0 {
        return Err(invalid("invalid shape for channel-sharded layer"));
    }
    if single {
        return f(x);
    }
    let last = mode == StepMode::TimeLast;
    let x = if last {
        x.movedim(&[-1], &[0])?
    } else {
        x.clone()
    };
    let y = super::super::functional::seq_to_ann_forward(&x, f)?;
    if last { y.movedim(&[0], &[-1]) } else { Ok(y) }
}

#[derive(Clone, Copy, Debug)]
enum Kernel {
    One(ConvOptions<1>),
    Two(ConvOptions<2>),
}

/// Channel-parallel ordinary convolutions, with local, independently trainable
/// weights. A colwise/rowwise pair can keep intermediate features sharded.
#[derive(Debug)]
pub struct ChannelShardConv {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    mode: ChannelMode,
    step: StepMode,
    group: CpuProcessGroup,
    kernel: Kernel,
}

impl ChannelShardConv {
    pub fn from_conv1d(
        source: &nn::Conv1d,
        group: &CpuProcessGroup,
        mode: ChannelMode,
    ) -> Result<Self> {
        let c = source.config();
        if c.transposed || c.kernel_size.len() != 1 || c.groups != 1 {
            return Err(invalid("expected ordinary ungrouped Conv1d"));
        }
        let k = Kernel::One(ConvOptions {
            stride: [c.stride[0]],
            padding: [c.padding[0]],
            dilation: [c.dilation[0]],
            groups: 1,
        });
        Self::new(&source.weight, source.bias.as_ref(), group, mode, k)
    }
    pub fn from_conv2d(
        source: &nn::Conv2d,
        group: &CpuProcessGroup,
        mode: ChannelMode,
    ) -> Result<Self> {
        let c = source.config();
        if c.groups != 1 {
            return Err(invalid("expected ungrouped Conv2d"));
        }
        let k = Kernel::Two(ConvOptions {
            stride: c.stride,
            padding: c.padding,
            dilation: c.dilation,
            groups: 1,
        });
        Self::new(&source.weight, source.bias.as_ref(), group, mode, k)
    }
    fn new(
        weight: &Tensor,
        bias: Option<&Tensor>,
        group: &CpuProcessGroup,
        mode: ChannelMode,
        kernel: Kernel,
    ) -> Result<Self> {
        let row = mode == ChannelMode::Rowwise;
        let axis = usize::from(row);
        let shape = weight.shape();
        if shape.len()
            != if matches!(kernel, Kernel::One(_)) {
                3
            } else {
                4
            }
            || bias.is_some_and(|v| v.shape() != [shape[0]])
        {
            return Err(invalid("invalid convolution source parameters"));
        }
        let part = channels(group, shape[axis])?;
        let bias_part = if row { 0..shape[0] } else { part.clone() };
        let bias = bias.map(|b| copy_part(b, &bias_part, 0)).transpose()?;
        Ok(Self {
            weight: copy_part(weight, &part, axis)?,
            bias,
            mode,
            step: StepMode::Single,
            group: group.clone(),
            kernel,
        })
    }
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let spatial = if matches!(self.kernel, Kernel::One(_)) {
            1
        } else {
            2
        };
        let row = self.mode == ChannelMode::Rowwise;
        let result = frames(self.step, x, spatial, |frame| {
            let weight = if let Some(s) = state {
                s.get("weight")?
            } else {
                &self.weight
            };
            let bias = match (&self.bias, state) {
                (Some(_), Some(s)) => Some(s.get("bias")?),
                (b, _) => b.as_ref(),
            };
            let input = if row {
                frame.clone()
            } else {
                replicate(frame, &self.group, "conv/input")?
            };
            let local_bias = if row { None } else { bias };
            match self.kernel {
                Kernel::One(opts) => functional::conv1d(&input, weight, local_bias, opts),
                Kernel::Two(opts) => functional::conv2d(&input, weight, local_bias, opts),
            }
        });
        let tag = format!(
            "conv/{:?}/{:?}/{:?}/{:?}/{:?}/{}/{}/{:?}",
            self.mode,
            self.step,
            self.kernel,
            x.shape(),
            x.dtype(),
            x.requires_grad(),
            crate::is_grad_enabled(),
            self.weight.shape()
        );
        let y = agree(&self.group, &tag, result)?;
        if !row {
            return Ok(y);
        }
        let y = sum_shards(&y, &self.group, "conv/output")?;
        let Some(b) = &self.bias else {
            return Ok(y);
        };
        let b = if let Some(s) = state {
            s.get("bias")?
        } else {
            b
        };
        let mut shape = vec![1; y.ndim()];
        shape[if matches!(self.step, StepMode::Single | StepMode::TimeLast) {
            1
        } else {
            2
        }] = b.numel();
        y.add(&b.to_dtype(y.dtype())?.reshape(&shape)?)
    }
}
impl Module for ChannelShardConv {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(s))
    }
    fn parameters(&self) -> Vec<Tensor> {
        std::iter::once(self.weight.clone())
            .chain(self.bias.clone())
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".into(), self.weight.clone())];
        if let Some(b) = &self.bias {
            p.push(("bias".into(), b.clone()));
        }
        p
    }
    fn step_mode(&self) -> Option<StepMode> {
        Some(self.step)
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        self.step = mode;
    }
}

/// Per-shard channel statistics. Each local batch norm sees all examples and
/// time steps for its assigned channels, so no statistics reduction is needed.
#[derive(Debug)]
pub struct ChannelShardBatchNorm {
    inner: Box<dyn Module>,
    spatial: usize,
    step: StepMode,
}
impl ChannelShardBatchNorm {
    pub fn from_batch_norm1d(source: &nn::BatchNorm1d, group: &CpuProcessGroup) -> Result<Self> {
        Self::new(source, group, 1)
    }
    pub fn from_batch_norm2d(source: &nn::BatchNorm2d, group: &CpuProcessGroup) -> Result<Self> {
        Self::new(source, group, 2)
    }
    fn new(source: &nn::BatchNorm1d, group: &CpuProcessGroup, spatial: usize) -> Result<Self> {
        let part = channels(group, source.num_features())?;
        let affine = !source.parameters().is_empty();
        let running = !source.named_buffers().is_empty();
        let mut inner: Box<dyn Module> = if spatial == 1 {
            Box::new(
                nn::BatchNorm1d::with_momentum(
                    part.len(),
                    source.eps(),
                    source.running_momentum(),
                )?
                .affine(affine)
                .track_running_stats(running),
            )
        } else {
            Box::new(
                nn::BatchNorm2d::with_momentum(
                    part.len(),
                    source.eps(),
                    source.running_momentum(),
                )?
                .affine(affine)
                .track_running_stats(running),
            )
        };
        for (dst, src) in inner
            .parameters()
            .into_iter()
            .chain(inner.named_buffers().into_iter().map(|v| v.1))
            .zip(
                source
                    .parameters()
                    .into_iter()
                    .chain(source.named_buffers().into_iter().map(|v| v.1)),
            )
        {
            if src.ndim() == 0 {
                dst.assign_tensor(&src)?;
            } else {
                dst.to_dtype_in_place(src.dtype())?;
                dst.assign_tensor(&src.narrow(0, part.start, part.len())?)?;
                dst.set_requires_grad(src.requires_grad())?;
            }
        }
        inner.set_training(source.is_training());
        Ok(Self {
            inner,
            spatial,
            step: StepMode::Single,
        })
    }
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let op = |x: &Tensor| {
            if let Some(s) = state {
                self.inner.forward_with_state(x, s)
            } else {
                self.inner.forward(x)
            }
        };
        if self.step == StepMode::Single {
            return op(x);
        }
        frames(self.step, x, self.spatial, op)
    }
}
impl Module for ChannelShardBatchNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(s))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.inner.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner.named_buffers()
    }
    fn train(&mut self) {
        self.inner.train();
    }
    fn eval(&mut self) {
        self.inner.eval();
    }
    fn is_training(&self) -> bool {
        self.inner.is_training()
    }
    fn step_mode(&self) -> Option<StepMode> {
        Some(self.step)
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        self.step = mode;
    }
}
