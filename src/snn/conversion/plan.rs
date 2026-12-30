use super::{Converted, graph::Layer, invalid};
use crate::{
    DType, Result, Tensor,
    nn::{self, Module, Sequential},
};

#[derive(Debug)]
pub(super) enum Op<'a> {
    Layer(&'a dyn Module),
    LinearBn(Box<nn::Linear>),
    ConvBn(Box<nn::Conv2d>),
    MaxPool2d(&'a nn::MaxPool2d),
    Spike(usize, bool),
    External(super::external::FxOp),
    Add,
    Concat(usize),
}

#[derive(Debug)]
pub(super) struct Instruction<'a> {
    op: Op<'a>,
    sources: Vec<usize>,
    temporal: bool,
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub(super) enum Pass {
    All,
    Static,
    Temporal,
}

impl<'a> Converted<'a> {
    // Local balancing observes the pooled activation, before converting it to spikes.
    // A second consumer of the ReLU must still see the unpooled activation.
    pub(super) fn pool_before_spike(&mut self) {
        let mut pools = vec![None; self.ops.len() + 1];
        let mut users = vec![0usize; self.ops.len() + 1];
        for step in &self.ops {
            for &src in &step.sources {
                users[src] += 1;
            }
            if let Op::MaxPool2d(pool) = step.op {
                let src = step.sources[0];
                if src != 0 && matches!(self.ops[src - 1].op, Op::Spike(..)) {
                    pools[src] = Some(pool);
                }
            }
        }
        if pools.iter().all(Option::is_none) {
            return;
        }
        self.cache = vec![false];
        self.last_user = vec![0];
        let mut slots = vec![0];
        for (idx, step) in std::mem::take(&mut self.ops).into_iter().enumerate() {
            let first = step.sources[0];
            let movable = |i: usize| pools[i].filter(|_| users[i] == 1);
            let next = if matches!(step.op, Op::MaxPool2d(_)) && movable(first).is_some() {
                slots[first]
            } else if let Some(pool) = movable(idx + 1) {
                let src = self.emit(Op::MaxPool2d(pool), vec![slots[first]]);
                self.emit(step.op, vec![src])
            } else {
                self.emit(step.op, step.sources.iter().map(|&i| slots[i]).collect())
            };
            slots.push(next);
        }
        self.output = slots[self.output];
    }

    fn temporal(&self, slot: usize) -> bool {
        slot != 0 && self.ops[slot - 1].temporal
    }

    pub(super) fn emit(&mut self, op: Op<'a>, sources: Vec<usize>) -> usize {
        let slot = self.ops.len() + 1;
        let temporal = matches!(op, Op::Spike(..)) || sources.iter().any(|&src| self.temporal(src));
        for &src in &sources {
            self.last_user[src] = slot;
            self.cache[src] |= temporal && !self.temporal(src);
        }
        self.ops.push(Instruction {
            op,
            sources,
            temporal,
        });
        self.last_user.push(0);
        self.cache.push(false);
        slot
    }

    pub(super) fn sequential(
        &mut self,
        model: &'a Sequential,
        prefix: &str,
        mut source: usize,
    ) -> Result<usize> {
        if model.is_training() {
            return Err(invalid("convert a Sequential in eval mode"));
        }
        let mut skip = false;
        for (i, (name, module)) in model.iter_named().enumerate() {
            if module.is_training() {
                return Err(invalid("all converted modules must be in eval mode"));
            }
            if skip {
                skip = false;
                continue;
            }
            let path = format!("{prefix}{name}");
            let layer = Layer::Child(model, i);
            if let (Some(linear), Some(bn)) = (
                layer.get::<nn::Linear>(),
                model.get_as::<nn::BatchNorm1d>(i + 1),
            ) && linear.out_features() == bn.num_features()
                && matches!(linear.weight.dtype(), DType::F32 | DType::F64)
                && !bn.named_buffers().is_empty()
            {
                source = self.emit(
                    Op::LinearBn(Box::new(nn::fuse_linear_bn_eval(linear, bn)?)),
                    vec![source],
                );
                skip = true;
            } else if let (Some(conv), Some(bn)) = (
                layer.get::<nn::Conv2d>(),
                model.get_as::<nn::BatchNorm2d>(i + 1),
            ) && matches!(conv.weight.dtype(), DType::F32 | DType::F64)
                && !bn.named_buffers().is_empty()
            {
                source = self.emit(
                    Op::ConvBn(Box::new(nn::fuse_conv_bn_eval(conv, bn)?)),
                    vec![source],
                );
                skip = true;
            } else {
                source = self.compile(layer, &path, source)?;
            }
        }
        Ok(source)
    }

    pub(super) fn compile(
        &mut self,
        layer: Layer<'a>,
        path: &str,
        mut source: usize,
    ) -> Result<usize> {
        let module = layer.module();
        if module.is_training() {
            return Err(invalid("all converted modules must be in eval mode"));
        }
        macro_rules! supported {
            ($($t:ty),+ $(,)?) => {$(layer.get::<$t>().is_some())||+};
        }
        if let Some(child) = layer.get::<Sequential>() {
            return self.sequential(child, &format!("{path}."), source);
        }
        if let Some(residual) = layer.get::<nn::Residual<Sequential>>() {
            let branch = self.sequential(&residual.branch, &format!("{path}.branch."), source)?;
            return Ok(self.emit(Op::Add, vec![source, branch]));
        }
        let op = if supported!(nn::Relu, nn::LinearRelu, nn::Relu6) {
            if let Some(fused) = layer.get::<nn::LinearRelu>() {
                source = self.emit(Op::Layer(&fused.linear), vec![source]);
            }
            let id = self.scales.len();
            self.scales.push((path.to_string(), 0.));
            Op::Spike(id, layer.get::<nn::Relu6>().is_some())
        } else if let Some(pool) = layer.get::<nn::MaxPool2d>() {
            Op::MaxPool2d(pool)
        } else if supported!(
            nn::Linear,
            super::ChannelVoltageScaler,
            nn::Conv2d,
            nn::ConvNd,
            nn::ConfiguredConv1d,
            nn::ConfiguredConv2d,
            nn::ConfiguredConv3d,
            nn::ConvTranspose1d,
            nn::ConvTranspose2d,
            nn::ConvTranspose3d,
            nn::BatchNorm1d,
            nn::BatchNorm2d,
            nn::BatchNorm3d,
            nn::Flatten,
            nn::Unflatten,
            nn::ChannelShuffle,
            nn::AvgPool1d,
            nn::AvgPool2d,
            nn::AvgPool3d,
            nn::MaxPool1d,
            nn::MaxPool3d,
            nn::PoolNd,
            nn::AdaptiveAvgPool1d,
            nn::AdaptiveAvgPool2d,
            nn::AdaptiveAvgPool3d,
            nn::AdaptiveMaxPool1d,
            nn::AdaptiveMaxPool2d,
            nn::AdaptiveMaxPool3d,
            nn::AdaptivePoolNd,
            nn::ReflectionPad1d,
            nn::ReflectionPad2d,
            nn::ReflectionPad3d,
            nn::ReplicationPad1d,
            nn::ReplicationPad2d,
            nn::ReplicationPad3d,
            nn::CircularPad1d,
            nn::CircularPad2d,
            nn::CircularPad3d,
            nn::ZeroPad1d,
            nn::ZeroPad2d,
            nn::ZeroPad3d,
            nn::ConstantPad1d,
            nn::ConstantPad2d,
            nn::ConstantPad3d,
            nn::Upsample,
            nn::UpsamplingNearest2d,
            nn::UpsamplingBilinear2d,
            nn::PixelShuffle,
            nn::PixelUnshuffle,
            nn::Unfold,
            nn::Fold,
            nn::Identity,
            nn::Dropout,
            nn::ChannelDropout,
            nn::Dropout1d,
            nn::Dropout2d,
            nn::Dropout3d,
            nn::AlphaDropout,
            nn::FeatureAlphaDropout
        ) {
            Op::Layer(module)
        } else {
            return Err(invalid(&format!(
                "unsupported conversion at {path} ({})",
                module.module_type_name()
            )));
        };
        Ok(self.emit(op, vec![source]))
    }

    /// Repeated static inputs retain only the boundary between static and
    /// temporal subgraphs. All other slots are freed after their last user.
    pub(super) fn execute(
        &self,
        pass: Pass,
        slots: &mut [Option<Tensor>],
        mut spike: impl FnMut(usize, &Tensor, bool) -> Result<Tensor>,
    ) -> Result<()> {
        for (i, step) in self.ops.iter().enumerate() {
            if pass != Pass::All && step.temporal != (pass == Pass::Temporal) {
                continue;
            }
            let slot = i + 1;
            let input = |n: usize| slots[step.sources[n]].as_ref().expect("live graph input");
            let x = input(0);
            let y = match &step.op {
                Op::Layer(layer) => layer.forward(x)?,
                Op::LinearBn(layer) if x.ndim() == 2 => layer.forward(x)?,
                Op::LinearBn(_) => {
                    return Err(invalid("Linear + BatchNorm1d conversion expects [N,F]"));
                }
                Op::ConvBn(layer) => layer.forward(x)?,
                Op::MaxPool2d(layer) => layer.forward(x)?,
                Op::Spike(id, capped) => spike(*id, x, *capped)?,
                Op::External(op) => op.forward(input)?,
                Op::Add => x.add(input(1))?,
                Op::Concat(axis) => Tensor::concat(
                    &(0..step.sources.len())
                        .map(|n| input(n).clone())
                        .collect::<Vec<_>>(),
                    *axis,
                )?,
            };
            for &src in &step.sources {
                if self.last_user[src] == slot && (pass == Pass::All || !self.cache[src]) {
                    slots[src] = None;
                }
            }
            slots[slot] = Some(y);
        }
        Ok(())
    }
}
