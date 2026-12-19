use super::super::{
    layer::{WsConv2d, WsLinear},
    online::{OnlineLif, OtttSequential},
};
use super::{
    Dropout, FunctionalState, Module, NeuronConfig, Result, Rng, Sequential, Tensor, VggDepth,
    invalid, nn, product,
};

#[derive(Clone, Copy, Debug)]
pub enum OtttVggLayout {
    /// Three average pooling stages, used by the online VGG-WS classifier.
    Small,
    Vgg(VggDepth),
}

#[derive(Clone, Copy, Debug)]
pub struct OtttVggConfig {
    pub layout: OtttVggLayout,
    pub weight_standardization: bool,
    pub in_channels: usize,
    pub classes: usize,
    pub width: usize,
    pub pooled_side: usize,
    /// Two hidden layers with this width and 7x7 pooling. None uses the light head.
    pub hidden: Option<usize>,
    pub dropout: f64,
    pub tau: f64,
    pub decay_input: bool,
    pub neuron: NeuronConfig,
}

#[derive(Debug)]
struct Scale(f64);
impl Module for Scale {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.scale(self.0)
    }
    fn forward_with_state(&self, x: &Tensor, _: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

impl OtttSequential {
    /// One online training frame. Pass `false` for an empty stream, then
    /// `true` to consume the previous call's outputs after slot zero.
    /// Voltages, traces and locked masks are detached between frames.
    pub fn online_graph<'a>(&'a self, continuing: bool) -> Result<nn::ForwardGraph<'a>> {
        let layers = self.layers();
        if !self.is_training() {
            return Err(invalid());
        }
        let mut slots = 0;
        for (i, m) in layers.iter().enumerate() {
            if let Some(cell) = layers.get_as::<OnlineLif>(i) {
                slots += 1 + usize::from(cell.track);
            } else if layers.get_as::<Dropout>(i).is_some() && m.is_training() {
                slots += 1;
            }
        }
        nn::ForwardGraph::build_multi(if continuing { slots + 1 } else { 1 }, |g, inputs| {
            let mut x = inputs[0];
            let mut outputs = vec![x];
            let mut trace = None;
            for (i, module) in layers.iter().enumerate() {
                let layer = layers.get_any(i).ok_or_else(invalid)?;
                if let Some(lif) = layer.downcast_ref::<OnlineLif>() {
                    let prior = if continuing {
                        Some(g.detach(inputs[outputs.len()])?)
                    } else {
                        None
                    };
                    let (spikes, v) = lif.graph_step.append(g, x, prior)?;
                    outputs.push(g.detach(v)?);
                    x = spikes;
                    trace = if lif.track {
                        let t = if continuing {
                            let prev = g.affine(inputs[outputs.len()], lif.retention, 0.)?;
                            g.add(prev, x)?
                        } else {
                            x
                        };
                        let t = g.detach(t)?;
                        outputs.push(t);
                        Some(t)
                    } else {
                        None
                    };
                    continue;
                }
                if let Some(dropout) = layer.downcast_ref::<Dropout>() {
                    if !module.is_training() {
                        continue;
                    }
                    let mask = if continuing {
                        inputs[outputs.len()]
                    } else {
                        let ones = g.affine(x, 0., 1.)?;
                        let ones = g.unsqueeze(ones, 1)?;
                        let mask = g.apply(ones, dropout)?;
                        g.squeeze(mask, Some(1))?
                    };
                    let mask = g.detach(mask)?;
                    outputs.push(mask);
                    x = g.mul(x, mask)?;
                    if let Some(t) = trace {
                        trace = Some(g.mul(t, mask)?);
                    }
                    continue;
                }
                let apply = |g: &mut nn::ForwardGraph<'a>, input| {
                    if let Some(scale) = layer.downcast_ref::<Scale>() {
                        return g.affine(input, scale.0, 0.);
                    }
                    macro_rules! supported {
                        ($($t:ty),*) => {$(
                            if let Some(op) = layer.downcast_ref::<$t>() {
                                return g.apply(input, op);
                            }
                        )*};
                    }
                    supported!(
                        nn::Conv2d,
                        WsConv2d,
                        nn::Linear,
                        WsLinear,
                        nn::AvgPool2d,
                        nn::MaxPool2d,
                        nn::AdaptiveAvgPool2d,
                        nn::Flatten
                    );
                    Err(crate::Error::InvalidArgument(format!(
                        "unsupported online layer {}",
                        module.module_type_name()
                    )))
                };
                let value = apply(g, x)?;
                if let Some(t) = trace.take() {
                    if module.parameters().is_empty() {
                        trace = Some(apply(g, t)?);
                        x = value;
                    } else {
                        // Exact forward values and the two replace_for_grad edges
                        // of SpikeTrace::project. Only the trace path contributes
                        // parameter gradients; its input derivative reaches spikes.
                        let constant = g.detach(x)?;
                        let delta = g.sub(x, constant)?;
                        let proxy = g.add(t, delta)?;
                        let projected = apply(g, proxy)?;
                        let constant = g.detach(projected)?;
                        let delta = g.sub(projected, constant)?;
                        let actual = g.detach(value)?;
                        x = g.add(actual, delta)?;
                    }
                } else {
                    x = value;
                }
            }
            outputs[0] = x;
            Ok(outputs)
        })
    }

    /// In evaluation mode each LIF scans the whole sequence and drops its
    /// trace. Only fold frame-independent modules with known semantics.
    pub(in crate::snn) fn evaluation_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        if self.is_training() {
            return Ok(None);
        }
        let layers = self.layers();
        let mut g = nn::ForwardGraph::new();
        let mut x = g.input();
        for (i, (name, module)) in layers.iter_named().enumerate() {
            let layer = layers.get_any(i).ok_or_else(invalid)?;
            if let Some(lif) = layer.downcast_ref::<OnlineLif>() {
                let spikes = g.apply(x, &lif.sequence)?;
                x = g.detach(spikes)?;
            } else if let Some(scale) = layer.downcast_ref::<Scale>() {
                x = g.affine(x, scale.0, 0.)?;
            } else if layer.is::<Dropout>() && !module.is_training() {
                continue;
            } else if layer.is::<nn::Conv2d>()
                || layer.is::<WsConv2d>()
                || layer.is::<nn::Linear>()
                || layer.is::<WsLinear>()
                || layer.is::<nn::MaxPool2d>()
                || layer.is::<nn::AvgPool2d>()
                || layer.is::<nn::AdaptiveAvgPool2d>()
                || layer
                    .downcast_ref::<nn::Flatten>()
                    .is_some_and(|f| f.start_dim() > 0)
            {
                let frames = g.flatten_range(x, 0, 1)?;
                let y = g.apply_child(frames, layers, name)?;
                x = g.restore_frames(y, x)?;
            } else {
                return Ok(None);
            }
        }
        Ok(Some(g))
    }
}

impl OtttVggConfig {
    pub fn new(layout: OtttVggLayout, classes: usize) -> Self {
        Self {
            layout,
            weight_standardization: true,
            in_channels: 3,
            classes,
            width: 64,
            pooled_side: 1,
            hidden: None,
            dropout: 0.,
            tau: 2.,
            decay_input: false,
            neuron: NeuronConfig {
                reset: super::super::Reset::Soft,
                detach_reset: true,
                ..NeuronConfig::default()
            },
        }
    }

    fn activate(self, net: &mut Sequential, dropout: f64, rng: &mut Rng) -> Result<()> {
        net.push(OnlineLif::ottt(self.tau, self.decay_input, self.neuron)?);
        if self.weight_standardization {
            net.push(Scale(2.74));
        }
        if dropout > 0. {
            net.push(Dropout::new(dropout, rng.next_u64())?);
        }
        Ok(())
    }

    pub fn build(self, rng: &mut Rng) -> Result<OtttSequential> {
        use nn::init::{self, FanMode, Nonlinearity};
        if !(0. ..1.).contains(&self.dropout) {
            return Err(invalid());
        }
        let side = if self.hidden.is_some() {
            7
        } else {
            self.pooled_side
        };
        let mut features = product(&[self.width, 8, side, side])?;
        product(&[features, self.hidden.unwrap_or(self.classes)])?;
        product(&[self.width, self.in_channels, 9])?;
        if let Some(h) = self.hidden {
            product(&[h, h])?;
            product(&[h, self.classes])?;
        }
        let mut net = Sequential::new();
        let mut input = self.in_channels;
        let stages = match self.layout {
            OtttVggLayout::Small => [1, 1, 2, 2, 2],
            OtttVggLayout::Vgg(depth) => depth.counts(),
        };
        for (stage, (count, mul)) in stages.into_iter().zip([1, 2, 4, 8, 8]).enumerate() {
            let output = self.width * mul;
            for _ in 0..count {
                let cfg = nn::Conv2dConfig {
                    in_channels: input,
                    out_channels: output,
                    padding: [1, 1],
                    ..Default::default()
                };
                if self.weight_standardization {
                    net.push(WsConv2d::new(cfg, true, 1e-4, rng)?);
                } else {
                    net.push(nn::Conv2d::new(cfg, rng)?);
                }
                self.activate(&mut net, self.dropout, rng)?;
                input = output;
            }
            match self.layout {
                OtttVggLayout::Vgg(_) => {
                    net.push(nn::MaxPool2d::new([2; 2], [2; 2], [0; 2])?);
                }
                OtttVggLayout::Small if (1..=3).contains(&stage) => {
                    net.push(nn::AvgPool2d::new([2; 2], [2; 2], [0; 2])?);
                }
                _ => {}
            }
        }
        net.push(nn::AdaptiveAvgPool2d::new([side; 2])?);
        net.push(nn::Flatten::new(1));
        if let Some(width) = self.hidden {
            for _ in 0..2 {
                if self.weight_standardization {
                    net.push(WsLinear::new(features, width, true, true, 1e-4, rng)?);
                } else {
                    net.push(nn::Linear::new(features, width, true, rng)?);
                }
                self.activate(&mut net, 0.5, rng)?;
                features = width;
            }
        }
        net.push(nn::Linear::new(features, self.classes, true, rng)?);
        for (name, p) in net.named_parameters() {
            if name.ends_with(".weight") {
                match p.ndim() {
                    4 => init::kaiming_normal(&p, FanMode::FanOut, Nonlinearity::Relu, rng)?,
                    2 => init::normal(&p, 0., 0.01, rng)?,
                    _ => return Err(invalid()),
                }
            } else if name.ends_with(".bias") {
                init::zeros(&p)?;
            }
        }
        Ok(net.into())
    }
}
