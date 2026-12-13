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
