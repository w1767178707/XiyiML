use super::*;
use xiyiml::optim::{
    AdadeltaConfig, AdagradConfig, AdamConfig, AdamaxConfig, RmspropConfig, SgdConfig,
};

/// Device configuration converted from a CPU optimizer configuration.
/// Learning rate, weight decay and momentum (or beta1) can differ by group.
#[derive(Debug, Clone, Copy)]
pub struct GpuOptimizerConfig {
    pub(super) kind: OptimizerKind,
    pub(in crate::accelerate) rate: f64,
    pub(super) decay: f64,
    // For Adagrad the first coefficient is the learning-rate decay.
    pub(in crate::accelerate) first: f64,
    pub(super) second: f64,
    pub(super) epsilon: f64,
    pub(super) flags: u32,
}

use OptimizerKind::{Adadelta, Adagrad, Adam, Adamax, Rmsprop, Sgd};

macro_rules! config {
    ($name:ident,$kind:ident,|$c:ident|$first:expr,$second:expr,$eps:expr,$flags:expr) => {
        impl From<$name> for GpuOptimizerConfig {
            fn from($c: $name) -> Self {
                Self {
                    kind: $kind,
                    rate: $c.learning_rate,
                    decay: $c.weight_decay,
                    first: $first,
                    second: $second,
                    epsilon: $eps,
                    flags: $flags,
                }
            }
        }
    };
}

config!(
    SgdConfig,
    Sgd,
    |c| c.momentum,
    c.dampening,
    0.,
    u32::from(c.nesterov)
);
config!(
    AdamConfig,
    Adam,
    |c| c.beta1,
    c.beta2,
    c.epsilon,
    u32::from(c.decoupled_weight_decay) | (u32::from(c.amsgrad) << 1)
);
config!(
    RmspropConfig,
    Rmsprop,
    |c| c.momentum,
    c.alpha,
    c.epsilon,
    u32::from(c.centered)
);
config!(
    AdagradConfig,
    Adagrad,
    |c| c.learning_rate_decay,
    c.initial_accumulator,
    c.epsilon,
    0
);
config!(AdadeltaConfig, Adadelta, |c| 0., c.rho, c.epsilon, 0);
config!(AdamaxConfig, Adamax, |c| c.beta1, c.beta2, c.epsilon, 0);

impl GpuOptimizerConfig {
    pub(super) fn tag(self) -> u32 {
        match self.kind {
            Sgd => 0,
            Adam => 1,
            Rmsprop => 2,
            Adagrad => 3,
            Adadelta => 4,
            Adamax => 5,
            _ => unreachable!("private GPU optimizer kind"),
        }
    }
    pub(super) fn rows(self) -> usize {
        match self.kind {
            Sgd | Adagrad => 1,
            Adam if self.flags & 2 != 0 => 3,
            Rmsprop if self.flags != 0 => 3,
            _ => 2,
        }
    }
    pub(super) fn allows_momentum(self) -> bool {
        matches!(self.kind, Sgd | Rmsprop | Adam | Adamax)
    }
    pub(in crate::accelerate) fn validate<T: CableTensor>(self) -> Result<()> {
        let real = |v: f64| if T::DOUBLE { v } else { (v as f32) as f64 };
        let invalid_num = |v: f64| !real(v).is_finite() || v < 0. || (v > 0. && real(v) == 0.);
        if [self.rate, self.decay, self.first, self.second, self.epsilon]
            .into_iter()
            .any(invalid_num)
            || !real(real(self.rate) * real(self.decay)).is_finite()
            || self.kind != Sgd && self.epsilon == 0.
            || self.kind != Adagrad && real(self.second) >= 1.
            || self.allows_momentum() && real(self.first) >= 1.
            || match self.kind {
                Sgd => {
                    self.flags > 1
                        || self.epsilon != 0.
                        || self.flags == 1 && (self.first == 0. || self.second != 0.)
                }
                Adam => self.flags > 3,
                Rmsprop => self.flags > 1,
                Adadelta => self.first != 0. || self.flags != 0,
                _ => self.flags != 0,
            }
        {
            return Err(invalid(
                "invalid or unrepresentable GPU optimizer coefficients",
            ));
        }
        Ok(())
    }
    pub(super) fn uniform<T: CableTensor>(self, n: usize, step: u64, first: bool) -> [u32; 20] {
        let mut cfg = [0; 20];
        cfg[..4].copy_from_slice(&[n as u32, u32::from(first), self.tag(), self.flags]);
        let mut values = [
            self.rate,
            self.decay,
            self.first,
            self.second,
            self.epsilon,
            1.,
            1.,
            0.,
        ];
        match self.kind {
            Adagrad => values[0] /= 1. + (step - 1) as f64 * self.first,
            Adam | Adamax => {
                values[5] = 1. - self.first.powf(step as f64);
                values[6] = 1. - self.second.powf(step as f64);
            }
            _ => {}
        }
        if T::DOUBLE {
            cfg[4..].copy_from_slice(bytemuck::cast_slice(&values));
        } else {
            cfg[4..12].copy_from_slice(&values.map(|v| (v as f32).to_bits()));
        }
        cfg
    }
}
