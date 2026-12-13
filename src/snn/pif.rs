use super::{Model, Scalar, Solver};
use crate::{Error, Result};

/// Perfect integrator. Current charges a capacitor without a leak. The reset
/// clamp may end partway through a frame, leaving the rest for integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PifConfig {
    pub dt: f64,
    pub capacitance: f64,
    pub bias: f64,
    pub threshold: f64,
    pub reset_voltage: f64,
    pub refractory: f64,
    pub soft_reset: bool,
}
impl Default for PifConfig {
    fn default() -> Self {
        Self {
            dt: 1.,
            capacitance: 1.,
            bias: 0.,
            threshold: 1.,
            reset_voltage: 0.,
            refractory: 0.,
            soft_reset: false,
        }
    }
}
impl PifConfig {
    fn time_tolerance(&self, dt: f64) -> f64 {
        (8. * f64::EPSILON * self.refractory * (self.refractory / dt).max(1.)).min(dt * 1e-7)
    }
}
impl Model<2> for PifConfig {
    const RESET: bool = true;
    fn validate(&self) -> Result<()> {
        if ![
            self.dt,
            self.threshold,
            self.capacitance,
            self.bias,
            self.reset_voltage,
            self.refractory,
        ]
        .iter()
        .all(|x| x.is_finite())
            || self.dt <= 0.
            || self.capacitance <= 0.
            || self.refractory < 0.
            || self.reset_voltage >= self.threshold
        {
            return Err(Error::InvalidArgument("PIF requires positive dt and capacitance, nonnegative refractory time and reset below threshold".into()));
        }
        Ok(())
    }
    fn validate_state(&self, s: [f64; 2]) -> Result<()> {
        if s[1] < 0. {
            return Err(Error::InvalidArgument("negative refractory time".into()));
        }
        Ok(())
    }
    fn dt(&self) -> f64 {
        self.dt
    }
    fn can_fire<S: Scalar>(&self, state: [S; 2], dt: f64) -> bool {
        state[1].value() < dt - self.time_tolerance(dt)
    }
    fn high_precision_state(&self, index: usize) -> bool {
        index == 1
    }
    fn names(&self) -> [&'static str; 2] {
        ["v", "refractory_left"]
    }
    fn threshold(&self) -> f64 {
        self.threshold
    }
    fn initial(&self) -> [f64; 2] {
        [self.reset_voltage, 0.]
    }
    fn derivatives<S: Scalar>(&self, s: [S; 2], u: [S; 3]) -> [S; 2] {
        if s[1].value() > 0. {
            [S::constant(0.), S::constant(-1.)]
        } else {
            [(u[0] + self.bias) / self.capacitance, S::constant(0.)]
        }
    }
    fn integrate<S: Scalar>(&self, s: [S; 2], u: [S; 3], dt: f64, _: Solver) -> [S; 2] {
        if !self.can_fire(s, dt) {
            let left = if s[1].value() > dt + self.time_tolerance(dt) {
                s[1] - dt
            } else {
                S::constant(0.)
            };
            return [s[0], left];
        }
        let active = S::constant(dt) - s[1];
        [
            s[0] + (u[0] + self.bias) / self.capacitance * active,
            S::constant(0.),
        ]
    }
    fn reset<S: Scalar>(&self, [v, left]: [S; 2], spike: S) -> [S; 2] {
        let voltage = if self.soft_reset {
            v - spike * (self.threshold - self.reset_voltage)
        } else {
            v * (S::constant(1.) - spike) + spike * self.reset_voltage
        };
        [voltage, left + spike * self.refractory]
    }
}
