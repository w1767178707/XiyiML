use super::dynamics::{Model, Scalar, Solver, integrate};
use crate::{Error, Result};

fn validate(positive: &[f64], other: &[f64], threshold: f64, reset: f64) -> Result<()> {
    if !positive.iter().all(|x| x.is_finite() && *x > 0.)
        || !other.iter().all(|x| x.is_finite())
        || !threshold.is_finite()
        || !reset.is_finite()
        || reset >= threshold
    {
        return Err(Error::InvalidArgument(
            "neuron parameters must be finite, time scales and capacitance positive, and reset below threshold".into(),
        ));
    }
    Ok(())
}

fn reset_voltage<S: Scalar>(v: S, spike: S, threshold: f64, reset: f64, soft: bool) -> S {
    if soft {
        v - spike * (threshold - reset)
    } else {
        v * (S::constant(1.) - spike) + spike * reset
    }
}

/// Adaptive exponential integrate-and-fire neuron, with state [V, w].
/// Units are ms, mV, pF, nS and pA. The default cutoff is V_T + 5 Δ_T.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdExConfig {
    pub dt: f64,
    pub capacitance: f64,
    pub g_leak: f64,
    pub e_leak: f64,
    pub v_t: f64,
    pub delta_t: f64,
    pub tau_w: f64,
    /// Subthreshold adaptation conductance.
    pub a: f64,
    /// Adaptation current increment per spike.
    pub b: f64,
    pub threshold: f64,
    pub v_reset: f64,
    /// Preserve overshoot by subtracting the difference between cutoff and reset.
    pub soft_reset: bool,
}

impl Default for AdExConfig {
    fn default() -> Self {
        Self {
            dt: 0.1,
            capacitance: 281.,
            g_leak: 30.,
            e_leak: -70.6,
            v_t: -50.4,
            delta_t: 2.,
            tau_w: 144.,
            a: 4.,
            b: 80.5,
            threshold: -40.4,
            v_reset: -70.6,
            soft_reset: false,
        }
    }
}

impl Model<2> for AdExConfig {
    const RESET: bool = true;

    fn validate(&self) -> Result<()> {
        validate(
            &[
                self.dt,
                self.capacitance,
                self.g_leak,
                self.delta_t,
                self.tau_w,
            ],
            &[self.v_t, self.e_leak, self.a, self.b],
            self.threshold,
            self.v_reset,
        )?;
        if self.threshold <= self.v_t
            || !((self.threshold - self.v_t) / self.delta_t)
                .exp()
                .is_finite()
        {
            return Err(Error::InvalidArgument(
                "AdEx cutoff must exceed v_t and give a finite exponential current".into(),
            ));
        }
        Ok(())
    }

    fn initial(&self) -> [f64; 2] {
        [self.e_leak, 0.]
    }
    fn names(&self) -> [&'static str; 2] {
        ["v", "w"]
    }
    fn threshold(&self) -> f64 {
        self.threshold
    }
    fn dt(&self) -> f64 {
        self.dt
    }

    fn derivatives<S: Scalar>(&self, [v, w]: [S; 2], drive: [S; 3]) -> [S; 2] {
        // Intermediate Runge–Kutta stages may cross the spike cutoff.
        let v = if v.value() > self.threshold {
            S::constant(self.threshold)
        } else {
            v
        };
        let leak = (v - self.e_leak) * self.g_leak;
        let activation = ((v - self.v_t) / self.delta_t).exp() * (self.g_leak * self.delta_t);
        [
            (drive[0] - leak + activation - w) / self.capacitance,
            ((v - self.e_leak) * self.a - w) / self.tau_w,
        ]
    }

    fn reset<S: Scalar>(&self, [v, w]: [S; 2], spike: S) -> [S; 2] {
        [
            reset_voltage(v, spike, self.threshold, self.v_reset, self.soft_reset),
            w + spike * self.b,
        ]
    }
}

/// Izhikevich (2003) cortical neuron, with state [V, u] and time in ms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IzhikevichConfig {
    pub dt: f64,
    /// Signed rate coefficient, including inhibition-induced bursting regimes.
    pub a: f64,
    pub b: f64,
    /// Voltage reset after a spike.
    pub c: f64,
    /// Recovery increment after a spike.
    pub d: f64,
    pub threshold: f64,
    pub v_initial: f64,
    pub soft_reset: bool,
    /// In Euler mode, evaluate the recovery drive at the newly charged voltage
    /// as in SpikingJelly's sequential voltage and adaptation updates.
    pub recovery_after_voltage: bool,
}

impl Default for IzhikevichConfig {
    fn default() -> Self {
        Self {
            dt: 0.1,
            a: 0.02,
            b: 0.2,
            c: -65.,
            d: 8.,
            threshold: 30.,
            v_initial: -65.,
            soft_reset: false,
            recovery_after_voltage: false,
        }
    }
}

impl Model<2> for IzhikevichConfig {
    const RESET: bool = true;

    fn validate(&self) -> Result<()> {
        validate(
            &[self.dt],
            &[
                self.a,
                self.b,
                self.d,
                self.v_initial,
                self.b * self.v_initial,
            ],
            self.threshold,
            self.c,
        )
    }

    fn initial(&self) -> [f64; 2] {
        [self.v_initial, self.b * self.v_initial]
    }
    fn names(&self) -> [&'static str; 2] {
        ["v", "u"]
    }
    fn threshold(&self) -> f64 {
        self.threshold
    }
    fn dt(&self) -> f64 {
        self.dt
    }

    fn derivatives<S: Scalar>(&self, [v, u]: [S; 2], drive: [S; 3]) -> [S; 2] {
        [
            v * v * 0.04 + v * 5. + 140. - u + drive[0],
            (v * self.b - u) * self.a,
        ]
    }

    fn integrate<S: Scalar>(
        &self,
        state: [S; 2],
        drive: [S; 3],
        dt: f64,
        solver: Solver,
    ) -> [S; 2] {
        let mut next = integrate(self, state, drive, dt, solver);
        if self.recovery_after_voltage && matches!(solver, Solver::Euler) {
            next[1] = state[1] + (next[0] * self.b - state[1]) * (dt * self.a);
        }
        next
    }

    fn reset<S: Scalar>(&self, [v, u]: [S; 2], spike: S) -> [S; 2] {
        [
            reset_voltage(v, spike, self.threshold, self.c, self.soft_reset),
            u + spike * self.d,
        ]
    }
}

/// Smith et al. (2000) integrate-and-fire-or-burst neuron, state [V, h].
/// Currents in µA/cm², capacitance in µF/cm², conductances in mS/cm².
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IfbConfig {
    pub dt: f64,
    pub capacitance: f64,
    pub g_leak: f64,
    pub e_leak: f64,
    pub g_t: f64,
    pub e_t: f64,
    /// T-type calcium channel activation boundary in mV.
    pub v_h: f64,
    pub tau_recovery: f64,
    pub tau_inactivation: f64,
    pub threshold: f64,
    pub v_reset: f64,
    pub soft_reset: bool,
}

impl Default for IfbConfig {
    fn default() -> Self {
        Self {
            dt: 0.1,
            capacitance: 2.,
            g_leak: 0.035,
            e_leak: -65.,
            g_t: 0.07,
            e_t: 120.,
            v_h: -60.,
            tau_recovery: 100.,
            tau_inactivation: 20.,
            threshold: -35.,
            v_reset: -50.,
            soft_reset: false,
        }
    }
}

impl Model<2> for IfbConfig {
    const RESET: bool = true;

    fn validate(&self) -> Result<()> {
        validate(
            &[
                self.dt,
                self.capacitance,
                self.g_leak,
                self.tau_recovery,
                self.tau_inactivation,
            ],
            &[self.e_leak, self.v_h, self.g_t, self.e_t],
            self.threshold,
            self.v_reset,
        )?;
        if self.g_t < 0. {
            return Err(Error::InvalidArgument(
                "T-type conductance cannot be negative".into(),
            ));
        }
        Ok(())
    }

    fn validate_state(&self, [_, h]: [f64; 2]) -> Result<()> {
        if !(0. ..=1.).contains(&h) {
            return Err(Error::InvalidArgument("IFB h must be in [0, 1]".into()));
        }
        Ok(())
    }

    fn initial(&self) -> [f64; 2] {
        [self.e_leak, f64::from(self.e_leak <= self.v_h)]
    }
    fn names(&self) -> [&'static str; 2] {
        ["v", "h"]
    }
    fn threshold(&self) -> f64 {
        self.threshold
    }
    fn dt(&self) -> f64 {
        self.dt
    }

    fn derivatives<S: Scalar>(&self, [v, h]: [S; 2], drive: [S; 3]) -> [S; 2] {
        let leak = (v - self.e_leak) * self.g_leak;
        let (calcium, dh) = if v.value() > self.v_h {
            (h * self.g_t * (v - self.e_t), -h / self.tau_inactivation)
        } else {
            (S::constant(0.), (S::constant(1.) - h) / self.tau_recovery)
        };
        [(drive[0] - leak - calcium) / self.capacitance, dh]
    }

    fn reset<S: Scalar>(&self, [v, h]: [S; 2], spike: S) -> [S; 2] {
        [
            reset_voltage(v, spike, self.threshold, self.v_reset, self.soft_reset),
            h,
        ]
    }
}

/// Conductance-based LIF with state [V, g_e, g_i] and input [I, Δg_e, Δg_i].
/// Synaptic events add nS at frame onset. Conductances decay between events,
/// including across resets. Other units are ms, mV, pF and pA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConductanceConfig {
    pub dt: f64,
    pub capacitance: f64,
    pub g_leak: f64,
    pub e_leak: f64,
    pub e_exc: f64,
    pub e_inh: f64,
    pub tau_exc: f64,
    pub tau_inh: f64,
    pub threshold: f64,
    pub v_reset: f64,
    pub soft_reset: bool,
}

impl Default for ConductanceConfig {
    fn default() -> Self {
        Self {
            dt: 0.1,
            capacitance: 250.,
            g_leak: 250. / 15.,
            e_leak: -70.,
            e_exc: 0.,
            e_inh: -85.,
            tau_exc: 0.2,
            tau_inh: 2.,
            threshold: -55.,
            v_reset: -70.,
            soft_reset: false,
        }
    }
}

impl Model<3> for ConductanceConfig {
    const RESET: bool = true;
    const CHANNELS: usize = 3;

    fn validate(&self) -> Result<()> {
        validate(
            &[
                self.dt,
                self.capacitance,
                self.g_leak,
                self.tau_exc,
                self.tau_inh,
            ],
            &[self.e_leak, self.e_exc, self.e_inh],
            self.threshold,
            self.v_reset,
        )
    }

    fn validate_drive(&self, [_, exc, inh]: [f64; 3]) -> Result<()> {
        if !(exc >= 0. && inh >= 0.) {
            return Err(Error::InvalidArgument(
                "conductance increments must be nonnegative".into(),
            ));
        }
        Ok(())
    }

    fn validate_state(&self, [_, exc, inh]: [f64; 3]) -> Result<()> {
        if !(exc >= 0. && inh >= 0.) {
            return Err(Error::InvalidArgument(
                "synaptic conductances must be nonnegative".into(),
            ));
        }
        Ok(())
    }

    fn initial(&self) -> [f64; 3] {
        [self.e_leak, 0., 0.]
    }
    fn names(&self) -> [&'static str; 3] {
        ["v", "g_e", "g_i"]
    }
    fn threshold(&self) -> f64 {
        self.threshold
    }
    fn dt(&self) -> f64 {
        self.dt
    }

    fn inject<S: Scalar>(&self, [v, exc, inh]: [S; 3], drive: [S; 3]) -> [S; 3] {
        [v, exc + drive[1], inh + drive[2]]
    }

    fn derivatives<S: Scalar>(&self, [v, exc, inh]: [S; 3], drive: [S; 3]) -> [S; 3] {
        let leak = (v - self.e_leak) * self.g_leak;
        let synaptic = exc * (v - self.e_exc) + inh * (v - self.e_inh);
        [
            (drive[0] - leak - synaptic) / self.capacitance,
            -exc / self.tau_exc,
            -inh / self.tau_inh,
        ]
    }

    fn reset<S: Scalar>(&self, [v, exc, inh]: [S; 3], spike: S) -> [S; 3] {
        [
            reset_voltage(v, spike, self.threshold, self.v_reset, self.soft_reset),
            exc,
            inh,
        ]
    }
}
