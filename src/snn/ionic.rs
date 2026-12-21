use super::dynamics::{Model, Scalar};
use crate::{Error, Result};

fn validate(positive: &[f64], conductances: &[f64], finite: &[f64]) -> Result<()> {
    if positive.iter().any(|&x| !x.is_finite() || x <= 0.) {
        return Err(Error::InvalidArgument(
            "time step, capacitance, gate rates and slope scales must be finite and positive"
                .into(),
        ));
    }
    if conductances.iter().any(|&g| !g.is_finite() || g < 0.) {
        return Err(Error::InvalidArgument(
            "conductances must be finite and nonnegative".into(),
        ));
    }
    if !finite.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidArgument("nonfinite neuron parameter".into()));
    }
    Ok(())
}

fn validate_gates(state: &[f64]) -> Result<()> {
    if !state[0].is_finite() || state[1..].iter().any(|g| !(0. ..=1.).contains(g)) {
        return Err(Error::InvalidArgument(
            "initial voltage must be finite and channel gates must be in [0, 1]".into(),
        ));
    }
    Ok(())
}

// x / (exp(x) - 1), with its derivative continuous at the removable singularity.
fn inverse_exprel<S: Scalar>(x: S) -> S {
    if x.value().abs() < 1e-3 {
        let square = x * x;
        S::constant(1.) - x * 0.5 + square * (S::constant(1. / 12.) - square / 720.)
    } else {
        x / x.exp_m1()
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rates<S> {
    pub open: S,
    pub close: S,
}

impl<S: Scalar> Rates<S> {
    fn steady(self) -> S {
        self.open / (self.open + self.close)
    }

    pub(super) fn change(self, gate: S) -> S {
        self.open * (S::constant(1.) - gate) - self.close * gate
    }
}

pub(super) fn hh_rates<S: Scalar>(v: S) -> [Rates<S>; 3] {
    [
        Rates {
            open: inverse_exprel(-(v + 40.) / 10.),
            close: (-(v + 65.) / 18.).exp() * 4.,
        },
        Rates {
            open: (-(v + 65.) / 20.).exp() * 0.07,
            close: S::constant(1.) / ((-(v + 35.) / 10.).exp() + 1.),
        },
        Rates {
            open: inverse_exprel(-(v + 55.) / 10.) * 0.1,
            close: (-(v + 65.) / 80.).exp() * 0.125,
        },
    ]
}

/// Squid axon in the absolute-voltage convention. State is `[v, m, h, n]`.
/// Units are ms, mV, µF/cm², mS/cm² and µA/cm². Gates start at equilibrium
/// for `v_init`. Set `rate_scale` to `3^((celsius - 6.3) / 10)` for temperature correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhConfig {
    pub dt: f64,
    pub capacitance: f64,
    pub g_na: f64,
    pub g_k: f64,
    pub g_leak: f64,
    pub e_na: f64,
    pub e_k: f64,
    pub e_leak: f64,
    pub rate_scale: f64,
    pub v_init: f64,
    pub threshold: f64,
}

impl Default for HhConfig {
    fn default() -> Self {
        Self {
            dt: 0.025,
            capacitance: 1.,
            g_na: 120.,
            g_k: 36.,
            g_leak: 0.3,
            e_na: 50.,
            e_k: -77.,
            e_leak: -54.387,
            rate_scale: 1.,
            v_init: -65.,
            threshold: 0.,
        }
    }
}

impl HhConfig {
    pub(super) fn conductances(&self) -> [f64; 3] {
        [self.g_na, self.g_k, self.g_leak]
    }

    pub(super) fn currents<S: Scalar>(&self, [v, m, h, n]: [S; 4], g: [S; 3]) -> [S; 3] {
        [
            m.powi(3) * h * g[0] * (v - self.e_na),
            n.powi(4) * g[1] * (v - self.e_k),
            (v - self.e_leak) * g[2],
        ]
    }

    pub(super) fn flow<S: Scalar>(&self, x: [S; 4], current: S, g: [S; 3]) -> [S; 4] {
        let [v, m, h, n] = x;
        let [sodium, inactivation, potassium] = hh_rates(v);
        let [i_na, i_k, i_leak] = self.currents(x, g);
        [
            (current - i_na - i_k - i_leak) / self.capacitance,
            sodium.change(m) * self.rate_scale,
            inactivation.change(h) * self.rate_scale,
            potassium.change(n) * self.rate_scale,
        ]
    }
}

impl Model<4> for HhConfig {
    fn validate(&self) -> Result<()> {
        validate(
            &[self.dt, self.capacitance, self.rate_scale],
            &[self.g_na, self.g_k, self.g_leak],
            &[
                self.e_na,
                self.e_k,
                self.e_leak,
                self.v_init,
                self.threshold,
            ],
        )?;
        self.validate_state(self.initial())
    }

    fn validate_state(&self, state: [f64; 4]) -> Result<()> {
        validate_gates(&state)
    }

    fn initial(&self) -> [f64; 4] {
        let [m, h, n] = hh_rates(self.v_init).map(Rates::steady);
        [self.v_init, m, h, n]
    }

    fn derivatives<S: Scalar>(&self, state: [S; 4], drive: [S; 3]) -> [S; 4] {
        self.flow(state, drive[0], self.conductances().map(S::constant))
    }

    fn names(&self) -> [&'static str; 4] {
        ["v", "m", "h", "n"]
    }

    fn threshold(&self) -> f64 {
        self.threshold
    }
    fn dt(&self) -> f64 {
        self.dt
    }
}

fn wb_rates<S: Scalar>(v: S) -> [Rates<S>; 3] {
    [
        Rates {
            open: inverse_exprel(-(v + 35.) / 10.),
            close: (-(v + 60.) / 18.).exp() * 4.,
        },
        Rates {
            open: (-(v + 58.) / 20.).exp() * 0.07,
            close: S::constant(1.) / ((-(v + 28.) / 10.).exp() + 1.),
        },
        Rates {
            open: inverse_exprel(-(v + 34.) / 10.) * 0.1,
            close: (-(v + 44.) / 80.).exp() * 0.125,
        },
    ]
}

/// Wang–Buzsáki fast-spiking interneuron (1996), in the units of [`HhConfig`].
/// State is `[v, h, n]`. Sodium activation m∞ is instantaneous.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WangBuzsakiConfig {
    pub dt: f64,
    pub capacitance: f64,
    pub g_na: f64,
    pub g_k: f64,
    pub g_leak: f64,
    pub e_na: f64,
    pub e_k: f64,
    pub e_leak: f64,
    pub phi: f64,
    pub v_init: f64,
    pub threshold: f64,
}

impl Default for WangBuzsakiConfig {
    fn default() -> Self {
        Self {
            dt: 0.02,
            capacitance: 1.,
            g_na: 35.,
            g_k: 9.,
            g_leak: 0.1,
            e_na: 55.,
            e_k: -90.,
            e_leak: -65.,
            phi: 5.,
            v_init: -65.,
            threshold: 0.,
        }
    }
}

impl Model<3> for WangBuzsakiConfig {
    fn validate(&self) -> Result<()> {
        validate(
            &[self.dt, self.capacitance, self.phi],
            &[self.g_na, self.g_k, self.g_leak],
            &[
                self.e_na,
                self.e_k,
                self.e_leak,
                self.v_init,
                self.threshold,
            ],
        )?;
        self.validate_state(self.initial())
    }

    fn validate_state(&self, state: [f64; 3]) -> Result<()> {
        validate_gates(&state)
    }

    fn initial(&self) -> [f64; 3] {
        let [_, h, n] = wb_rates(self.v_init);
        [self.v_init, h.steady(), n.steady()]
    }

    fn derivatives<S: Scalar>(&self, [v, h, n]: [S; 3], drive: [S; 3]) -> [S; 3] {
        let [sodium, inactivation, potassium] = wb_rates(v);
        let i_na = sodium.steady().powi(3) * h * self.g_na * (v - self.e_na);
        let i_k = n.powi(4) * self.g_k * (v - self.e_k);
        let i_leak = (v - self.e_leak) * self.g_leak;
        [
            (drive[0] - i_na - i_k - i_leak) / self.capacitance,
            inactivation.change(h) * self.phi,
            potassium.change(n) * self.phi,
        ]
    }

    fn names(&self) -> [&'static str; 3] {
        ["v", "h", "n"]
    }
    fn threshold(&self) -> f64 {
        self.threshold
    }
    fn dt(&self) -> f64 {
        self.dt
    }
}

/// Two-state Morris–Lecar membrane in the units of [`HhConfig`].
/// State is `[v, w]`. Calcium activation is instantaneous, potassium activation evolves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorrisLecarConfig {
    pub dt: f64,
    pub capacitance: f64,
    pub g_ca: f64,
    pub g_k: f64,
    pub g_leak: f64,
    pub e_ca: f64,
    pub e_k: f64,
    pub e_leak: f64,
    pub v1: f64,
    pub v2: f64,
    pub v3: f64,
    pub v4: f64,
    pub phi: f64,
    pub v_init: f64,
    pub threshold: f64,
}

impl Default for MorrisLecarConfig {
    fn default() -> Self {
        Self {
            dt: 0.05,
            capacitance: 20.,
            g_ca: 4.4,
            g_k: 8.,
            g_leak: 2.,
            e_ca: 120.,
            e_k: -84.,
            e_leak: -60.,
            v1: -1.2,
            v2: 18.,
            v3: 2.,
            v4: 30.,
            phi: 0.04,
            v_init: -60.,
            threshold: 0.,
        }
    }
}

impl MorrisLecarConfig {
    fn voltage_rate<S: Scalar>(&self, v: S, m: S, n: S, current: S) -> S {
        let i_ca = m * self.g_ca * (v - self.e_ca);
        let i_k = n * self.g_k * (v - self.e_k);
        let i_leak = (v - self.e_leak) * self.g_leak;
        (current - i_ca - i_k - i_leak) / self.capacitance
    }
}

fn gate_rate<S: Scalar>(gate: S, scaled: S, rate: f64) -> S {
    let steady = (scaled.tanh() + 1.) * 0.5;
    (steady - gate) * (scaled * 0.5).cosh() * rate
}

impl Model<2> for MorrisLecarConfig {
    fn validate(&self) -> Result<()> {
        validate(
            &[self.dt, self.capacitance, self.v2, self.v4, self.phi],
            &[self.g_ca, self.g_k, self.g_leak],
            &[
                self.e_ca,
                self.e_k,
                self.e_leak,
                self.v1,
                self.v3,
                self.v_init,
                self.threshold,
            ],
        )?;
        self.validate_state(self.initial())
    }

    fn validate_state(&self, state: [f64; 2]) -> Result<()> {
        validate_gates(&state)
    }

    fn initial(&self) -> [f64; 2] {
        let w = 0.5 * (1. + ((self.v_init - self.v3) / self.v4).tanh());
        [self.v_init, w]
    }

    fn derivatives<S: Scalar>(&self, [v, w]: [S; 2], drive: [S; 3]) -> [S; 2] {
        let m_inf = (((v - self.v1) / self.v2).tanh() + 1.) * 0.5;
        [
            self.voltage_rate(v, m_inf, w, drive[0]),
            gate_rate(w, (v - self.v3) / self.v4, self.phi),
        ]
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
}

/// Three-state Morris–Lecar membrane `[v, m, n]` with dynamic calcium and potassium
/// gates. `membrane.phi` controls the potassium gate. Parameters and initial state
/// default to the Physiome Morris–Lecar complete model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorrisLecarFullConfig {
    pub membrane: MorrisLecarConfig,
    pub lambda_m: f64,
    pub m_init: f64,
    pub n_init: f64,
}

impl Default for MorrisLecarFullConfig {
    fn default() -> Self {
        Self {
            membrane: MorrisLecarConfig {
                dt: 0.025,
                g_ca: 4.,
                e_ca: 100.,
                e_k: -70.,
                e_leak: -50.,
                v1: 0.,
                v2: 15.,
                v3: 10.,
                v4: 10.,
                phi: 0.1,
                v_init: -50.,
                ..Default::default()
            },
            lambda_m: 1.,
            m_init: 0.1,
            n_init: 0.1,
        }
    }
}

impl Model<3> for MorrisLecarFullConfig {
    fn validate(&self) -> Result<()> {
        self.membrane.validate()?;
        validate(&[self.lambda_m], &[], &[])?;
        self.validate_state(self.initial())
    }
    fn initial(&self) -> [f64; 3] {
        [self.membrane.v_init, self.m_init, self.n_init]
    }
    fn validate_state(&self, state: [f64; 3]) -> Result<()> {
        validate_gates(&state)
    }
    fn derivatives<S: Scalar>(&self, [v, m, n]: [S; 3], drive: [S; 3]) -> [S; 3] {
        let p = &self.membrane;
        [
            p.voltage_rate(v, m, n, drive[0]),
            gate_rate(m, (v - p.v1) / p.v2, self.lambda_m),
            gate_rate(n, (v - p.v3) / p.v4, p.phi),
        ]
    }
    fn names(&self) -> [&'static str; 3] {
        ["v", "m", "n"]
    }
    fn threshold(&self) -> f64 {
        self.membrane.threshold
    }
    fn dt(&self) -> f64 {
        self.membrane.dt
    }
}

/// Dimensionless Hindmarsh–Rose burster (1984), with state `[x, y, z]`.
/// `x_rest` is the reference for the slow adaptation current, independent of `x_init`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HindmarshRoseConfig {
    pub dt: f64,
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub r: f64,
    pub s: f64,
    pub x_rest: f64,
    pub x_init: f64,
    pub y_init: f64,
    pub z_init: f64,
    pub threshold: f64,
}

impl Default for HindmarshRoseConfig {
    fn default() -> Self {
        Self {
            dt: 0.02,
            a: 1.,
            b: 3.,
            c: 1.,
            d: 5.,
            r: 0.006,
            s: 4.,
            x_rest: -1.6,
            x_init: -1.6,
            y_init: -11.8,
            z_init: 0.,
            threshold: 0.,
        }
    }
}

impl Model<3> for HindmarshRoseConfig {
    fn validate(&self) -> Result<()> {
        validate(
            &[self.dt, self.r],
            &[],
            &[
                self.a,
                self.b,
                self.c,
                self.d,
                self.s,
                self.x_rest,
                self.x_init,
                self.y_init,
                self.z_init,
                self.threshold,
            ],
        )
    }

    fn initial(&self) -> [f64; 3] {
        [self.x_init, self.y_init, self.z_init]
    }

    fn derivatives<S: Scalar>(&self, [x, y, z]: [S; 3], drive: [S; 3]) -> [S; 3] {
        let square = x * x;
        [
            y - square * x * self.a + square * self.b - z + drive[0],
            S::constant(self.c) - square * self.d - y,
            ((x - self.x_rest) * self.s - z) * self.r,
        ]
    }

    fn names(&self) -> [&'static str; 3] {
        ["x", "y", "z"]
    }
    fn threshold(&self) -> f64 {
        self.threshold
    }
    fn dt(&self) -> f64 {
        self.dt
    }
}
