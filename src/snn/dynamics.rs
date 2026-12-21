//! Continuous dynamics use physical time per frame. Inputs are held constant within a frame.
mod hh;
mod scalar;
mod sequence;
use super::{Neuron, Surrogate};
use crate::{Error, Result, Tensor};
pub use scalar::Scalar;
pub(in crate::snn) use scalar::{Arena, Dual, Symbol};
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Solver {
    Euler,
    Midpoint,
    #[default]
    Rk4,
}

/// A system with voltage first and up to four coupled states. Input channel zero
/// is applied current. Conductance jumps are injected once per input frame.
pub trait Model<const N: usize>: Copy + std::fmt::Debug + 'static {
    const CHANNELS: usize = 1;
    const RESET: bool = false;
    fn validate(&self) -> Result<()>;
    fn initial(&self) -> [f64; N];
    fn dt(&self) -> f64;
    fn threshold(&self) -> f64;
    fn names(&self) -> [&'static str; N];
    fn derivatives<S: Scalar>(&self, state: [S; N], drive: [S; 3]) -> [S; N];
    fn validate_state(&self, _state: [f64; N]) -> Result<()> {
        Ok(())
    }
    fn validate_drive(&self, _drive: [f64; 3]) -> Result<()> {
        Ok(())
    }
    fn can_fire<S: Scalar>(&self, _state: [S; N], _dt: f64) -> bool {
        true
    }
    fn high_precision_state(&self, _index: usize) -> bool {
        false
    }
    fn inject<S: Scalar>(&self, state: [S; N], _drive: [S; 3]) -> [S; N] {
        state
    }
    fn reset<S: Scalar>(&self, state: [S; N], _spike: S) -> [S; N] {
        state
    }
    fn integrate<S: Scalar>(
        &self,
        state: [S; N],
        drive: [S; 3],
        dt: f64,
        solver: Solver,
    ) -> [S; N] {
        integrate(self, state, drive, dt, solver)
    }
}

pub(super) fn integrate<M: Model<N>, S: Scalar, const N: usize>(
    model: &M,
    x: [S; N],
    drive: [S; 3],
    dt: f64,
    solver: Solver,
) -> [S; N] {
    integrate_with(x, dt, solver, |state| model.derivatives(state, drive))
}

fn integrate_with<S: Scalar, const N: usize>(
    x: [S; N],
    dt: f64,
    solver: Solver,
    mut derivative: impl FnMut([S; N]) -> [S; N],
) -> [S; N] {
    let add = |k: [S; N], h: f64| std::array::from_fn(|i| x[i] + k[i] * h);
    let k1 = derivative(x);
    if solver == Solver::Euler {
        return add(k1, dt);
    }
    let k2 = derivative(add(k1, dt * 0.5));
    if solver == Solver::Midpoint {
        return add(k2, dt);
    }
    let k3 = derivative(add(k2, dt * 0.5));
    let k4 = derivative(add(k3, dt));
    std::array::from_fn(|i| x[i] + (k1[i] + k2[i] * 2. + k3[i] * 2. + k4[i]) * (dt / 6.))
}

#[derive(Clone, Copy, Debug)]
struct Step<M> {
    model: M,
    solver: Solver,
    substeps: usize,
    surrogate: Surrogate,
    detach_reset: bool,
}

impl<M> Step<M> {
    fn advance<S: Scalar, const N: usize>(
        &self,
        initial: [S; N],
        drive: [S; 3],
    ) -> Result<(S, [S; N])>
    where
        M: Model<N>,
    {
        let dt = self.model.dt() / self.substeps as f64;
        let threshold = self.model.threshold();
        let mut state = self.model.inject(initial, drive);
        let mut count = S::constant(0.);
        for substep in 0..self.substeps {
            let next = self.model.integrate(state, drive, dt, self.solver);
            let fired = if self.model.can_fire(state, dt) {
                (next[0] - threshold).spike(self.surrogate)
            } else {
                S::constant(0.)
            };
            if M::RESET {
                let gate = if self.detach_reset {
                    S::constant(fired.value())
                } else {
                    fired
                };
                state = self.model.reset(next, gate);
                count = count + fired;
            } else {
                let prior = (state[0] - threshold).spike(self.surrogate);
                count = count + (S::constant(1.) - prior) * fired;
                state = next;
            }
            if substep + 1 < self.substeps {
                let intermediate = state.map(Scalar::value);
                if intermediate.iter().any(|v| !v.is_finite()) {
                    return Err(Error::InvalidArgument("nonfinite neuron substep".into()));
                }
                self.model.validate_state(intermediate)?;
            }
        }
        Ok((count, state))
    }
}

/// A streaming cell. Explicit-state methods never change the stream.
#[derive(Debug)]
pub struct StatefulNeuron<M, const N: usize> {
    step: Step<M>,
    state: RefCell<Option<[Tensor; N]>>,
}

impl<M: Model<N>, const N: usize> StatefulNeuron<M, N> {
    pub fn new(model: M) -> Result<Self> {
        if !(1..=4).contains(&N)
            || !(1..=3).contains(&M::CHANNELS)
            || !model.dt().is_finite()
            || model.dt() <= 0.
            || !model.threshold().is_finite()
        {
            return Err(Error::InvalidArgument(
                "expected 1–4 states, 1–3 channels, finite threshold and positive finite dt".into(),
            ));
        }
        model.validate()?;
        let initial = model.initial();
        if !initial.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidArgument(
                "initial neuron state must be finite".into(),
            ));
        }
        model.validate_state(initial)?;
        Ok(Self {
            step: Step {
                model,
                solver: Solver::Rk4,
                substeps: 1,
                surrogate: Surrogate::Sigmoid { alpha: 4. },
                detach_reset: false,
            },
            state: RefCell::new(None),
        })
    }

    /// Keep frame duration fixed. Multiple spikes within a frame are counted.
    pub fn with_solver(mut self, solver: Solver, substeps: usize) -> Result<Self> {
        if substeps == 0 || self.step.model.dt() / substeps as f64 == 0. {
            return Err(Error::InvalidArgument(
                "integration needs a positive substep duration".into(),
            ));
        }
        self.step.solver = solver;
        self.step.substeps = substeps;
        Ok(self)
    }
    pub fn with_surrogate(mut self, surrogate: Surrogate) -> Result<Self> {
        surrogate.validate()?;
        self.step.surrogate = surrogate;
        Ok(self)
    }
    pub fn with_detach_reset(mut self, detach: bool) -> Self {
        self.step.detach_reset = detach;
        self
    }
    pub fn model(&self) -> &M {
        &self.step.model
    }
    pub fn solver(&self) -> Solver {
        self.step.solver
    }
    pub fn surrogate(&self) -> Surrogate {
        self.step.surrogate
    }
    pub fn detach_reset(&self) -> bool {
        self.step.detach_reset
    }
    pub fn substeps(&self) -> usize {
        self.step.substeps
    }
    pub fn state_names(&self) -> [&'static str; N] {
        self.model().names()
    }
    pub fn state(&self) -> Option<[Tensor; N]> {
        self.state.borrow().clone()
    }
    pub fn voltage(&self) -> Option<Tensor> {
        self.state.borrow().as_ref().map(|s| s[0].clone())
    }
    pub fn reset(&self) {
        self.state.replace(None);
    }
    pub fn detach_state(&self) {
        let detached = self.state().map(|state| state.map(|x| x.detach()));
        self.state.replace(detached);
    }
    pub fn single_step_with_state(
        &self,
        input: &Tensor,
        state: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        let (spikes, state) = self.multi_step_with_state(&input.unsqueeze(0)?, state)?;
        Ok((spikes.squeeze(Some(0))?, state))
    }
    pub fn multi_step_with_state(
        &self,
        input: &Tensor,
        state: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.scan(input, state, false)
    }
    /// Return post-step trajectories, one tensor per state variable, with time first.
    pub fn multi_step_trace(
        &self,
        input: &Tensor,
        state: Option<&[Tensor; N]>,
    ) -> Result<(Tensor, [Tensor; N])> {
        self.scan(input, state, true)
    }
    pub fn single_step(&self, input: &Tensor) -> Result<Tensor> {
        let (spikes, state) = self.single_step_with_state(input, self.state().as_ref())?;
        self.state.replace(Some(state));
        Ok(spikes)
    }
    pub fn multi_step(&self, input: &Tensor) -> Result<Tensor> {
        let (spikes, state) = self.multi_step_with_state(input, self.state().as_ref())?;
        self.state.replace(Some(state));
        Ok(spikes)
    }
}

macro_rules! constructor {
    ($method:ident, $config:ident, $n:literal) => {
        pub fn $method(config: super::$config) -> Result<StatefulNeuron<super::$config, $n>> {
            StatefulNeuron::new(config)
        }
    };
}
impl Neuron {
    constructor!(hodgkin_huxley, HhConfig, 4);
    constructor!(wang_buzsaki, WangBuzsakiConfig, 3);
    constructor!(morris_lecar, MorrisLecarConfig, 2);
    constructor!(morris_lecar_full, MorrisLecarFullConfig, 3);
    constructor!(hindmarsh_rose, HindmarshRoseConfig, 3);
    constructor!(adex, AdExConfig, 2);
    constructor!(izhikevich, IzhikevichConfig, 2);
    constructor!(ifb, IfbConfig, 2);
    constructor!(conductance, ConductanceConfig, 3);
    constructor!(pif, PifConfig, 2);
}

impl<M: Model<N>, const N: usize> crate::nn::TemporalMemory for StatefulNeuron<M, N> {
    stream_memory!(state, "state");
}
