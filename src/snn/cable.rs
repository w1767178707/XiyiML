//! Branched HH cells and recurrent conductance-based synapses.
mod cpu;
mod edit;
mod gates;
mod geometry;
mod higher;
mod membrane;
mod morphology;
mod topology;
pub use cpu::{HhRefinement, HhRefinementReport};
pub use edit::{HhCableEditor, HhCableMap, HhModelEdit, HhParameterTransfer};
pub use gates::HhGatedTree;
pub use membrane::HhMembrane;
pub use morphology::{HhCompartment, HhMorphology};
pub use topology::HhTopology;

use super::{HhConfig, HhReadout, Model, SpikingCell, Surrogate};
use crate::{DType, Error, Result, Tensor, func::FunctionalState, is_grad_enabled};

/// All schemes solve coupled membrane voltages implicitly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HhSolver {
    #[default]
    RushLarsen,
    /// Backward Euler gates with rates evaluated at the previous voltage.
    BackwardEuler,
    /// Joint backward Euler for voltages, gates and chemical synapses.
    Implicit,
}

/// A graded chemical synapse. The release signal is a sigmoid of the
/// presynaptic voltage. The target conductance relaxes with time constant tau.
#[derive(Clone, Copy, Debug)]
pub struct HhSynapse {
    pub pre: usize,
    pub post: usize,
    /// Maximum conductance density at the target (mS/cm²).
    pub g_max: f64,
    /// Reversal potential in mV.
    pub e_rev: f64,
    /// Half-activation voltage in mV.
    pub v_half: f64,
    /// Positive voltage scale in mV.
    pub slope: f64,
    /// Positive relaxation time in ms.
    pub tau: f64,
}

impl HhSynapse {
    fn validate(&self, n: usize) -> Result<()> {
        if self.pre >= n
            || self.post >= n
            || !self.e_rev.is_finite()
            || !self.v_half.is_finite()
            || [self.g_max, self.tau, self.slope]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err(Error::InvalidArgument(
                "invalid HH synapse index, conductance, kinetics or voltage".into(),
            ));
        }
        Ok(())
    }

    /// Starting values for an excitatory connection. All fields are editable.
    pub fn excitatory(pre: usize, post: usize, g_max: f64) -> Self {
        Self {
            pre,
            post,
            g_max,
            e_rev: 0.,
            v_half: -20.,
            slope: 2.,
            tau: 5.,
        }
    }

    pub fn inhibitory(pre: usize, post: usize, g_max: f64) -> Self {
        Self {
            e_rev: -80.,
            tau: 10.,
            ..Self::excitatory(pre, post, g_max)
        }
    }
}

#[derive(Clone, Debug)]
struct Spec {
    morphology: HhMorphology,
    base: HhConfig,
    solver: HhSolver,
    synapses: Vec<HhSynapse>,
    readout: HhReadout,
    substeps: usize,
    alpha: f64,
    iterations: usize,
    tolerance: f64,
    higher_order: bool,
    gpu_f64: bool,
}

/// A forest of single- or multi-compartment HH neurons. Each input feature is a
/// current density (µA/cm²) for one compartment, in morphology insertion order.
/// Each compartment has separate parameters shared across batch and time.
#[derive(Debug)]
pub struct HhCable {
    spec: Spec,
    channels: Tensor,
    synapse_log_gains: Option<Tensor>,
    geometry_log_gains: Option<Tensor>,
}

impl HhCable {
    fn shared_parameters(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            channels: self.channels.clone(),
            synapse_log_gains: self.synapse_log_gains.clone(),
            geometry_log_gains: self.geometry_log_gains.clone(),
        }
    }

    fn default_channels(base: HhConfig) -> [f64; 10] {
        [0., 0., 0., base.e_na, base.e_k, base.e_leak, 0., 0., 0., 0.]
    }

    /// Default readout is voltage (mV). Initial gates are at equilibrium at v_init.
    pub fn new(morphology: HhMorphology, base: HhConfig, dtype: DType) -> Result<Self> {
        base.validate()?;
        if morphology.is_empty() || !matches!(dtype, DType::F32 | DType::F64) {
            return Err(Error::InvalidArgument(
                "HH cable needs compartments and F32 or F64 parameters".into(),
            ));
        }
        let n = morphology.len();
        let row = Self::default_channels(base);
        let channels = Tensor::new_with_dtype(row.repeat(n), vec![n, 10], dtype)?;
        if !channels.data().iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidArgument(
                "HH reversal potential exceeds parameter dtype".into(),
            ));
        }
        channels.set_requires_grad(true)?;
        Ok(Self {
            spec: Spec {
                morphology,
                base,
                solver: HhSolver::default(),
                synapses: Vec::new(),
                readout: HhReadout::Voltage,
                substeps: 1,
                alpha: 0.1,
                iterations: 32,
                tolerance: 1e-6,
                higher_order: false,
                gpu_f64: false,
            },
            channels,
            synapse_log_gains: None,
            geometry_log_gains: None,
        })
    }

    /// Independent, isopotential cells with a separate parameter row per cell.
    pub fn population(count: usize, base: HhConfig, dtype: DType) -> Result<Self> {
        let mut m = HhMorphology::new();
        m.reserve(count)?;
        for _ in 0..count {
            m.soma(20.)?;
        }
        Self::new(m, base, dtype)
    }

    pub fn with_solver(mut self, solver: HhSolver, substeps: usize) -> Result<Self> {
        if substeps == 0 || self.spec.base.dt / substeps as f64 == 0. {
            return Err(Error::InvalidArgument(
                "HH substeps must give a positive duration".into(),
            ));
        }
        self.spec.solver = solver;
        self.spec.substeps = substeps;
        Ok(self)
    }

    /// Set the iteration limit and absolute voltage tolerance (mV) for Implicit.
    /// The adjoint uses the same tolerance relative to its right hand side.
    pub fn with_iterations(mut self, max: usize, tolerance: f64) -> Result<Self> {
        if max == 0 || !tolerance.is_finite() || tolerance <= 0. {
            return Err(Error::InvalidArgument(
                "HH needs a nonzero iteration count and positive finite tolerance".into(),
            ));
        }
        self.spec.iterations = max;
        self.spec.tolerance = tolerance;
        Ok(self)
    }

    pub fn iterations(&self) -> usize {
        self.spec.iterations
    }
    pub fn tolerance(&self) -> f64 {
        self.spec.tolerance
    }

    /// Build a differentiable CPU tensor graph for higher derivatives.
    /// Implicit supports derivatives through order two and forms a dense
    /// voltage Jacobian for coupled cells. Use short windows and small models.
    /// The fused first-order solver remains the default.
    pub fn with_higher_order(mut self, enabled: bool) -> Self {
        self.spec.higher_order = enabled;
        self
    }

    pub fn higher_order(&self) -> bool {
        self.spec.higher_order
    }

    /// Opt into native double-precision voltage, gate, history and adjoint
    /// computations and batch reductions with F32 boundary tensors. For F64
    /// tensors and parameters use the dedicated GPU cable API.
    /// CPU scans already compute internally in F64.
    pub fn with_gpu_f64(mut self, enabled: bool) -> Self {
        self.spec.gpu_f64 = enabled;
        self
    }

    pub fn gpu_f64(&self) -> bool {
        self.spec.gpu_f64
    }

    /// Replace the chemical edges and reset their conductance and time gains.
    pub fn with_synapses(mut self, edges: Vec<HhSynapse>) -> Result<Self> {
        let n = self.morphology().len();
        for e in &edges {
            e.validate(n)?;
        }
        self.synapse_log_gains = if edges.is_empty() {
            None
        } else {
            let gains = Tensor::full(&[edges.len()], 0., self.channels.dtype())?;
            gains.set_requires_grad(true)?;
            Some(gains)
        };
        self.spec.synapses = edges;
        if self.geometry_log_gains.is_some() {
            self.reset_synapse_times()?;
        }
        Ok(self)
    }

    pub fn with_readout(mut self, readout: HhReadout) -> Self {
        self.spec.readout = readout;
        self
    }

    /// Slope parameter for the ATan surrogate of upward threshold crossings.
    pub fn with_surrogate_alpha(mut self, alpha: f64) -> Result<Self> {
        Surrogate::ATan { alpha }.validate()?;
        self.spec.alpha = alpha;
        Ok(self)
    }

    pub fn morphology(&self) -> &HhMorphology {
        &self.spec.morphology
    }
    pub fn base(&self) -> &HhConfig {
        &self.spec.base
    }
    pub fn synapses(&self) -> &[HhSynapse] {
        &self.spec.synapses
    }
    pub fn solver(&self) -> HhSolver {
        self.spec.solver
    }
    pub fn substeps(&self) -> usize {
        self.spec.substeps
    }
    pub fn readout(&self) -> HhReadout {
        self.spec.readout
    }
    pub fn surrogate_alpha(&self) -> f64 {
        self.spec.alpha
    }

    /// Shape [compartment, 10]. Columns 0..3 are log conductance gains (Na, K, leak),
    /// 3..6 are their reversal potentials in mV, 6 is log capacitance gain and
    /// 7..10 are log rate gains for m, h and n, relative to the base configuration.
    pub fn channels(&self) -> &Tensor {
        &self.channels
    }
    pub fn synapse_log_gains(&self) -> Option<&Tensor> {
        self.synapse_log_gains.as_ref()
    }
    pub fn state_width(&self) -> usize {
        4 * self.morphology().len() + self.synapses().len()
    }

    /// Equilibrium gates and resting voltage for every compartment, followed
    /// by closed synapses. Use an empty batch shape for a single trajectory.
    pub fn initial_state(&self, batch_shape: &[usize]) -> Result<Tensor> {
        if batch_shape.contains(&0) {
            return Err(Error::InvalidShape("empty HH batch axis".into()));
        }
        let mut state = self.base().initial().repeat(self.morphology().len());
        state.resize(self.state_width(), 0.);
        let mut shape = batch_shape.to_vec();
        shape.push(self.state_width());
        Ok(
            Tensor::new_with_dtype(state, vec![self.state_width()], self.channels.dtype())?
                .expand(&shape)?
                .contiguous(),
        )
    }

    /// Advance one frame [..., compartments] with explicit recurrent state.
    pub fn single_step_with_state(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (y, state) = self.multi_step_with_state(&input.unsqueeze(0)?, initial)?;
        Ok((y.squeeze(Some(0))?, state))
    }

    /// One sequence [time, ..., compartments]. The state is [..., 4*N + S]:
    /// contiguous (v,m,h,n) tuples followed by S synaptic open fractions.
    /// Feeding the returned state to the next window preserves first-order BPTT.
    pub fn multi_step_with_state(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.run(input, initial, None)
    }

    fn run(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let geometry = match (state, self.geometry_log_gains()) {
            (Some(s), Some(_)) => Some(s.get("geometry_log_gains")?),
            (_, g) => g,
        };
        self.run_with_geometry(input, initial, state, geometry)
    }

    fn validate_sequence(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        channels: &Tensor,
        gains: Option<&Tensor>,
        geometry: Option<&Tensor>,
    ) -> Result<Vec<usize>> {
        let shape = input.shape();
        let n = self.morphology().len();
        if shape.len() < 2 || shape.contains(&0) || shape.last() != Some(&n) {
            return Err(Error::InvalidShape(format!(
                "expected nonempty [time, ..., {n}] HH currents"
            )));
        }
        let mut final_shape = shape[1..shape.len() - 1].to_vec();
        final_shape.push(self.state_width());
        let dtype = input.dtype();
        if !matches!(dtype, DType::F32 | DType::F64)
            || channels.dtype() != dtype
            || channels.shape() != [n, 10]
            || gains.is_some_and(|g| g.dtype() != dtype || g.shape() != [self.synapses().len()])
            || geometry
                .is_some_and(|g| g.dtype() != dtype || g.shape() != [3 * n + self.synapses().len()])
            || initial.is_some_and(|v| v.dtype() != dtype || v.shape() != final_shape)
        {
            return Err(Error::InvalidArgument(
                "HH state and parameters must match the input dtype and cable layout".into(),
            ));
        }
        Ok(final_shape)
    }

    fn run_with_geometry(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
        geometry: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let channels = match state {
            Some(s) => s.get("channels")?,
            None => self.channels(),
        };
        let gains = match (state, self.synapse_log_gains()) {
            (Some(s), Some(_)) => Some(s.get("synapse_log_gains")?),
            (_, g) => g,
        };
        let final_shape = self.validate_sequence(input, initial, channels, gains, geometry)?;
        let shape = input.shape();
        let batch = input.numel() / shape[0] / self.morphology().len();
        let dtype = input.dtype();
        if self.spec.higher_order {
            return higher::run(&self.spec, input, initial, channels, gains, geometry);
        }
        let parents: Vec<_> = [input, channels]
            .into_iter()
            .chain(gains)
            .chain(geometry)
            .chain(initial)
            .cloned()
            .collect();
        let record = is_grad_enabled() && parents.iter().any(Tensor::requires_grad);
        let (values, tape) = cpu::forward(
            &self.spec,
            (
                &channels.data(),
                &gains.map(Tensor::data).unwrap_or_default(),
                &geometry.map(Tensor::data).unwrap_or_default(),
            ),
            &input.data(),
            batch,
            initial.map(Tensor::data).as_deref(),
            dtype,
            record,
        )?;
        let len = values.len();
        let has_initial = initial.is_some();
        let connected = gains.is_some();
        let trainable_geometry = geometry.is_some();
        let flat = if let Some(tape) = tape {
            Tensor::operation(values, vec![len], parents, move |seed| {
                let mut grads = tape.backward(seed)?;
                if !has_initial {
                    grads.pop();
                }
                if !trainable_geometry {
                    grads.remove(3);
                }
                if !connected {
                    grads.remove(2);
                }
                Ok(grads)
            })?
        } else {
            Tensor::new_with_dtype(values, vec![len], dtype)?
        };
        let output = flat.narrow(0, 0, input.numel())?.reshape(&shape)?;
        let terminal = flat
            .narrow(0, input.numel(), len - input.numel())?
            .reshape(&final_shape)?
            .copy();
        Ok((output, terminal))
    }
}

impl SpikingCell for HhCable {
    fn forward_sequence(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        if input.ndim() < 3 {
            return Err(Error::InvalidShape(
                "HH layer expects batch, time and compartment axes".into(),
            ));
        }
        self.run(input, None, state).map(|pair| pair.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = vec![("channels".into(), self.channels.clone())];
        if let Some(g) = self.synapse_log_gains() {
            params.push(("synapse_log_gains".into(), g.clone()));
        }
        if let Some(g) = self.geometry_log_gains() {
            params.push(("geometry_log_gains".into(), g.clone()));
        }
        params
    }
}
