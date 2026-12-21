//! Optional, graph-free pilot for selecting a fixed backward Euler mesh.
use super::super::{invalid, validate};
use super::{Error, HhReadout, HhSolver, Result, Row, System, implicit::Feedback};
use crate::{DType, Tensor, snn::HhCable};

/// Acceptance limits for [`HhCable::calibrate_implicit`]. Each comparison
/// advances the same inputs on two meshes with a factor of two in spacing.
#[derive(Debug, Clone, Copy)]
pub struct HhRefinement {
    /// Hard limit on substeps per input frame, including the finer mesh.
    pub max_substeps: usize,
    /// Largest permitted discrepancy in voltage (mV).
    pub voltage_tolerance: f64,
    /// Largest permitted discrepancy in any gate or synaptic open fraction.
    pub gate_tolerance: f64,
    /// Largest permitted change in voltage in a single substep (mV).
    pub max_voltage_step: f64,
    /// Required positive lower bound on the normalized Jacobian margin.
    pub min_margin: f64,
}

impl Default for HhRefinement {
    fn default() -> Self {
        Self {
            max_substeps: 2048,
            voltage_tolerance: 0.05,
            gate_tolerance: 1e-3,
            max_voltage_step: 5.,
            min_margin: 1e-4,
        }
    }
}

/// Results for one mesh comparison, maximized over all frames, samples,
/// compartments and common substep endpoints. These are empirical checks
/// on one trajectory, not bounds on the global error or a uniqueness proof.
#[derive(Debug, Clone, Copy)]
pub struct HhRefinementReport {
    /// Substeps per frame on the finer mesh.
    pub substeps: usize,
    pub max_voltage_error: f64,
    pub max_gate_error: f64,
    /// Largest absolute voltage increment on either mesh.
    pub max_voltage_step: f64,
    /// Minimum across both meshes of (d - local feedback - sum of absolute
    /// incoming cross feedback) / d, with d the positive membrane diagonal.
    /// A positive value implies strict row dominance of the reduced current
    /// Jacobian. A nonpositive value is inconclusive.
    pub min_margin: f64,
    /// Number of unequal per-frame spike counts for spike readouts.
    pub spike_mismatches: usize,
}

struct Pilot {
    channels: Vec<f64>,
    gains: Vec<f64>,
    geometry: Vec<f64>,
    currents: Vec<f64>,
    initial: Vec<f64>,
    dtype: DType,
}

impl Pilot {
    fn new(model: &HhCable, input: &Tensor, initial: Option<&Tensor>) -> Result<Self> {
        if model.solver() != HhSolver::Implicit {
            return Err(Error::InvalidArgument(
                "HH refinement requires HhSolver::Implicit".into(),
            ));
        }
        let gains = model.synapse_log_gains();
        let geometry = model.geometry_log_gains();
        let shape = model.validate_sequence(input, initial, model.channels(), gains, geometry)?;
        let initial = match initial {
            Some(x) => x.data(),
            None => model.initial_state(&shape[..shape.len() - 1])?.data(),
        };
        let currents = input.data();
        if !currents.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        for state in initial.chunks_exact(model.state_width()) {
            validate(state, model.morphology().len())?;
        }
        Ok(Self {
            channels: model.channels().data(),
            gains: gains.map(Tensor::data).unwrap_or_default(),
            geometry: geometry.map(Tensor::data).unwrap_or_default(),
            currents,
            initial,
            dtype: input.dtype(),
        })
    }

    fn round(&self, state: &mut [f64]) -> Result<()> {
        // Match the CPU scan's rounding at frame boundaries.
        if self.dtype == DType::F32 {
            for x in state {
                *x = f64::from(*x as f32);
                if !x.is_finite() {
                    return Err(invalid());
                }
            }
        }
        Ok(())
    }

    fn check_jacobian(&self, model: &HhCable) -> Result<()> {
        let n = model.morphology().len();
        let width = model.state_width();
        let batch = self.initial.len() / width;
        let system = System::new(&model.spec, &self.channels, &self.gains, &self.geometry)?;
        let net = system.partition(0, n);
        let mut state = vec![0.; width];
        let mut next = vec![0.; width];
        let mut output = vec![0.; n];
        let mut feedback = Feedback::new(n, self.gains.len());
        let mut rows = vec![Row::default(); n];
        for (sample, initial) in self.initial.chunks_exact(width).enumerate() {
            state.copy_from_slice(initial);
            for (t, frame) in self.currents.chunks_exact(batch * n).enumerate() {
                let input = &frame[sample * n..][..n];
                output.fill(0.);
                for substep in 0..model.substeps() {
                    net.step(&state, &mut next, input, &mut output, &mut rows)?;
                    validate(&next, n)?;
                    net.check_jacobian(&state, &next, &mut rows, &mut feedback)
                        .map_err(|e| {
                            Error::Autograd(format!(
                                "HH sample {sample}, frame {t}, substep {substep}: {e}"
                            ))
                        })?;
                    std::mem::swap(&mut state, &mut next);
                }
                self.round(&mut state)?;
            }
        }
        Ok(())
    }

    fn compare(&self, model: &HhCable, fine: usize) -> Result<HhRefinementReport> {
        let n = model.morphology().len();
        let width = model.state_width();
        let batch = self.initial.len() / width;
        let mut spec = model.spec.clone();
        let mut system = |substeps| {
            spec.substeps = substeps;
            System::new(&spec, &self.channels, &self.gains, &self.geometry)
        };
        let meshes = [system(fine / 2)?, system(fine)?];
        let mut states = [vec![0.; width], vec![0.; width]];
        let mut scratch = vec![0.; width];
        let mut outputs = [vec![0.; n], vec![0.; n]];
        let mut feedback = Feedback::new(n, self.gains.len());
        let mut rows = vec![Row::default(); n];
        let mut report = HhRefinementReport {
            substeps: fine,
            max_voltage_error: 0.,
            max_gate_error: 0.,
            max_voltage_step: 0.,
            min_margin: f64::INFINITY,
            spike_mismatches: 0,
        };
        // Store only the two current states and one reusable step buffer.
        for (sample, initial) in self.initial.chunks_exact(width).enumerate() {
            for state in &mut states {
                state.copy_from_slice(initial);
            }
            for frame in self.currents.chunks_exact(batch * n) {
                let input = &frame[sample * n..][..n];
                for output in &mut outputs {
                    output.fill(0.);
                }
                for _ in 0..fine / 2 {
                    for (k, mesh) in meshes.iter().enumerate() {
                        let net = mesh.partition(0, n);
                        let old = &mut states[k];
                        for _ in 0..=k {
                            net.step(old, &mut scratch, input, &mut outputs[k], &mut rows)?;
                            validate(&scratch, n)?;
                            let margin = net.margin(old, &scratch, &mut rows, &mut feedback)?;
                            report.min_margin = report.min_margin.min(margin);
                            for j in (0..4 * n).step_by(4) {
                                report.max_voltage_step =
                                    report.max_voltage_step.max((scratch[j] - old[j]).abs());
                            }
                            std::mem::swap(old, &mut scratch);
                        }
                    }
                    for (i, (a, b)) in states[0].iter().zip(&states[1]).enumerate() {
                        let peak = if i < 4 * n && i % 4 == 0 {
                            &mut report.max_voltage_error
                        } else {
                            &mut report.max_gate_error
                        };
                        *peak = peak.max((a - b).abs());
                    }
                }
                if model.readout() == HhReadout::Spikes {
                    report.spike_mismatches += outputs[0]
                        .iter()
                        .zip(&outputs[1])
                        .filter(|(a, b)| a != b)
                        .count();
                }
                for state in &mut states {
                    self.round(state)?;
                }
            }
        }
        Ok(report)
    }
}

impl HhCable {
    /// Check the reduced voltage Jacobian at each accepted implicit substep.
    /// Uses CPU f64 arithmetic, with the same frame rounding as CPU training.
    /// No loss seeds, backward tape, gradient accumulation or model changes.
    ///
    /// A strict row dominance bound suffices in ordinary regimes. Otherwise
    /// sparse pivoting checks the coupled system, including disconnected
    /// components. Singular errors include zero-based sample, frame, substep
    /// and pivot column. This is a numerical rank check on this trajectory,
    /// not a global uniqueness test or a guarantee about device rounding.
    pub fn check_implicit_jacobian(&self, input: &Tensor, initial: Option<&Tensor>) -> Result<()> {
        Pilot::new(self, input, initial)?.check_jacobian(self)
    }

    /// Compare the current implicit mesh to one with twice as many substeps
    /// on CPU. Accepts the same inputs as [`Self::multi_step_with_state`].
    pub fn implicit_diagnostics(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<HhRefinementReport> {
        let fine = self
            .substeps()
            .checked_mul(2)
            .ok_or_else(|| Error::InvalidArgument("HH mesh size overflow".into()))?;
        Pilot::new(self, input, initial)?.compare(self, fine)
    }

    /// Double the mesh until two successive comparisons pass every limit.
    /// The returned model shares this model's parameter tensors and uses
    /// the accepted fixed substeps for ordinary training and GPU compilation.
    /// No differentiation through mesh selection is attempted. Gradients
    /// refer to the refined equations, never to a singular coarse solve.
    ///
    /// The pilot runs on CPU with f64 internal arithmetic. Recheck after
    /// changing parameters or inputs, and verify the target device's precision.
    pub fn calibrate_implicit(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        limits: HhRefinement,
    ) -> Result<(Self, HhRefinementReport)> {
        if self.substeps() > limits.max_substeps / 4
            || [
                limits.voltage_tolerance,
                limits.gate_tolerance,
                limits.max_voltage_step,
                limits.min_margin,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err(Error::InvalidArgument(
                "HH refinement requires finite positive limits and room for two mesh doublings"
                    .into(),
            ));
        }
        let pilot = Pilot::new(self, input, initial)?;
        let mut coarse = self.substeps();
        let mut previous_ok = false;
        loop {
            let fine = 2 * coarse;
            let result = pilot.compare(self, fine);
            let ok = result.as_ref().is_ok_and(|r| {
                r.max_voltage_error <= limits.voltage_tolerance
                    && r.max_gate_error <= limits.gate_tolerance
                    && r.max_voltage_step <= limits.max_voltage_step
                    && r.min_margin >= limits.min_margin
                    && r.spike_mismatches == 0
            });
            if ok && previous_ok {
                return Ok((
                    self.shared_parameters()
                        .with_solver(HhSolver::Implicit, fine)?,
                    result?,
                ));
            }
            if fine > limits.max_substeps / 2 {
                return Err(Error::InvalidArgument(format!(
                    "implicit HH refinement needs two consecutive accepted comparisons; last comparison at {fine} substeps: {:?}",
                    result?
                )));
            }
            previous_ok = ok;
            coarse = fine;
        }
    }
}
