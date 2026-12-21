//! Train a distribution over complete candidate morphologies.
use super::{HhCable, HhMorphology, SpikingCell};
use crate::{Error, Result, Tensor, func::FunctionalState};

/// A softmax mixture over fixed candidate trees. Each candidate runs an
/// independent physical trajectory with shared membrane and synapse parameters.
/// Only the readouts are mixed. Spike readouts are thus fractional counts.
/// Compute and training memory grow with the number of candidate trees.
#[derive(Debug)]
pub struct HhTopology {
    candidates: Vec<HhCable>,
    logits: Tensor,
    temperature: f64,
}

impl HhTopology {
    /// Candidates must describe the same ordered compartments. Every tree
    /// uses the base cable's synapse endpoints, solver, and parameter tensors.
    pub fn new(base: HhCable, candidates: Vec<HhMorphology>) -> Result<Self> {
        if candidates.len() < 2 {
            return Err(Error::InvalidArgument(
                "HH topology search needs at least two candidates".into(),
            ));
        }
        let logits = Tensor::full(&[candidates.len()], 0., base.channels.dtype())?;
        logits.set_requires_grad(true)?;
        let scales = base
            .geometry_log_gains()
            .map(Tensor::data)
            .unwrap_or_default();
        let mut cells = Vec::with_capacity(candidates.len());
        for tree in candidates {
            if tree.len() != base.morphology().len() {
                return Err(Error::InvalidShape(
                    "HH candidate compartment count differs from the base".into(),
                ));
            }
            tree.effective(&scales)?;
            let mut cell = base.shared_parameters();
            cell.spec.morphology = tree;
            cells.push(cell);
        }
        Ok(Self {
            candidates: cells,
            logits,
            temperature: 1.,
        })
    }

    /// Search a single branch's attachment. Include the incumbent explicitly
    /// to keep it among the choices. None detaches the branch.
    pub fn from_parents(base: HhCable, branch: usize, choices: &[Option<usize>]) -> Result<Self> {
        let mut trees = Vec::with_capacity(choices.len());
        for &parent in choices {
            let mut tree = base.morphology().clone();
            tree.reparent(branch, parent)?;
            trees.push(tree);
        }
        Self::new(base, trees)
    }

    pub fn candidates(&self) -> &[HhCable] {
        &self.candidates
    }
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
    pub fn temperature(&self) -> f64 {
        self.temperature
    }
    pub fn with_temperature(mut self, temperature: f64) -> Result<Self> {
        if !(temperature > 0. && temperature.is_finite() && temperature.recip().is_finite()) {
            return Err(Error::InvalidArgument(
                "expected finite positive HH topology temperature".into(),
            ));
        }
        self.temperature = temperature;
        Ok(self)
    }

    fn weights(&self, logits: &Tensor) -> Result<Tensor> {
        if logits.shape() != self.logits.shape() || logits.dtype() != self.logits.dtype() {
            return Err(Error::InvalidShape("invalid HH topology logits".into()));
        }
        let scaled = logits.scale(self.temperature.recip())?;
        if scaled.data().iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument(
                "nonfinite scaled HH topology logits".into(),
            ));
        }
        scaled.softmax(0)
    }

    pub fn probabilities(&self) -> Result<Tensor> {
        self.weights(&self.logits)
    }

    /// Index of the highest-scoring candidate, preferring the first on ties.
    pub fn best_index(&self) -> Result<usize> {
        let scores = self.logits.data();
        let mut best = 0;
        for (i, &score) in scores.iter().enumerate() {
            if !score.is_finite() {
                return Err(Error::InvalidArgument(
                    "nonfinite HH topology logits".into(),
                ));
            }
            if score > scores[best] {
                best = i;
            }
        }
        Ok(best)
    }

    /// Discard the mixture and retain the winning tree with its trained weights.
    /// Select the same index on axis zero of a saved state before resuming.
    pub fn into_hard(mut self) -> Result<HhCable> {
        let best = self.best_index()?;
        Ok(self.candidates.swap_remove(best))
    }

    /// Return the initial state [candidates, ..., 4*N+S].
    pub fn initial_state(&self, batch_shape: &[usize]) -> Result<Tensor> {
        let mut shape = vec![self.candidates.len()];
        shape.extend_from_slice(batch_shape);
        self.candidates[0].initial_state(&shape)
    }

    /// Input and mixed readout are [time, ..., N]. The optional initial and
    /// returned final states retain every candidate on a leading axis.
    pub fn multi_step_with_state(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.run(input, initial, None)
    }

    pub fn single_step_with_state(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (y, s) = self.multi_step_with_state(&input.unsqueeze(0)?, initial)?;
        Ok((y.squeeze(Some(0))?, s))
    }

    fn run(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        if initial.is_some_and(|x| x.shape().first() != Some(&self.candidates.len())) {
            return Err(Error::InvalidShape(
                "expected a leading HH candidate axis on state".into(),
            ));
        }
        let logits = match state {
            Some(s) => s.get("topology_logits")?,
            None => &self.logits,
        };
        let weights = self.weights(logits)?;
        let mut mixed: Option<Tensor> = None;
        let mut states = Vec::with_capacity(self.candidates.len());
        for (i, cell) in self.candidates.iter().enumerate() {
            let initial = initial.map(|x| x.select(0, i as isize)).transpose()?;
            let (y, tail) = cell.run(input, initial.as_ref(), state)?;
            let weighted = y.mul(&weights.select(0, i as isize)?)?;
            mixed = Some(match mixed {
                Some(sum) => sum.add(&weighted)?,
                None => weighted,
            });
            states.push(tail);
        }
        Ok((
            mixed.expect("at least two candidates"),
            Tensor::stack(&states, 0)?,
        ))
    }
}

impl SpikingCell for HhTopology {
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
        self.run(input, None, state).map(|p| p.0)
    }

    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = self.candidates[0].cell_parameters();
        params.push(("topology_logits".into(), self.logits.clone()));
        params
    }
}
