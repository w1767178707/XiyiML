//! Learn independent edge strengths with one solve of the original forest.
use super::{HhCable, SpikingCell};
use crate::{Error, Result, Tensor, func::FunctionalState};

/// Multiply each child's parent conductance by sigmoid(logit) before
/// solving the voltage system. This gives differentiable edge selection
/// without evaluating combinations of subtrees. The state layout is the
/// same as [HhCable]. Connections can only be selected from the given tree.
#[derive(Debug)]
pub struct HhGatedTree {
    base: HhCable,
    logits: Tensor,
    geometry: bool,
    axial: Vec<usize>,
}

impl HhGatedTree {
    /// Start every incoming edge at the same retention probability.
    /// Existing geometry parameters keep their original trainability.
    pub fn new(base: HhCable, keep: f64) -> Result<Self> {
        let nodes = base.morphology().nodes();
        if !(keep > 0. && keep < 1.) || nodes.iter().all(|n| n.parent.is_none()) {
            return Err(Error::InvalidArgument(
                "HH gates require an axial edge and 0 < keep < 1".into(),
            ));
        }
        let axial = (0..nodes.len()).map(|i| 3 * i + 2).collect();
        let logits = Tensor::full(
            &[nodes.len()],
            keep.ln() - (-keep).ln_1p(),
            base.channels().dtype(),
        )?;
        logits.set_requires_grad(true)?;
        let geometry = base.geometry_log_gains().is_some();
        let base = base.with_trainable_geometry()?;
        if !geometry {
            base.geometry_log_gains()
                .unwrap()
                .set_requires_grad(false)?;
        }
        Ok(Self {
            base,
            logits,
            geometry,
            axial,
        })
    }

    /// Physical cable prior to gating. A fixed, zero geometry tensor is
    /// supplied for the solver if the original cable had none.
    pub fn base(&self) -> &HhCable {
        &self.base
    }

    /// Whether the original model registered a geometry parameter.
    pub fn has_geometry_parameter(&self) -> bool {
        self.geometry
    }

    /// One entry per compartment. Roots have no incoming edge and their
    /// logits have zero gradient from the cable dynamics.
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }

    /// Differentiable retention probabilities in compartment order.
    /// Roots return zero. Sum this vector for an expected-edge-count penalty.
    pub fn probabilities(&self) -> Result<Tensor> {
        let mask = self
            .base
            .morphology()
            .nodes()
            .iter()
            .map(|n| f64::from(n.parent.is_some()))
            .collect::<Vec<_>>();
        let mask = Tensor::new_with_dtype(mask, self.logits.shape(), self.logits.dtype())?;
        self.logits.sigmoid()?.mul(&mask)
    }

    /// Detach edges below the threshold, leaving the other physical
    /// conductances at their ungated values. Compartment and synapse indices
    /// stay valid. Check the resulting discrete model on validation data.
    pub fn into_hard(mut self, threshold: f64) -> Result<HhCable> {
        if !(0. ..=1.).contains(&threshold) || self.logits.data().iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidArgument(
                "invalid HH edge threshold or logits".into(),
            ));
        }
        for (i, p) in self.probabilities()?.data().into_iter().enumerate() {
            if p < threshold {
                self.base.spec.morphology.cut_edge(i);
            }
        }
        if !self.geometry {
            self.base.geometry_log_gains = None;
        }
        Ok(self.base)
    }

    pub fn initial_state(&self, batch_shape: &[usize]) -> Result<Tensor> {
        self.base.initial_state(batch_shape)
    }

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
        let (output, state) = self.multi_step_with_state(&input.unsqueeze(0)?, initial)?;
        Ok((output.squeeze(Some(0))?, state))
    }

    fn run(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let logits = match state {
            Some(s) => s.get("edge_logits")?,
            None => &self.logits,
        };
        let geometry = match state {
            Some(s) if self.geometry => s.get("geometry_log_gains")?,
            _ => self.base.geometry_log_gains().unwrap(),
        };
        // log(sigmoid(x)) = -softplus(-x), stable for negative logits.
        let penalty = logits.scale(-1.)?.softplus(1., 30.)?;
        let effective = geometry.index_add(0, &self.axial, &penalty, -1.)?;
        self.base
            .run_with_geometry(input, initial, state, Some(&effective))
    }
}

impl SpikingCell for HhGatedTree {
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
        let mut params = self.base.cell_parameters();
        if !self.geometry {
            params.pop();
        }
        params.push(("edge_logits".into(), self.logits.clone()));
        params
    }
}
