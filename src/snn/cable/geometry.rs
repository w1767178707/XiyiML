use super::HhCable;
use crate::{Error, Result, Tensor};

impl HhCable {
    /// Learn positive geometry multipliers and synaptic time constants.
    /// Call again to keep existing values. Use [Self::select_parent] for discrete changes.
    pub fn with_trainable_geometry(mut self) -> Result<Self> {
        if self.geometry_log_gains.is_none() {
            self.reset_synapse_times()?;
        }
        Ok(self)
    }

    /// Change a dendritic connection between training steps. Parameter objects,
    /// compartment IDs, synapse endpoints and state slots stay in place. Rebind
    /// existing GPU snapshots after a change.
    pub fn reparent(&mut self, branch: usize, parent: Option<usize>) -> Result<()> {
        let mut morphology = self.morphology().clone();
        morphology.reparent(branch, parent)?;
        if let Some(gains) = self.geometry_log_gains() {
            morphology.effective(&gains.data())?;
        }
        self.spec.morphology = morphology;
        Ok(())
    }

    /// Discrete coordinate search over earlier parents and optional detachment.
    /// The incumbent wins ties. Score candidates without changing the weights.
    /// Failed evaluations leave the original connectivity intact.
    pub fn select_parent(
        &mut self,
        branch: usize,
        candidates: &[Option<usize>],
        mut loss: impl FnMut(&Self) -> Result<f64>,
    ) -> Result<Option<usize>> {
        let mut trial = self.shared_parameters();
        let original = self
            .morphology()
            .nodes()
            .get(branch)
            .ok_or_else(|| Error::InvalidArgument("unknown HH branch".into()))?
            .parent;
        let mut best = original;
        let mut minimum = f64::INFINITY;
        for parent in
            std::iter::once(original).chain(candidates.iter().copied().filter(|&p| p != original))
        {
            trial.reparent(branch, parent)?;
            let value = loss(&trial)?;
            if !value.is_finite() {
                return Err(Error::InvalidArgument("nonfinite HH topology loss".into()));
            }
            if value < minimum {
                best = parent;
                minimum = value;
            }
        }
        if best != original {
            self.reparent(branch, best)?;
        }
        Ok(best)
    }

    pub(super) fn reset_synapse_times(&mut self) -> Result<()> {
        let size = self.morphology().len() * 3;
        let mut values = self
            .geometry_log_gains()
            .map(Tensor::data)
            .unwrap_or_default();
        values.truncate(size);
        values.resize(size + self.synapses().len(), 0.);
        let t = Tensor::new_with_dtype(
            values,
            vec![size + self.synapses().len()],
            self.channels.dtype(),
        )?;
        t.set_requires_grad(true)?;
        self.geometry_log_gains = Some(t);
        Ok(())
    }

    /// Interleaved log diameter, length and axial conductance multipliers
    /// per compartment, followed by one log time constant multiplier per synapse.
    /// Length only applies to cylinders. Roots have no incoming axial edge.
    pub fn geometry_log_gains(&self) -> Option<&Tensor> {
        self.geometry_log_gains.as_ref()
    }

    fn geometry_parameter(&self) -> Result<&Tensor> {
        self.geometry_log_gains().ok_or_else(|| {
            Error::InvalidArgument(
                "call with_trainable_geometry() before editing a cable's geometry".into(),
            )
        })
    }

    /// Set physical scale factors relative to the original morphology. A soma
    /// or explicitly defined compartment scales in area by diameter squared.
    /// The axial multiplier applies after recomputing half-segment resistances.
    pub fn set_compartment_scale(
        &self,
        i: usize,
        diameter: f64,
        length: f64,
        axial: f64,
    ) -> Result<()> {
        let node =
            self.morphology().nodes().get(i).ok_or_else(|| {
                Error::InvalidArgument("HH compartment index out of range".into())
            })?;
        if (node.half_resistance_ohm() == 0. && length != 1.)
            || (node.parent.is_none() && axial != 1.)
        {
            return Err(Error::InvalidArgument(
                "length scales apply to cylinders and axial scales require a parent".into(),
            ));
        }
        let t = self.geometry_parameter()?;
        let mut values = t.data();
        values[3 * i..3 * i + 3].copy_from_slice(&[diameter.ln(), length.ln(), axial.ln()]);
        self.morphology().effective(&values)?;
        t.assign(&values)
    }

    /// Set an absolute chemical relaxation time in milliseconds.
    pub fn set_synapse_tau(&self, i: usize, tau_ms: f64) -> Result<()> {
        let e = self
            .synapses()
            .get(i)
            .ok_or_else(|| Error::InvalidArgument("HH synapse index out of range".into()))?;
        let gain = (tau_ms / e.tau).ln();
        if !gain.is_finite() {
            return Err(Error::InvalidArgument(
                "expected a finite positive synapse time constant".into(),
            ));
        }
        let t = self.geometry_parameter()?;
        let mut values = t.data();
        values[3 * self.morphology().len() + i] = gain;
        t.assign(&values)
    }

    /// Current (area in cm², incoming conductance in mS), in morphology order.
    pub fn effective_geometry(&self) -> Result<Vec<(f64, f64)>> {
        let gains = self
            .geometry_log_gains()
            .map(Tensor::data)
            .unwrap_or_default();
        Ok(self
            .morphology()
            .effective(&gains)?
            .iter()
            .map(|n| (n.area_cm2, n.axial_ms))
            .collect())
    }

    /// Current chemical relaxation times in ms, in synapse order.
    pub fn synapse_time_constants(&self) -> Result<Vec<f64>> {
        let gains = self.geometry_log_gains().map(Tensor::data);
        let offset = self.morphology().len() * 3;
        self.synapses()
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let tau = e.tau * gains.as_ref().map_or(1., |g| g[offset + i].exp());
                if tau.is_finite() && tau > 0. {
                    Ok(tau)
                } else {
                    Err(Error::InvalidArgument(
                        "invalid effective HH synapse time constant".into(),
                    ))
                }
            })
            .collect()
    }
}
