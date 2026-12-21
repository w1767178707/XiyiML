//! Atomic topology changes between training steps.
use super::{HhCable, HhMorphology, HhSynapse, Model, SpikingCell};
use crate::{DType, Error, Result, Tensor};
use std::ops::Range;

mod model;
mod optimizer;
pub use model::{HhModelEdit, HhParameterTransfer};

/// New-to-old row indices after a topology edit. None denotes a new row.
/// A compartment maps 10 channel entries, three geometry gains and four state
/// slots. A synapse maps one conductance gain, one time gain and one state.
#[derive(Debug, Clone)]
pub struct HhCableMap {
    nodes: Vec<Option<usize>>,
    edges: Vec<Option<usize>>,
    old_n: usize,
    old_s: usize,
    geometry: bool,
    old_parameters: Vec<(usize, bool)>,
    new_parameters: Vec<(usize, bool)>,
    initial: [f64; 4],
    dtype: DType,
}

fn identities(cell: &HhCable) -> Vec<(usize, bool)> {
    cell.cell_parameters()
        .iter()
        .map(|(_, t)| (t.id(), t.requires_grad()))
        .collect()
}

impl crate::snn::SpikingLayer<HhCable> {
    /// Access the cable between training steps, e.g. to edit its morphology.
    pub fn cell_mut(&mut self) -> &mut HhCable {
        &mut self.neuron
    }
}

impl HhCableMap {
    pub fn compartments(&self) -> &[Option<usize>] {
        &self.nodes
    }
    pub fn synapses(&self) -> &[Option<usize>] {
        &self.edges
    }

    /// Whether every node and synapse kept its original row. Reparenting
    /// alone can reuse all parameter buffers, optimizer slots and states.
    pub fn preserves_layout(&self) -> bool {
        self.nodes.iter().copied().eq((0..self.old_n).map(Some))
            && self.edges.iter().copied().eq((0..self.old_s).map(Some))
    }

    /// Whether these are the edited leaves in registration order, including
    /// frozen parameters. The trainable flags must also match.
    pub fn matches_parameters(&self, parameters: &[Tensor]) -> bool {
        !self.new_parameters.is_empty()
            && parameters
                .iter()
                .map(|t| (t.id(), t.requires_grad()))
                .eq(self.new_parameters.iter().copied())
    }

    /// As [Self::matches_parameters], for the leaves before this edit.
    pub fn matches_previous_parameters(&self, parameters: &[Tensor]) -> bool {
        parameters
            .iter()
            .map(|t| (t.id(), t.requires_grad()))
            .eq(self.old_parameters.iter().copied())
    }

    /// For each edited parameter (including frozen leaves), return its old
    /// parameter slot and the source flat index of each new coordinate.
    /// A missing slot or coordinate represents newly introduced state.
    pub fn parameter_indices(&self) -> Vec<(Option<usize>, Vec<Option<usize>>)> {
        let nodes = |width| {
            self.nodes
                .iter()
                .flat_map(move |n| (0..width).map(move |j| n.map(|i| width * i + j)))
        };
        let mut out = vec![(Some(0), nodes(10).collect())];
        if !self.edges.is_empty() {
            out.push(((self.old_s != 0).then_some(1), self.edges.clone()));
        }
        if self.geometry {
            let old_slot = 1 + usize::from(self.old_s != 0);
            let tau = self.edges.iter().map(|e| e.map(|i| 3 * self.old_n + i));
            out.push((Some(old_slot), nodes(3).chain(tau).collect()));
        }
        out
    }

    /// Move packed optimizer moments, one [rows, parameter.numel()] tensor
    /// per original leaf, to the edited layout. New coordinates start at zero.
    pub fn remap_moments(&self, moments: &[Tensor]) -> Result<Vec<Tensor>> {
        let mut widths = vec![10 * self.old_n];
        if self.old_s != 0 {
            widths.push(self.old_s);
        }
        if self.geometry {
            widths.push(3 * self.old_n + self.old_s);
        }
        let rows = moments
            .first()
            .and_then(|t| t.shape().first().copied())
            .unwrap_or(0);
        if rows == 0
            || moments.len() != widths.len()
            || moments.iter().zip(widths).any(|(t, width)| {
                t.shape() != [rows, width]
                    || t.dtype() != self.dtype
                    || t.data().iter().any(|v| !v.is_finite())
            })
        {
            return Err(Error::InvalidShape(
                "invalid HH optimizer moment layout or values".into(),
            ));
        }
        self.parameter_indices()
            .into_iter()
            .map(|(src, coords)| {
                let width = coords.len();
                let Some(i) = src else {
                    return Tensor::full(&[rows, width], 0., self.dtype);
                };
                let t = &moments[i];
                let old = t.shape()[1];
                let indices = coords
                    .into_iter()
                    .map(|j| j.unwrap_or(old))
                    .collect::<Vec<_>>();
                self.gather(t, old, &[0.], &indices)
            })
            .collect()
    }

    fn gather(
        &self,
        x: &Tensor,
        width: usize,
        defaults: &[f64],
        indices: &[usize],
    ) -> Result<Tensor> {
        let mut shape = x.shape();
        if x.dtype() != self.dtype || shape.last() != Some(&width) || shape.contains(&0) {
            return Err(Error::InvalidShape(
                "expected the original HH width and dtype".into(),
            ));
        }
        if indices.iter().copied().eq(0..width) {
            return Ok(x.clone());
        }
        if indices.iter().all(|i| *i < width) {
            return x.index_select(-1, indices);
        }
        let axis = shape.len() - 1;
        shape[axis] = defaults.len();
        let fill = Tensor::new_with_dtype(defaults.to_vec(), [defaults.len()], self.dtype)?
            .expand(&shape)?;
        Tensor::concat(&[x.clone(), fill], axis)?.index_select(-1, indices)
    }

    /// Move a saved state to the edited layout. New cells start at rest
    /// and new chemical synapses are closed. Retained entries preserve BPTT.
    pub fn remap_state(&self, state: &Tensor) -> Result<Tensor> {
        let width = 4 * self.old_n + self.old_s;
        let mut indices = Vec::with_capacity(4 * self.nodes.len() + self.edges.len());
        for node in &self.nodes {
            let start = node.map_or(width, |i| 4 * i);
            indices.extend(start..start + 4);
        }
        indices.extend(
            self.edges
                .iter()
                .map(|e| e.map_or(width + 4, |i| 4 * self.old_n + i)),
        );
        let [v, m, h, n] = self.initial;
        self.gather(state, width, &[v, m, h, n, 0.], &indices)
    }

    /// Remap the final compartment axis, driving new compartments with zero.
    pub fn remap_input(&self, input: &Tensor) -> Result<Tensor> {
        let indices: Vec<_> = self.nodes.iter().map(|i| i.unwrap_or(self.old_n)).collect();
        self.gather(input, self.old_n, &[0.], &indices)
    }
}

/// Draft used by [HhCable::edit_topology]. Deletion immediately compacts
/// indices in the draft. Use [Self::mapping] to locate surviving rows.
#[derive(Debug)]
pub struct HhCableEditor {
    tree: HhMorphology,
    edges: Vec<HhSynapse>,
    map: HhCableMap,
}

impl HhCableEditor {
    pub fn morphology(&self) -> &HhMorphology {
        &self.tree
    }
    pub fn synapses(&self) -> &[HhSynapse] {
        &self.edges
    }
    pub fn mapping(&self) -> &HhCableMap {
        &self.map
    }

    pub fn soma(&mut self, diameter_um: f64) -> Result<usize> {
        let i = self.tree.soma(diameter_um)?;
        self.map.nodes.push(None);
        Ok(i)
    }

    pub fn add_compartment(
        &mut self,
        parent: Option<usize>,
        area_cm2: f64,
        axial_ms: f64,
    ) -> Result<usize> {
        let i = self.tree.add_compartment(parent, area_cm2, axial_ms)?;
        self.map.nodes.push(None);
        Ok(i)
    }

    pub fn dendrite(
        &mut self,
        parent: usize,
        length_um: f64,
        diameter_um: f64,
        resistivity_ohm_cm: f64,
    ) -> Result<usize> {
        Ok(self
            .branch(parent, length_um, diameter_um, resistivity_ohm_cm, 1)?
            .start)
    }

    pub fn branch(
        &mut self,
        parent: usize,
        length_um: f64,
        diameter_um: f64,
        resistivity_ohm_cm: f64,
        segments: usize,
    ) -> Result<Range<usize>> {
        let range =
            self.tree
                .branch(parent, length_um, diameter_um, resistivity_ohm_cm, segments)?;
        self.map.nodes.resize(self.tree.len(), None);
        Ok(range)
    }

    pub fn reparent(&mut self, branch: usize, parent: Option<usize>) -> Result<()> {
        self.tree.reparent(branch, parent)
    }

    pub fn add_synapse(&mut self, edge: HhSynapse) -> Result<usize> {
        edge.validate(self.tree.len())?;
        self.edges.push(edge);
        self.map.edges.push(None);
        Ok(self.edges.len() - 1)
    }

    pub fn remove_synapse(&mut self, index: usize) -> Result<()> {
        if index >= self.edges.len() {
            return Err(Error::InvalidArgument("unknown HH synapse".into()));
        }
        self.edges.remove(index);
        self.map.edges.remove(index);
        Ok(())
    }

    /// Delete a leaf and its incident synapses. A non-leaf must first
    /// have its children moved, or be deleted with [Self::remove_subtree].
    pub fn remove_compartment(&mut self, index: usize) -> Result<()> {
        self.remove(index, false)
    }

    /// Delete a compartment, every descendant, and their incident synapses.
    pub fn remove_subtree(&mut self, index: usize) -> Result<()> {
        self.remove(index, true)
    }

    fn remove(&mut self, index: usize, subtree: bool) -> Result<()> {
        let mapping = self.tree.prune(index, subtree)?;
        let mut kept = mapping.iter();
        self.map
            .nodes
            .retain(|_| kept.next().is_some_and(Option::is_some));
        let mut origins = self.map.edges.iter();
        let mut edges = Vec::new();
        self.edges.retain_mut(|edge| {
            let origin = origins.next().copied().flatten();
            let (Some(pre), Some(post)) = (mapping[edge.pre], mapping[edge.post]) else {
                return false;
            };
            edge.pre = pre;
            edge.post = post;
            edges.push(origin);
            true
        });
        self.map.edges = edges;
        Ok(())
    }
}

impl HhCable {
    /// Build a candidate layout with independent leaves, keeping this cable
    /// intact until a caller has successfully migrated its other state.
    pub fn edited_topology(
        &self,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<(Self, HhCableMap)> {
        let mut staged = self.shared_parameters();
        let map = staged.edit_topology(edit)?;
        Ok((staged, map))
    }

    /// Commit a group of changes atomically between optimizer steps.
    /// Surviving rows retain their values and trainability. For CPU training
    /// use [Self::edit_with_adam] or [Self::edit_with_sgd] to transfer moments.
    /// For automatic GPU resizing use the GPU crate’s Gpu::editable_hh.
    pub fn edit_topology(
        &mut self,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<HhCableMap> {
        let old_n = self.morphology().len();
        let old_s = self.synapses().len();
        let dtype = self.channels.dtype();
        let mut draft = HhCableEditor {
            tree: self.morphology().clone(),
            edges: self.synapses().to_vec(),
            map: HhCableMap {
                nodes: (0..old_n).map(Some).collect(),
                edges: (0..old_s).map(Some).collect(),
                old_n,
                old_s,
                geometry: self.geometry_log_gains.is_some(),
                old_parameters: identities(self),
                new_parameters: Vec::new(),
                initial: self.base().initial(),
                dtype,
            },
        };
        edit(&mut draft)?;
        let HhCableEditor {
            tree,
            edges,
            mut map,
        } = draft;
        if tree.is_empty() {
            return Err(Error::InvalidArgument(
                "cannot remove every HH compartment".into(),
            ));
        }
        let n = tree.len();
        let s = edges.len();
        let leaf =
            |values: Vec<f64>, shape: Vec<usize>, source: Option<&Tensor>| -> Result<Tensor> {
                let t = Tensor::new_with_dtype(values, shape, dtype)?;
                t.set_requires_grad(source.is_none_or(Tensor::requires_grad))?;
                Ok(t)
            };
        let defaults = Self::default_channels(*self.base());
        let old = self.channels.data();
        let mut channels = Vec::with_capacity(10 * n);
        for origin in &map.nodes {
            channels.extend_from_slice(
                origin.map_or(defaults.as_slice(), |i| &old[10 * i..10 * i + 10]),
            );
        }
        let channels = leaf(channels, vec![n, 10], Some(&self.channels))?;
        let synapse_log_gains = if s == 0 {
            None
        } else {
            let old = self
                .synapse_log_gains()
                .map(Tensor::data)
                .unwrap_or_default();
            let values = map.edges.iter().map(|e| e.map_or(0., |i| old[i])).collect();
            Some(leaf(values, vec![s], self.synapse_log_gains())?)
        };
        let geometry_log_gains = if let Some(g) = self.geometry_log_gains() {
            let old = g.data();
            let mut values = vec![0.; 3 * n + s];
            for (j, source) in map.nodes.iter().enumerate() {
                if let Some(i) = *source {
                    values[3 * j..3 * j + 3].copy_from_slice(&old[3 * i..3 * i + 3]);
                }
            }
            for (j, source) in map.edges.iter().enumerate() {
                if let Some(i) = *source {
                    values[3 * n + j] = old[3 * old_n + i];
                }
            }
            tree.effective(&values)?;
            Some(leaf(values, vec![3 * n + s], Some(g))?)
        } else {
            None
        };
        self.spec.morphology = tree;
        self.spec.synapses = edges;
        self.channels = channels;
        self.synapse_log_gains = synapse_log_gains;
        self.geometry_log_gains = geometry_log_gains;
        map.new_parameters = identities(self);
        Ok(map)
    }
}
