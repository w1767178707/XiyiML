//! A single topology change can affect several cables and affine maps.
//! Match by leaf identity even when the containing graph changes its order.
use super::*;
use crate::nn::{Linear, Module};
use crate::snn::SpikingLayer;
use std::collections::BTreeMap;

type Key = (usize, bool);

#[derive(Debug)]
struct Resize {
    old: Key,
    new: Key,
    coords: Vec<Option<usize>>,
}

/// Source of one optimizer slot after a composed HH edit.
#[derive(Debug)]
pub enum HhParameterTransfer {
    /// Entire unmodified parameter, indexed in the original order.
    Keep(usize),
    /// Surviving flat coordinates of an original parameter. Missing entries start at zero.
    Resize {
        source: usize,
        indices: Vec<Option<usize>>,
    },
    /// Newly introduced tensor, e.g. the first synapse of a cell.
    New,
}

/// Build a candidate HH model without mutating its original tensors.
/// Pass the resulting edit to a composed optimizer when committing the change.
#[derive(Debug, Default)]
pub struct HhModelEdit {
    pub(super) cables: Vec<HhCableMap>,
    resized: Vec<Resize>,
}

fn invalid_edit() -> Error {
    Error::InvalidArgument("HH edit does not identify the model's old and new parameter leaves and trainable flags exactly once".into())
}

fn key(t: &Tensor) -> Key {
    (t.id(), t.requires_grad())
}

impl From<&HhCableMap> for HhModelEdit {
    fn from(map: &HhCableMap) -> Self {
        Self {
            cables: vec![map.clone()],
            ..Default::default()
        }
    }
}

impl HhModelEdit {
    pub fn new() -> Self {
        Self::default()
    }

    /// Include an edit already applied to a user-constructed candidate.
    pub fn include(&mut self, map: &HhCableMap) {
        self.cables.push(map.clone());
    }

    /// Stage a change while retaining the original layer's step mode and readout.
    pub fn cable(
        &mut self,
        layer: &SpikingLayer<HhCable>,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<(SpikingLayer<HhCable>, HhCableMap)> {
        let (cell, map) = layer.cell().edited_topology(edit)?;
        let mut next = if layer.is_rate() {
            SpikingLayer::rate(cell)
        } else {
            SpikingLayer::sequence(cell)
        };
        if let Some(mode) = layer.step_mode() {
            next.set_step_mode(mode);
        }
        self.include(&map);
        Ok((next, map))
    }

    /// Adapt any affine projection before, between or after edited HH layers.
    /// Use None on sides whose dimensions are fixed. New rows, columns and
    /// biases start at zero. The returned layer owns the resized tensors.
    pub fn linear(
        &mut self,
        layer: &Linear,
        input: Option<&HhCableMap>,
        output: Option<&HhCableMap>,
    ) -> Result<Linear> {
        let start = self.resized.len();
        let result = (|| {
            let weight = self.parameter(&layer.weight, &[output, input], 0.)?;
            let bias = layer
                .bias
                .as_ref()
                .map(|t| self.parameter(t, &[output], 0.))
                .transpose()?;
            Linear::from_weights(weight, bias)
        })();
        if result.is_err() {
            self.resized.truncate(start);
        }
        result
    }

    /// Adapt a trainable or frozen tensor in a custom layer. Specify one
    /// entry per axis. An entry of Some(map) means that this axis indexes
    /// compartments of the edited cable. All other axes retain their order.
    pub fn parameter(
        &mut self,
        t: &Tensor,
        axes: &[Option<&HhCableMap>],
        fill: f64,
    ) -> Result<Tensor> {
        let shape = t.shape();
        if !t.is_leaf()
            || !matches!(t.dtype(), DType::F32 | DType::F64)
            || !fill.is_finite()
            || (t.dtype() == DType::F32 && !(fill as f32).is_finite())
            || axes.len() != shape.len()
            || shape.contains(&0)
            || axes
                .iter()
                .zip(&shape)
                .any(|(map, &n)| map.is_some_and(|map| map.old_n != n || map.dtype != t.dtype()))
        {
            return Err(Error::InvalidShape(
                "HH projection axes must match the original dimensions and dtype".into(),
            ));
        }
        if axes
            .iter()
            .flatten()
            .all(|map| map.nodes.iter().copied().eq((0..map.old_n).map(Some)))
        {
            return Ok(t.clone());
        }
        let target: Vec<_> = axes
            .iter()
            .zip(&shape)
            .map(|(map, &n)| map.map_or(n, |m| m.nodes.len()))
            .collect();
        let size = target
            .iter()
            .try_fold(1usize, |a, &v| a.checked_mul(v))
            .ok_or_else(invalid_edit)?;
        let mut coords = Vec::new();
        coords.try_reserve_exact(size).map_err(|_| invalid_edit())?;
        let old = t.data();
        let mut values = Vec::with_capacity(size);
        for flat in 0..size {
            let mut rest = flat;
            let mut stride = 1;
            let mut src = Some(0);
            for i in (0..axes.len()).rev() {
                let index = rest % target[i];
                rest /= target[i];
                let j = axes[i].map_or(Some(index), |map| map.nodes[index]);
                src = src.zip(j).map(|(start, j)| start + j * stride);
                stride *= shape[i];
            }
            coords.push(src);
            values.push(src.map_or(fill, |j| old[j]));
        }
        let next = Tensor::new_with_dtype(values, target, t.dtype())?;
        next.set_requires_grad(t.requires_grad())?;
        self.resized.push(Resize {
            old: key(t),
            new: key(&next),
            coords,
        });
        Ok(next)
    }

    /// Validate an edit against all model leaves, including frozen ones, in
    /// the optimizer backend's own order. Reject missing or duplicate mappings.
    pub fn transfers(
        &self,
        previous: &[Tensor],
        next: &[Tensor],
    ) -> Result<Vec<HhParameterTransfer>> {
        let slots = |params: &[Tensor]| -> Result<BTreeMap<Key, usize>> {
            let result = params
                .iter()
                .enumerate()
                .map(|(i, p)| (key(p), i))
                .collect::<BTreeMap<_, _>>();
            if result.len() != params.len() {
                return Err(invalid_edit());
            }
            Ok(result)
        };
        let mut old = slots(previous)?;
        let mut new = slots(next)?;
        let mut transfers: Vec<Option<HhParameterTransfer>> =
            (0..next.len()).map(|_| None).collect();
        let mut assign =
            |to: Key, source: Option<usize>, indices: Vec<Option<usize>>| -> Result<()> {
                let dst = new.remove(&to).ok_or_else(invalid_edit)?;
                if next[dst].numel() != indices.len() {
                    return Err(invalid_edit());
                }
                transfers[dst] = Some(if let Some(i) = source {
                    if previous[i].dtype() != next[dst].dtype()
                        || previous[i].requires_grad() != next[dst].requires_grad()
                        || indices.iter().flatten().any(|&j| j >= previous[i].numel())
                    {
                        return Err(invalid_edit());
                    }
                    if indices.len() == previous[i].numel()
                        && indices.iter().copied().eq((0..indices.len()).map(Some))
                    {
                        HhParameterTransfer::Keep(i)
                    } else {
                        HhParameterTransfer::Resize { source: i, indices }
                    }
                } else {
                    HhParameterTransfer::New
                });
                Ok(())
            };
        for map in &self.cables {
            let src = map
                .old_parameters
                .iter()
                .map(|k| old.remove(k).ok_or_else(invalid_edit))
                .collect::<Result<Vec<_>>>()?;
            let indices = map.parameter_indices();
            if map.new_parameters.len() != indices.len() {
                return Err(invalid_edit());
            }
            for (&k, (o, coords)) in map.new_parameters.iter().zip(indices) {
                assign(k, o.map(|i| src[i]), coords)?;
            }
        }
        for r in &self.resized {
            let i = old.remove(&r.old).ok_or_else(invalid_edit)?;
            assign(r.new, Some(i), r.coords.clone())?;
        }
        for (k, i) in old {
            let j = new.remove(&k).ok_or_else(invalid_edit)?;
            transfers[j] = Some(HhParameterTransfer::Keep(i));
        }
        transfers
            .into_iter()
            .map(|item| item.ok_or_else(invalid_edit))
            .collect()
    }
}
