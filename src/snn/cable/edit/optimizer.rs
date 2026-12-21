//! Keep parameter-group membership and per-leaf optimizer state across edits.
use super::*;
use crate::optim::{Adam, Optimizer, OptimizerKind, OptimizerState, Sgd};

impl HhCable {
    /// Edit this cable and a CPU Adam, AdamW or AMSGrad optimizer atomically.
    /// All trainable cable leaves must be in the optimizer. Other layers keep
    /// their state. Surviving leaves keep their step counts and initialize
    /// new coordinates with zero moments. A new synapse tensor joins the
    /// first trainable cable parameter's group and starts at step zero.
    pub fn edit_with_adam(
        &mut self,
        optimizer: &mut Adam,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<HhCableMap> {
        self.edit_with(optimizer, Adam::new, edit)
    }

    /// As [Self::edit_with_adam], preserving CPU SGD momentum and its groups.
    pub fn edit_with_sgd(
        &mut self,
        optimizer: &mut Sgd,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<HhCableMap> {
        self.edit_with(optimizer, Sgd::new, edit)
    }

    fn edit_with<O: Optimizer>(
        &mut self,
        optimizer: &mut O,
        build: fn(Vec<Tensor>, f64) -> Result<O>,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<HhCableMap> {
        let (staged, map) = self.edited_topology(edit)?;
        let leaves = staged.cell_parameters();
        let (parameters, state) = map.optimizer_state(optimizer, &leaves)?;
        let mut replacement = build(parameters, state.learning_rate)?;
        replacement.load_state_dict(&state)?;
        *optimizer = replacement;
        *self = staged;
        Ok(map)
    }
}

impl HhCableMap {
    fn optimizer_state(
        &self,
        optimizer: &impl Optimizer,
        leaves: &[(String, Tensor)],
    ) -> Result<(Vec<Tensor>, OptimizerState)> {
        let original = optimizer.parameters();
        let slots: Vec<_> = self
            .old_parameters
            .iter()
            .map(|(id, _)| original.iter().position(|t| t.id() == *id))
            .collect();
        let Some(&anchor) = slots.iter().flatten().next() else {
            return Err(Error::InvalidArgument(
                "optimizer does not own this HH cable".into(),
            ));
        };
        if self
            .old_parameters
            .iter()
            .zip(&slots)
            .any(|((_, trainable), slot)| *trainable != slot.is_some())
        {
            return Err(Error::InvalidArgument(
                "HH optimizer trainable leaves do not match the cable".into(),
            ));
        }

        let indices = self.parameter_indices();
        let new_synapse = indices.iter().position(|(old, _)| old.is_none());
        let mut layout = Vec::new();
        for (i, p) in original.iter().enumerate() {
            let slot = slots.iter().position(|v| *v == Some(i));
            let (parameter, coords) = if let Some(k) = slot {
                let Some(j) = indices.iter().position(|(old, _)| *old == Some(k)) else {
                    continue; // last synapse removed
                };
                (&leaves[j].1, Some(indices[j].1.as_slice()))
            } else {
                (p, None)
            };

            layout.push(Slot {
                parameter,
                source: i,
                coords,
                new: false,
            });
            if i == anchor
                && let Some(j) = new_synapse
            {
                layout.push(Slot {
                    parameter: &leaves[j].1,
                    source: i,
                    coords: None,
                    new: true,
                });
            }
        }
        remap_optimizer(optimizer, layout)
    }
}

struct Slot<'a> {
    parameter: &'a Tensor,
    source: usize,
    coords: Option<&'a [Option<usize>]>,
    new: bool,
}

impl HhModelEdit {
    /// Prepare an Adam-family optimizer for a candidate model. The optimizer
    /// must own every trainable leaf in the original model, with no extras.
    pub fn adam(
        &self,
        old: &impl crate::nn::Module,
        next: &impl crate::nn::Module,
        optimizer: &Adam,
    ) -> Result<Adam> {
        self.optimizer(old, next, optimizer, Adam::new)
    }
    /// As [Self::adam], preserving parameter groups and SGD momentum.
    pub fn sgd(
        &self,
        old: &impl crate::nn::Module,
        next: &impl crate::nn::Module,
        optimizer: &Sgd,
    ) -> Result<Sgd> {
        self.optimizer(old, next, optimizer, Sgd::new)
    }

    fn optimizer<O: Optimizer>(
        &self,
        old: &impl crate::nn::Module,
        next: &impl crate::nn::Module,
        optimizer: &O,
        build: fn(Vec<Tensor>, f64) -> Result<O>,
    ) -> Result<O> {
        let previous = old.parameters();
        let current = next.parameters();
        let transfers = self.transfers(&previous, &current)?;
        let owners = optimizer
            .parameters()
            .iter()
            .enumerate()
            .map(|(i, t)| (t.id(), i))
            .collect::<std::collections::BTreeMap<_, _>>();
        if owners.is_empty()
            || previous.iter().filter(|p| p.requires_grad()).count() != owners.len()
            || previous
                .iter()
                .any(|p| p.requires_grad() != owners.contains_key(&p.id()))
        {
            return Err(Error::InvalidArgument(
                "optimizer does not match the original model".into(),
            ));
        }
        let mut slots = Vec::new();
        for (parameter, change) in current.iter().zip(&transfers) {
            if !parameter.requires_grad() {
                continue;
            }
            let (source, coords, new) = match change {
                HhParameterTransfer::Keep(i) => (owners[&previous[*i].id()], None, false),
                HhParameterTransfer::Resize { source, indices } => (
                    owners[&previous[*source].id()],
                    Some(indices.as_slice()),
                    false,
                ),
                HhParameterTransfer::New => {
                    let anchor = self
                        .cables
                        .iter()
                        .find(|map| {
                            map.new_parameters
                                .iter()
                                .any(|(id, _)| *id == parameter.id())
                        })
                        .and_then(|map| {
                            map.old_parameters.iter().find_map(|(id, _)| owners.get(id))
                        })
                        .copied()
                        .unwrap_or(0);
                    (anchor, None, true)
                }
            };
            slots.push(Slot {
                parameter,
                source,
                coords,
                new,
            });
        }
        let (params, state) = remap_optimizer(optimizer, slots)?;
        let mut result = build(params, state.learning_rate)?;
        result.load_state_dict(&state)?;
        Ok(result)
    }
}

fn remap_optimizer(
    optimizer: &impl Optimizer,
    slots: Vec<Slot<'_>>,
) -> Result<(Vec<Tensor>, OptimizerState)> {
    let mut state = optimizer.state_dict();
    let mut groups = std::mem::take(&mut state.param_groups);
    let mut group_of = vec![0; optimizer.parameters().len()];
    for (i, g) in groups.iter_mut().enumerate() {
        for p in g.parameter_indices.drain(..) {
            group_of[p] = i;
        }
    }
    let mut parameters = Vec::new();
    let mut steps = Vec::new();
    let mut first = Vec::new();
    let mut second = Vec::new();
    let mut extra = Vec::new();

    for slot in slots {
        let i = slot.source;
        let parameter = slot.parameter;
        groups[group_of[i]].parameter_indices.push(parameters.len());
        parameters.push(parameter.clone());
        if slot.new {
            let n = parameter.numel();
            let adam = state.kind == OptimizerKind::Adam;
            steps.push(0);
            first.push(vec![0.; if adam { n } else { 0 }]);
            second.push(vec![0.; if adam { n } else { 0 }]);
            extra.push(vec![
                0.;
                if adam && state.config.get(5) == Some(&1.) {
                    n
                } else {
                    0
                }
            ]);
            continue;
        }
        let copy = |values: &mut Vec<f64>| match slot.coords {
            Some(coords) if !values.is_empty() => {
                coords.iter().map(|j| j.map_or(0., |j| values[j])).collect()
            }
            _ => std::mem::take(values),
        };
        steps.push(state.parameter_steps[i]);
        first.push(copy(&mut state.first_moments[i]));
        second.push(copy(&mut state.second_moments[i]));
        extra.push(copy(&mut state.extra_moments[i]));
    }
    // Cycling optimizers append one momentum per group to the config.
    // Compact that trailer in the same order as empty groups disappear.
    let base = if state.kind == OptimizerKind::Sgd {
        4
    } else {
        6
    };
    if state.config.len() > base {
        let values = state.config.split_off(base);
        state.config.extend(
            values
                .into_iter()
                .zip(&groups)
                .filter_map(|(v, g)| (!g.parameter_indices.is_empty()).then_some(v)),
        );
    }
    groups.retain(|g| !g.parameter_indices.is_empty());
    let Some(head) = groups.first() else {
        return Err(Error::InvalidArgument(
            "edit would remove every optimizer parameter".into(),
        ));
    };
    state.learning_rate = head.learning_rate;
    state.param_groups = groups;
    state.parameter_steps = steps;
    state.parameter_shapes = parameters.iter().map(Tensor::shape).collect();
    state.first_moments = first;
    state.second_moments = second;
    state.extra_moments = extra;
    Ok((parameters, state))
}
