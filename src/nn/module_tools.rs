use super::Module;
use crate::{Error, Result, Tensor};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Registration names absent on either side of a partial state load, sorted by name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IncompatibleKeys {
    pub missing_keys: Vec<String>,
    pub unexpected_keys: Vec<String>,
}

/// Counts each parameter identity once. Bytes describe logical elements, excluding gradients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParameterSummary {
    pub tensors: usize,
    pub elements: usize,
    pub trainable_elements: usize,
    pub bytes: usize,
}

/// Registration-aware conveniences for built-in and user-defined modules.
pub trait ModuleExt: Module {
    /// Export parameters and persistent buffers, using SafeTensors by default.
    fn save_weights(&self, path: impl AsRef<std::path::Path>) -> Result<()>
    where
        Self: Sized,
    {
        crate::checkpoint::save_model(path, self)
    }
    /// Restore weights into the existing parameter storage, retaining mode and gradient flags.
    fn load_weights(&self, path: impl AsRef<std::path::Path>) -> Result<()>
    where
        Self: Sized,
    {
        crate::checkpoint::load_model(path, self)
    }
    /// Restore compatible weights, then put all registered modules in evaluation mode.
    /// Use `train::predict` for a gradient-disabled forward pass.
    fn load_for_inference(&mut self, path: impl AsRef<std::path::Path>) -> Result<()>
    where
        Self: Sized,
    {
        self.load_weights(path)?;
        self.eval();
        Ok(())
    }
    /// Follow a dotted registration path. The empty path denotes this module.
    fn get_submodule(&self, path: &str) -> Result<&dyn Module>
    where
        Self: Sized,
    {
        super::get_submodule(self, path)
    }
    /// Visit the root and all registered paths in depth-first model order.
    fn named_modules(&self) -> Result<Vec<(String, &dyn Module)>>
    where
        Self: Sized,
    {
        super::named_modules(self)
    }
    /// Mode and inclusive parameter counts for each registered module.
    fn module_summary(&self) -> Result<Vec<super::ModuleInfo>>
    where
        Self: Sized,
    {
        super::module_summary(self)
    }
    /// Take an independent, detached in-memory checkpoint of registered parameters
    /// and buffers. Strides, shared storage, and integer/float bit patterns survive.
    fn snapshot_state_dict(&self) -> Result<BTreeMap<String, Tensor>> {
        let registered = self.try_state_dict()?;
        let mut storages = BTreeMap::<usize, Vec<_>>::new();
        for (name, tensor) in &registered {
            storages
                .entry(tensor.storage_id())
                .or_default()
                .push((name, tensor));
        }
        let mut snapshot = BTreeMap::new();
        for entries in storages.values() {
            let views: Vec<_> = entries.iter().map(|&(_, p)| p).collect();
            for (&(name, _), copy) in entries.iter().zip(Tensor::preview_storage_views(&views)) {
                snapshot.insert(name.clone(), copy);
            }
        }
        Ok(snapshot)
    }
    /// First registration name and shared handle for each trainable parameter.
    fn named_trainable_parameters(&self) -> Result<Vec<(String, Tensor)>> {
        self.validate_initialized()?;
        let mut seen = HashSet::new();
        self.named_parameters()
            .into_iter()
            .filter(|(_, p)| p.requires_grad() && seen.insert(p.id()))
            .map(|(name, p)| {
                if p.is_leaf() {
                    Ok((name, p))
                } else {
                    Err(Error::InvalidArgument(format!(
                        "trainable parameter {name:?} must be a leaf"
                    )))
                }
            })
            .collect()
    }
    /// Borrow a shared parameter handle by its full dotted registration name.
    fn get_parameter(&self, name: &str) -> Result<Tensor> {
        lookup(self.named_parameters(), name, "parameter")
    }
    /// Borrow a persistent buffer by its full dotted registration name.
    fn get_buffer(&self, name: &str) -> Result<Tensor> {
        lookup(self.named_buffers(), name, "buffer")
    }
    /// Clear accumulated gradients, including any left on frozen parameters.
    fn zero_grad(&self) {
        for p in self.parameters() {
            p.zero_grad();
        }
    }
    /// Freeze or unfreeze all registered parameters of this module and its descendants.
    /// Build a new optimizer when changing which parameters participate in Trainer.
    fn requires_grad_(&self, enabled: bool) -> Result<()> {
        self.validate_initialized()?;
        let parameters = self.parameters();
        if parameters
            .iter()
            .any(|p| !p.is_leaf() || (enabled && !p.dtype().is_floating()))
        {
            return Err(Error::Autograd(
                "gradient tracking needs leaf parameters and a floating dtype when enabled".into(),
            ));
        }
        for p in parameters {
            p.set_requires_grad(enabled)?;
        }
        Ok(())
    }
    fn parameter_summary(&self) -> Result<ParameterSummary> {
        self.validate_initialized()?;
        let mut seen = HashSet::new();
        let mut summary = ParameterSummary::default();
        let overflow = || Error::InvalidShape("model parameter count overflows".into());
        for p in self
            .parameters()
            .into_iter()
            .filter(|p| seen.insert(p.id()))
        {
            summary.tensors += 1;
            summary.elements = summary
                .elements
                .checked_add(p.numel())
                .ok_or_else(overflow)?;
            if p.requires_grad() {
                summary.trainable_elements += p.numel();
            }
            let bytes = p
                .numel()
                .checked_mul(p.dtype().element_size())
                .ok_or_else(overflow)?;
            summary.bytes = summary.bytes.checked_add(bytes).ok_or_else(overflow)?;
        }
        Ok(summary)
    }
    /// Load matching entries in place. A bad shape, dtype, alias conflict or model
    /// invariant aborts the entire load. Missing aliases still reflect shared writes.
    fn load_state_dict_partial(
        &self,
        state: &BTreeMap<String, Tensor>,
    ) -> Result<IncompatibleKeys> {
        self.validate_initialized()?;
        let registered: Vec<_> = self
            .named_parameters()
            .into_iter()
            .chain(self.named_buffers())
            .collect();
        let names: BTreeSet<_> = registered.iter().map(|(n, _)| n.clone()).collect();
        if names.len() != registered.len() {
            return Err(Error::Format("duplicate model registration name".into()));
        }
        let supplied: BTreeSet<_> = state.keys().cloned().collect();
        let report = IncompatibleKeys {
            missing_keys: names.difference(&supplied).cloned().collect(),
            unexpected_keys: supplied.difference(&names).cloned().collect(),
        };
        let mut targets = Vec::new();
        let mut saved = Vec::new();
        for (name, target) in &registered {
            if let Some(value) = state.get(name) {
                targets.push((name.clone(), target.clone()));
                saved.push((name.clone(), value.clone()));
            }
        }
        if !targets.is_empty() {
            crate::checkpoint::restore_named_tensors_with_validation(&targets, &saved, || {
                let mut groups = BTreeMap::<usize, Vec<_>>::new();
                for (name, p) in &registered {
                    groups.entry(p.storage_id()).or_default().push((name, p));
                }
                let mut candidate = BTreeMap::new();
                for group in groups.values() {
                    let selected = group.iter().find_map(|(n, _)| state.get(*n));
                    if let Some(value) = selected
                        && group.iter().all(|(_, p)| p.id() == group[0].1.id())
                    {
                        // One identity, possibly registered under multiple names.
                        for &(name, _) in group {
                            candidate.insert(name.clone(), value.detach());
                        }
                    } else if selected.is_some() {
                        // Different strided views of a storage can overlap. Validate the
                        // exact prospective values of missing and supplied names alike.
                        let views: Vec<_> = group.iter().map(|(_, p)| *p).collect();
                        let shadows = Tensor::preview_storage_views(&views);
                        for (&(name, _), shadow) in group.iter().zip(shadows) {
                            if let Some(value) = state.get(name) {
                                shadow.assign_tensor(value)?;
                            }
                            candidate.insert(name.clone(), shadow);
                        }
                    } else {
                        for &(name, p) in group {
                            candidate.insert(name.clone(), p.detach());
                        }
                    }
                }
                self.validate_state_dict(&candidate)
            })?;
        }
        Ok(report)
    }
}
impl<M: Module + ?Sized> ModuleExt for M {}

fn lookup(entries: Vec<(String, Tensor)>, name: &str, kind: &str) -> Result<Tensor> {
    let mut hits = entries.into_iter().filter(|(n, _)| n == name);
    let (_, value) = hits
        .next()
        .ok_or_else(|| Error::InvalidArgument(format!("unknown {kind} {name:?}")))?;
    if hits.next().is_some() {
        return Err(Error::InvalidArgument(format!("ambiguous {kind} {name:?}")));
    }
    Ok(value)
}
