use super::{Module, mode_children, own_mode, prefix_mode_states, rng_children, state_children};
use crate::{Error, Result, Tensor, random::RngState};

/// Registered modules without a prescribed forward graph.
#[derive(Debug)]
pub struct ModuleList {
    modules: Vec<Box<dyn Module>>,
    training: bool,
}
impl Default for ModuleList {
    fn default() -> Self {
        Self::new()
    }
}
impl ModuleList {
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            training: true,
        }
    }
    pub fn push(&mut self, mut module: impl Module + 'static) -> &mut Self {
        module.set_training(self.training);
        self.modules.push(Box::new(module));
        self
    }
    pub fn get(&self, index: usize) -> Option<&dyn Module> {
        self.modules.get(index).map(|m| m.as_ref())
    }
    pub fn get_mut(&mut self, index: usize) -> Option<&mut (dyn Module + 'static)> {
        self.modules.get_mut(index).map(|m| m.as_mut())
    }
    /// Insert before index. Later registration indices shift by one.
    pub fn insert(&mut self, index: usize, mut module: impl Module + 'static) -> Result<()> {
        if index > self.len() {
            return Err(Error::InvalidArgument(format!(
                "ModuleList insertion index {index} exceeds length {}",
                self.len()
            )));
        }
        module.set_training(self.training);
        self.modules.insert(index, Box::new(module));
        Ok(())
    }
    /// Remove and return a child. Later children receive consecutive indices.
    pub fn remove(&mut self, index: usize) -> Option<Box<dyn Module>> {
        (index < self.len()).then(|| self.modules.remove(index))
    }
    pub fn iter(&self) -> impl Iterator<Item = &dyn Module> {
        self.modules.iter().map(|m| m.as_ref())
    }
    pub fn len(&self) -> usize {
        self.modules.len()
    }
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }
}
impl Module for ModuleList {
    fn visit_step_children(&mut self, visit: &mut dyn FnMut(&mut dyn Module)) {
        for module in &mut self.modules {
            visit(module.as_mut())
        }
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.iter()
            .enumerate()
            .map(|(i, layer)| (i.to_string(), layer))
            .collect()
    }
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        for module in &self.modules {
            module.apply_dtype_preference(dtype)?;
        }
        Ok(())
    }
    fn validate_initialized(&self) -> Result<()> {
        for module in &self.modules {
            module.validate_initialized()?;
        }
        Ok(())
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        for (i, module) in self.modules.iter().enumerate() {
            module.validate_state_dict(&state_children(state, &i.to_string()))?;
        }
        Ok(())
    }
    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        Err(Error::InvalidArgument(
            "ModuleList has no implicit forward; call its children explicitly".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.modules
            .iter()
            .enumerate()
            .flat_map(|(i, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(n, t)| (format!("{i}.{n}"), t))
            })
            .collect()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.modules
            .iter()
            .enumerate()
            .flat_map(|(i, m)| {
                m.named_buffers()
                    .into_iter()
                    .map(move |(n, t)| (format!("{i}.{n}"), t))
            })
            .collect()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.modules
            .iter()
            .enumerate()
            .flat_map(|(i, m)| {
                m.rng_states()
                    .into_iter()
                    .map(move |(n, t)| (format!("{i}.{n}"), t))
            })
            .collect()
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        for (i, m) in self.modules.iter().enumerate() {
            m.load_rng_states(&rng_children(states, &i.to_string()))?;
        }
        Ok(())
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        let mut states = vec![(String::new(), self.training)];
        for (i, module) in self.modules.iter().enumerate() {
            states.extend(prefix_mode_states(
                &i.to_string(),
                module.named_mode_states(),
            ));
        }
        states
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        self.training = own_mode(states);
        for (i, module) in self.modules.iter_mut().enumerate() {
            module.load_mode_states(&mode_children(states, &i.to_string()))?;
        }
        Ok(())
    }
    fn train(&mut self) {
        self.training = true;
        for m in &mut self.modules {
            m.train();
        }
    }
    fn eval(&mut self) {
        self.training = false;
        for m in &mut self.modules {
            m.eval();
        }
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// Modules registered under stable user-supplied names, preserving insertion order.
#[derive(Debug)]
pub struct ModuleDict {
    modules: Vec<(String, Box<dyn Module>)>,
    training: bool,
}
impl Default for ModuleDict {
    fn default() -> Self {
        Self::new()
    }
}
impl ModuleDict {
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            training: true,
        }
    }
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        mut module: impl Module + 'static,
    ) -> Result<()> {
        let name = name.into();
        if name.is_empty() || name.contains('.') {
            return Err(Error::InvalidArgument(
                "module names must be nonempty and contain no dot".into(),
            ));
        }
        module.set_training(self.training);
        if let Some((_, old)) = self.modules.iter_mut().find(|(n, _)| n == &name) {
            *old = Box::new(module);
        } else {
            self.modules.push((name, Box::new(module)));
        }
        Ok(())
    }
    pub fn get(&self, name: &str) -> Option<&dyn Module> {
        self.modules
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, m)| m.as_ref())
    }
    pub fn get_mut(&mut self, name: &str) -> Option<&mut (dyn Module + 'static)> {
        self.modules
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, m)| m.as_mut())
    }
    pub fn remove(&mut self, name: &str) -> Option<Box<dyn Module>> {
        let index = self.modules.iter().position(|(n, _)| n == name)?;
        Some(self.modules.remove(index).1)
    }
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.modules.iter().map(|(name, _)| name.as_str())
    }
    /// Visit registered children in insertion order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &dyn Module)> {
        self.modules
            .iter()
            .map(|(name, m)| (name.as_str(), m.as_ref()))
    }
    pub fn len(&self) -> usize {
        self.modules.len()
    }
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }
}
impl Module for ModuleDict {
    fn visit_step_children(&mut self, visit: &mut dyn FnMut(&mut dyn Module)) {
        for (_, module) in &mut self.modules {
            visit(module.as_mut())
        }
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.iter()
            .map(|(name, layer)| (name.to_owned(), layer))
            .collect()
    }
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        for (_, module) in &self.modules {
            module.apply_dtype_preference(dtype)?;
        }
        Ok(())
    }
    fn validate_initialized(&self) -> Result<()> {
        for (_, module) in &self.modules {
            module.validate_initialized()?;
        }
        Ok(())
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        for (name, module) in &self.modules {
            module.validate_state_dict(&state_children(state, name))?;
        }
        Ok(())
    }
    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        Err(Error::InvalidArgument(
            "ModuleDict has no implicit forward; select a named child".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.modules
            .iter()
            .flat_map(|(prefix, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(n, t)| (format!("{prefix}.{n}"), t))
            })
            .collect()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.modules
            .iter()
            .flat_map(|(prefix, m)| {
                m.named_buffers()
                    .into_iter()
                    .map(move |(n, t)| (format!("{prefix}.{n}"), t))
            })
            .collect()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.modules
            .iter()
            .flat_map(|(prefix, m)| {
                m.rng_states()
                    .into_iter()
                    .map(move |(n, t)| (format!("{prefix}.{n}"), t))
            })
            .collect()
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        for (n, m) in &self.modules {
            m.load_rng_states(&rng_children(states, n))?;
        }
        Ok(())
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        let mut states = vec![(String::new(), self.training)];
        for (name, module) in &self.modules {
            states.extend(prefix_mode_states(name, module.named_mode_states()));
        }
        states
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        self.training = own_mode(states);
        for (name, module) in &mut self.modules {
            module.load_mode_states(&mode_children(states, name))?;
        }
        Ok(())
    }
    fn train(&mut self) {
        self.training = true;
        for (_, m) in &mut self.modules {
            m.train();
        }
    }
    fn eval(&mut self) {
        self.training = false;
        for (_, m) in &mut self.modules {
            m.eval();
        }
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
