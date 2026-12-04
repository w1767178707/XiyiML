//! Explicit registration of existing parameter leaves. Containers preserve
//! tensor identity, storage, dtype and the caller's requires_grad flag.
use super::Module;
use crate::{Error, Result, Tensor};

fn validate_parameter(value: &Tensor) -> Result<()> {
    if !value.dtype().is_floating() || !value.is_leaf() {
        return Err(Error::InvalidArgument(
            "registered parameters must be floating leaves; detach graph values explicitly".into(),
        ));
    }
    Ok(())
}
fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() || name.contains('.') || name.contains('\0') {
        return Err(Error::InvalidArgument(
            "parameter names must be nonempty and contain neither dot nor NUL".into(),
        ));
    }
    Ok(())
}

/// Ordered parameter leaves with numeric state names. Unlike Python's implicit
/// Tensor-to-Parameter conversion, registration never detaches or enables AD.
/// Construct trainable leaves with [`Tensor::parameter`] before inserting them.
/// Register containers before constructing an optimizer; later replacements do
/// not change parameter handles already captured by that optimizer.
#[derive(Debug)]
pub struct ParameterList {
    values: Vec<Tensor>,
    training: bool,
}
impl Default for ParameterList {
    fn default() -> Self {
        Self::new()
    }
}
impl ParameterList {
    pub fn new() -> Self {
        Self {
            values: Vec::new(),
            training: true,
        }
    }
    pub fn from_parameters(values: impl IntoIterator<Item = Tensor>) -> Result<Self> {
        let mut out = Self::new();
        out.extend(values)?;
        Ok(out)
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn get(&self, index: usize) -> Option<&Tensor> {
        self.values.get(index)
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &Tensor> {
        self.values.iter()
    }
    pub fn push(&mut self, value: Tensor) -> Result<&mut Self> {
        validate_parameter(&value)?;
        self.values.push(value);
        Ok(self)
    }
    /// Validate the complete addition before changing registration.
    pub fn extend(&mut self, values: impl IntoIterator<Item = Tensor>) -> Result<&mut Self> {
        let values: Vec<_> = values.into_iter().collect();
        for value in &values {
            validate_parameter(value)?;
        }
        self.values.extend(values);
        Ok(self)
    }
    pub fn set(&mut self, index: usize, value: Tensor) -> Result<Tensor> {
        validate_parameter(&value)?;
        let old = self
            .values
            .get_mut(index)
            .ok_or_else(|| Error::InvalidArgument("parameter index out of range".into()))?;
        Ok(std::mem::replace(old, value))
    }
}
impl Module for ParameterList {
    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        Err(Error::InvalidArgument(
            "ParameterList has no implicit forward".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.values.clone()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.values
            .iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v.clone()))
            .collect()
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// Parameter registration in insertion order. Replacing a name retains its
/// position. Bulk updates validate every entry before changing the dictionary.
/// Aliases retain every state name, as in other XiyiML containers; optimizers
/// deduplicate shared Tensor identities. Frozen leaves remain frozen.
#[derive(Debug)]
pub struct ParameterDict {
    values: Vec<(String, Tensor)>,
    training: bool,
}
impl Default for ParameterDict {
    fn default() -> Self {
        Self::new()
    }
}
impl ParameterDict {
    pub fn new() -> Self {
        Self {
            values: Vec::new(),
            training: true,
        }
    }
    pub fn from_parameters<K: Into<String>>(
        values: impl IntoIterator<Item = (K, Tensor)>,
    ) -> Result<Self> {
        let mut out = Self::new();
        out.update(values)?;
        Ok(out)
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.values.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &Tensor)> {
        self.values.iter().map(|(n, v)| (n.as_str(), v))
    }
    pub fn insert(&mut self, name: impl Into<String>, value: Tensor) -> Result<Option<Tensor>> {
        let name = name.into();
        validate_name(&name)?;
        validate_parameter(&value)?;
        Ok(self.insert_validated(name, value))
    }
    fn insert_validated(&mut self, name: String, value: Tensor) -> Option<Tensor> {
        if let Some((_, old)) = self.values.iter_mut().find(|(n, _)| n == &name) {
            Some(std::mem::replace(old, value))
        } else {
            self.values.push((name, value));
            None
        }
    }
    pub fn update<K: Into<String>>(
        &mut self,
        values: impl IntoIterator<Item = (K, Tensor)>,
    ) -> Result<&mut Self> {
        let values: Vec<_> = values.into_iter().map(|(n, v)| (n.into(), v)).collect();
        for (name, value) in &values {
            validate_name(name)?;
            validate_parameter(value)?;
        }
        for (name, value) in values {
            self.insert_validated(name, value);
        }
        Ok(self)
    }
    pub fn remove(&mut self, name: &str) -> Option<Tensor> {
        self.values
            .iter()
            .position(|(n, _)| n == name)
            .map(|i| self.values.remove(i).1)
    }
    pub fn clear(&mut self) {
        self.values.clear();
    }
}
impl Module for ParameterDict {
    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        Err(Error::InvalidArgument(
            "ParameterDict has no implicit forward".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.values.iter().map(|(_, v)| v.clone()).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.values.clone()
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
