use crate::{
    Error, Result, Tensor,
    nn::{MemorySlot, TemporalMemory},
};
use std::cell::RefCell;

#[derive(Debug)]
struct Field {
    name: String,
    initial: Option<Tensor>,
    current: RefCell<Option<Tensor>>,
}

/// Ordered tensor memories for custom modules. Expose the bank from
/// `Module::temporal_memory` and replace values after each successful step.
#[derive(Debug, Default)]
pub struct MemoryModule {
    fields: Vec<Field>,
}

impl MemoryModule {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn register_memory(
        &mut self,
        name: impl Into<String>,
        initial: Option<Tensor>,
    ) -> Result<()> {
        let name = name.into();
        if name.is_empty() || name.contains('.') || self.fields.iter().any(|f| f.name == name) {
            return Err(Error::InvalidArgument(
                "invalid or duplicate memory name".into(),
            ));
        }
        let initial = initial.map(|v| v.detach().copy());
        let current = RefCell::new(initial.as_ref().map(Tensor::copy));
        self.fields.push(Field {
            name,
            initial,
            current,
        });
        Ok(())
    }
    fn field(&self, name: &str) -> Result<&Field> {
        self.fields
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown memory {name}")))
    }
    pub fn get(&self, name: &str) -> Result<Option<Tensor>> {
        Ok(self.field(name)?.current.borrow().clone())
    }
    pub fn set(&self, name: &str, value: Option<Tensor>) -> Result<()> {
        self.field(name)?.current.replace(value);
        Ok(())
    }
    pub fn set_reset_value(&mut self, name: &str, initial: Option<Tensor>) -> Result<()> {
        let field = self
            .fields
            .iter_mut()
            .find(|f| f.name == name)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown memory {name}")))?;
        field.initial = initial.map(|v| v.detach().copy());
        Ok(())
    }
    pub fn named_memories(&self) -> impl Iterator<Item = (&str, Option<Tensor>)> + '_ {
        self.fields
            .iter()
            .map(|f| (f.name.as_str(), f.current.borrow().clone()))
    }
    pub fn reset(&self) {
        self.reset_memory()
    }
    pub fn detach(&self) {
        for f in &self.fields {
            if let Some(t) = f.current.borrow_mut().as_mut() {
                *t = t.detach();
            }
        }
    }
}
impl TemporalMemory for MemoryModule {
    fn reset_memory(&self) {
        for field in &self.fields {
            field
                .current
                .replace(field.initial.as_ref().map(Tensor::copy));
        }
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach();
        Ok(())
    }
    fn memory_slots(&self) -> Result<Vec<MemorySlot<'_>>> {
        Ok(self
            .fields
            .iter()
            .map(|f| MemorySlot::from_cell(&f.name, &f.current))
            .collect())
    }
}
