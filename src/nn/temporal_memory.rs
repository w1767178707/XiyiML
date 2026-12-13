use crate::{Error, Result};
use std::{any::Any, cell::RefCell, rc::Rc};

/// A typed, in-memory stream value. Cloning retains the original autograd graph.
#[derive(Clone)]
pub struct MemoryValue {
    name: String,
    owner: &'static str,
    data: Rc<dyn Any>,
}
impl std::fmt::Debug for MemoryValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryValue")
            .field("name", &self.name)
            .field("owner", &self.owner)
            .finish_non_exhaustive()
    }
}
impl MemoryValue {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.data.downcast_ref()
    }
}

type Setter<'a> = Box<dyn Fn(&dyn Any) + 'a>;

/// One registered stream value and its type-checked assignment. A setter replaces
/// the value directly and must not call back into the model.
pub struct MemorySlot<'a> {
    value: MemoryValue,
    write: Setter<'a>,
}
impl std::fmt::Debug for MemorySlot<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemorySlot")
            .field("value", &self.value)
            .finish_non_exhaustive()
    }
}
impl<'a> MemorySlot<'a> {
    pub fn new<T: Clone + 'static>(name: &str, value: T, write: impl Fn(T) + 'a) -> Self {
        Self {
            value: MemoryValue {
                name: name.to_owned(),
                owner: "",
                data: Rc::new(value),
            },
            write: Box::new(move |v| {
                write(
                    v.downcast_ref::<T>()
                        .expect("validated memory type")
                        .clone(),
                )
            }),
        }
    }
    pub fn from_cell<T: Clone + 'static>(name: &str, cell: &'a RefCell<T>) -> Self {
        Self::new(name, cell.borrow().clone(), |v| {
            cell.replace(v);
        })
    }
    pub fn qualify(&mut self, prefix: &str, owner: &'static str) -> Result<()> {
        let local = &self.value.name;
        if local.is_empty() || local.contains('.') {
            return Err(Error::InvalidArgument(
                "memory names must be nonempty path segments".into(),
            ));
        }
        if !prefix.is_empty() {
            self.value.name = format!("{prefix}.{local}");
        }
        self.value.owner = owner;
        Ok(())
    }
    pub fn value(&self) -> &MemoryValue {
        &self.value
    }
    pub fn validate(&self, value: &MemoryValue) -> Result<()> {
        if self.value.name != value.name
            || self.value.owner != value.owner
            || self.value.data.as_ref().type_id() != value.data.as_ref().type_id()
        {
            return Err(Error::InvalidArgument(format!(
                "incompatible memory at {}",
                self.value.name
            )));
        }
        Ok(())
    }
    pub fn load(&self, value: &MemoryValue) -> Result<()> {
        self.validate(value)?;
        (self.write)(value.data.as_ref());
        Ok(())
    }
    pub fn restore(&self) {
        (self.write)(self.value.data.as_ref());
    }
}

/// Stream history is separate from registered weights and persistent buffers.
pub trait TemporalMemory {
    fn reset_memory(&self);
    fn detach_memory(&self) -> Result<()> {
        Ok(())
    }
    fn memory_type_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    fn memory_slots(&self) -> Result<Vec<MemorySlot<'_>>> {
        Err(Error::InvalidArgument(format!(
            "{} does not expose its stream state",
            self.memory_type_name()
        )))
    }
}
