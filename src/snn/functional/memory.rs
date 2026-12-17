use crate::{Error, Result, Tensor, nn::Module, random::RngState};
use std::collections::HashSet;

pub use crate::nn::{MemorySlot, MemoryValue, TemporalMemory};

fn visit_modules<'a>(
    model: &'a dyn Module,
    named: bool,
    mut f: impl FnMut(&str, &'a dyn TemporalMemory),
) {
    let mut stack = vec![(String::new(), model)];
    let mut seen = HashSet::new();
    let mut streams = HashSet::new();
    while let Some((prefix, module)) = stack.pop() {
        if !seen.insert((
            std::ptr::from_ref(module).cast::<()>(),
            module.module_type_name(),
        )) {
            continue;
        }
        if let Some(cell) = module.temporal_memory()
            && streams.insert((
                std::ptr::from_ref(cell).cast::<()>(),
                cell.memory_type_name(),
            ))
        {
            f(&prefix, cell);
        }
        for (name, child) in module.named_children().into_iter().rev() {
            let path = if !named {
                String::new()
            } else if prefix.is_empty() {
                name
            } else {
                format!("{prefix}.{name}")
            };
            stack.push((path, child));
        }
    }
}

pub fn collect_reset_modules(model: &dyn Module) -> Vec<&dyn TemporalMemory> {
    let mut cells = Vec::new();
    visit_modules(model, false, |_, cell| cells.push(cell));
    cells
}

fn slots(model: &dyn Module) -> Result<Vec<MemorySlot<'_>>> {
    let mut out = Vec::new();
    let mut paths = HashSet::new();
    let mut result = Ok(());
    visit_modules(model, true, |prefix, cell| {
        if result.is_err() {
            return;
        }
        result = (|| {
            for mut slot in cell.memory_slots()? {
                slot.qualify(prefix, cell.memory_type_name())?;
                if !paths.insert(slot.value().name().to_owned()) {
                    return Err(Error::InvalidArgument(format!(
                        "duplicate memory path {}",
                        slot.value().name()
                    )));
                }
                out.push(slot);
            }
            Ok(())
        })()
    });
    result?;
    Ok(out)
}

/// An ordered, graph-preserving stream snapshot, including registered random generators.
#[derive(Clone, Debug)]
pub struct Memories {
    values: Vec<MemoryValue>,
    rng: Vec<(String, RngState)>,
}
impl Memories {
    pub fn get<T: 'static>(&self, path: &str) -> Option<&T> {
        self.values.iter().find(|v| v.name() == path)?.get()
    }
    pub fn values(&self) -> &[MemoryValue] {
        &self.values
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

pub fn named_memories(model: &dyn Module) -> Result<Vec<(String, MemoryValue)>> {
    Ok(memories(model)?
        .into_iter()
        .map(|v| (v.name().to_owned(), v))
        .collect())
}
pub fn memories(model: &dyn Module) -> Result<Vec<MemoryValue>> {
    Ok(slots(model)?
        .iter()
        .map(|slot| slot.value().clone())
        .collect())
}
pub fn extract_memories(model: &dyn Module) -> Result<Memories> {
    Ok(Memories {
        values: memories(model)?,
        rng: model.rng_states(),
    })
}

struct Restore<'a> {
    model: &'a dyn Module,
    slots: Vec<MemorySlot<'a>>,
    rng: Vec<(String, RngState)>,
    active: bool,
}
impl Drop for Restore<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.restore(Ok(()));
        }
    }
}
impl<'a> Restore<'a> {
    fn install(model: &'a dyn Module, state: &Memories) -> Result<Self> {
        let slots = slots(model)?;
        if slots.len() != state.len() {
            return Err(Error::InvalidArgument(format!(
                "expected {} memory entries, got {}",
                slots.len(),
                state.len()
            )));
        }
        for (slot, value) in slots.iter().zip(&state.values) {
            slot.validate(value)?;
        }
        model.validate_rng_states(&state.rng)?;
        let mut guard = Self {
            model,
            slots,
            rng: model.rng_states(),
            active: true,
        };
        if let Err(error) = guard.load(state) {
            return guard.restore(Err(error));
        }
        Ok(guard)
    }
    fn load(&self, state: &Memories) -> Result<()> {
        if !state.rng.is_empty() {
            self.model.load_rng_states(&state.rng)?;
        }
        for (slot, value) in self.slots.iter().zip(&state.values) {
            slot.load(value)?;
        }
        Ok(())
    }
    fn restore<R>(&mut self, result: Result<R>) -> Result<R> {
        self.active = false;
        let rng = if self.rng.is_empty() {
            Ok(())
        } else {
            self.model.load_rng_states(&self.rng)
        };
        // Loading RNG state may clear a cached temporal mask.
        for slot in &self.slots {
            slot.restore();
        }
        match (result, rng) {
            (result, Ok(())) => result,
            (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(restore)) => Err(Error::InvalidArgument(format!(
                "{error}. Failed to restore RNG state: {restore}"
            ))),
        }
    }
}

/// Check all paths and state types before changing the first layer.
pub fn load_memories(model: &dyn Module, state: &Memories) -> Result<()> {
    let mut guard = Restore::install(model, state)?;
    guard.active = false;
    Ok(())
}

/// Run a callback with private stream state and restore the live stream, including
/// on early return or unwinding. Model parameters and normalization buffers remain shared.
pub fn with_memories<R>(
    model: &dyn Module,
    state: &Memories,
    f: impl FnOnce() -> Result<R>,
) -> Result<(R, Memories)> {
    let mut guard = Restore::install(model, state)?;
    let result = f().and_then(|out| Ok((out, extract_memories(model)?)));
    guard.restore(result)
}

pub fn to_functional_forward(
    model: &dyn Module,
) -> impl Fn(&Tensor, &Memories) -> Result<(Tensor, Memories)> + '_ {
    move |input, prior| with_memories(model, prior, || model.forward(input))
}

pub trait MemorySource<Kind: ?Sized> {
    fn visit_memories<R>(&self, f: impl FnOnce(&[&dyn TemporalMemory]) -> R) -> R;
}
impl<M: Module> MemorySource<dyn Module> for M {
    fn visit_memories<R>(&self, f: impl FnOnce(&[&dyn TemporalMemory]) -> R) -> R {
        f(&collect_reset_modules(self))
    }
}
impl MemorySource<dyn Module> for dyn Module + '_ {
    fn visit_memories<R>(&self, f: impl FnOnce(&[&dyn TemporalMemory]) -> R) -> R {
        f(&collect_reset_modules(self))
    }
}
impl<'a, T: AsRef<[&'a dyn TemporalMemory]> + ?Sized> MemorySource<&'a dyn TemporalMemory> for T {
    fn visit_memories<R>(&self, f: impl FnOnce(&[&dyn TemporalMemory]) -> R) -> R {
        f(self.as_ref())
    }
}

pub fn reset_collected_modules(cells: &[&dyn TemporalMemory]) {
    for cell in cells {
        cell.reset_memory();
    }
}

pub fn reset_net<K: ?Sized>(model: &(impl MemorySource<K> + ?Sized)) {
    model.visit_memories(reset_collected_modules);
}
pub fn detach_net<K: ?Sized>(model: &(impl MemorySource<K> + ?Sized)) -> Result<()> {
    model.visit_memories(|cells| {
        for cell in cells {
            cell.detach_memory()?;
        }
        Ok(())
    })
}
