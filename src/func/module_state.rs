use super::{Versions, invalid};
use crate::{
    Result, Tensor,
    nn::Module,
    random::{Rng, RngState},
};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

type State = BTreeMap<String, Tensor>;

/// Path-scoped tensors for a functional forward. Only private buffers
/// explicitly obtained through `buffer_for_update` may be modified.
#[derive(Debug)]
pub struct FunctionalState<'a> {
    values: &'a State,
    private_buffers: Option<&'a State>,
    streams: Option<&'a BTreeMap<String, RefCell<Rng>>>,
    prefix: String,
}

impl<'a> FunctionalState<'a> {
    /// Look up a registered tensor relative to the current module.
    pub fn get(&self, name: &str) -> Result<&'a Tensor> {
        let key = format!("{}{name}", self.prefix);
        self.values
            .get(&key)
            .ok_or_else(|| invalid(&format!("unregistered functional tensor {key}")))
    }

    /// Obtain a private, writable buffer during a call with explicit buffer
    /// outputs. A buffer updated in place must be a non-differentiable leaf.
    /// Snapshot any values needed by the backward graph before updating them.
    pub fn buffer_for_update(&self, name: &str) -> Result<&'a Tensor> {
        let buffers = self.private_buffers.ok_or_else(|| {
            invalid("this layer updates buffers; use functional_call_with_buffers")
        })?;
        let key = format!("{}{name}", self.prefix);
        let value = buffers
            .get(&key)
            .ok_or_else(|| invalid(&format!("unregistered buffer {key}")))?;
        if value.requires_grad() || !value.is_leaf() {
            return Err(invalid(
                "a mutable functional buffer must be a non-differentiable leaf",
            ));
        }
        Ok(value)
    }

    /// Enter the namespace of a registered child, sharing the same state table.
    pub fn child(&self, name: &str) -> Self {
        Self {
            values: self.values,
            private_buffers: self.private_buffers,
            streams: self.streams,
            prefix: format!("{}{name}.", self.prefix),
        }
    }

    /// Run with a named private stream registered by this module's `rng_states`.
    /// A call that returns an error discards all private state. Re-entering an
    /// active stream returns an error; different streams can be used independently.
    pub fn with_rng<T>(&self, name: &str, f: impl FnOnce(&mut Rng) -> Result<T>) -> Result<T> {
        let streams = self
            .streams
            .ok_or_else(|| invalid("stochastic training requires functional_call_with_rng"))?;
        let key = format!("{}{name}", self.prefix);
        let mut rng = streams
            .get(&key)
            .ok_or_else(|| invalid(&format!("unregistered functional RNG {key}")))?
            .try_borrow_mut()
            .map_err(|_| invalid(&format!("functional RNG {key} already in use")))?;
        let mut next = rng.clone();
        let result = f(&mut next)?;
        *rng = next;
        Ok(result)
    }
}

struct Entry {
    value: Tensor,
    buffer: bool,
    canonical: String,
}

/// Pick the lexicographically first name for each tied group, independent of
/// registration order. Reject ambiguous parameter/buffer registrations.
fn schema(module: &dyn Module) -> Result<BTreeMap<String, Entry>> {
    module.validate_initialized()?;
    let mut entries = BTreeMap::new();
    for (tensors, buffer) in [
        (module.named_parameters(), false),
        (module.named_buffers(), true),
    ] {
        for (name, value) in tensors {
            if name.split('.').any(str::is_empty) || entries.contains_key(&name) {
                return Err(invalid(&format!(
                    "invalid or duplicate registered name {name}"
                )));
            }
            entries.insert(
                name,
                Entry {
                    value,
                    buffer,
                    canonical: String::new(),
                },
            );
        }
    }
    let mut groups = HashMap::new();
    for (name, entry) in &mut entries {
        let (canonical, buffer) = groups
            .entry(entry.value.id())
            .or_insert((name, entry.buffer));
        if entry.buffer != *buffer {
            return Err(invalid(
                "one functional tensor is registered as both parameter and buffer",
            ));
        }
        entry.canonical = (*canonical).clone();
    }
    Ok(entries)
}

/// Call an opted-in module with explicit tensors. Strict mode requires one
/// replacement per tied group. Partial mode fills missing groups with their
/// original handles, retaining gradients to the original parameters. Unknown
/// names are errors in both modes. Shape and dtype must match registration.
/// Multiple replacements for a tie must reference the same Tensor identity.
/// Nonleaf replacements retain their graphs. Custom hooks must be pure.
pub fn functional_call(
    module: &dyn Module,
    replacements: &BTreeMap<String, Tensor>,
    input: &Tensor,
    strict: bool,
) -> Result<Tensor> {
    call(module, replacements, input, strict, false, None).map(|(out, _)| out)
}

/// Run with independent copies of all registered buffers and return their
/// full updated name map, including ties. Source modules and replacements are
/// untouched. Pass the returned buffers as replacements on the next call.
/// Parameters retain their original graphs. RNG is outside this protocol.
pub fn functional_call_with_buffers(
    module: &dyn Module,
    replacements: &BTreeMap<String, Tensor>,
    input: &Tensor,
    strict: bool,
) -> Result<(Tensor, BTreeMap<String, Tensor>)> {
    call(module, replacements, input, strict, true, None)
}

/// Returned training state is independent of the input checkpoint and live module.
#[derive(Debug)]
pub struct FunctionalCallOutput {
    pub output: Tensor,
    pub buffers: BTreeMap<String, Tensor>,
    pub rng_states: Vec<(String, RngState)>,
}

/// Make one independent stream per registered name from a master seed. Names
/// are visited in lexicographic order. To replay the live module's current
/// sequence exactly, use `module.rng_states()` as the input instead.
pub fn seeded_rng_states(module: &dyn Module, seed: u64) -> Result<Vec<(String, RngState)>> {
    let mut states = module.rng_states();
    states.sort_by(|a, b| a.0.cmp(&b.0));
    let mut master = Rng::new(seed);
    for (_, state) in &mut states {
        *state = Rng::new(master.next_u64()).state_dict();
    }
    module.validate_rng_states(&states)?;
    Ok(states)
}

/// Evaluate with writable buffer copies and independent RNG streams. Pass
/// returned buffers and RNG states into the next step, or reuse the original
/// inputs to reproduce the same draw. Modes are read from the model.
pub fn functional_call_with_rng(
    module: &dyn Module,
    replacements: &BTreeMap<String, Tensor>,
    input: &Tensor,
    strict: bool,
    rng_states: &[(String, RngState)],
) -> Result<FunctionalCallOutput> {
    module.validate_rng_states(rng_states)?;
    let mut streams = BTreeMap::new();
    for (name, state) in rng_states {
        let mut rng = Rng::new(0);
        rng.restore(state)?;
        if streams.insert(name.clone(), RefCell::new(rng)).is_some() {
            return Err(invalid("duplicate functional RNG name"));
        }
    }
    let (output, buffers) = call(module, replacements, input, strict, true, Some(&streams))?;
    let rng_states = rng_states
        .iter()
        .map(|(name, _)| (name.clone(), streams[name].borrow().state_dict()))
        .collect();
    Ok(FunctionalCallOutput {
        output,
        buffers,
        rng_states,
    })
}

fn call(
    module: &dyn Module,
    replacements: &State,
    input: &Tensor,
    strict: bool,
    copy_buffers: bool,
    streams: Option<&BTreeMap<String, RefCell<Rng>>>,
) -> Result<(Tensor, State)> {
    let entries = schema(module)?;
    let mut by_group = HashMap::<&str, &Tensor>::new();
    for (name, replacement) in replacements {
        let entry = entries
            .get(name)
            .ok_or_else(|| invalid(&format!("unknown functional tensor {name}")))?;
        if replacement.shape() != entry.value.shape() || replacement.dtype() != entry.value.dtype()
        {
            return Err(invalid(&format!(
                "shape or dtype mismatch for functional tensor {name}"
            )));
        }
        if by_group
            .insert(&entry.canonical, replacement)
            .is_some_and(|t| t.id() != replacement.id())
        {
            return Err(invalid(&format!(
                "conflicting replacements for tied tensor {name}"
            )));
        }
    }
    let mut values = State::new();
    let mut buffers = State::new();
    for (name, entry) in &entries {
        let value = match by_group.get(entry.canonical.as_str()) {
            Some(&value) => value,
            None if strict => return Err(invalid(&format!("missing functional tensor {name}"))),
            None => &entry.value,
        };
        let value = if copy_buffers && entry.buffer {
            // BTreeMap orders each canonical name before all its aliases.
            let local = buffers
                .get(&entry.canonical)
                .cloned()
                .unwrap_or_else(|| value.copy());
            buffers.insert(name.clone(), local.clone());
            local
        } else {
            value.clone()
        };
        values.insert(name.clone(), value);
    }
    module.validate_state_dict(&values)?;
    let tracked: Vec<_> = std::iter::once(input.clone())
        .chain(replacements.values().cloned())
        .chain(entries.values().map(|entry| entry.value.clone()))
        .collect();
    let versions = Versions::new(&tracked);
    let result = module.forward_with_state(
        input,
        &FunctionalState {
            values: &values,
            private_buffers: copy_buffers.then_some(&buffers),
            streams,
            prefix: String::new(),
        },
    );
    versions.check()?;
    result.map(|out| (out, buffers))
}

/// Independently trainable parameter leaves and buffers with ensemble axis 0.
/// Maps contain one canonical name per tied group. No graph links to source
/// models survive stacking. Selecting a member preserves the graph to the stack.
#[derive(Debug)]
pub struct StackedModuleState {
    size: usize,
    parameters: State,
    buffers: State,
}

impl StackedModuleState {
    pub fn len(&self) -> usize {
        self.size
    }
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
    pub fn parameters(&self) -> &BTreeMap<String, Tensor> {
        &self.parameters
    }
    pub fn buffers(&self) -> &BTreeMap<String, Tensor> {
        &self.buffers
    }
    /// Select differentiable member views suitable for a strict functional call.
    pub fn member(&self, index: usize) -> Result<BTreeMap<String, Tensor>> {
        if index >= self.size {
            return Err(invalid("ensemble member index out of range"));
        }
        self.parameters
            .iter()
            .chain(&self.buffers)
            .map(|(name, t)| Ok((name.clone(), t.select(0, index as isize)?)))
            .collect()
    }
}

/// Stack the registered state of identically configured models. Checks root
/// type, per-child modes, names, ties, parameter/buffer kinds, shapes, dtypes
/// and gradient flags. Callers must match other architecture settings (e.g.
/// activation, stride and epsilon). RNG streams and other unregistered state
/// are outside the stack. Functional forward support is checked at call time.
pub fn stack_module_state(models: &[&dyn Module]) -> Result<StackedModuleState> {
    let Some(first) = models.first() else {
        return Err(invalid("stack_module_state needs at least one model"));
    };
    let modes = first.named_mode_states();
    let schemas = models
        .iter()
        .map(|model| {
            if model.module_type_name() != first.module_type_name()
                || model.named_mode_states() != modes
            {
                return Err(invalid("ensemble root types or training modes differ"));
            }
            schema(*model)
        })
        .collect::<Result<Vec<_>>>()?;
    let template = &schemas[0];
    for entries in &schemas[1..] {
        if entries.len() != template.len() {
            return Err(invalid("ensemble state names differ"));
        }
        for (name, a) in template {
            let b = entries
                .get(name)
                .ok_or_else(|| invalid(&format!("missing ensemble tensor {name}")))?;
            if a.canonical != b.canonical
                || a.buffer != b.buffer
                || a.value.shape() != b.value.shape()
                || a.value.dtype() != b.value.dtype()
                || a.value.requires_grad() != b.value.requires_grad()
            {
                return Err(invalid(&format!("incompatible ensemble tensor {name}")));
            }
        }
    }
    let mut stack = StackedModuleState {
        size: models.len(),
        parameters: State::new(),
        buffers: State::new(),
    };
    for (name, entry) in template {
        if name != &entry.canonical {
            continue;
        }
        let members: Vec<_> = schemas.iter().map(|s| s[name].value.detach()).collect();
        let value = Tensor::stack(&members, 0)?;
        value.set_requires_grad(entry.value.requires_grad())?;
        let map = if entry.buffer {
            &mut stack.buffers
        } else {
            &mut stack.parameters
        };
        map.insert(name.clone(), value);
    }
    Ok(stack)
}
