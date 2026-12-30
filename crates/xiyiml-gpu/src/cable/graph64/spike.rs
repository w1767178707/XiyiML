//! Cross-call BPTT through the ordinary F64 graph. Only spike sites carry
//! implicit state. Other nodes use the graph's usual saved draws and VJPs.
use super::*;
use crate::accelerate::{Dual64, Flex64};
use higher::Tangents;
use std::sync::{Mutex, Weak};

// A separately bound grouped optimizer can outlive the borrow of its runner.
// Keep an owned read lease per nonempty tape, never a lock across user code.
#[derive(Debug, Clone, Default)]
pub(crate) struct SpikeReaders(Arc<Mutex<Weak<()>>>);

impl SpikeReaders {
    fn acquire(&self) -> Result<Arc<()>> {
        let mut readers = self
            .0
            .lock()
            .map_err(|_| invalid("F64 spike reader lock poisoned"))?;
        if let Some(existing) = readers.upgrade() {
            return Ok(existing);
        }
        let lease = Arc::new(());
        *readers = Arc::downgrade(&lease);
        Ok(lease)
    }

    pub(crate) fn commit(&self, write: impl FnOnce()) -> Result<()> {
        let readers = self
            .0
            .lock()
            .map_err(|_| invalid("F64 spike reader lock poisoned"))?;
        if readers.strong_count() != 0 {
            return Err(invalid(
                "finish backward or detach all F64 spike tapes before updating weights",
            ));
        }
        write();
        Ok(())
    }
}

/// Directions for a sequence of graph calls. Empty slices denote all zeros.
/// Inputs are in call-major port order, parameters in bound model order and
/// initial states in the order returned by `SpikeGraphTape64::sites`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpikeGraphDirection64<'a> {
    pub inputs: &'a [Option<&'a V>],
    pub parameters: &'a [Option<&'a V>],
    pub initial: &'a [Option<&'a V>],
}

/// Unnormalized VJP or Hessian-vector product. Input gradients use call-major
/// port order. Both boundary lists use the same order as `sites()`.
#[derive(Debug)]
pub struct SpikeGraphGradients64 {
    pub inputs: Vec<V>,
    pub parameters: Vec<Option<V>>,
    pub initial: Vec<V>,
    pub voltages: Vec<V>,
}

struct Chunk<'a> {
    tape: Tape<'a>,
    initial: Vec<V>,
}

/// A Vulkan F64 graph recorder for training across calls. Repeated uses of a
/// shared module have distinct state and accumulate into the same parameters.
/// Only explicit spike sites carry state between calls, not other graph nodes.
pub struct SpikeGraphTape64<'a> {
    model: &'a Model64<'a>,
    sites: Vec<usize>,
    chunks: Vec<Chunk<'a>>,
    lease: Option<Arc<()>>,
    states: Vec<V>,
}
impl std::fmt::Debug for SpikeGraphTape64<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpikeGraphTape64")
            .field("sites", &self.sites)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl Model64<'_> {
    pub(crate) fn spike_graph_tape(&self) -> Result<SpikeGraphTape64<'_>> {
        self.check_flags()?;
        if self.scan.is_some() || !self.state_shapes.is_empty() {
            return Err(invalid(
                "explicit recurrent graphs cannot carry implicit spike state",
            ));
        }
        let mut sites = vec![];
        for (j, step) in self.steps.iter().enumerate() {
            match &self.kernels[step.kernel].op {
                Op::Flex(m) if m.stateful() => sites.push(j),
                Op::Cable(_) => return Err(invalid("HH boundaries require explicit state")),
                _ => {}
            }
        }
        if sites.is_empty() {
            return Err(invalid("a spike tape requires a stateful F64 spike site"));
        }
        Ok(SpikeGraphTape64 {
            model: self,
            sites,
            chunks: vec![],
            lease: None,
            states: vec![],
        })
    }
    pub(crate) fn spike_tape(&self) -> Result<crate::SpikeTape64<'_>> {
        let graph = self.spike_graph_tape()?;
        if !self.can_classify() || graph.sites.len() != 1 {
            return Err(invalid(
                "use spike_graph_tape_f64 for multiple states, inputs or outputs",
            ));
        }
        Ok(crate::SpikeTape64(graph))
    }
}

pub(super) struct Forward<'a> {
    start: &'a [V],
    next: Vec<V>,
    trace: Option<Vec<V>>,
}
impl Forward<'_> {
    pub(super) fn step(&mut self, m: &Flex64, x: &V) -> Result<V> {
        let (y, boundary, trace) =
            m.record(x, self.start.get(self.next.len()), self.trace.is_some())?;
        self.next.push(boundary);
        if let (Some(list), Some(t)) = (&mut self.trace, trace) {
            list.push(t);
        }
        Ok(y)
    }
}
pub(super) struct DualForward<'a> {
    ops: &'a [Dual64],
    start: &'a [Option<V>],
    next: Vec<Option<V>>,
}
impl DualForward<'_> {
    pub(super) fn step(&mut self, x: &V, dx: &V) -> Result<V> {
        let i = self.next.len();
        let (dy, end) = self.ops[i].forward(x, dx, self.start[i].as_ref())?;
        self.next.push(end);
        Ok(dy)
    }
}

struct Linearization {
    ops: Vec<Dual64>,
    chunks: Vec<(Tangents, Vec<Option<V>>)>,
}

impl V {
    // Tensor handles alias the same device storage, including in isolated
    // arithmetic mode when copy_ is explicitly used.
    pub(crate) fn spike_snapshot(&self) -> Result<Self> {
        let mut copy = Self::allocate(self.gpu(), self.shape())?;
        copy.copy_(self)?;
        Ok(copy)
    }
}

fn checked(gpu: &Gpu, v: &V, shape: &[usize]) -> Result<V> {
    v.check(gpu)?;
    if v.tokens.is_some() || v.shape() != shape {
        return Err(invalid("F64 spike graph tensor shape or dtype mismatch"));
    }
    Ok(v.clone())
}
fn count(actual: usize, expected: usize) -> Result<()> {
    if actual != 0 && actual != expected {
        return Err(invalid("wrong F64 spike graph seed or direction count"));
    }
    Ok(())
}
fn or_zero(v: Option<V>, like: &V) -> Result<V> {
    v.map_or_else(|| V::allocate(like.gpu(), like.shape()), Ok)
}

impl SpikeGraphTape64<'_> {
    /// Zero-based graph step indices, in forward order.
    pub fn sites(&self) -> &[usize] {
        &self.sites
    }
    pub fn voltages(&self) -> &[V] {
        &self.states
    }
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
    /// Cut history without dropping the latest state.
    pub fn detach(&mut self) {
        self.chunks.clear();
        self.lease = None;
    }
    pub fn reset(&mut self) {
        self.detach();
        self.states.clear();
    }
    /// Replace all states together before recording. Frame shapes are checked
    /// at the corresponding graph sites when the first input arrives.
    pub fn set_voltages(&mut self, values: &[V]) -> Result<()> {
        if !self.is_empty() || values.len() != self.sites.len() {
            return Err(invalid(
                "detach first and provide one voltage per spike site",
            ));
        }
        for v in values {
            checked(&self.model.gpu, v, v.shape())?;
        }
        self.states = self
            .model
            .gpu
            .segment(|| values.iter().map(V::spike_snapshot).collect())?;
        Ok(())
    }

    pub fn forward(&mut self, x: &V) -> Result<V> {
        if !self.model.can_classify() {
            return Err(invalid("use forward_many for multi-port graphs"));
        }
        Ok(self.forward_many(std::slice::from_ref(x))?.remove(0))
    }
    pub fn forward_traced(&mut self, x: &V) -> Result<(V, Vec<V>)> {
        if !self.model.can_classify() {
            return Err(invalid("use forward_many_traced for multi-port graphs"));
        }
        let (mut out, trace) = self.forward_many_traced(std::slice::from_ref(x))?;
        Ok((out.remove(0), trace))
    }
    /// Input and output buffers can be reused immediately. Training values
    /// and starting boundaries are kept independently on the device.
    pub fn forward_many(&mut self, inputs: &[V]) -> Result<Vec<V>> {
        Ok(self.record(inputs, false)?.0)
    }
    /// Each trajectory has shape [time, ..state], independent of input layout.
    pub fn forward_many_traced(&mut self, inputs: &[V]) -> Result<(Vec<V>, Vec<V>)> {
        self.record(inputs, true)
    }
    fn record(&mut self, inputs: &[V], trace: bool) -> Result<(Vec<V>, Vec<V>)> {
        let m = self.model;
        m.check_flags()?;
        if inputs.iter().any(|x| x.tokens.is_some()) {
            return Err(invalid("F64 spike graph requires floating inputs"));
        }
        let lease = self
            .is_empty()
            .then(|| m.spike_readers.acquire())
            .transpose()?;
        let (tape, initial, next, out, trace) = m.gpu.segment(|| {
            let inputs = inputs
                .iter()
                .map(|v| {
                    v.check(&m.gpu)?;
                    v.spike_snapshot()
                })
                .collect::<Result<Vec<_>>>()?;
            // Previously returned voltage views may outlive this call.
            let initial = self
                .states
                .iter()
                .map(V::spike_snapshot)
                .collect::<Result<Vec<_>>>()?;
            let mut stage = Forward {
                start: &initial,
                next: Vec::with_capacity(self.sites.len()),
                trace: trace.then(Vec::new),
            };
            let tape = m.forward_stream(&inputs, true, true, Some(&mut stage))?;
            // A terminal spike site has no downstream consumer. Its VJP
            // and HVP recompute from the saved input and initial state,
            // using only the output shape. Return this fresh buffer once.
            let out = if let [i] = m.outputs.as_slice()
                && *i + 1 == tape.values.len()
                && self.sites.last() == Some(&(m.steps.len() - 1))
            {
                vec![tape.values[*i].clone()]
            } else {
                m.outputs
                    .iter()
                    .map(|&i| tape.values[i].spike_snapshot())
                    .collect::<Result<Vec<_>>>()?
            };
            let Forward { next, trace, .. } = stage;
            Ok((tape, initial, next, out, trace))
        })?;
        if let Some(lease) = lease {
            self.lease = Some(lease);
        }
        self.states = next;
        self.chunks.push(Chunk { tape, initial });
        Ok((out, trace.unwrap_or_default()))
    }

    /// Seeds in call-major output order. Terminal seeds in site order or empty.
    pub fn backward(
        &mut self,
        seeds: &[&V],
        terminal: &[Option<&V>],
    ) -> Result<SpikeGraphGradients64> {
        self.backward_traced(seeds, &[], terminal)
    }
    /// Optional trajectory seeds in call-major site order, or an empty slice.
    /// Success detaches history while preserving the latest states.
    pub fn backward_traced(
        &mut self,
        seeds: &[&V],
        traces: &[Option<V>],
        terminal: &[Option<&V>],
    ) -> Result<SpikeGraphGradients64> {
        let g = self.reverse(seeds, traces, terminal, None)?;
        self.detach();
        Ok(g)
    }
    /// H v with fixed output, trajectory and terminal coefficients. Retains
    /// the history, including random samples, for repeated products or VJP.
    pub fn hessian_vector_product(
        &self,
        seeds: &[&V],
        traces: &[Option<V>],
        terminal: &[Option<&V>],
        d: &SpikeGraphDirection64<'_>,
    ) -> Result<SpikeGraphGradients64> {
        self.reverse(seeds, traces, terminal, Some(d))
    }

    fn cell(&self, k: usize) -> (&Flex64, &[usize]) {
        let kernel = &self.model.kernels[self.model.steps[self.sites[k]].kernel];
        let Op::Flex(m) = &kernel.op else {
            unreachable!()
        };
        (m, &kernel.slots)
    }

    fn linearize(&self, d: &SpikeGraphDirection64<'_>) -> Result<Linearization> {
        let m = self.model;
        count(d.inputs.len(), self.len() * m.inputs)?;
        count(d.parameters.len(), m.params.len())?;
        count(d.initial.len(), self.sites.len())?;
        let weights = m
            .weights()
            .into_iter()
            .enumerate()
            .map(|(i, w)| {
                let t = d.parameters.get(i).copied().flatten();
                if t.is_some() && !m.active[i] {
                    return Err(invalid("direction for frozen F64 parameter"));
                }
                t.map(|v| checked(&m.gpu, v, w.shape())).transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ops = Vec::with_capacity(self.sites.len());
        let mut start = Vec::with_capacity(self.sites.len());
        for k in 0..self.sites.len() {
            let (cell, slots) = self.cell(k);
            ops.push(cell.dual(&m.gpu, |i| weights[slots[i]].as_ref())?);
            let dir = d.initial.get(k).copied().flatten();
            start.push(match self.chunks[0].initial.get(k) {
                Some(v) => Some(cell.paired(v, dir)?),
                None if dir.is_some() => {
                    return Err(invalid(
                        "set initial voltages before supplying their directions",
                    ));
                }
                None => None,
            });
        }
        let mut chunks = Vec::with_capacity(self.len());
        for (i, chunk) in self.chunks.iter().enumerate() {
            let mut slots = Vec::with_capacity(m.inputs + m.steps.len());
            for (p, x) in chunk.tape.values[..m.inputs].iter().enumerate() {
                let v = d.inputs.get(i * m.inputs + p).copied().flatten();
                slots.push(or_zero(
                    v.map(|t| checked(&m.gpu, t, x.shape())).transpose()?,
                    x,
                )?);
            }
            let mut t = Tangents {
                slots,
                weights: weights.clone(),
                blocks: HashMap::new(),
            };
            let mut stage = DualForward {
                ops: &ops,
                start: &start,
                next: Vec::with_capacity(ops.len()),
            };
            // For a lone cell the last boundary tangent has no consumer.
            // Reverse needs its input direction and start state only.
            if m.steps.len() > 1 || i + 1 < self.len() {
                m.pushforward_stream(&chunk.tape, &mut t, Some(&mut stage))?;
            }
            let next = stage.next;
            chunks.push((t, start));
            start = next;
        }
        Ok(Linearization { ops, chunks })
    }

    fn reverse(
        &self,
        seeds: &[&V],
        traces: &[Option<V>],
        terminal: &[Option<&V>],
        direction: Option<&SpikeGraphDirection64<'_>>,
    ) -> Result<SpikeGraphGradients64> {
        let m = self.model;
        m.check_flags()?;
        let n = self.sites.len();
        let outputs = m.outputs.len();
        if self.is_empty() || seeds.len() != self.len() * outputs {
            return Err(invalid(
                "expected one seed per F64 output per recorded call",
            ));
        }
        count(traces.len(), self.len() * n)?;
        count(terminal.len(), n)?;
        m.gpu.segment(|| {
            let higher = direction.is_some();
            let mut carry = Vec::with_capacity(n);
            for (k, state) in self.states.iter().enumerate() {
                carry.push(
                    terminal
                        .get(k)
                        .copied()
                        .flatten()
                        .map(|v| self.cell(k).0.seed(v, state, false, higher))
                        .transpose()?,
                );
            }
            let dual = direction.map(|d| self.linearize(d)).transpose()?;
            let mut inputs = Vec::with_capacity(self.len() * m.inputs);
            let mut parameters = vec![None; m.params.len()];
            for (i, chunk) in self.chunks.iter().enumerate().rev() {
                let tape = &chunk.tape;
                let out = seeds[i * outputs..(i + 1) * outputs]
                    .iter()
                    .map(|&v| v.clone())
                    .collect::<Vec<_>>();
                if out.iter().any(|v| v.tokens.is_some()) {
                    return Err(invalid("expected floating F64 output seeds"));
                }
                let mut first = m.seeded(tape, &out)?;
                // First-order VJPs need only one adjoint workspace.
                let mut second = Gradients {
                    inputs: vec![None; if higher { tape.values.len() } else { 0 }],
                    weights: vec![None; if higher { m.params.len() } else { 0 }],
                    boundaries: vec![],
                };
                let mut sites = self.sites.iter().enumerate().rev().peekable();
                for (j, step) in m.steps.iter().enumerate().rev() {
                    let index = m.inputs + j;
                    if let Some((k, _)) = sites.next_if(|&(_, &site)| site == j) {
                        let (cell, slots) = self.cell(k);
                        let trace = traces
                            .get(i * n + k)
                            .and_then(Option::as_ref)
                            .map(|v| cell.seed(v, &self.states[k], true, higher))
                            .transpose()?;
                        let (seed, capture) =
                            crate::spikes::state_seed(&m.gpu, trace.as_ref(), carry[k].as_ref())?;
                        // A state-only loss can reach sites with no output adjoint.
                        let x = &tape.values[step.x];
                        let dy = or_zero(first.inputs[index].take(), &tape.values[index])?;
                        let (weights, state) = if let Some(plan) = &dual {
                            let (t, starts) = &plan.chunks[i];
                            let h = or_zero(second.inputs[index].take(), &dy)?;
                            let ([dx, hx], dw, state) = plan.ops[k].reverse(
                                [x, &t.slots[step.x]],
                                [&dy, &h],
                                starts[k].as_ref(),
                                seed.as_ref(),
                                capture,
                            )?;
                            add(&mut first.inputs[step.x], dx)?;
                            add(&mut second.inputs[step.x], hx)?;
                            (dw, state)
                        } else {
                            let (dx, dw, state) =
                                cell.reverse(x, &dy, chunk.initial.get(k), seed.as_ref(), capture)?;
                            add(&mut first.inputs[step.x], dx)?;
                            (dw, state)
                        };
                        carry[k] = state;
                        for (&slot, v) in slots.iter().zip(weights) {
                            if m.active[slot] {
                                add(&mut parameters[slot], v)?;
                            }
                        }
                    } else if let Some(plan) = &dual {
                        m.reverse_step(tape, &plan.chunks[i].0, j, &mut first, &mut second)?;
                    } else if let Some(g) = first.inputs[index].take() {
                        m.pullback(tape, j, g, &mut first, true)?;
                    }
                }
                let mut gradient = if higher { second } else { first };
                for j in (0..m.inputs).rev() {
                    inputs.push(or_zero(gradient.inputs[j].take(), &tape.values[j])?);
                }
                for (p, g) in parameters.iter_mut().zip(gradient.weights) {
                    if let Some(g) = g {
                        add(p, g)?;
                    }
                }
            }
            inputs.reverse();
            let initial = carry
                .into_iter()
                .enumerate()
                .map(|(k, v)| {
                    self.cell(k).0.boundary_gradient(
                        v.ok_or_else(|| invalid("missing initial F64 state gradient"))?,
                        higher,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(SpikeGraphGradients64 {
                inputs,
                parameters,
                initial,
                voltages: self
                    .states
                    .iter()
                    .map(V::spike_snapshot)
                    .collect::<Result<_>>()?,
            })
        })
    }
}
