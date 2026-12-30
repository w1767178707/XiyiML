use super::*;
use crate::spikes::Capture;

/// Per-request state for a device model. Standard cells store voltage and
/// portable cells store a tensor shaped [states, ..frame]. Each call site has
/// its own voltage, even if several graph nodes share one trainable neuron.
/// The session does not retain an autograd tape across calls.
#[derive(Debug)]
pub struct SpikeStream<'a, 'm> {
    pub(super) net: &'a Accelerated<'m>,
    pub(super) slots: Vec<usize>,
    voltages: Vec<GpuTensor>,
}

#[derive(Debug)]
pub(super) struct Chunk<'m> {
    pub(super) layers: Vec<Kernel<'m>>,
    pub(super) values: Vec<GpuTensor>,
    pub(super) initial: Vec<GpuTensor>,
}

/// A sequence of forward calls sharing voltages and a single reverse pass.
/// Drop the tape before updating the model with the returned gradients.
#[derive(Debug)]
pub struct SpikeTape<'a, 'm> {
    pub(super) stream: SpikeStream<'a, 'm>,
    pub(super) chunks: Vec<Chunk<'m>>,
}

/// Unnormalized sum of per-call losses and optional terminal-state VJPs.
#[derive(Debug)]
pub struct SpikeTapeGradients {
    /// One gradient per forward call, in chronological order.
    pub inputs: Vec<Option<GpuTensor>>,
    /// Gradients in model parameter order, accumulated over all calls.
    pub parameters: Vec<Option<GpuTensor>>,
    /// Gradient of the first recorded chunk's voltages, in call-site order.
    pub initial: Vec<Option<GpuTensor>>,
    /// Final voltages for the next window of truncated BPTT.
    pub voltages: Vec<GpuTensor>,
}

impl<'m> Accelerated<'m> {
    /// Begin a new independent inference stream. Sequence outputs retain their
    /// layout. Rate layers return the average over the current chunk.
    pub fn spike_stream(&self) -> Result<SpikeStream<'_, 'm>> {
        let slots = self.with_routing(|route, ops, _| {
            route.require_single()?;
            let mut slots = Vec::new();
            for (j, step) in route.steps.iter().enumerate() {
                let Op::Layer(i) = step.op else { continue };
                match &ops[i] {
                    Kernel::Spikes(..) => slots.push(j + 1),
                    Kernel::Registered(r) if let Some(cell) = r.recurrence() => {
                        if cell.states > 0 {
                            slots.push(j + 1);
                        }
                    }
                    Kernel::Registered(r) if r.frame_local() => {}
                    Kernel::Temporal(layer) if !layer.frame_local() => {
                        layer.window()?;
                        slots.push(j+1);
                    }
                    Kernel::Srm(..)
                    | Kernel::Dynamics(..)
                    | Kernel::Cable(..)
                    | Kernel::Recurrent(_)
                    | Kernel::Mamba3(_)
                    | Kernel::Registered(_) => {
                        return Err(invalid(
                            "recurrent layers need explicit states, deterministic custom kernels may opt in with GpuOperator::frame_local",
                        ));
                    }
                    _ => {}
                }
            }
            if slots.is_empty() {
                return Err(invalid(
                    "a spike stream requires a stateful spiking or temporal layer",
                ));
            }
            Ok(slots)
        })?;
        Ok(SpikeStream {
            net: self,
            slots,
            voltages: Vec::new(),
        })
    }

    /// Record a single-input, single-output device graph over multiple calls.
    /// Voltage and portable cell states cross calls. Reductions and normalization are
    /// evaluated per chunk. Use SpikeTape::detach for truncated training.
    pub fn spike_tape(&self) -> Result<SpikeTape<'_, 'm>> {
        let stream = self.spike_stream()?;
        self.with_routing(|_, ops, params| {
            training::first_trainable(ops, params)?;
            Ok(())
        })?;
        Ok(SpikeTape {
            stream,
            chunks: Vec::new(),
        })
    }
}

impl SpikeStream<'_, '_> {
    pub fn reset(&mut self) {
        self.voltages.clear()
    }
    pub fn voltages(&self) -> &[GpuTensor] {
        &self.voltages
    }
    /// Replace initial voltages in graph execution order. Frame shapes are
    /// checked when the next chunk is submitted. An empty slice resets all cells.
    pub fn set_voltages(&mut self, values: &[GpuTensor]) -> Result<()> {
        if !values.is_empty() && values.len() != self.slots.len() {
            return Err(invalid("expected one voltage per spiking call site"));
        }
        for v in values {
            self.net.gpu.check(v)?;
            if v.tokens.is_some() {
                return Err(invalid("voltages must be floating point"));
            }
        }
        self.voltages = values.to_vec();
        Ok(())
    }

    /// Graph slots corresponding to voltages, traces and state gradients.
    pub fn state_slots(&self) -> &[usize] {
        &self.slots
    }

    fn evaluate(
        &self,
        route: &Routing,
        layers: &[Kernel<'_>],
        x: &GpuTensor,
        mut traces: Option<&mut Vec<GpuTensor>>,
    ) -> Result<(Vec<GpuTensor>, Vec<GpuTensor>)> {
        let mut next = Vec::with_capacity(self.slots.len());
        let tape = route.evaluate_layers(layers, &[x], |op, input| {
            let capture = if traces.is_some() {
                Capture::Trace
            } else {
                Capture::Final
            };
            let initial = self.voltages.get(next.len());
            let (y, state) = if let Kernel::Spikes(cell, mode, rate) = op {
                cell.layer_scan(input, initial, *mode, *rate, capture)?
            } else if let Kernel::Temporal(layer) = op
                && !layer.frame_local()
            {
                let pass = layer.stream(input, initial, None, None, capture)?;
                (pass.value, pass.state)
            } else if let Kernel::Registered(r) = op
                && let Some(cell) = r.recurrence()
                && cell.states > 0
            {
                let scan = cell.run(input, &r.params, None, initial, None, capture)?;
                (
                    scan.value,
                    scan.state.ok_or_else(|| invalid("missing FlexSn state"))?,
                )
            } else {
                return op.run(input);
            };
            if let Some(history) = &mut traces {
                let last = state.shape()[0] - 1;
                let end = if last == 0 {
                    monitor::snapshot(&state)?
                } else {
                    state.narrow(0, last, 1)?
                };
                next.push(end.reshape(&state.shape()[1..])?);
                history.push(state);
            } else {
                next.push(state);
            }
            Ok(y)
        })?;
        Ok((tape, next))
    }

    /// Publish the new state only after the complete graph has been evaluated.
    pub fn forward(&mut self, x: &GpuTensor) -> Result<GpuTensor> {
        let net = self.net;
        net.gpu.check(x)?;
        net.gpu
            .segment(|| net.with_routing(|route, layers, _| self.forward_layers(route, layers, x)))
    }

    /// Return the prediction and post-step state histories in state_slots order.
    /// Histories are time-major with one leading step in Single mode.
    pub fn forward_traced(&mut self, x: &GpuTensor) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let net = self.net;
        net.gpu.check(x)?;
        let mut traces = Vec::with_capacity(self.slots.len());
        let (y, next) = net.gpu.segment(|| {
            net.with_routing(|route, layers, _| {
                let (mut tape, next) = self.evaluate(route, layers, x, Some(&mut traces))?;
                Ok((tape.swap_remove(route.outputs[0]), next))
            })
        })?;
        self.voltages = next;
        Ok((y, traces))
    }

    pub(super) fn forward_layers(
        &mut self,
        route: &Routing,
        layers: &[Kernel<'_>],
        x: &GpuTensor,
    ) -> Result<GpuTensor> {
        let (mut tape, next) = self.evaluate(route, layers, x, None)?;
        self.voltages = next;
        Ok(tape.swap_remove(route.outputs[0]))
    }
}

impl SpikeTape<'_, '_> {
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
    pub fn voltages(&self) -> &[GpuTensor] {
        self.stream.voltages()
    }
    pub(super) fn validate_seeds(
        &self,
        seeds: &[&GpuTensor],
        traces: &[&[Option<GpuTensor>]],
        terminal: &[Option<GpuTensor>],
    ) -> Result<()> {
        if self.is_empty() || self.len() != seeds.len() {
            return Err(invalid("spike tape requires one seed per recorded forward"));
        }
        let count = self.stream.slots.len();
        if !traces.is_empty()
            && (traces.len() != self.len()
                || traces.iter().any(|t| !t.is_empty() && t.len() != count))
        {
            return Err(invalid(
                "trajectory gradients must match calls and spiking call sites",
            ));
        }
        if !terminal.is_empty() && terminal.len() != count {
            return Err(invalid("terminal gradients must match spiking call sites"));
        }
        Ok(())
    }
    pub(super) fn last_values(&self) -> &[GpuTensor] {
        self.chunks.last().map_or(&[], |c| c.values.as_slice())
    }
    /// Clear history without changing the state used by the next forward.
    pub fn detach(&mut self) {
        self.chunks.clear()
    }
    /// Discard both history and voltage.
    pub fn reset(&mut self) {
        self.detach();
        self.stream.reset()
    }
    pub fn set_voltages(&mut self, values: &[GpuTensor]) -> Result<()> {
        if !self.is_empty() {
            return Err(invalid(
                "detach or backpropagate before replacing spike tape voltages",
            ));
        }
        self.stream.set_voltages(values)
    }

    /// Record the actual graph intermediates and any stochastic-layer draws.
    /// Caller-owned input and returned prediction can be reused after the call.
    pub fn forward(&mut self, x: &GpuTensor) -> Result<GpuTensor> {
        self.record(x, monitor::snapshot, false, None)
    }

    pub fn state_slots(&self) -> &[usize] {
        self.stream.state_slots()
    }

    /// Record a call and return time-major states. Standard neurons produce
    /// [T, ..frame], portable cells produce [T, states, ..frame].
    pub fn forward_traced(&mut self, x: &GpuTensor) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let mut traces = Vec::with_capacity(self.state_slots().len());
        let output = self.record(x, monitor::snapshot, false, Some(&mut traces))?;
        Ok((output, traces))
    }
    pub(super) fn forward_private(&mut self, x: &GpuTensor) -> Result<GpuTensor> {
        self.record(x, |v| Ok(v.clone()), true, None)
    }
    fn record(
        &mut self,
        x: &GpuTensor,
        copy: impl Fn(&GpuTensor) -> Result<GpuTensor>,
        recompute: bool,
        traces: Option<&mut Vec<GpuTensor>>,
    ) -> Result<GpuTensor> {
        let net = self.stream.net;
        net.gpu.check(x)?;
        let (output, values, layers, next) = net.gpu.segment(|| {
            net.with_routing(|route, ops, _| {
                let mut layers = ops.to_vec();
                training::capture_layers(&mut layers);
                // A checkpoint replay must use each frame's batch statistics
                // without advancing the shared running history a second time.
                if recompute {
                    for layer in &mut layers {
                        if let Kernel::BatchNorm(bn) = layer
                            && bn.framewise
                            && bn.mode == 1
                        {
                            bn.mode = 0;
                        }
                    }
                }
                let input = copy(x)?;
                let (values, next) = self.stream.evaluate(route, &layers, &input, traces)?;
                let y = copy(&values[route.outputs[0]])?;
                Ok((y, values, layers, next))
            })
        })?;
        let initial = std::mem::replace(&mut self.stream.voltages, next);
        self.chunks.push(Chunk {
            layers,
            values,
            initial,
        });
        Ok(output)
    }

    /// Backpropagate through all retained calls. Supply one output seed per
    /// call, oldest first. An empty terminal slice means no loss on final
    /// voltages. Otherwise include one optional seed per spiking call site.
    /// Success consumes the history but retains the detached final states.
    pub fn backward(
        &mut self,
        seeds: &[&GpuTensor],
        terminal: &[Option<GpuTensor>],
    ) -> Result<SpikeTapeGradients> {
        self.backward_traced(seeds, &[], terminal)
    }

    /// Backpropagate through predictions, per-step states and final states.
    /// Trace seeds follow chronological call order, then state_slots order.
    /// An empty slice skips all traces or all traces in a particular call.
    /// A terminal loss adds to the final frame of the last trace.
    pub fn backward_traced(
        &mut self,
        seeds: &[&GpuTensor],
        traces: &[&[Option<GpuTensor>]],
        terminal: &[Option<GpuTensor>],
    ) -> Result<SpikeTapeGradients> {
        self.validate_seeds(seeds, traces, terminal)?;
        let count = self.stream.slots.len();
        let net = self.stream.net;
        let mut initial = if terminal.is_empty() {
            vec![None; count]
        } else {
            terminal.to_vec()
        };
        let mut inputs = Vec::with_capacity(self.len());
        let parameters = net.with_routing(|route, _, params| {
            let mut parameters = vec![None; params.iter().map(Vec::len).sum()];
            net.gpu.segment(|| {
                for (i, (chunk, &seed)) in self.chunks.iter().zip(seeds).enumerate().rev() {
                    // Some random layers consume a captured draw during their VJP.
                    // Clone the handles so a rejected seed leaves the tape reusable.
                    let mut layers = chunk.layers.clone();
                    let reverse = Sweep {
                        slots: &self.stream.slots,
                        initial: &chunk.initial,
                        carry: &mut initial,
                        traces: traces.get(i).copied().unwrap_or_default(),
                    };
                    let mut gradients = route.backward_observed(
                        &mut layers,
                        params,
                        &chunk.values,
                        std::slice::from_ref(seed),
                        None,
                        (true, reverse),
                    )?;
                    inputs.push(gradients.inputs.remove(0));
                    accumulate(&mut parameters, gradients.parameters)?;
                }
                Ok(parameters)
            })
        })?;
        inputs.reverse();
        self.detach();
        Ok(SpikeTapeGradients {
            inputs,
            parameters,
            initial,
            voltages: self.voltages().to_vec(),
        })
    }
}

pub(super) fn accumulate(
    sum: &mut [Option<GpuTensor>],
    chunk: Vec<Option<GpuTensor>>,
) -> Result<()> {
    if sum.len() != chunk.len() {
        return Err(invalid("inconsistent spike tape parameter layout"));
    }
    for (slot, value) in sum.iter_mut().zip(chunk) {
        if let Some(g) = value {
            *slot = Some(if let Some(previous) = slot {
                previous.add(&g)?
            } else {
                g
            });
        }
    }
    Ok(())
}

// Statically dispatched so ordinary graph training does not look up stream
// state. The existing monitor callback also uses the same reverse traversal.
pub(super) trait BackwardObserver {
    fn stateful(&self, _: usize) -> bool {
        false
    }
    fn visit(
        &mut self,
        slot: usize,
        output: &GpuTensor,
        seed: &mut Option<GpuTensor>,
    ) -> Result<Option<Boundary<'_>>>;
}
impl<F: FnMut(usize, &GpuTensor) -> Result<()>> BackwardObserver for F {
    fn visit(
        &mut self,
        slot: usize,
        _: &GpuTensor,
        seed: &mut Option<GpuTensor>,
    ) -> Result<Option<Boundary<'_>>> {
        if let Some(dy) = seed {
            self(slot, dy)?;
        }
        Ok(None)
    }
}

struct Sweep<'a> {
    slots: &'a [usize],
    initial: &'a [GpuTensor],
    carry: &'a mut [Option<GpuTensor>],
    traces: &'a [Option<GpuTensor>],
}
impl BackwardObserver for Sweep<'_> {
    fn stateful(&self, slot: usize) -> bool {
        self.slots.binary_search(&slot).is_ok()
    }
    fn visit(
        &mut self,
        slot: usize,
        output: &GpuTensor,
        seed: &mut Option<GpuTensor>,
    ) -> Result<Option<Boundary<'_>>> {
        let Ok(index) = self.slots.binary_search(&slot) else {
            return Ok(None);
        };
        let carry = &mut self.carry[index];
        // A detached or unused spike output may still have a terminal loss.
        let trace = self.traces.get(index).and_then(Option::as_ref);
        if seed.is_none() && (carry.is_some() || trace.is_some()) {
            *seed = Some(output.gpu.allocate(output.shape())?);
        }
        Ok(Some(Boundary {
            initial: self.initial.get(index),
            trace,
            carry,
        }))
    }
}

pub(super) struct Boundary<'a> {
    initial: Option<&'a GpuTensor>,
    carry: &'a mut Option<GpuTensor>,
    trace: Option<&'a GpuTensor>,
}
impl Boundary<'_> {
    pub(super) fn reverse(
        self,
        op: &Kernel<'_>,
        x: &GpuTensor,
        dy: &GpuTensor,
        params: &[Tensor],
        update: &mut training::LayerStep<'_>,
    ) -> Result<GpuTensor> {
        let (combined, capture) =
            crate::spikes::state_seed(&x.gpu, self.trace, self.carry.as_ref())?;
        let terminal = combined.as_ref();
        if let Kernel::Registered(r) = op
            && let Some(cell) = r.recurrence()
        {
            let scan = cell.run(x, &r.params, Some(dy), self.initial, terminal, capture)?;
            for (i, (w, g)) in r.params.iter().zip(&scan.gradients).enumerate() {
                if params[i].requires_grad() {
                    update.apply(i, w, g)?;
                }
            }
            *self.carry = scan.state;
            return Ok(scan.value);
        }
        if let Kernel::Temporal(layer) = op {
            let pass = layer.stream(x, self.initial, Some(dy), terminal, capture)?;
            for (i, (w, g)) in layer.parameters().iter().zip(&pass.weights).enumerate() {
                if params[i].requires_grad() {
                    update.apply(i, w, g)?;
                }
            }
            *self.carry = Some(pass.state);
            return Ok(pass.value);
        }
        let Kernel::Spikes(cell, mode, rate) = op else {
            return Err(invalid("inconsistent spike call site"));
        };
        let (dx, dv, dw) =
            cell.streaming_vjp(x, self.initial, dy, (terminal, capture), *mode, *rate)?;
        if params.first().is_some_and(Tensor::requires_grad)
            && let (Some(w), Some(dw)) = (cell.w(), dw)
        {
            update.apply(0, w, &dw)?;
        }
        *self.carry = Some(dv);
        Ok(dx)
    }
}
