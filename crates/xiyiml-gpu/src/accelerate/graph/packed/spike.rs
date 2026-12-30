//! Cross-call voltage boundaries for compact graphs. The regular packed
//! executor handles all non-spiking nodes, including saved stochastic draws.
use super::*;

/// Independent IF/LIF stream for a compact FP16 graph. State is per call
/// site, including when the same trainable neuron occurs more than once.
#[derive(Debug)]
pub struct SpikeStream16<'a> {
    net: &'a Accelerated16,
    slots: Vec<usize>,
    voltages: Vec<V>,
    widened: Vec<usize>,
}

/// Compact multi-call tape. It borrows the model so the optimizer cannot
/// replace the weights between recording and differentiation.
#[derive(Debug)]
pub struct SpikeTape16<'a> {
    stream: SpikeStream16<'a>,
    chunks: Vec<Chunk>,
}

#[derive(Debug)]
struct Chunk {
    saved: Tape16,
    initial: Vec<V>,
}

/// VJP of the sum of the seeded outputs and optional seeded final voltages.
#[derive(Debug)]
pub struct SpikeTapeGradients16 {
    /// One compact input gradient per chunk, oldest first.
    pub inputs: Vec<Option<V>>,
    /// Unnormalized compact sums in model parameter order.
    pub parameters: Vec<Option<V>>,
    /// Gradients of the first chunk's initial voltages, in call-site order.
    pub initial: Vec<Option<V>>,
    /// Detached final voltages for the next training window.
    pub voltages: Vec<V>,
}

pub(super) struct Scan<'a> {
    pub initial: &'a [V],
    pub next: Vec<V>,
    pub widened: Vec<usize>,
}

pub(super) struct Sweep<'a> {
    slots: &'a [usize],
    initial: &'a [V],
    carry: &'a mut [Option<V>],
}

impl Sweep<'_> {
    pub(super) fn boundary(&mut self, slot: usize) -> Result<(Option<&V>, &mut Option<V>)> {
        let i = self
            .slots
            .binary_search(&slot)
            .map_err(|_| invalid("missing FP16 spike state slot"))?;
        Ok((self.initial.get(i), &mut self.carry[i]))
    }
}

impl Accelerated16 {
    /// Start a compact inference session. Rates and reductions are local to
    /// each call. Only the membrane state crosses calls.
    pub fn spike_stream(&self) -> Result<SpikeStream16<'_>> {
        if self.inputs.len() != 1 || self.outputs.len() != 1 || self.state_count != 0 {
            return Err(invalid(
                "FP16 spike streaming requires one input and one output",
            ));
        }
        let slots: Vec<_> = self
            .steps
            .iter()
            .enumerate()
            .filter_map(|(i, step)| matches!(step.action, Action::Spikes(_)).then_some(i + 1))
            .collect();
        if slots.is_empty() {
            return Err(invalid(
                "the compact graph has no native FP16 spiking layers",
            ));
        }
        Ok(SpikeStream16 {
            net: self,
            slots,
            voltages: Vec::new(),
            widened: Vec::new(),
        })
    }

    /// Record native FP16 spike states over multiple calls. Release the tape
    /// before applying the resulting gradients to this model.
    pub fn spike_tape(&self) -> Result<SpikeTape16<'_>> {
        Ok(SpikeTape16 {
            stream: self.spike_stream()?,
            chunks: Vec::new(),
        })
    }
}

impl SpikeStream16<'_> {
    /// Graph value slots in the order used by voltage and initial gradients.
    pub fn state_slots(&self) -> &[usize] {
        &self.slots
    }

    pub fn voltages(&self) -> &[V] {
        &self.voltages
    }

    /// Graph slots whose operators materialized F32 graph operands on the
    /// GPU during the latest successful call. Compact kernels can still use
    /// F32 local arithmetic or reduction scratch even when this is empty.
    pub fn widened_slots(&self) -> &[usize] {
        &self.widened
    }

    pub fn reset(&mut self) {
        self.voltages.clear();
        self.widened.clear();
    }

    /// Supply one compact frame per call site. The frame shape of each layer
    /// is checked when the next input establishes that layer's dimensions.
    pub fn set_voltages(&mut self, values: &[V]) -> Result<()> {
        if values.len() != self.slots.len() {
            return Err(invalid("expected one FP16 voltage per spiking call site"));
        }
        for v in values {
            v.check(&self.net.gpu, DType::F16)?;
        }
        self.voltages = values.to_vec();
        Ok(())
    }

    pub fn forward(&mut self, x: &V) -> Result<V> {
        self.record(x, false).map(|(y, _)| y)
    }

    fn record(&mut self, x: &V, retain: bool) -> Result<(V, Chunk)> {
        let net = self.net;
        let mut scan = Scan {
            initial: &self.voltages,
            next: Vec::with_capacity(self.slots.len()),
            widened: Vec::new(),
        };
        let saved = net.gpu.segment(|| {
            net.evaluate(
                &[x],
                &net.running,
                &net.streams.device,
                None,
                retain,
                Some(&mut scan),
            )
        })?;
        let output = saved.values[net.outputs[0]].clone();
        let Scan { next, widened, .. } = scan;
        self.widened = widened;
        let initial = std::mem::replace(&mut self.voltages, next);
        Ok((output, Chunk { saved, initial }))
    }
}

impl SpikeTape16<'_> {
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
    pub fn state_slots(&self) -> &[usize] {
        self.stream.state_slots()
    }
    pub fn voltages(&self) -> &[V] {
        self.stream.voltages()
    }
    /// See [SpikeStream16::widened_slots]. This describes the last call.
    pub fn widened_slots(&self) -> &[usize] {
        self.stream.widened_slots()
    }
    /// Truncate BPTT while preserving the voltage for the next call.
    pub fn detach(&mut self) {
        self.chunks.clear();
    }
    pub fn reset(&mut self) {
        self.detach();
        self.stream.reset();
    }
    pub fn set_voltages(&mut self, values: &[V]) -> Result<()> {
        if !self.is_empty() {
            return Err(invalid(
                "detach or backpropagate before replacing FP16 voltages",
            ));
        }
        self.stream.set_voltages(values)
    }

    /// Retain the actual intermediates, pre-reset charges and pooling winners.
    /// This has the same normalization and RNG effects as a regular forward.
    pub fn forward(&mut self, x: &V) -> Result<V> {
        let (output, chunk) = self.stream.record(x, true)?;
        self.chunks.push(chunk);
        Ok(output)
    }

    /// Supply one compact seed per call in chronological order. An empty
    /// terminal slice omits terminal losses. Success consumes the history
    /// but preserves the detached voltages for another window.
    pub fn backward(
        &mut self,
        seeds: &[&V],
        terminal: &[Option<V>],
    ) -> Result<SpikeTapeGradients16> {
        if self.is_empty() || self.len() != seeds.len() {
            return Err(invalid("expected one FP16 output seed per recorded call"));
        }
        let net = self.stream.net;
        let slots = self.state_slots();
        if !terminal.is_empty() && terminal.len() != slots.len() {
            return Err(invalid("terminal seeds must match FP16 spiking call sites"));
        }
        // A native reverse scan overwrites the compact charge history with
        // dx. Reject bad seeds before recording any such writes.
        for (seed, chunk) in seeds.iter().zip(&self.chunks) {
            seed.check(&net.gpu, DType::F16)?;
            if seed.shape() != chunk.saved.values[net.outputs[0]].shape() {
                return Err(invalid("FP16 output seed shape mismatch"));
            }
        }
        for (seed, voltage) in terminal.iter().zip(self.voltages()) {
            if let Some(seed) = seed {
                seed.check(&net.gpu, DType::F16)?;
                if seed.shape() != voltage.shape() {
                    return Err(invalid("FP16 voltage seed shape mismatch"));
                }
            }
        }
        let mut initial = if terminal.is_empty() {
            vec![None; slots.len()]
        } else {
            terminal.to_vec()
        };
        let mut inputs = Vec::with_capacity(self.len());
        let mut parameters = vec![None; net.weights.len()];
        net.gpu.segment(|| {
            for (chunk, seed) in self.chunks.iter().zip(seeds).rev() {
                let sweep = Sweep {
                    slots,
                    initial: &chunk.initial,
                    carry: &mut initial,
                };
                let mut grads =
                    net.backward(&chunk.saved, std::slice::from_ref(seed), true, Some(sweep))?;
                inputs.push(grads.inputs.remove(0));
                for (slot, grad) in parameters.iter_mut().zip(grads.parameters) {
                    if let Some(v) = grad {
                        accumulate(slot, v)?;
                    }
                }
            }
            Ok(())
        })?;
        inputs.reverse();
        self.detach();
        Ok(SpikeTapeGradients16 {
            inputs,
            parameters,
            initial,
            voltages: self.voltages().to_vec(),
        })
    }
}
