//! Monitoring is explicit so ordinary inference can keep its replay cache.
use super::*;
use std::collections::{BTreeMap, VecDeque};

/// An executed graph slot. Snapshots live on the device, with independent
/// storage. An output adjoint is populated by VJP only for connected values.
#[derive(Debug, Clone)]
pub struct GpuRecord {
    /// One-based execution slot after graph lowering and fusion.
    pub slot: usize,
    /// Zero-based shared kernel index, or None for a functional operation.
    pub layer: Option<usize>,
    /// Primary operand. Other inputs of a branch are separate graph slots.
    pub input: GpuTensor,
    pub output: GpuTensor,
    pub grad_output: Option<GpuTensor>,
}

pub(super) fn snapshot(x: &GpuTensor) -> Result<GpuTensor> {
    let mut copy = x.gpu.allocate(x.shape())?;
    copy.tokens = x.tokens;
    x.gpu.record(|encoder| {
        copy.copy_from(encoder, &x.buffer);
        Ok(())
    })?;
    Ok(copy)
}

/// Bounded, device-resident observation session. Values are never downloaded
/// implicitly. The underlying model remains available for ordinary calls.
#[derive(Debug)]
pub struct GpuMonitor<'m, 'a> {
    model: &'m Accelerated<'a>,
    slots: Vec<usize>,
    capacity: usize,
    enabled: bool,
    records: VecDeque<GpuRecord>,
}

impl<'a> Accelerated<'a> {
    /// Attach to F32 device-only execution slots. Select all with an empty
    /// list. Capacity counts records across calls, including shared layers.
    pub fn monitor(&self, capacity: usize, slots: &[usize]) -> Result<GpuMonitor<'_, 'a>> {
        if capacity == 0 {
            return Err(invalid("GPU monitor capacity must be positive"));
        }
        let mut wanted: HashSet<_> = slots.iter().copied().collect();
        if wanted.len() != slots.len() {
            return Err(invalid("duplicate GPU monitor slot"));
        }
        let selected = self.with_routing(|route, _, _| {
            let mut selected = Vec::new();
            for (i, step) in route.steps.iter().enumerate() {
                if !matches!(step.op, Op::Input(_) | Op::Alias)
                    && (slots.is_empty() || wanted.remove(&(i + 1)))
                {
                    selected.push(i + 1);
                }
            }
            if !wanted.is_empty() {
                return Err(invalid("invalid or fused GPU monitor slot"));
            }
            Ok(selected)
        })?;
        Ok(GpuMonitor {
            model: self,
            slots: selected,
            capacity,
            enabled: true,
            records: VecDeque::new(),
        })
    }
}

impl GpuMonitor<'_, '_> {
    pub fn slots(&self) -> &[usize] {
        &self.slots
    }
    pub fn records(&self) -> &VecDeque<GpuRecord> {
        &self.records
    }
    pub fn clear(&mut self) {
        self.records.clear()
    }
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on
    }
    pub fn forward(&mut self, x: &GpuTensor) -> Result<GpuTensor> {
        self.model
            .with_routing(|route, _, _| route.require_single())?;
        Ok(self.forward_multi(&[x])?.remove(0))
    }
    pub fn forward_multi(&mut self, inputs: &[&GpuTensor]) -> Result<Vec<GpuTensor>> {
        if !self.enabled {
            return self.model.forward_multi(inputs);
        }
        Ok(self.execute(inputs, None)?.outputs)
    }
    /// Observe the same execution being differentiated. No replay of stochastic
    /// layers is needed and downstream branches contribute to a single adjoint.
    pub fn vjp(&mut self, inputs: &[&GpuTensor], seeds: &[&GpuTensor]) -> Result<GraphGradients> {
        if !self.enabled {
            return self.model.vjp(inputs, seeds);
        }
        self.execute(inputs, Some(seeds))
    }
    fn execute(
        &mut self,
        inputs: &[&GpuTensor],
        seeds: Option<&[&GpuTensor]>,
    ) -> Result<GraphGradients> {
        let gpu = &self.model.gpu;
        for x in inputs {
            gpu.check(x)?;
        }
        let selected = &self.slots[self.slots.len().saturating_sub(self.capacity)..];
        let mut pending = BTreeMap::new();
        let result = self.model.with_routing(|route, layers, params| {
            let mut captured = Vec::new();
            if seeds.is_some() {
                training::first_trainable(layers, params)?;
                captured = layers.to_vec();
                training::capture_layers(&mut captured);
            }
            gpu.segment(|| {
                let tape =
                    route.evaluate(if seeds.is_some() { &captured } else { layers }, inputs)?;
                for &slot in selected {
                    let step = &route.steps[slot - 1];
                    pending.insert(
                        slot,
                        GpuRecord {
                            slot,
                            layer: if let Op::Layer(i) = step.op {
                                Some(i)
                            } else {
                                None
                            },
                            input: snapshot(&tape[step.a])?,
                            output: snapshot(&tape[slot])?,
                            grad_output: None,
                        },
                    );
                }
                if let Some(seeds) = seeds {
                    let seeds: Vec<_> = seeds.iter().copied().cloned().collect();
                    route.backward_observed(
                        &mut captured,
                        params,
                        &tape,
                        &seeds,
                        None,
                        (true, |slot, dy: &GpuTensor| {
                            if let Some(record) = pending.get_mut(&slot) {
                                record.grad_output = Some(snapshot(dy)?);
                            }
                            Ok(())
                        }),
                    )
                } else {
                    Ok(GraphGradients {
                        outputs: route.outputs.iter().map(|&i| tape[i].clone()).collect(),
                        ..Default::default()
                    })
                }
            })
        })?;
        for record in pending.into_values() {
            if self.records.len() == self.capacity {
                self.records.pop_front();
            }
            self.records.push_back(record);
        }
        Ok(result)
    }
}
