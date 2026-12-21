use super::*;
use crate::dynamics::{Pass, Scan};
use std::cell::RefCell;
use xiyiml::snn::{HhCable, HhGatedTree, HhReadout, HhTopology, SpikingCell, TrainableHh};

#[derive(Clone, Debug)]
pub(super) struct Layer {
    cell: GpuStatefulNeuron,
    pub gains: Option<GpuTensor>,
    voltage: bool,
    // A layer can be reused in several graph branches. Identify each invocation
    // by the actual output buffer, even if an unused branch has no backward.
    passes: Passes<Pass>,
}

impl Layer {
    pub(super) fn import(gpu: &Gpu, any: &dyn Any) -> Result<Option<(Self, StepMode, bool)>> {
        let (cell, mode, rate, gains, voltage) =
            if let Some(layer) = any.downcast_ref::<SpikingLayer<TrainableHh>>() {
                let hh = layer.cell();
                let mode = layer.step_mode().unwrap_or(StepMode::BatchFirst);
                if mode == StepMode::Single {
                    return Ok(None);
                }
                (
                    GpuStatefulNeuron::from_cpu(gpu, hh.cell())?,
                    mode,
                    layer.is_rate(),
                    Some(gpu.upload(hh.log_gains())?),
                    hh.readout() == HhReadout::Voltage,
                )
            } else if let Some((cell, mode, rate)) = GpuStatefulNeuron::layer(gpu, any)? {
                (cell, mode, rate, None, false)
            } else {
                return Ok(None);
            };
        Ok(Some((
            Self {
                cell,
                gains,
                voltage,
                passes: None,
            },
            mode,
            rate,
        )))
    }

    pub(super) fn capture(&mut self) {
        self.passes = Some(RefCell::default());
    }

    pub(super) fn forward(&self, x: &GpuTensor, mode: StepMode, rate: bool) -> Result<GpuTensor> {
        let seq = x.spike_layout(mode, true)?;
        if self.cell.channels() == 3 && seq.shape().len() < 3 {
            return Err(invalid(
                "conductance input needs time, batch and channel axes",
            ));
        }
        let scan = Scan {
            gains: self.gains.as_ref(),
            voltage: self.voltage,
            rate,
            ..Scan::default()
        };
        let layout = |v: &GpuTensor| {
            if rate {
                Ok(v.clone())
            } else {
                v.spike_layout(mode, false)
            }
        };
        if let Some(passes) = &self.passes {
            let pass = self.cell.training(&seq, None, scan)?;
            let output = layout(&pass.output)?;
            passes.borrow_mut().push((output.buffer.clone(), pass));
            Ok(output)
        } else {
            layout(&self.cell.layer_forward(&seq, scan)?)
        }
    }

    pub(super) fn backward(
        &mut self,
        output: &GpuTensor,
        grad: &GpuTensor,
        mode: StepMode,
        rate: bool,
    ) -> Result<(GpuTensor, Option<GpuTensor>)> {
        let pass = take_pass(&mut self.passes, output)?;
        let seed = if rate {
            grad.clone()
        } else {
            grad.spike_layout(mode, true)?
        };
        let (dx, _, dg) = pass.backward(&seed, None)?;
        Ok((dx.spike_layout(mode, false)?, dg))
    }
}

type Passes<P> = Option<RefCell<Vec<(storage::Storage, P)>>>;

fn take_pass<P>(passes: &mut Passes<P>, output: &GpuTensor) -> Result<P> {
    passes
        .as_mut()
        .and_then(|tape| {
            let entries = tape.get_mut();
            let i = entries.iter().rposition(|(key, _)| *key == output.buffer)?;
            Some(entries.swap_remove(i).1)
        })
        .ok_or_else(|| invalid("missing dynamics layer forward pass"))
}

#[derive(Clone, Debug)]
struct Topology {
    others: Vec<GpuHhCable>,
    logits: GpuTensor,
    inverse_temperature: f32,
}

#[derive(Clone, Debug)]
struct EdgeGates {
    logits: GpuTensor,
    geometry: bool,
}

impl EdgeGates {
    fn apply(&self, cell: &GpuHhCable) -> Result<GpuHhCable> {
        let params = cell.parameters();
        let geometry = params.last().unwrap();
        let n = self.logits.numel();
        let delta = self
            .logits
            .log_sigmoid()?
            .unsqueeze(1)?
            .narrow_vjp(1, 2, 3)?
            .reshape(&[3 * n])?;
        let delta = if geometry.numel() == 3 * n {
            delta
        } else {
            delta.narrow_vjp(0, 0, geometry.numel())?
        };
        cell.with_geometry_gains(geometry.add(&delta)?)
    }

    fn backward(&self, gradients: &mut Vec<GpuTensor>) -> Result<()> {
        let n = self.logits.numel();
        let axial = gradients
            .last()
            .ok_or_else(|| invalid("missing HH geometry gradient"))?
            .narrow(0, 0, 3 * n)?
            .reshape(&[n, 3])?
            .select(1, 2)?;
        if !self.geometry {
            gradients.pop();
        }
        gradients.push(axial.mul(&self.logits.scale(-1.)?.sigmoid()?)?);
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct CableTape {
    passes: Vec<GpuCablePass>,
    probabilities: Option<GpuTensor>,
}

#[derive(Clone, Debug)]
pub(super) struct Cable {
    // A fixed cable, or the first candidate and owner of the shared weights.
    pub cell: GpuHhCable,
    topology: Option<Topology>,
    gates: Option<EdgeGates>,
    passes: Passes<CableTape>,
}

impl Cable {
    pub(super) fn fixed(cell: GpuHhCable) -> Self {
        Self {
            cell,
            topology: None,
            gates: None,
            passes: None,
        }
    }

    pub(super) fn import(gpu: &Gpu, any: &dyn Any) -> Result<Option<(Self, StepMode, bool)>> {
        let mut gates = None;
        let (first, search, mode, rate) =
            if let Some(layer) = any.downcast_ref::<SpikingLayer<HhCable>>() {
                (layer.cell(), None, layer.step_mode(), layer.is_rate())
            } else if let Some(layer) = any.downcast_ref::<SpikingLayer<HhGatedTree>>() {
                let tree = layer.cell();
                gates = Some(EdgeGates {
                    logits: gpu.upload(tree.logits())?,
                    geometry: tree.has_geometry_parameter(),
                });
                (tree.base(), None, layer.step_mode(), layer.is_rate())
            } else if let Some(layer) = any.downcast_ref::<SpikingLayer<HhTopology>>() {
                let topology = layer.cell();
                (
                    &topology.candidates()[0],
                    Some(topology),
                    layer.step_mode(),
                    layer.is_rate(),
                )
            } else {
                return Ok(None);
            };
        let mode = mode.unwrap_or(StepMode::BatchFirst);
        if mode == StepMode::Single {
            return Err(invalid(
                "a GPU HH layer requires a sequence with a time axis",
            ));
        }
        let cell = GpuHhCable::from_cpu(gpu, first)?;
        let topology = if let Some(search) = search {
            let inverse_temperature = search.temperature().recip() as f32;
            if inverse_temperature <= 0.
                || !inverse_temperature.is_finite()
                || search
                    .logits()
                    .data()
                    .iter()
                    .any(|&x| !(x as f32 * inverse_temperature).is_finite())
            {
                return Err(invalid(
                    "HH topology needs finite F32 scaled logits and inverse temperature",
                ));
            }
            let params = first.cell_parameters();
            let mut others = Vec::with_capacity(search.candidates().len() - 1);
            for candidate in &search.candidates()[1..] {
                // HhTopology shares Tensor handles. Equal values alone would
                // allow two independent parameter sets to alias after import.
                if !candidate
                    .cell_parameters()
                    .iter()
                    .map(|(_, x)| x.id())
                    .eq(params.iter().map(|(_, x)| x.id()))
                {
                    return Err(invalid("HH candidate parameters must be shared"));
                }
                let mut device = GpuHhCable::from_cpu(gpu, candidate)?;
                device.share_parameters(&cell);
                others.push(device);
            }
            Some(Topology {
                others,
                logits: gpu.upload(search.logits())?,
                inverse_temperature,
            })
        } else {
            None
        };
        Ok(Some((
            Self {
                cell,
                topology,
                gates,
                passes: None,
            },
            mode,
            rate,
        )))
    }

    pub(super) fn is_topology(&self) -> bool {
        self.topology.is_some() || self.gates.is_some()
    }

    pub(super) fn parameters(&self) -> Vec<&GpuTensor> {
        let mut params = self.cell.parameters();
        if let Some(t) = &self.topology {
            params.push(&t.logits);
        }
        if let Some(g) = &self.gates {
            if !g.geometry {
                params.pop();
            }
            params.push(&g.logits);
        }
        params
    }

    pub(super) fn capture(&mut self) {
        self.passes = Some(RefCell::default());
    }

    pub(super) fn forward(&self, x: &GpuTensor, mode: StepMode, rate: bool) -> Result<GpuTensor> {
        if x.shape().len() < 3 {
            return Err(invalid("HH layer expects batch, time and compartment axes"));
        }
        let seq = x.spike_layout(mode, true)?;
        let probabilities = self
            .topology
            .as_ref()
            .map(|t| t.logits.scale(t.inverse_temperature)?.softmax(0))
            .transpose()?;
        let mut passes = Vec::new();
        let mut scan = |candidate: &GpuHhCable| -> Result<GpuTensor> {
            if self.passes.is_some() {
                let pass = candidate.training(&seq, None)?;
                let output = pass.output().clone();
                passes.push(pass);
                Ok(output)
            } else {
                Ok(candidate.multi_step_with_state(&seq, None)?.0)
            }
        };
        let mut y = match &self.gates {
            Some(g) => scan(&g.apply(&self.cell)?)?,
            None => scan(&self.cell)?,
        };
        if let (Some(t), Some(p)) = (&self.topology, &probabilities) {
            y = y.mul(&p.narrow(0, 0, 1)?)?;
            for (i, candidate) in t.others.iter().enumerate() {
                let output = scan(candidate)?;
                y = y.add(&output.mul(&p.narrow(0, i + 1, 1)?)?)?;
            }
        }
        let output = if rate {
            y.mean_dim(0, false)?
        } else {
            y.spike_layout(mode, false)?
        };
        if let Some(tape) = &self.passes {
            tape.borrow_mut().push((
                output.buffer.clone(),
                CableTape {
                    passes,
                    probabilities,
                },
            ));
        }
        Ok(output)
    }

    pub(super) fn backward(
        &mut self,
        y: &GpuTensor,
        grad: &GpuTensor,
        mode: StepMode,
        rate: bool,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let CableTape {
            passes,
            probabilities,
        } = take_pass(&mut self.passes, y)?;
        debug_assert_eq!(self.topology.is_some(), probabilities.is_some());
        let seed = if rate {
            let shape = passes[0].output().shape();
            let mut repeats = vec![1; shape.len()];
            repeats[0] = shape[0];
            grad.scale(1. / shape[0] as f32)?
                .unsqueeze(0)?
                .repeat(&repeats)?
        } else {
            grad.spike_layout(mode, true)?
        };
        let scores = probabilities
            .as_ref()
            .map(|p| p.gpu.allocate(p.shape()))
            .transpose()?;
        let mut total: Option<(GpuTensor, Vec<GpuTensor>)> = None;
        // No shared weight may be updated before every candidate VJP has run.
        for (i, pass) in passes.iter().enumerate() {
            let cotangent = if let (Some(p), Some(scores)) = (&probabilities, &scores) {
                // Subtract a common reference before the dot product. Softmax
                // annihilates this offset, which can dwarf small tree effects.
                if i != 0 {
                    let dot = pass.output().sub(passes[0].output())?.mul(&seed)?.sum()?;
                    p.gpu.record(|enc| {
                        enc.copy_buffer_to_buffer(&dot.buffer, 0, &scores.buffer, 4 * i as u64, 4);
                        Ok(())
                    })?;
                }
                seed.mul(&p.narrow(0, i, 1)?)?
            } else {
                seed.clone()
            };
            let vjp = pass.backward(&cotangent, None)?;
            let gradients = std::iter::once(vjp.grad_channels)
                .chain(vjp.grad_synapse_log_gains)
                .chain(vjp.grad_geometry_log_gains);
            if let Some((dx, params)) = &mut total {
                *dx = dx.add(&vjp.grad_input)?;
                for (dst, g) in params.iter_mut().zip(gradients) {
                    *dst = dst.add(&g)?;
                }
            } else {
                total = Some((vjp.grad_input, gradients.collect()));
            }
        }
        let (dx, mut gradients) = total.ok_or_else(|| invalid("missing HH training pass"))?;
        if let (Some(t), Some(p), Some(scores)) = (&self.topology, probabilities, scores) {
            gradients.push(p.softmax_vjp(0, &scores)?.scale(t.inverse_temperature)?);
        }
        if let Some(gates) = &self.gates {
            gates.backward(&mut gradients)?;
        }
        Ok((dx, gradients))
    }
}
