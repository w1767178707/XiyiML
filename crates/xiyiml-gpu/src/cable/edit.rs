//! Train and edit a single HH forest without synchronizing resident parameters.
use super::*;
use crate::accelerate::HhPlan;
use mlp::AdamState;
use xiyiml::{
    DType,
    nn::{Module, StepMode},
    optim::AdamConfig,
    snn::{HhCableEditor, HhCableMap, SpikingCell, SpikingLayer},
};

type Layer = SpikingLayer<HhCable>;

#[derive(Debug)]
enum Resident {
    Single(GpuHhCable, AdamState, HhPlan),
    Double(GpuHhCable64, GpuCableAdam64),
}

/// Editable Adam/AdamW/AMSGrad session for one HH sequence or rate layer.
///
/// The session owns the latest device weights. Edits update the CPU layout
/// immediately. Call [Self::sync_to_cpu] before dropping it to keep the learned
/// weights on the CPU. No implicit transfers happen on drop.
#[derive(Debug)]
pub struct GpuHhTrainer<'a> {
    layer: &'a mut Layer,
    resident: Resident,
    flags: Vec<bool>,
}

impl Gpu {
    /// Select F32 or F64 from the channel dtype and upload the layer once.
    /// Use [GpuHhTrainer::edit_topology] between optimization steps.
    pub fn editable_hh<'a>(
        &self,
        layer: &'a mut Layer,
        config: AdamConfig,
    ) -> Result<GpuHhTrainer<'a>> {
        if layer.step_mode() == Some(StepMode::Single) {
            return Err(invalid("editable HH training needs a time axis"));
        }
        let flags = active(layer.cell())?;
        let resident = if layer.cell().channels().dtype() == DType::F64 {
            let cell = GpuHhCable64::from_cpu_f64(self, layer.cell())?;
            let adam = cell.adam(config)?;
            Resident::Double(cell, adam)
        } else {
            let cell = GpuHhCable::from_cpu(self, layer.cell())?;
            let adam = cell.editable_adam(config, &flags)?;
            Resident::Single(cell, adam, HhPlan::default())
        };
        Ok(GpuHhTrainer {
            layer,
            resident,
            flags,
        })
    }
}

fn active(cell: &HhCable) -> Result<Vec<bool>> {
    let flags: Vec<_> = cell
        .cell_parameters()
        .iter()
        .map(|(_, t)| t.requires_grad())
        .collect();
    if !flags.contains(&true) {
        return Err(invalid(
            "editable HH training requires a trainable parameter",
        ));
    }
    Ok(flags)
}

impl GpuHhCable {
    fn editable_adam(&self, config: AdamConfig, flags: &[bool]) -> Result<AdamState> {
        let slots = self
            .parameters()
            .into_iter()
            .zip(flags)
            .map(|(p, flag)| flag.then_some(p));
        AdamState::new(&self.gpu, config, [slots], false)
    }
}

impl<T: CableTensor> GpuHhCable<T> {
    fn rewire(&mut self, next: &HhCable) -> Result<()> {
        let mut old = self.parameters().into_iter();
        let replacement = Self::build_with(&self.gpu, next, |_| {
            old.next()
                .cloned()
                .ok_or_else(|| invalid("missing HH parameter"))
        })?;
        *self = replacement;
        Ok(())
    }

    fn edited(&self, next: &HhCable, map: &HhCableMap) -> Result<Self> {
        let old = self.parameters();
        let mut indices = map.parameter_indices().into_iter().enumerate();
        let gpu = &self.gpu;
        let bytes = if T::DOUBLE { 8 } else { 4 };
        gpu.record(|enc| {
            Self::build_with(gpu, next, |host| {
                let (slot, (origin, coords)) = indices
                    .next()
                    .ok_or_else(|| invalid("missing HH edit map"))?;
                let source = origin.map(|i| old[i]);
                if let Some(src) = source
                    && src.shape() == host.shape()
                    && coords.iter().copied().eq((0..src.numel()).map(Some))
                {
                    return Ok(src.clone());
                }
                let out = T::allocate(gpu, &host.shape())?;
                if let Some(src) = source {
                    crate::accelerate::copy_hh_moments(
                        enc,
                        src.buffer(),
                        out.buffer(),
                        &coords,
                        1,
                        bytes,
                    )?;
                }
                // All new gains start at zero (WebGPU's allocation default). New
                // channels share one row of defaults, including reversal potentials.
                if slot == 0
                    && let Some(index) = map.compartments().iter().position(Option::is_none)
                {
                    let row = T::upload(gpu, &host.select(0, index as isize)?)?;
                    let length = row.buffer().size();
                    for (j, node) in map.compartments().iter().enumerate() {
                        if node.is_none() {
                            enc.copy_buffer_to_buffer(
                                row.buffer(),
                                0,
                                out.buffer(),
                                j as u64 * length,
                                length,
                            );
                        }
                    }
                }
                Ok(out)
            })
        })
    }
}

impl GpuHhTrainer<'_> {
    pub fn steps(&self) -> u64 {
        match &self.resident {
            Resident::Single(_, a, _) => a.steps,
            Resident::Double(_, a) => a.steps(),
        }
    }

    pub fn config(&self) -> &AdamConfig {
        match &self.resident {
            Resident::Single(_, a, _) => a.config(),
            Resident::Double(_, a) => a.config(),
        }
    }

    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        match &mut self.resident {
            Resident::Single(_, a, _) => a.set_learning_rate(lr),
            Resident::Double(_, a) => a.set_learning_rate(lr),
        }
    }

    pub fn is_gpu_f64(&self) -> bool {
        matches!(self.resident, Resident::Double(..))
    }

    pub fn compartments(&self) -> usize {
        self.layer.cell().morphology().len()
    }

    pub fn state_width(&self) -> usize {
        self.layer.cell().state_width()
    }

    fn validate(&self) -> Result<()> {
        if !self
            .layer
            .parameters()
            .iter()
            .map(Tensor::requires_grad)
            .eq(self.flags.iter().copied())
        {
            return Err(invalid("HH trainable flags changed during the session"));
        }
        Ok(())
    }

    pub fn sync_to_cpu(&self) -> Result<()> {
        self.validate()?;
        match &self.resident {
            Resident::Single(c, _, plan) => {
                plan.run(&c.gpu, self.layer, c, |model| model.sync_to_cpu())
            }
            Resident::Double(c, _) => GpuHhLayer64::resident(self.layer, c.clone())?.sync_to_cpu(),
        }
    }

    pub fn predict(&self, x: &Tensor) -> Result<Tensor> {
        match &self.resident {
            Resident::Single(c, _, plan) => {
                plan.run(&c.gpu, self.layer, c, |model| model.predict(x))
            }
            Resident::Double(c, _) => GpuHhLayer64::resident(self.layer, c.clone())?.predict(x),
        }
    }

    /// Run a time-major window with explicit state, as in HhCable::multi_step_with_state.
    /// Returns the full sequence even for a rate layer. Both outputs are detached.
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        match &self.resident {
            Resident::Single(c, ..) => {
                let gpu = &c.gpu;
                let (y, state) = c.multi_step_with_state(
                    &gpu.upload(x)?,
                    initial.map(|t| gpu.upload(t)).transpose()?.as_ref(),
                )?;
                let mut pair = gpu.download(&[&y, &state])?.into_iter();
                Ok((pair.next().unwrap(), pair.next().unwrap()))
            }
            Resident::Double(c, _) => {
                let gpu = &c.gpu;
                let (y, state) = c.multi_step_with_state(
                    &gpu.upload_cable_f64(x)?,
                    initial
                        .map(|t| gpu.upload_cable_f64(t))
                        .transpose()?
                        .as_ref(),
                )?;
                Ok((y.to_cpu()?, state.to_cpu()?))
            }
        }
    }

    /// One Adam-family update. Input and target follow the configured layer layout.
    pub fn train_mse_batch(&mut self, x: &Tensor, target: &Tensor) -> Result<f64> {
        Ok(self.train_mse_steps(x, target, 1)?[0])
    }

    /// Repeat on one uploaded batch, returning pre-update losses in order.
    /// F32 reads all losses in one transfer. F64 checks each candidate
    /// before committing it and retains earlier successful steps on failure.
    pub fn train_mse_steps(
        &mut self,
        x: &Tensor,
        target: &Tensor,
        steps: usize,
    ) -> Result<Vec<f64>> {
        if steps == 0 || steps > u32::MAX as usize {
            return Err(invalid("expected a positive u32 step count"));
        }
        self.validate()?;
        match &mut self.resident {
            Resident::Single(c, a, plan) => {
                let gpu = &c.gpu;
                let x = gpu.upload(x)?;
                let y = gpu.upload(target)?;
                plan.run(gpu, self.layer, c, |model| {
                    let losses = gpu.compute_host(|| {
                        if steps == 1 {
                            a.step_model(model, &x, Target::Mse(&y))
                        } else {
                            a.repeat_model(model, &x, Target::Mse(&y), steps)
                        }
                    })?;
                    Ok(losses.data())
                })
            }
            Resident::Double(c, a) => {
                let mut layer = GpuHhLayer64::resident(self.layer, c.clone())?;
                let x = c.gpu.upload_cable_f64(x)?;
                let y = c.gpu.upload_cable_f64(target)?;
                let losses = (0..steps)
                    .map(|_| layer.train_mse(&x, &y, 0., Some(a)))
                    .collect();
                *c = layer.cell;
                losses
            }
        }
    }

    /// Step using the output derivative of an external objective.
    pub fn step_gradients(&mut self, x: &Tensor, dy: &Tensor) -> Result<()> {
        self.validate()?;
        match &mut self.resident {
            Resident::Single(c, a, plan) => {
                let gpu = &c.gpu;
                plan.run(gpu, self.layer, c, |model| {
                    a.step_model_gradients(model, &[&gpu.upload(x)?], &[&gpu.upload(dy)?])
                })
            }
            Resident::Double(c, a) => {
                let mut layer = GpuHhLayer64::resident(self.layer, c.clone())?;
                layer.step_gradients(x, dy, 0., Some(a))?;
                *c = layer.cell;
                Ok(())
            }
        }
    }

    /// Change morphology and synapses atomically. Surviving parameters and
    /// optimizer moments are moved on-device. The global step is unchanged.
    pub fn edit_topology(
        &mut self,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<HhCableMap> {
        self.edit_and_remap(edit, |_| Ok(())).map(|(map, ())| map)
    }

    /// Resize an MSE batch in the configured sequence or rate layout.
    /// New compartments receive zero current and zero target. Use
    /// [Self::edit_topology] to supply different targets for new nodes.
    pub fn edit_batch(
        &mut self,
        x: &Tensor,
        target: &Tensor,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<(HhCableMap, Tensor, Tensor)> {
        let mode = self.layer.step_mode().unwrap_or(StepMode::BatchFirst);
        let rate = self.layer.is_rate();
        let mut expected = x.shape();
        if expected.len() < 3 {
            return Err(invalid("expected HH batch, time and compartment axes"));
        }
        if rate {
            expected.remove(match mode {
                StepMode::TimeLast => expected.len() - 1,
                StepMode::BatchFirst => 1,
                _ => 0,
            });
        }
        if target.shape() != expected {
            return Err(invalid("HH batch target does not match layer layout"));
        }
        let (map, (x, target)) = self.edit_and_remap(edit, |map| {
            let resize = |t: &Tensor| {
                if mode == StepMode::TimeLast {
                    map.remap_input(&t.transpose_dim(-1, -2)?)?
                        .transpose_dim(-1, -2)
                } else {
                    map.remap_input(t)
                }
            };
            let target = if rate {
                map.remap_input(target)?
            } else {
                resize(target)?
            };
            Ok((resize(x)?, target))
        })?;
        Ok((map, x, target))
    }

    /// Also migrate a time-major window and optional state for
    /// [Self::multi_step_with_state]. Shape errors cancel the edit.
    pub fn edit_window(
        &mut self,
        x: &Tensor,
        state: Option<&Tensor>,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
    ) -> Result<(HhCableMap, Tensor, Option<Tensor>)> {
        let shape = x.shape();
        if shape.len() < 2
            || state.is_some_and(|t| {
                let mut expected = shape[1..].to_vec();
                *expected.last_mut().unwrap() = self.state_width();
                t.shape() != expected
            })
        {
            return Err(invalid("HH window and state batch axes do not match"));
        }
        let (map, (x, state)) = self.edit_and_remap(edit, |map| {
            let x = map.remap_input(x)?;
            let state = state.map(|s| map.remap_state(s)).transpose()?;
            Ok((x, state))
        })?;
        Ok((map, x, state))
    }

    fn edit_and_remap<R>(
        &mut self,
        edit: impl FnOnce(&mut HhCableEditor) -> Result<()>,
        remap: impl FnOnce(&HhCableMap) -> Result<R>,
    ) -> Result<(HhCableMap, R)> {
        self.validate()?;
        let (next, map) = self.layer.cell().edited_topology(edit)?;
        self.validate()?;
        let flags = active(&next)?;
        let output = remap(&map)?;
        if map.preserves_layout() {
            match &mut self.resident {
                Resident::Single(c, _, plan) => {
                    c.rewire(&next)?;
                    *plan = HhPlan::default();
                }
                Resident::Double(c, _) => c.rewire(&next)?,
            }
            *self.layer.cell_mut() = next;
            return Ok((map, output));
        }
        let parameters = next
            .cell_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect::<Vec<_>>();
        let transfers = xiyiml::snn::HhModelEdit::from(&map)
            .transfers(&self.layer.parameters(), &parameters)?;
        let resident = match &self.resident {
            Resident::Single(c, prior, _) => c.gpu.segment(|| {
                let old = HhAdamSnapshot::capture(prior, self.layer.parameters(), &self.flags)?;
                let cell = c.edited(&next, &map)?;
                let mut adam = cell.editable_adam(prior.config().clone(), &flags)?;
                old.restore(&c.gpu, &transfers, &mut adam, &flags)?;
                Ok(Resident::Single(cell, adam, HhPlan::default()))
            })?,
            Resident::Double(c, prior) => c.gpu.segment(|| {
                let cell = c.edited(&next, &map)?;
                let mut adam = cell.adam(prior.config().clone())?;
                adam.restore_edit(&c.gpu, &transfers, prior)?;
                Ok(Resident::Double(cell, adam))
            })?,
        };
        *self.layer.cell_mut() = next;
        self.resident = resident;
        self.flags = flags;
        Ok((map, output))
    }
}
