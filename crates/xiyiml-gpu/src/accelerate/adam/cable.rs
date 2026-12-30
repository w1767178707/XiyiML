//! Transfer Adam state after an edit without downloading the moment tensors.
use super::*;
use xiyiml::snn::{HhCable, HhCableMap, HhModelEdit, HhParameterTransfer};

/// An HH model's optimizer state retained on the same GPU while its
/// source layers are edited. See [AcceleratedAdam::snapshot_hh_adam].
#[derive(Debug)]
pub struct HhAdamSnapshot {
    parameters: Vec<Tensor>,
    moments: Vec<Vec<GpuTensor>>,
    config: AdamConfig,
    steps: u64,
}

// The same contiguous runs apply to every moment row of the F64 layout.
// Newly allocated destination buffers are zeroed by WebGPU.
pub(crate) fn copy_hh_moments(
    enc: &mut CommandEncoder,
    src: &Buffer,
    dst: &Buffer,
    coords: &[Option<usize>],
    rows: usize,
    bytes: u64,
) -> Result<()> {
    let block = (rows as u64)
        .checked_mul(bytes)
        .filter(|&n| n != 0 && matches!(bytes, 4 | 8))
        .ok_or_else(|| invalid("invalid HH Adam row layout"))?;
    let width = src.size() / block;
    if !src.size().is_multiple_of(block)
        || block.checked_mul(coords.len() as u64) != Some(dst.size())
        || coords.iter().flatten().any(|&i| i as u64 >= width)
        || src == dst
    {
        return Err(invalid(
            "HH Adam moment buffer does not match the topology edit",
        ));
    }
    let mut j = 0;
    while j < coords.len() {
        let start = j;
        j += 1;
        let Some(old) = coords[start] else { continue };
        while j < coords.len() && coords[j] == Some(old + (j - start)) {
            j += 1;
        }
        for row in 0..rows as u64 {
            enc.copy_buffer_to_buffer(
                src,
                (row * width + old as u64) * bytes,
                dst,
                (row * coords.len() as u64 + start as u64) * bytes,
                (j - start) as u64 * bytes,
            );
        }
    }
    Ok(())
}

impl AcceleratedAdam<'_, '_> {
    /// Synchronize model weights and keep Adam moments on the GPU for
    /// [Accelerated::resume_hh_adam] or [Accelerated::resume_hh_model].
    pub fn snapshot_hh_adam(self) -> Result<HhAdamSnapshot> {
        self.hh_snapshot(true)
    }

    pub(crate) fn hh_snapshot(self, sync: bool) -> Result<HhAdamSnapshot> {
        self.validate()?;
        let parameters = self.model.hh_model_parameters()?;
        if sync {
            self.model.sync_to_cpu()?;
        }
        HhAdamSnapshot::capture(&self.state, parameters, &self.flags)
    }
}

impl HhAdamSnapshot {
    pub(crate) fn capture(
        state: &AdamState,
        parameters: Vec<Tensor>,
        flags: &[bool],
    ) -> Result<Self> {
        let mut slots = state.moment_slots();
        let mut moments = Vec::with_capacity(flags.len());
        for &active in flags {
            if active {
                let (m, v, max) = slots
                    .next()
                    .ok_or_else(|| invalid("missing HH Adam moments"))?;
                moments.push([m, v].into_iter().chain(max).cloned().collect());
            } else {
                moments.push(Vec::new());
            }
        }
        if parameters.len() != flags.len() || slots.next().is_some() {
            return Err(invalid("HH moment count does not match the model"));
        }
        Ok(HhAdamSnapshot {
            parameters,
            moments,
            config: state.config().clone(),
            steps: state.steps,
        })
    }
}

// Keep reusable execution plans across batches without a self-referential
// borrow of the editable CPU layer. A topology change invalidates both the
// inference and training plans, even when the tensor shapes are unchanged.
#[derive(Debug, Default)]
pub(crate) struct HhPlan(std::cell::RefCell<cache::Cache>);

impl HhPlan {
    pub(crate) fn run<R>(
        &self,
        gpu: &Gpu,
        layer: &SpikingLayer<HhCable>,
        cell: &GpuHhCable,
        run: impl FnOnce(&mut Accelerated<'_>) -> Result<R>,
    ) -> Result<R> {
        let op = Kernel::Cable(
            Box::new(dynamics_layer::Cable::fixed(cell.clone())),
            layer.step_mode().unwrap_or(StepMode::BatchFirst),
            layer.is_rate(),
        );
        let mut model = Accelerated {
            cache: self.0.take(),
            mode_override: None,
            gpu: gpu.clone(),
            source: layer,
            plan: Plan::Chain(vec![op]),
            fallback: Vec::new(),
            params: vec![layer.parameters()],
        };
        let result = run(&mut model);
        self.0.replace(model.cache);
        result
    }
}

impl<'model> Accelerated<'model> {
    fn hh_model_parameters(&self) -> Result<Vec<Tensor>> {
        let ops = match &self.plan {
            Plan::Chain(ops) | Plan::Graph(ops, _) => ops.as_slice(),
            _ => &[],
        };
        if !ops
            .iter()
            .any(|op| matches!(op,Kernel::Cable(c,..) if !c.is_topology()))
        {
            return Err(invalid("expected at least one fixed-tree HH layer"));
        }
        Ok(self.params.iter().flatten().cloned().collect())
    }

    /// Restore an edit to one HH layer, including any untouched surrounding
    /// parameters. New coordinates start with zero moments.
    pub fn resume_hh_adam(
        &mut self,
        map: &HhCableMap,
        snapshot: &HhAdamSnapshot,
    ) -> Result<AcceleratedAdam<'_, 'model>> {
        self.resume_hh_model(&map.into(), snapshot)
    }

    /// Restore a composed edit by leaf identity. Changing the order of the
    /// model's parameters is supported, changing trainable flags is not.
    pub fn resume_hh_model(
        &mut self,
        edit: &HhModelEdit,
        snapshot: &HhAdamSnapshot,
    ) -> Result<AcceleratedAdam<'_, 'model>> {
        if snapshot
            .parameters
            .iter()
            .zip(&snapshot.moments)
            .any(|(t, m)| t.requires_grad() == m.is_empty())
        {
            return Err(invalid("HH trainable flags changed during the edit"));
        }
        for old in snapshot.moments.iter().flatten() {
            self.gpu.check(old)?;
        }
        let transfers = edit.transfers(&snapshot.parameters, &self.hh_model_parameters()?)?;
        let mut adam = self.adam(snapshot.config.clone())?;
        snapshot.restore(&adam.model.gpu, &transfers, &mut adam.state, &adam.flags)?;
        Ok(adam)
    }
}

impl HhAdamSnapshot {
    pub(crate) fn steps(&self) -> u64 {
        self.steps
    }
    pub(crate) fn restore(
        &self,
        gpu: &Gpu,
        transfers: &[HhParameterTransfer],
        state: &mut AdamState,
        flags: &[bool],
    ) -> Result<()> {
        if transfers.len() != flags.len() {
            return Err(invalid("edited HH moment count mismatch"));
        }
        gpu.record(|enc| {
            let mut slots = state.moment_slots();
            for (transfer, active) in transfers.iter().zip(flags) {
                if !active {
                    continue;
                }
                let (m, v, max) = slots
                    .next()
                    .ok_or_else(|| invalid("missing edited HH moments"))?;
                let (i, coords) = match transfer {
                    HhParameterTransfer::Keep(i) => (*i, None),
                    HhParameterTransfer::Resize { source, indices } => (*source, Some(indices)),
                    HhParameterTransfer::New => continue,
                };
                let moments = self
                    .moments
                    .get(i)
                    .ok_or_else(|| invalid("missing original HH moment"))?;
                if moments.len() != 2 + usize::from(max.is_some()) {
                    return Err(invalid("invalid HH moment count"));
                }
                for (src, dst) in moments.iter().zip([m, v].into_iter().chain(max)) {
                    if let Some(indices) = coords {
                        copy_hh_moments(enc, &src.buffer, &dst.buffer, indices, 1, 4)?;
                    } else {
                        if src.shape() != dst.shape() {
                            return Err(invalid("HH parameter shape changed without a map"));
                        }
                        enc.copy_buffer_to_buffer(
                            &src.buffer,
                            0,
                            &dst.buffer,
                            0,
                            src.buffer.size(),
                        );
                    }
                }
            }
            Ok(())
        })?;
        state.steps = self.steps;
        Ok(())
    }
}
