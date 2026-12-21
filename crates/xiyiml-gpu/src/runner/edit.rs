//! Keep device-resident HH Adam state across tensor size changes.
use super::*;
use xiyiml::snn::{HhCableMap, HhModelEdit};

/// In-process snapshot of a model containing one or more HH layers.
/// This retains the device moments and the identity of its original leaves.
#[derive(Debug)]
pub struct ModelHhAdamSnapshot(Snapshot);

#[derive(Debug)]
enum Snapshot {
    Single(Box<HhAdamSnapshot>),
    Double(Vec<Tensor>, Vec<bool>, Box<GpuCableAdam64>),
}

impl ModelAdam<'_, '_> {
    /// Sync weights and retain the moments on the device. Drop the runner,
    /// edit the source, bind the new model and call [ModelRunner::resume_hh_model].
    /// [Gpu::editable_hh_model] handles these steps automatically.
    pub fn snapshot_hh_adam(self) -> Result<ModelHhAdamSnapshot> {
        self.hh_snapshot(true)
    }

    fn hh_snapshot(self, sync: bool) -> Result<ModelHhAdamSnapshot> {
        Ok(ModelHhAdamSnapshot(match self.0 {
            AdamBackend::Gpu(opt) => Snapshot::Single(Box::new(opt.hh_snapshot(sync)?)),
            AdamBackend::Double(m, opt) => {
                m.check_flags()?;
                if !m.contains_hh() {
                    return Err(invalid("expected at least one fixed-tree HH layer"));
                }
                if sync {
                    m.sync_to_cpu()?;
                }
                let params = m.parameter_tensors().to_vec();
                let active = params.iter().map(Tensor::requires_grad).collect();
                Snapshot::Double(params, active, opt)
            }
            AdamBackend::Cpu(..) => {
                return Err(invalid("use HhCable::edit_with_adam for CPU optimizers"));
            }
        }))
    }
}

impl<'a> ModelRunner<'a> {
    /// Restore a change to one HH layer, retaining any other model parameters.
    pub fn resume_hh_adam(
        &mut self,
        map: &HhCableMap,
        snapshot: &ModelHhAdamSnapshot,
    ) -> Result<ModelAdam<'_, 'a>> {
        self.resume_hh_model(&map.into(), snapshot)
    }

    /// Restore a composed edit on the same GPU. New coordinates get zero
    /// moments, and all layers keep the global bias-correction step.
    pub fn resume_hh_model(
        &mut self,
        edit: &HhModelEdit,
        snapshot: &ModelHhAdamSnapshot,
    ) -> Result<ModelAdam<'_, 'a>> {
        Ok(ModelAdam(match (&mut self.0, &snapshot.0) {
            (Backend::Gpu(m), Snapshot::Single(old)) => {
                AdamBackend::Gpu(Box::new(m.resume_hh_model(edit, old)?))
            }
            (Backend::Double(m), Snapshot::Double(previous, active, old)) => {
                if !m.contains_hh()
                    || !previous
                        .iter()
                        .map(Tensor::requires_grad)
                        .eq(active.iter().copied())
                {
                    return Err(invalid(
                        "F64 HH layers or trainable flags do not match this edit",
                    ));
                }
                let transfers = edit.transfers(previous, m.parameter_tensors())?;
                let mut adam = m.adam(old.config().clone())?;
                adam.restore_edit(m.gpu(), &transfers, old)?;
                AdamBackend::Double(m, Box::new(adam))
            }
            _ => {
                return Err(invalid(
                    "HH snapshot does not match the model backend or dtype",
                ));
            }
        }))
    }
}

/// Train a custom HH model in phases, with structural edits between them.
/// The model stays accessible on the CPU between phases. GPU moments never
/// leave the device. For one frequently edited layer see [Gpu::editable_hh].
#[derive(Debug)]
pub struct GpuHhModelTrainer<'a, M> {
    gpu: Gpu,
    model: &'a mut M,
    snapshot: ModelHhAdamSnapshot,
    registry: Option<GpuRegistry>,
}

impl Gpu {
    /// Bind an ANN/HH model with one or more fixed-tree HH layers.
    /// The model's parameter dtype selects F32 or F64.
    pub fn editable_hh_model<'a, M: Module + 'static>(
        &self,
        model: &'a mut M,
        config: AdamConfig,
    ) -> Result<GpuHhModelTrainer<'a, M>> {
        GpuHhModelTrainer::new(self, model, config, None)
    }

    /// As [Self::editable_hh_model], with a local operator registry. The
    /// session keeps a copy of its definitions for subsequent bindings.
    pub fn editable_hh_model_with<'a, M: Module + 'static>(
        &self,
        model: &'a mut M,
        config: AdamConfig,
        registry: &GpuRegistry,
    ) -> Result<GpuHhModelTrainer<'a, M>> {
        GpuHhModelTrainer::new(self, model, config, Some(registry.clone()))
    }
}

impl<'a, M: Module + 'static> GpuHhModelTrainer<'a, M> {
    fn bind<'m>(
        gpu: &Gpu,
        model: &'m M,
        registry: Option<&GpuRegistry>,
    ) -> Result<ModelRunner<'m>> {
        let device = Device::Gpu(gpu);
        match registry {
            Some(definitions) => device.bind_with(model, definitions),
            None => device.bind(model),
        }
    }
    fn new(
        gpu: &Gpu,
        model: &'a mut M,
        config: AdamConfig,
        registry: Option<GpuRegistry>,
    ) -> Result<Self> {
        let snapshot = {
            let mut runner = Self::bind(gpu, model, registry.as_ref())?;
            runner.adam(config)?.hh_snapshot(false)?
        };
        Ok(Self {
            gpu: gpu.clone(),
            model,
            snapshot,
            registry,
        })
    }

    pub fn model(&self) -> &M {
        self.model
    }
    pub fn steps(&self) -> u64 {
        match &self.snapshot.0 {
            Snapshot::Single(old) => old.steps(),
            Snapshot::Double(_, _, old) => old.steps(),
        }
    }
    /// Bind once for this phase. Run as many batches as needed inside the
    /// closure. Successful updates are synchronized even if a later batch fails.
    pub fn train<R>(&mut self, run: impl FnOnce(&mut ModelAdam<'_, '_>) -> Result<R>) -> Result<R> {
        let mut runner = Self::bind(&self.gpu, self.model, self.registry.as_ref())?;
        let mut adam = runner.resume_hh_model(&HhModelEdit::new(), &self.snapshot)?;
        let result = run(&mut adam);
        self.snapshot = adam.snapshot_hh_adam()?;
        result
    }

    /// Build and validate a fresh candidate. Supply representative inputs in
    /// the *new* layout. Registration, forward shape validation and moment migration
    /// must all succeed before replacing the model. Validation uses a temporary
    /// GPU binding whose RNG and running-statistic changes are discarded.
    /// The closure must not write through aliases to the original model.
    pub fn edit(
        &mut self,
        inputs: &[&Tensor],
        build: impl FnOnce(&M, &mut HhModelEdit) -> Result<M>,
    ) -> Result<()> {
        let mut edit = HhModelEdit::new();
        let candidate = build(self.model, &mut edit)?;
        let snapshot = {
            let mut runner = Self::bind(&self.gpu, &candidate, self.registry.as_ref())?;
            // Check shapes by recording the prospective dispatches, without
            // submitting them or downloading the candidate's outputs.
            match &runner.0 {
                Backend::Double(m) => m.validate_edit_inputs(inputs)?,
                Backend::Gpu(m) => {
                    let xs = autograd::upload(&self.gpu, inputs)?;
                    self.gpu
                        .capture(|| m.forward_multi(&autograd::refs(&xs)).map(drop))?;
                }
                Backend::Cpu(..) => unreachable!(),
            }
            runner
                .resume_hh_model(&edit, &self.snapshot)?
                .hh_snapshot(false)?
        };
        *self.model = candidate;
        self.snapshot = snapshot;
        Ok(())
    }
}
