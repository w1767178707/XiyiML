//! One checkpoint interface for the CPU, F32 and F64 runner backends.
use super::*;
use crate::accelerate::resume::{Extras, Records, integers, no_extras, read, read_ints};
use std::path::Path;
use xiyiml::{
    checkpoint,
    scheduler::{LrScheduler, ScheduleRates, Scheduler, SchedulerState},
};

fn save_cpu(
    path: &Path,
    model: &dyn Module,
    optimizer: &dyn Optimizer,
    adam: bool,
    state: &GpuTrainingState,
    extras: &[(String, Tensor)],
) -> Result<()> {
    let mut records: Records = checkpoint::training_tensors(model, optimizer)?
        .into_iter()
        .collect();
    records.insert("runner/cpu".into(), integers(vec![1])?);
    state.encode(&mut records, None, adam, extras)?;
    checkpoint::save_named_tensors(path, &records.into_iter().collect::<Vec<_>>())
}

fn load_cpu<T>(
    path: &Path,
    model: &dyn Module,
    optimizer: &mut dyn Optimizer,
    adam: bool,
    check: impl FnOnce(Extras) -> Result<T>,
) -> Result<(GpuTrainingState, T)> {
    let mut records = read(path)?;
    let (state, (value, expected)) =
        GpuTrainingState::decode(&mut records, None, adam, |extras| {
            let expected = if adam { scheduled_rate(&extras)? } else { None };
            Ok((check(extras)?, expected))
        })?;
    if read_ints(&mut records, "runner/cpu")? != [1] {
        return Err(invalid("invalid CPU checkpoint version"));
    }

    checkpoint::restore_training_tensors_checked(
        records.into_iter().collect(),
        model,
        optimizer,
        |opt| {
            if expected.is_some_and(|lr| {
                lr != opt.learning_rate || opt.param_groups.iter().any(|g| g.learning_rate != lr)
            }) {
                return Err(invalid("saved scheduler and CPU Adam rates differ"));
            }
            Ok(())
        },
    )?;
    Ok((state, value))
}

const SCHEDULE: &str = "xiyiml/runner/schedule";
pub(crate) fn scheduled_rate(extras: &Extras) -> Result<Option<f64>> {
    extras
        .iter()
        .find(|(key, _)| key == SCHEDULE)
        .map(|(_, t)| rate(&SchedulerState::from_tensor(t)?))
        .transpose()
}

fn rate(state: &SchedulerState) -> Result<f64> {
    match state.current_lrs.as_slice() {
        [lr] if state.momentums()?.is_none() => Ok(*lr),
        _ => Err(invalid(
            "expected one learning rate and no momentum schedule",
        )),
    }
}

impl xiyiml::scheduler::ScheduleTarget for ModelAdam<'_, '_> {
    fn apply_schedule_state(&mut self, state: &SchedulerState) -> Result<()> {
        state.validate()?;
        self.set_learning_rate(rate(state)?)
    }
}
impl ScheduleRates for ModelAdam<'_, '_> {
    fn schedule_rates(&self) -> Vec<f64> {
        vec![self.learning_rate()]
    }
}

impl ModelAdam<'_, '_> {
    fn check_rate(&self, lr: f64) -> Result<()> {
        if self.learning_rate() != lr {
            return Err(invalid("scheduler and Adam rates differ"));
        }
        Ok(())
    }
    pub fn learning_rate(&self) -> f64 {
        match &self.0 {
            AdamBackend::Cpu(_, opt) => opt.learning_rate(),
            AdamBackend::Gpu(opt) => opt.config().learning_rate,
            AdamBackend::Double(_, opt) => opt.config().learning_rate,
        }
    }
    /// Apply the current single-group rate, including an initial warmup rate.
    pub fn apply_schedule(&mut self, scheduler: &LrScheduler) -> Result<()> {
        scheduler.apply(self)
    }
    /// Advance only if the optimizer accepts the next rate.
    pub fn advance_schedule(
        &mut self,
        scheduler: &mut LrScheduler,
        metric: Option<f64>,
    ) -> Result<f64> {
        scheduler.advance(self, metric)?;
        Ok(self.learning_rate())
    }
    pub fn save_checkpoint_with_extras(
        &self,
        path: impl AsRef<Path>,
        state: &GpuTrainingState,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        match &self.0 {
            AdamBackend::Gpu(opt) => opt.save_checkpoint_with_extras(path, state, extras),
            AdamBackend::Double(m, opt) => m.save_training(path.as_ref(), state, Some(opt), extras),
            AdamBackend::Cpu(m, opt) => {
                Self::check_cpu(*m, opt)?;
                save_cpu(path.as_ref(), *m, opt.as_ref(), true, state, extras)
            }
        }
    }
    fn load_checked<T>(
        &mut self,
        path: &Path,
        check: impl FnOnce(Extras) -> Result<T>,
    ) -> Result<(GpuTrainingState, T)> {
        match &mut self.0 {
            AdamBackend::Gpu(opt) => opt.load_checkpoint_checked(path, check),
            AdamBackend::Double(m, opt) => m.load_training(path, Some(opt), check),
            AdamBackend::Cpu(m, opt) => {
                Self::check_cpu(*m, opt)?;
                load_cpu(path, *m, opt.as_mut(), true, check)
            }
        }
    }
}

impl ModelRunner<'_> {
    // The caller passes the SGD rate to each step.
    fn check_rate(&self, _: f64) -> Result<()> {
        Ok(())
    }
    /// Save an SGD runner. Adam sessions must use [ModelAdam::save_checkpoint].
    pub fn save_checkpoint_with_extras(
        &self,
        path: impl AsRef<Path>,
        state: &GpuTrainingState,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        match &self.0 {
            Backend::Gpu(m) => m.save_checkpoint_with_extras(path, state, extras),
            Backend::Double(m) => m.save_training(path.as_ref(), state, None, extras),
            Backend::Cpu(m, Some(opt)) => {
                save_cpu(path.as_ref(), *m, opt.as_ref(), false, state, extras)
            }
            Backend::Cpu(m, None) => save_cpu(
                path.as_ref(),
                *m,
                &Sgd::new(trainable(*m), 1.)?,
                false,
                state,
                extras,
            ),
        }
    }
    fn load_checked<T>(
        &mut self,
        path: &Path,
        check: impl FnOnce(Extras) -> Result<T>,
    ) -> Result<(GpuTrainingState, T)> {
        match &mut self.0 {
            Backend::Gpu(m) => m.load_checkpoint_checked(path, check),
            Backend::Double(m) => m.load_training(path, None, check),
            Backend::Cpu(m, opt) => {
                let mut next = Sgd::new(trainable(*m), 1.)?;
                let result = load_cpu(path, *m, &mut next, false, check)?;
                *opt = Some(Box::new(next));
                Ok(result)
            }
        }
    }
}
macro_rules! checkpoint_api {
    ($ty:ty) => {
        impl $ty {
            /// Save a resumable snapshot. Rebind the same architecture and precision before loading.
            pub fn save_checkpoint(
                &self,
                path: impl AsRef<Path>,
                state: &GpuTrainingState,
            ) -> Result<()> {
                self.save_checkpoint_with_extras(path, state, &[])
            }
            pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> Result<GpuTrainingState> {
                Ok(self.load_checked(path.as_ref(), no_extras)?.0)
            }
            pub fn load_checkpoint_with_extras(
                &mut self,
                path: impl AsRef<Path>,
            ) -> Result<(GpuTrainingState, Vec<(String, Tensor)>)> {
                self.load_checked(path.as_ref(), Ok)
            }
            pub fn save_scheduled_checkpoint(
                &self,
                path: impl AsRef<Path>,
                state: &GpuTrainingState,
                scheduler: &LrScheduler,
            ) -> Result<()> {
                let schedule = scheduler.state_dict();
                self.check_rate(rate(&schedule)?)?;
                self.save_checkpoint_with_extras(
                    path,
                    state,
                    &[(SCHEDULE.into(), schedule.to_tensor()?)],
                )
            }
            pub fn load_scheduled_checkpoint(
                &mut self,
                path: impl AsRef<Path>,
            ) -> Result<(GpuTrainingState, LrScheduler)> {
                self.load_checked(path.as_ref(), |extras| {
                    let [(key, value)] = extras.as_slice() else {
                        return Err(invalid("expected one scheduler record"));
                    };
                    if key != SCHEDULE {
                        return Err(invalid("missing scheduler state"));
                    }
                    let schedule = SchedulerState::from_tensor(value)?;
                    rate(&schedule)?;
                    LrScheduler::from_state(schedule)
                })
            }
        }
    };
}
checkpoint_api!(ModelRunner<'_>);
checkpoint_api!(ModelAdam<'_, '_>);
