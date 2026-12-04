use super::{TrainingCallback, TrainingControl, TrainingEvent, TrainingEventKind};
use crate::{Error, Result, checkpoint, nn::Module, optim::Optimizer};
use std::{num::NonZeroU64, path::PathBuf};

#[derive(Debug)]
enum Schedule {
    Steps(NonZeroU64),
    Epochs(NonZeroU64),
    BestValidation,
}

/// Atomically replace a deployment weight file at a Trainer boundary. The path
/// defaults to SafeTensors, using the same rules as `checkpoint::save_model`.
/// Step scheduling counts successful optimizer updates, including across resumes.
#[derive(Debug)]
pub struct WeightCheckpoint {
    path: PathBuf,
    schedule: Schedule,
}
impl WeightCheckpoint {
    pub fn every_steps(path: impl Into<PathBuf>, interval: u64) -> Result<Self> {
        Ok(Self {
            path: path.into(),
            schedule: Schedule::Steps(interval_value(interval)?),
        })
    }
    pub fn every_epochs(path: impl Into<PathBuf>, interval: u64) -> Result<Self> {
        Ok(Self {
            path: path.into(),
            schedule: Schedule::Epochs(interval_value(interval)?),
        })
    }
    /// Save the weights of each newly best validation epoch, honoring Trainer min_delta.
    pub fn best_validation(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            schedule: Schedule::BestValidation,
        }
    }
}
fn interval_value(n: u64) -> Result<NonZeroU64> {
    NonZeroU64::new(n)
        .ok_or_else(|| Error::InvalidArgument("weight checkpoint interval must be positive".into()))
}
impl TrainingCallback for WeightCheckpoint {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        _: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        let save = match (&self.schedule, &event.kind) {
            (Schedule::Steps(n), TrainingEventKind::OptimizerStep) => {
                event.state.global_step != 0 && event.state.global_step.is_multiple_of(n.get())
            }
            (Schedule::Epochs(n), TrainingEventKind::EpochEnd(metrics)) => {
                metrics.epoch != 0 && (metrics.epoch as u64).is_multiple_of(n.get())
            }
            (Schedule::BestValidation, TrainingEventKind::EpochEnd(metrics)) => {
                metrics.validation.is_some() && event.state.epochs_without_improvement == 0
            }
            _ => false,
        };
        if save {
            checkpoint::save_model(&self.path, model)?;
        }
        Ok(TrainingControl::Continue)
    }
}
