//! Minibatch training, deterministic evaluation, scheduling and early stopping.
use crate::{
    Error, Result, Tensor,
    data::TensorDataset,
    loss,
    nn::{CollectiveRun, Module, agree, agree_with_flag},
    no_grad,
    optim::{Optimizer, OptimizerState},
};
use std::{collections::HashSet, rc::Rc};
mod input;
pub use input::{
    BATCH_SOURCE_KEY, BatchSource, BatchSourceState, BatchStream, MapBatchSource,
    ParallelBatchSource, ReplayableIterableSource,
};
mod averaging;
mod inference;
mod weights;
pub use averaging::{AveragingStrategy, ModelAverager};
pub use inference::{
    for_each_prediction, predict_batched, predict_classes, predict_topk, with_eval,
};
pub use weights::WeightCheckpoint;
mod amp;
pub use amp::{TRAINER_AMP_KEY, TrainerAmp, TrainerAmpState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Regression,
    Classification,
    BinaryClassification,
}

#[derive(Clone, Debug)]
pub struct Metrics {
    pub loss: f64,
    pub accuracy: Option<f64>,
    pub samples: usize,
}

#[derive(Clone, Debug)]
pub struct StepLr {
    pub step_size: usize,
    pub gamma: f64,
}
impl StepLr {
    fn validate(&self) -> Result<()> {
        if self.step_size == 0 || !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err(Error::InvalidArgument(
                "scheduler requires positive step size and finite positive gamma".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub gradient_clip: Option<f64>,
    pub scheduler: Option<StepLr>,
    /// Stop after this many validation epochs without an improvement.
    pub early_stopping_patience: Option<usize>,
    pub min_delta: f64,
    /// Restore model parameters, running buffers and optimizer state from the best
    /// validation epoch. Has no effect without a validation dataset.
    pub restore_best: bool,
}
impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 100,
            batch_size: 32,
            shuffle: true,
            seed: 42,
            gradient_clip: None,
            scheduler: None,
            early_stopping_patience: None,
            min_delta: 0.0,
            restore_best: true,
        }
    }
}
impl TrainConfig {
    fn validate(&self, has_validation: bool) -> Result<()> {
        if self.epochs == 0 || self.batch_size == 0 {
            return Err(Error::InvalidArgument(
                "epochs and batch size must be positive".into(),
            ));
        }
        if !self.min_delta.is_finite() || self.min_delta < 0.0 {
            return Err(Error::InvalidArgument(
                "minimum improvement must be finite and nonnegative".into(),
            ));
        }
        if let Some(limit) = self.gradient_clip
            && (!limit.is_finite() || limit <= 0.0)
        {
            return Err(Error::InvalidArgument(
                "gradient clipping limit must be finite and positive".into(),
            ));
        }
        if let Some(schedule) = &self.scheduler {
            schedule.validate()?;
        }
        if let Some(patience) = self.early_stopping_patience
            && (patience == 0 || !has_validation)
        {
            return Err(Error::InvalidArgument(
                "early stopping requires validation data and positive patience".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub learning_rate: f64,
    /// Sample-weighted minibatch metrics measured before their optimizer updates.
    pub training: Metrics,
    pub validation: Option<Metrics>,
}

#[derive(Clone, Debug, Default)]
pub struct History {
    pub epochs: Vec<EpochMetrics>,
    pub best_epoch: Option<usize>,
    pub stopped_early: bool,
}

/// Caller-owned progress for epoch-boundary or minibatch-boundary resumption.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingState {
    pub epoch: usize,
    /// Number of successfully applied optimizer updates (AMP skips do not count).
    pub global_step: u64,
    pub batch_cursor: usize,
    pub best_validation_loss: Option<f64>,
    pub epochs_without_improvement: usize,
}

/// Immutable named model/optimizer/RNG/progress snapshot. Sharing it between
/// callbacks is O(1); the encoded payload is written only when checkpointing.
#[derive(Clone, PartialEq)]
pub struct BestSnapshot {
    pub(crate) bytes: Vec<u8>,
}
impl std::fmt::Debug for BestSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BestSnapshot")
            .field("encoded_bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}
impl BestSnapshot {
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        crate::checkpoint::validate_best_snapshot_bytes(&bytes)?;
        Ok(Self { bytes })
    }
    pub fn metadata(&self) -> Result<crate::checkpoint::TrainingMetadata> {
        crate::checkpoint::best_snapshot_metadata(self)
    }
    pub fn restore(
        &self,
        model: &(impl Module + ?Sized),
        optimizer: &mut (impl Optimizer + ?Sized),
    ) -> Result<crate::checkpoint::TrainingMetadata> {
        crate::checkpoint::restore_best_snapshot(self, model, optimizer)
    }
}

#[derive(Debug)]
struct BestState {
    values: Vec<(Tensor, Tensor)>,
    optimizer: OptimizerState,
    rng_states: Vec<(String, crate::random::RngState)>,
}

fn labels(targets: &Tensor, batch: usize) -> Result<Vec<usize>> {
    let shape = targets.shape();
    if shape != [batch] && shape != [batch, 1] {
        return Err(Error::InvalidShape(
            "classification targets must have shape [batch] or [batch, 1]".into(),
        ));
    }
    if targets.dtype() == crate::DType::I64 {
        return targets.with_i64_data(|values| {
            values
                .iter()
                .map(|&v| {
                    usize::try_from(v).map_err(|_| {
                        Error::InvalidArgument("class index is outside the supported range".into())
                    })
                })
                .collect()
        });
    }
    targets.with_f64_data(|values| {
        values
            .iter()
            .copied()
            .map(|v| {
                if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v >= usize::MAX as f64 {
                    Err(Error::InvalidArgument(
                        "classification targets must be nonnegative integer class indices".into(),
                    ))
                } else {
                    Ok(v as usize)
                }
            })
            .collect()
    })
}

fn objective(prediction: &Tensor, targets: &Tensor, task: Task) -> Result<(Tensor, Option<f64>)> {
    match task {
        Task::Regression => Ok((loss::mse(prediction, targets)?, None)),
        Task::Classification => {
            let shape = prediction.shape();
            if shape.len() != 2 {
                return Err(Error::InvalidShape(
                    "classification predictions must be [batch, classes]".into(),
                ));
            }
            let targets = labels(targets, shape[0])?;
            let (loss, accuracy) = loss::cross_entropy_with_accuracy(prediction, &targets)?;
            Ok((loss, Some(accuracy)))
        }
        Task::BinaryClassification => {
            let loss = loss::binary_cross_entropy_with_logits(prediction, targets)?;
            let correct = prediction
                .data()
                .iter()
                .zip(targets.data())
                .filter(|(p, t)| (**p >= 0.0) == (*t >= 0.5))
                .count();
            Ok((loss, Some(correct as f64 / prediction.numel() as f64)))
        }
    }
}

fn empty_metrics(task: Task) -> Metrics {
    Metrics {
        loss: 0.0,
        accuracy: if task == Task::Regression {
            None
        } else {
            Some(0.0)
        },
        samples: 0,
    }
}
fn add_metrics(
    metrics: &mut Metrics,
    loss: f64,
    accuracy: Option<f64>,
    samples: usize,
) -> Result<()> {
    if !loss.is_finite() {
        return Err(Error::InvalidArgument("training loss is nonfinite".into()));
    }
    let total_samples = metrics
        .samples
        .checked_add(samples)
        .ok_or_else(|| Error::InvalidArgument("metric sample counter overflowed".into()))?;
    if total_samples == 0 {
        return Err(Error::InvalidArgument(
            "metrics require at least one sample".into(),
        ));
    }
    // Keep a weighted mean rather than a sum: loss * sample_count can overflow
    // while the actual dataset average is still representable.
    let weight = samples as f64 / total_samples as f64;
    metrics.loss = weighted_mean(metrics.loss, loss, weight);
    if let (Some(total), Some(value)) = (&mut metrics.accuracy, accuracy) {
        *total = weighted_mean(*total, value, weight);
    }
    metrics.samples = total_samples;
    Ok(())
}
fn weighted_mean(mean: f64, value: f64, weight: f64) -> f64 {
    if mean.is_sign_negative() == value.is_sign_negative() {
        // The difference is finite when the arguments have the same sign.
        weight.mul_add(value - mean, mean)
    } else {
        // Opposite-sign subtraction could overflow; scaled terms cannot.
        mean * (1.0 - weight) + value * weight
    }
}

fn check_rank_batches(model: &(impl Module + ?Sized), batches: usize) -> Result<()> {
    if let Some(group) = model.training_process_group() {
        group.sum(&format!("trainer/batches/{batches}"), &[])?;
    }
    Ok(())
}

fn validate_training_topology(model: &(impl Module + ?Sized)) -> Result<()> {
    fn contains_distributed(model: &dyn Module) -> bool {
        model.training_process_group().is_some()
            || model
                .named_children()
                .into_iter()
                .any(|(_, child)| contains_distributed(child))
    }
    if model.training_process_group().is_none()
        && model
            .named_children()
            .into_iter()
            .any(|(_, child)| contains_distributed(child))
    {
        return Err(Error::InvalidArgument(
            "wrap the entire model in DistributedDataParallel for the built-in trainer".into(),
        ));
    }
    Ok(())
}

fn loss_weight(model: &(impl Module + ?Sized), samples: usize, microbatches: usize) -> Result<f64> {
    let Some(group) = model.training_process_group() else {
        return Ok(1.0);
    };
    let total = group.sum(&format!("trainer/window/{microbatches}"), &[samples as f64])?[0];
    Ok(if samples == 0 {
        0.0
    } else {
        samples as f64 * group.world_size() as f64 / total
    })
}

fn global_metrics(model: &(impl Module + ?Sized), metrics: Metrics) -> Result<Metrics> {
    let Some(group) = model.training_process_group() else {
        return Ok(metrics);
    };
    let samples = group.sum("trainer/metric-count", &[metrics.samples as f64])?[0];
    if samples == 0.0 {
        return Ok(metrics);
    }
    let weight = metrics.samples as f64 / samples;
    let sums = group.sum(
        "trainer/metrics",
        &[
            metrics.loss * weight,
            metrics.accuracy.unwrap_or_default() * weight,
        ],
    )?;
    Ok(Metrics {
        loss: sums[0],
        accuracy: metrics.accuracy.map(|_| sums[1]),
        samples: samples as usize,
    })
}

/// Evaluate without graph construction; the model is left in evaluation mode.
pub fn evaluate<M: Module + ?Sized>(
    model: &mut M,
    dataset: &TensorDataset,
    task: Task,
    batch_size: usize,
) -> Result<Metrics> {
    let batches = agree(
        model.training_process_group(),
        "trainer/evaluate-input",
        dataset.batches(batch_size, false, 0),
    )?;
    let run = CollectiveRun::new(model.training_process_group());
    model.eval();
    run.finish(no_grad(|| {
        let mut metrics = empty_metrics(task);
        check_rank_batches(model, batches.len())?;
        for batch in batches {
            let batch = batch?;
            let prediction = model.forward(&batch.inputs)?;
            let (loss, accuracy) = objective(&prediction, &batch.targets, task)?;
            add_metrics(&mut metrics, loss.item()?, accuracy, batch.indices.len())?;
        }
        global_metrics(model, metrics)
    }))
}

/// Inference disables dropout and uses normalization running statistics.
pub fn predict<M: Module + ?Sized>(model: &mut M, input: &Tensor) -> Result<Tensor> {
    model.eval();
    no_grad(|| model.forward(input))
}

/// Fit a model. The optimizer must reference exactly this model's trainable
/// parameters (`requires_grad() == true`). Frozen parameters remain in the model
/// and its checkpoints and are omitted when constructing the optimizer.
/// A successful call leaves the model in evaluation mode.
pub fn fit<M: Module + ?Sized, O: Optimizer + ?Sized>(
    model: &mut M,
    optimizer: &mut O,
    dataset: &TensorDataset,
    validation: Option<&TensorDataset>,
    task: Task,
    config: &TrainConfig,
) -> Result<History> {
    let preflight = (|| {
        model.validate_initialized()?;
        validate_training_topology(model)?;
        config.validate(validation.is_some())?;
        let model_ids: HashSet<_> = model
            .parameters()
            .iter()
            .filter(|p| p.requires_grad())
            .map(Tensor::id)
            .collect();
        let optimizer_ids: HashSet<_> = optimizer.parameters().iter().map(Tensor::id).collect();
        if model_ids != optimizer_ids {
            return Err(Error::InvalidArgument(
                "optimizer parameters do not match the model's trainable parameters".into(),
            ));
        }
        Ok(())
    })();
    agree(
        model.training_process_group(),
        "trainer/fit-input",
        preflight,
    )?;
    let mut run = CollectiveRun::new(model.training_process_group());
    let mut history = History::default();
    let mut best_loss = f64::INFINITY;
    let mut without_improvement = 0;
    let mut best_state: Option<BestState> = None;
    for epoch in 1..=config.epochs {
        model.train();
        let learning_rate = optimizer.learning_rate();
        let mut training = empty_metrics(task);
        let batches = dataset.batches(
            config.batch_size,
            config.shuffle,
            config.seed.wrapping_add(epoch.saturating_sub(1) as u64),
        )?;
        check_rank_batches(model, batches.len())?;
        for batch in batches {
            let batch = batch?;
            optimizer.zero_grad();
            let prediction = model.forward(&batch.inputs)?;
            let (loss, accuracy) = objective(&prediction, &batch.targets, task)?;
            add_metrics(&mut training, loss.item()?, accuracy, batch.indices.len())?;
            let weight = loss_weight(model, batch.indices.len(), 1)?;
            loss.backward_with_grad(&[weight])?;
            model.synchronize_training_gradients()?;
            if let Some(maximum) = config.gradient_clip {
                optimizer.clip_grad_norm(maximum)?;
            }
            optimizer.step()?;
        }
        let training = global_metrics(model, training)?;
        let validation_metrics = validation
            .map(|data| evaluate(model, data, task, config.batch_size))
            .transpose()?;
        if let Some(schedule) = &config.scheduler
            && epoch % schedule.step_size == 0
        {
            for (index, group) in optimizer.parameter_groups().iter().enumerate() {
                optimizer.set_group_learning_rate(index, group.learning_rate * schedule.gamma)?;
            }
        }
        if let Some(metrics) = &validation_metrics {
            if metrics.loss < best_loss - config.min_delta {
                best_loss = metrics.loss;
                without_improvement = 0;
                history.best_epoch = Some(epoch);
                if config.restore_best {
                    let values = model
                        .named_parameters()
                        .into_iter()
                        .chain(model.named_buffers())
                        .map(|(_, p)| {
                            let data = p.detach().copy();
                            (p, data)
                        })
                        .collect();
                    best_state = Some(BestState {
                        values,
                        optimizer: optimizer.state_dict(),
                        rng_states: model.rng_states(),
                    });
                }
            } else {
                without_improvement += 1;
            }
        }
        history.epochs.push(EpochMetrics {
            epoch,
            learning_rate,
            training,
            validation: validation_metrics,
        });
        if config
            .early_stopping_patience
            .is_some_and(|patience| without_improvement >= patience)
        {
            history.stopped_early = true;
            break;
        }
    }
    if let Some(state) = best_state {
        optimizer.load_state_dict(&state.optimizer)?;
        for (parameter, data) in state.values {
            parameter.assign_tensor(&data)?;
        }
        model.load_rng_states(&state.rng_states)?;
    }
    optimizer.zero_grad();
    model.eval();
    run.complete();
    Ok(history)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingControl {
    Continue,
    Stop,
}
#[derive(Clone, Debug)]
pub enum TrainingEventKind {
    OptimizerStep,
    /// An effective batch was consumed, but nonfinite gradients skipped its update.
    OptimizerStepSkipped,
    EpochEnd(EpochMetrics),
}
#[derive(Clone, Debug)]
pub struct TrainingEvent {
    pub kind: TrainingEventKind,
    pub state: TrainingState,
    pub scheduler: Option<crate::scheduler::SchedulerState>,
    pub scheduler_interval: SchedulerInterval,
    pub best_snapshot: Option<Rc<BestSnapshot>>,
    pub amp: Option<TrainerAmpState>,
    pub batch_source: Option<BatchSourceState>,
}
/// Epoch scheduling is the compatibility default. OptimizerStep advances after
/// a successfully applied accumulation window, including a smaller final window.
/// It never advances per microbatch or for an AMP skipped update.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchedulerInterval {
    #[default]
    Epoch,
    OptimizerStep,
}
/// Callbacks receive immutable model and optimizer access for checkpointing.
pub trait TrainingCallback: std::fmt::Debug {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl>;
}
#[derive(Debug)]
pub struct FitOptions<'a> {
    pub state: &'a mut TrainingState,
    pub gradient_accumulation_steps: usize,
    pub drop_last: bool,
    pub scheduler: Option<&'a mut dyn crate::scheduler::Scheduler>,
    pub scheduler_interval: SchedulerInterval,
    pub callback: Option<&'a mut dyn TrainingCallback>,
    pub best_snapshot: Option<Rc<BestSnapshot>>,
    /// Autocast covers forward and objective only. Backward, clipping, optimizer
    /// and scheduler run outside autocast. Validation uses full precision.
    /// Master parameters must be F32.
    pub amp: Option<TrainerAmp<'a>>,
    /// Restored source descriptor for fit_from_source. None starts a fresh run.
    pub source_state: Option<BatchSourceState>,
}
impl<'a> FitOptions<'a> {
    pub fn new(state: &'a mut TrainingState) -> Self {
        Self {
            state,
            gradient_accumulation_steps: 1,
            drop_last: false,
            scheduler: None,
            scheduler_interval: SchedulerInterval::Epoch,
            callback: None,
            best_snapshot: None,
            amp: None,
            source_state: None,
        }
    }
}

pub fn evaluate_with_loss(
    model: &mut dyn Module,
    dataset: &TensorDataset,
    batch_size: usize,
    loss_fn: &mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Metrics> {
    model.eval();
    no_grad(|| {
        let mut metrics = empty_metrics(Task::Regression);
        let batches = dataset.batches(batch_size, false, 0)?;
        check_rank_batches(model, batches.len())?;
        for batch in batches {
            let batch = batch?;
            let output = model.forward(&batch.inputs)?;
            let loss = loss_fn(&output, &batch.targets)?;
            if loss.numel() != 1 {
                return Err(Error::InvalidShape(
                    "custom training loss must be scalar".into(),
                ));
            }
            add_metrics(&mut metrics, loss.item()?, None, batch.indices.len())?;
        }
        global_metrics(model, metrics)
    })
}

/// Train arbitrary scalar objectives, with gradient accumulation and resumable
/// minibatch boundaries. `config.epochs` is the desired total completed epochs.
/// For gradient accumulation, the callback should return a batch-mean objective;
/// accumulated gradients are weighted by each minibatch's sample count.
/// A callback runs only after an optimizer update or a completed epoch, so no
/// unsaved partial accumulated gradient is needed when resuming its checkpoint.
/// Supply a loaded `best_snapshot` to continue validation and restore the best
/// epoch across calls. `TrainingMetadata::from_event` includes it automatically.
/// AMP events also include autocast/scaler state. Restore it using
/// [`TrainerAmp::load_metadata`] before resuming. Nonfinite *forward losses*
/// remain errors; an enabled scaler skips nonfinite gradients, advances the data
/// cursor, and emits [`TrainingEventKind::OptimizerStepSkipped`].
pub fn fit_with_options(
    model: &mut dyn Module,
    optimizer: &mut dyn Optimizer,
    dataset: &TensorDataset,
    validation: Option<&TensorDataset>,
    loss_fn: &mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    config: &TrainConfig,
    options: &mut FitOptions<'_>,
) -> Result<History> {
    let source = MapBatchSource::new(dataset, "legacy_tensor_dataset");
    let validation = validation.map(|d| MapBatchSource::new(d, "legacy_tensor_validation"));
    fit_entry(
        model,
        optimizer,
        &source,
        validation.as_ref().map(|v| v as &dyn BatchSource),
        loss_fn,
        config,
        options,
        false,
    )
}

/// Train a replayable map, worker or bounded iterable source using the same
/// AMP/accumulation/scheduler/best-state engine as fit_with_options. The source
/// owns sample order/collation policy; config provides batch size and epoch seed.
/// Restore FitOptions.source_state from checkpoint metadata before resuming.
/// Caller identities must change when external contents or custom collation do.
pub fn fit_from_source(
    model: &mut dyn Module,
    optimizer: &mut dyn Optimizer,
    source: &dyn BatchSource,
    validation: Option<&dyn BatchSource>,
    loss_fn: &mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    config: &TrainConfig,
    options: &mut FitOptions<'_>,
) -> Result<History> {
    fit_entry(
        model, optimizer, source, validation, loss_fn, config, options, true,
    )
}
#[allow(clippy::too_many_arguments)]
fn fit_entry(
    model: &mut dyn Module,
    optimizer: &mut dyn Optimizer,
    source: &dyn BatchSource,
    validation: Option<&dyn BatchSource>,
    loss_fn: &mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    config: &TrainConfig,
    options: &mut FitOptions<'_>,
    track_source: bool,
) -> Result<History> {
    if options.amp.is_some() {
        crate::amp::disabled(|| {
            fit_with_options_inner(
                model,
                optimizer,
                source,
                validation,
                loss_fn,
                config,
                options,
                track_source,
            )
        })
    } else {
        fit_with_options_inner(
            model,
            optimizer,
            source,
            validation,
            loss_fn,
            config,
            options,
            track_source,
        )
    }
}
fn prepare_fit_options<'a>(
    model: &dyn Module,
    optimizer: &mut dyn Optimizer,
    source: &'a dyn BatchSource,
    validation: Option<&dyn BatchSource>,
    config: &TrainConfig,
    options: &mut FitOptions<'_>,
    track_source: bool,
) -> Result<(Vec<u8>, Option<BatchStream<'a>>)> {
    model.validate_initialized()?;
    validate_training_topology(model)?;
    config.validate(validation.is_some())?;
    let source_schema = input::combined_schema(source, validation)?;
    if track_source {
        if let Some(state) = &options.source_state {
            let expected_epoch = if options.state.batch_cursor == 0 {
                options.state.epoch
            } else {
                options
                    .state
                    .epoch
                    .checked_add(1)
                    .ok_or_else(|| Error::InvalidArgument("epoch overflow".into()))?
            };
            if state.accumulation_steps != options.gradient_accumulation_steps
                || state.epoch != expected_epoch
                || (options.state.batch_cursor == 0 && !state.exhausted)
                || (options.state.batch_cursor != 0
                    && state.batch_cursor != options.state.batch_cursor)
            {
                return Err(Error::InvalidArgument(
                    "source cursor does not match training progress".into(),
                ));
            }
            state.matches(
                &source_schema,
                epoch_config(config, options.drop_last, state.epoch),
            )?;
        } else if options.state.epoch != 0 || options.state.batch_cursor != 0 {
            return Err(Error::InvalidArgument(
                "resuming a batch source requires its checkpoint source_state".into(),
            ));
        }
    } else if options.source_state.is_some() {
        return Err(Error::InvalidArgument(
            "batch source state requires fit_from_source".into(),
        ));
    }

    if options.gradient_accumulation_steps == 0 {
        return Err(Error::InvalidArgument(
            "gradient accumulation steps must be positive".into(),
        ));
    }
    if let Some(amp) = &options.amp {
        amp.state_dict()?;
        if model
            .parameters()
            .iter()
            .any(|p| p.requires_grad() && p.dtype() != crate::DType::F32)
        {
            return Err(Error::InvalidArgument(
                "Trainer AMP requires F32 trainable master parameters".into(),
            ));
        }
    }
    if options.scheduler.is_some() && config.scheduler.is_some() {
        return Err(Error::InvalidArgument(
            "choose either an independent scheduler or the legacy StepLr configuration".into(),
        ));
    }
    if options.scheduler_interval == SchedulerInterval::OptimizerStep {
        let schedule = options
            .scheduler
            .as_ref()
            .ok_or_else(|| {
                Error::InvalidArgument(
                    "optimizer-step scheduling requires an independent scheduler".into(),
                )
            })?
            .state_dict();
        if schedule.kind == crate::scheduler::SchedulerKind::Plateau
            || schedule.steps != options.state.global_step
        {
            return Err(Error::InvalidArgument(
            "optimizer-step scheduler needs matching global_step and cannot require an epoch metric".into(),
        ));
        }
    }
    if options.scheduler_interval == SchedulerInterval::Epoch
        && let Some(schedule) = &options.scheduler
        && schedule.state_dict().steps != options.state.epoch as u64
    {
        return Err(Error::InvalidArgument(
            "epoch scheduler counter differs from completed epochs; restore its interval and state"
                .into(),
        ));
    }
    if options
        .state
        .best_validation_loss
        .is_some_and(|v| !v.is_finite())
    {
        return Err(Error::InvalidArgument(
            "training progress has a nonfinite best loss".into(),
        ));
    }
    if options.state.epochs_without_improvement > options.state.epoch {
        return Err(Error::InvalidArgument(
            "early stopping counter exceeds completed epochs".into(),
        ));
    }
    if validation.is_some()
        && config.restore_best
        && options.state.best_validation_loss.is_some()
        && options.best_snapshot.is_none()
    {
        return Err(Error::InvalidArgument(
        "resumed best-model restoration requires FitOptions.best_snapshot from the training checkpoint".into(),
    ));
    }
    let expected: HashSet<_> = model
        .parameters()
        .iter()
        .filter(|p| p.requires_grad())
        .map(Tensor::id)
        .collect();
    if expected != optimizer.parameters().iter().map(Tensor::id).collect() {
        return Err(Error::InvalidArgument(
            "optimizer does not match trainable model parameters".into(),
        ));
    }
    if let Some(snapshot) = &options.best_snapshot {
        let metadata = crate::checkpoint::validate_best_snapshot_for(snapshot, model, optimizer)?;
        amp::validate_historical(options.amp.as_ref(), &metadata)?;
        validate_source_best(options.source_state.as_ref(), &metadata, track_source)?;
        if metadata.scheduler_interval != options.scheduler_interval {
            return Err(Error::InvalidArgument(
                "historical best scheduler interval differs".into(),
            ));
        }
        if metadata.training.best_validation_loss != options.state.best_validation_loss
            || metadata.training.epoch > options.state.epoch
            || metadata.training.global_step > options.state.global_step
            || metadata.training.batch_cursor != 0
        {
            return Err(Error::InvalidArgument(
                "historical best snapshot does not match training progress".into(),
            ));
        }
        match (&mut options.scheduler,&metadata.scheduler){
        (Some(target),Some(historical))=>{
            let current=target.state_dict();
            if current.kind!=historical.kind||current.config!=historical.config||current.base_lrs.len()!=historical.base_lrs.len(){return Err(Error::InvalidArgument("historical best snapshot scheduler differs from the resumed scheduler".into()));}
            target.load_state_dict(historical)?;target.load_state_dict(&current)?;
        }
        (None,None)=>{},
        _=>return Err(Error::InvalidArgument("historical best snapshot scheduler presence differs from the resumed configuration".into())),
    }
    }
    // Recreate and validate the first epoch (including its replayed prefix)
    // before applying a scheduler or changing model modes.
    let prepared = options
        .state
        .epoch
        .checked_add(1)
        .filter(|&epoch| epoch <= config.epochs)
        .map(|epoch| {
            prepare_source_epoch(
                source,
                epoch_config(config, options.drop_last, epoch),
                options.state.batch_cursor,
                options.gradient_accumulation_steps,
                options.source_state.as_ref().filter(|s| s.epoch == epoch),
            )
        })
        .transpose()?;
    Ok((source_schema, prepared))
}

#[allow(clippy::too_many_arguments)]
fn fit_with_options_inner(
    model: &mut dyn Module,
    optimizer: &mut dyn Optimizer,
    source: &dyn BatchSource,
    validation: Option<&dyn BatchSource>,
    loss_fn: &mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    config: &TrainConfig,
    options: &mut FitOptions<'_>,
    track_source: bool,
) -> Result<History> {
    let preflight = prepare_fit_options(
        model,
        optimizer,
        source,
        validation,
        config,
        options,
        track_source,
    );
    let ((source_schema, mut prepared), callbacks_active) = agree_with_flag(
        model.training_process_group(),
        "trainer/fit-options-input",
        preflight,
        options.callback.is_some(),
    )?;
    let mut run = CollectiveRun::new(model.training_process_group());
    if let Some(scheduler) = &options.scheduler {
        crate::scheduler::apply_state(optimizer, &scheduler.state_dict())?;
    }
    let mut history = History::default();
    let mut stopped = false;
    let remaining = options
        .state
        .epoch
        .checked_add(1)
        .into_iter()
        .flat_map(|start| start..=config.epochs);
    for epoch in remaining {
        let batch_config = epoch_config(config, options.drop_last, epoch);
        let cursor = options.state.batch_cursor;
        let previous = options.source_state.as_ref().filter(|s| s.epoch == epoch);
        let stream = if let Some(stream) = prepared.take() {
            stream
        } else {
            prepare_source_epoch(
                source,
                batch_config,
                cursor,
                options.gradient_accumulation_steps,
                previous,
            )?
        };
        let mut batches = stream.batches;
        let mut epoch_source = if track_source {
            Some(BatchSourceState {
                schema: source_schema.clone(),
                epoch,
                batch_size: batch_config.batch_size,
                accumulation_steps: options.gradient_accumulation_steps,
                shuffle: batch_config.shuffle,
                seed: batch_config.seed,
                drop_last: batch_config.drop_last,
                batch_cursor: cursor,
                exhausted: false,
                order: stream.order,
                total_batches: stream.total_batches,
            })
        } else {
            None
        };
        model.train();
        let learning_rate = optimizer.learning_rate();
        let mut training = empty_metrics(Task::Regression);
        let mut consumed = cursor;
        loop {
            let window: Vec<_> = batches
                .by_ref()
                .take(options.gradient_accumulation_steps)
                .collect::<Result<_>>()?;
            let final_window = window.len() < options.gradient_accumulation_steps;
            if window.iter().any(|b| b.indices.is_empty()) {
                return Err(Error::InvalidArgument(
                    "batch sources must emit nonempty minibatches".into(),
                ));
            }
            let total = window.iter().try_fold(0usize, |n, b| {
                n.checked_add(b.indices.len()).ok_or_else(|| {
                    Error::InvalidArgument("accumulation sample count overflow".into())
                })
            })?;
            let rank_weight = loss_weight(model, total, window.len())?;
            if window.is_empty() {
                break;
            }
            let next_step = options
                .state
                .global_step
                .checked_add(1)
                .ok_or_else(|| Error::InvalidArgument("training step overflow".into()))?;
            optimizer.zero_grad();
            let mut iteration_scaler = options
                .amp
                .as_ref()
                .map(TrainerAmp::iteration_scaler)
                .transpose()?
                .flatten();
            let scaler_key = crate::amp::OptimizerKey::new();
            for batch in &window {
                let forward = || {
                    let prediction = model.forward(&batch.inputs)?;
                    loss_fn(&prediction, &batch.targets)
                };
                let loss = if let Some(amp) = &options.amp {
                    crate::amp::autocast(amp.autocast, forward)?
                } else {
                    let mut forward = forward;
                    forward()?
                };
                if loss.numel() != 1 {
                    return Err(Error::InvalidShape(
                        "custom training loss must be scalar".into(),
                    ));
                }
                add_metrics(&mut training, loss.item()?, None, batch.indices.len())?;
                let weight = (batch.indices.len() as f64 / total as f64) * rank_weight;
                let loss = if weight == 1.0 {
                    loss
                } else {
                    loss.scale(weight)?
                };
                let loss = if let Some(scaler) = &iteration_scaler {
                    scaler.scale(&loss)?
                } else {
                    loss
                };
                crate::amp::disabled(|| loss.backward())?;
            }
            model.synchronize_training_gradients()?;
            if let Some(scaler) = &mut iteration_scaler {
                scaler.unscale(optimizer, scaler_key)?;
            }
            let skip = iteration_scaler
                .as_ref()
                .and_then(|s| s.found_nonfinite(scaler_key))
                == Some(true);
            if !skip && let Some(maximum) = config.gradient_clip {
                crate::amp::disabled(|| optimizer.clip_grad_norm(maximum))?;
            }
            // Compute and validate the next schedule before committing parameters.
            // Restore the old schedule until the optimizer update succeeds.
            let next_schedule =
                if !skip && options.scheduler_interval == SchedulerInterval::OptimizerStep {
                    let schedule = options.scheduler.as_mut().expect("validated scheduler");
                    let previous = schedule.state_dict();
                    let result = schedule.step(None);
                    let candidate = schedule.state_dict();
                    schedule.load_state_dict(&previous)?;
                    let rates = result?;
                    candidate.validate()?;
                    crate::scheduler::validate_for_optimizer(optimizer, &candidate)?;
                    if rates != candidate.current_lrs
                        || candidate.steps != next_step
                        || rates.len() != optimizer.parameter_groups().len()
                        || rates.iter().any(|v| !v.is_finite() || *v < 0.0)
                    {
                        return Err(Error::InvalidArgument(
                            "invalid optimizer-step scheduler rates".into(),
                        ));
                    }
                    Some(candidate)
                } else {
                    None
                };
            let outcome = crate::amp::disabled(|| -> Result<crate::amp::StepOutcome> {
                if let Some(scaler) = &mut iteration_scaler {
                    let outcome = scaler.step(optimizer, scaler_key)?;
                    scaler.update()?;
                    if let Some(target) = options.amp.as_mut().and_then(|amp| amp.scaler.as_mut()) {
                        target.load_state_dict(&scaler.state_dict()?)?;
                    }
                    Ok(outcome)
                } else {
                    optimizer.step()?;
                    Ok(crate::amp::StepOutcome::Applied)
                }
            })?;
            if let Some(candidate) = next_schedule {
                options
                    .scheduler
                    .as_mut()
                    .expect("validated scheduler")
                    .load_state_dict(&candidate)?;
                crate::scheduler::apply_state(optimizer, &candidate)?;
            }
            optimizer.zero_grad();
            consumed += window.len();
            options.state.batch_cursor = consumed;
            if let Some(state) = &mut epoch_source {
                state.batch_cursor = consumed;
                state.exhausted = final_window || state.total_batches == Some(consumed);
                if state.exhausted {
                    state.total_batches = Some(consumed);
                }
            }
            options.source_state = epoch_source.clone();
            let event = if outcome == crate::amp::StepOutcome::Applied {
                options.state.global_step = next_step;
                TrainingEventKind::OptimizerStep
            } else {
                TrainingEventKind::OptimizerStepSkipped
            };
            if callbacks_active
                && notify(options, event, model, optimizer, &mut run)? == TrainingControl::Stop
            {
                stopped = true;
                break;
            }
        }
        if stopped {
            break;
        }
        // A fully consumed resumed epoch has no new batch metrics. Reevaluate it
        // rather than fabricate zero loss; optimization history remains intact.
        if training.samples == 0 {
            training = evaluate_source(model, source, batch_config, loss_fn)?;
        } else {
            training = global_metrics(model, training)?;
        }
        let validation_metrics = if let Some(data) = validation {
            Some(evaluate_source(
                model,
                data,
                crate::data::BatchConfig {
                    batch_size: config.batch_size,
                    shuffle: false,
                    seed: 0,
                    drop_last: false,
                },
                loss_fn,
            )?)
        } else {
            None
        };
        if let Some(scheduler) = &mut options.scheduler
            && options.scheduler_interval == SchedulerInterval::Epoch
        {
            let rates = scheduler.step(validation_metrics.as_ref().map(|m| m.loss))?;
            if rates != scheduler.state_dict().current_lrs {
                return Err(Error::InvalidArgument(
                    "scheduler returned inconsistent rates".into(),
                ));
            }
            crate::scheduler::apply_state(optimizer, &scheduler.state_dict())?;
        } else if let Some(schedule) = &config.scheduler
            && epoch % schedule.step_size == 0
        {
            for (i, g) in optimizer.parameter_groups().iter().enumerate() {
                optimizer.set_group_learning_rate(i, g.learning_rate * schedule.gamma)?;
            }
        }
        options.state.epoch = epoch;
        options.state.batch_cursor = 0;
        if let Some(state) = &mut epoch_source {
            state.batch_cursor = consumed;
            state.exhausted = true;
            state.total_batches = Some(consumed);
        }
        options.source_state = epoch_source;
        if let Some(metrics) = &validation_metrics {
            if options
                .state
                .best_validation_loss
                .is_none_or(|loss| metrics.loss < loss - config.min_delta)
            {
                options.state.best_validation_loss = Some(metrics.loss);
                options.state.epochs_without_improvement = 0;
                history.best_epoch = Some(epoch);
                if config.restore_best {
                    options.best_snapshot =
                        Some(Rc::new(crate::checkpoint::capture_best_snapshot(
                            model,
                            optimizer,
                            options.state,
                            options.scheduler.as_ref().map(|s| s.state_dict()),
                            options.scheduler_interval,
                            options
                                .amp
                                .as_ref()
                                .map(TrainerAmp::state_dict)
                                .transpose()?
                                .as_ref(),
                            options.source_state.as_ref(),
                        )?));
                }
            } else {
                options.state.epochs_without_improvement = options
                    .state
                    .epochs_without_improvement
                    .checked_add(1)
                    .ok_or_else(|| {
                        Error::InvalidArgument("early stopping counter overflow".into())
                    })?;
            }
        }
        let metrics = EpochMetrics {
            epoch,
            learning_rate,
            training,
            validation: validation_metrics,
        };
        let stop = callbacks_active
            && notify(
                options,
                TrainingEventKind::EpochEnd(metrics.clone()),
                model,
                optimizer,
                &mut run,
            )? == TrainingControl::Stop;
        history.epochs.push(metrics);
        if stop
            || config
                .early_stopping_patience
                .is_some_and(|p| options.state.epochs_without_improvement >= p)
        {
            history.stopped_early = true;
            break;
        }
    }
    if !stopped
        && config.restore_best
        && validation.is_some()
        && let Some(snapshot) = &options.best_snapshot
    {
        let metadata = snapshot.metadata()?;
        let saved_amp = amp::validate_historical(options.amp.as_ref(), &metadata)?;
        let previous_scheduler = options.scheduler.as_ref().map(|s| s.state_dict());
        if let (Some(target), Some(historical)) = (&mut options.scheduler, &metadata.scheduler) {
            target.load_state_dict(historical)?;
        }
        let restored = match snapshot.restore(model, optimizer) {
            Ok(state) => state,
            Err(error) => {
                if let (Some(target), Some(previous)) =
                    (&mut options.scheduler, &previous_scheduler)
                {
                    target.load_state_dict(previous)?;
                }
                return Err(error);
            }
        };
        if track_source {
            options.source_state = BatchSourceState::from_metadata(&restored)?;
        }
        *options.state = restored.training;
        if let (Some(amp), Some(saved)) = (&mut options.amp, &saved_amp) {
            amp.load_state_dict(saved)?;
        }
        history.best_epoch = Some(options.state.epoch);
    }
    history.stopped_early |= stopped;
    optimizer.zero_grad();
    model.eval();
    run.complete();
    Ok(history)
}
fn notify(
    options: &mut FitOptions<'_>,
    kind: TrainingEventKind,
    model: &dyn Module,
    optimizer: &dyn Optimizer,
    run: &mut CollectiveRun,
) -> Result<TrainingControl> {
    let local = (|| {
        if let Some(callback) = &mut options.callback {
            let event = TrainingEvent {
                kind,
                state: options.state.clone(),
                scheduler: options.scheduler.as_ref().map(|s| s.state_dict()),
                scheduler_interval: options.scheduler_interval,
                best_snapshot: options.best_snapshot.clone(),
                amp: options
                    .amp
                    .as_ref()
                    .map(TrainerAmp::state_dict)
                    .transpose()?,
                batch_source: options.source_state.clone(),
            };
            callback.call(&event, model, optimizer)
        } else {
            Ok(TrainingControl::Continue)
        }
    })();
    if let Some(group) = model.training_process_group() {
        let flags = group.sum(
            "trainer/callback",
            &[
                f64::from(matches!(local, Ok(TrainingControl::Stop))),
                f64::from(local.is_err()),
            ],
        )?;
        if flags[1] > 0.0 {
            run.complete();
            return local.and_then(|_| {
                Err(Error::InvalidArgument(
                    "another rank's training callback failed".into(),
                ))
            });
        }
        return Ok(if flags[0] > 0.0 {
            TrainingControl::Stop
        } else {
            TrainingControl::Continue
        });
    }
    local
}

fn epoch_config(config: &TrainConfig, drop_last: bool, epoch: usize) -> crate::data::BatchConfig {
    crate::data::BatchConfig {
        batch_size: config.batch_size,
        shuffle: config.shuffle,
        seed: config.seed.wrapping_add(epoch.saturating_sub(1) as u64),
        drop_last,
    }
}
fn validate_source_best(
    current: Option<&BatchSourceState>,
    metadata: &crate::checkpoint::TrainingMetadata,
    tracked: bool,
) -> Result<()> {
    let historical = BatchSourceState::from_metadata(metadata)?;
    match (current, historical.as_ref(), tracked) {
        (None, None, false) => Ok(()),
        (Some(a), Some(b), true)
            if a.schema == b.schema
                && a.batch_size == b.batch_size
                && a.accumulation_steps == b.accumulation_steps
                && a.shuffle == b.shuffle
                && a.drop_last == b.drop_last
                && a.seed.wrapping_sub(a.epoch as u64) == b.seed.wrapping_sub(b.epoch as u64) =>
        {
            Ok(())
        }
        _ => Err(Error::InvalidArgument(
            "historical best source identity or policy differs".into(),
        )),
    }
}
/// Evaluate a source without retaining graphs. Configuration is explicit; a
/// custom source sampler remains in effect, even when shuffle is false.
pub fn evaluate_source(
    model: &mut dyn Module,
    source: &dyn BatchSource,
    config: crate::data::BatchConfig,
    loss_fn: &mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Metrics> {
    let stream = agree(
        model.training_process_group(),
        "trainer/evaluate-source-input",
        source.schema().and_then(|_| source.epoch(config, None)),
    )?;
    let run = CollectiveRun::new(model.training_process_group());
    model.eval();
    run.finish(no_grad(|| {
        let mut metrics = empty_metrics(Task::Regression);
        let mut batches = stream.batches;
        loop {
            let batch = batches.next().transpose()?;
            check_rank_batches(model, usize::from(batch.is_some()))?;
            let Some(batch) = batch else { break };
            if batch.indices.is_empty() {
                return Err(Error::InvalidArgument(
                    "batch sources must emit nonempty minibatches".into(),
                ));
            }
            let loss = loss_fn(&model.forward(&batch.inputs)?, &batch.targets)?;
            if loss.numel() != 1 {
                return Err(Error::InvalidShape(
                    "custom training loss must be scalar".into(),
                ));
            }
            add_metrics(&mut metrics, loss.item()?, None, batch.indices.len())?;
        }
        if metrics.samples == 0 {
            return Err(Error::InvalidArgument("empty evaluation source".into()));
        }
        global_metrics(model, metrics)
    }))
}

fn prepare_source_epoch<'a>(
    source: &'a dyn BatchSource,
    config: crate::data::BatchConfig,
    cursor: usize,
    accumulation: usize,
    previous: Option<&BatchSourceState>,
) -> Result<BatchStream<'a>> {
    let mut stream = source.epoch(
        config,
        previous.and_then(|s| s.order.as_deref().map(Vec::as_slice)),
    )?;
    if let Some(saved) = previous
        && saved.order.as_ref() != stream.order.as_ref()
    {
        return Err(Error::InvalidArgument(
            "source did not preserve its saved sampled order".into(),
        ));
    }
    if stream.total_batches == Some(0) || stream.total_batches.is_some_and(|n| cursor > n) {
        return Err(Error::InvalidArgument(
            "empty training epoch or invalid resume cursor".into(),
        ));
    }
    if !cursor.is_multiple_of(accumulation)
        && !previous.is_some_and(|s| s.exhausted || s.total_batches == Some(cursor))
        && stream.total_batches != Some(cursor)
    {
        return Err(Error::InvalidArgument(
            "resume cursor must be an optimizer-update boundary".into(),
        ));
    }
    // Replay errors cannot be hidden by Iterator::skip.
    for _ in 0..cursor {
        stream
            .batches
            .next()
            .ok_or_else(|| Error::InvalidArgument("source ended before resume cursor".into()))??;
    }
    Ok(stream)
}
