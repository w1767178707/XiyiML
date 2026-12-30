//! One fused SGD pass per tensor. New weights are staged until the entire
//! update has been encoded, so the destination buffers can also be aliased
//! by outstanding model handles.
use super::*;
use crate::cable::CableTensor;
use std::{collections::HashMap, path::Path};
use xiyiml::{
    DType, checkpoint,
    optim::SgdConfig,
    scheduler::{ScheduleRates, ScheduleTarget, SchedulerState},
};

/// Single-group, device-resident SGD with optional momentum, coupled weight
/// decay and Nesterov acceleration. Parameter and gradient slots use the same
/// order. The optimizer holds the original buffers and updates their aliases.
///
/// ```no_run
/// # use xiyiml_gpu::{GpuMomentum, GpuTensor64};
/// # fn train(weight: GpuTensor64, gradient: GpuTensor64) -> xiyiml::Result<()> {
/// let mut optimizer = GpuMomentum::new(&[weight], xiyiml::optim::SgdConfig {
///     learning_rate: 0.01, momentum: 0.9, nesterov: true, ..Default::default()
/// })?;
/// optimizer.step_checked(&[Some(gradient)])?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct GpuMomentum<T = GpuTensor> {
    inner: GpuOptimizer<T>,
    config: SgdConfig,
}

fn validate<T: CableTensor>(config: &SgdConfig) -> Result<()> {
    GpuOptimizerConfig::from(config.clone()).validate::<T>()
}

impl<T: CableTensor> GpuMomentum<T> {
    /// Bind independent, floating-point parameter tensors on one device.
    pub fn new(parameters: &[T], config: SgdConfig) -> Result<Self> {
        Ok(Self {
            inner: GpuOptimizer::new(parameters, config.clone())?,
            config,
        })
    }

    pub fn config(&self) -> &SgdConfig {
        &self.config
    }
    pub fn steps(&self) -> u64 {
        self.inner.steps
    }
    pub fn learning_rate(&self) -> f64 {
        self.config.learning_rate
    }
    pub fn set_learning_rate(&mut self, rate: f64) -> Result<()> {
        let next = SgdConfig {
            learning_rate: rate,
            ..self.config.clone()
        };
        validate::<T>(&next)?;
        self.inner.configs[0] = next.clone().into();
        self.config = next;
        Ok(())
    }

    /// One asynchronous submission without readback. None skips the slot,
    /// including its weight decay and momentum history. Use step_checked for
    /// numerical validation before committing a candidate.
    pub fn step(&mut self, gradients: &[Option<T>]) -> Result<()> {
        self.inner.step(gradients)
    }

    /// Read one four-byte status flag. A nonfinite candidate is rejected
    /// without modifying parameters, velocity buffers or the step counter.
    pub fn step_checked(&mut self, gradients: &[Option<T>]) -> Result<()> {
        self.inner.step_checked(gradients)
    }

    // Parameter order, precision and exact shapes are part of the checkpoint.
    fn layout(&self) -> Vec<i64> {
        let mut layout = vec![1, i64::from(T::DOUBLE), self.inner.parameters.len() as i64];
        for p in &self.inner.parameters {
            layout.push(p.shape().len() as i64);
            layout.extend(p.shape().iter().map(|&d| d as i64));
        }
        layout
    }

    /// Save the optimizer alone. Save model weights separately at the same step.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut meta = self.layout();
        meta.push(self.inner.steps as i64);
        meta.extend(self.inner.history.iter().map(|v| i64::from(v.is_some())));
        let size = meta.len();
        let c = &self.config;
        let mut records = vec![
            ("sgd.layout".into(), Tensor::from_i64(meta, [size])?),
            (
                "sgd.config".into(),
                Tensor::new(
                    vec![
                        c.learning_rate,
                        c.momentum,
                        c.dampening,
                        c.weight_decay,
                        f64::from(c.nesterov),
                    ],
                    [5],
                )?,
            ),
        ];
        let active: Vec<_> = self.inner.history.iter().flatten().collect();
        let slots = self
            .inner
            .history
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_some());
        for ((i, _), value) in slots.zip(T::download(self.inner.parameters[0].gpu(), &active)?) {
            records.push((
                format!("sgd.velocity.{i}"),
                value.reshape(self.inner.parameters[i].shape())?,
            ));
        }
        checkpoint::save_named_tensors(path, &records)
    }

    /// Validate all metadata and buffers before replacing the current history.
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let mut records: HashMap<_, _> =
            checkpoint::load_named_tensors(path)?.into_iter().collect();
        let layout = self.layout();
        let meta = records
            .remove("sgd.layout")
            .ok_or_else(|| invalid("missing GPU SGD layout"))?;
        let config = records
            .remove("sgd.config")
            .ok_or_else(|| invalid("missing GPU SGD config"))?;
        if meta.shape() != [layout.len() + 1 + self.inner.parameters.len()]
            || meta.dtype() != DType::I64
            || config.shape() != [5]
            || config.dtype() != DType::F64
        {
            return Err(invalid("invalid GPU SGD metadata"));
        }
        let meta = meta.data_i64()?;
        let c = config.data();
        if !meta.starts_with(&layout) || !matches!(c[4], 0. | 1.) {
            return Err(invalid("incompatible GPU SGD state"));
        }
        let config = SgdConfig {
            learning_rate: c[0],
            momentum: c[1],
            dampening: c[2],
            weight_decay: c[3],
            nesterov: c[4] == 1.,
        };
        validate::<T>(&config)?;
        let steps =
            u64::try_from(meta[layout.len()]).map_err(|_| invalid("invalid GPU SGD step count"))?;
        let mut velocity = vec![None; self.inner.parameters.len()];
        let dtype = if T::DOUBLE { DType::F64 } else { DType::F32 };
        for (i, &flag) in meta[layout.len() + 1..].iter().enumerate() {
            if flag == 0 {
                continue;
            }
            let value = records
                .remove(&format!("sgd.velocity.{i}"))
                .ok_or_else(|| invalid("missing GPU SGD velocity"))?;
            if flag != 1
                || steps == 0
                || value.shape() != self.inner.parameters[i].shape()
                || value.dtype() != dtype
                || !value.data().iter().all(|v| v.is_finite())
            {
                return Err(invalid("invalid GPU SGD velocity"));
            }
            velocity[i] =
                Some(T::upload(self.inner.parameters[0].gpu(), &value)?.view(&[1, value.numel()])?);
        }
        if !records.is_empty() {
            return Err(invalid("unexpected GPU SGD records"));
        }
        // The v1 SGD format records only whether a slot has momentum.
        // SGD uses this flag, never the exact slot step for its recurrence.
        self.inner.parameter_steps = velocity
            .iter()
            .map(|v| if v.is_some() { steps } else { 0 })
            .collect();
        self.inner.history = velocity;
        self.inner.steps = steps;
        self.inner.configs[0] = config.clone().into();
        self.config = config;
        Ok(())
    }
}

impl<T> ScheduleRates for GpuMomentum<T> {
    fn schedule_rates(&self) -> Vec<f64> {
        vec![self.config.learning_rate]
    }
}
impl<T: CableTensor> xiyiml::scheduler::ScheduleMomentum for GpuMomentum<T> {
    fn validate_momentum_schedule(&self, state: &SchedulerState) -> Result<()> {
        self.inner.validate_momentum_schedule(state)
    }
}
impl<T: CableTensor> ScheduleTarget for GpuMomentum<T> {
    fn apply_schedule_state(&mut self, state: &SchedulerState) -> Result<()> {
        self.inner.apply_schedule_state(state)?;
        self.config.learning_rate = self.inner.configs[0].rate;
        self.config.momentum = self.inner.configs[0].first;
        Ok(())
    }
}

impl Accelerated<'_> {
    /// Bind a device-only model in the same order as GraphGradients::parameters.
    pub fn momentum(&self, config: SgdConfig) -> Result<GpuMomentum> {
        self.with_routing(|_, ops, params| {
            training::first_trainable(ops, params)?;
            let values = ops
                .iter()
                .flat_map(Kernel::parameters)
                .cloned()
                .collect::<Vec<_>>();
            GpuMomentum::new(&values, config)
        })
    }
    /// Apply resident gradients, checking the model binding and frozen slots.
    pub fn apply_momentum_gradients(
        &mut self,
        optimizer: &mut GpuMomentum,
        gradients: &[Option<GpuTensor>],
    ) -> Result<()> {
        self.with_routing(|_, ops, params| {
            training::first_trainable(ops, params)?;
            if ops
                .iter()
                .flat_map(Kernel::parameters)
                .map(CableTensor::buffer)
                .ne(optimizer.inner.parameters.iter().map(CableTensor::buffer))
                || params
                    .iter()
                    .flatten()
                    .zip(gradients)
                    .any(|(p, g)| g.is_some() && !p.requires_grad())
            {
                return Err(invalid("GPU SGD model binding or frozen slot mismatch"));
            }
            optimizer.step(gradients)
        })
    }
}
