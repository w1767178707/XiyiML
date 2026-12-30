use super::*;
use crate::accelerate::resume::{Extras, Records, integers, read, take};
use std::path::Path;
use xiyiml::{
    DType, checkpoint,
    scheduler::{LrScheduler, Scheduler},
};

fn history_valid(tag: OptimizerKind, values: &[f64], width: usize) -> bool {
    if !values.iter().all(|x| x.is_finite()) {
        return false;
    }
    match tag {
        OptimizerKind::Adam | OptimizerKind::Adamax => {
            values[width..].iter().all(|&x| x >= 0.)
                && (values.len() == 2 * width
                    || values[2 * width..]
                        .iter()
                        .zip(&values[width..])
                        .all(|(max, v)| max >= v))
        }
        OptimizerKind::Adagrad | OptimizerKind::Adadelta => values.iter().all(|&x| x >= 0.),
        OptimizerKind::Rmsprop => values[..width].iter().all(|&x| x >= 0.),
        _ => true,
    }
}

fn compatible(configs: &[GpuOptimizerConfig], state: &SchedulerState) -> Result<()> {
    state.validate()?;
    if state
        .current_lrs
        .iter()
        .copied()
        .ne(configs.iter().map(|c| c.rate))
        || state
            .momentums()?
            .is_some_and(|m| m.into_iter().ne(configs.iter().map(|c| c.first)))
    {
        return Err(invalid("optimizer and scheduler settings do not match"));
    }
    Ok(())
}

impl<T: CableTensor> GpuOptimizer<T> {
    fn layout(&self) -> Vec<i64> {
        let mut layout = vec![
            1,
            i64::from(T::DOUBLE),
            i64::from(self.configs[0].tag()),
            self.configs.len() as i64,
            self.parameters.len() as i64,
        ];
        for (p, g) in self.parameters.iter().zip(&self.groups) {
            layout.extend([g.map_or(-1, |v| v as i64), p.shape().len() as i64]);
            layout.extend(p.shape().iter().map(|&d| d as i64));
        }
        for name in &self.names {
            layout.push(name.len() as i64);
            layout.extend(name.as_bytes().iter().copied().map(i64::from));
        }
        layout
    }
    /// Save all optimizer groups and histories. Save the model separately.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        checkpoint::save_named_tensors(path, &self.records(None)?)
    }
    /// Save optimizer and matching scheduler together. Save model weights separately.
    pub fn save_scheduled(&self, path: impl AsRef<Path>, schedule: &LrScheduler) -> Result<()> {
        checkpoint::save_named_tensors(path, &self.records(Some(schedule))?)
    }
    pub(super) fn records(&self, schedule: Option<&LrScheduler>) -> Result<Extras> {
        self.collect_records(schedule, false)
    }

    fn collect_records(&self, schedule: Option<&LrScheduler>, weights: bool) -> Result<Extras> {
        let mut layout = self.layout();
        layout.extend([self.steps as i64, i64::from(schedule.is_some())]);
        for (n, state) in self.parameter_steps.iter().zip(&self.history) {
            layout.extend([*n as i64, i64::from(state.is_some())]);
        }
        let configs = self
            .configs
            .iter()
            .flat_map(|c| {
                [
                    c.rate,
                    c.decay,
                    c.first,
                    c.second,
                    c.epsilon,
                    f64::from(c.flags),
                ]
            })
            .collect();
        let mut records = vec![
            ("optimizer.layout".into(), integers(layout)?),
            (
                "optimizer.groups".into(),
                Tensor::new(configs, [self.configs.len(), 6])?,
            ),
        ];
        if let Some(s) = schedule {
            let state = s.state_dict();
            self.validate_momentum_schedule(&state)?;
            compatible(&self.configs, &state)?;
            records.push(("optimizer.schedule".into(), state.to_tensor()?));
        }
        let mut values = self.history.iter().flatten().collect::<Vec<_>>();
        if weights {
            if self
                .parameters
                .iter()
                .any(|p| !p.buffer().usage().contains(Usage::COPY_SRC))
            {
                return Err(invalid("GPU checkpoint needs readable parameter buffers"));
            }
            values.extend(&self.parameters);
        }
        // Download histories and parameters together in binding-sized batches.
        let mut downloaded = T::download(self.parameters[0].gpu(), &values)?.into_iter();
        let slots = self.history.iter().enumerate().filter(|(_, v)| v.is_some());
        for ((i, _), v) in slots.zip(&mut downloaded) {
            if !history_valid(self.kind(), &v.data(), self.parameters[i].numel()) {
                return Err(invalid("invalid GPU optimizer state"));
            }
            records.push((format!("optimizer.history.{i}"), v));
        }
        for (i, weight) in downloaded.enumerate() {
            if !weight.data().iter().all(|v| v.is_finite()) {
                return Err(invalid("cannot save a nonfinite GPU parameter"));
            }
            records.push((format!("optimizer.weight.{i}"), weight));
        }
        Ok(records)
    }

    /// Save a standalone list of F32 or F64 GPU parameters, optimizer histories,
    /// progress, RNG, scaler and an optional scheduler in one atomic checkpoint.
    /// Bind the same parameter list in the same order before loading. Models
    /// must use their model-aware checkpoint API to include buffers and streams.
    pub fn save_tensor_checkpoint(
        &self,
        path: impl AsRef<Path>,
        state: &GpuTrainingState,
        schedule: Option<&LrScheduler>,
    ) -> Result<()> {
        if !self.names.is_empty() {
            return Err(invalid("use save_checkpoint for a bound model"));
        }
        let mut records = Records::new();
        state.encode(
            &mut records,
            Some(self),
            false,
            &self.collect_records(schedule, true)?,
        )?;
        checkpoint::save_named_tensors(path, &records.into_iter().collect::<Vec<_>>())
    }

    /// Restore standalone parameters in place so existing aliases remain valid.
    /// Validation and staging complete before any live weight is overwritten.
    pub fn load_tensor_checkpoint(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Option<LrScheduler>)> {
        if !self.names.is_empty() {
            return Err(invalid("use load_checkpoint for a bound model"));
        }
        let mut records = read(path.as_ref())?;
        let (state, mut extras) =
            GpuTrainingState::decode(&mut records, Some(&*self), false, |v| {
                Ok(v.into_iter().collect::<Records>())
            })?;
        if !records.is_empty() {
            return Err(invalid("unexpected tensor checkpoint records"));
        }
        let gpu = self.parameters[0].gpu();
        let dtype = if T::DOUBLE { DType::F64 } else { DType::F32 };
        let mut staged = Vec::with_capacity(self.parameters.len());
        for (i, p) in self.parameters.iter().enumerate() {
            let t = take(&mut extras, &format!("optimizer.weight.{i}"))?;
            if t.dtype() != dtype
                || t.shape() != p.shape()
                || !t.data().iter().all(|x| x.is_finite())
            {
                return Err(invalid("invalid GPU parameter in tensor checkpoint"));
            }
            staged.push(T::upload(gpu, &t)?);
        }
        let (candidate, schedule) = self.stage(extras)?;
        // An independent capture also prevents a surrounding failed recording
        // from discarding these writes after host optimizer state has changed.
        let (encoder, ()) = gpu.capture(|| {
            gpu.record(|enc| {
                for (src, dst) in staged.iter().zip(&self.parameters) {
                    enc.copy_buffer_to_buffer(
                        src.buffer(),
                        0,
                        dst.buffer(),
                        0,
                        src.buffer().size(),
                    );
                }
                Ok(())
            })
        })?;
        self.submit_update(gpu, encoder)?;
        *self = candidate;
        Ok((state, schedule))
    }

    /// Require matching algorithm, group partition, order, shape and precision.
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.restore(path.as_ref(), false).map(|_| ())
    }
    pub fn load_scheduled(&mut self, path: impl AsRef<Path>) -> Result<LrScheduler> {
        self.restore(path.as_ref(), true)?
            .ok_or_else(|| invalid("missing scheduler"))
    }
    fn restore(&mut self, path: &Path, schedule: bool) -> Result<Option<LrScheduler>> {
        let (candidate, restored) = self.stage(read(path)?)?;
        if schedule != restored.is_some() {
            return Err(invalid(
                "expected matching optimizer and scheduler checkpoint",
            ));
        }
        *self = candidate;
        Ok(restored)
    }
    pub(super) fn stage(&self, mut records: Records) -> Result<(Self, Option<LrScheduler>)> {
        let schedule = records.contains_key("optimizer.schedule");
        let layout = self.layout();
        let meta = take(&mut records, "optimizer.layout")?;
        let groups = take(&mut records, "optimizer.groups")?;
        if meta.shape() != [layout.len() + 2 + 2 * self.parameters.len()]
            || meta.dtype() != DType::I64
            || groups.shape() != [self.configs.len(), 6]
            || groups.dtype() != DType::F64
        {
            return Err(invalid("GPU optimizer metadata shape or dtype mismatch"));
        }
        let values = meta.data_i64()?;
        if !values.starts_with(&layout) || values[layout.len() + 1] != i64::from(schedule) {
            return Err(invalid("GPU optimizer layout mismatch"));
        }
        let steps = u64::try_from(values[layout.len()])
            .map_err(|_| invalid("invalid GPU optimizer step count"))?;
        let mut candidate = Self {
            parameters: self.parameters.clone(),
            spike_readers: self.spike_readers.clone(),
            groups: self.groups.clone(),
            configs: self.configs.clone(),
            history: vec![None; self.history.len()],
            steps,
            parameter_steps: Vec::with_capacity(self.parameters.len()),
            names: self.names.clone(),
        };
        for (cfg, &[rate, decay, first, second, epsilon, flags]) in candidate
            .configs
            .iter_mut()
            .zip(groups.data().as_chunks::<6>().0)
        {
            if !matches!(flags, 0. | 1. | 2. | 3.) {
                return Err(invalid("invalid GPU optimizer flags"));
            }
            *cfg = GpuOptimizerConfig {
                kind: cfg.kind,
                rate,
                decay,
                first,
                second,
                epsilon,
                flags: flags as u32,
            };
            cfg.validate::<T>()?;
        }
        let schedule = if schedule {
            let state = SchedulerState::from_tensor(&take(&mut records, "optimizer.schedule")?)?;
            candidate.validate_momentum_schedule(&state)?;
            compatible(&candidate.configs, &state)?;
            Some(LrScheduler::from_state(state)?)
        } else {
            None
        };
        let dtype = if T::DOUBLE { DType::F64 } else { DType::F32 };
        for (i, &[n, present]) in values[layout.len() + 2..]
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
        {
            let n = u64::try_from(n).map_err(|_| invalid("negative optimizer parameter step"))?;
            // Ordinary SGD may have taken every step without momentum.
            // Nesterov always needs an initialized velocity after a step.
            let optional_history = self.groups[i].is_some_and(|group| {
                let cfg = candidate.configs[group];
                cfg.kind == OptimizerKind::Sgd && cfg.flags == 0
            });
            if n > steps
                || !matches!(present, 0 | 1)
                || present == 1 && n == 0
                || n != 0 && (self.groups[i].is_none() || (present == 0 && !optional_history))
            {
                return Err(invalid("invalid parameter history or step count"));
            }
            candidate.parameter_steps.push(n);
            if present == 1 {
                let c = candidate.configs[self.groups[i].expect("checked trainable slot")];
                let v = take(&mut records, &format!("optimizer.history.{i}"))?;
                let width = self.parameters[i].numel();
                if v.shape() != [c.rows(), width]
                    || v.dtype() != dtype
                    || !history_valid(c.kind, &v.data(), width)
                {
                    return Err(invalid("invalid GPU optimizer history"));
                }
                candidate.history[i] = Some(T::upload(self.parameters[0].gpu(), &v)?);
            }
        }
        if !records.is_empty()
            || candidate
                .parameter_steps
                .iter()
                .copied()
                .map(u128::from)
                .sum::<u128>()
                < u128::from(steps)
        {
            return Err(invalid(
                "unexpected optimizer state or inconsistent step count",
            ));
        }
        Ok((candidate, schedule))
    }
}

impl GpuOptimizer {
    /// Atomically write the F32 model, its buffers and RNG streams, all optimizer
    /// groups, caller-maintained progress, and an optional learning-rate schedule.
    pub fn save_checkpoint(
        &self,
        model: &Accelerated<'_>,
        path: impl AsRef<Path>,
        state: &GpuTrainingState,
        schedule: Option<&LrScheduler>,
    ) -> Result<()> {
        model.check_optimizer(self)?;
        model.save_checkpoint_with_extras(path, state, &self.records(schedule)?)
    }

    /// Rebind to the same model topology and partition first. Validation of
    /// the whole snapshot precedes any change to the live model or optimizer.
    pub fn load_checkpoint(
        &mut self,
        model: &mut Accelerated<'_>,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Option<LrScheduler>)> {
        model.check_optimizer(self)?;
        let (state, (candidate, schedule)) = model
            .load_checkpoint_checked(path.as_ref(), |extras| {
                self.stage(extras.into_iter().collect())
            })?;
        *self = candidate;
        Ok((state, schedule))
    }
}
