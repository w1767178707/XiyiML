//! A packed checkpoint stores exact 16-bit model values and interleaved F32, BF16 or F16
//! Adam moments. The host module may lag behind the resident model.
use super::*;
use crate::{
    GpuTrainingState,
    accelerate::resume::{Extras, Records, integers, no_extras, read, read_ints, take},
};
use std::path::Path;
use xiyiml::{
    checkpoint::save_named_tensors,
    scheduler::{LrScheduler, Scheduler},
};

fn compatible(configs: &[AdamConfig], s: &SchedulerState) -> Result<()> {
    check_schedule(configs, s)?;
    if s.current_lrs
        .iter()
        .copied()
        .ne(configs.iter().map(|c| c.learning_rate))
        || s.momentums()?
            .is_some_and(|b| b.into_iter().ne(configs.iter().map(|c| c.beta1)))
    {
        return Err(invalid(
            "packed Adam rates or beta1 differ from the scheduler",
        ));
    }
    Ok(())
}

fn read_schema(records: &mut Records) -> Result<String> {
    let schema = take(records, "packed/schema")?;
    if schema.shape() != [schema.numel()] {
        return Err(invalid("invalid packed Adam schema shape"));
    }
    let bytes = schema
        .data_i64()?
        .into_iter()
        .map(u8::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| invalid("invalid packed Adam schema bytes"))?;
    String::from_utf8(bytes).map_err(|_| invalid("invalid packed Adam schema text"))
}

fn checked_weight(value: &Tensor, slot: &GpuTensor16) -> Result<()> {
    if value.shape() != slot.shape()
        || value.dtype() != slot.dtype
        || match value.dtype() {
            DType::F16 => value.data_f16_bits()?.iter().any(|v| v & 0x7c00 == 0x7c00),
            DType::BF16 => value.data_bf16_bits()?.iter().any(|v| v & 0x7f80 == 0x7f80),
            _ => true,
        }
    {
        return Err(invalid("invalid packed checkpoint weight"));
    }
    Ok(())
}
fn checked_history(history: &Tensor, n: usize, config: &AdamConfig, step: u64) -> Result<()> {
    let lanes = 2 + usize::from(config.amsgrad);
    let valid = |row: &[f32]| {
        row.iter().all(|v| v.is_finite() && (step != 0 || *v == 0.))
            && row[1] >= 0.
            && (lanes == 2 || row[2] >= row[1])
    };
    if history.shape() != [n, lanes]
        || !match history.dtype() {
            DType::F32 => {
                history.cpu_read(|values| values.chunks_exact(lanes).all(valid), |_| false)?
            }
            DType::F16 => history.data_f16_bits()?.chunks_exact(lanes).all(|row| {
                // Positive finite half encodings are already ordered. Mask the
                // sign for zero so a legitimate negative zero is accepted.
                let mag = |x: u16| x & 0x7fff;
                row.iter()
                    .all(|&v| mag(v) < 0x7c00 && (step != 0 || mag(v) == 0))
                    && row[1..].iter().all(|&v| v < 0x8000 || mag(v) == 0)
                    && (lanes == 2 || mag(row[2]) >= mag(row[1]))
            }),
            DType::BF16 => history.data_bf16_bits()?.chunks_exact(lanes).all(|bits| {
                let mut values = [0.; 3];
                for (dst, &b) in values.iter_mut().zip(bits) {
                    *dst = f32::from_bits(u32::from(b) << 16);
                }
                valid(&values[..lanes])
            }),
            _ => false,
        }
    {
        return Err(invalid("invalid packed Adam moments"));
    }
    Ok(())
}

// Batch weights and histories together, keeping padding local to each weight.
enum Slot<'a> {
    Weight(usize, &'a GpuTensor16),
    History(usize, &'a History),
    Running(usize, &'a GpuTensor),
}
impl Slot<'_> {
    fn buffer(&self) -> &Buffer {
        match self {
            Self::Weight(_, x) => &x.buffer,
            Self::History(_, x) => x.buffer(),
            Self::Running(_, x) => &x.buffer,
        }
    }
}
impl AcceleratedAdam16<'_> {
    fn download_state(&self, records: &mut Records) -> Result<()> {
        let gpu = &self.model.parameters()[0].gpu;
        let slots = self
            .model
            .parameters()
            .iter()
            .enumerate()
            .map(|(i, t)| Slot::Weight(i, t))
            .chain(
                self.model
                    .running
                    .iter()
                    .enumerate()
                    .map(|(i, t)| Slot::Running(i, t)),
            )
            .chain(
                self.moments
                    .iter()
                    .enumerate()
                    .filter_map(|(i, t)| t.as_ref().map(|x| Slot::History(i, x))),
            )
            .collect::<Vec<_>>();
        let mut rest = slots.as_slice();
        while !rest.is_empty() {
            let mut size = 0;
            let n = rest
                .iter()
                .take_while(|s| {
                    if s.buffer().size() > gpu.0.limit - size {
                        return false;
                    }
                    size += s.buffer().size();
                    true
                })
                .count();
            if n == 0 {
                return Err(invalid("packed checkpoint buffer exceeds the device limit"));
            }
            let (batch, tail) = rest.split_at(n);
            gpu.readback(
                size,
                |encoder, dst| {
                    let mut offset = 0;
                    for slot in batch {
                        let b = slot.buffer();
                        encoder.copy_buffer_to_buffer(b, 0, dst, offset, b.size());
                        offset += b.size();
                    }
                },
                |mut bytes| {
                    for slot in batch {
                        let (chunk, remaining) = bytes.split_at(slot.buffer().size() as usize);
                        bytes = remaining;
                        let item = match *slot {
                            Slot::Weight(i, w) => {
                                let t = w.decode_cpu(chunk)?;
                                checked_weight(&t, w)?;
                                (format!("packed/weight/{i}"), t)
                            }
                            Slot::Running(i, h) => {
                                let t = crate::readback::tensor(chunk, h.shape())?;
                                self.model.check_buffer16(i, &t)?;
                                (format!("packed/running/{i}"), t)
                            }
                            Slot::History(i, h) => {
                                let t = match h {
                                    History::Full(t) => crate::readback::tensor(chunk, t.shape())?,
                                    History::Packed(t) => t.decode_cpu(chunk)?,
                                };
                                let g = self.groups[i]
                                    .expect("moment buffers belong to trainable weights");
                                checked_history(
                                    &t,
                                    self.model.parameters()[i].numel(),
                                    &self.configs[g],
                                    self.parameter_steps[i],
                                )?;
                                (format!("packed/history/{i}"), t)
                            }
                        };
                        records.insert(item.0, item.1);
                    }
                    Ok(())
                },
            )?;
            rest = tail;
        }
        Ok(())
    }

    /// Save weights, optimizer groups, moments, step counters, arithmetic
    /// settings and caller-provided progress, scaler, RNG and scheduler.
    pub fn save_checkpoint(
        &self,
        path: impl AsRef<Path>,
        progress: &GpuTrainingState,
        schedule: Option<&LrScheduler>,
    ) -> Result<()> {
        self.save_checkpoint_with_extras(path, progress, schedule, &[])
    }
    /// Include named application tensors, for example a sampler permutation.
    pub fn save_checkpoint_with_extras(
        &self,
        path: impl AsRef<Path>,
        progress: &GpuTrainingState,
        schedule: Option<&LrScheduler>,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        if self
            .model
            .trainable16()
            .ne(self.groups.iter().map(Option::is_some))
        {
            return Err(invalid(
                "trainable parameters changed, recreate packed Adam",
            ));
        }
        let mut records = Records::new();
        progress.encode(&mut records, None, true, extras)?;
        if let Some(lr) = schedule {
            let state = lr.state_dict();
            compatible(&self.configs, &state)?;
            records.insert("packed/schedule".into(), state.to_tensor()?);
        }
        let mode = self.model.mode16();
        if self.model.replays_frame_v1() {
            records.insert("packed/frame_v1".into(), integers(vec![1])?);
        }
        // Omit this extension for exact compatibility with default v1/v2 files.
        if mode.half_reduce || mode.half_sgd {
            records.insert(
                "packed/arithmetic".into(),
                integers(vec![i64::from(mode.half_reduce), i64::from(mode.half_sgd)])?,
            );
        }
        records.insert(
            "packed/meta".into(),
            integers(vec![
                // v3 stores F16 m and sqrt(v), including sqrt(max_v) for AMSGrad.
                match self.moment_dtype() {
                    DType::F16 => 3,
                    DType::BF16 => 2,
                    _ => 1,
                },
                i64::from(format(self.model.dtype())?),
                self.configs.len() as i64,
                self.steps as i64,
                i64::from(mode.half_sum),
                i64::from(mode.round_before_bias),
                i64::from(schedule.is_some()),
            ])?,
        );
        records.insert(
            "packed/schema".into(),
            integers(self.model.schema16().bytes().map(i64::from).collect())?,
        );
        records.insert(
            "packed/slots".into(),
            integers(
                self.groups
                    .iter()
                    .zip(&self.parameter_steps)
                    .flat_map(|(id, n)| [id.map_or(-1, |v| v as i64), *n as i64])
                    .collect(),
            )?,
        );
        let fields = self
            .configs
            .iter()
            .flat_map(|c| {
                [
                    c.learning_rate,
                    c.weight_decay,
                    c.beta1,
                    c.beta2,
                    c.epsilon,
                    f64::from(c.decoupled_weight_decay),
                    f64::from(c.amsgrad),
                ]
            })
            .collect();
        records.insert(
            "packed/groups".into(),
            Tensor::new(fields, [self.configs.len(), 7])?,
        );
        self.download_state(&mut records)?;
        self.model.save_streams16(&mut records)?;
        save_named_tensors(path, &records.into_iter().collect::<Vec<_>>())
    }

    /// Restore only a matching graph and group partition. Return the saved
    /// progress and scheduler so callers can continue at the next batch.
    pub fn load_checkpoint(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Option<LrScheduler>)> {
        self.load_checked(path.as_ref(), no_extras, false)
            .map(|(state, lr, ())| (state, lr))
    }
    pub fn load_checkpoint_with_extras(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Option<LrScheduler>, Extras)> {
        self.load_checked(path.as_ref(), Ok, false)
    }

    /// Restore application state while opting into the original framewise
    /// BatchNorm semantics of [Accelerated16::resume_adam_frame_v1].
    /// Re-saved checkpoints retain this choice in [Self::load_checkpoint_with_extras].
    pub fn load_checkpoint_with_extras_frame_v1(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Option<LrScheduler>, Extras)> {
        self.load_checked(path.as_ref(), Ok, true)
    }

    fn load_checked<T>(
        &mut self,
        path: &Path,
        check: impl FnOnce(Extras) -> Result<T>,
        replay_old_frames: bool,
    ) -> Result<(GpuTrainingState, Option<LrScheduler>, T)> {
        let mut records = read(path)?;
        let (progress, extras) = GpuTrainingState::decode(&mut records, None, true, check)?;
        let [version, precision, count, steps, half, round, scheduled] =
            read_ints(&mut records, "packed/meta")?;
        let n = self.model.parameters().len();
        let count =
            usize::try_from(count).map_err(|_| invalid("invalid packed Adam group count"))?;
        if !matches!(version, 1..=3)
            || precision != i64::from(format(self.model.dtype())?)
            || count == 0
            || count > n
            || [half, round, scheduled]
                .iter()
                .any(|&v| !matches!(v, 0 | 1))
        {
            return Err(invalid(
                "packed Adam checkpoint precision or layout mismatch",
            ));
        }
        if version == 3 {
            self.model.check_half_mode(true)?;
        }
        let [reduce, sgd] = if records.contains_key("packed/arithmetic") {
            let flags = read_ints(&mut records, "packed/arithmetic")?;
            if flags.iter().any(|&v| !matches!(v, 0 | 1)) {
                return Err(invalid("invalid packed arithmetic modes"));
            }
            flags
        } else {
            [0, 0]
        };
        let mode = ArithmeticMode {
            half_reduce: reduce != 0,
            half_sgd: sgd != 0,
            half_sum: half != 0,
            round_before_bias: round != 0,
        };
        let schema = read_schema(&mut records)?;
        let canonical = schema == self.model.schema16();
        let saved_replay = records.contains_key("packed/frame_v1");
        if saved_replay && (!canonical || read_ints::<1>(&mut records, "packed/frame_v1")? != [1]) {
            return Err(invalid("invalid packed frame replay mode"));
        }
        let frame_v1 = saved_replay || replay_old_frames;
        if frame_v1 && (!self.model.has_frame_history() || (canonical && !saved_replay)) {
            return Err(invalid(
                "expected a v1 frame BatchNorm checkpoint or its replay continuation",
            ));
        }
        if !canonical && (version != 1 || !self.model.legacy_schema16(&schema, frame_v1)) {
            return Err(invalid(
                "packed Adam graph or parameter names differ; for a weights-only migration with matching named slots use Accelerated16::import_adam_weights",
            ));
        }
        let saved = take(&mut records, "packed/groups")?;
        if saved.dtype() != DType::F64 || saved.shape() != [count, 7] {
            return Err(invalid("invalid packed Adam group table"));
        }
        let mut configs = Vec::with_capacity(count);
        for &[
            learning_rate,
            weight_decay,
            beta1,
            beta2,
            epsilon,
            decay,
            ams,
        ] in saved.data().as_chunks::<7>().0
        {
            if !matches!(decay, 0. | 1.) || !matches!(ams, 0. | 1.) {
                return Err(invalid("invalid packed Adam flags"));
            }
            let c = AdamConfig {
                learning_rate,
                weight_decay,
                beta1,
                beta2,
                epsilon,
                decoupled_weight_decay: decay != 0.,
                amsgrad: ams != 0.,
            };
            validate(&c)?;
            if configs.first().is_some_and(|base: &AdamConfig| {
                base.amsgrad != c.amsgrad || base.decoupled_weight_decay != c.decoupled_weight_decay
            }) {
                return Err(invalid("inconsistent packed Adam variant"));
            }
            configs.push(c);
        }
        let scheduler = if scheduled == 1 {
            let state = SchedulerState::from_tensor(&take(&mut records, "packed/schedule")?)?;
            compatible(&configs, &state)?;
            Some(LrScheduler::from_state(state)?)
        } else {
            None
        };
        let slots = take(&mut records, "packed/slots")?;
        if slots.shape() != [2 * n] {
            return Err(invalid("wrong packed Adam slot count"));
        }
        let mut groups = Vec::with_capacity(n);
        let mut parameter_steps = Vec::with_capacity(n);
        let mut occupied = vec![false; count];
        for (&[id, step], active) in slots
            .data_i64()?
            .as_chunks::<2>()
            .0
            .iter()
            .zip(self.model.trainable16())
        {
            if step as u64 > steps as u64
                || (active && !(0..count as i64).contains(&id))
                || (!active && (id != -1 || step != 0))
            {
                return Err(invalid(
                    "packed Adam trainable flags, groups or steps differ",
                ));
            }
            groups.push(active.then(|| {
                occupied[id as usize] = true;
                id as usize
            }));
            parameter_steps.push(step as u64);
        }
        if occupied.contains(&false) || (!self.groups.is_empty() && self.groups != groups) {
            return Err(invalid("packed Adam group partition mismatch"));
        }
        let mut weights = Vec::with_capacity(n);
        let mut moments = Vec::with_capacity(n);
        for (i, slot) in self.model.parameters().iter().enumerate() {
            let w = take(&mut records, &format!("packed/weight/{i}"))?;
            checked_weight(&w, slot)?;
            weights.push(slot.gpu.upload16(&w)?);
            moments.push(if let Some(g) = groups[i] {
                let h = take(&mut records, &format!("packed/history/{i}"))?;
                checked_history(&h, slot.numel(), &configs[g], parameter_steps[i])?;
                Some(match (version, h.dtype()) {
                    (1, DType::F32) => History::Full(slot.gpu.upload(&h)?),
                    (2, DType::BF16) | (3, DType::F16) => History::Packed(slot.gpu.upload16(&h)?),
                    _ => return Err(invalid("packed Adam moment precision mismatch")),
                })
            } else {
                None
            });
        }
        let mut running = Vec::with_capacity(self.model.running.len());
        for (i, current) in self.model.running.iter().enumerate() {
            let t = take(&mut records, &format!("packed/running/{i}"))?;
            self.model.check_buffer16(i, &t)?;
            running.push(current.gpu.upload(&t)?);
        }
        let streams = self.model.load_streams16(&mut records)?;
        if !records.is_empty() {
            return Err(invalid("unexpected packed checkpoint record"));
        }
        // No fallible operations after the model accepts the arithmetic mode.
        self.model.restore16(weights, mode)?;
        self.model.frame_v1 = frame_v1;
        self.model.running = running;
        self.model.commit_streams16(streams);
        self.groups = groups;
        self.configs = configs;
        self.parameter_steps = parameter_steps;
        self.steps = steps as u64;
        self.moments = moments;
        Ok((progress, scheduler, extras))
    }

    /// Resume current frame statistics and spike arithmetic without resetting
    /// the optimizer. This cannot reconstruct statistics absent from v1.
    pub fn finish_frame_replay(&mut self) {
        self.model.frame_v1 = false;
    }
}

impl Accelerated16 {
    /// Import only named F16/BF16 parameters from a packed Adam checkpoint.
    ///
    /// This is an explicit warm start when the compiled graph changed, e.g.
    /// a pool or broadcast gained a native implementation. Names, aliases,
    /// slot order, precision and all shapes must match. No optimizer, RNG,
    /// running statistics or training progress are imported. Construct a fresh
    /// optimizer afterwards. Use [Self::resume_adam] for exact continuation.
    pub fn import_adam_weights(&mut self, path: impl AsRef<Path>) -> Result<usize> {
        let mut records = read(path.as_ref())?;
        let [version, precision, ..] = read_ints::<7>(&mut records, "packed/meta")?;
        if !matches!(version, 1..=3) || precision != i64::from(format(self.dtype())?) {
            return Err(invalid(
                "expected a packed Adam checkpoint of the same precision",
            ));
        }
        let n = self.parameters().len();
        let mut named = vec![false; n];
        for (name, slot) in self.parameter_names() {
            if !name.is_empty() {
                named[*slot] = true;
            }
        }
        if n == 0
            || named.contains(&false)
            || records
                .keys()
                .filter(|k| k.starts_with("packed/weight/"))
                .count()
                != n
        {
            return Err(invalid(
                "weight migration requires one matching name per parameter slot",
            ));
        }
        // All versions store a sorted list of (escaped name, slot) pairs as the first
        // tuple member. Compare the entire list including its delimiter. The
        // remaining execution plan must never be used to infer a slot mapping.
        let schema = read_schema(&mut records)?;
        if !schema.starts_with(&format!("({:?}, [", self.parameter_names()))
            || !schema.ends_with(')')
        {
            return Err(invalid("packed Adam parameter names or aliases differ"));
        }
        let mut weights = Vec::with_capacity(n);
        for (i, slot) in self.parameters().iter().enumerate() {
            let w = take(&mut records, &format!("packed/weight/{i}"))?;
            checked_weight(&w, slot)?;
            weights.push(slot.gpu.upload16(&w)?);
        }
        self.restore16(weights, self.mode16())?;
        Ok(n)
    }

    /// Restore a fresh optimizer directly from the saved group partition.
    /// No initial moment allocations or manual scheduler setup are needed.
    pub fn resume_adam(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(AcceleratedAdam16<'_>, GpuTrainingState, Option<LrScheduler>)> {
        self.resume_mode(path.as_ref(), false)
    }

    /// Reproduce the original framewise BatchNorm v1 training semantics.
    /// Batch statistics still normalize each frame, but running statistics
    /// stay frozen. Zero-rest LIF/PLIF retain the old FP16 rounding order.
    /// Saved continuations retain this mode until finish_frame_replay.
    pub fn resume_adam_frame_v1(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(AcceleratedAdam16<'_>, GpuTrainingState, Option<LrScheduler>)> {
        self.resume_mode(path.as_ref(), true)
    }

    fn resume_mode(
        &mut self,
        path: &Path,
        replay_old_frames: bool,
    ) -> Result<(AcceleratedAdam16<'_>, GpuTrainingState, Option<LrScheduler>)> {
        let mut optimizer = AcceleratedAdam16 {
            model: self,
            configs: Vec::new(),
            groups: Vec::new(),
            steps: 0,
            parameter_steps: Vec::new(),
            moments: Vec::new(),
        };
        let (progress, scheduler, ()) =
            optimizer.load_checked(path, no_extras, replay_old_frames)?;
        Ok((optimizer, progress, scheduler))
    }
}
