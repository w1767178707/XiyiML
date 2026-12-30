//! Training checkpoints use XiyiML's atomic named tensor writer. The host
//! module need not be synchronized, even for a graph with shared layers.
use super::ema::EmaBinding;
use super::*;
use mlp::AdamState;
use std::{collections::BTreeMap, path::Path};
use xiyiml::{
    DType,
    amp::GradScaler,
    checkpoint::{encode_named_tensors, load_named_tensors, save_named_tensors},
    optim::AdamConfig,
    random::{Rng, RngState},
    train::ModelAverager,
};

/// Optional training-loop state saved with device parameters and optimizer.
/// The caller maintains the position of the next batch. Use the returned
/// state after loading, including its newly bound EMA.
#[must_use]
#[derive(Debug, Default)]
pub struct GpuTrainingState {
    pub epoch: u64,
    pub batch: u64,
    pub rng: Option<Rng>,
    pub scaler: Option<GradScaler>,
    pub ema: Option<GpuEma>,
}

pub(crate) type Records = BTreeMap<String, Tensor>;
pub(crate) type Extras = Vec<(String, Tensor)>;

// The named tensor encoder sorts the records, checks duplicate names and
// preserves the dtype and exact values. The checksum detects accidental
// corruption of the optional section, including in SafeTensors files.
pub(crate) fn records_checksum(extras: &[(String, Tensor)]) -> Result<i64> {
    let bytes = encode_named_tensors(extras)?;
    Ok(bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    }) as i64)
}

pub(crate) fn no_extras(extras: Extras) -> Result<()> {
    if extras.is_empty() {
        Ok(())
    } else {
        Err(invalid(
            "checkpoint includes user state, use load_checkpoint_with_extras",
        ))
    }
}

pub(crate) fn take(records: &mut Records, key: &str) -> Result<Tensor> {
    records
        .remove(key)
        .ok_or_else(|| invalid(format!("missing checkpoint entry {key}")))
}

pub(crate) fn integers(values: Vec<i64>) -> Result<Tensor> {
    let n = values.len();
    Tensor::from_i64(values, vec![n])
}

pub(crate) fn read_ints<const N: usize>(records: &mut Records, key: &str) -> Result<[i64; N]> {
    let value = take(records, key)?;
    if value.shape() != [N] {
        return Err(invalid(format!("invalid checkpoint shape for {key}")));
    }
    value
        .data_i64()?
        .try_into()
        .map_err(|_| invalid("invalid checkpoint metadata"))
}

impl GpuTrainingState {
    pub(crate) fn encode(
        &self,
        records: &mut Records,
        model: Option<&dyn EmaBinding>,
        adam: bool,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        if !extras.is_empty() {
            let checksum = records_checksum(extras)?;
            records.insert(
                "gpu/extras".into(),
                integers(vec![extras.len() as i64, checksum])?,
            );
            for (key, tensor) in extras {
                records.insert(format!("extra/{key}"), tensor.clone());
            }
        }
        records.insert(
            "gpu/version".into(),
            integers(vec![
                if extras.is_empty() { 1 } else { 2 },
                adam as i64,
                self.rng.is_some() as i64,
                self.scaler.is_some() as i64,
                self.ema.is_some() as i64,
                self.epoch as i64,
                self.batch as i64,
            ])?,
        );
        if let Some(rng) = &self.rng {
            let state = rng.state_dict();
            state.validate()?;
            records.insert(
                "gpu/rng".into(),
                integers(vec![
                    state.state as i64,
                    state.spare.is_some() as i64,
                    state.spare.unwrap_or_default().to_bits() as i64,
                ])?,
            );
        }
        if let Some(scaler) = &self.scaler {
            records.insert(
                "gpu/scaler".into(),
                integers(scaler.to_bytes()?.into_iter().map(i64::from).collect())?,
            );
        }
        if let Some(ema) = &self.ema {
            let model = model.ok_or_else(|| invalid("missing device EMA binding"))?;
            model.validate_ema(ema)?;
            for (name, tensor) in ema.to_cpu()?.state_dict()? {
                records.insert(format!("ema/{name}"), tensor);
            }
        }
        Ok(())
    }

    pub(crate) fn decode<T>(
        records: &mut Records,
        model: Option<&dyn EmaBinding>,
        adam: bool,
        check: impl FnOnce(Extras) -> Result<T>,
    ) -> Result<(Self, T)> {
        let [version, optimizer, rng, scaler, ema, epoch, batch] =
            read_ints(records, "gpu/version")?;
        if !matches!(version, 1 | 2)
            || optimizer != adam as i64
            || [rng, scaler, ema].iter().any(|v| !matches!(v, 0 | 1))
        {
            return Err(invalid("wrong GPU checkpoint version, optimizer or flags"));
        }
        let mut extras = Extras::new();
        if version == 2 {
            let [count, checksum] = read_ints(records, "gpu/extras")?;
            records.retain(|key, tensor| {
                if let Some(name) = key.strip_prefix("extra/") {
                    extras.push((name.to_owned(), tensor.clone()));
                    false
                } else {
                    true
                }
            });
            if count <= 0 || count != extras.len() as i64 || checksum != records_checksum(&extras)?
            {
                return Err(invalid("invalid GPU checkpoint extra state"));
            }
        }
        if adam
            && let Some(config) = records.get("adam/config")
            && let Some(expected) = crate::runner::resume::scheduled_rate(&extras)?
            && (config.shape() != [7] || config.data()[0] != expected)
        {
            return Err(invalid("saved scheduler and GPU Adam rates differ"));
        }
        let checked = check(extras)?;
        let rng = if rng == 1 {
            let [seed, cached, bits] = read_ints(records, "gpu/rng")?;
            let spare = match cached {
                0 if bits == 0 => None,
                1 => Some(f64::from_bits(bits as u64)),
                _ => return Err(invalid("invalid cached RNG variate")),
            };
            let mut rng = Rng::new(0);
            rng.load_state_dict(&RngState {
                state: seed as u64,
                spare,
            })?;
            Some(rng)
        } else {
            None
        };
        let scaler = if scaler == 1 {
            let data = take(records, "gpu/scaler")?;
            if data.shape() != [data.numel()] {
                return Err(invalid("invalid scaler shape"));
            }
            let bytes = data
                .data_i64()?
                .into_iter()
                .map(u8::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| invalid("invalid scaler bytes"))?;
            Some(GradScaler::from_bytes(&bytes)?)
        } else {
            None
        };
        let ema = if ema == 1 {
            let model = model.ok_or_else(|| invalid("missing device EMA binding"))?;
            let mut state = Vec::new();
            records.retain(|key, tensor| {
                if let Some(name) = key.strip_prefix("ema/") {
                    state.push((name.to_owned(), tensor.clone()));
                    false
                } else {
                    true
                }
            });
            Some(model.restore_ema(ModelAverager::from_state_dict(state)?)?)
        } else {
            None
        };
        Ok((
            Self {
                epoch: epoch as u64,
                batch: batch as u64,
                rng,
                scaler,
                ema,
            },
            checked,
        ))
    }
}

pub(crate) fn encode_adam(records: &mut Records, c: &AdamConfig, steps: u64) -> Result<()> {
    records.insert(
        "adam/steps".into(),
        integers(vec![steps as u32 as i64, (steps >> 32) as i64])?,
    );
    records.insert(
        "adam/config".into(),
        Tensor::new(
            vec![
                c.learning_rate,
                c.beta1,
                c.beta2,
                c.epsilon,
                c.weight_decay,
                f64::from(c.decoupled_weight_decay),
                f64::from(c.amsgrad),
            ],
            vec![7],
        )?,
    );
    Ok(())
}

pub(crate) fn decode_adam(records: &mut Records) -> Result<(AdamConfig, u64)> {
    let [lo, hi] = read_ints(records, "adam/steps")?;
    if [lo, hi]
        .iter()
        .any(|v| !(0..=i64::from(u32::MAX)).contains(v))
    {
        return Err(invalid("invalid GPU Adam step"));
    }
    let saved = take(records, "adam/config")?;
    if saved.dtype() != DType::F64 || saved.shape() != [7] {
        return Err(invalid("invalid GPU Adam configuration shape or dtype"));
    }
    let c = saved.data();
    if !matches!(c[5], 0.0 | 1.0) || !matches!(c[6], 0.0 | 1.0) {
        return Err(invalid("invalid GPU Adam flags"));
    }
    Ok((
        AdamConfig {
            learning_rate: c[0],
            beta1: c[1],
            beta2: c[2],
            epsilon: c[3],
            weight_decay: c[4],
            decoupled_weight_decay: c[5] != 0.,
            amsgrad: c[6] != 0.,
        },
        lo as u64 | ((hi as u64) << 32),
    ))
}

#[derive(Clone, Copy)]
enum Kind {
    Float,
    Nonnegative,
    Counter,
}

#[derive(Default)]
pub(crate) struct Layout {
    slots: Vec<(String, GpuTensor, Kind)>,
    trainable: Vec<String>,
    schema: BTreeMap<String, Vec<i64>>,
    streams: Vec<(String, Buffer)>,
}

impl Layout {
    pub(crate) fn standalone<'a>(
        params: impl Iterator<Item = (String, &'a GpuTensor, bool)>,
    ) -> Self {
        let mut layout = Self::default();
        // The standalone MLP has positional layer names, not a source module.
        let mut flags = vec![2];
        for (name, tensor, trainable) in params {
            flags.push(i64::from(trainable));
            layout
                .slots
                .push((format!("model/{name}"), tensor.clone(), Kind::Float));
            if trainable {
                layout.trainable.push(name);
            }
        }
        layout.schema.insert("gpu/layout".into(), flags);
        layout
    }

    pub(crate) fn load_mlp<T>(
        self,
        path: &Path,
        gpu: &Gpu,
        model: &GpuMlp,
        check: impl FnOnce(Extras) -> Result<T>,
    ) -> Result<(GpuTrainingState, AdamState, T)> {
        let mut records = read(path)?;
        let (state, checked) = GpuTrainingState::decode(&mut records, None, true, check)?;
        let (config, steps) = decode_adam(&mut records)?;
        let mut adam = model.adam_state(config)?;
        adam.steps = steps;
        self.apply(gpu, records, Some(&adam))?;
        Ok((state, adam, checked))
    }

    fn model(net: &Accelerated<'_>) -> Result<Self> {
        let mut layout = Self::default();
        let mut names = BTreeMap::new();
        for (name, host) in net.source.named_parameters() {
            let path = format!("parameter/{name}");
            names
                .entry(host.id())
                .and_modify(|n: &mut String| {
                    if path < *n {
                        *n = path.clone();
                    }
                })
                .or_insert(path);
        }
        for (id, train) in net.parameter_ids().into_iter().zip(net.trainable_flags()) {
            if train {
                layout.trainable.push(
                    names
                        .remove(&id)
                        .ok_or_else(|| invalid("unnamed GPU parameter"))?,
                );
            }
        }
        let mut flags = vec![i64::from(net.is_training())];
        let trainable = layout
            .trainable
            .iter()
            .collect::<std::collections::BTreeSet<_>>();
        for (i, (paths, slot)) in ema::registered_slots(net)?.into_iter().enumerate() {
            flags.push(i64::from(trainable.contains(&paths[0])));
            for alias in &paths[1..] {
                layout
                    .schema
                    .insert(format!("alias/{alias}"), vec![i as i64]);
            }
            let kind = if slot.counter {
                Kind::Counter
            } else {
                Kind::Float
            };
            layout
                .slots
                .push((format!("model/{}", paths[0]), slot.tensor, kind));
        }
        layout.schema.insert("gpu/layout".into(), flags);
        if let Plan::Graph(ops, _) | Plan::Chain(ops) = &net.plan {
            for (i, op) in ops.iter().enumerate() {
                let stream = match op {
                    Kernel::Dropout(d) => Some(d.checkpoint_stream()),
                    Kernel::Coding(c) => c.checkpoint_stream(),
                    Kernel::Recurrent(layer) => layer.op.checkpoint_stream(),
                    Kernel::RRelu(r) => Some(r.checkpoint_stream()),
                    Kernel::PoolNd(p) => p.checkpoint_stream(),
                    _ => None,
                };
                if let Some((buf, kind)) = stream {
                    // Shared stochastic nodes use one stream and separate backward scratch.
                    let key = format!("stream/{i}/{kind}");
                    if let Some(index) = layout.streams.iter().position(|(_, b)| b == buf) {
                        layout
                            .schema
                            .insert(format!("alias/{key}"), vec![index as i64]);
                    } else {
                        layout.streams.push((key, buf.clone()));
                    }
                }
            }
        }
        // Standalone Poisson/dropout graphs may own only an RNG stream.
        if layout.slots.is_empty() && layout.streams.is_empty() {
            return Err(invalid("GPU checkpoint requires tensors or RNG state"));
        }
        Ok(layout)
    }

    fn add_moments(&mut self, adam: &AdamState) -> Result<()> {
        let mut names = self.trainable.iter();
        for (m, v, max) in adam.moment_slots() {
            let name = names
                .next()
                .ok_or_else(|| invalid("unexpected Adam moment"))?;
            self.slots
                .push((format!("adam/first/{name}"), m.clone(), Kind::Float));
            self.slots
                .push((format!("adam/second/{name}"), v.clone(), Kind::Nonnegative));
            if let Some(max) = max {
                self.slots
                    .push((format!("adam/max/{name}"), max.clone(), Kind::Nonnegative));
            }
        }
        if names.next().is_some() {
            return Err(invalid("missing Adam moment"));
        }
        Ok(())
    }

    fn validate(&self, records: &Records) -> Result<()> {
        for (key, device, kind) in &self.slots {
            let t = records
                .get(key)
                .ok_or_else(|| invalid(format!("missing GPU tensor {key}")))?;
            let valid = match kind {
                Kind::Counter => {
                    t.dtype() == DType::I64
                        && t.shape().is_empty()
                        && (0..i64::MAX).contains(&t.data_i64()?[0])
                }
                _ => {
                    t.shape() == device.shape()
                        && t.cpu_read(
                            |v| {
                                v.iter().all(|&x| {
                                    x.is_finite() && (!matches!(kind, Kind::Nonnegative) || x >= 0.)
                                })
                            },
                            |_| false,
                        )?
                }
            };
            if !valid {
                return Err(invalid(format!("invalid GPU checkpoint tensor {key}")));
            }
            if let Some(name) = key.strip_prefix("adam/max/") {
                // The corresponding second moment was checked just before the maximum.
                let second = &records[&format!("adam/second/{name}")];
                if !t.cpu_read(
                    |max| second.cpu_read(|v| v.iter().zip(max).all(|(v, m)| v <= m), |_| false),
                    |_| Ok(false),
                )?? {
                    return Err(invalid(format!(
                        "AMSGrad maximum below second moment for {name}"
                    )));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn save(
        mut self,
        gpu: &Gpu,
        path: &Path,
        model: Option<&Accelerated<'_>>,
        adam: Option<&AdamState>,
        state: &GpuTrainingState,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        let mut records = Records::new();
        state.encode(
            &mut records,
            model.map(|m| m as &dyn EmaBinding),
            adam.is_some(),
            extras,
        )?;
        if let Some(adam) = adam {
            encode_adam(&mut records, adam.config(), adam.steps)?;
            self.add_moments(adam)?;
        }
        let refs = self
            .slots
            .iter()
            .map(|(_, tensor, _)| tensor)
            .collect::<Vec<_>>();
        for ((key, _, kind), value) in self.slots.iter().zip(gpu.download(&refs)?) {
            let value = if matches!(kind, Kind::Counter) {
                batch_norm::decode_count(&value)?
            } else {
                value
            };
            records.insert(key.clone(), value);
        }
        self.validate(&records)?;
        for (key, words) in self.schema {
            records.insert(key, integers(words)?);
        }
        if !self.streams.is_empty() {
            gpu.readback(
                8 * self.streams.len() as u64,
                |enc, buf| {
                    for (i, (_, stream)) in self.streams.iter().enumerate() {
                        enc.copy_buffer_to_buffer(stream, 0, buf, i as u64 * 8, 8);
                    }
                },
                |bytes| {
                    for ((key, _), &chunk) in self.streams.iter().zip(bytes.as_chunks::<8>().0) {
                        records.insert(key.clone(), integers(vec![i64::from_le_bytes(chunk)])?);
                    }
                    Ok(())
                },
            )?;
        }
        save_named_tensors(path, &records.into_iter().collect::<Vec<_>>())
    }

    // All copies to live buffers are deferred until every record and every
    // staging allocation succeeded. Previously compiled inference stays bound.
    fn apply(mut self, gpu: &Gpu, mut records: Records, adam: Option<&AdamState>) -> Result<()> {
        if let Some(adam) = adam {
            self.add_moments(adam)?;
        }
        for (key, expected) in &self.schema {
            let value = take(&mut records, key)?;
            if value.shape() != [expected.len()] || value.data_i64()? != *expected {
                return Err(invalid(format!("incompatible GPU layout {key}")));
            }
        }
        let mut streams = Vec::new();
        for (key, stream) in &self.streams {
            let [seed] = read_ints(&mut records, key)?;
            streams.push((stream, seed as u64));
        }
        self.validate(&records)?;
        if records.len() != self.slots.len() {
            return Err(invalid("unexpected GPU checkpoint tensors"));
        }
        gpu.record(|enc| {
            for (stream, seed) in streams {
                let src = gpu.init(&[seed as u32, (seed >> 32) as u32], Usage::COPY_SRC);
                enc.copy_buffer_to_buffer(&src, 0, stream, 0, 8);
            }
            for (key, dst, kind) in self.slots {
                let value = take(&mut records, &key)?;
                let src = if matches!(kind, Kind::Counter) {
                    batch_norm::upload_count(gpu, &value, true)?
                } else {
                    gpu.upload(&value)?
                };
                dst.copy_from(enc, &src.buffer);
            }
            Ok(())
        })
    }
}

pub(crate) fn read(path: &Path) -> Result<Records> {
    if SEGMENT.with_borrow(Option::is_some) {
        return Err(invalid("restore a checkpoint outside command capture"));
    }
    Ok(load_named_tensors(path)?.into_iter().collect())
}

impl Accelerated<'_> {
    /// Save a device training snapshot for SGD, including optional AMP and EMA.
    /// Use [AcceleratedAdam::save_checkpoint] when Adam moments are required.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, state: &GpuTrainingState) -> Result<()> {
        self.save_checkpoint_with_extras(path, state, &[])
    }

    /// Save named CPU tensors such as recurrent memory or an epoch permutation.
    /// Keys must be unique and nonempty. Their namespace is separate from weights.
    pub fn save_checkpoint_with_extras(
        &self,
        path: impl AsRef<Path>,
        state: &GpuTrainingState,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        self.save_training(path.as_ref(), state, None, extras)
    }

    /// Restore in place and return the checkpoint's training-loop state.
    /// This rejects Adam checkpoints. The CPU module is not changed.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> Result<GpuTrainingState> {
        Ok(self.load_checkpoint_checked(path, no_extras)?.0)
    }

    /// Restore device and training state, returning user tensors in name order.
    /// A checkpoint without user state returns an empty list.
    pub fn load_checkpoint_with_extras(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Vec<(String, Tensor)>)> {
        self.load_checkpoint_checked(path, Ok)
    }

    pub(crate) fn load_checkpoint_checked<T>(
        &mut self,
        path: impl AsRef<Path>,
        check: impl FnOnce(Extras) -> Result<T>,
    ) -> Result<(GpuTrainingState, T)> {
        let (state, _, checked) = self.load_training(path.as_ref(), false, check)?;
        Ok((state, checked))
    }

    pub(super) fn save_training(
        &self,
        path: &Path,
        state: &GpuTrainingState,
        adam: Option<&AdamState>,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        Layout::model(self)?.save(&self.gpu, path, Some(self), adam, state, extras)
    }

    pub(super) fn load_training<T>(
        &mut self,
        path: &Path,
        adam: bool,
        check: impl FnOnce(Extras) -> Result<T>,
    ) -> Result<(GpuTrainingState, Option<AdamState>, T)> {
        let mut records = read(path)?;
        let (state, checked) = GpuTrainingState::decode(&mut records, Some(self), adam, check)?;
        let layout = Layout::model(self)?;
        let optimizer = if adam {
            let (config, steps) = decode_adam(&mut records)?;
            let mut opt = self.new_adam_state(config)?;
            opt.steps = steps;
            Some(opt)
        } else {
            None
        };
        layout.apply(&self.gpu, records, optimizer.as_ref())?;
        Ok((state, optimizer, checked))
    }
}
