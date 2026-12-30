use super::*;
mod double;

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::Path,
};
use xiyiml::{
    DType,
    train::{AveragingStrategy, ModelAverager},
};

pub(crate) trait EmaBinding {
    fn validate_ema(&self, average: &GpuEma) -> Result<()>;
    fn restore_ema(&self, state: ModelAverager) -> Result<GpuEma>;
}

impl EmaBinding for Accelerated<'_> {
    fn validate_ema(&self, average: &GpuEma) -> Result<()> {
        average.check_binding(self)
    }
    fn restore_ema(&self, state: ModelAverager) -> Result<GpuEma> {
        GpuEma::from_cpu(self, state)
    }
}

/// Device-resident exponential moving average, including frozen parameters.
/// Create one with [Accelerated::ema] for F32 or [ModelRunner::ema_f64] for
/// F64. No model borrow is held, so Adam can keep using the same model.
/// An explicit list of F64 buffers can use [Self::from_tensors_f64].
///
/// ```no_run
/// # use xiyiml_gpu::{Accelerated, GpuTensor, Target};
/// # fn example(net: &mut Accelerated<'_>, x: &GpuTensor, y: &GpuTensor) -> xiyiml::Result<()> {
/// let mut ema = net.ema(0.999)?;
/// let mut adam = net.adam(Default::default())?;
/// adam.step(x, Target::Mse(y))?;
/// ema.update()?;
/// let prediction = ema.with_weights(adam.model(), |m| m.forward(x))?;
/// ema.save("ema.safetensors")?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct GpuEma {
    gpu: Gpu,
    storage: Storage,
    count: u64,
    decay: f64,
    use_buffers: bool,
}

#[derive(Debug)]
enum Storage {
    Single(Single),
    Double(Box<double::Double>),
}
#[derive(Debug)]
struct Single {
    bound: Vec<Buffer>,
    average: Slots,
    update: Program,
}

#[derive(Debug)]
pub(super) struct Slot {
    pub(super) tensor: GpuTensor,
    pub(super) counter: bool,
}
// Each key contains every registered path of one tensor in sorted order.
// Reused layers get one device snapshot, update and restore per tensor.
pub(super) type Slots = BTreeMap<Vec<String>, Slot>;

// A graph may traverse parameters in a different order from its source
// module. Match by identity before using names for portable checkpoints.
pub(super) fn registered_slots(net: &Accelerated<'_>) -> Result<Slots> {
    let mut tensors = HashMap::new();
    match &net.plan {
        Plan::Mlp { layers, model } => {
            for (layer, (weight, bias)) in layers.iter().zip(model.parameter_pairs()) {
                tensors.insert(layer.weight.id(), weight);
                if let (Some(b), Some(g)) = (&layer.bias, bias) {
                    tensors.insert(b.id(), g);
                }
            }
        }
        Plan::Chain(ops) | Plan::Graph(ops, _) => {
            training::first_trainable(ops, &net.params)?;
            tensors.extend(
                net.params
                    .iter()
                    .flatten()
                    .map(Tensor::id)
                    .zip(ops.iter().flat_map(Kernel::parameters)),
            );
            for op in ops {
                let running = match op {
                    Kernel::ChannelNorm(layer) => &layer.running,
                    Kernel::BatchNorm(layer) => &layer.running,
                    Kernel::TemporalNorm(layer) => &layer.running,
                    _ => continue,
                };
                tensors.extend(running.iter().map(|(h, d)| (h.id(), d)));
            }
        }
    }
    let mut state = Slots::new();
    for (kind, items) in [
        ("parameter", net.source.named_parameters()),
        ("buffer", net.source.named_buffers()),
    ] {
        let mut seen = HashSet::new();
        let mut groups = HashMap::<usize, (Tensor, Vec<String>)>::new();
        for (name, host) in items {
            if !seen.insert(name.clone()) {
                return Err(invalid(format!("duplicate GPU tensor name {kind}/{name}")));
            }
            let (_, names) = groups
                .entry(host.id())
                .or_insert_with(|| (host, Vec::new()));
            names.push(format!("{kind}/{name}"));
        }
        for (id, (host, mut names)) in groups {
            names.sort_unstable();
            let value = tensors
                .remove(&id)
                .ok_or_else(|| invalid(format!("missing GPU tensor {}", names[0])))?;
            let counter = host.dtype() == DType::I64;
            if (counter && (value.shape() != [5] || !host.shape().is_empty()))
                || (!counter && (host.dtype() != DType::F32 || host.shape() != value.shape()))
            {
                return Err(invalid("incompatible GPU tensor"));
            }
            state.insert(
                names,
                Slot {
                    tensor: value.clone(),
                    counter,
                },
            );
        }
    }
    if !tensors.is_empty() {
        return Err(invalid("expected a fully registered GPU model"));
    }
    Ok(state)
}

// EMA and weight rebinding require tensors even for stochastic models.
pub(super) fn slots(net: &Accelerated<'_>) -> Result<Slots> {
    let state = registered_slots(net)?;
    if state.is_empty() {
        return Err(invalid("expected a nonempty, fully registered GPU model"));
    }
    Ok(state)
}

struct Restore<'a>(&'a Gpu, Option<CommandEncoder>);
impl Drop for Restore<'_> {
    fn drop(&mut self) {
        if let Some(enc) = self.1.take() {
            self.0.submit(enc);
        }
    }
}

impl Accelerated<'_> {
    /// Start at the current weights. Each update copies the latest running
    /// statistics. See [GpuEma::new] to average floating buffers as well.
    pub fn ema(&self, decay: f64) -> Result<GpuEma> {
        GpuEma::new(self, decay, false)
    }
}

impl GpuEma {
    /// The initial snapshot counts as one sample, just like the first call to
    /// CPU ModelAverager::update. Integer counters are always copied exactly.
    pub fn new(model: &Accelerated<'_>, decay: f64, use_buffers: bool) -> Result<Self> {
        if !(0.0..=1.0).contains(&decay) {
            return Err(invalid("EMA decay must be in [0,1]"));
        }
        let gpu = &model.gpu;
        let source = slots(model)?;
        let mut average = Slots::new();
        let (update, ()) = gpu.trace(|| {
            gpu.record(|enc| {
                for (names, slot) in &source {
                    let src = &slot.tensor;
                    let dst = gpu.allocate(src.shape())?;
                    let smooth =
                        !slot.counter && (use_buffers || names[0].starts_with("parameter/"));
                    if !smooth || decay == 0. {
                        dst.copy_from(enc, &src.buffer);
                    } else if decay < 1. {
                        let count = src.numel() as u32;
                        let groups = count.div_ceil(256);
                        gpu.dispatch(
                            enc,
                            &gpu.0.ema,
                            &[
                                count,
                                (decay as f32).to_bits(),
                                ((1. - decay) as f32).to_bits(),
                            ],
                            &[&src.buffer, &dst.buffer],
                            [groups.min(65535), groups.div_ceil(65535)],
                        )?;
                    }
                    average.insert(
                        names.clone(),
                        Slot {
                            tensor: dst,
                            counter: slot.counter,
                        },
                    );
                }
                Ok(())
            })
        })?;
        gpu.record(|enc| {
            for (dst, src) in average.values().zip(source.values()) {
                dst.tensor.copy_from(enc, &src.tensor.buffer);
            }
            Ok(())
        })?;
        Ok(Self {
            gpu: gpu.clone(),
            storage: Storage::Single(Single {
                bound: source
                    .values()
                    .map(|s| (*s.tensor.buffer).clone())
                    .collect(),
                average,
                update,
            }),
            count: 1,
            decay,
            use_buffers,
        })
    }

    fn single(&self) -> Result<&Single> {
        match &self.storage {
            Storage::Single(v) => Ok(v),
            Storage::Double(_) => Err(invalid("expected F32 model EMA")),
        }
    }

    /// Whether all averaged parameters use double precision storage and arithmetic.
    pub fn is_f64(&self) -> bool {
        matches!(self.storage, Storage::Double(_))
    }

    pub fn num_averaged(&self) -> u64 {
        self.count
    }

    pub(super) fn check_binding(&self, model: &Accelerated<'_>) -> Result<()> {
        if self
            .single()?
            .bound
            .iter()
            .zip(self.matching(model)?.values())
            .any(|(bound, live)| *bound != live.tensor.buffer)
        {
            return Err(invalid("EMA is bound to another model"));
        }
        Ok(())
    }

    /// Call once after each successful optimizer step. One GPU submission,
    /// without a host wait or weight transfer.
    pub fn update(&mut self) -> Result<()> {
        let next = self
            .count
            .checked_add(1)
            .ok_or_else(|| invalid("EMA count overflow"))?;
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("update EMA outside GPU command capture"));
        }
        self.gpu.record(|enc| {
            match &mut self.storage {
                Storage::Single(v) => v.update.encode(enc),
                Storage::Double(v) => v.update(&self.gpu, enc, self.decay, self.use_buffers)?,
            }
            Ok(())
        })?;
        self.count = next;
        Ok(())
    }

    fn matching(&self, model: &Accelerated<'_>) -> Result<Slots> {
        let target = slots(model)?;
        let average = &self.single()?.average;
        if !Arc::ptr_eq(&self.gpu.0, &model.gpu.0)
            || average.len() != target.len()
            || average.iter().any(|(names, s)| {
                target
                    .get(names)
                    .is_none_or(|t| s.tensor.shape() != t.tensor.shape() || s.counter != t.counter)
            })
        {
            return Err(invalid(
                "EMA needs matching names, sharing, shapes and GPU context",
            ));
        }
        Ok(target)
    }

    /// Replace the target's weights in place, preserving all optimizer bindings.
    pub fn copy_to(&self, model: &mut Accelerated<'_>) -> Result<()> {
        let target = self.matching(model)?;
        self.gpu.record(|enc| {
            for (dst, src) in target.values().zip(self.single()?.average.values()) {
                dst.tensor.copy_from(enc, &src.tensor.buffer);
            }
            Ok(())
        })
    }

    /// Evaluate with averaged weights. Restore weights and running statistics
    /// on normal return, error or unwinding. Does not alter training mode or RNG.
    pub fn with_weights<T>(
        &self,
        model: &Accelerated<'_>,
        run: impl FnOnce(&Accelerated<'_>) -> Result<T>,
    ) -> Result<T> {
        let target = self.matching(model)?;
        let (apply, undo) = self.gpu.capture(|| {
            self.gpu.record(|enc| {
                let mut undo = CommandEncoder::new(&self.gpu);
                for (live, avg) in target.values().zip(self.single()?.average.values()) {
                    let tmp = self.gpu.allocate(live.tensor.shape())?;
                    tmp.copy_from(enc, &live.tensor.buffer);
                    live.tensor.copy_from(enc, &avg.tensor.buffer);
                    live.tensor.copy_from(&mut undo, &tmp.buffer);
                }
                Ok(undo)
            })
        })?;
        self.gpu.submit(apply);
        let _restore = Restore(&self.gpu, Some(undo));
        run(model)
    }

    fn download(&self) -> Result<Vec<(String, Tensor)>> {
        let Storage::Single(v) = &self.storage else {
            return self.double()?.download(&self.gpu);
        };
        let refs = v.average.values().map(|s| &s.tensor).collect::<Vec<_>>();
        let mut state = Vec::new();
        for ((names, slot), value) in v.average.iter().zip(self.gpu.download(&refs)?) {
            let tensor = if slot.counter {
                batch_norm::decode_count(&value)?
            } else {
                value
            };
            state.extend(names.iter().map(|name| (name.clone(), tensor.clone())));
        }
        Ok(state)
    }

    /// Export model weights for `checkpoint::load_model` without replacing
    /// the live weights or changing the host model.
    pub fn save_weights(&self, path: impl AsRef<Path>) -> Result<()> {
        use xiyiml::checkpoint::{WeightFormat, save_named_tensors};
        let mut weights = self.download()?;
        if WeightFormat::for_path(&path) == WeightFormat::SafeTensors {
            for (name, _) in &mut weights {
                if let Some((_, key)) = name.split_once('/') {
                    *name = key.to_owned();
                }
            }
        }
        save_named_tensors(path, &weights)
    }

    /// Download a CPU-compatible EMA checkpoint without mutating the CPU model.
    pub fn to_cpu(&self) -> Result<ModelAverager> {
        let mut state = self.download()?;
        state.push((
            "averager/count".into(),
            Tensor::from_i64(
                vec![self.count as u32 as i64, (self.count >> 32) as i64],
                vec![2],
            )?,
        ));
        state.push((
            "averager/config".into(),
            Tensor::new(vec![1., self.decay, f64::from(self.use_buffers)], vec![3])?,
        ));
        ModelAverager::from_state_dict(state)
    }

    /// Save the EMA state, including decay and sample count, for resuming.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.to_cpu()?.save(path)
    }

    /// Resume a CPU or GPU EMA checkpoint and bind future updates to model.
    /// All paths to a shared tensor must contain the same value.
    /// The live model weights are unchanged until an explicit copy_to.
    pub fn load(model: &Accelerated<'_>, path: impl AsRef<Path>) -> Result<Self> {
        Self::from_cpu(model, ModelAverager::load(path)?)
    }

    pub(super) fn from_cpu(model: &Accelerated<'_>, cpu: ModelAverager) -> Result<Self> {
        let AveragingStrategy::Exponential { decay } = cpu.strategy() else {
            return Err(invalid("expected exponential averaging state"));
        };
        let mut state = cpu.state_dict()?.into_iter().collect::<BTreeMap<_, _>>();
        let mut out = Self::new(model, decay, cpu.use_buffers())?;
        let average = &out.single()?.average;
        let paths = average.keys().map(Vec::len).sum::<usize>();
        if cpu.num_averaged() == 0 || state.len() != paths + 2 {
            return Err(invalid("incompatible GPU EMA checkpoint"));
        }
        for (names, slot) in average {
            let name = &names[0];
            let value = state
                .remove(name)
                .ok_or_else(|| invalid(format!("missing EMA value {name}")))?;
            for alias in &names[1..] {
                let other = state
                    .remove(alias)
                    .ok_or_else(|| invalid(format!("missing EMA value {alias}")))?;
                let same = value.shape() == other.shape()
                    && if slot.counter {
                        value.data_i64()? == other.data_i64()?
                    } else {
                        value.data_f32_bits()? == other.data_f32_bits()?
                    };
                if !same {
                    return Err(invalid(format!(
                        "conflicting shared EMA values {name} and {alias}"
                    )));
                }
            }
            if slot.counter {
                let src = batch_norm::upload_count(&out.gpu, &value, false)?;
                out.gpu.record(|enc| {
                    slot.tensor.copy_from(enc, &src.buffer);
                    Ok(())
                })?;
            } else {
                slot.tensor.write_slot(&value)?;
            }
        }
        out.count = cpu.num_averaged();
        Ok(out)
    }
}
