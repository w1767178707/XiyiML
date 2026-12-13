//! Detached observation of forward values and gradients from successful backward calls.
use crate::{
    DType, Error, Result, Tensor,
    func::FunctionalState,
    is_grad_enabled,
    nn::{self, Module},
    random::RngState,
};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    rc::Rc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capture {
    pub inputs: bool,
    pub outputs: bool,
    pub voltage: bool,
    pub grad_inputs: bool,
    pub grad_outputs: bool,
}
impl Default for Capture {
    fn default() -> Self {
        Self {
            inputs: true,
            outputs: true,
            voltage: true,
            grad_inputs: true,
            grad_outputs: true,
        }
    }
}
impl Capture {
    /// Summarize time-major spike output without storing tensor snapshots.
    pub const STATISTICS_ONLY: Self = Self {
        inputs: false,
        outputs: false,
        voltage: false,
        grad_inputs: false,
        grad_outputs: false,
    };
}

#[derive(Clone, Debug)]
pub struct SpikeStats {
    pub frames: usize,
    pub spikes: f64,
    pub per_frame: Vec<f64>,
    /// Mean count per lane per frame, including counts above one for substepped models.
    pub mean_rate: f64,
    pub active_fraction: f64,
    pub mean_voltage: Option<f64>,
}
impl SpikeStats {
    pub fn from_sequence(spikes: &Tensor, voltage: Option<&Tensor>) -> Result<Self> {
        Self::from_axis(spikes, voltage, 0)
    }
    /// Select axis 1 for the batch-first output of `SpikingLayer::sequence`.
    pub fn from_axis(spikes: &Tensor, voltage: Option<&Tensor>, time_axis: usize) -> Result<Self> {
        Self::measure(spikes, voltage, time_axis, false)
    }
    fn measure(
        spikes: &Tensor,
        voltage: Option<&Tensor>,
        time_axis: usize,
        signed: bool,
    ) -> Result<Self> {
        let dims = spikes.shape();
        if time_axis >= dims.len() || dims.contains(&0) {
            return Err(Error::InvalidShape(
                "expected nonempty spike counts and a valid time axis".into(),
            ));
        }
        let mean_voltage = if let Some(v) = voltage {
            let mut frame = dims.clone();
            frame.remove(time_axis);
            if !v.dtype().is_floating() || (v.shape() != dims && v.shape() != frame) {
                return Err(Error::InvalidShape(
                    "voltage must match the sequence or final frame".into(),
                ));
            }
            let mean = v.data().iter().sum::<f64>() / v.numel() as f64;
            if !mean.is_finite() {
                return Err(Error::InvalidArgument("nonfinite voltage statistic".into()));
            }
            Some(mean)
        } else {
            None
        };
        let frames = dims[time_axis];
        let width = dims[time_axis + 1..].iter().product();
        let mut per_frame = vec![0.; frames];
        let mut active = 0usize;
        let values = spikes.data();
        for (index, row) in values.chunks_exact(width).enumerate() {
            let total = &mut per_frame[index % frames];
            for &v in row {
                if !v.is_finite() || (!signed && v < 0.) || v.fract() != 0. {
                    return Err(Error::InvalidArgument(
                        "spike counts must be finite nonnegative integers".into(),
                    ));
                }
                active += usize::from(v != 0.);
                *total += v.abs();
            }
        }
        let spikes: f64 = per_frame.iter().sum();
        if !spikes.is_finite() {
            return Err(Error::InvalidArgument("spike total overflow".into()));
        }
        Ok(Self {
            frames,
            spikes,
            per_frame,
            mean_rate: spikes / values.len() as f64,
            active_fraction: active as f64 / values.len() as f64,
            mean_voltage,
        })
    }
}
#[derive(Clone, Debug, Default)]
pub struct Record {
    pub name: String,
    pub input: Option<Tensor>,
    pub output: Option<Tensor>,
    pub voltage: Option<Tensor>,
    /// Adjoints from a successful backward, in the corresponding activation dtype.
    pub grad_input: Option<Tensor>,
    pub grad_output: Option<Tensor>,
    pub statistics: Option<SpikeStats>,
    pub attributes: BTreeMap<String, Tensor>,
}
#[derive(Debug, Default)]
struct Entry {
    record: RefCell<Record>,
    pending: [RefCell<Option<Tensor>>; 2],
}
#[derive(Debug)]
struct Log {
    config: Capture,
    time_axis: Option<usize>,
    enabled: Cell<bool>,
    closed: Cell<bool>,
    capacity: usize,
    entries: RefCell<VecDeque<Rc<Entry>>>,
}

/// Clones share the same bounded history. Evicted entries cannot be repopulated by late backward calls.
#[derive(Clone, Debug)]
pub struct Monitor(Rc<Log>);

pub(super) struct Batch<'a> {
    monitor: &'a Monitor,
    pending: VecDeque<Rc<Entry>>,
}

pub(super) struct Sample {
    pub output: Tensor,
    pub voltage: Option<Tensor>,
    pub spikes: Option<Tensor>,
    pub attributes: BTreeMap<String, Tensor>,
}

impl Batch<'_> {
    pub(super) fn capture(
        &mut self,
        name: String,
        input: &Tensor,
        f: impl FnOnce(&Tensor) -> Result<Sample>,
    ) -> Result<Tensor> {
        let monitor = self.monitor;
        if !monitor.is_enabled() {
            return Ok(f(input)?.output);
        }
        let cfg = monitor.0.config;
        let entry = Rc::new(Entry::default());
        let value = cfg.inputs.then(|| input.detach().copy());
        let x = if cfg.grad_inputs {
            monitor.tap(&entry, input, 0)?
        } else {
            input.clone()
        };
        let Sample {
            output,
            voltage,
            spikes,
            attributes,
        } = f(&x)?;
        let statistics = match (monitor.0.time_axis, spikes) {
            (Some(_), Some(spikes)) => {
                Some(SpikeStats::measure(&spikes, voltage.as_ref(), 0, true)?)
            }
            (Some(axis), None) => Some(SpikeStats::from_axis(&output, voltage.as_ref(), axis)?),
            (None, _) => None,
        };
        let y = if cfg.grad_outputs {
            monitor.tap(&entry, &output, 1)?
        } else {
            output.clone()
        };
        *entry.record.borrow_mut() = Record {
            name,
            input: value,
            statistics,
            output: cfg.outputs.then(|| output.detach().copy()),
            voltage: voltage.filter(|_| cfg.voltage).map(|v| v.detach().copy()),
            attributes,
            ..Record::default()
        };
        if self.pending.len() == monitor.0.capacity {
            self.pending.pop_front();
        }
        self.pending.push_back(entry);
        Ok(y)
    }
    pub(super) fn commit(self) {
        if self.monitor.is_enabled() {
            for entry in self.pending {
                self.monitor.push(entry);
            }
        }
    }
}

impl Monitor {
    pub fn new(capacity: usize) -> Result<Self> {
        Self::with_capture(capacity, Capture::default())
    }
    pub fn with_capture(capacity: usize, config: Capture) -> Result<Self> {
        Self::build(
            capacity,
            config,
            (config == Capture::STATISTICS_ONLY).then_some(0),
        )
    }
    /// Summarize every captured spike sequence, optionally retaining values and gradients.
    pub fn with_spike_statistics(
        capacity: usize,
        config: Capture,
        time_axis: usize,
    ) -> Result<Self> {
        Self::build(capacity, config, Some(time_axis))
    }
    fn build(capacity: usize, config: Capture, time_axis: Option<usize>) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::InvalidArgument(
                "monitor capacity must be positive".into(),
            ));
        }
        Ok(Self(Rc::new(Log {
            config,
            time_axis,
            capacity,
            enabled: Cell::new(true),
            closed: Cell::new(false),
            entries: RefCell::new(VecDeque::new()),
        })))
    }
    pub fn enable(&self) {
        if !self.0.closed.get() {
            self.0.enabled.set(true);
        }
    }
    /// Permanently stop recording, retaining the existing history across clones.
    pub fn close(&self) {
        self.disable();
        self.0.closed.set(true);
    }
    pub fn is_closed(&self) -> bool {
        self.0.closed.get()
    }
    pub fn disable(&self) {
        self.0.enabled.set(false);
    }
    pub fn is_enabled(&self) -> bool {
        self.0.enabled.get()
    }
    pub fn len(&self) -> usize {
        self.0.entries.borrow().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn clear(&self) {
        self.0.entries.borrow_mut().clear();
    }
    pub fn records(&self) -> Vec<Record> {
        self.0
            .entries
            .borrow()
            .iter()
            .map(|e| e.record.borrow().clone())
            .collect()
    }
    pub fn get(&self, index: usize) -> Option<Record> {
        self.0
            .entries
            .borrow()
            .get(index)
            .map(|e| e.record.borrow().clone())
    }
    pub(super) fn batch(&self) -> Batch<'_> {
        Batch {
            monitor: self,
            pending: VecDeque::new(),
        }
    }
    pub fn named(&self, name: &str) -> Vec<Record> {
        self.0
            .entries
            .borrow()
            .iter()
            .filter(|e| e.record.borrow().name == name)
            .map(|e| e.record.borrow().clone())
            .collect()
    }
    pub fn wrap<M: Module>(&self, name: impl Into<String>, module: M) -> Monitored<M> {
        Monitored {
            module,
            name: name.into(),
            monitor: self.clone(),
        }
    }
    fn push(&self, entry: Rc<Entry>) {
        let mut entries = self.0.entries.borrow_mut();
        if entries.len() == self.0.capacity {
            entries.pop_front();
        }
        entries.push_back(entry);
    }
    /// Store a sequence and either its membrane trace or final voltage. Time defaults to axis 0.
    pub fn record_spikes(
        &self,
        name: impl Into<String>,
        spikes: &Tensor,
        voltage: Option<&Tensor>,
    ) -> Result<()> {
        if !self.is_enabled() {
            return Ok(());
        }
        let statistics = SpikeStats::from_axis(spikes, voltage, self.0.time_axis.unwrap_or(0))?;
        let cfg = self.0.config;
        let record = Record {
            name: name.into(),
            statistics: Some(statistics),
            output: cfg.outputs.then(|| spikes.detach().copy()),
            voltage: voltage.filter(|_| cfg.voltage).map(|v| v.detach().copy()),
            ..Record::default()
        };
        self.push(Rc::new(Entry {
            record: RefCell::new(record),
            ..Entry::default()
        }));
        Ok(())
    }
    /// Gradients are saved per invocation, before accumulation into shared parameters.
    pub fn capture(
        &self,
        name: impl Into<String>,
        input: &Tensor,
        f: impl FnOnce(&Tensor) -> Result<(Tensor, Option<Tensor>)>,
    ) -> Result<Tensor> {
        if !self.is_enabled() {
            return Ok(f(input)?.0);
        }
        let mut batch = self.batch();
        let y = batch.capture(name.into(), input, |x| {
            let (output, voltage) = f(x)?;
            Ok(Sample {
                output,
                voltage,
                spikes: None,
                attributes: BTreeMap::new(),
            })
        })?;
        batch.commit();
        Ok(y)
    }
    fn tap(&self, entry: &Rc<Entry>, value: &Tensor, index: usize) -> Result<Tensor> {
        if !is_grad_enabled() || !value.requires_grad() {
            return Ok(value.clone());
        }
        let signal = Tensor::full(&[], 0., value.dtype())?;
        signal.set_requires_grad(true)?;
        let log = Rc::downgrade(&self.0);
        let target = Rc::downgrade(entry);
        // Only a successful backward commits the pending gradient. Pure VJPs never fire the hook.
        signal.register_post_accumulate_grad_hook(move || {
            if let Some(target) = target.upgrade() {
                let gradient = target.pending[index].take();
                if log.upgrade().is_some_and(|s| s.enabled.get()) {
                    let mut record = target.record.borrow_mut();
                    if index == 0 {
                        record.grad_input = gradient;
                    } else {
                        record.grad_output = gradient;
                    }
                }
            }
        })?;
        let target = Rc::downgrade(entry);
        let dims = value.shape();
        let dtype = value.dtype();
        Tensor::operation_with_graph(
            value.data(),
            dims.clone(),
            vec![value.clone(), signal],
            move |g| {
                if let Some(e) = target.upgrade() {
                    e.pending[index].replace(Some(Tensor::new_with_dtype(
                        g.to_vec(),
                        dims.clone(),
                        dtype,
                    )?));
                }
                Ok(vec![g.to_vec(), vec![0.]])
            },
            |g| Ok(vec![g.clone(), Tensor::full(&[], 0., g.dtype())?]),
        )
    }
}

#[derive(Debug)]
pub struct Monitored<M> {
    pub module: M,
    name: String,
    monitor: Monitor,
}
impl<M: Module> Module for Monitored<M> {
    fn visit_step_children(&mut self, visit: &mut dyn FnMut(&mut dyn Module)) {
        visit(&mut self.module)
    }
    fn temporal_memory(&self) -> Option<&dyn nn::TemporalMemory> {
        self.module.temporal_memory()
    }
    fn set_step_mode(&mut self, mode: nn::StepMode) {
        self.module.set_step_mode(mode)
    }
    fn step_mode(&self) -> Option<nn::StepMode> {
        self.module.step_mode()
    }
    fn forward_frames_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.module.forward_frames_with_state(x, s)
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.monitor
            .capture(&self.name, x, |v| Ok((self.module.forward(v)?, None)))
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.module.forward_with_state(x, s)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.module.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.module.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.module.named_buffers()
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.module.named_children()
    }
    fn validate_initialized(&self) -> Result<()> {
        self.module.validate_initialized()
    }
    fn apply_dtype_preference(&self, d: DType) -> Result<()> {
        self.module.apply_dtype_preference(d)
    }
    fn validate_state_dict(&self, s: &BTreeMap<String, Tensor>) -> Result<()> {
        self.module.validate_state_dict(s)
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.module.rng_states()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.module.load_rng_states(s)
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.module.named_mode_states()
    }
    fn load_mode_states(&mut self, s: &[(String, bool)]) -> Result<()> {
        self.module.load_mode_states(s)
    }
    fn train(&mut self) {
        self.module.train()
    }
    fn eval(&mut self) {
        self.module.eval()
    }
    fn is_training(&self) -> bool {
        self.module.is_training()
    }
    fn training_process_group(&self) -> Option<&nn::CpuProcessGroup> {
        self.module.training_process_group()
    }
    fn synchronize_training_gradients(&self) -> Result<()> {
        self.module.synchronize_training_gradients()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hooks_do_not_retain_observations_or_monitors() -> Result<()> {
        let m = Monitor::new(1)?;
        let x = Tensor::parameter(vec![1.], [])?;
        let y = m.capture("x", &x, |t| Ok((t.square()?, None)))?;
        let weak = Rc::downgrade(m.0.entries.borrow().front().unwrap());
        let log = Rc::downgrade(&m.0);
        m.clear();
        assert!(weak.upgrade().is_none());
        drop(m);
        assert!(log.upgrade().is_none());
        y.backward()?;
        assert_eq!(x.grad().unwrap(), [2.]);
        Ok(())
    }
}
