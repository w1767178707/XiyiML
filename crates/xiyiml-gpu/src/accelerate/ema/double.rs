//! F64 EMA shares the public state and checkpoint format with F32. A normal
//! F64 SGD/Adam step may replace weight buffers, so resolve those handles at
//! each update. The average itself never aliases the live graph.
use super::*;
use crate::{
    GpuTensor64 as V,
    cable::{CableTensor, Model64},
};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, PartialEq, Eq)]
enum Names {
    Parameter(Vec<String>),
    Running([Vec<String>; 3]),
}

#[derive(Debug)]
struct Source {
    gpu: Gpu,
    weights: Arc<Mutex<Vec<Buffer>>>,
    running: Vec<Buffer>,
    slots: Vec<(Names, Vec<usize>)>,
}

impl Source {
    fn model(model: &Model64<'_>) -> Result<Self> {
        model.check_flags()?;
        let mut aliases = HashMap::<usize, Vec<String>>::new();
        let mut seen = HashSet::new();
        let module = model.source();
        for (kind, items) in [
            ("parameter", module.named_parameters()),
            ("buffer", module.named_buffers()),
        ] {
            for (name, host) in items {
                let path = format!("{kind}/{name}");
                if !seen.insert(path.clone()) {
                    return Err(invalid(format!("duplicate F64 EMA name {path}")));
                }
                aliases.entry(host.id()).or_default().push(path);
            }
        }
        let mut take = |id| {
            let mut paths = aliases
                .remove(&id)
                .ok_or_else(|| invalid("unregistered F64 EMA tensor"))?;
            paths.sort_unstable();
            Ok::<_, xiyiml::Error>(paths)
        };
        let mut slots = Vec::new();
        for (host, live) in model.parameter_tensors().iter().zip(model.weights()) {
            if host.dtype() != DType::F64 || host.shape() != live.shape() {
                return Err(invalid("incompatible F64 EMA parameter"));
            }
            slots.push((Names::Parameter(take(host.id())?), live.shape().to_vec()));
        }
        let mut running = Vec::new();
        for ([mean, variance, counter], live) in model.ema_buffers() {
            let names = Names::Running([take(mean)?, take(variance)?, take(counter)?]);
            slots.push((names, live.shape().to_vec()));
            running.push(live.buffer().clone());
        }
        if slots.is_empty() || !aliases.is_empty() {
            return Err(invalid("expected a nonempty, fully registered F64 model"));
        }
        Ok(Self {
            gpu: model.gpu().clone(),
            weights: model.ema_weights(),
            running,
            slots,
        })
    }

    fn list<T: CableTensor>(items: &[T]) -> Result<Self> {
        if !T::DOUBLE || items.is_empty() {
            return Err(invalid("expected a nonempty list of F64 tensors"));
        }
        let gpu = items[0].gpu();
        let mut weights = Vec::with_capacity(items.len());
        let mut slots = Vec::with_capacity(items.len());
        for (i, t) in items.iter().enumerate() {
            t.check(gpu)?;
            if t.token_info().is_some()
                || !t
                    .buffer()
                    .usage()
                    .contains(Usage::COPY_SRC | Usage::COPY_DST)
            {
                return Err(invalid(
                    "F64 EMA requires distinct writable floating tensors",
                ));
            }
            weights.push(t.buffer().clone());
            slots.push((
                Names::Parameter(vec![format!("parameter/{i}")]),
                t.shape().to_vec(),
            ));
        }
        let mut ordered: Vec<_> = weights.iter().collect();
        ordered.sort_unstable();
        if ordered.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(invalid("shared storage in F64 EMA tensor list"));
        }
        Ok(Self {
            gpu: gpu.clone(),
            weights: Arc::new(Mutex::new(weights)),
            running: Vec::new(),
            slots,
        })
    }

    fn handles(&self) -> Vec<Buffer> {
        let weights = self
            .weights
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        weights.iter().chain(&self.running).cloned().collect()
    }

    fn matching(&self, other: &Self, bound: bool) -> Result<()> {
        if !Arc::ptr_eq(&self.gpu.0, &other.gpu.0)
            || self.slots != other.slots
            || (bound && self.handles() != other.handles())
        {
            return Err(invalid(
                "F64 EMA names, shapes, sharing or device binding differ",
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Double {
    source: Source,
    average: Vec<V>,
    program: OnceLock<[ComputePipeline; 1]>,
    // Reuse bindings for in-place optimizers. Only changed handles need rebinding.
    bindings: Vec<Option<(Buffer, Dispatch)>>,
}

impl Double {
    pub(super) fn update(
        &mut self,
        gpu: &Gpu,
        enc: &mut CommandEncoder,
        decay: f64,
        use_buffers: bool,
    ) -> Result<()> {
        let [lo, hi] = bytemuck::cast::<f64, [u32; 2]>(decay);
        let [in_lo, in_hi] = bytemuck::cast::<f64, [u32; 2]>(1. - decay);
        let handles = self.source.handles();
        if handles.len() != self.average.len() {
            return Err(invalid(
                "call update_f64 with the runner after direct HH layer access",
            ));
        }
        for (((src, dst), (names, _)), binding) in handles
            .iter()
            .zip(&self.average)
            .zip(&self.source.slots)
            .zip(&mut self.bindings)
        {
            let stats = matches!(names, Names::Running(_));
            if decay == 0. || (stats && !use_buffers) {
                enc.copy_buffer_to_buffer(src, 0, dst.buffer(), 0, src.size());
            } else if decay < 1. || stats {
                if let Some((bound, dispatch)) = binding
                    && bound == src
                {
                    dispatch.encode(enc);
                    continue;
                }
                let kernel = gpu.cached_program(
                    &self.program,
                    ["update"],
                    &[],
                    include_str!("double.wgsl"),
                )?;
                let n = dst.numel() as u32;
                let smooth = if stats { n - 2 } else { n };
                let groups = n.div_ceil(256);
                let dispatch = gpu.prepare(
                    &kernel[0],
                    &[n, smooth, lo, hi, in_lo, in_hi, 0, 0],
                    &[src, dst.buffer()],
                    [groups.min(65535), groups.div_ceil(65535)],
                )?;
                dispatch.encode(enc);
                *binding = Some((src.clone(), dispatch));
            }
        }
        Ok(())
    }

    pub(super) fn download(&self, gpu: &Gpu) -> Result<Vec<(String, Tensor)>> {
        let tensors = gpu.download_f64(&self.average.iter().collect::<Vec<_>>())?;
        let mut out = Vec::new();
        let mut push = |paths: &[String], t: Tensor| {
            out.extend(paths.iter().map(|p| (p.clone(), t.clone())));
        };
        for ((names, _), value) in self.source.slots.iter().zip(tensors) {
            match names {
                Names::Parameter(paths) => push(paths, value),
                Names::Running([mean, variance, counter]) => {
                    let data = value.data();
                    let c = data.len() / 2 - 1;
                    let digits = &data[2 * c..];
                    if digits
                        .iter()
                        .any(|&v| !(0.0..=u32::MAX as f64).contains(&v) || v.fract() != 0.)
                        || digits[1] > i32::MAX as f64
                    {
                        return Err(invalid("invalid F64 EMA batch counter"));
                    }
                    let count = ((digits[1] as i64) << 32) | digits[0] as i64;
                    push(mean, Tensor::new(data[..c].to_vec(), vec![c])?);
                    push(variance, Tensor::new(data[c..2 * c].to_vec(), vec![c])?);
                    push(counter, Tensor::from_i64(vec![count], vec![])?);
                }
            }
        }
        Ok(out)
    }

    fn copy_to(&self, target: Source) -> Result<()> {
        self.source.matching(&target, false)?;
        target.gpu.record(|enc| {
            for (dst, src) in target.handles().iter().zip(&self.average) {
                enc.copy_buffer_to_buffer(src.buffer(), 0, dst, 0, dst.size());
            }
            Ok(())
        })
    }
}

impl GpuEma {
    pub(super) fn double(&self) -> Result<&Double> {
        match &self.storage {
            Storage::Double(v) => Ok(v),
            Storage::Single(_) => Err(invalid("expected F64 EMA")),
        }
    }

    fn build_double(
        source: Source,
        average: Vec<V>,
        count: u64,
        decay: f64,
        use_buffers: bool,
    ) -> Self {
        Self {
            gpu: source.gpu.clone(),
            storage: Storage::Double(Box::new(Double {
                source,
                bindings: vec![None; average.len()],
                average,
                program: OnceLock::new(),
            })),
            count,
            decay,
            use_buffers,
        }
    }

    fn snapshot_double(source: Source, decay: f64, use_buffers: bool) -> Result<Self> {
        if !(0.0..=1.0).contains(&decay) {
            return Err(invalid("EMA decay must be in [0,1]"));
        }
        let average = source.gpu.record(|enc| {
            source
                .slots
                .iter()
                .zip(source.handles())
                .map(|((_, shape), src)| {
                    let dst = V::allocate(&source.gpu, shape)?;
                    enc.copy_buffer_to_buffer(&src, 0, dst.buffer(), 0, src.size());
                    Ok(dst)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(Self::build_double(source, average, 1, decay, use_buffers))
    }

    fn resume_double(source: Source, cpu: ModelAverager) -> Result<Self> {
        let AveragingStrategy::Exponential { decay } = cpu.strategy() else {
            return Err(invalid("expected exponential averaging state"));
        };
        let mut records = cpu.state_dict()?.into_iter().collect::<BTreeMap<_, _>>();
        let mut take = |paths: &[String], shape: &[usize], dtype: DType| -> Result<Tensor> {
            let mut value: Option<Tensor> = None;
            for path in paths {
                let t = records
                    .remove(path)
                    .ok_or_else(|| invalid(format!("missing EMA value {path}")))?;
                if t.shape() != shape || t.dtype() != dtype {
                    return Err(invalid(format!("invalid F64 EMA tensor {path}")));
                }
                if let Some(first) = &value {
                    let same = if dtype == DType::I64 {
                        first.data_i64()? == t.data_i64()?
                    } else {
                        first
                            .data()
                            .into_iter()
                            .map(f64::to_bits)
                            .eq(t.data().into_iter().map(f64::to_bits))
                    };
                    if !same {
                        return Err(invalid(format!("conflicting shared EMA value {path}")));
                    }
                } else {
                    value = Some(t);
                }
            }
            value.ok_or_else(|| invalid("unnamed EMA tensor"))
        };
        let mut average = Vec::with_capacity(source.slots.len());
        for (names, shape) in &source.slots {
            let t = match names {
                Names::Parameter(paths) => take(paths, shape, DType::F64)?,
                Names::Running([mean, variance, counter]) => {
                    let c = shape[0] / 2 - 1;
                    let mut values = take(mean, &[c], DType::F64)?.data();
                    let variance = take(variance, &[c], DType::F64)?.data();
                    let count = take(counter, &[], DType::I64)?.data_i64()?[0];
                    if variance.iter().any(|&v| v < 0.) || count < 0 {
                        return Err(invalid("invalid F64 EMA running statistics"));
                    }
                    values.extend(variance);
                    values.extend([(count as u32) as f64, (count >> 32) as f64]);
                    Tensor::new(values, shape.clone())?
                }
            };
            average.push(source.gpu.upload_f64(&t)?);
        }
        if records.len() != 2 || cpu.num_averaged() == 0 {
            return Err(invalid("incompatible F64 EMA checkpoint"));
        }
        Ok(Self::build_double(
            source,
            average,
            cpu.num_averaged(),
            decay,
            cpu.use_buffers(),
        ))
    }

    /// Start from an F64 GPU model, including frozen parameters. Optionally
    /// average running statistics. Integer counters always follow the model.
    pub fn new_f64(model: &ModelRunner<'_>, decay: f64, use_buffers: bool) -> Result<Self> {
        Self::snapshot_double(Source::model(model.double_graph()?)?, decay, use_buffers)
    }

    /// Bind distinct writable F64 tensors by position. Updates observe in-place
    /// edits. Keep this order when restoring a tensor-list checkpoint.
    pub fn from_tensors_f64(items: &[V], decay: f64) -> Result<Self> {
        Self::snapshot_double(Source::list(items)?, decay, false)
    }

    /// Restore an F64 model average without modifying live model weights.
    pub fn load_f64(model: &ModelRunner<'_>, path: impl AsRef<Path>) -> Result<Self> {
        Self::resume_double(
            Source::model(model.double_graph()?)?,
            ModelAverager::load(path)?,
        )
    }

    /// Restore a positional average without modifying the supplied tensors.
    pub fn load_tensors_f64(items: &[V], path: impl AsRef<Path>) -> Result<Self> {
        Self::resume_double(Source::list(items)?, ModelAverager::load(path)?)
    }

    /// Check the bound model and resolve any buffers replaced by direct
    /// access through [ModelRunner::hh_f64] before taking the next sample.
    /// For ordinary runner steps [GpuEma::update] is sufficient.
    pub fn update_f64(&mut self, model: &ModelRunner<'_>) -> Result<()> {
        model.double_graph()?.validate_ema(self)?;
        self.update()
    }

    /// Overwrite the F64 model in place, preserving optimizer bindings.
    pub fn copy_to_f64(&self, model: &mut ModelRunner<'_>) -> Result<()> {
        self.double()?
            .copy_to(Source::model(model.double_graph()?)?)
    }

    /// Copy to matching F64 tensors, preserving their storage identities.
    pub fn copy_to_tensors_f64(&self, items: &[V]) -> Result<()> {
        self.double()?.copy_to(Source::list(items)?)
    }

    /// Temporarily evaluate with averaged F64 weights and statistics.
    /// Restore all original values on success, error, or unwinding.
    pub fn with_weights_f64<T>(
        &self,
        model: &ModelRunner<'_>,
        run: impl FnOnce(&ModelRunner<'_>) -> Result<T>,
    ) -> Result<T> {
        let average = self.double()?;
        let target = Source::model(model.double_graph()?)?;
        average.source.matching(&target, false)?;
        let (apply, undo) = self.gpu.capture(|| {
            self.gpu.record(|enc| {
                let mut undo = CommandEncoder::new(&self.gpu);
                for (dst, src) in target.handles().iter().zip(&average.average) {
                    let tmp = V::allocate(&self.gpu, src.shape())?;
                    enc.copy_buffer_to_buffer(dst, 0, tmp.buffer(), 0, dst.size());
                    enc.copy_buffer_to_buffer(src.buffer(), 0, dst, 0, dst.size());
                    undo.copy_buffer_to_buffer(tmp.buffer(), 0, dst, 0, dst.size());
                }
                Ok(undo)
            })
        })?;
        self.gpu.submit(apply);
        let _restore = Restore(&self.gpu, Some(undo));
        run(model)
    }
}

impl ModelRunner<'_> {
    /// Average F64 model parameters and copy the most recent running statistics.
    pub fn ema_f64(&self, decay: f64) -> Result<GpuEma> {
        GpuEma::new_f64(self, decay, false)
    }
}

impl EmaBinding for Model64<'_> {
    fn validate_ema(&self, average: &GpuEma) -> Result<()> {
        average
            .double()?
            .source
            .matching(&Source::model(self)?, true)
    }

    fn restore_ema(&self, state: ModelAverager) -> Result<GpuEma> {
        GpuEma::resume_double(Source::model(self)?, state)
    }
}

impl<T: CableTensor> EmaBinding for GpuOptimizer<T> {
    fn validate_ema(&self, average: &GpuEma) -> Result<()> {
        average
            .double()?
            .source
            .matching(&Source::list(&self.parameters)?, true)
    }

    fn restore_ema(&self, state: ModelAverager) -> Result<GpuEma> {
        GpuEma::resume_double(Source::list(&self.parameters)?, state)
    }
}
