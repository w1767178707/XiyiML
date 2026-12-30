use super::*;
use crate::cable::{Model64, Prediction64};
mod amp;
mod autograd;
mod control_flow;
mod grouped;
mod higher;
pub(crate) mod resume;
pub use xiyiml::autograd::ModelDirection;
mod edit;
pub use edit::{GpuHhModelTrainer, ModelHhAdamSnapshot};
use xiyiml::{
    DType, enable_grad, loss,
    nn::{ForwardGraph, Module},
    no_grad,
    optim::{Adam, AdamConfig, Optimizer, Sgd},
};

/// An independent prediction snapshot from [ModelRunner::predict_async].
/// CPU execution finishes before return. GPU execution may still be in flight.
#[derive(Debug)]
#[must_use = "call wait() to obtain the predicted tensor"]
pub enum Prediction {
    Ready(Tensor),
    Pending(GpuReadback),
}

impl Prediction {
    /// Check the request once without waiting for the device.
    pub fn is_ready(&mut self) -> Result<bool> {
        match self {
            Self::Ready(_) => Ok(true),
            Self::Pending(ticket) => ticket.is_ready(),
        }
    }

    /// Get the detached result, waiting for this readback if necessary.
    pub fn wait(self) -> Result<Tensor> {
        match self {
            Self::Ready(y) => Ok(y),
            Self::Pending(ticket) => ticket.wait(),
        }
    }
}

/// Explicit placement. GPU selection never silently falls back to the host.
#[derive(Clone, Copy, Debug)]
pub enum Device<'a> {
    Cpu,
    Gpu(&'a Gpu),
}

#[derive(Debug)]
pub struct ModelRunner<'a>(Backend<'a>);
#[derive(Debug)]
enum Backend<'a> {
    Cpu(&'a dyn Module, Option<Box<Sgd>>),
    Gpu(Box<Accelerated<'a>>),
    Double(Box<Model64<'a>>),
}

fn uses_f64(model: &dyn Module) -> bool {
    model.parameters().iter().any(|p| p.dtype() == DType::F64)
}

impl Gpu {
    /// Bind an F64 RNN, GRU, LSTM or cell at a fixed input shape. Supply
    /// `[input, h0]` or `[input, h0, c0]` to [ModelRunner::forward_multi] and [ModelRunner::vjp].
    /// Sequences return `[output, hn]` or `[output, hn, cn]`. Cells return
    /// `[hn]` or `[hn, cn]`. Sequence states are `[layers * directions, batch,
    /// width]`, omitting the batch axis for unbatched inputs. Cell states
    /// omit the layer axis. In projected LSTMs only h uses the projected width.
    pub fn bind_recurrent_f64<'m, M: Module + 'static>(
        &self,
        layer: &'m M,
        input_shape: &[usize],
    ) -> Result<ModelRunner<'m>> {
        Ok(ModelRunner(Backend::Double(Box::new(
            Model64::bind_recurrent(self, layer, input_shape)?,
        ))))
    }

    /// Bind a double-precision bilinear layer with separate left and right
    /// inputs. Use `forward_multi`, `vjp` or `step_with_loss_f64` on the runner.
    /// The ordinary single-input binding applies the layer to (x, x).
    pub fn bind_bilinear_f64<'m>(
        &self,
        layer: &'m xiyiml::nn::Bilinear,
    ) -> Result<ModelRunner<'m>> {
        Ok(ModelRunner(Backend::Double(Box::new(
            Model64::bind_bilinear(self, layer)?,
        ))))
    }

    /// Bind an F64 step graph once. Every call infers time from the leading
    /// axis of the streams. State inputs and outputs come last. Use the
    /// regular runner and its Adam session across different sequence lengths.
    pub fn bind_sequence_f64<'m>(
        &self,
        step: &'m ForwardGraph<'_>,
        states: usize,
        truncate: Option<usize>,
    ) -> Result<ModelRunner<'m>> {
        let model = Model64::bind_scan(self, step, states, truncate, None)?;
        Ok(ModelRunner(Backend::Double(Box::new(model))))
    }
    /// As [Self::bind_sequence_f64], with declarative custom operators.
    pub fn bind_sequence_f64_with<'m>(
        &self,
        step: &'m ForwardGraph<'_>,
        states: usize,
        truncate: Option<usize>,
        registry: &GpuRegistry,
    ) -> Result<ModelRunner<'m>> {
        let model = Model64::bind_scan(self, step, states, truncate, Some(registry))?;
        Ok(ModelRunner(Backend::Double(Box::new(model))))
    }
}

impl Device<'_> {
    /// Bind a borrowed custom model that exposes a forward graph. No
    /// 'static bound is required on the outer module.
    pub fn bind_module<'m>(self, model: &'m dyn Module) -> Result<ModelRunner<'m>> {
        Ok(ModelRunner(match self {
            Self::Cpu => Backend::Cpu(model, None),
            Self::Gpu(g) if uses_f64(model) => {
                Backend::Double(Box::new(Model64::bind(g, model, None)?))
            }
            Self::Gpu(g) => Backend::Gpu(Box::new(g.accelerate_module(model)?)),
        }))
    }
    /// Bind a borrowed model with a graph and local definitions for its children.
    pub fn bind_module_with<'m>(
        self,
        model: &'m dyn Module,
        registry: &GpuRegistry,
    ) -> Result<ModelRunner<'m>> {
        Ok(ModelRunner(match self {
            Self::Cpu => return self.bind_module(model),
            Self::Gpu(g) if uses_f64(model) => Backend::Double(Box::new(Model64::bind_with(
                g,
                model,
                None,
                Some(registry),
            )?)),
            Self::Gpu(g) => Backend::Gpu(Box::new(g.accelerate_module_with(model, registry)?)),
        }))
    }
    /// Bind an F32 or F64 model with explicit local operator definitions.
    /// The CPU uses the module's original forward method.
    pub fn bind_with<'m, M: Module + 'static>(
        self,
        model: &'m M,
        registry: &GpuRegistry,
    ) -> Result<ModelRunner<'m>> {
        match self {
            Self::Cpu => self.bind(model),
            Self::Gpu(g) if uses_f64(model) => Ok(ModelRunner(Backend::Double(Box::new(
                Model64::bind_with(g, model, Some(model), Some(registry))?,
            )))),
            Self::Gpu(g) => Ok(ModelRunner(Backend::Gpu(Box::new(
                g.accelerate_with(model, registry)?,
            )))),
        }
    }
    /// Bind a borrowed graph with explicit local operator definitions.
    pub fn bind_graph_with<'m>(
        self,
        model: &'m ForwardGraph<'_>,
        registry: &GpuRegistry,
    ) -> Result<ModelRunner<'m>> {
        match self {
            Self::Cpu => self.bind_graph(model),
            Self::Gpu(g) if uses_f64(model) => Ok(ModelRunner(Backend::Double(Box::new(
                Model64::bind_with(g, model, None, Some(registry))?,
            )))),
            Self::Gpu(g) => Ok(ModelRunner(Backend::Gpu(Box::new(
                g.accelerate_graph_with(model, registry)?,
            )))),
        }
    }
    /// Select F64 explicitly, including weightless modules and activations.
    pub fn bind_f64<'m, M: Module + 'static>(self, model: &'m M) -> Result<ModelRunner<'m>> {
        self.double(model, Some(model), None)
    }
    /// Select F64 for a custom module even if it declares no parameters.
    pub fn bind_f64_with<'m, M: Module + 'static>(
        self,
        model: &'m M,
        registry: &GpuRegistry,
    ) -> Result<ModelRunner<'m>> {
        self.double(model, Some(model), Some(registry))
    }
    /// Select F64 explicitly, including graphs without parameter leaves.
    pub fn bind_graph_f64<'m>(self, model: &'m ForwardGraph<'_>) -> Result<ModelRunner<'m>> {
        self.double(model, None, None)
    }
    /// Select F64 for a borrowed graph with locally declared operators.
    pub fn bind_graph_f64_with<'m>(
        self,
        model: &'m ForwardGraph<'_>,
        registry: &GpuRegistry,
    ) -> Result<ModelRunner<'m>> {
        self.double(model, None, Some(registry))
    }
    fn double<'m>(
        self,
        model: &'m dyn Module,
        any: Option<&'m dyn std::any::Any>,
        registry: Option<&GpuRegistry>,
    ) -> Result<ModelRunner<'m>> {
        if model.parameters().iter().any(|p| p.dtype() != DType::F64) {
            return Err(invalid("expected F64 model weights"));
        }
        Ok(ModelRunner(match self {
            Self::Cpu => Backend::Cpu(model, None),
            Self::Gpu(g) => Backend::Double(Box::new(Model64::bind_with(g, model, any, registry)?)),
        }))
    }
    /// Use the model's parameter dtype. Mixed F32/F64 models must be converted explicitly.
    pub fn bind<'m, M: Module + 'static>(self, model: &'m M) -> Result<ModelRunner<'m>> {
        Ok(ModelRunner(match self {
            Device::Cpu => Backend::Cpu(model, None),
            Device::Gpu(g) => {
                if uses_f64(model) {
                    Backend::Double(Box::new(Model64::bind(g, model, Some(model))?))
                } else {
                    Backend::Gpu(Box::new(g.accelerate(model)?))
                }
            }
        }))
    }
    pub fn bind_graph<'m>(self, model: &'m ForwardGraph<'_>) -> Result<ModelRunner<'m>> {
        Ok(ModelRunner(match self {
            Device::Cpu => Backend::Cpu(model, None),
            Device::Gpu(g) if uses_f64(model) => {
                Backend::Double(Box::new(Model64::bind(g, model, None)?))
            }
            Device::Gpu(g) => Backend::Gpu(Box::new(g.accelerate_graph(model)?)),
        }))
    }
}

impl<'a> ModelRunner<'a> {
    /// Run SGD on resident F64 inputs. The closure records GPU operations
    /// returning a scalar loss and one seed per output, in graph order.
    /// Only the final loss and the numerical validity flag are read back.
    pub fn step_with_loss_f64(
        &mut self,
        inputs: &[&GpuTensor64],
        lr: f64,
        objective: impl FnOnce(&[GpuTensor64]) -> Result<losses::double::Objective>,
    ) -> Result<f64> {
        let Backend::Double(model) = &mut self.0 else {
            return Err(invalid("expected a double precision GPU binding"));
        };
        model.step_with_loss(inputs, lr, None, objective)
    }
    /// Start a fresh Adam, AdamW or AMSGrad session. Set requires_grad before binding.
    pub fn adam(&mut self, config: AdamConfig) -> Result<ModelAdam<'_, 'a>> {
        Ok(ModelAdam(match &mut self.0 {
            Backend::Cpu(m, _) => {
                AdamBackend::Cpu(*m, Box::new(Adam::with_config(trainable(*m), config)?))
            }
            Backend::Double(m) => {
                let optimizer = m.adam(config)?;
                AdamBackend::Double(m, Box::new(optimizer))
            }
            Backend::Gpu(m) => AdamBackend::Gpu(Box::new(m.adam(config)?)),
        }))
    }

    pub fn device(&self) -> Device<'_> {
        match &self.0 {
            Backend::Cpu(..) => Device::Cpu,
            Backend::Double(m) => Device::Gpu(m.gpu()),
            Backend::Gpu(m) => Device::Gpu(m.gpu()),
        }
    }

    /// Whether the GPU runner keeps inputs, weights, activations and optimizer state in F64.
    pub fn is_gpu_f64(&self) -> bool {
        matches!(self.0, Backend::Double(_))
    }
    // Keep the caller's precision until a device ABI explicitly requires F32.
    fn sgd_rate(&self, lr: impl Into<f64>) -> Result<f64> {
        let lr = lr.into();
        if !lr.is_finite() || lr <= 0.0 {
            return Err(invalid("expected a finite positive learning rate"));
        }
        if matches!(self.0, Backend::Gpu(_)) {
            mlp::Update::sgd(lr as f32)?;
        }
        Ok(lr)
    }
    /// The generic F32 accelerator. Use [Self::hh_f64] for double HH layers.
    pub fn accelerated(&mut self) -> Option<&mut Accelerated<'a>> {
        match &mut self.0 {
            Backend::Cpu(..) | Backend::Double(..) => None,
            Backend::Gpu(m) => Some(m),
        }
    }
    /// Direct access to the bound double-precision HH layer.
    pub fn hh_f64(&mut self) -> Option<&mut GpuHhLayer64<'a>> {
        match &mut self.0 {
            Backend::Double(layer) => layer.hh(),
            _ => None,
        }
    }
    pub fn predict(&self, x: &Tensor) -> Result<Tensor> {
        match &self.0 {
            Backend::Cpu(m, _) => no_grad(|| m.forward(x)),
            Backend::Double(m) => m.predict(x),
            Backend::Gpu(m) => m.predict(x),
        }
    }

    /// Submit an independent prediction. The input may be changed immediately
    /// and snapshots can be collected out of order. No CPU worker is spawned.
    pub fn predict_async(&self, x: &Tensor) -> Result<Prediction> {
        match &self.0 {
            Backend::Cpu(m, _) => no_grad(|| Ok(Prediction::Ready(m.forward(x)?.copy()))),
            Backend::Double(m) => m.predict_async(x).map(Prediction::Pending),
            Backend::Gpu(m) => m.predict_async(x).map(Prediction::Pending),
        }
    }

    /// Predict differently shaped batches in input order. At most
    /// `max_in_flight` independent snapshots are pending at a time.
    /// Completed outputs are kept on the host. Uses [Self::predict_async],
    /// so all GPU layers must support device execution. If a later request
    /// fails, previously submitted work is not rolled back.
    pub fn predict_pipelined(
        &self,
        batches: &[Tensor],
        max_in_flight: usize,
    ) -> Result<Vec<Tensor>> {
        let mut outputs = Vec::new();
        self.try_for_each_prediction(batches, max_in_flight, |output| {
            outputs.push(output);
            Ok(())
        })?;
        Ok(outputs)
    }

    /// Stream predictions in order without collecting all inputs or outputs.
    /// Accepts owned tensors or references, including lazy iterators. At most
    /// `max_in_flight` snapshots are pending. A zero limit is rejected before
    /// reading the iterator. Errors stop submission and discard pending results.
    /// Already submitted work and completed callbacks are not rolled back.
    pub fn try_for_each_prediction<T: std::borrow::Borrow<Tensor>>(
        &self,
        batches: impl IntoIterator<Item = T>,
        max_in_flight: usize,
        mut consume: impl FnMut(Tensor) -> Result<()>,
    ) -> Result<()> {
        if max_in_flight == 0 {
            return Err(invalid("max_in_flight must be positive"));
        }
        let mut pending = std::collections::VecDeque::new();
        for x in batches {
            pending.push_back(self.predict_async(x.borrow())?);
            if pending.len() == max_in_flight {
                consume(pending.pop_front().unwrap().wait()?)?;
            }
        }
        for ticket in pending {
            consume(ticket.wait()?)?;
        }
        Ok(())
    }

    /// Evaluate a nonempty set of equal-shaped inputs independently, stacking
    /// outputs on a new leading axis. Reductions keep their original batch axis.
    /// For repeated groups, keep the stream returned by [Self::bind_inference].
    pub fn predict_many(&self, batches: &[Tensor]) -> Result<Tensor> {
        if batches.is_empty() {
            return Err(invalid("expected at least one batch"));
        }
        match &self.0 {
            Backend::Gpu(m) => m.predict_many(batches),
            Backend::Double(m) => m.predict_many(batches),
            Backend::Cpu(m, _) => predict_cpu_many(*m, batches),
        }
    }

    pub fn predict_classes(&self, x: &Tensor) -> Result<Vec<usize>> {
        match &self.0 {
            Backend::Cpu(..) | Backend::Double(..) => classes(self.predict(x)?),
            Backend::Gpu(m) => m.predict_classes(x),
        }
    }

    /// One mean cross-entropy SGD step. Keeps CPU optimizer state between batches.
    pub fn train_batch(&mut self, x: &Tensor, labels: &[usize], lr: impl Into<f64>) -> Result<f64> {
        let lr = self.sgd_rate(lr)?;
        match &mut self.0 {
            Backend::Double(m) => train_classes64(m, x, labels, lr, None),
            Backend::Gpu(m) => m.train_batch(x, labels, lr as f32),
            Backend::Cpu(m, opt) => {
                Ok(cpu_train(*m, opt, x, CpuTarget::Classes(labels), lr, 1)?[0])
            }
        }
    }

    /// Prepare a private snapshot of a classification batch on this device.
    pub fn prepare_classes(&self, x: &Tensor, labels: &[usize]) -> Result<PreparedBatch> {
        if labels.is_empty() {
            return Err(invalid("expected at least one label"));
        }
        Ok(PreparedBatch(match &self.0 {
            Backend::Cpu(..) => {
                Batch::Cpu(no_grad(|| x.copy()), CpuLabels::Classes(labels.to_vec()))
            }
            Backend::Double(m) => {
                let (data, targets, max) = prepare_classes64(m, x, labels)?;
                Batch::Classes64(data, targets, max)
            }
            Backend::Gpu(m) => Batch::Gpu(
                m.upload_input(x)?,
                DeviceLabels::Classes(m.gpu().class_labels(labels)?),
            ),
        }))
    }

    /// Prepare a regression batch. The target must match the network output.
    pub fn prepare_mse(&self, x: &Tensor, target: &Tensor) -> Result<PreparedBatch> {
        Ok(PreparedBatch(match &self.0 {
            Backend::Cpu(..) => no_grad(|| Batch::Cpu(x.copy(), CpuLabels::Mse(target.copy()))),
            Backend::Double(m) => {
                Batch::Double(m.upload_input(x)?, m.gpu().upload_cable_f64(target)?)
            }
            Backend::Gpu(m) => Batch::Gpu(
                m.upload_input(x)?,
                DeviceLabels::Mse(m.gpu().upload(target)?),
            ),
        }))
    }

    pub fn train_mse_batch(
        &mut self,
        x: &Tensor,
        target: &Tensor,
        lr: impl Into<f64>,
    ) -> Result<f64> {
        let lr = self.sgd_rate(lr)?;
        match &mut self.0 {
            Backend::Cpu(m, opt) => Ok(cpu_train(*m, opt, x, CpuTarget::Mse(target), lr, 1)?[0]),
            Backend::Double(m) => train_mse64(m, x, target, lr, None),
            Backend::Gpu(m) => {
                let x = m.upload_input(x)?;
                let t = m.gpu().upload(target)?;
                let gpu = m.gpu().clone();
                gpu.compute_host(|| m.step(&x, Target::Mse(&t), lr as f32))?
                    .item()
            }
        }
    }

    /// Repeat SGD on one prepared batch. Returns each pre-update loss in order.
    pub fn train_prepared(
        &mut self,
        batch: &PreparedBatch,
        lr: impl Into<f64>,
        steps: usize,
    ) -> Result<Vec<f64>> {
        let lr = self.sgd_rate(lr)?;
        validate_steps(steps)?;
        match (&mut self.0, &batch.0) {
            (Backend::Cpu(m, opt), Batch::Cpu(x, y)) => {
                cpu_train(*m, opt, x, y.target(), lr, steps)
            }
            (Backend::Double(m), Batch::Classes64(x, y, max)) => (0..steps)
                .map(|_| m.train_classes(x, y, *max, lr, None))
                .collect(),
            (Backend::Double(m), Batch::Double(x, y)) => {
                (0..steps).map(|_| m.train_mse(x, y, lr, None)).collect()
            }
            (Backend::Gpu(m), Batch::Gpu(x, y)) => {
                let t = y.target();
                let gpu = m.gpu().clone();
                Ok(gpu
                    .compute_host(|| m.step_many(x, t, lr as f32, steps))?
                    .data())
            }
            _ => Err(invalid("prepare the batch on the model device")),
        }
    }

    /// Bind a replaceable input of fixed shape for repeated prediction.
    pub fn bind_inference(&self, x: &Tensor) -> Result<InferenceStream<'_>> {
        Ok(InferenceStream(match &self.0 {
            Backend::Cpu(m, _) => Stream::Cpu(*m, no_grad(|| x.copy())),
            Backend::Double(m) => Stream::Double(Box::new(Prediction64::bind(m, x)?)),
            Backend::Gpu(m) => Stream::Gpu(Box::new(m.bind_host(x)?)),
        }))
    }

    pub fn sync_to_cpu(&self) -> Result<()> {
        match &self.0 {
            Backend::Cpu(..) => Ok(()),
            Backend::Double(m) => m.sync_to_cpu(),
            Backend::Gpu(m) => m.sync_to_cpu(),
        }
    }
    pub fn save_weights(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        match &self.0 {
            Backend::Cpu(m, _) => xiyiml::checkpoint::save_model(path, *m),
            Backend::Double(m) => {
                m.sync_to_cpu()?;
                xiyiml::checkpoint::save_model(path, m.source())
            }
            Backend::Gpu(m) => m.save_weights(path),
        }
    }
}

#[derive(Debug)]
pub struct PreparedBatch(Batch);
#[derive(Debug)]
enum Batch {
    Cpu(Tensor, CpuLabels),
    Gpu(GpuTensor, DeviceLabels),
    Double(GpuCableTensor64, GpuCableTensor64),
    Classes64(GpuCableTensor64, GpuCableTensor64, usize),
}
#[derive(Debug)]
enum CpuLabels {
    Classes(Vec<usize>),
    Mse(Tensor),
}
#[derive(Debug)]
enum DeviceLabels {
    Classes(GpuLabels),
    Mse(GpuTensor),
}
enum CpuTarget<'a> {
    Classes(&'a [usize]),
    Mse(&'a Tensor),
}

fn classes(y: Tensor) -> Result<Vec<usize>> {
    if y.ndim() != 2 {
        return Err(invalid("classification needs [batch, classes]"));
    }
    y.argmax(1)
}

fn prepare_classes64(
    m: &Model64<'_>,
    x: &Tensor,
    labels: &[usize],
) -> Result<(GpuCableTensor64, GpuCableTensor64, usize)> {
    if !m.can_classify() {
        return Err(invalid(
            "F64 classification requires one input and one output",
        ));
    }
    let max = labels
        .iter()
        .copied()
        .max()
        .ok_or_else(|| invalid("expected at least one label"))?;
    let t = Tensor::new(labels.iter().map(|&n| n as f64).collect(), [labels.len()])?;
    Ok((m.upload_input(x)?, m.gpu().upload_cable_f64(&t)?, max))
}
fn train_classes64(
    m: &mut Model64<'_>,
    x: &Tensor,
    labels: &[usize],
    lr: f64,
    adam: Option<&mut GpuCableAdam64>,
) -> Result<f64> {
    let (data, targets, max) = prepare_classes64(m, x, labels)?;
    m.train_classes(&data, &targets, max, lr, adam)
}
fn train_mse64(
    m: &mut Model64<'_>,
    x: &Tensor,
    target: &Tensor,
    lr: f64,
    adam: Option<&mut GpuCableAdam64>,
) -> Result<f64> {
    let input = m.upload_input(x)?;
    let target = m.gpu().upload_cable_f64(target)?;
    m.train_mse(&input, &target, lr, adam)
}

fn cpu_train(
    m: &dyn Module,
    opt: &mut Option<Box<Sgd>>,
    x: &Tensor,
    target: CpuTarget<'_>,
    lr: f64,
    steps: usize,
) -> Result<Vec<f64>> {
    let sgd = sgd_for(m, opt, lr)?;
    enable_grad(|| cpu_steps(m, sgd, x, target, steps))
}

fn sgd_for<'a>(m: &dyn Module, opt: &'a mut Option<Box<Sgd>>, lr: f64) -> Result<&'a mut Sgd> {
    let params = trainable(m);
    if !opt.as_ref().is_some_and(|prev| {
        prev.parameters()
            .iter()
            .map(Tensor::id)
            .eq(params.iter().map(Tensor::id))
    }) {
        *opt = Some(Box::new(Sgd::new(params, lr)?));
    }
    let sgd = opt.as_mut().expect("SGD initialized above");
    sgd.set_learning_rate(lr)?;
    Ok(sgd.as_mut())
}

fn validate_steps(steps: usize) -> Result<()> {
    if steps == 0 || steps > u32::MAX as usize {
        return Err(invalid("expected a positive u32 step count"));
    }
    Ok(())
}
fn trainable(m: &dyn Module) -> Vec<Tensor> {
    let mut seen = std::collections::HashSet::new();
    m.parameters()
        .into_iter()
        .filter(|p| p.requires_grad() && seen.insert(p.id()))
        .collect()
}
impl CpuLabels {
    fn target(&self) -> CpuTarget<'_> {
        match self {
            CpuLabels::Classes(t) => CpuTarget::Classes(t),
            CpuLabels::Mse(t) => CpuTarget::Mse(t),
        }
    }
}
impl DeviceLabels {
    fn target(&self) -> Target<'_> {
        match self {
            DeviceLabels::Classes(t) => Target::Resident(t),
            DeviceLabels::Mse(t) => Target::Mse(t),
        }
    }
}
fn cpu_steps(
    m: &dyn Module,
    opt: &mut dyn Optimizer,
    x: &Tensor,
    target: CpuTarget<'_>,
    steps: usize,
) -> Result<Vec<f64>> {
    // Inputs stay fixed across the inner steps. The cache checks the
    // tensor identity and storage version on each use.
    let _input_cache = (steps > 1).then(|| xiyiml::cpu::cache_online_input(x));
    (0..steps)
        .map(|_| {
            opt.zero_grad();
            let y = m.forward(x)?;
            let objective = match target {
                CpuTarget::Classes(t) => loss::cross_entropy(&y, t)?,
                CpuTarget::Mse(t) => loss::mse(&y, t)?,
            };
            let value = objective.item()?;
            objective.backward()?;
            opt.step()?;
            Ok(value)
        })
        .collect()
}

#[derive(Debug)]
pub struct ModelAdam<'net, 'model>(AdamBackend<'net, 'model>);
#[derive(Debug)]
enum AdamBackend<'net, 'model> {
    Cpu(&'model dyn Module, Box<Adam>),
    Gpu(Box<AcceleratedAdam<'net, 'model>>),
    Double(&'net mut Model64<'model>, Box<GpuCableAdam64>),
}

impl ModelAdam<'_, '_> {
    /// Adam-family update using a resident F64 objective. See [ModelRunner::step_with_loss_f64].
    pub fn step_with_loss_f64(
        &mut self,
        inputs: &[&GpuTensor64],
        objective: impl FnOnce(&[GpuTensor64]) -> Result<losses::double::Objective>,
    ) -> Result<f64> {
        let AdamBackend::Double(model, optimizer) = &mut self.0 else {
            return Err(invalid("expected a double precision GPU binding"));
        };
        model.step_with_loss(inputs, 0., Some(optimizer), objective)
    }
    pub fn steps(&self) -> u64 {
        match &self.0 {
            AdamBackend::Cpu(_, opt) => opt.steps(),
            AdamBackend::Double(_, opt) => opt.steps(),
            AdamBackend::Gpu(opt) => opt.steps(),
        }
    }
    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        match &mut self.0 {
            AdamBackend::Cpu(_, opt) => opt.set_learning_rate(lr),
            AdamBackend::Double(_, opt) => opt.set_learning_rate(lr),
            AdamBackend::Gpu(opt) => opt.set_learning_rate(lr),
        }
    }
    pub fn predict(&self, x: &Tensor) -> Result<Tensor> {
        match &self.0 {
            AdamBackend::Cpu(m, ..) => no_grad(|| m.forward(x)),
            AdamBackend::Double(m, _) => m.predict(x),
            AdamBackend::Gpu(opt) => opt.model().predict(x),
        }
    }
    pub fn train_batch(&mut self, x: &Tensor, labels: &[usize]) -> Result<f64> {
        match &mut self.0 {
            AdamBackend::Cpu(m, opt) => {
                Ok(Self::cpu(*m, opt, x, CpuTarget::Classes(labels), 1)?[0])
            }
            AdamBackend::Double(m, opt) => train_classes64(m, x, labels, 0., Some(opt)),
            AdamBackend::Gpu(opt) => opt.train_batch(x, labels),
        }
    }
    pub fn train_mse_batch(&mut self, x: &Tensor, target: &Tensor) -> Result<f64> {
        match &mut self.0 {
            AdamBackend::Cpu(m, opt) => Ok(Self::cpu(*m, opt, x, CpuTarget::Mse(target), 1)?[0]),
            AdamBackend::Double(m, opt) => train_mse64(m, x, target, 0., Some(opt)),
            AdamBackend::Gpu(opt) => {
                let gpu = opt.model().gpu().clone();
                let input = opt.model().upload_input(x)?;
                let t = gpu.upload(target)?;
                gpu.compute_host(|| opt.step(&input, Target::Mse(&t)))?
                    .item()
            }
        }
    }
    pub fn train_prepared(&mut self, batch: &PreparedBatch, steps: usize) -> Result<Vec<f64>> {
        validate_steps(steps)?;
        match (&mut self.0, &batch.0) {
            (AdamBackend::Cpu(m, opt), Batch::Cpu(x, y)) => {
                Self::cpu(*m, opt, x, y.target(), steps)
            }
            (AdamBackend::Double(m, opt), Batch::Classes64(x, y, max)) => (0..steps)
                .map(|_| m.train_classes(x, y, *max, 0., Some(opt)))
                .collect(),
            (AdamBackend::Double(m, opt), Batch::Double(x, y)) => (0..steps)
                .map(|_| m.train_mse(x, y, 0., Some(opt)))
                .collect(),
            (AdamBackend::Gpu(opt), Batch::Gpu(x, y)) => {
                let gpu = opt.model().gpu().clone();
                Ok(gpu
                    .compute_host(|| opt.step_many(x, y.target(), steps))?
                    .data())
            }
            _ => Err(invalid("prepare the batch on the model device")),
        }
    }
    fn cpu(
        m: &dyn Module,
        opt: &mut Adam,
        x: &Tensor,
        y: CpuTarget<'_>,
        steps: usize,
    ) -> Result<Vec<f64>> {
        Self::check_cpu(m, opt)?;
        enable_grad(|| cpu_steps(m, opt, x, y, steps))
    }
    fn check_cpu(m: &dyn Module, opt: &Adam) -> Result<()> {
        if !trainable(m)
            .iter()
            .map(Tensor::id)
            .eq(opt.parameters().iter().map(Tensor::id))
        {
            return Err(invalid(
                "trainable parameters changed. Recreate the Adam optimizer",
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct InferenceStream<'a>(Stream<'a>);
#[derive(Debug)]
enum Stream<'a> {
    Cpu(&'a dyn Module, Tensor),
    Gpu(Box<BoundInference<'a>>),
    Double(Box<Prediction64<'a>>),
}
fn predict_cpu_many(m: &dyn Module, batches: &[Tensor]) -> Result<Tensor> {
    let first = &batches[0];
    let shape = first.shape_ref();
    if batches
        .iter()
        .any(|x| x.shape_ref() != shape || x.dtype() != first.dtype())
    {
        return Err(invalid("expected batches of matching shape and dtype"));
    }
    no_grad(|| {
        let ys = batches
            .iter()
            .map(|x| m.forward(x))
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&ys, 0)
    })
}

impl InferenceStream<'_> {
    pub fn write_input(&mut self, x: &Tensor) -> Result<()> {
        match &mut self.0 {
            Stream::Cpu(_, slot) => {
                if x.shape_ref() != slot.shape_ref() || x.dtype() != slot.dtype() {
                    return Err(invalid("expected bound input shape and dtype"));
                }
                *slot = no_grad(|| x.copy());
                Ok(())
            }
            Stream::Double(plan) => plan.write_input(x),
            Stream::Gpu(plan) => plan.write_input(x),
        }
    }
    pub fn predict(&mut self) -> Result<Tensor> {
        match &mut self.0 {
            Stream::Cpu(m, x) => no_grad(|| m.forward(x)),
            Stream::Double(plan) => plan.predict(),
            Stream::Gpu(plan) => plan.predict(),
        }
    }
    pub fn predict_classes(&mut self) -> Result<Vec<usize>> {
        match &mut self.0 {
            Stream::Cpu(..) | Stream::Double(..) => classes(self.predict()?),
            Stream::Gpu(plan) => plan.classify(),
        }
    }
    /// Run independent same-shaped requests, stacking the outputs on a new leading axis.
    /// The last request remains bound for [Self::predict]. Replayable F64
    /// graphs can share one transfer when both stacks fit on the GPU. Dynamic
    /// scans, token inputs and host-stateful layers run individually in order.
    pub fn predict_many(&mut self, batches: &[Tensor]) -> Result<Tensor> {
        if batches.is_empty() {
            return Err(invalid("expected at least one batch"));
        }
        match &mut self.0 {
            Stream::Cpu(m, slot) => {
                if batches[0].shape_ref() != slot.shape_ref() || batches[0].dtype() != slot.dtype()
                {
                    return Err(invalid("expected bound input shape and dtype"));
                }
                let result = predict_cpu_many(*m, batches)?;
                *slot = no_grad(|| batches[batches.len() - 1].copy());
                Ok(result)
            }
            Stream::Double(plan) => plan.predict_many(batches),
            Stream::Gpu(plan) => plan.predict_many(batches),
        }
    }
}
