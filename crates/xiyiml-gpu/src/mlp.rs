use super::*;
mod adam;
mod samples;
pub(super) use adam::AdamState;
pub use adam::GpuAdam;
pub use samples::{GpuBatches, GpuSamples};
use std::collections::HashSet;
use xiyiml::{DType, nn::Linear};

#[derive(Debug)]
struct Layer {
    weight: GpuTensor,
    bias: Option<GpuTensor>,
    train_weight: bool,
    train_bias: bool,
}

/// A stack of XiyiML Linear snapshots with ReLU after every hidden layer.
/// Parameters live independently of the CPU model until explicitly copied back.
#[derive(Debug)]
pub struct GpuMlp {
    gpu: Gpu,
    layers: Vec<Layer>,
    inference: Mutex<Vec<Arc<Plan>>>,
    training: Mutex<Vec<Arc<Plan>>>,
}

#[derive(Clone, Copy, Debug)]
pub enum Target<'a> {
    /// Mean squared error over every output element.
    Mse(&'a GpuTensor),
    /// Mean cross entropy from `[C]` or `[N,C,...]` logits. Supply one flattened
    /// label per non-class position, in the order of [N,...].
    Classes(&'a [usize]),
    /// Class indices already stored on this device.
    Resident(&'a GpuLabels),
}

#[derive(Clone, Debug)]
pub struct GpuLabels {
    gpu: Gpu,
    buffer: Buffer,
    max: usize,
}

impl Gpu {
    /// Upload a reusable batch of class indices for cross-entropy training.
    pub fn class_labels(&self, labels: &[usize]) -> Result<GpuLabels> {
        self.bytes(&[labels.len()])?;
        let max = labels.iter().copied().max().unwrap();
        if max > u32::MAX as usize {
            return Err(invalid("class index exceeds u32 range"));
        }
        let indices: Vec<u32> = labels.iter().map(|&x| x as u32).collect();
        Ok(GpuLabels {
            gpu: self.clone(),
            buffer: self.init(&indices, Usage::COPY_SRC | Usage::STORAGE),
            max,
        })
    }
}

impl Target<'_> {
    pub(super) fn prepare(self, gpu: &Gpu, rows: usize, cols: usize) -> Result<(Buffer, bool)> {
        self.prepare_for(gpu, rows, cols, &[rows, cols])
    }

    pub(super) fn prepare_for(
        self,
        gpu: &Gpu,
        rows: usize,
        cols: usize,
        output: &[usize],
    ) -> Result<(Buffer, bool)> {
        let targets = match self {
            Target::Mse(t) => {
                gpu.check(t)?;
                if t.tokens.is_some() || t.shape() != output || t.numel() != rows * cols {
                    return Err(Error::InvalidShape(
                        "MSE target must match network output".into(),
                    ));
                }
                (*t.buffer).clone()
            }
            Target::Resident(labels) => {
                if !Arc::ptr_eq(&gpu.0, &labels.gpu.0) {
                    return Err(invalid("class labels are on a different GPU context"));
                }
                if labels.buffer.size() != rows as u64 * 4 || labels.max >= cols {
                    return Err(invalid("expected one in-range class index per row"));
                }
                labels.buffer.clone()
            }
            Target::Classes(labels) => {
                if labels.len() != rows || labels.iter().any(|&x| x >= cols) {
                    return Err(invalid("expected one in-range class index per row"));
                }
                let labels = labels.iter().map(|&x| x as u32).collect::<Vec<_>>();
                gpu.init(&labels, Usage::COPY_SRC | Usage::STORAGE)
            }
        };
        let classes = !matches!(self, Target::Mse(_));
        Ok((targets, classes))
    }
}

fn validate(layers: &[&Linear]) -> Result<()> {
    if layers.is_empty() {
        return Err(invalid("MLP needs at least one Linear layer"));
    }
    let mut seen = HashSet::new();
    for (i, layer) in layers.iter().enumerate() {
        let (inputs, outputs) = (layer.in_features(), layer.out_features());
        if (i > 0 && layers[i - 1].out_features() != inputs)
            || layer.weight.shape() != [outputs, inputs]
            || layer.bias.as_ref().is_some_and(|b| b.shape() != [outputs])
        {
            return Err(Error::InvalidShape(format!(
                "incompatible Linear layer {i}"
            )));
        }
        for p in std::iter::once(&layer.weight).chain(layer.bias.iter()) {
            if !p.is_leaf() || p.dtype() != DType::F32 || !seen.insert(p.storage_id()) {
                return Err(invalid("expected independent F32 leaf parameters"));
            }
        }
    }
    Ok(())
}

impl GpuMlp {
    pub(super) fn parameter_pairs(&self) -> impl Iterator<Item = (&GpuTensor, Option<&GpuTensor>)> {
        self.layers.iter().map(|l| (&l.weight, l.bias.as_ref()))
    }
    /// Capture weights, biases and their trainable flags. Tied storage is rejected.
    pub fn from_cpu(gpu: &Gpu, layers: &[&Linear]) -> Result<Self> {
        validate(layers)?;
        let layers = layers
            .iter()
            .map(|layer| {
                Ok(Layer {
                    weight: gpu.upload(&layer.weight)?,
                    bias: layer.bias.as_ref().map(|b| gpu.upload(b)).transpose()?,
                    train_weight: layer.weight.requires_grad(),
                    train_bias: layer.bias.as_ref().is_some_and(Tensor::requires_grad),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            gpu: gpu.clone(),
            layers,
            inference: Mutex::default(),
            training: Mutex::default(),
        })
    }

    /// Download parameters to compatible CPU layers for inference or SafeTensors export.
    pub fn copy_to(&self, layers: &[&Linear]) -> Result<()> {
        validate(layers)?;
        if layers.len() != self.layers.len()
            || self.layers.iter().zip(layers).any(|(src, dst)| {
                src.weight.shape() != dst.weight.shape() || src.bias.is_some() != dst.bias.is_some()
            })
        {
            return Err(Error::InvalidShape(
                "CPU and GPU model layouts differ".into(),
            ));
        }
        let sources: Vec<_> = self
            .layers
            .iter()
            .flat_map(|l| std::iter::once(&l.weight).chain(l.bias.iter()))
            .collect();
        let copies = self.gpu.download(&sources)?;
        for src in &copies {
            if !src.cpu_read(|xs| xs.iter().all(|x| x.is_finite()), |_| false)? {
                return Err(invalid("nonfinite GPU parameters, CPU model unchanged"));
            }
        }
        let targets = layers
            .iter()
            .flat_map(|l| std::iter::once(&l.weight).chain(l.bias.iter()));
        for (dst, src) in targets.zip(copies) {
            dst.assign_tensor(&src)?;
        }
        Ok(())
    }

    fn batch(&self, input: &GpuTensor) -> Result<usize> {
        self.gpu.check(input)?;
        let [rows, width] = input.matrix()?;
        if width != self.layers[0].weight.shape[1] {
            return Err(Error::InvalidShape("MLP input width mismatch".into()));
        }
        Ok(rows)
    }

    pub(super) fn sync_flags(&mut self, sources: &[&Linear]) {
        let mut changed = false;
        for (layer, src) in self.layers.iter_mut().zip(sources) {
            let weight = src.weight.requires_grad();
            let bias = src.bias.as_ref().is_some_and(Tensor::requires_grad);
            changed |= weight != layer.train_weight || bias != layer.train_bias;
            layer.train_weight = weight;
            layer.train_bias = bias;
        }
        if changed {
            self.training
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
    }

    /// Release cached bindings and intermediate storage. Model parameters are retained.
    pub fn clear_cache(&mut self) {
        for cache in [&mut self.inference, &mut self.training] {
            cache.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    pub(super) fn clear_training(&mut self) {
        self.training
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    // Retain the full and partial batch plans. Bindings never retain the dataset.
    fn plan(&self, rows: usize, classes: bool, opt: Option<Update<'_>>) -> Result<Arc<Plan>> {
        self.cached_plan(rows, classes, opt, None)
    }

    fn cached_plan(
        &self,
        rows: usize,
        classes: bool,
        opt: Option<Update<'_>>,
        mut resident: Option<(&GpuTensor, Option<&Buffer>)>,
    ) -> Result<Arc<Plan>> {
        let cache = if opt.is_some() {
            &self.training
        } else {
            &self.inference
        };
        let key = (rows, opt.is_some() && classes, opt.map_or(0, Update::key));
        let mut plans = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = plans.iter().position(|p| p.key == key) {
            let plan = &plans[i];
            if !plan.direct
                || resident.is_some_and(|(x, t)| {
                    x.buffer == plan.input.buffer && t == plan.target.as_ref().map(|t| &*t.buffer)
                })
            {
                plans.swap(0, i);
                return Ok(Arc::clone(&plans[0]));
            }
            plans.remove(i);
            resident = None;
        }
        plans.truncate(1);
        let plan = Arc::new(Plan::new(
            &self.gpu,
            &self.layers,
            rows,
            key.1,
            opt,
            resident,
        )?);
        plans.insert(0, Arc::clone(&plan));
        Ok(plan)
    }

    pub(super) fn bound_forward(&self, input: &GpuTensor) -> Result<GpuTensor> {
        let mut y = input.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            y = if i + 1 == self.layers.len() {
                y.linear(&layer.weight, layer.bias.as_ref())?
            } else {
                y.linear_relu(&layer.weight, layer.bias.as_ref())?
            };
        }
        Ok(y)
    }

    /// Run inference on [batch, input_features]. Returned tensors own independent storage.
    pub fn forward(&self, input: &GpuTensor) -> Result<GpuTensor> {
        let rows = self.batch(input)?;
        let gpu = &self.gpu;
        if let [layer] = self.layers.as_slice() {
            let out = gpu.allocate(&[rows, layer.weight.shape[0]])?;
            let op = gpu.product(
                input,
                &layer.weight,
                &out,
                Product::Linear(layer.bias.as_ref(), false),
            )?;
            return gpu.record(|enc| {
                op.encode(enc);
                Ok(out)
            });
        }
        Execution {
            plan: self.cached_plan(rows, false, None, Some((input, None)))?,
            input,
            step: None,
        }
        .submit()
    }

    /// Upload a CPU F32 batch and return logits with one GPU submission.
    pub fn predict(&self, input: &Tensor) -> Result<Tensor> {
        let input = self.gpu.upload(input)?;
        let rows = self.batch(&input)?;
        Execution {
            plan: self.plan(rows, false, None)?,
            input: &input,
            step: None,
        }
        .download()
    }

    /// Train one CPU classification batch and return the pre-update mean loss.
    pub fn train_batch(&mut self, input: &Tensor, labels: &[usize], lr: f32) -> Result<f64> {
        self.train_host(input, labels, Update::sgd(lr)?)
    }

    fn train_host(&mut self, input: &Tensor, labels: &[usize], opt: Update<'_>) -> Result<f64> {
        let x = self.gpu.upload(input)?;
        self.prepare_step(&x, Target::Classes(labels), opt)?
            .download()?
            .item()
    }

    /// One forward/backward/SGD step. Returns the mean loss before the update.
    pub fn step(&mut self, input: &GpuTensor, target: Target<'_>, lr: f32) -> Result<GpuTensor> {
        self.step_with(input, target, Update::sgd(lr)?)
    }

    pub(super) fn step_with(
        &mut self,
        input: &GpuTensor,
        target: Target<'_>,
        opt: Update<'_>,
    ) -> Result<GpuTensor> {
        self.prepare_step(input, target, opt)?.submit()
    }

    pub(super) fn repeat_updates(
        &self,
        input: &GpuTensor,
        target: Target<'_>,
        opt: Update<'_>,
        count: usize,
    ) -> Result<GpuTensor> {
        let rows = self.batch(input)?;
        let (labels, classes) =
            target.prepare(&self.gpu, rows, self.layers.last().unwrap().weight.shape[0])?;
        let plan = self.cached_plan(
            rows,
            classes,
            Some(opt),
            (!matches!(target, Target::Classes(_))).then_some((input, Some(&labels))),
        )?;
        plan.result.collect_losses(
            opt,
            count,
            |enc| {
                if !plan.direct {
                    plan.input.copy_from(enc, &input.buffer);
                    plan.target.as_ref().unwrap().copy_from(enc, &labels);
                }
            },
            |enc| plan.run(enc),
        )
    }

    pub(super) fn adam_state(&self, config: xiyiml::optim::AdamConfig) -> Result<AdamState> {
        AdamState::mlp(self, config)
    }

    pub(crate) fn bind_batch(
        &self,
        input: &GpuTensor,
        classes: bool,
        opt: Update<'_>,
        gather: impl FnOnce(&GpuTensor, &GpuTensor, [usize; 2]) -> Result<Dispatch>,
    ) -> Result<(Program, GpuTensor)> {
        let plan = self.plan(self.batch(input)?, classes, Some(opt))?;
        let cols = self.layers.last().unwrap().weight.shape[0];
        let op = gather(
            &plan.input,
            plan.target.as_ref().unwrap(),
            [input.shape[0], cols],
        )?;
        self.gpu.trace(|| {
            self.gpu.record(|enc| {
                op.encode(enc);
                plan.run(enc);
                Ok(plan.result.clone())
            })
        })
    }

    fn prepare_step<'a>(
        &mut self,
        input: &'a GpuTensor,
        target: Target<'_>,
        opt: Update<'a>,
    ) -> Result<Execution<'a>> {
        let rows = self.batch(input)?;
        let cols = self.layers.last().unwrap().weight.shape[0];
        let gpu = &self.gpu;
        let (targets, classes) = target.prepare(gpu, rows, cols)?;
        Ok(Execution {
            input,
            plan: self.cached_plan(
                rows,
                classes,
                Some(opt),
                (!matches!(target, Target::Classes(_))).then_some((input, Some(&targets))),
            )?,
            step: Some(Step {
                targets,
                opt,
                params: opt.schedule(gpu, 1)?,
            }),
        })
    }
}

struct Step<'a> {
    targets: Buffer,
    opt: Update<'a>,
    params: Option<Buffer>,
}

struct Execution<'a> {
    plan: Arc<Plan>,
    input: &'a GpuTensor,
    step: Option<Step<'a>>,
}

impl Execution<'_> {
    // Inputs, shared scratch and the final copy stay in the same command buffer.
    fn encode(&self, enc: &mut CommandEncoder, dst: &Buffer) {
        let p = &self.plan;
        if !p.direct {
            p.input.copy_from(enc, &self.input.buffer);
        }
        if let Some(step) = &self.step {
            if !p.direct {
                p.target.as_ref().unwrap().copy_from(enc, &step.targets);
            }
            step.opt.set_step(enc, step.params.as_ref(), 0);
        }
        p.run(enc);
        enc.copy_buffer_to_buffer(&p.result.buffer, 0, dst, 0, p.result.buffer.size());
    }

    fn submit(self) -> Result<GpuTensor> {
        let gpu = &self.input.gpu;
        let result = gpu.allocate(self.plan.result.shape())?;
        gpu.record(|enc| {
            self.encode(enc, &result.buffer);
            Ok(result)
        })
    }

    fn download(self) -> Result<Tensor> {
        let result = &self.plan.result;
        self.input.gpu.readback(
            result.buffer.size(),
            |enc, staging| self.encode(enc, staging),
            |bytes| readback::tensor(bytes, result.shape()),
        )
    }
}

#[derive(Clone, Copy)]
pub(super) enum Update<'a> {
    Sgd(f32),
    Adam(&'a AdamState),
}

impl Update<'_> {
    pub(super) fn sgd(lr: f32) -> Result<Self> {
        if !lr.is_normal() || lr <= 0. {
            return Err(invalid("expected a positive normal F32 learning rate"));
        }
        Ok(Self::Sgd(lr))
    }

    pub(super) fn key(self) -> u32 {
        match self {
            Self::Sgd(lr) => lr.to_bits(),
            Self::Adam(_) => 0,
        }
    }
}

// A plan holds private scratch buffers through bind groups. A new public result
// is copied out before another submission can overwrite those buffers.
#[derive(Debug)]
struct Plan {
    key: (usize, bool, u32),
    direct: bool,
    input: GpuTensor,
    target: Option<GpuTensor>,
    result: GpuTensor,
    ops: Vec<Dispatch>,
}

impl Plan {
    fn new(
        gpu: &Gpu,
        layers: &[Layer],
        rows: usize,
        classes: bool,
        opt: Option<Update<'_>>,
        resident: Option<(&GpuTensor, Option<&Buffer>)>,
    ) -> Result<Self> {
        let direct = resident.is_some();
        let input = if let Some((x, _)) = resident {
            x.clone()
        } else {
            gpu.allocate(&[rows, layers[0].weight.shape[1]])?
        };
        let mut ops = Vec::new();
        let mut tape = Vec::with_capacity(layers.len());
        let mut x = input.clone();
        for (i, layer) in layers.iter().enumerate() {
            let y = gpu.allocate(&[rows, layer.weight.shape[0]])?;
            ops.push(gpu.product(
                &x,
                &layer.weight,
                &y,
                Product::Linear(layer.bias.as_ref(), i + 1 != layers.len()),
            )?);
            tape.push(x);
            x = y;
        }
        let key = (rows, classes, opt.map_or(0, Update::key));
        let Some(opt) = opt else {
            return Ok(Self {
                key,
                direct,
                input,
                target: None,
                result: x,
                ops,
            });
        };
        let target = if let Some((_, Some(buffer))) = resident {
            GpuTensor {
                gpu: gpu.clone(),
                buffer: buffer.clone().into(),
                tokens: None,
                shape: if classes { vec![rows] } else { x.shape.clone() },
            }
        } else if classes {
            gpu.allocate(&[rows])?
        } else {
            gpu.allocate(x.shape())?
        };
        let (result, mut gradient, objective) = x.prepare_objective(&target.buffer, classes, 1)?;
        ops.extend(objective);
        let rows = rows as u32;
        let first = layers
            .iter()
            .position(|l| l.train_weight || l.train_bias)
            .ok_or_else(|| invalid("training requires trainable parameters"))?;
        for (i, (layer, x)) in layers.iter().zip(&tape).enumerate().skip(first).rev() {
            // The input gradient must observe the weight before this layer's update.
            let dx = if i > first {
                let dx = gpu.allocate(x.shape())?;
                ops.push(gpu.product(&gradient, &layer.weight, &dx, Product::HiddenGradient(x))?);
                Some(dx)
            } else {
                None
            };
            if layer.train_weight {
                let step =
                    |dst: &GpuTensor, lr| gpu.product(&gradient, x, dst, Product::WeightStep(lr));
                match opt {
                    Update::Sgd(lr) => ops.push(step(&layer.weight, lr)?),
                    Update::Adam(state) => {
                        state.update(gpu, &mut ops, i, false, &layer.weight, step)?
                    }
                }
            }
            if let Some(bias) = &layer.bias
                && layer.train_bias
            {
                let cols = bias.shape[0] as u32;
                let step = |dst: &GpuTensor, lr: f32| {
                    gpu.prepare(
                        &gpu.0.bias,
                        &[rows, cols, lr.to_bits(), 0],
                        &[&gradient.buffer, &dst.buffer],
                        [cols.div_ceil(128), 1],
                    )
                };
                match opt {
                    Update::Sgd(lr) => ops.push(step(bias, lr)?),
                    Update::Adam(state) => state.update(gpu, &mut ops, i, true, bias, step)?,
                }
            }
            if let Some(dx) = dx {
                gradient = dx;
            }
        }
        Ok(Self {
            key,
            direct,
            input,
            target: Some(target),
            result,
            ops,
        })
    }

    fn run(&self, enc: &mut CommandEncoder) {
        enc.compute(&self.ops);
    }
}

impl GpuTensor {
    /// Shared by cached MLP plans and graph loss seeds. Classification and
    /// narrow regression keep the per-row path and its reduction order.
    pub(super) fn prepare_objective(
        &self,
        labels: &Buffer,
        classes: bool,
        class_stride: usize,
    ) -> Result<(Self, Self, [Dispatch; 2])> {
        let gpu = &self.gpu;
        let [rows, cols] = self.matrix()?.map(|v| v as u32);
        let n = rows * cols;
        let (pipeline, count, grid) =
            if !classes && ((cols >= 32 && n >= 128) || rows.div_ceil(128) > 65535) {
                let blocks = n.div_ceil(256);
                (
                    &gpu.0.mse,
                    blocks,
                    [blocks.min(65535), blocks.div_ceil(65535)],
                )
            } else {
                (&gpu.0.objective, rows, grid_128(rows as usize))
            };
        let gradient = gpu.allocate(self.shape())?;
        let partial = gpu.allocate(&[count as usize])?;
        let loss = gpu.allocate(&[])?;
        let seed = gpu.prepare(
            pipeline,
            &[
                rows,
                cols,
                classes as u32,
                if classes { class_stride as u32 } else { count },
            ],
            &[&self.buffer, labels, &gradient.buffer, &partial.buffer],
            grid,
        )?;
        let reduce = if classes {
            gpu.prepare(
                &gpu.0.reduce,
                &[count],
                &[&partial.buffer, &loss.buffer],
                [1, 1],
            )?
        } else {
            gpu.prepare(
                &gpu.0.regression[2],
                &[n, 0, 0, count],
                &[&self.buffer, labels, &loss.buffer, &partial.buffer],
                [1, 1],
            )?
        };
        Ok((loss, gradient, [seed, reduce]))
    }

    pub(super) fn collect_losses(
        &self,
        opt: Update<'_>,
        count: usize,
        setup: impl FnOnce(&mut CommandEncoder),
        run: impl Fn(&mut CommandEncoder),
    ) -> Result<Self> {
        let gpu = &self.gpu;
        let losses = gpu.allocate(&[count])?;
        let schedule = opt.schedule(gpu, count)?;
        // Split standalone training into bounded chunks. A surrounding
        // batch owns the commit decision, including on an error exit.
        let chunk = count > 16 && SEGMENT.with_borrow(Option::is_none);
        let encode = |enc: &mut CommandEncoder| -> Result<Self> {
            // The prepared host runner owns a one-shot live encoder too.
            // Preserve its 16-step chunks and attach the readback to the last.
            let split = matches!(enc, CommandEncoder::Live(pending) if !pending.batch);
            setup(enc);
            for i in 0..count {
                if split && i > 0 && i.is_multiple_of(16) {
                    gpu.submit(std::mem::replace(enc, CommandEncoder::new(gpu)));
                }
                opt.set_step(enc, schedule.as_ref(), i);
                run(enc);
                enc.copy_buffer_to_buffer(&self.buffer, 0, &losses.buffer, i as u64 * 4, 4);
            }
            Ok(losses)
        };
        if chunk {
            let mut encoder = CommandEncoder::new(gpu);
            let result = encode(&mut encoder)?;
            gpu.submit(encoder);
            Ok(result)
        } else {
            gpu.record(encode)
        }
    }

    pub(super) fn copy_from(&self, enc: &mut CommandEncoder, other: &Buffer) {
        enc.copy_buffer_to_buffer(other, 0, &self.buffer, 0, self.buffer.size());
    }
}
