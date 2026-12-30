use super::*;

/// A reusable device-side sample order with private full and partial batch buffers.
#[derive(Debug)]
pub struct GpuBatches {
    gpu: Gpu,
    order: Buffer,
    count: usize,
    size: usize,
    source: Source,
    full: Slot,
    tail: Option<Slot>,
}

#[derive(Debug)]
struct Slot {
    indices: GpuTensor,
    features: GpuTensor,
    targets: GpuTensor,
    max_label: usize,
    gather: Dispatch,
}

#[derive(Debug)]
struct Source {
    data: Buffer,
    labels: Buffer,
    lut: Option<Buffer>,
    outputs: usize,
    sequential: bool,
}
impl Source {
    fn gather(
        &self,
        indices: &GpuTensor,
        features: &GpuTensor,
        labels: &GpuTensor,
    ) -> Result<Dispatch> {
        let gpu = &features.gpu;
        let count = features.numel() as u32;
        let outputs = self.outputs;
        let groups = count.max(labels.numel() as u32).div_ceil(256);
        gpu.prepare(
            &gpu.0.gather,
            &[
                features.numel().div_euclid(features.shape[0]) as u32,
                self.lut.is_some() as u32 | ((self.sequential as u32) << 1),
                count,
                outputs as u32,
            ],
            &[
                &self.data,
                &self.labels,
                &indices.buffer,
                self.lut.as_ref().unwrap_or(&gpu.0.dummy),
                &features.buffer,
                &labels.buffer,
            ],
            [groups.min(65535), groups.div_ceil(65535)],
        )
    }
}

impl Slot {
    fn new(data: &GpuSamples, source: &Source, rows: usize, max: usize) -> Result<Self> {
        let gpu = &data.gpu;
        let indices = gpu.allocate(&[if source.sequential { 1 } else { rows }])?;
        let mut shape = vec![rows];
        shape.extend(&data.sample_shape);
        let mut features = gpu.allocate(&shape)?;
        features.tokens = data.tokens;
        let outputs = data.regression.unwrap_or(0);
        let labels = gpu.allocate(&[rows, outputs.max(1)])?;
        let gather = source.gather(&indices, &features, &labels)?;
        Ok(Self {
            indices,
            features,
            targets: labels,
            max_label: max,
            gather,
        })
    }
}

impl GpuSamples {
    /// Upload only the selected row numbers. Repeats, shuffled subsets and short tails are supported.
    pub fn batches(&self, indices: &[usize], batch: usize) -> Result<GpuBatches> {
        if batch == 0 || indices.is_empty() {
            return Err(invalid(
                "expected positive batch size and nonempty sample order",
            ));
        }
        let gpu = &self.gpu;
        gpu.bytes(&[indices.len()])?;
        let mut max = 0;
        let mut order = Vec::with_capacity(indices.len());
        for &i in indices {
            if i >= self.rows {
                return Err(invalid("sample index out of range"));
            }
            if self.regression.is_none() {
                max = max.max(self.class_ids[i] as usize);
            }
            order.push(i as u32);
        }
        self.build_batches(&order, indices.len(), batch, max, false)
    }

    /// Traverse every sample once in storage order, uploading one offset per batch.
    pub fn sequential_batches(&self, batch: usize) -> Result<GpuBatches> {
        if batch == 0 || self.rows == 0 {
            return Err(invalid("expected positive batch size and nonempty dataset"));
        }
        let max = self.class_ids.iter().copied().max().unwrap_or(0) as usize;
        let offsets: Vec<_> = (0..self.rows).step_by(batch).map(|r| r as u32).collect();
        self.build_batches(&offsets, self.rows, batch, max, true)
    }

    fn build_batches(
        &self,
        order: &[u32],
        count: usize,
        batch: usize,
        max: usize,
        sequential: bool,
    ) -> Result<GpuBatches> {
        let gpu = &self.gpu;
        let size = batch.min(count);
        let rem = count % size;
        let source = Source {
            data: self.data.clone(),
            labels: self.labels.clone(),
            lut: self.lut.clone(),
            outputs: self.regression.unwrap_or(0),
            sequential,
        };
        Ok(GpuBatches {
            gpu: gpu.clone(),
            count,
            size,
            order: gpu.init(order, Usage::COPY_SRC),
            full: Slot::new(self, &source, size, max)?,
            tail: (rem != 0)
                .then(|| Slot::new(self, &source, rem, max))
                .transpose()?,
            source,
        })
    }
}

impl Gpu {
    /// Upload a batch-first F32 dataset and rank-two regression targets once.
    pub fn regression(&self, x: &Tensor, targets: &Tensor) -> Result<GpuSamples> {
        GpuSamples::regression(&self.sample_input(x)?, &self.upload(targets)?)
    }

    /// Upload classification inputs and labels once, preserving non-batch axes.
    pub fn samples(&self, x: &Tensor, labels: &[usize]) -> Result<GpuSamples> {
        GpuSamples::new(&self.sample_input(x)?, labels)
    }

    fn sample_input(&self, x: &Tensor) -> Result<GpuTensor> {
        if x.dtype() == xiyiml::DType::I64 {
            self.tokens(x)
        } else {
            self.upload(x)
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Prediction {
    Logits,
    Classes,
    Accuracy,
}

struct Evaluation {
    commands: Program,
    output: GpuTensor,
}

impl GpuBatches {
    pub fn steps(&self) -> usize {
        self.count.div_ceil(self.size)
    }

    fn select(&self, index: usize, encoder: &mut CommandEncoder) -> usize {
        let is_tail = index + 1 == self.steps() && self.tail.is_some();
        let slot = if is_tail {
            self.tail.as_ref().unwrap()
        } else {
            &self.full
        };
        encoder.copy_buffer_to_buffer(
            &self.order,
            index as u64 * self.full.indices.buffer.size(),
            &slot.indices.buffer,
            0,
            slot.indices.buffer.size(),
        );
        usize::from(is_tail)
    }

    fn validate(
        &self,
        slot: &Slot,
        [rows, cols]: [usize; 2],
        classes: &mut Option<usize>,
        check_labels: bool,
    ) -> Result<()> {
        if rows != slot.features.shape[0] || classes.is_some_and(|c| c != cols) {
            return Err(invalid(
                "expected one output row per sample and a fixed output width",
            ));
        }
        if check_labels {
            if self.source.outputs != 0 {
                if self.source.outputs != cols {
                    return Err(invalid("regression output width does not match targets"));
                }
            } else if slot.max_label >= cols {
                return Err(invalid("class index outside model output range"));
            }
        }
        *classes = Some(cols);
        Ok(())
    }

    /// Keep logits on the device. Reuse this order for evaluation or training.
    pub fn predict(&self, net: &Accelerated<'_>) -> Result<GpuTensor> {
        self.evaluate(net, Prediction::Logits, |gpu, enc, result| {
            gpu.submit(enc);
            Ok(result)
        })
    }

    /// Read only one class index per sample, without collecting dataset-sized logits.
    pub fn predict_classes(&self, net: &Accelerated<'_>) -> Result<Vec<usize>> {
        self.classify(net, Prediction::Classes)
    }

    /// Compute top-1 accuracy on the device. Only the correct count is read back.
    pub fn accuracy(&self, net: &Accelerated<'_>) -> Result<f64> {
        if self.source.outputs != 0 {
            return Err(invalid("accuracy requires class labels"));
        }
        Ok(self.classify(net, Prediction::Accuracy)?[0] as f64 / self.count as f64)
    }

    fn classify(&self, net: &Accelerated<'_>, mode: Prediction) -> Result<Vec<usize>> {
        self.evaluate(net, mode, |gpu, enc, result| {
            let bytes = result.buffer.size();
            gpu.finish_readback(
                enc,
                bytes,
                |e, b| e.copy_buffer_to_buffer(&result.buffer, 0, b, 0, bytes),
                |data| {
                    Ok(bytemuck::try_cast_slice::<u8, u32>(data)
                        .map_err(backend)?
                        .iter()
                        .map(|&v| v as usize)
                        .collect())
                },
            )
        })
    }

    fn evaluate<T>(
        &self,
        net: &Accelerated<'_>,
        mode: Prediction,
        finish: impl FnOnce(&Gpu, CommandEncoder, GpuTensor) -> Result<T>,
    ) -> Result<T> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid(
                "resident epochs and evaluation require independent submission",
            ));
        }
        let gpu = &self.gpu;
        let score = mode == Prediction::Accuracy;
        let count = score.then(|| gpu.allocate(&[1])).transpose()?;
        let mut plans = Vec::with_capacity(2);
        let mut classes = None;
        for slot in std::iter::once(&self.full).chain(&self.tail) {
            let (forward, logits) = net.bind_inference(&slot.features)?.into_program();
            let [rows, cols] = logits.matrix()?;
            self.validate(slot, [rows, cols], &mut classes, score)?;
            // Collapse gather, inference and top-1 into one reusable pass per batch shape.
            let (commands, output) = gpu.trace(|| {
                gpu.record(|enc| {
                    slot.gather.encode(enc);
                    forward.encode(enc);
                    if mode == Prediction::Logits {
                        return Ok(logits);
                    }
                    let output = match &count {
                        Some(total) => total.clone(),
                        None => gpu.allocate(&[rows])?,
                    };
                    let groups = (rows as u32).div_ceil(128);
                    gpu.dispatch(
                        enc,
                        &gpu.0.classify,
                        &[cols as u32, 0, rows as u32, score as u32],
                        &[&logits.buffer, &output.buffer, &slot.targets.buffer],
                        [groups.min(65535), groups.div_ceil(65535)],
                    )?;
                    Ok(output)
                })
            })?;
            plans.push(Evaluation { commands, output });
        }
        let width = if mode == Prediction::Logits {
            classes.unwrap()
        } else {
            1
        };
        let result = match count {
            Some(total) => total,
            None if mode == Prediction::Logits => gpu.allocate(&[self.count, width])?,
            None => gpu.allocate(&[self.count])?,
        };
        for start in (0..self.steps()).step_by(32) {
            let end = self.steps().min(start + 32);
            let mut enc = CommandEncoder::new(gpu);
            for i in start..end {
                let plan = &plans[self.select(i, &mut enc)];
                plan.commands.encode(&mut enc);
                if !score {
                    enc.copy_buffer_to_buffer(
                        &plan.output.buffer,
                        0,
                        &result.buffer,
                        (i * self.size * width) as u64 * 4,
                        plan.output.buffer.size(),
                    );
                }
            }
            if end == self.steps() {
                return finish(gpu, enc, result);
            }
            gpu.submit(enc);
        }
        Err(invalid("empty evaluation"))
    }

    /// Train in this sample order without host waits. Returns one sample-weighted F32 mean per epoch.
    pub fn train_epochs(
        &self,
        net: &mut Accelerated<'_>,
        epochs: usize,
        lr: f32,
    ) -> Result<GpuTensor> {
        self.train_with(net, epochs, Update::sgd(lr)?)
    }

    pub(crate) fn train_with(
        &self,
        net: &mut Accelerated<'_>,
        epochs: usize,
        opt: Update<'_>,
    ) -> Result<GpuTensor> {
        let (enc, history) = self.train_resident(net, Some(epochs), opt)?;
        self.gpu.submit(enc);
        Ok(history)
    }

    // Without a history buffer the caller reads the batch losses for an F64 mean.
    fn train_resident(
        &self,
        net: &mut Accelerated<'_>,
        history_len: Option<usize>,
        opt: Update<'_>,
    ) -> Result<(CommandEncoder, GpuTensor)> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid(
                "resident epochs and evaluation require independent submission",
            ));
        }
        let epochs = history_len.unwrap_or(1);
        if epochs == 0 || !net.supports_training() {
            return Err(invalid(
                "expected positive epoch count, learning rate and trainable model",
            ));
        }
        let mut classes = None;
        let steps = self.steps();
        let total = epochs
            .checked_mul(steps)
            .ok_or_else(|| invalid("step count overflow"))?;
        let losses = self.gpu.allocate(&[steps])?;
        let history = history_len.map(|n| self.gpu.allocate(&[n])).transpose()?;
        let bind = |slot: &Slot| {
            net.bind_batch(
                &slot.features,
                self.source.outputs == 0,
                opt,
                |x, y, shape| {
                    self.validate(slot, shape, &mut classes, true)?;
                    self.source.gather(&slot.indices, x, y)
                },
            )
        };
        let plans = std::iter::once(&self.full)
            .chain(&self.tail)
            .map(bind)
            .collect::<Result<Vec<_>>>()?;
        let params = opt.schedule(&self.gpu, total)?;
        let mut enc = CommandEncoder::new(&self.gpu);
        for step in 0..total {
            if step > 0 && step.is_multiple_of(16) {
                self.gpu.submit(enc);
                enc = CommandEncoder::new(&self.gpu);
            }
            let i = step % steps;
            let (program, loss) = &plans[self.select(i, &mut enc)];
            opt.set_step(&mut enc, params.as_ref(), step);
            program.encode(&mut enc);
            enc.copy_buffer_to_buffer(&loss.buffer, 0, &losses.buffer, i as u64 * 4, 4);
            if i + 1 == steps
                && let Some(history) = &history
            {
                self.gpu.dispatch(
                    &mut enc,
                    &self.gpu.0.epoch,
                    &[
                        steps as u32,
                        self.size as u32,
                        self.count as u32,
                        (step / steps) as u32,
                    ],
                    &[&losses.buffer, &history.buffer],
                    [1, 1],
                )?;
            }
        }
        Ok((enc, history.unwrap_or(losses)))
    }

    /// Read just the epoch means in one transfer, after all updates have been submitted.
    pub fn fit(&self, net: &mut Accelerated<'_>, epochs: usize, lr: f32) -> Result<Vec<f64>> {
        let means = self.train_epochs(net, epochs, lr)?.to_cpu()?.data();
        if means.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite epoch loss after GPU training"));
        }
        Ok(means)
    }

    /// Read all scalar losses once, then compute the sample-weighted mean in F64.
    pub fn train_epoch(&self, net: &mut Accelerated<'_>, lr: f32) -> Result<f64> {
        let (enc, losses) = self.train_resident(net, None, Update::sgd(lr)?)?;
        let bytes = losses.buffer.size();
        self.gpu.finish_readback(
            enc,
            bytes,
            |e, b| e.copy_buffer_to_buffer(&losses.buffer, 0, b, 0, bytes),
            |data| {
                weighted_mean(
                    bytemuck::try_cast_slice::<u8, f32>(data)
                        .map_err(backend)?
                        .iter()
                        .copied()
                        .map(f64::from),
                    self.count,
                    self.size,
                )
            },
        )
    }
}

impl Accelerated<'_> {
    pub fn train_epoch(
        &mut self,
        data: &GpuSamples,
        indices: &[usize],
        batch: usize,
        lr: f32,
    ) -> Result<f64> {
        if data.regression.is_none()
            && data.sample_shape.len() == 1
            && let Ok(mlp) = self.mlp_mut()
        {
            return mlp.train_epoch(data, indices, batch, lr);
        }
        data.batches(indices, batch)?.train_epoch(self, lr)
    }
    pub fn predict_batches(
        &self,
        data: &GpuSamples,
        indices: &[usize],
        batch: usize,
    ) -> Result<GpuTensor> {
        data.batches(indices, batch)?.predict(self)
    }
}
