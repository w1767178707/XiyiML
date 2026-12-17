use super::*;
mod resident;
pub use resident::GpuBatches;
use xiyiml::datasets::ImageDataset;

/// Immutable classification or regression data on one GPU. All index lists refer to sample rows.
#[derive(Debug)]
pub struct GpuSamples {
    gpu: Gpu,
    data: Buffer,
    tokens: Option<crate::embedding::TokenInfo>,
    labels: Buffer,
    lut: Option<Buffer>,
    width: usize,
    sample_shape: Vec<usize>,
    rows: usize,
    class_ids: Vec<u32>,
    regression: Option<usize>,
}

impl GpuSamples {
    /// Keep a batch-first F32 buffer and upload one label per sample.
    pub fn new(features: &GpuTensor, labels: &[usize]) -> Result<Self> {
        if features.shape.len() < 2 {
            return Err(invalid("expected a batch and at least one feature axis"));
        }
        let rows = features.shape[0];
        let width = features.numel() / rows;
        if labels.len() != rows || labels.iter().any(|&l| l > u32::MAX as usize) {
            return Err(invalid("expected one u32 label per sample"));
        }
        let gpu = &features.gpu;
        let ids: Vec<_> = labels.iter().map(|&x| x as u32).collect();
        Ok(Self {
            gpu: gpu.clone(),
            data: (*features.buffer).clone(),
            tokens: features.tokens,
            labels: gpu.init(&ids, Usage::STORAGE),
            lut: None,
            sample_shape: features.shape[1..].to_vec(),
            width,
            rows,
            class_ids: ids,
            regression: None,
        })
    }

    /// Store grayscale images at one byte per pixel. Gather converts to F32 using
    /// the same 256 normalized values as the CPU image reader.
    pub fn from_images(gpu: &Gpu, images: &ImageDataset) -> Result<Self> {
        let (pixels, labels) = images.as_bytes();
        let rows = images.len();
        let (height, width) = images.dimensions();
        let width = height
            .checked_mul(width)
            .ok_or_else(|| invalid("image width overflow"))?;
        if width == 0
            || pixels.len() > u32::MAX as usize
            || rows.checked_mul(width) != Some(pixels.len())
        {
            return Err(invalid("invalid GPU image sample count"));
        }
        gpu.bytes(&[rows])?;
        gpu.bytes(&[pixels.len().div_ceil(4)])?;
        let lut: Vec<_> = (0..=255u8)
            .map(|v| (f32::from(v) / 255.).to_bits())
            .collect();
        let ids: Vec<_> = labels.iter().map(|&x| u32::from(x)).collect();
        gpu.0
            .counters
            .upload
            .fetch_add(pixels.len() as u64, Ordering::Relaxed);
        let data = gpu
            .0
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grayscale pixels"),
                contents: pixels,
                usage: Usage::STORAGE,
            });
        Ok(Self {
            gpu: gpu.clone(),
            data,
            tokens: None,
            labels: gpu.init(&ids, Usage::STORAGE),
            lut: Some(gpu.init(&lut, Usage::STORAGE)),
            sample_shape: vec![width],
            width,
            rows,
            class_ids: ids,
            regression: None,
        })
    }

    /// Pair an existing device batch with [samples, outputs] MSE targets.
    pub fn regression(features: &GpuTensor, targets: &GpuTensor) -> Result<Self> {
        let gpu = &features.gpu;
        gpu.check(targets)?;
        let [rows, outputs] = targets.matrix()?;
        if features.shape.len() < 2 || features.shape[0] != rows {
            return Err(invalid(
                "features and regression targets need the same batch axis",
            ));
        }
        Ok(Self {
            gpu: gpu.clone(),
            data: (*features.buffer).clone(),
            tokens: features.tokens,
            labels: (*targets.buffer).clone(),
            lut: None,
            width: features.numel() / rows,
            sample_shape: features.shape[1..].to_vec(),
            rows,
            regression: Some(outputs),
            class_ids: Vec::new(),
        })
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.width]
    }

    pub fn sample_shape(&self) -> &[usize] {
        &self.sample_shape
    }

    pub fn with_sample_shape(mut self, shape: &[usize]) -> Result<Self> {
        if shape.is_empty() || self.gpu.bytes(shape)? != self.width as u64 * 4 {
            return Err(invalid("sample shape changes the number of features"));
        }
        self.sample_shape = shape.to_vec();
        Ok(self)
    }

    fn order(
        &self,
        model: &GpuMlp,
        indices: &[usize],
        batch: usize,
        training: bool,
    ) -> Result<Buffer> {
        if self.regression.is_some() {
            return Err(invalid("use GpuBatches for regression targets"));
        }
        if !Arc::ptr_eq(&self.gpu.0, &model.gpu.0) || self.width != model.layers[0].weight.shape[1]
        {
            return Err(invalid(
                "dataset and model need matching GPU context and input width",
            ));
        }
        if batch == 0 || indices.is_empty() {
            return Err(invalid(
                "expected nonempty in-range sample indices and positive batch size",
            ));
        }
        self.gpu.bytes(&[indices.len()])?;
        let classes = model.layers.last().unwrap().weight.shape[0];
        let mut ids = Vec::with_capacity(indices.len());
        for &i in indices {
            if i >= self.rows {
                return Err(invalid("sample index out of range"));
            }
            if training && self.class_ids[i] as usize >= classes {
                return Err(invalid("sample label outside model class range"));
            }
            ids.push(i as u32);
        }
        Ok(self.gpu.init(&ids, Usage::COPY_SRC))
    }
}

struct Batch {
    plan: Arc<Plan>,
    indices: GpuTensor,
    gather: Dispatch,
}

impl Batch {
    fn new(
        samples: &GpuSamples,
        model: &GpuMlp,
        rows: usize,
        opt: Option<Update<'_>>,
    ) -> Result<Self> {
        let gpu = &samples.gpu;
        let plan = model.plan(rows, true, opt)?;
        let indices = gpu.allocate(&[rows])?;
        let labels = match &plan.target {
            Some(t) => t.clone(),
            None => gpu.allocate(&[rows])?,
        };
        let width = samples.width as u32;
        let count = rows as u32 * width;
        let groups = count.div_ceil(256);
        let gather = gpu.prepare(
            &gpu.0.gather,
            &[width, samples.lut.is_some() as u32, count, 0],
            &[
                &samples.data,
                &samples.labels,
                &indices.buffer,
                samples.lut.as_ref().unwrap_or(&gpu.0.dummy),
                &plan.input.buffer,
                &labels.buffer,
            ],
            [groups.min(65535), groups.div_ceil(65535)],
        )?;
        Ok(Self {
            plan,
            indices,
            gather,
        })
    }

    fn encode(
        &self,
        enc: &mut CommandEncoder,
        order: &Buffer,
        start: usize,
        out: &GpuTensor,
        offset: usize,
    ) {
        enc.copy_buffer_to_buffer(
            order,
            start as u64 * 4,
            &self.indices.buffer,
            0,
            self.indices.buffer.size(),
        );
        enc.compute(std::iter::once(&self.gather).chain(&self.plan.ops));
        let result = &self.plan.result.buffer;
        enc.copy_buffer_to_buffer(result, 0, &out.buffer, offset as u64 * 4, result.size());
    }
}

impl GpuMlp {
    /// Return logits in the requested order. Repetitions and subsets are allowed.
    pub fn predict_batches(
        &self,
        data: &GpuSamples,
        indices: &[usize],
        batch: usize,
    ) -> Result<GpuTensor> {
        self.batches(data, indices, batch, None)
    }

    /// Run an SGD epoch in the given order, synchronizing once to report sample-mean loss.
    pub fn train_epoch(
        &mut self,
        data: &GpuSamples,
        indices: &[usize],
        batch: usize,
        lr: f32,
    ) -> Result<f64> {
        let losses = self.batches(data, indices, batch, Some(Update::sgd(lr)?))?;
        epoch_mean(&losses, indices.len(), batch)
    }

    pub(super) fn batches(
        &self,
        data: &GpuSamples,
        indices: &[usize],
        batch: usize,
        opt: Option<Update<'_>>,
    ) -> Result<GpuTensor> {
        let gpu = &self.gpu;
        let order = data.order(self, indices, batch, opt.is_some())?;
        let batch = batch.min(indices.len());
        let steps = indices.len().div_ceil(batch);
        let cols = self.layers.last().unwrap().weight.shape[0];
        let out = if opt.is_some() {
            gpu.allocate(&[steps])?
        } else {
            gpu.allocate(&[indices.len(), cols])?
        };
        let params = opt.map(|o| o.schedule(gpu, steps)).transpose()?.flatten();
        let full = Batch::new(data, self, batch, opt)?;
        let remainder = indices.len() % batch;
        let tail = (remainder != 0)
            .then(|| Batch::new(data, self, remainder, opt))
            .transpose()?;
        // Validate both batch shapes before any weight writes. Bound command memory.
        const BLOCK: usize = 32;
        for start in (0..steps).step_by(BLOCK) {
            gpu.record(|enc| {
                for i in start..steps.min(start + BLOCK) {
                    let work = if i + 1 == steps {
                        tail.as_ref().unwrap_or(&full)
                    } else {
                        &full
                    };
                    if let Some(optimizer) = opt {
                        optimizer.set_step(enc, params.as_ref(), i);
                    }
                    work.encode(
                        enc,
                        &order,
                        i * batch,
                        &out,
                        if opt.is_some() { i } else { i * batch * cols },
                    );
                }
                Ok(())
            })?;
        }
        Ok(out)
    }
}

pub(super) fn epoch_mean(losses: &GpuTensor, rows: usize, batch: usize) -> Result<f64> {
    weighted_mean(losses.to_cpu()?.data().into_iter(), rows, batch)
}

fn weighted_mean(losses: impl Iterator<Item = f64>, rows: usize, batch: usize) -> Result<f64> {
    let mut total = 0.;
    for (i, loss) in losses.enumerate() {
        total += loss * (rows - i * batch).min(batch) as f64;
    }
    if !total.is_finite() {
        return Err(invalid("nonfinite epoch loss after GPU training"));
    }
    Ok(total / rows as f64)
}
