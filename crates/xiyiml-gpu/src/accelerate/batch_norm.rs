use super::*;
use training::LayerStep;
mod frame;

#[derive(Debug, Clone)]
pub(super) struct BatchNorm {
    pub(super) framewise: bool,
    pub(super) local_training: bool,
    pub(super) dimensions: usize,
    pub(super) channels: usize,
    pub(super) eps: f32,
    pub(super) momentum: f32,
    pub(super) mode: u32,
    pub(super) params: Vec<GpuTensor>,
    pub(super) running: Vec<(Tensor, GpuTensor)>,
}

pub(super) fn decode_count(data: &Tensor) -> Result<Tensor> {
    let values = data.data();
    if values.len() != 5 || values[3] >= 32768. {
        return Err(invalid("batch counter overflows I64"));
    }
    let count = values[..4]
        .iter()
        .rev()
        .fold(0i64, |a, &v| (a << 16) | v as i64);
    Tensor::from_i64(vec![count], vec![])
}

pub(super) fn upload_count(gpu: &Gpu, counter: &Tensor, training: bool) -> Result<GpuTensor> {
    if counter.dtype() != xiyiml::DType::I64 || !counter.shape().is_empty() || !counter.is_leaf() {
        return Err(invalid("batch counter must be an I64 scalar leaf"));
    }
    let n = counter.data_i64()?[0];
    if n < 0 || (training && n == i64::MAX) {
        return Err(invalid("invalid or overflowing batch counter"));
    }
    let mut words = (0..4)
        .map(|i| ((n >> (16 * i)) & 65535) as f32)
        .collect::<Vec<_>>();
    words.push(0.);
    gpu.upload(&Tensor::from_f32_values(words, vec![5])?)
}

impl BatchNorm {
    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let sync = any.downcast_ref::<nn::SyncBatchNorm>();
        if sync.is_some_and(|s| s.process_group().world_size() > 1 && s.is_training()) {
            return Err(invalid(
                "use GpuTensor::sync_batch_norm for multi-rank training outside a captured graph",
            ));
        }
        let frames = any
            .downcast_ref::<xiyiml::snn::layer::FrameBatchNorm2d>()
            .filter(|v| v.is_dynamic());
        let ordered = any.downcast_ref::<xiyiml::snn::layer::MultiStep<nn::BatchNorm2d>>();
        let layer = any
            .downcast_ref::<nn::BatchNorm1d>()
            .or_else(|| any.downcast_ref::<nn::BatchNorm2d>().map(|l| &**l))
            .or_else(|| any.downcast_ref::<nn::BatchNorm3d>().map(|l| &**l))
            .or_else(|| frames.map(|v| &*v.module))
            .or_else(|| ordered.map(|v| &*v.module))
            .or_else(|| sync.map(nn::SyncBatchNorm::local_norm));
        let Some(l) = layer else { return Ok(None) };
        let eps = l.eps() as f32;
        if !eps.is_finite() || eps <= 0. {
            return Err(invalid("invalid batch norm epsilon"));
        }
        let channels = l.num_features();
        let upload = |t: &Tensor| {
            if t.shape() != [channels] || !t.is_leaf() {
                return Err(invalid("expected batch norm channel-shaped leaves"));
            }
            gpu.upload(t)
        };
        let params = l
            .parameters()
            .iter()
            .map(upload)
            .collect::<Result<Vec<_>>>()?;
        let mut running = Vec::new();
        let mut mode = 0;
        if l.tracks_running_stats() {
            mode = if l.is_training() { 1 } else { 2 };
            for t in [&l.running_mean, &l.running_var] {
                running.push((t.clone(), upload(t)?));
            }
            let counter = &l.num_batches_tracked;
            running.push((counter.clone(), upload_count(gpu, counter, mode == 1)?));
        }
        Ok(Some(Self {
            framewise: frames.is_some() || ordered.is_some(),
            local_training: sync.is_none_or(|s| s.process_group().world_size() == 1),
            dimensions: if sync.is_some() { 0 } else { l.dimensions() },
            channels,
            eps,
            momentum: l.running_momentum().unwrap_or(-1.) as f32,
            mode,
            params,
            running,
        }))
    }

    pub(super) fn checked_samples(
        shape: &[usize],
        numel: usize,
        dimensions: usize,
        channels: usize,
        mode: u32,
    ) -> Result<usize> {
        if !(match dimensions {
            0 => shape.len() >= 2,
            1 => matches!(shape.len(), 2 | 3),
            d => shape.len() == d + 2,
        }) || shape[1] != channels
        {
            return Err(Error::InvalidShape(
                "batch norm input rank/channels mismatch".into(),
            ));
        }
        let samples = numel / channels;
        if mode != 2 && samples < 2 {
            return Err(Error::InvalidShape(
                "batch norm training requires two values per channel".into(),
            ));
        }
        Ok(samples)
    }

    pub(super) fn config(&self, x: &GpuTensor, dx: bool) -> Result<[u32; 8]> {
        let shape = x.shape();
        let samples =
            Self::checked_samples(shape, x.numel(), self.dimensions, self.channels, self.mode)?;
        Ok([
            self.channels as u32,
            (samples / shape[0]) as u32,
            samples as u32,
            !self.params.is_empty() as u32,
            self.eps.to_bits(),
            self.momentum.to_bits(),
            self.mode,
            dx as u32,
        ])
    }

    pub(super) fn history(&self, gpu: &Gpu, i: usize) -> Result<GpuTensor> {
        self.running
            .get(i)
            .map_or_else(|| gpu.allocate(&[1]), |(_, d)| Ok(d.clone()))
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        if self.framewise {
            return self.frame_forward(x);
        }
        let p = self.config(x, false)?;
        let gpu = &x.gpu;
        let mean = self.history(gpu, 0)?;
        let var = self.history(gpu, 1)?;
        let counter = self.history(gpu, 2)?;
        let w = self.params.first().map_or(&gpu.0.dummy, |v| &v.buffer);
        let b = self.params.get(1).map_or(&gpu.0.dummy, |v| &v.buffer);
        let groups = if self.mode == 2 {
            (x.numel() as u32).div_ceil(128)
        } else {
            p[0]
        };
        let output = gpu.allocate(x.shape())?;
        gpu.record(|enc| {
            if self.mode == 1 {
                gpu.dispatch(enc, &gpu.0.batch_norm[0], &p, &[&counter.buffer], [1, 1])?;
            }
            gpu.dispatch(
                enc,
                &gpu.0.batch_norm[1],
                &p,
                &[
                    &counter.buffer,
                    &x.buffer,
                    w,
                    b,
                    &mean.buffer,
                    &var.buffer,
                    &output.buffer,
                ],
                [groups.min(65535), groups.div_ceil(65535)],
            )?;
            Ok(output)
        })
    }

    pub(super) fn reverse(
        &self,
        x: &GpuTensor,
        grad: &GpuTensor,
        params: &[Tensor],
        step: &mut LayerStep<'_>,
        need_input: bool,
    ) -> Result<Option<GpuTensor>> {
        let (dx, grads) = self.gradients(x, grad, need_input)?;
        for (i, (parameter, gradient)) in params.iter().zip(&grads).enumerate() {
            if parameter.requires_grad() {
                step.apply(i, &self.params[i], gradient)?;
            }
        }
        Ok(dx)
    }

    pub(super) fn gradients(
        &self,
        x: &GpuTensor,
        grad: &GpuTensor,
        need_input: bool,
    ) -> Result<(Option<GpuTensor>, [GpuTensor; 2])> {
        if self.framewise {
            return self.frame_gradients(x, grad, need_input);
        }
        let p = self.config(x, need_input)?;
        let gpu = &x.gpu;
        let mean = self.history(gpu, 0)?;
        let var = self.history(gpu, 1)?;
        let w = self.params.first().map_or(&gpu.0.dummy, |v| &v.buffer);
        let dx = gpu.allocate(if need_input { x.shape() } else { &[1] })?;
        let width = if self.params.is_empty() {
            1
        } else {
            self.channels
        };
        let dw = gpu.allocate(&[width])?;
        let db = gpu.allocate(&[width])?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.batch_norm[2],
                &p,
                &[
                    &dw.buffer,
                    &x.buffer,
                    w,
                    &grad.buffer,
                    &mean.buffer,
                    &var.buffer,
                    &dx.buffer,
                    &db.buffer,
                ],
                [p[0].min(65535), p[0].div_ceil(65535)],
            )
        })?;
        Ok((need_input.then_some(dx), [dw, db]))
    }
}
