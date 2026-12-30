use super::*;
use std::cell::RefCell;
use xiyiml::nn::{FractionalPoolOutput, Module};

pub(crate) type HostStream = std::sync::Arc<std::sync::Mutex<xiyiml::random::Rng>>;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Spec {
    D2([usize; 2], FractionalPoolOutput<2>),
    D3([usize; 3], FractionalPoolOutput<3>),
}

#[derive(Debug, Clone)]
pub(super) struct Fractional<'a> {
    source: &'a dyn Module,
    host: HostStream,
    config: Spec,
    stream: Buffer,
    saved: RefCell<Option<GpuFractionalPool>>,
}

impl<'a> Fractional<'a> {
    pub(super) fn lower(gpu: &Gpu, any: &'a dyn Any) -> Result<Option<Self>> {
        let (config, source, host): (_, &dyn Module, _) =
            if let Some(l) = any.downcast_ref::<nn::FractionalMaxPool2d>() {
                (
                    Spec::D2(l.kernel_size(), l.output_spec()),
                    l,
                    l.shared_rng(),
                )
            } else if let Some(l) = any.downcast_ref::<nn::FractionalMaxPool3d>() {
                (
                    Spec::D3(l.kernel_size(), l.output_spec()),
                    l,
                    l.shared_rng(),
                )
            } else {
                return Ok(None);
            };
        Ok(Some(Self {
            source,
            host,
            config,
            stream: gpu.rng_stream(source)?,
            saved: RefCell::default(),
        }))
    }

    pub(super) fn layout(&self, input: &[usize]) -> Result<([u32; 24], Vec<usize>)> {
        self.config.layout(input)
    }

    pub(super) fn packed(&self) -> (Spec, Buffer, HostStream) {
        (self.config, self.stream.clone(), self.host.clone())
    }
    pub(super) fn stream(&self) -> &Buffer {
        &self.stream
    }

    pub(super) fn checkpoint_stream(&self) -> (&Buffer, String) {
        (&self.stream, format!("fractional/{:?}", self.config))
    }

    pub(super) fn sync_rng(&self, gpu: &Gpu) -> Result<()> {
        gpu.sync_rng_stream(self.source, &self.stream)
    }

    pub(super) fn jvp(&self, dx: &GpuTensor) -> Result<GpuTensor> {
        let saved = self.saved.borrow();
        let pass = saved
            .as_ref()
            .ok_or_else(|| invalid("missing fractional pooling forward"))?;
        max_jvp(
            &pass.uniform,
            &dx.gpu.0.dummy,
            dx,
            &pass.indices.buffer,
            pass.output.shape(),
        )
    }

    pub(super) fn run(&self, x: &GpuTensor, dy: Option<&GpuTensor>) -> Result<GpuTensor> {
        if let Some(dy) = dy {
            return self
                .saved
                .take()
                .ok_or_else(|| invalid("missing fractional pooling forward"))?
                .backward(dy);
        }
        let samples = Samples::Stream(&self.stream);
        let result = match self.config {
            Spec::D2(k, o) => pool(x, k, o, samples)?,
            Spec::D3(k, o) => pool(x, k, o, samples)?,
        };
        let output = result.output.clone();
        self.saved.replace(Some(result));
        Ok(output)
    }
}

impl Spec {
    pub(crate) fn layout(self, input: &[usize]) -> Result<([u32; 24], Vec<usize>)> {
        match self {
            Spec::D2(k, o) => layout(input, k, o),
            Spec::D3(k, o) => layout(input, k, o),
        }
    }
}

pub(crate) enum Samples<'a> {
    Stream(&'a Buffer),
    Fixed(&'a Tensor),
}

/// Output and exact selections retained on the GPU for a fractional max pool VJP.
#[derive(Debug, Clone)]
pub struct GpuFractionalPool {
    pub output: GpuTensor,
    input_shape: Vec<usize>,
    indices: GpuTensor,
    samples: GpuTensor,
    uniform: Buffer,
}

impl GpuFractionalPool {
    /// Download plane-local native integer indices without F32 conversion.
    pub fn indices(&self) -> Result<Tensor> {
        pool_indices(&self.indices)
    }

    pub fn backward(&self, dy: &GpuTensor) -> Result<GpuTensor> {
        let gpu = &self.indices.gpu;
        gpu.check(dy)?;
        if dy.shape() != self.indices.shape() {
            return Err(Error::InvalidShape(
                "fractional pooling gradient must match output".into(),
            ));
        }
        let dx = gpu.allocate(&self.input_shape)?;
        gpu.record(|enc| {
            gpu.bind(
                &gpu.0.pooling[5],
                &self.uniform,
                &[
                    &dx.buffer,
                    &dy.buffer,
                    &self.samples.buffer,
                    &self.indices.buffer,
                ],
                grid_128(dx.numel()),
            )?
            .encode(enc);
            Ok(dx)
        })
    }
}

fn layout<const D: usize>(
    input: &[usize],
    kernel: [usize; D],
    output: FractionalPoolOutput<D>,
) -> Result<([u32; 24], Vec<usize>)> {
    if input.len() != D + 1 && input.len() != D + 2 {
        return Err(Error::InvalidShape(
            "fractional pooling spatial rank mismatch".into(),
        ));
    }
    let (prefix, spatial) = input.split_at(input.len() - D);
    let size = output.dimensions(&spatial.try_into().unwrap(), &kernel)?;
    let mut shape = prefix.to_vec();
    shape.extend(size);
    let mut p = [0; 24];
    p[..3].copy_from_slice(&dimensions(spatial, 1)?);
    p[4..7].copy_from_slice(&dimensions(&size, 1)?);
    p[7] = D as u32;
    p[8..11].copy_from_slice(&dimensions(&kernel, 1)?);
    for i in 0..3 {
        let alpha = (p[i] - p[8 + i]) as f32 / (p[4 + i] - 1).max(1) as f32;
        p[12 + i] = alpha.to_bits();
    }
    let planes = prefix.iter().product::<usize>();
    p[15] = planes as u32;
    p[20..23].fill(1);
    Ok((p, shape))
}

fn pool<const D: usize>(
    x: &GpuTensor,
    kernel: [usize; D],
    output: FractionalPoolOutput<D>,
    source: Samples<'_>,
) -> Result<GpuFractionalPool> {
    let gpu = &x.gpu;
    let (p, shape) = layout(x.shape(), kernel, output)?;
    gpu.bytes(&shape)?;
    let planes = p[15] as usize;
    let samples = match source {
        Samples::Stream(_) => gpu.allocate(&[planes, D])?,
        Samples::Fixed(t) => upload_samples(gpu, x.shape(), planes, D, t)?,
    };
    let output = gpu.allocate(&shape)?;
    let indices = gpu.allocate(&shape)?;
    let uniform = gpu.init(&p, Usage::UNIFORM);
    gpu.record(|enc| {
        if let Samples::Stream(state) = source {
            gpu.bind(
                &gpu.0.pooling[3],
                &uniform,
                &[&samples.buffer, state],
                [1, 1],
            )?
            .encode(enc);
        }
        gpu.bind(
            &gpu.0.pooling[4],
            &uniform,
            &[&output.buffer, &x.buffer, &samples.buffer, &indices.buffer],
            grid_128(output.numel()),
        )?
        .encode(enc);
        Ok(GpuFractionalPool {
            output,
            input_shape: x.shape.clone(),
            indices,
            samples,
            uniform,
        })
    })
}

impl Gpu {
    /// Fixed F32 samples in W,H order. Accelerating the layer uses a resident seeded stream instead.
    pub fn fractional_max_pool2d(
        &self,
        x: &GpuTensor,
        layer: &nn::FractionalMaxPool2d,
        samples: &Tensor,
    ) -> Result<GpuFractionalPool> {
        self.check(x)?;
        pool(
            x,
            layer.kernel_size(),
            layer.output_spec(),
            Samples::Fixed(samples),
        )
    }

    /// Fixed F32 samples in T,H,W order. Only the samples are uploaded.
    pub fn fractional_max_pool3d(
        &self,
        x: &GpuTensor,
        layer: &nn::FractionalMaxPool3d,
        samples: &Tensor,
    ) -> Result<GpuFractionalPool> {
        self.check(x)?;
        pool(
            x,
            layer.kernel_size(),
            layer.output_spec(),
            Samples::Fixed(samples),
        )
    }
}

pub(crate) fn pool_indices(t: &GpuTensor) -> Result<Tensor> {
    t.gpu.readback(
        t.buffer.size(),
        |enc, buf| enc.copy_buffer_to_buffer(&t.buffer, 0, buf, 0, t.buffer.size()),
        |bytes| {
            let values = bytemuck::try_cast_slice::<u8, u32>(bytes).map_err(backend)?;
            Tensor::from_i64(
                values.iter().copied().map(i64::from).collect(),
                t.shape().to_vec(),
            )
        },
    )
}

pub(crate) fn upload_samples(
    gpu: &Gpu,
    input: &[usize],
    planes: usize,
    rank: usize,
    t: &Tensor,
) -> Result<GpuTensor> {
    let channels = input[input.len() - rank - 1];
    let shape = t.shape();
    if shape.len() != 3
        || shape[0] < planes / channels
        || shape[1] != channels
        || shape[2] != rank
        || !t.cpu_read(|v| v.iter().all(|x| (0.0..1.0).contains(x)), |_| false)?
    {
        return Err(invalid(
            "fractional pooling needs F32 samples in [0,1) shaped [N>=batch,C,rank]",
        ));
    }
    gpu.upload(t)
}
