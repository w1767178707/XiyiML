//! Keep double precision storage separate from GpuTensor so it can
//! never be passed to a kernel expecting a buffer of single-precision values.
use super::*;
use xiyiml::DType;

/// Double precision data, parameters or gradients, resident on the GPU.
#[derive(Clone, Debug)]
pub struct GpuCableTensor64 {
    pub(crate) tokens: Option<crate::embedding::TokenInfo>,
    pub(crate) gpu: Gpu,
    pub(crate) buffer: crate::storage::Storage,
    pub(crate) shape: Vec<usize>,
}

impl Gpu {
    pub(crate) fn check_cable_shape(&self, shape: &[usize]) -> Result<()> {
        let bytes = self.bytes(shape)?;
        self.bytes(&[bytes as usize / 4, 2]).map(drop)
    }
    /// Read a group of double precision tensors with one synchronization
    /// per staging buffer.
    pub fn download_f64(&self, tensors: &[&GpuCableTensor64]) -> Result<Vec<Tensor>> {
        for t in tensors {
            t.check(self)?;
        }
        graph64::download(self, tensors)
    }
    /// Upload a double precision tensor for resident graph and tensor operations.
    pub fn upload_f64(&self, t: &Tensor) -> Result<GpuCableTensor64> {
        self.upload_cable_f64(t)
    }
    /// Upload an F64 tensor without narrowing. Strided CPU views are supported.
    pub fn upload_cable_f64(&self, t: &Tensor) -> Result<GpuCableTensor64> {
        if !self.supports_cable_f64() || t.dtype() != DType::F64 {
            return Err(invalid(
                "double upload requires SHADER_F64 and an F64 tensor",
            ));
        }
        let shape = t.shape();
        self.check_cable_shape(&shape)?;
        let buffer = t.cpu_read(
            |_| Err(invalid("expected F64 cable tensor")),
            |values| {
                Ok(self.init(
                    bytemuck::cast_slice(values),
                    Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
                ))
            },
        )??;
        Ok(GpuCableTensor64 {
            tokens: None,
            gpu: self.clone(),
            buffer: buffer.into(),
            shape,
        })
    }
}

impl GpuCableTensor64 {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Synchronize and return a detached F64 CPU tensor.
    pub fn to_cpu(&self) -> Result<Tensor> {
        // A staging copy keeps no future binding to the source. Use the
        // snapshot path so a simple download doesn't retire its output lease.
        self.to_cpu_async()?.wait()
    }

    /// Zero-copy view with the same number of elements.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        if self.gpu.bytes(shape)? != self.buffer.size() / 2 {
            return Err(invalid("reshape changes HH tensor size"));
        }
        Ok(Self {
            shape: shape.to_vec(),
            gpu: self.gpu.clone(),
            buffer: self.buffer.clone(),
            tokens: self.tokens,
        })
    }
}

// Sealed within the cable module. The same shape checks, dispatch and tape
// logic serve both the ordinary training stack and the F64 entry points.
pub trait CableTensor: Clone {
    const DOUBLE: bool;
    fn upload(gpu: &Gpu, t: &Tensor) -> Result<Self>;
    fn download(gpu: &Gpu, tensors: &[&Self]) -> Result<Vec<Tensor>>;
    fn allocate(gpu: &Gpu, shape: &[usize]) -> Result<Self>;
    fn check(&self, gpu: &Gpu) -> Result<()>;
    fn token_info(&self) -> Option<(usize, bool)>;
    fn buffer(&self) -> &Buffer;
    fn readback_buffer(&self) -> &Buffer;
    fn shape(&self) -> &[usize];
    fn numel(&self) -> usize {
        self.shape().iter().product()
    }
    fn view(&self, shape: &[usize]) -> Result<Self>;
    fn gpu(&self) -> &Gpu;
}

pub(super) fn all_finite<'a, T: CableTensor + 'a>(
    gpu: &Gpu,
    tensors: impl Iterator<Item = &'a T>,
) -> Result<bool> {
    Ok(scan(gpu, tensors, None)?.0)
}

// A bound MSE step reads its loss and the failure flag together. A failed
// candidate update must not replace the weights, Adam moments or step count.
pub(super) enum UpdateCheck<'a> {
    Async,
    Checked,
    Mse(&'a GpuCableTensor64),
}

impl UpdateCheck<'_> {
    pub(super) fn finish<'a>(
        self,
        gpu: &Gpu,
        tensors: impl Iterator<Item = &'a GpuCableTensor64>,
    ) -> Result<Option<f64>> {
        let loss = match self {
            Self::Async => return Ok(None),
            Self::Checked => None,
            Self::Mse(value) => Some(value),
        };
        let (finite, value) = scan(gpu, tensors, loss)?;
        if !finite || value.is_some_and(|v| !v.is_finite()) {
            return Err(invalid(
                "nonfinite F64 loss, gradient, weight or optimizer state, skipped update",
            ));
        }
        Ok(value)
    }
}

fn scan<'a, T: CableTensor + 'a>(
    gpu: &Gpu,
    tensors: impl Iterator<Item = &'a T>,
    loss: Option<&GpuCableTensor64>,
) -> Result<(bool, Option<f64>)> {
    let variant = usize::from(T::DOUBLE);
    let kernel = gpu.cached_program(
        &gpu.0.cable_finite[variant],
        ["check_values"],
        &[],
        cable_source!(2 * variant, "cable_finite.wgsl"),
    )?;
    // A fresh storage buffer is zero-initialized. Only failing lanes write.
    let failed = gpu.allocate(&[1])?;
    let ops = tensors
        .map(|tensor| {
            tensor.check(gpu)?;
            let len = tensor.numel() as u32;
            gpu.prepare(
                &kernel[0],
                &[len],
                &[tensor.buffer(), &failed.buffer],
                grid_for_cable(len),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    gpu.readback(
        if loss.is_some() { 12 } else { 4 },
        |enc, staging| {
            for op in ops {
                op.encode(enc);
            }
            enc.copy_buffer_to_buffer(&failed.buffer, 0, staging, 0, 4);
            if let Some(value) = loss {
                enc.copy_buffer_to_buffer(value.buffer(), 0, staging, 4, 8);
            }
        },
        |bytes| {
            let value = loss.map(|_| bytemuck::pod_read_unaligned(&bytes[4..]));
            Ok((bytes[..4] == [0; 4], value))
        },
    )
}

impl CableTensor for GpuTensor {
    const DOUBLE: bool = false;
    fn download(gpu: &Gpu, tensors: &[&Self]) -> Result<Vec<Tensor>> {
        gpu.download(tensors)
    }
    fn upload(gpu: &Gpu, t: &Tensor) -> Result<Self> {
        gpu.upload(t)
    }
    fn allocate(gpu: &Gpu, shape: &[usize]) -> Result<Self> {
        gpu.allocate(shape)
    }
    fn check(&self, gpu: &Gpu) -> Result<()> {
        gpu.check(self)?;
        if self.tokens.is_some() {
            return Err(invalid("expected continuous HH tensor"));
        }
        Ok(())
    }
    fn token_info(&self) -> Option<(usize, bool)> {
        self.tokens.map(|i| (i.max, i.integer))
    }
    fn buffer(&self) -> &Buffer {
        &self.buffer
    }
    fn readback_buffer(&self) -> &Buffer {
        self.buffer.readback_buffer()
    }
    fn shape(&self) -> &[usize] {
        self.shape()
    }
    fn view(&self, shape: &[usize]) -> Result<Self> {
        self.reshape(shape)
    }
    fn gpu(&self) -> &Gpu {
        &self.gpu
    }
}

impl CableTensor for GpuCableTensor64 {
    const DOUBLE: bool = true;
    fn download(gpu: &Gpu, tensors: &[&Self]) -> Result<Vec<Tensor>> {
        gpu.download_f64(tensors)
    }
    fn upload(gpu: &Gpu, t: &Tensor) -> Result<Self> {
        gpu.upload_cable_f64(t)
    }
    fn allocate(gpu: &Gpu, shape: &[usize]) -> Result<Self> {
        let bytes = gpu.bytes(shape)?;
        let buffer = gpu.allocate(&[bytes as usize / 4, 2])?;
        Ok(Self {
            tokens: None,
            gpu: gpu.clone(),
            buffer: buffer.buffer,
            shape: shape.to_vec(),
        })
    }
    fn check(&self, gpu: &Gpu) -> Result<()> {
        if !Arc::ptr_eq(&gpu.0, &self.gpu.0) {
            return Err(invalid("different GPU context for F64 HH tensor"));
        }
        Ok(())
    }
    fn token_info(&self) -> Option<(usize, bool)> {
        self.tokens.map(|i| (i.max, i.integer))
    }
    fn buffer(&self) -> &Buffer {
        &self.buffer
    }
    fn readback_buffer(&self) -> &Buffer {
        self.buffer.readback_buffer()
    }
    fn shape(&self) -> &[usize] {
        self.shape()
    }
    fn view(&self, shape: &[usize]) -> Result<Self> {
        self.reshape(shape)
    }
    fn gpu(&self) -> &Gpu {
        &self.gpu
    }
}

impl GpuHhCable {
    // Candidates of one HhTopology share all continuous parameters, never the
    // morphology buffer, geometry cache or schedule.
    pub(crate) fn share_parameters(&mut self, other: &Self) {
        self.channels = other.channels.clone();
        self.synapses = other.synapses.clone();
        self.geometry = other.geometry.clone();
    }
}
