use super::*;
use std::sync::atomic::AtomicBool;

// Only inference results borrow a plan's output. Ordinary tensors have no lease.
// A retained binding can outlive all tensor handles, so raw buffer access retires
// the plan. Clones and reshapes share the lease without exposing the buffer.
#[derive(Debug, Clone)]
pub(super) struct Storage {
    raw: Buffer,
    lease: Option<Arc<AtomicBool>>,
}

impl From<Buffer> for Storage {
    fn from(raw: Buffer) -> Self {
        Self { raw, lease: None }
    }
}

impl std::ops::Deref for Storage {
    type Target = Buffer;
    fn deref(&self) -> &Buffer {
        if let Some(lease) = &self.lease {
            lease.store(true, Ordering::Relaxed);
        }
        &self.raw
    }
}

impl Storage {
    pub(super) fn size(&self) -> u64 {
        self.raw.size()
    }
}

impl PartialEq for Storage {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl PartialEq<Storage> for Buffer {
    fn eq(&self, other: &Storage) -> bool {
        *self == other.raw
    }
}

#[derive(Debug, Default)]
pub(super) struct OutputLease(Mutex<Arc<AtomicBool>>);

impl OutputLease {
    pub(super) fn available(&self) -> bool {
        let mut guard = self.0.lock().unwrap();
        Arc::get_mut(&mut guard).is_some_and(|retired| !*retired.get_mut())
    }

    pub(super) fn export(&self, tensor: &GpuTensor) -> GpuTensor {
        self.attach(tensor.clone())
    }

    fn attach(&self, mut out: GpuTensor) -> GpuTensor {
        if out.buffer.lease.is_none() {
            out.buffer.lease = Some(self.0.lock().unwrap().clone());
        }
        out
    }
}

impl GpuTensor {
    /// Synchronize, copy back and create a detached CPU F32 tensor.
    pub fn to_cpu(&self) -> Result<Tensor> {
        let size = self.buffer.size();
        self.gpu.readback(
            size,
            |enc, staging| {
                enc.copy_buffer_to_buffer(&self.buffer.raw, 0, staging, 0, size);
            },
            |bytes| readback::tensor(bytes, self.shape()),
        )
    }
}

// Retain raw bindings only. Storing a GpuTensor here would create a device cycle.
#[derive(Debug)]
struct ResidentOp {
    inputs: Vec<(Storage, Vec<usize>)>,
    params: Vec<u32>,
    commands: Program,
    output: Storage,
    shape: Vec<usize>,
    lease: OutputLease,
    bytes: u64,
}

#[derive(Default, Debug)]
pub(super) struct OpCache(Mutex<Vec<ResidentOp>>);

impl OpCache {
    const MAX_BYTES: u64 = 64 * 1024 * 1024;

    fn take(&self, inputs: &[&GpuTensor], params: &[u32]) -> Option<ResidentOp> {
        let mut plans = self.0.lock().unwrap();
        let index = plans.iter().rposition(|plan| {
            plan.params == params
                && plan.inputs.len() == inputs.len()
                && plan
                    .inputs
                    .iter()
                    .zip(inputs)
                    .all(|((buffer, shape), input)| {
                        *buffer == input.buffer && shape == &input.shape
                    })
                && plan.lease.available()
        })?;
        Some(plans.swap_remove(index))
    }

    pub(super) fn run(
        &self,
        gpu: &Gpu,
        inputs: &[&GpuTensor],
        params: &[u32],
        build: impl FnOnce() -> Result<GpuTensor>,
    ) -> Result<GpuTensor> {
        if SEGMENT.with_borrow(Option::is_some) {
            return build();
        }
        let plan = if let Some(plan) = self.take(inputs, params) {
            plan
        } else {
            let (commands, out) = gpu.trace(build)?;
            ResidentOp {
                bytes: inputs.iter().map(|v| v.buffer.size()).sum::<u64>() + out.buffer.size(),
                inputs: inputs
                    .iter()
                    .map(|x| (x.buffer.clone(), x.shape.clone()))
                    .collect(),
                params: params.to_vec(),
                commands,
                output: out.buffer,
                shape: out.shape,
                lease: OutputLease::default(),
            }
        };
        gpu.record(|encoder| {
            plan.commands.encode(encoder);
            Ok(())
        })?;
        let output = GpuTensor {
            gpu: gpu.clone(),
            tokens: None,
            buffer: plan.output.clone(),
            shape: plan.shape.clone(),
        };
        if plan.bytes > Self::MAX_BYTES {
            return Ok(output);
        }
        let value = plan.lease.attach(output);
        // In `y = op(x)` the previous y stays live until the next result is ready.
        let mut plans = self.0.lock().unwrap();
        if plans.len() == 2 {
            plans.remove(0);
        }
        if plans
            .last()
            .is_some_and(|p| p.bytes > Self::MAX_BYTES - plan.bytes)
        {
            plans.clear();
        }
        plans.push(plan);
        Ok(value)
    }
}

impl Gpu {
    /// Release the cached standalone matrix, attention and padding bindings and
    /// immutable uniforms. Live tensors and model-specific plans remain valid.
    pub fn clear_operation_cache(&self) {
        self.0.products.0.lock().unwrap().clear();
        self.0.sdpa.0.lock().unwrap().clear();
        self.0.padding.0.lock().unwrap().clear();
        self.0.uniforms.lock().unwrap().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xiyiml::nn::PaddingMode;

    #[test]
    #[ignore = "requires hardware Vulkan compute"]
    fn alternating_outputs_reuse_only_released_buffers() -> Result<()> {
        let gpu = Gpu::new()?;
        let data = |v| Tensor::from_f32_values(vec![v; 6], vec![1, 1, 2, 3]);
        let x = gpu.upload(&data(0.)?)?;
        let pad = || x.pad(&[1, 1, 1, 1], PaddingMode::Reflect);
        let mut previous = pad()?;
        let first = previous.buffer.raw.clone();
        for i in 1..=8 {
            x.write_slot(&data(i as f32)?)?;
            let next = pad()?;
            assert_ne!(next.buffer, previous.buffer);
            assert_eq!(next.buffer.raw == first, i % 2 == 0);
            assert_eq!(previous.to_cpu()?.data(), vec![f64::from(i - 1); 20]);
            previous = next;
        }
        let mut captured = gpu.bind_compute(|| Ok(vec![previous.scale(2.)?]))?;
        drop(previous);
        x.write_slot(&data(-1.)?)?;
        let held = pad()?.reshape(&[20])?;
        x.write_slot(&data(-2.)?)?;
        let latest = pad()?;
        assert_ne!(latest.buffer.raw, first);
        assert_eq!(gpu.0.padding.0.lock().unwrap().len(), 2);
        gpu.clear_operation_cache();
        assert!(gpu.0.padding.0.lock().unwrap().is_empty());
        captured.replay()?;
        assert_eq!(captured.snapshot(0)?.to_cpu()?.data(), vec![16.; 20]);
        assert_eq!(held.to_cpu()?.data(), vec![-1.; 20]);
        assert_eq!(latest.to_cpu()?.data(), vec![-2.; 20]);
        Ok(())
    }
}
