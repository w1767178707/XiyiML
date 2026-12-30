use super::*;
use std::sync::atomic::AtomicBool;

pub(super) type Lease = Arc<AtomicBool>;
pub(super) type BatchLeases = Vec<Lease>;

// Cached results share one lease. Ordinary tensors have no lease.
// A retained binding can outlive all tensor handles, so raw buffer access retires
// the plan. Clones and reshapes share the lease without exposing the buffer.
#[derive(Debug, Clone)]
pub(super) struct Storage {
    raw: Buffer,
    lease: Option<Lease>,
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
    // Only the list of an immutable, uploaded raster can do this. The
    // event handle keeps the reservation. Its downstream command bindings
    // can outlive it because this plan always rebuilds the same set of IDs.
    pub(super) fn take_event_lease(&mut self) -> Option<Lease> {
        self.lease.take()
    }

    // Used only for staging copies that are submitted before the source
    // handle can be released. Never store this in a reusable binding.
    pub(super) fn readback_buffer(&self) -> &Buffer {
        &self.raw
    }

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
        self.track(&mut out.buffer);
        out
    }

    fn track(&self, buffer: &mut Storage) {
        if buffer.lease.is_none() {
            buffer.lease = Some(self.0.lock().unwrap().clone());
        }
    }
}

impl GpuTensor {
    /// Enqueue an F32 snapshot and continue submitting independent work.
    pub fn to_cpu_async(&self) -> Result<GpuReadback> {
        GpuReadback::start(&self.gpu, &self.buffer.raw, self.shape(), false)
    }

    /// Synchronize, copy back and create a detached CPU F32 tensor.
    pub fn to_cpu(&self) -> Result<Tensor> {
        self.to_cpu_async()?.wait()
    }
}

type Binding = (Storage, Vec<usize>);

// Retain raw bindings only. Storing a GpuTensor here would create a device cycle.
#[derive(Debug)]
struct ResidentOp {
    inputs: Vec<Binding>,
    params: Vec<u32>,
    commands: Arc<Program>,
    outputs: Box<[Option<Binding>]>,
    lease: Lease,
    bytes: u64,
}

#[derive(Default, Debug)]
pub(super) struct OpCache(Mutex<Vec<ResidentOp>>);

// A cloned graph may bind a different stream length or parameter snapshot.
// Keep its plans private, just like the host prediction cache.
impl Clone for OpCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

// Cache only the storage and the logical shape. Holding a GPU tensor in its
// own context would create a reference cycle. Token metadata is not cached.
pub(super) trait CacheTensor: Sized {
    fn storage(&self) -> &Storage;
    fn dims(&self) -> &[usize];
    fn from_storage(gpu: Gpu, buffer: Storage, shape: Vec<usize>) -> Self;
}

macro_rules! cache_tensor {
    ($t:ty) => {
        impl CacheTensor for $t {
            fn storage(&self) -> &Storage {
                &self.buffer
            }
            fn dims(&self) -> &[usize] {
                self.shape()
            }
            fn from_storage(gpu: Gpu, buffer: Storage, shape: Vec<usize>) -> Self {
                Self {
                    gpu,
                    buffer,
                    shape,
                    tokens: None,
                }
            }
        }
    };
}
cache_tensor!(GpuTensor);
cache_tensor!(GpuTensor64);

impl ResidentOp {
    fn outputs<T: CacheTensor, const N: usize>(&self, gpu: &Gpu) -> [Option<T>; N] {
        std::array::from_fn(|i| {
            self.outputs[i].as_ref().map(|(buffer, dims)| {
                let mut buffer = buffer.clone();
                buffer.lease = Some(self.lease.clone());
                T::from_storage(gpu.clone(), buffer, dims.clone())
            })
        })
    }
}

impl OpCache {
    const MAX_BYTES: u64 = 64 * 1024 * 1024;

    // Claim the output while holding the cache lock. The lease keeps it
    // exclusive after unlock, including while its commands are being queued.
    fn checkout<'a, T: CacheTensor, const N: usize>(
        &self,
        gpu: &Gpu,
        inputs: impl ExactSizeIterator<Item = (&'a Storage, &'a [usize])> + Clone,
        params: &[u32],
    ) -> Option<(Arc<Program>, [Option<T>; N])> {
        let mut plans = self.0.lock().unwrap();
        let index =
            plans.iter_mut().rposition(|plan| {
                plan.outputs.len() == N
                    && plan.params == params
                    && plan.inputs.len() == inputs.len()
                    && plan.inputs.iter().zip(inputs.clone()).all(
                        |((buffer, shape), (storage, dims))| buffer == storage && shape == dims,
                    )
                    && Arc::get_mut(&mut plan.lease).is_some_and(|retired| !*retired.get_mut())
            })?;
        let last = plans.len() - 1;
        if index != last {
            plans[index..].rotate_left(1);
        }
        let plan = &plans[last];
        Some((plan.commands.clone(), plan.outputs(gpu)))
    }

    pub(super) fn run<T: CacheTensor>(
        &self,
        gpu: &Gpu,
        inputs: &[&T],
        params: &[u32],
        build: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.run_bindings(
            gpu,
            inputs.iter().map(|x| (x.storage(), x.dims())),
            params,
            build,
        )
    }

    // A packed input's logical dimensions differ from its storage shape.
    // Keep the same lease and capture rules for both kinds of input.
    pub(super) fn run_bindings<'a, T: CacheTensor>(
        &self,
        gpu: &Gpu,
        inputs: impl ExactSizeIterator<Item = (&'a Storage, &'a [usize])> + Clone,
        params: &[u32],
        build: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let [value] = self.run_group(gpu, inputs, params, || Ok([Some(build()?)]))?;
        Ok(value.unwrap())
    }

    // A VJP must reserve dX, dW and optional db together. Reusing only
    // some of them would overwrite a live gradient on the next dispatch.
    pub(super) fn run_group<'a, T: CacheTensor, const N: usize>(
        &self,
        gpu: &Gpu,
        inputs: impl ExactSizeIterator<Item = (&'a Storage, &'a [usize])> + Clone,
        params: &[u32],
        build: impl FnOnce() -> Result<[Option<T>; N]>,
    ) -> Result<[Option<T>; N]> {
        let projections = std::ptr::eq(self, &gpu.0.projections);
        let points = std::ptr::eq(self, &gpu.0.point_ops);
        let mut in_batch = false;
        let mut stream_cache = None;
        let eligible = SEGMENT.with_borrow(|slot| match slot {
            None => true,
            Some((device, CommandEncoder::Live(pending)))
                if pending.batch && Arc::ptr_eq(&device.0, &gpu.0) =>
            {
                // A stream owns its bindings across chunks. An ordinary
                // batch can share the device cache if we pin its outputs
                // until the command buffer has been submitted.
                if points {
                    stream_cache = pending.points.clone();
                }
                in_batch = projections || (points && stream_cache.is_none());
                in_batch || stream_cache.is_some()
            }
            _ => false,
        });
        if !eligible {
            return build();
        }
        let reserve = |values: &[Option<T>; N]| {
            if in_batch {
                SEGMENT.with_borrow_mut(|slot| {
                    let Some((_, CommandEncoder::Live(pending))) = slot else {
                        unreachable!()
                    };
                    if let Some(t) = values.iter().flatten().next() {
                        pending
                            .batch_leases
                            .push(t.storage().lease.clone().unwrap());
                    }
                });
            }
        };
        let cache = stream_cache.as_deref().unwrap_or(self);
        if let Some((commands, value)) = cache.checkout(gpu, inputs.clone(), params) {
            reserve(&value);
            gpu.play(&commands, 1)?;
            return Ok(value);
        }
        let (commands, out) = gpu.trace(build)?;
        gpu.play(&commands, 1)?;
        if out.iter().all(Option::is_none) {
            return Ok(out);
        }
        let mut bytes = inputs.clone().map(|(v, _)| v.size()).sum::<u64>();
        for tensor in out.iter().flatten() {
            let storage = tensor.storage();
            bytes += storage.size();
            if bytes > Self::MAX_BYTES
                || storage.lease.is_some()
                || inputs.clone().any(|(v, _)| v == storage)
            {
                return Ok(out);
            }
        }
        let plan = ResidentOp {
            bytes,
            inputs: inputs
                .map(|(buffer, dims)| (buffer.clone(), dims.to_vec()))
                .collect(),
            params: params.to_vec(),
            commands: Arc::new(commands),
            outputs: out
                .iter()
                .map(|t| t.as_ref().map(|v| (v.storage().clone(), v.dims().to_vec())))
                .collect(),
            lease: Arc::default(),
        };
        let value = plan.outputs(gpu);
        reserve(&value);
        // Small pointwise chains rotate through several coefficients and
        // bindings. Keep those hot without enlarging the device memory budget
        // or changing the double buffering of matrices and padding.
        let limit = if projections {
            4
        } else if points {
            8
        } else {
            2
        };
        let mut plans = cache.0.lock().unwrap();
        let mut remaining = Self::MAX_BYTES - plan.bytes;
        let mut keep = 0;
        for item in plans.iter().rev().take(limit - 1) {
            let Some(rest) = remaining.checked_sub(item.bytes) else {
                break;
            };
            remaining = rest;
            keep += 1;
        }
        let evict = plans.len() - keep;
        plans.drain(..evict);
        plans.push(plan);
        Ok(value)
    }
}

impl Gpu {
    /// Release standalone matrix, spike projection, attention, pointwise and padding bindings and
    /// immutable uniforms. Live tensors and model-specific plans remain valid.
    pub fn clear_operation_cache(&self) {
        self.0.products.0.lock().unwrap().clear();
        self.0.projections.0.lock().unwrap().clear();
        self.0.sdpa.0.lock().unwrap().clear();
        self.0.padding.0.lock().unwrap().clear();
        self.0.point_ops.0.lock().unwrap().clear();
        self.0.uniforms.lock().unwrap().clear();
    }
}

impl GpuTensor64 {
    /// Enqueue an F64 snapshot without reducing precision or blocking the caller.
    pub fn to_cpu_async(&self) -> Result<GpuReadback> {
        GpuReadback::start(&self.gpu, &self.buffer.raw, self.shape(), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xiyiml::nn::PaddingMode;

    #[test]
    #[ignore = "requires Vulkan"]
    fn immutable_compaction_reuses_bindings_but_not_live_event_lists() -> Result<()> {
        use xiyiml::{DType, snn::spike_ops::PackedSpikes};
        let gpu = Gpu::new()?;
        let host = Tensor::full(&[3, 37], 1., DType::F32)?;
        let raster = gpu.upload_spikes(&PackedSpikes::pack(&host)?)?;
        let keep = raster.events()?;
        let key = keep.list.raw.clone();
        let second = gpu.batch(|| raster.events())?;
        assert_ne!(key, second.list.raw);
        let reusable = second.list.raw.clone();
        drop(second);
        // Reset the released allocation to prove the next call executes
        // compaction even on a cache hit.
        gpu.record(|e| {
            e.clear_buffer(&reusable);
            Ok(())
        })?;
        let (events, dense) = gpu.batch(|| {
            let events = raster.events()?;
            let dense = events.pack()?.unpack()?;
            Ok((events, dense))
        })?;
        assert_eq!(reusable, events.list.raw);
        assert_eq!(dense.to_cpu()?.data(), host.data());
        assert_eq!(keep.pack()?.unpack()?.to_cpu()?.data(), host.data());

        // A dense immutable raster emits a true ID list and projection
        // words in one pass. Exercise an empty word and a partial last word.
        // Also straddle the 1024-word prefix dispatch threshold.
        for width in [1025, 10922, 10923] {
            let len = 3 * width;
            let ids = (0..len)
                .filter(|i| i % 3 != 1 && !(256..512).contains(i))
                .collect::<Vec<_>>();
            let mut values = vec![0.; len];
            for &id in &ids {
                values[id] = 1.;
            }
            let host = Tensor::from_f32_values(values, vec![3, width])?;
            let raster = gpu.upload_spikes(&PackedSpikes::pack(&host)?)?;
            let list = raster.events()?;
            let mask = list.pack()?;
            assert_ne!(mask.buffer.raw, raster.buffer.raw);
            let bytes = list.list.size();
            assert_eq!(list.storage_bytes(), bytes + raster.storage_bytes());
            let mut decoded = gpu.readback(
                bytes,
                |e, b| e.copy_buffer_to_buffer(&list.list, 0, b, 0, bytes),
                readback::decode_indices,
            )?;
            assert_eq!(decoded[0], ids.len());
            decoded[1..].sort_unstable();
            assert_eq!(decoded[1..], ids);
            let before = gpu.transfer_stats();
            assert_eq!(mask.buffer.raw, list.pack()?.buffer.raw);
            assert_eq!(gpu.transfer_stats().since(before), TransferStats::default());
            assert_eq!(mask.unpack()?.to_cpu()?.data(), host.data());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn batched_vjp_pins_all_outputs_until_submission_and_last_view() -> Result<()> {
        use xiyiml::{
            DType,
            nn::{Linear, Module},
            random::Rng,
            snn::spike_ops::{PackedSpikes, SpikeLinear},
        };
        let gpu = Gpu::new()?;
        let layer = SpikeLinear(Linear::new(31, 5, true, &mut Rng::new(912))?);
        layer.to_dtype(DType::F32)?;
        let model = gpu.spike_linear(&layer)?;
        let x = gpu.upload_spikes(&PackedSpikes::pack(&Tensor::full(
            &[3, 31],
            1.,
            DType::F32,
        )?)?)?;
        let mut dy = gpu.upload(&Tensor::full(&[3, 5], 1., DType::F32)?)?;
        let first = gpu.batch(|| model.vjp(&x, &dy))?;
        let key = first.grad_weight.buffer.raw.clone();
        drop(first);
        let bias = gpu.batch(|| {
            let next = model.vjp(&x, &dy)?;
            assert_eq!(next.grad_weight.buffer.raw, key);
            let bias = next.grad_bias.unwrap().reshape(&[1, 5])?;
            drop(next.grad_input);
            drop(next.grad_weight);
            Ok(bias)
        })?;
        dy.copy_(&gpu.upload(&Tensor::full(&[3, 5], 2., DType::F32)?)?)?;
        let second = gpu.batch(|| model.vjp(&x, &dy))?;
        assert_ne!(second.grad_weight.buffer.raw, key);
        assert_eq!(bias.to_cpu()?.data(), [3.; 5]);
        assert_eq!(second.grad_weight.to_cpu()?.data(), vec![6.; 155]);
        drop(bias);
        gpu.clear_operation_cache();
        // The callback can discard a result before the batch is submitted.
        // A concurrent caller must not take its buffer in that interval.
        let other = gpu.batch(|| {
            let grad = model.vjp(&x, &dy)?;
            let pending = grad.grad_input.buffer.raw.clone();
            drop(grad);
            let result =
                std::thread::scope(|scope| scope.spawn(|| model.vjp(&x, &dy)).join().unwrap())?;
            assert_ne!(result.grad_input.buffer.raw, pending);
            Ok(result)
        })?;
        assert_eq!(other.grad_bias.unwrap().to_cpu()?.data(), [6.; 5]);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan compute"]
    fn device_loss_invalidates_pending_reads_and_cached_work() -> Result<()> {
        let gpu = Gpu::new()?;
        let host = Tensor::full(&[4], 1., xiyiml::DType::F32)?;
        let x = gpu.upload(&host)?;
        let mut replay = gpu.bind_replay(|| x.scale(3.))?;
        let pending = x.to_cpu_async()?;
        gpu.synchronize()?;
        assert!(gpu.device_loss_reason().is_none());
        // Inject the notification, without resetting the physical adapter.
        gpu.0.device_loss.set("simulated loss".into()).unwrap();
        assert_eq!(gpu.device_loss_reason(), Some("simulated loss"));
        assert!(gpu.try_synchronize().is_err());
        assert!(
            gpu.synchronize()
                .unwrap_err()
                .to_string()
                .contains("simulated loss")
        );
        assert!(pending.wait().is_err());
        assert!(x.to_cpu_async().is_err());
        assert!(gpu.upload(&host).is_err());
        assert!(x.scale(3.).is_err());
        assert!(replay.run().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires hardware Vulkan compute"]
    fn spike_bindings_reuse_only_unobserved_results_and_follow_updates() -> Result<()> {
        use xiyiml::{DType, snn::spike_ops::PackedSpikes};
        let gpu = Gpu::new()?;
        let x = gpu.upload_spikes(&PackedSpikes::pack(&Tensor::full(
            &[2, 3, 32],
            1.,
            DType::F32,
        )?)?)?;
        let flat = x.flatten_time_batch()?;
        let mut w = gpu.upload(&Tensor::full(&[2, 32], 1., DType::F32)?)?;
        let y = x.linear(&w, None)?;
        let key = y.buffer.raw.clone();
        let snapshot = y.to_cpu_async()?;
        drop(y);
        w.copy_(&gpu.upload(&Tensor::full(&[2, 32], 2., DType::F32)?)?)?;
        let held = x.linear(&w, None)?;
        assert_eq!(held.buffer.raw, key);
        assert_eq!(held.shape(), [2, 3, 2]);
        assert_eq!(snapshot.wait()?.data(), [32.; 12]);
        w.copy_(&gpu.upload(&Tensor::full(&[2, 32], 3., DType::F32)?)?)?;
        let fresh = x.linear(&w, None)?;
        assert_ne!(held.buffer.raw, fresh.buffer.raw);
        assert_eq!(held.to_cpu()?.data(), [64.; 12]);
        assert_eq!(fresh.to_cpu()?.data(), [96.; 12]);
        drop(fresh);
        assert_eq!(flat.linear(&w, None)?.shape(), [6, 2]);
        gpu.clear_operation_cache();
        let mut replay = gpu.bind_replay(|| x.linear(&w, None))?;
        assert!(gpu.0.projections.0.lock().unwrap().is_empty());
        w.copy_(&gpu.upload(&Tensor::full(&[2, 32], -1., DType::F32)?)?)?;
        assert_eq!(replay.run()?.to_cpu()?.data(), [-32.; 12]);
        assert_eq!(held.to_cpu()?.data(), [64.; 12]);
        Ok(())
    }

    #[test]
    #[ignore = "requires hardware Vulkan compute"]
    fn small_point_cache_respects_live_views_coefficients_and_recorded_consumers() -> Result<()> {
        let gpu = Gpu::new()?;
        macro_rules! check {
            ($upload:ident,$dt:expr) => {{
                gpu.clear_operation_cache();
                let host = Tensor::full(&[4, 8], 2., $dt)?;
                let mut x = gpu.$upload(&host)?;
                let key = gpu.batch_and_wait(|| x.scale(3.))?.buffer.raw.clone();
                gpu.batch(|| {
                    let temporary = x.scale(3.)?;
                    assert_eq!(temporary.buffer.raw, key);
                    drop(temporary);
                    // The unsubmitted command still owns its slot.
                    assert_ne!(x.scale(3.)?.buffer.raw, key);
                    Ok(())
                })?;
                gpu.clear_operation_cache();
                let key = x.scale(3.)?.buffer.raw.clone();
                let first = x.scale(3.)?;
                assert_eq!(key, first.buffer.raw);
                let retained = first.reshape(&[32])?;
                drop(first);
                let next = x.scale(3.)?;
                assert_ne!(key, next.buffer.raw);
                drop(next);
                let mut replay = gpu.bind_replay(|| retained.scale(5.))?;
                drop(retained);
                x.copy_(&gpu.$upload(&Tensor::full(&[4, 8], 4., $dt)?)?)?;
                for _ in 0..3 {
                    let updated = x.scale(3.)?;
                    assert_ne!(updated.buffer.raw, key);
                    assert_eq!(updated.to_cpu()?.data(), vec![12.; 32]);
                }
                assert_eq!(x.scale(-1.)?.to_cpu()?.data(), vec![-4.; 32]);
                gpu.clear_operation_cache();
                assert_eq!(replay.run()?.to_cpu()?.data(), vec![30.; 32]);
            }};
        }
        check!(upload, xiyiml::DType::F32);
        if gpu.supports_cable_f64() {
            check!(upload_f64, xiyiml::DType::F64);
        }
        Ok(())
    }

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

    #[test]
    #[ignore = "requires hardware Vulkan compute"]
    fn rotating_pointwise_bindings_remain_distinct_and_reusable() -> Result<()> {
        let gpu = Gpu::new()?;
        macro_rules! check {
            ($upload:ident, $dtype:expr) => {{
                gpu.clear_operation_cache();
                let x = gpu.$upload(&Tensor::full(&[13], 3., $dtype)?)?;
                let mut buffers = Vec::new();
                for n in 1..=8 {
                    buffers.push(x.scale(n as _)?.buffer.raw.clone());
                }
                for n in 1..=8 {
                    let y = x.scale(n as _)?;
                    assert_eq!(y.buffer.raw, buffers[n - 1]);
                    assert_eq!(y.to_cpu()?.data(), vec![3. * n as f64; 13]);
                }
                let held = x.scale(3.)?;
                let next = x.scale(3.)?;
                assert_ne!(held.buffer.raw, next.buffer.raw);
                assert!(gpu.0.point_ops.0.lock().unwrap().len() <= 8);
                assert_eq!(held.to_cpu()?.data(), vec![9.; 13]);
            }};
        }
        check!(upload, xiyiml::DType::F32);
        if gpu.supports_cable_f64() {
            check!(upload_f64, xiyiml::DType::F64);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires hardware Vulkan compute"]
    fn loop_first_block_releases_cached_inputs() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut x = gpu.upload(&Tensor::full(&[1], 1., xiyiml::DType::F32)?)?;
        let initial = x.scale(3.)?;
        let key = initial.buffer.raw.clone();
        let mut run = gpu.bind_device_loop(
            &[&initial],
            crate::DeviceLoop::chunked(1),
            |s| s[0].lt_scalar(10.),
            |s| Ok(vec![s[0].add(&s[0])?]),
        )?;
        drop(initial);
        assert!(!run.advance()?);
        x.copy_(&gpu.upload(&Tensor::full(&[1], 9., xiyiml::DType::F32)?)?)?;
        let reused = x.scale(3.)?;
        assert_eq!(reused.buffer.raw, key);
        assert_eq!(reused.to_cpu()?.data(), [27.]);
        let (out, steps) = run.finish()?;
        assert_eq!(steps, 2);
        assert_eq!(out[0].to_cpu()?.data(), [12.]);
        Ok(())
    }

    #[test]
    #[ignore = "requires hardware Vulkan compute"]
    fn staging_copies_allow_reuse_without_overwriting_snapshots() -> Result<()> {
        let gpu = Gpu::new()?;
        macro_rules! check {
            ($upload:ident,$download:ident,$dtype:expr) => {{
                gpu.clear_operation_cache();
                let mut x = gpu.$upload(&Tensor::full(&[5], 1., $dtype)?)?;
                let y = x.scale(3.)?;
                let key = y.buffer.raw.clone();
                assert_eq!(gpu.$download(&[&y, &y])?[1].data(), vec![3.; 5]);
                let snapshot = gpu.compute_host_async(|| Ok(y.clone()))?;
                drop(y);
                x.copy_(&gpu.$upload(&Tensor::full(&[5], 4., $dtype)?)?)?;
                let y = x.scale(3.)?;
                assert_eq!(y.buffer.raw, key);
                assert_eq!(y.to_cpu()?.data(), vec![12.; 5]);
                assert_eq!(snapshot.wait()?.data(), vec![3.; 5]);
                drop(y);
                assert_eq!(x.scale(3.)?.buffer.raw, key);
            }};
        }
        check!(upload, download, xiyiml::DType::F32);
        if gpu.supports_cable_f64() {
            check!(upload_f64, download_f64, xiyiml::DType::F64);
        }
        Ok(())
    }
}
