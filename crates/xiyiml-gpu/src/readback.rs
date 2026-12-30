use super::*;

// Only the private input and first result allocated during a small host
// trace are eligible. We never change usage on a caller's tensor or weights.
const DIRECT_LIMIT: u64 = 64 << 10;
thread_local! {
    static HOST_ALLOCATION: std::cell::Cell<(usize, Usage)> =
        const { std::cell::Cell::new((0, Usage::empty())) };
}

pub(super) fn storage_usage(gpu: &Gpu, size: u64) -> Usage {
    let normal = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
    let (owner, extra) = HOST_ALLOCATION.get();
    if owner != Arc::as_ptr(&gpu.0) as usize {
        return normal;
    }
    HOST_ALLOCATION.set((0, Usage::empty()));
    if size <= DIRECT_LIMIT {
        normal | extra
    } else {
        normal
    }
}

fn host_allocation<R>(gpu: &Gpu, usage: Usage, run: impl FnOnce() -> R) -> R {
    struct Restore((usize, Usage));
    impl Drop for Restore {
        fn drop(&mut self) {
            HOST_ALLOCATION.set(self.0);
        }
    }
    let _restore = Restore(HOST_ALLOCATION.replace((Arc::as_ptr(&gpu.0) as usize, usage)));
    run()
}

pub(super) fn decode_indices(bytes: &[u8]) -> Result<Vec<usize>> {
    Ok(bytemuck::try_cast_slice::<u8, u32>(bytes)
        .map_err(backend)?
        .iter()
        .map(|&x| x as usize)
        .collect())
}

pub(super) fn tensor(bytes: &[u8], shape: &[usize]) -> Result<Tensor> {
    let values = bytemuck::try_cast_slice::<u8, f32>(bytes).map_err(backend)?;
    Tensor::from_f32_slice(values, shape)
}

impl Gpu {
    /// Download several F32 tensors in order, sharing one synchronization per buffer-sized group.
    pub fn download(&self, tensors: &[&GpuTensor]) -> Result<Vec<Tensor>> {
        for t in tensors {
            self.check(t)?;
        }
        self.download_after(None, tensors)
    }

    // Record the first staging copy on the producer's encoder. Both scalar
    // widths share the same splitting and synchronization rules.
    pub(super) fn download_after<T: cable::CableTensor>(
        &self,
        mut pending: Option<CommandEncoder>,
        mut remaining: &[&T],
    ) -> Result<Vec<Tensor>> {
        if SEGMENT.with_borrow(Option::is_some) && !remaining.is_empty() {
            return Err(invalid(
                "cannot read back tensors during GPU command capture",
            ));
        }
        let mut values = Vec::with_capacity(remaining.len());
        while !remaining.is_empty() {
            let mut size = 0;
            let mut count = 0;
            for t in remaining {
                let bytes = t.readback_buffer().size();
                if bytes > self.0.limit - size {
                    break;
                }
                size += bytes;
                count += 1;
            }
            if count == 0 {
                return Err(invalid("oversized GPU download"));
            }
            let (group, rest) = remaining.split_at(count);
            let encoder = pending.take().unwrap_or_else(|| CommandEncoder::new(self));
            self.finish_readback(
                encoder,
                size,
                |enc, staging| {
                    let mut pos = 0;
                    for t in group {
                        let n = t.readback_buffer().size();
                        enc.copy_buffer_to_buffer(t.readback_buffer(), 0, staging, pos, n);
                        pos += n;
                    }
                },
                |mut bytes| {
                    for t in group {
                        let (slice, tail) = bytes.split_at(t.readback_buffer().size() as usize);
                        values.push(decode_tensor(slice, t.shape(), T::DOUBLE)?);
                        bytes = tail;
                    }
                    Ok(())
                },
            )?;
            remaining = rest;
        }
        if let Some(encoder) = pending {
            self.submit(encoder);
        }
        Ok(values)
    }

    pub(super) fn readback<T>(
        &self,
        size: u64,
        copy: impl FnOnce(&mut CommandEncoder, &Buffer),
        decode: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid(
                "cannot read back tensors during GPU command capture",
            ));
        }
        let encoder = CommandEncoder::new(self);
        self.finish_readback(encoder, size, copy, decode)
    }

    /// Record a device-only expression and its download in a single submission.
    /// The returned CPU tensor is detached and uses F32 storage.
    pub fn compute_host(&self, run: impl FnOnce() -> Result<GpuTensor>) -> Result<Tensor> {
        let (encoder, x) = self.capture_tensor(run)?;
        let n = x.buffer.size();
        self.finish_readback(
            encoder,
            n,
            |e, b| e.copy_buffer_to_buffer(x.buffer.readback_buffer(), 0, b, 0, n),
            |bytes| tensor(bytes, x.shape()),
        )
    }

    /// Compute and download several resident F32 or F64 results in order.
    /// The producer and the first readback share a submission. Repeated
    /// outputs are allowed. All outputs must belong to this device.
    pub fn compute_host_multi<T: cable::CableTensor>(
        &self,
        run: impl FnOnce() -> Result<Vec<T>>,
    ) -> Result<Vec<Tensor>> {
        let (encoder, outputs) = self.capture(run)?;
        for x in &outputs {
            x.check(self)?;
        }
        self.download_after(Some(encoder), &outputs.iter().collect::<Vec<_>>())
    }

    pub(super) fn indices(
        &self,
        run: impl FnOnce() -> Result<GpuTensor>,
        axis: Option<usize>,
        min: bool,
    ) -> Result<Vec<usize>> {
        let (enc, out) = self.capture(|| self.index_output(&run()?, axis, min))?;
        let n = out.buffer.size();
        self.finish_readback(
            enc,
            n,
            |e, b| e.copy_buffer_to_buffer(&out.buffer, 0, b, 0, n),
            decode_indices,
        )
    }

    pub(super) fn index_output(
        &self,
        x: &GpuTensor,
        axis: Option<usize>,
        min: bool,
    ) -> Result<GpuTensor> {
        let axis = match axis {
            None if x.shape.len() != 2 => {
                return Err(Error::InvalidShape(
                    "classification needs [batch, classes]".into(),
                ));
            }
            None => 1,
            Some(d) => d,
        };
        let &width = x
            .shape
            .get(axis)
            .ok_or_else(|| invalid("selection axis out of range"))?;
        let stride = x.shape[axis + 1..].iter().product::<usize>();
        let count = x.numel() / width;
        let out = self.allocate(&[count])?;
        // Contiguous wide rows expose much more parallelism across
        // columns. The row kernel uses a one-dimensional workgroup grid.
        let (pipeline, groups) = if stride == 1 && width >= 128 && count <= 65535 {
            (&self.0.wide_index, count as u32)
        } else {
            (&self.0.argmax, (count as u32).div_ceil(128))
        };
        self.record(|e| {
            self.dispatch(
                e,
                pipeline,
                &[width as u32, stride as u32, count as u32, min as u32],
                &[&x.buffer, &out.buffer],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })?;
        Ok(out)
    }

    pub(super) fn finish_readback<T>(
        &self,
        encoder: CommandEncoder,
        size: u64,
        copy: impl FnOnce(&mut CommandEncoder, &Buffer),
        decode: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        self.start_readback(encoder, size, copy)?.complete(decode)
    }

    fn staging_buffer(&self, size: u64) -> Buffer {
        self.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn start_readback(
        &self,
        mut encoder: CommandEncoder,
        size: u64,
        copy: impl FnOnce(&mut CommandEncoder, &Buffer),
    ) -> Result<Transfer> {
        self.ensure_device()?;
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot download during GPU recording"));
        }
        let cache = &self.0.staging;
        let cached = cache.lock().unwrap_or_else(|e| e.into_inner()).take();
        let staging = cached
            .filter(|b| b.size() >= size)
            .unwrap_or_else(|| self.staging_buffer(size));
        copy(&mut encoder, &staging);
        let (index, through) = self.submit_barrier(encoder);
        self.0.counters.download.fetch_add(size, Ordering::Relaxed);
        let mapping = Mapping::new(&staging, size, None, index, through, Arc::default());
        Ok(Transfer {
            gpu: self.clone(),
            staging,
            size,
            mapping,
        })
    }
}

// Each mapping completes exactly once. Sharing two result cells avoids a
// bounded queue and its connection bookkeeping on every tiny readback.
type MapResult = std::result::Result<(), wgpu::BufferAsyncError>;
type Callbacks = [std::sync::OnceLock<MapResult>; 2];

struct MapCallback(Arc<Callbacks>, usize);

impl MapCallback {
    fn complete(self, result: MapResult) {
        let _ = self.0[self.1].set(result);
    }
}

impl Drop for MapCallback {
    fn drop(&mut self) {
        // Cancellation must wake a waiter even if the callback was discarded.
        self.0[self.1].get_or_init(|| Err(wgpu::BufferAsyncError));
    }
}

// Wait for the callbacks of this submission only. An independent producer
// may already be using the queue for a later batch.
#[derive(Debug)]
struct Mapping {
    index: Option<wgpu::SubmissionIndex>,
    through: u64,
    done: Arc<Callbacks>,
    pending: usize,
}

impl Mapping {
    fn new(
        read: &Buffer,
        size: u64,
        write: Option<&Buffer>,
        index: Option<wgpu::SubmissionIndex>,
        through: u64,
        done: Arc<Callbacks>,
    ) -> Self {
        let pending = 1 + usize::from(write.is_some());
        if let Some(write) = write {
            let callback = MapCallback(done.clone(), 1);
            write.map_async(wgpu::MapMode::Write, .., move |r| callback.complete(r));
        }
        let callback = MapCallback(done.clone(), 0);
        read.map_async(wgpu::MapMode::Read, ..size, move |r| callback.complete(r));
        Self {
            index,
            through,
            done,
            pending,
        }
    }

    fn poll(&mut self, gpu: &Gpu) -> Result<bool> {
        gpu.ensure_device()?;
        if self.pending != 0 {
            gpu.poll_complete(self.through)?;
            while self.pending != 0 {
                let Some(result) = self.done[self.pending - 1].get() else {
                    break;
                };
                result.as_ref().map_err(backend)?;
                self.pending -= 1;
            }
        }
        Ok(self.pending == 0)
    }

    fn wait(mut self, gpu: &Gpu) -> Result<()> {
        gpu.ensure_device()?;
        if self.pending != 0 {
            gpu.0.counters.wait.fetch_add(1, Ordering::Relaxed);
            if !poll_briefly(|| self.poll(gpu))? {
                gpu.wait_point(self.index.take(), self.through)?;
                for result in &self.done[..self.pending] {
                    result.wait().as_ref().map_err(backend)?;
                }
            }
            // Immediate submissions may race another producer. Without a
            // definite index only a queue-wide poll can credit the whole prefix.
            if self.index.is_some() {
                gpu.0
                    .counters
                    .completed
                    .fetch_max(self.through, Ordering::Release);
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Transfer {
    gpu: Gpu,
    staging: Buffer,
    size: u64,
    mapping: Mapping,
}

impl Transfer {
    fn complete<T>(self, decode: impl FnOnce(&[u8]) -> Result<T>) -> Result<T> {
        self.mapping.wait(&self.gpu)?;
        let value = decode(
            &self
                .staging
                .get_mapped_range(..self.size)
                .map_err(backend)?,
        );
        self.staging.unmap();
        if self.staging.size() <= 8 << 20 {
            let mut cache = self.gpu.0.staging.lock().unwrap_or_else(|e| e.into_inner());
            if cache
                .as_ref()
                .is_none_or(|old| old.size() < self.staging.size())
            {
                *cache = Some(self.staging);
            }
        }
        value
    }
}

impl GpuTensor {
    pub fn argmax(&self, axis: usize) -> Result<Vec<usize>> {
        self.gpu.indices(|| Ok(self.clone()), Some(axis), false)
    }
    pub fn argmin(&self, axis: usize) -> Result<Vec<usize>> {
        self.gpu.indices(|| Ok(self.clone()), Some(axis), true)
    }
}

/// An enqueued snapshot. The tensor may be changed or dropped after the
/// request. Dropping this handle discards the result without waiting.
#[must_use = "call wait() to obtain the CPU tensor"]
#[derive(Debug)]
pub struct GpuReadback {
    transfer: Transfer,
    shape: Vec<usize>,
    double: bool,
}

impl GpuReadback {
    pub(super) fn start(gpu: &Gpu, src: &Buffer, shape: &[usize], double: bool) -> Result<Self> {
        let size = src.size();
        let transfer = gpu.start_readback(CommandEncoder::new(gpu), size, |e, dst| {
            e.copy_buffer_to_buffer(src, 0, dst, 0, size);
        })?;
        Ok(Self {
            transfer,
            shape: shape.to_vec(),
            double,
        })
    }

    /// Poll once without blocking. True means wait() needs no further GPU work.
    pub fn is_ready(&mut self) -> Result<bool> {
        self.transfer.mapping.poll(&self.transfer.gpu)
    }

    /// Complete this transfer and return a detached CPU tensor.
    pub fn wait(self) -> Result<Tensor> {
        self.transfer
            .complete(|bytes| decode_tensor(bytes, &self.shape, self.double))
    }
}

// Validate the entire group before overwriting any bound input or advancing
// a stochastic layer. Synchronous and asynchronous requests share this layout.
struct BatchTransfer<'a, T> {
    gpu: &'a Gpu,
    commands: &'a commands::Program,
    input: &'a T,
    output: &'a T,
    batches: &'a [Tensor],
    upload: u64,
    download: u64,
    shape: Vec<usize>,
}

impl<'a, T: cable::CableTensor> BatchTransfer<'a, T> {
    fn new(
        gpu: &'a Gpu,
        commands: &'a commands::Program,
        input: &'a T,
        output: &'a T,
        batches: &'a [Tensor],
    ) -> Result<Self> {
        let dtype = if T::DOUBLE {
            xiyiml::DType::F64
        } else {
            xiyiml::DType::F32
        };
        if batches.is_empty()
            || batches
                .iter()
                .any(|v| v.dtype() != dtype || v.shape_ref() != input.shape())
        {
            return Err(invalid(
                "expected nonempty batches matching the bound input shape and dtype",
            ));
        }
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot download during GPU recording"));
        }
        let size = |v: &T| gpu.bytes(&[batches.len(), v.numel(), if T::DOUBLE { 2 } else { 1 }]);
        let mut shape = Vec::with_capacity(output.shape().len() + 1);
        shape.push(batches.len());
        shape.extend_from_slice(output.shape());
        Ok(Self {
            gpu,
            commands,
            input,
            output,
            batches,
            upload: size(input)?,
            download: size(output)?,
            shape,
        })
    }

    // Pack logical views straight into the upload without a stacked CPU tensor.
    fn write(&self, stack: &Buffer) -> Result<()> {
        {
            let mut bytes = stack.get_mapped_range_mut(..).map_err(backend)?;
            let step = self.input.buffer().size() as usize;
            for (i, batch) in self.batches.iter().enumerate() {
                with_host_bytes(batch, |src| {
                    bytes.slice(i * step..(i + 1) * step).copy_from_slice(src)
                })?;
            }
        }
        stack.unmap();
        Ok(())
    }

    fn encode(&self, enc: &mut CommandEncoder, stack: &Buffer, dst: &Buffer) {
        self.commands
            .encode_batches(enc, stack, self.input, self.output, dst);
    }

    fn submit(self) -> Result<GpuReadback> {
        let gpu = self.gpu;
        let stack = gpu.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("host prediction batches"),
            size: self.upload,
            usage: Usage::COPY_SRC,
            mapped_at_creation: true,
        });
        self.write(&stack)?;
        gpu.0
            .counters
            .upload
            .fetch_add(self.upload, Ordering::Relaxed);
        let transfer =
            gpu.start_readback(CommandEncoder::new(gpu), self.download, |enc, dst| {
                self.encode(enc, &stack, dst);
            })?;
        Ok(GpuReadback {
            transfer,
            shape: self.shape,
            double: T::DOUBLE,
        })
    }
}

// One fixed inference plan owns at most one reusable group. A first call or
// an occasional count change uses the normal transfer, preserving the hot slot.
#[derive(Debug, Default)]
pub(super) struct BatchReadback {
    previous: usize,
    slot: Option<Box<HostStaging>>,
}

impl BatchReadback {
    pub(super) fn predict<T: cable::CableTensor>(
        &mut self,
        commands: &commands::Program,
        input: &T,
        output: &T,
        batches: &[Tensor],
    ) -> Result<Tensor> {
        let gpu = input.gpu();
        let request = BatchTransfer::new(gpu, commands, input, output, batches)?;
        let count = batches.len();
        let previous = std::mem::replace(&mut self.previous, count);
        let slot = match &mut self.slot {
            Some(slot) if slot.write.size() == request.upload => slot,
            _ if count == previous && count <= 64 => {
                let Some(slot) = HostStaging::new(gpu, request.upload, request.download) else {
                    return request.submit()?.wait();
                };
                self.slot.insert(Box::new(slot))
            }
            _ => return request.submit()?.wait(),
        };
        let HostStaging { write, download } = slot.as_mut();
        let result = request.write(write).and_then(|()| {
            download.read_encoded(
                gpu,
                Some(write),
                |enc, dst| request.encode(enc, write, dst),
                |bytes| decode_tensor(bytes, &request.shape, T::DOUBLE),
            )
        });
        if result.is_err() {
            self.slot = None;
        }
        result
    }
}

impl Gpu {
    pub(super) fn predict_batches<T: cable::CableTensor>(
        &self,
        commands: &commands::Program,
        input: &T,
        output: &T,
        batches: &[Tensor],
    ) -> Result<GpuReadback> {
        BatchTransfer::new(self, commands, input, output, batches)?.submit()
    }

    /// Submit a resident F32/F64 expression together with its snapshot.
    /// The caller may run other work before calling [GpuReadback::wait].
    pub fn compute_host_async<T: cable::CableTensor>(
        &self,
        run: impl FnOnce() -> Result<T>,
    ) -> Result<GpuReadback> {
        let (encoder, x) = self.capture(run)?;
        x.check(self)?;
        let size = x.readback_buffer().size();
        let transfer = self.start_readback(encoder, size, |e, dst| {
            e.copy_buffer_to_buffer(x.readback_buffer(), 0, dst, 0, size);
        })?;
        Ok(GpuReadback {
            transfer,
            shape: x.shape().to_vec(),
            double: T::DOUBLE,
        })
    }
}

// A private input slot for repeated shape-stable host inference.
// Never cache host values: each prediction uploads the current logical view.
#[derive(Debug)]
pub(super) struct HostProgram<T> {
    input: T,
    program: commands::Program,
    output: T,
    view: bool,
    direct: bool,
    failed: bool,
    staging: Option<HostStaging>,
    batches: BatchReadback,
}

#[derive(Debug)]
pub(super) struct HostCache<T>(std::cell::RefCell<[Option<Box<HostProgram<T>>>; 2]>);

impl<T> Default for HostCache<T> {
    fn default() -> Self {
        Self(Default::default())
    }
}

impl<T> Clone for HostCache<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T: cable::CableTensor> HostCache<T> {
    pub(super) fn predict_group(
        &self,
        gpu: &Gpu,
        input: &Tensor,
        batches: Option<&[Tensor]>,
        single_layer: bool,
        run: impl FnOnce(&T) -> Result<T>,
    ) -> Result<Tensor> {
        self.with_program(gpu, input, single_layer && batches.is_none(), run, |plan| {
            if let Some(batches) = batches {
                plan.release_input();
                // A full F64 stack can exceed the device limit even when each
                // request fits. All batches have already been validated.
                if T::DOUBLE
                    && [&plan.input, &plan.output]
                        .iter()
                        .any(|v| gpu.check_cable_shape(&[batches.len(), v.numel()]).is_err())
                {
                    let outputs = batches
                        .iter()
                        .map(|x| {
                            plan.read(x, |bytes, v| decode_tensor(bytes, v.shape(), T::DOUBLE))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    return Tensor::stack(&outputs, 0);
                }
                return plan
                    .batches
                    .predict(&plan.program, &plan.input, &plan.output, batches);
            }
            // A pure view has no GPU work or state updates. Still return an
            // independent snapshot, including for non-contiguous inputs.
            if plan.view {
                return with_host_bytes(input, |bytes| {
                    decode_tensor(bytes, plan.output.shape(), T::DOUBLE)
                })?;
            }
            plan.read(input, |bytes, output| {
                decode_tensor(bytes, output.shape(), T::DOUBLE)
            })
        })
    }

    pub(super) fn predict_async(
        &self,
        gpu: &Gpu,
        input: &Tensor,
        run: impl FnOnce(&T) -> Result<T>,
    ) -> Result<GpuReadback> {
        self.with_program(gpu, input, false, run, |plan| {
            plan.release_input();
            write_slot(&plan.input, input)?;
            gpu.compute_host_async(|| {
                gpu.record(|enc| {
                    plan.program.encode(enc);
                    Ok(plan.output.clone())
                })
            })
        })
    }

    fn with_program<R>(
        &self,
        gpu: &Gpu,
        input: &Tensor,
        allow_direct: bool,
        run: impl FnOnce(&T) -> Result<T>,
        execute: impl FnOnce(&mut HostProgram<T>) -> Result<R>,
    ) -> Result<R> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot predict host output during recording"));
        }
        if !matches!(
            (input.dtype(), T::DOUBLE),
            (xiyiml::DType::F32, false) | (xiyiml::DType::F64, true)
        ) {
            return Err(invalid("host input precision differs from the bound slot"));
        }
        let mut slots = self.0.borrow_mut();
        let shape = input.shape_ref();
        if let Some(plan) = &mut slots[0]
            && !plan.failed
            && plan.input.shape() == shape
        {
            return execute(plan);
        }
        if slots[1]
            .as_ref()
            .is_some_and(|p| !p.failed && p.input.shape() == shape)
        {
            slots.swap(0, 1);
            return execute(slots[0].as_mut().unwrap());
        }

        // Build before evicting so a rejected shape cannot invalidate
        // either working binding. Keep a second small, single-op plan for
        // workloads alternating between a full and a partial batch.
        // Only a synchronous, single-layer request may opt into host-visible
        // storage. Do not change placement for graph intermediates or grouped
        // and asynchronous transfers that use their own staging buffers.
        let eligible = allow_direct
            && input.numel() <= DIRECT_LIMIT as usize / if T::DOUBLE { 8 } else { 4 }
            && gpu
                .0
                .device
                .features()
                .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
            && std::env::var_os("XIYIML_GPU_DISABLE_DIRECT_READBACK").is_none();
        let x = if eligible {
            host_allocation(gpu, Usage::MAP_WRITE, || T::allocate(gpu, shape))?
        } else {
            T::allocate(gpu, shape)?
        };
        let trace = || gpu.trace(|| run(&x));
        let (program, output) = if eligible {
            host_allocation(gpu, Usage::MAP_READ, trace)?
        } else {
            trace()?
        };
        output.check(gpu)?;
        let view = program.is_empty() && x.buffer() == output.buffer();
        let direct = eligible
            && program.fits_replay_budget(1)
            && x.buffer().usage().contains(Usage::MAP_WRITE)
            && output.buffer().usage().contains(Usage::MAP_READ);
        let next = Box::new(HostProgram {
            input: x,
            program,
            output,
            view,
            direct,
            failed: false,
            staging: None,
            batches: BatchReadback::default(),
        });
        slots[1] = slots[0]
            .take()
            .filter(|old| !old.failed && old.small() && next.small());
        execute(slots[0].insert(next))
    }
}

impl HostCache<GpuTensor> {
    pub(super) fn predict_classes(
        &self,
        gpu: &Gpu,
        input: &Tensor,
        run: impl FnOnce(&GpuTensor) -> Result<GpuTensor>,
    ) -> Result<Vec<usize>> {
        self.with_program(gpu, input, false, run, |plan| {
            plan.read(input, |bytes, _| decode_indices(bytes))
        })
    }
}

impl<T: cable::CableTensor> HostProgram<T> {
    // Async and grouped requests overwrite the input on the GPU. Give up
    // the CPU mapping first and use a queued upload on the next sync call.
    fn release_input(&mut self) {
        if self.direct
            && let Some(staging) = self.staging.take()
        {
            staging.write.unmap();
        }
    }

    fn small(&self) -> bool {
        self.input.buffer().size() + self.output.buffer().size() <= SyncReadback::LIMIT
            && (self.view || self.program.fits_replay_budget(1))
    }

    fn read<R>(
        &mut self,
        input: &Tensor,
        decode: impl FnOnce(&[u8], &T) -> Result<R>,
    ) -> Result<R> {
        let gpu = self.input.gpu();
        let output = &self.output;
        let decode = |bytes: &[u8]| decode(bytes, output);
        let n = output.readback_buffer().size();
        if self.direct {
            let first = self.staging.is_none();
            let staging = self.staging.get_or_insert_with(|| HostStaging {
                write: self.input.buffer().clone(),
                download: SyncReadback::from_buffer(output.buffer().clone()),
            });
            // A failed map or unwind must retire the entire pair, including
            // the program which still owns both primary buffers.
            self.failed = true;
            if first {
                with_host_bytes(input, |bytes| {
                    gpu.0.queue.write_buffer(&staging.write, 0, bytes)
                })?;
            } else {
                staging.upload(input)?;
            }
            let result = staging.download.read_encoded(
                gpu,
                Some(&staging.write),
                |enc, _| self.program.encode(enc),
                decode,
            );
            self.failed = result.is_err();
            return result;
        }
        if self.staging.is_none() {
            self.staging = HostStaging::new(gpu, self.input.buffer().size(), n);
        }
        if let Some(staging) = &mut self.staging {
            let result = staging.read(input, &self.input, &self.program, output, decode);
            // A failed mapping may leave just one buffer mapped. Keep the
            // immutable program, but never reuse a partially mapped pair.
            if result.is_err() {
                self.staging = None;
            }
            return result;
        }
        write_slot(&self.input, input)?;
        let mut encoder = CommandEncoder::new(gpu);
        self.program.encode(&mut encoder);
        gpu.finish_readback(
            encoder,
            n,
            |enc, dst| enc.copy_buffer_to_buffer(output.readback_buffer(), 0, dst, 0, n),
            decode,
        )
    }
}

// A private staging pair belongs to one shape and is only used by synchronous
// predictions. The input is mapped between calls. No input values are cached.
#[derive(Debug)]
struct HostStaging {
    write: Buffer,
    download: SyncReadback,
}

// Owned by one fixed program and its output. Asynchronous readbacks keep
// their own staging buffers so their snapshots can outlive later predictions.
#[derive(Debug)]
pub(super) struct SyncReadback {
    read: Buffer,
    next: Option<wgpu::CommandBuffer>,
    done: Arc<Callbacks>,
}

impl HostStaging {
    fn new(gpu: &Gpu, input: u64, output: u64) -> Option<Self> {
        // Keep large transfers on the shared readback path.
        if input + output > SyncReadback::LIMIT {
            return None;
        }
        Some(Self {
            write: gpu.0.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: input,
                usage: Usage::MAP_WRITE | Usage::COPY_SRC,
                mapped_at_creation: true,
            }),
            download: SyncReadback::new(gpu, output),
        })
    }

    fn upload(&self, input: &Tensor) -> Result<()> {
        {
            let mut dest = self.write.get_mapped_range_mut(..).map_err(backend)?;
            with_host_bytes(input, |src| dest.copy_from_slice(src))?;
        }
        self.write.unmap();
        Ok(())
    }

    fn read<T: cable::CableTensor, R>(
        &mut self,
        input: &Tensor,
        x: &T,
        program: &commands::Program,
        output: &T,
        decode: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        self.upload(input)?;
        self.download
            .read(program, output, Some((&self.write, x.buffer())), decode)
    }
}

impl SyncReadback {
    pub(super) const LIMIT: u64 = 2 << 20;

    pub(super) fn new(gpu: &Gpu, size: u64) -> Self {
        Self::from_buffer(gpu.staging_buffer(size))
    }

    fn from_buffer(read: Buffer) -> Self {
        Self {
            read,
            next: None,
            done: Arc::default(),
        }
    }

    pub(super) fn read<T: cable::CableTensor, R>(
        &mut self,
        program: &commands::Program,
        output: &T,
        upload: Option<(&Buffer, &Buffer)>,
        decode: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        self.read_encoded(
            output.gpu(),
            upload.map(|(src, _)| src),
            |enc, read| {
                if let Some((src, dst)) = upload {
                    enc.copy_buffer_to_buffer(src, 0, dst, 0, src.size());
                }
                program.encode(enc);
                enc.copy_buffer_to_buffer(output.buffer(), 0, read, 0, read.size());
            },
            decode,
        )
    }

    fn read_encoded<R>(
        &mut self,
        gpu: &Gpu,
        write: Option<&Buffer>,
        record: impl Fn(&mut CommandEncoder, &Buffer),
        decode: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        let n = self.read.size();
        let encode = || {
            let mut enc = CommandEncoder::new(gpu);
            record(&mut enc, &self.read);
            enc.finish()
        };
        let (index, through) = gpu.submit_finished(self.next.take().or_else(encode));
        if let Some(write) = write {
            gpu.0
                .counters
                .upload
                .fetch_add(write.size(), Ordering::Relaxed);
        }
        gpu.0.counters.download.fetch_add(n, Ordering::Relaxed);
        // A concurrent poller may still be returning from the previous
        // callback. Reuse the cells only after all callback owners have left.
        if let Some(done) = Arc::get_mut(&mut self.done) {
            for cell in done {
                cell.take();
            }
        } else {
            self.done = Arc::default();
        }
        let mapping = Mapping::new(&self.read, n, write, index, through, self.done.clone());
        // Recording only references buffers. The next submission observes
        // any intervening writes to the bound input and model parameters.
        self.next = encode();
        mapping.wait(gpu)?;
        let value = decode(&self.read.get_mapped_range(..).map_err(backend)?);
        self.read.unmap();
        value
    }
}

pub(super) fn predict_bound<T: cable::CableTensor>(
    slot: &mut Option<Box<SyncReadback>>,
    program: &commands::Program,
    output: &T,
) -> Result<Tensor> {
    read_bound(slot, program, output, |bytes| {
        decode_tensor(bytes, output.shape(), T::DOUBLE)
    })
}

// A slot belongs to exactly one program/output pair. Keep large downloads
// on the shared path and never reuse a buffer after a failed map.
pub(super) fn read_bound<T: cable::CableTensor, R>(
    slot: &mut Option<Box<SyncReadback>>,
    program: &commands::Program,
    output: &T,
    decode: impl FnOnce(&[u8]) -> Result<R>,
) -> Result<R> {
    if SEGMENT.with_borrow(Option::is_some) {
        return Err(invalid("cannot predict host output during recording"));
    }
    let gpu = output.gpu();
    output.check(gpu)?;
    let n = output.readback_buffer().size();
    if n > SyncReadback::LIMIT {
        return gpu.readback(
            n,
            |enc, dst| {
                program.encode(enc);
                enc.copy_buffer_to_buffer(output.readback_buffer(), 0, dst, 0, n);
            },
            decode,
        );
    }
    let staging = slot.get_or_insert_with(|| Box::new(SyncReadback::new(gpu, n)));
    let result = staging.read(program, output, None, decode);
    if result.is_err() {
        *slot = None;
    }
    result
}

pub(super) fn decode_tensor(bytes: &[u8], shape: &[usize], double: bool) -> Result<Tensor> {
    if double {
        let values: &[f64] = bytemuck::try_cast_slice(bytes).map_err(backend)?;
        Tensor::new(values.to_vec(), shape.to_vec())
    } else {
        tensor(bytes, shape)
    }
}

fn with_host_bytes<R>(input: &Tensor, apply: impl FnOnce(&[u8]) -> R) -> Result<R> {
    match input.dtype() {
        xiyiml::DType::F32 => {
            input.cpu_read(|v| apply(bytemuck::cast_slice(v)), |_| unreachable!())
        }
        xiyiml::DType::F64 => {
            input.cpu_read(|_| unreachable!(), |v| apply(bytemuck::cast_slice(v)))
        }
        _ => Err(invalid("expected F32 or F64 input")),
    }
}

pub(super) fn write_slot<T: cable::CableTensor>(slot: &T, input: &Tensor) -> Result<()> {
    if SEGMENT.with_borrow(Option::is_some) {
        return Err(invalid("cannot overwrite host slots during GPU recording"));
    }
    if slot.shape() != input.shape_ref() {
        return Err(Error::InvalidShape(
            "batch must match the bound input shape".into(),
        ));
    }
    if (input.dtype() == xiyiml::DType::F64) != T::DOUBLE {
        return Err(invalid("host input precision differs from the bound slot"));
    }
    with_host_bytes(input, |bytes| {
        let gpu = slot.gpu();
        gpu.flush();
        gpu.0.queue.write_buffer(slot.buffer(), 0, bytes);
        gpu.0
            .counters
            .upload
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
    })
}
