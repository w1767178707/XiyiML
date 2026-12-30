//! Per-axis windows with a device-resident logical shape.
use super::*;
use xiyiml::{DType, Tensor};

/// A tensor slice with device-computed offsets and lengths along any axes.
/// The cropped values start at coordinate zero and are right-padded with
/// zeros to the input shape. Bounds are recomputed during replay.
///
/// Use [Self::flatten] to compact the result without reading its size.
/// [Self::shape], [Self::materialize] and [Self::to_cpu] synchronize.
#[derive(Clone, Debug)]
pub struct GpuWindow<T = GpuTensor> {
    values: T,
    // Three contiguous u32 arrays: lengths, starting coordinates, capacities.
    meta: GpuTensor,
}

// Retain both offsets and indirect dispatch arguments across an optional
// allocation boundary. The data transfer never has to reserve a second time.
struct WindowRanges<T> {
    offsets: GpuTensor,
    grids: Buffer,
    removed: T,
    truncated: T,
}

impl Gpu {
    pub(super) fn window_kernels(&self) -> Result<&[ComputePipeline; 8]> {
        self.cached_program(
            &self.0.windows,
            [
                "window_bounds",
                "window_copy",
                "window_pack",
                "window_test",
                "window_reserve",
                "window_transfer",
                "segment_reserve",
                "segment_copy",
            ],
            &[],
            include_str!("window.wgsl"),
        )
    }
}

impl<T: CableTensor> GpuWindow<T> {
    /// Crop every axis. Each bound tensor contains one number per axis in
    /// input order. For rank one, a scalar is also accepted. Values truncate
    /// toward zero. Negative values and NaNs mean zero. Starts clip to the
    /// input dimension and lengths clip to the remaining space.
    pub fn new(input: &T, starts: &T, lengths: &T) -> Result<Self> {
        Self::build(input, Some(starts), lengths)
    }

    /// Crop all axes from their origins. See [Self::new] for bounds.
    pub fn prefix(input: &T, lengths: &T) -> Result<Self> {
        Self::build(input, None, lengths)
    }

    /// Crop directly from the original input into an exactly sized tensor.
    /// Bounds follow [Self::new]. One host wait reads four bytes per axis.
    /// This allocates no padded intermediate. Empty crops return None.
    pub fn crop_exact(input: &T, starts: &T, lengths: &T) -> Result<Option<T>> {
        Ok(
            Self::crop_exact_many(&[(input, Some(starts), lengths)], None)?
                .pop()
                .flatten(),
        )
    }

    /// Like [Self::crop_exact], with every start coordinate set to zero.
    pub fn prefix_exact(input: &T, lengths: &T) -> Result<Option<T>> {
        Ok(Self::crop_exact_many(&[(input, None, lengths)], None)?
            .pop()
            .flatten())
    }

    /// Crop independent inputs directly to their live shapes with one wait.
    /// Each request is `(input, starts, lengths)`; `None` starts at the origin.
    /// Ranks can differ. Inputs and bounds must share a GPU and dtype.
    ///
    /// Reads four bytes per axis, checks the total element budget before
    /// allocating any output, and returns `None` in place of empty crops.
    /// An empty request list does no work. Call outside command recording.
    pub fn crop_exact_many(
        requests: &[(&T, Option<&T>, &T)],
        max_total_elements: Option<usize>,
    ) -> Result<Vec<Option<T>>> {
        let Some(&(input, ..)) = requests.first() else {
            return Ok(Vec::new());
        };
        let gpu = input.gpu();
        let (encoder, bounds) = gpu.capture(|| {
            requests
                .iter()
                .map(|&(x, starts, lengths)| {
                    x.check(gpu)?;
                    Self::bounds(x, starts, lengths)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let shapes = gpu.read_window_shapes(
            encoder,
            bounds
                .iter()
                .zip(requests)
                .map(|(meta, (x, ..))| (meta, x.shape())),
        )?;
        if let Some(mut remaining) = max_total_elements {
            // Each clipped shape is bounded by its validated input shape.
            for shape in &shapes {
                remaining = remaining
                    .checked_sub(shape.iter().product())
                    .ok_or_else(|| invalid("exact crops exceed the element budget"))?;
            }
        }
        gpu.segment(|| {
            requests
                .iter()
                .zip(bounds)
                .zip(shapes)
                .map(|((&(x, ..), meta), shape)| {
                    (!shape.contains(&0))
                        .then(|| Self::copy_to_shape(x, &meta, &shape, 3))
                        .transpose()
                })
                .collect()
        })
    }

    // Mode 3 gathers into exact storage. Its inverse uses the same compact
    // strides as a packed seed. Only the bounds and original shape are saved.
    pub(super) fn copy_to_shape(
        input: &T,
        meta: &GpuTensor,
        shape: &[usize],
        mode: u32,
    ) -> Result<T> {
        let gpu = meta.gpu();
        input.check(gpu)?;
        if input.token_info().is_some() {
            return Err(invalid("window data must be floating"));
        }
        let out = T::allocate(gpu, shape)?;
        gpu.record(|enc| Self::copy(enc, meta, input, &out, mode))?;
        Ok(out)
    }

    fn build(input: &T, starts: Option<&T>, lengths: &T) -> Result<Self> {
        let gpu = input.gpu();
        gpu.segment(|| {
            let meta = Self::bounds(input, starts, lengths)?;
            let values = Self::copy_to_shape(input, &meta, input.shape(), 0)?;
            Ok(Self { values, meta })
        })
    }

    pub(super) fn bounds(input: &T, starts: Option<&T>, lengths: &T) -> Result<GpuTensor> {
        let gpu = input.gpu();
        let shape = input.shape();
        let rank = shape.len();
        input.check(gpu)?;
        if rank == 0 || input.token_info().is_some() {
            return Err(invalid("expected a non-scalar floating window input"));
        }
        for bound in starts.into_iter().chain([lengths]) {
            bound.check(gpu)?;
            if bound.token_info().is_some() || bound.shape().len() > 1 || bound.numel() != rank {
                return Err(invalid("expected one floating window bound per axis"));
            }
        }
        let kernels = gpu.window_kernels()?;
        let meta = gpu.allocate(&[3, rank])?;
        gpu.record(|enc| {
            // Chunk the static extents to fit cached uniforms, not a fixed rank.
            for (i, dims) in shape.chunks(60).enumerate() {
                let mut params = [0; 64];
                params[..4].copy_from_slice(&[
                    rank as u32,
                    (i * 60) as u32,
                    1 + u32::from(T::DOUBLE),
                    u32::from(starts.is_none()),
                ]);
                for (word, &n) in params[4..].iter_mut().zip(dims) {
                    *word = n as u32;
                }
                gpu.dispatch(
                    enc,
                    &kernels[0],
                    &params,
                    &[
                        starts.unwrap_or(lengths).buffer(),
                        lengths.buffer(),
                        &meta.buffer,
                    ],
                    [1, 1],
                )?;
            }
            Ok(())
        })?;
        Ok(meta)
    }

    fn copy(enc: &mut CommandEncoder, meta: &GpuTensor, src: &T, dst: &T, mode: u32) -> Result<()> {
        let words = dst.buffer().size() / 4;
        let gpu = dst.gpu();
        gpu.dispatch(
            enc,
            &gpu.window_kernels()?[1],
            &[
                words as u32,
                1 + u32::from(T::DOUBLE),
                dst.shape().len() as u32,
                mode,
            ],
            &[src.buffer(), &meta.buffer, dst.buffer()],
            grid_128(words as usize),
        )
    }

    /// Access the fixed-capacity tensor without synchronizing.
    pub fn padded(&self) -> &T {
        &self.values
    }

    /// Test a logical dimension on the device, for example in a loop condition.
    pub fn more_than(&self, axis: usize, n: usize) -> Result<T> {
        let Some(&limit) = self.values.shape().get(axis) else {
            return Err(invalid("window axis out of range"));
        };
        let gpu = self.values.gpu();
        let out = T::allocate(gpu, &[])?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.window_kernels()?[3],
                &[
                    axis as u32,
                    1 + u32::from(T::DOUBLE),
                    n.min(limit) as u32,
                    0,
                ],
                &[&self.meta.buffer, out.buffer()],
                [1, 1],
            )
        })?;
        Ok(out)
    }

    /// Scatter a padded output gradient into the original tensor shape.
    /// The discrete offsets and lengths have no derivative.
    pub fn vjp(&self, dy: &T) -> Result<T> {
        if dy.shape() != self.values.shape() {
            return Err(invalid("window VJP expects the full padded shape"));
        }
        self.scatter(dy, 1)
    }

    /// Scatter a cotangent for [Self::flatten] back to the input of the
    /// window. Use a one-dimensional seed of the full flattened capacity.
    pub fn flatten_vjp(&self, dy: &T) -> Result<T> {
        if dy.shape() != [self.values.numel()] {
            return Err(invalid(
                "packed window VJP expects a flat full-capacity seed",
            ));
        }
        self.scatter(dy, 2)
    }

    fn scatter(&self, dy: &T, mode: u32) -> Result<T> {
        Self::copy_to_shape(dy, &self.meta, self.values.shape(), mode)
    }

    fn pack(&self, shape: &[usize]) -> Result<(T, T)> {
        let gpu = self.values.gpu();
        let out = T::allocate(gpu, shape)?;
        let removed = T::allocate(gpu, &[1])?;
        let words = out.buffer().size() / 4;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.window_kernels()?[2],
                &[
                    words as u32,
                    1 + u32::from(T::DOUBLE),
                    self.values.shape().len() as u32,
                    0,
                ],
                &[
                    self.values.buffer(),
                    &self.meta.buffer,
                    out.buffer(),
                    removed.buffer(),
                ],
                grid_128(words as usize),
            )
        })?;
        Ok((out, removed))
    }

    /// Pack the live elements in row-major order as a device-counted vector.
    /// This also works for an empty window and never reads the shape.
    pub fn flatten(&self) -> Result<GpuRows<T>> {
        let (values, removed) = self.pack(&[self.values.numel()])?;
        Ok(GpuRows::packed(values, removed))
    }

    /// Concatenate the live elements of a nonempty list of windows, in order.
    /// Ranks and shapes can differ. The capacity is the sum of all input
    /// capacities. See [Self::flatten_prefix] for a fixed budget or
    /// [Self::flatten_exact] for a single exact-size allocation.
    pub fn flatten_many(windows: &[&Self]) -> Result<GpuRows<T>> {
        let capacity = Self::capacity_sum(windows)
            .ok_or_else(|| invalid("combined window capacity overflow"))?;
        Ok(Self::flatten_prefix(windows, capacity)?.0)
    }

    fn capacity_sum(windows: &[&Self]) -> Option<usize> {
        windows
            .iter()
            .try_fold(0usize, |n, w| n.checked_add(w.values.numel()))
    }

    /// Concatenate all live elements into one exactly sized device vector.
    /// Returns None for an all-empty selection. No capacity guess or retry
    /// is required, even when the input capacities exceed one storage buffer.
    /// One host wait reads the total length (4 bytes) and, only if necessary,
    /// an overflow flag (4 bytes). Use outside capture, after replay.
    pub fn flatten_exact(windows: &[&Self]) -> Result<Option<T>> {
        Self::flatten_exact_with_limit(windows, usize::MAX)
    }

    /// Like [Self::flatten_exact], with a hard budget for the output in
    /// elements. If the live length exceeds the budget or the device limit,
    /// return an error before allocating any output payload. To keep a
    /// truncated result instead, use [Self::flatten_prefix].
    pub fn flatten_exact_with_limit(windows: &[&Self], max_elements: usize) -> Result<Option<T>> {
        let gpu = windows
            .first()
            .ok_or_else(|| invalid("expected windows"))?
            .values
            .gpu();
        let width = 1 + u64::from(T::DOUBLE);
        // Match both the adapter byte limit and the shader's word indexing.
        let device_limit = (gpu.0.limit / 4).min(u64::from(u32::MAX)) / width;
        let limit = device_limit.min(max_elements as u64);
        let fits = Self::capacity_sum(windows).is_some_and(|n| n as u64 <= limit);
        let (encoder, ranges) =
            gpu.capture(|| gpu.record(|enc| Self::reserve_many(enc, gpu, windows, limit as u32)))?;
        let count = gpu.finish_readback(
            encoder,
            if fits { 4 } else { 8 },
            |enc, dst| {
                enc.copy_buffer_to_buffer(
                    &ranges.offsets.buffer,
                    4 * windows.len() as u64,
                    dst,
                    0,
                    4,
                );
                if !fits {
                    enc.copy_buffer_to_buffer(
                        ranges.truncated.buffer(),
                        4 * (width - 1),
                        dst,
                        4,
                        4,
                    );
                }
            },
            |bytes| {
                if bytes[4..].iter().any(|&b| b != 0) {
                    return Err(invalid(format!(
                        "packed windows exceed the output limit of {limit} elements"
                    )));
                }
                Ok(bytemuck::pod_read_unaligned::<u32>(&bytes[..4]) as usize)
            },
        )?;
        if count == 0 {
            return Ok(None);
        }
        let out = T::allocate(gpu, &[count])?;
        // Every element of the new allocation is live, so no padding clear.
        gpu.record(|enc| Self::copy_many(enc, windows, &out, None, &ranges))?;
        Ok(Some(out))
    }

    /// Concatenate at most `capacity` elements in row-major order. The scalar
    /// on the device is one if any live values were truncated and zero otherwise.
    /// The GPU assigns each window a contiguous range in one preallocated
    /// vector and dispatches copies only for the retained elements. Every
    /// replay recalculates the ranges without reading a length on the host.
    /// The allocation itself is fixed and the unused tail is zero.
    pub fn flatten_prefix(windows: &[&Self], capacity: usize) -> Result<(GpuRows<T>, T)> {
        let first = windows.first().ok_or_else(|| invalid("expected windows"))?;
        let values = T::allocate(first.values.gpu(), &[capacity])?;
        let (removed, truncated) = Self::transfer_many(windows, &values, None)?;
        Ok((GpuRows::packed(values, removed), truncated))
    }

    /// Scatter a full-capacity flat cotangent back into each original input
    /// shape. The seed length is the budget used by [Self::flatten_prefix]
    /// (the sum of capacities for [Self::flatten_many] or the live length
    /// for a nonempty [Self::flatten_exact] result). Truncated and
    /// padded positions have zero gradient. Repeated inputs get separate VJPs.
    pub fn flatten_many_vjp(windows: &[&Self], dy: &T) -> Result<Vec<T>> {
        if windows.is_empty() || dy.shape().len() != 1 || dy.token_info().is_some() {
            return Err(invalid("expected windows and a flat floating cotangent"));
        }
        let gradients = windows
            .iter()
            .map(|w| T::allocate(dy.gpu(), w.values.shape()))
            .collect::<Result<Vec<_>>>()?;
        Self::transfer_many(windows, dy, Some(&gradients))?;
        Ok(gradients)
    }

    fn transfer_many(windows: &[&Self], flat: &T, gradients: Option<&[T]>) -> Result<(T, T)> {
        let gpu = flat.gpu();
        gpu.record(|enc| {
            if let Some(dx) = gradients {
                for tensor in dx {
                    enc.clear_buffer(tensor.buffer());
                }
            } else {
                enc.clear_buffer(flat.buffer());
            }
            let ranges = Self::reserve_many(enc, gpu, windows, flat.numel() as u32)?;
            Self::copy_many(enc, windows, flat, gradients, &ranges)?;
            Ok((ranges.removed, ranges.truncated))
        })
    }

    fn reserve_many(
        enc: &mut CommandEncoder,
        gpu: &Gpu,
        windows: &[&Self],
        capacity: u32,
    ) -> Result<WindowRanges<T>> {
        for window in windows {
            window.values.check(gpu)?;
        }
        let kernels = gpu.window_kernels()?;
        let offsets = gpu.allocate(&[windows.len() + 1])?;
        let removed = T::allocate(gpu, &[1])?;
        let truncated = T::allocate(gpu, &[])?;
        let grids = gpu.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("packed window dispatch dimensions"),
            size: gpu.bytes(&[windows.len(), 3])?,
            usage: Usage::STORAGE | Usage::INDIRECT,
            mapped_at_creation: false,
        });
        let width = 1 + u32::from(T::DOUBLE);
        for (i, w) in windows.iter().enumerate() {
            let rank = w.values.shape().len() as u32;
            gpu.dispatch(
                enc,
                &kernels[4],
                &[capacity, width, rank, i as u32],
                &[
                    &w.meta.buffer,
                    &offsets.buffer,
                    removed.buffer(),
                    truncated.buffer(),
                    &grids,
                ],
                [1, 1],
            )?;
        }
        Ok(WindowRanges {
            offsets,
            grids,
            removed,
            truncated,
        })
    }

    fn copy_many(
        enc: &mut CommandEncoder,
        windows: &[&Self],
        flat: &T,
        gradients: Option<&[T]>,
        ranges: &WindowRanges<T>,
    ) -> Result<()> {
        let gpu = flat.gpu();
        let kernels = gpu.window_kernels()?;
        let width = 1 + u32::from(T::DOUBLE);
        let mut copies = Vec::with_capacity(windows.len());
        for (i, w) in windows.iter().enumerate() {
            let rank = w.values.shape().len() as u32;
            let (src, dst) = match gradients {
                Some(dx) => (flat, &dx[i]),
                None => (&w.values, flat),
            };
            copies.push(gpu.prepare(
                &kernels[5],
                &[u32::from(gradients.is_some()), width, rank, i as u32],
                &[
                    src.buffer(),
                    &w.meta.buffer,
                    dst.buffer(),
                    &ranges.offsets.buffer,
                ],
                [1, 1], // Actual grid comes from the preceding reservations.
            )?);
        }
        enc.indirect(&copies.into(), &ranges.grids);
        Ok(())
    }

    /// Read all logical lengths in one transfer of four bytes per axis.
    pub fn shape(&self) -> Result<Vec<usize>> {
        let size = 4 * self.values.shape().len() as u64;
        self.values.gpu().readback(
            size,
            |enc, dst| enc.copy_buffer_to_buffer(&self.meta.buffer, 0, dst, 0, size),
            |bytes| decode_shape(bytes, self.values.shape()),
        )
    }

    /// Read the shape and return a dense resident tensor, or None if empty.
    pub fn materialize(&self) -> Result<Option<T>> {
        self.dense(&self.shape()?)
    }

    fn dense(&self, shape: &[usize]) -> Result<Option<T>> {
        let cap = self.values.shape();
        if shape.contains(&0) {
            return Ok(None);
        }
        if shape == cap {
            return Ok(Some(self.values.clone()));
        }
        // A shortened leading dimension is still a contiguous prefix.
        if shape[1..] == cap[1..] {
            let gpu = self.values.gpu();
            let out = T::allocate(gpu, shape)?;
            gpu.record(|enc| {
                enc.copy_buffer_to_buffer(
                    self.values.buffer(),
                    0,
                    out.buffer(),
                    0,
                    out.buffer().size(),
                );
                Ok(())
            })?;
            return Ok(Some(out));
        }
        // The host has already validated the live shape. Gather directly
        // from the origin of the padded crop, without another count buffer.
        Self::copy_to_shape(&self.values, &self.meta, shape, 4).map(Some)
    }

    /// Materialize and reshape in row-major order. The live prefix of the
    /// one-dimensional F32 or F64 `dimensions` gives the output axes. Its
    /// live count determines rank, including rank zero for a scalar. One -1
    /// may be inferred. A zero-sized result returns None. Only the window
    /// shape, dimension-vector capacity and rank metadata are downloaded in
    /// one wait. The dense payload remains on the GPU.
    pub fn materialize_as<S: CableTensor>(&self, dimensions: &GpuRows<S>) -> Result<Option<T>> {
        Ok(Self::materialize_as_many(&[(self, dimensions)], None)?
            .pop()
            .flatten())
    }

    /// Resolve multiple device-computed ranks and shapes with one host wait.
    /// Each pair follows [Self::materialize_as]. Dimension vectors can use a
    /// different precision from the windows. All tensors share one device.
    /// Validate every reshape and the total live element budget before
    /// allocating outputs. Full windows retain their existing storage.
    /// Empty windows yield `None` in input order. Call outside capture.
    pub fn materialize_as_many<S: CableTensor>(
        requests: &[(&Self, &GpuRows<S>)],
        max_total_elements: Option<usize>,
    ) -> Result<Vec<Option<T>>> {
        let Some(&(first, _)) = requests.first() else {
            return Ok(Vec::new());
        };
        let gpu = first.values.gpu();
        let width = if S::DOUBLE { 8 } else { 4 };
        let mut copies = Vec::with_capacity(3 * requests.len());
        for &(window, dimensions) in requests {
            window.values.check(gpu)?;
            let dims = dimensions.padded();
            dims.check(gpu)?;
            if dims.shape().len() != 1 {
                return Err(invalid("expected a vector of window dimensions"));
            }
            let vector = dims.readback_buffer();
            copies.push((vector, vector.size()));
            copies.push((
                window.meta.buffer.readback_buffer(),
                4 * window.values.shape().len() as u64,
            ));
            if let Some(counter) = dimensions.dynamic_counter() {
                copies.push((counter, 4));
            }
        }
        let size = copies.iter().try_fold(0u64, |sum, &(_, bytes)| {
            sum.checked_add(bytes)
                .filter(|&n| n <= gpu.0.limit)
                .ok_or_else(|| invalid("window shape metadata exceeds one staging buffer"))
        })?;
        let plans = gpu.readback(
            size,
            |enc, dst| {
                let mut offset = 0;
                for &(src, bytes) in &copies {
                    enc.copy_buffer_to_buffer(src, 0, dst, offset, bytes);
                    offset += bytes;
                }
            },
            |mut bytes| {
                let mut remaining = max_total_elements;
                let mut plans = Vec::with_capacity(requests.len());
                for &(window, dimensions) in requests {
                    let cap = window.values.shape();
                    let (raw, tail) = bytes.split_at(dimensions.capacity() * width);
                    let (sizes, tail) = tail.split_at(4 * cap.len());
                    bytes = tail;
                    let shape = decode_shape(sizes, cap)?;
                    let rank = if dimensions.dynamic_counter().is_some() {
                        let (word, tail) = bytes.split_at(4);
                        bytes = tail;
                        rows::live_count(dimensions.capacity(), word)?
                    } else {
                        dimensions.capacity()
                    };
                    let count = shape.iter().product();
                    let target = reshape_dims(&raw[..rank * width], width, count)?;
                    if let Some(limit) = &mut remaining {
                        *limit = limit
                            .checked_sub(count)
                            .ok_or_else(|| invalid("window reshapes exceed the element budget"))?;
                    }
                    plans.push((shape, target));
                }
                Ok(plans)
            },
        )?;
        gpu.segment(|| {
            requests
                .iter()
                .zip(plans)
                .map(|(&(window, _), (shape, target))| {
                    window.dense(&shape)?.map(|v| v.view(&target)).transpose()
                })
                .collect()
        })
    }

    /// Download a dense CPU tensor, preserving all axes even for an empty slice.
    /// Up to 64 KiB (including shape), transfer the capacity and shape in one
    /// wait. For larger windows read the shape first and transfer live data only.
    pub fn to_cpu(&self) -> Result<Tensor> {
        let gpu = self.values.gpu();
        let payload = self.values.buffer().size();
        let header = 4 * self.values.shape().len() as u64;
        if rows::readback_together(gpu, payload + header) {
            let (enc, (packed, _)) = gpu.capture(|| self.pack(&[self.values.numel()]))?;
            return gpu.finish_readback(
                enc,
                payload + header,
                |enc, dst| {
                    // Put the payload first to preserve alignment for F64.
                    enc.copy_buffer_to_buffer(packed.buffer(), 0, dst, 0, payload);
                    enc.copy_buffer_to_buffer(&self.meta.buffer, 0, dst, payload, header);
                },
                |bytes| {
                    let (data, raw_shape) = bytes.split_at(payload as usize);
                    let shape = decode_shape(raw_shape, self.values.shape())?;
                    let count = shape.iter().product::<usize>();
                    let size = count * if T::DOUBLE { 8 } else { 4 };
                    crate::readback::decode_tensor(&data[..size], &shape, T::DOUBLE)
                },
            );
        }
        let shape = self.shape()?;
        let (enc, dense) = gpu.capture(|| self.dense(&shape))?;
        let Some(dense) = dense else {
            return Tensor::new_with_dtype(
                vec![],
                shape,
                if T::DOUBLE { DType::F64 } else { DType::F32 },
            );
        };
        Ok(gpu.download_after(Some(enc), &[&dense])?.remove(0))
    }
}

type WindowBatch<T> = Vec<Option<T>>;

impl Gpu {
    /// Read logical lengths for many windows with one wait. The result lists
    /// F32 windows first and then F64 windows in their respective input order.
    /// All windows must belong to this context. An empty group does no work.
    pub fn window_shapes(
        &self,
        f32_windows: &[&GpuWindow],
        f64_windows: &[&GpuWindow<GpuTensor64>],
    ) -> Result<Vec<Vec<usize>>> {
        if f32_windows.is_empty() && f64_windows.is_empty() {
            return Ok(Vec::new());
        }
        let headers = f32_windows
            .iter()
            .map(|w| (&w.meta, w.values.shape()))
            .chain(f64_windows.iter().map(|w| (&w.meta, w.values.shape())));
        self.read_window_shapes(CommandEncoder::new(self), headers)
    }

    pub(super) fn read_window_shapes<'a>(
        &self,
        encoder: CommandEncoder,
        headers: impl Iterator<Item = (&'a GpuTensor, &'a [usize])> + Clone,
    ) -> Result<Vec<Vec<usize>>> {
        let mut total = 0u64;
        for (meta, _) in headers.clone() {
            self.check(meta)?;
            total = total
                .checked_add(4 * meta.shape()[1] as u64)
                .filter(|&n| n <= self.0.limit)
                .ok_or_else(|| invalid("window headers exceed one staging buffer"))?;
        }
        if total == 0 {
            return Ok(vec![]);
        }
        self.finish_readback(
            encoder,
            total,
            |enc, dst| {
                let mut offset = 0;
                for (meta, _) in headers.clone() {
                    let size = 4 * meta.shape()[1] as u64;
                    enc.copy_buffer_to_buffer(&meta.buffer, 0, dst, offset, size);
                    offset += size;
                }
            },
            |mut bytes| {
                let mut shapes = Vec::with_capacity(headers.size_hint().0);
                for (_, cap) in headers.clone() {
                    let (head, tail) = bytes.split_at(4 * cap.len());
                    shapes.push(decode_shape(head, cap)?);
                    bytes = tail;
                }
                Ok(shapes)
            },
        )
    }

    /// Read all shapes once and batch any device-side copies into at most
    /// one further submission. The two output groups preserve the F32 and
    /// F64 input orders. Empty windows produce None. Full windows share
    /// storage with their padded tensors.
    pub fn materialize_windows(
        &self,
        f32_windows: &[&GpuWindow],
        f64_windows: &[&GpuWindow<GpuTensor64>],
    ) -> Result<(WindowBatch<GpuTensor>, WindowBatch<GpuTensor64>)> {
        let shapes = self.window_shapes(f32_windows, f64_windows)?;
        let (a, b) = shapes.split_at(f32_windows.len());
        self.batch(|| {
            let left = f32_windows
                .iter()
                .zip(a)
                .map(|(w, shape)| w.dense(shape))
                .collect::<Result<_>>()?;
            let right = f64_windows
                .iter()
                .zip(b)
                .map(|(w, shape)| w.dense(shape))
                .collect::<Result<_>>()?;
            Ok((left, right))
        })
    }
}

fn decode_shape(bytes: &[u8], cap: &[usize]) -> Result<Vec<usize>> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cap)
        .map(|(chunk, &n)| {
            let len = bytemuck::pod_read_unaligned::<u32>(chunk) as usize;
            if len > n {
                Err(invalid("window shape exceeds capacity"))
            } else {
                Ok(len)
            }
        })
        .collect()
}

// Only the live prefix contains shape instructions. Never convert a fractional
// or nonfinite dimension with a saturating cast, even for an empty window.
fn reshape_dims(data: &[u8], width: usize, count: usize) -> Result<Vec<usize>> {
    let mut dims = Vec::with_capacity(data.len() / width);
    let mut infer = None;
    let mut product = 1usize;
    for raw in data.chunks_exact(width) {
        let d = if width == 4 {
            f64::from(bytemuck::pod_read_unaligned::<f32>(raw))
        } else {
            bytemuck::pod_read_unaligned::<f64>(raw)
        };
        if d == -1. && infer.is_none() {
            infer = Some(dims.len());
            dims.push(1);
        } else if (0.0..=u32::MAX as f64).contains(&d) && d.fract() == 0. {
            let n = d as usize;
            product = product
                .checked_mul(n)
                .ok_or_else(|| invalid("window shape overflow"))?;
            dims.push(n);
        } else {
            return Err(invalid(
                "expected nonnegative integer dimensions and at most one -1",
            ));
        }
    }
    if let Some(axis) = infer {
        if product == 0 || !count.is_multiple_of(product) {
            return Err(invalid("cannot infer window dimension"));
        }
        dims[axis] = count / product;
    } else if count != product {
        return Err(invalid("window reshape changes element count"));
    }
    Ok(dims)
}
