//! Sparse binary inputs with GPU-generated indirect dispatch dimensions.
use super::*;

const PARAMS: usize = 26;

#[derive(Clone, Debug)]
enum EventGrid {
    Known(u32),
    Indirect(Buffer),
}

/// Flat indices of active sites. Compaction order is not guaranteed. Uploaded
/// events use their exact count. Mutable rasters use an indirect GPU grid.
#[derive(Clone, Debug)]
pub struct GpuSpikeEvents {
    pub(crate) gpu: Gpu,
    shape: Vec<usize>,
    pub(crate) list: storage::Storage,
    grid: EventGrid,
    // Optional contiguous words co-produced by ID compaction on the GPU.
    mask: Option<storage::Storage>,
    _reservation: Option<storage::Lease>,
}

impl Gpu {
    fn scatter_kernels(&self) -> Result<&[ComputePipeline; 10]> {
        self.cached_program(
            &self.0.scatter_spikes,
            [
                "reset",
                "compact",
                "sizes",
                "scatter",
                "scatter16",
                "event_words",
                "compact_mask",
                "compact_local",
                "project_rows",
                "compact_tiles",
            ],
            &[],
            include_str!("scatter.wgsl"),
        )
    }

    /// Upload sorted unique flat indices. No dense bitmap is materialized.
    pub fn upload_spike_indices(&self, shape: &[usize], indices: &[u32]) -> Result<GpuSpikeEvents> {
        let n = self.bytes(shape)? / 4;
        if shape.is_empty()
            || indices.last().is_some_and(|&v| u64::from(v) >= n)
            || indices.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid(
                "expected sorted unique spike indices in the supplied shape",
            ));
        }
        self.bytes(&[1 + indices.len().max(1)])?;
        let mut words = Vec::with_capacity(1 + indices.len().max(1));
        words.push(indices.len() as u32);
        words.extend_from_slice(indices);
        if indices.is_empty() {
            words.push(0);
        }
        Ok(GpuSpikeEvents {
            gpu: self.clone(),
            shape: shape.to_vec(),
            list: self.init(&words, Usage::STORAGE).into(),
            grid: EventGrid::Known(indices.len() as u32),
            _reservation: None,
            mask: None,
        })
    }
}
// At this density the additional mask costs at most half the index bytes.
// Keep tiny and dynamic lists index-only.
fn dense_list(count: usize, shape: &[usize]) -> bool {
    count >= 512 && count >= shape.iter().product::<usize>().div_ceil(16)
}

impl GpuPackedSpikes {
    /// Compact words entirely on device. Frame padding is excluded.
    pub fn events(&self) -> Result<GpuSpikeEvents> {
        // WGSL's runtime-sized index array requires at least one slot.
        let capacity = self
            .known_count
            .unwrap_or_else(|| self.shape.iter().product());
        let gpu = &self.gpu;
        let kernels = gpu.scatter_kernels()?;
        let grid = match self.known_count {
            Some(count) => EventGrid::Known(count as u32),
            None => EventGrid::Indirect(gpu.0.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spike scatter grid"),
                size: 12,
                usage: Usage::STORAGE | Usage::INDIRECT,
                mapped_at_creation: false,
            })),
        };
        let compact = || {
            let list = gpu.allocate(&[capacity.max(1) + 1])?;
            let words = (self.buffer.size() / 4) as usize;
            let mask = (self.frame == 0
                && self
                    .known_count
                    .is_some_and(|n| dense_list(n, self.shape())))
            .then(|| gpu.allocate(&[words]))
            .transpose()?;
            gpu.record(|enc| {
                let mut p = [0; PARAMS];
                p[0] = self.shape.iter().product::<usize>() as u32;
                p[1] = self.frame;
                p[2] = words as u32;
                // A known contiguous raster can write its count directly.
                // Cap the prefix work at eight earlier words per lane.
                let small = self.frame == 0 && self.known_count.is_some() && words <= 1024;
                let direct = small && (mask.is_some() || capacity <= 1024);
                if direct {
                    p[4] = capacity as u32;
                } else {
                    gpu.dispatch(enc, &kernels[0], &[0; PARAMS], &[&list.buffer], [1, 1])?;
                }
                if let Some(mask) = &mask {
                    let (kernel, lanes) = if small { (9, words * 16) } else { (6, words) };
                    return gpu.dispatch(
                        enc,
                        &kernels[kernel],
                        &p,
                        &[&list.buffer, &self.buffer, &mask.buffer],
                        grid_128(lanes),
                    );
                }
                if direct || capacity > 0 {
                    let (kernel, groups) = if direct {
                        (7, [1, 1])
                    } else {
                        (1, grid_128(words))
                    };
                    gpu.dispatch(
                        enc,
                        &kernels[kernel],
                        &p,
                        &[&list.buffer, &self.buffer],
                        groups,
                    )?;
                }
                if let EventGrid::Indirect(args) = &grid {
                    gpu.dispatch(enc, &kernels[2], &p, &[&list.buffer, args], [1, 1])?;
                }
                Ok(())
            })?;
            Ok([Some(list), mask])
        };
        // Cache bindings only. Always extract fresh IDs, even on a cache hit.
        let [list, mask] = if self.known_count.is_some() {
            gpu.0.projections.run_group(
                gpu,
                std::iter::once((&self.buffer, self.shape())),
                &[self.frame],
                compact,
            )?
        } else {
            compact()?
        };
        let mut list = list.unwrap().buffer;
        let reservation = list.take_event_lease();
        let mask = mask.map(|t| {
            let mut words = t.buffer;
            // Both outputs share the reservation held by the event handle.
            words.take_event_lease();
            words
        });
        Ok(GpuSpikeEvents {
            gpu: gpu.clone(),
            shape: self.shape.clone(),
            list,
            grid,
            _reservation: reservation,
            mask,
        })
    }
}
impl GpuSpikeEvents {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    /// Number of active sites available without synchronizing with the GPU.
    pub fn known_count(&self) -> Option<usize> {
        match self.grid {
            EventGrid::Known(n) => Some(n as usize),
            EventGrid::Indirect(_) => None,
        }
    }
    pub fn storage_bytes(&self) -> u64 {
        self.list.size()
            + self.mask.as_ref().map_or(0, |v| v.size())
            + match &self.grid {
                EventGrid::Known(_) => 0,
                EventGrid::Indirect(args) => args.size(),
            }
    }

    /// Repack flat indices on the GPU. No dense floating point raster is
    /// materialized. A replay reads the current device count and indices.
    pub fn pack(&self) -> Result<GpuPackedSpikes> {
        let gpu = &self.gpu;
        if let Some(mask) = &self.mask {
            return Ok(GpuPackedSpikes {
                gpu: gpu.clone(),
                shape: self.shape.clone(),
                buffer: mask.clone(),
                frame: 0,
                known_count: self.known_count(),
            });
        }
        let n = self.shape.iter().product::<usize>();
        let words = gpu.allocate(&[n.div_ceil(32)])?;
        let capacity = self.known_count().unwrap_or(n);
        let pipeline = &gpu.scatter_kernels()?[5];
        gpu.record(|enc| {
            enc.clear_buffer(&words.buffer);
            if capacity > 0 {
                let mut params = [0; PARAMS];
                params[0] = n as u32;
                gpu.dispatch(
                    enc,
                    pipeline,
                    &params,
                    &[&self.list, &words.buffer],
                    grid_128(capacity),
                )?;
            }
            Ok(())
        })?;
        Ok(GpuPackedSpikes {
            gpu: gpu.clone(),
            shape: self.shape.clone(),
            buffer: words.buffer,
            frame: 0,
            known_count: self.known_count(),
        })
    }

    // Avoid high-contention floating-point atomics. A bit mask costs one
    // word per 32 sites, and is built from the list, never its source raster.
    pub(crate) fn prefer_words(&self, fan_out: usize) -> bool {
        fan_out >= 32
            && self
                .known_count()
                .is_some_and(|count| dense_list(count, self.shape()))
    }

    // Each active site fans out over filters and valid taps. Accumulation
    // order depends on GPU scheduling, unlike the packed gather kernels.
    pub(crate) fn scatter(
        &self,
        params: &[u32; PARAMS],
        src: &GpuTensor,
        dst: &GpuTensor,
    ) -> Result<()> {
        self.gpu.check(src)?;
        self.scatter_buffer(params, &src.buffer, dst, 3)
    }

    fn scatter_buffer(
        &self,
        params: &[u32; PARAMS],
        src: &Buffer,
        dst: &GpuTensor,
        kernel: usize,
    ) -> Result<()> {
        let gpu = &self.gpu;
        gpu.check(dst)?;
        let pipeline = &gpu.scatter_kernels()?[kernel];
        let bindings = [&*self.list, &*dst.buffer, src];
        gpu.record(|enc| {
            // Keep a short scatter in the caller's compute pass. A transfer
            // clear ends the pass and prevents compute-only replay.
            if matches!(self.grid, EventGrid::Known(1..)) && dst.numel() <= 65536 {
                let n = dst.numel();
                gpu.dispatch(
                    enc,
                    &gpu.control_pipelines()?[3],
                    &[n as u32, 0, 0, 0],
                    &[&dst.buffer],
                    grid_128(n),
                )?;
            } else {
                enc.clear_buffer(&dst.buffer);
            }
            match &self.grid {
                EventGrid::Known(0) => (),
                EventGrid::Known(n) => {
                    // The coalesced Linear shader consumes sixteen indices per group.
                    let groups = if kernel == 3 && params[19] == 2 && *n >= 512 {
                        n.div_ceil(16)
                    } else {
                        *n
                    };
                    gpu.dispatch(
                        enc,
                        pipeline,
                        params,
                        &bindings,
                        [groups.min(65535), groups.div_ceil(65535)],
                    )?;
                }
                EventGrid::Indirect(args) => {
                    let op = gpu.prepare(pipeline, params, &bindings, [1, 1])?;
                    enc.indirect(&Arc::from([op]), args);
                }
            }
            Ok(())
        })
    }

    pub(super) fn project16(&self, w: &GpuTensor16, dy: Option<&GpuTensor16>) -> Result<GpuTensor> {
        w.check(&self.gpu, w.dtype())?;
        let &[out, width] = w.shape() else {
            return Err(invalid("expected compact spike weight matrix"));
        };
        let mut shape = self.shape.clone();
        if shape.last() != Some(&width) {
            return Err(invalid("spike event input width mismatch"));
        }
        *shape.last_mut().unwrap() = out;
        if let Some(seed) = dy {
            seed.check(&self.gpu, w.dtype())?;
            if seed.shape() != shape {
                return Err(invalid("spike event gradient shape mismatch"));
            }
        }
        let result = self
            .gpu
            .allocate(if dy.is_some() { w.shape() } else { &shape })?;
        let mut p = [0; PARAMS];
        p[0] = packed16::format(w.dtype())?;
        p[1] = width as u32;
        p[4] = out as u32;
        p[19] = if dy.is_some() { 3 } else { 2 };
        self.scatter_buffer(&p, &dy.unwrap_or(w).buffer, &result, 4)?;
        Ok(result)
    }
}

impl GpuSpikeLinear {
    fn event_shape(&self, x: &GpuSpikeEvents) -> Result<(Vec<usize>, [u32; PARAMS])> {
        let [width, out] = self.weight.matrix()?;
        let mut shape = x.shape.clone();
        if !Arc::ptr_eq(&self.weight.gpu.0, &x.gpu.0) || shape.last() != Some(&width) {
            return Err(invalid("wrong device or input width for spike events"));
        }
        *shape.last_mut().unwrap() = out;
        let mut p = [0; PARAMS];
        p[1] = width as u32;
        p[4] = out as u32;
        Ok((shape, p))
    }

    pub fn forward_events(&self, x: &GpuSpikeEvents) -> Result<GpuTensor> {
        let (shape, mut params) = self.event_shape(x)?;
        let gpu = &self.weight.gpu;
        params[19] = 2;
        gpu.0.projections.run_bindings(
            gpu,
            projection_inputs((&x.list, x.shape()), &self.weight, self.bias.as_ref(), None),
            &params,
            || {
                if x.prefer_words(params[4] as usize) {
                    return self.forward(&x.pack()?);
                }
                let y = gpu.allocate(&shape)?;
                let rows = y.numel() / params[4] as usize;
                // Unique flat indices give at most min(n, width) columns
                // per row. Only those columns need to fit in shared memory.
                if let Some(n) = x.known_count()
                    && (1..=1024).contains(&n)
                    && n.min(params[1] as usize) <= 512
                    && rows <= 128
                    && (32..=1024).contains(&params[4])
                {
                    let mut p = params;
                    p[0] = n as u32;
                    p[5] = rows as u32;
                    p[18] = u32::from(self.bias.is_some());
                    gpu.record(|enc| {
                        gpu.dispatch(
                            enc,
                            &gpu.scatter_kernels()?[8],
                            &p,
                            &[
                                &x.list,
                                &y.buffer,
                                &self.weight.buffer,
                                self.bias.as_ref().map_or(&gpu.0.dummy, |b| &b.buffer),
                            ],
                            [rows as u32, 1],
                        )
                    })?;
                    return Ok(y);
                }
                x.scatter(&params, &self.weight, &y)?;
                match &self.bias {
                    Some(b) => y.add(b),
                    None => Ok(y),
                }
            },
        )
    }

    fn event_derivatives(
        &self,
        x: &GpuSpikeEvents,
        dy: &GpuTensor,
        transposed: bool,
    ) -> Result<PackedLinearGrad> {
        let (shape, mut params) = self.event_shape(x)?;
        let gpu = &self.weight.gpu;
        gpu.check(dy)?;
        if dy.tokens.is_some() || dy.shape() != shape {
            return Err(invalid(
                "expected a floating spike output gradient of matching shape",
            ));
        }
        let [width, out] = self.weight.matrix()?;
        if x.prefer_words(out) {
            return self.derivatives(&x.pack()?, dy, transposed);
        }
        let grad = gpu.allocate(&if transposed {
            [width, out]
        } else {
            [out, width]
        })?;
        params[19] = if transposed { 4 } else { 3 };
        x.scatter(&params, dy, &grad)?;
        self.projection_gradients(x.shape(), dy, grad)
    }

    pub fn vjp_events(&self, x: &GpuSpikeEvents, dy: &GpuTensor) -> Result<PackedLinearGrad> {
        self.cached_gradients((&x.list, x.shape()), &[], dy, || {
            self.event_derivatives(x, dy, false)
        })
    }
    pub fn step_events(
        &mut self,
        x: &GpuSpikeEvents,
        dy: &GpuTensor,
        lr: f32,
    ) -> Result<GpuTensor> {
        self.update(lr, |layer| layer.event_derivatives(x, dy, true))
    }
}
