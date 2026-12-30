//! Opt-in measurements for one real execution of a bound graph.
use super::*;

/// Device-wide allocator snapshot. Includes cached and other live tensors
/// on this GPU context. It does not measure driver or process-wide memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMemory {
    pub allocated_bytes: u64,
    pub reserved_bytes: u64,
}

impl Gpu {
    /// Return None when the backend cannot expose the allocation report.
    pub fn memory_snapshot(&self) -> Option<GpuMemory> {
        self.0
            .device
            .generate_allocator_report()
            .map(|report| GpuMemory {
                allocated_bytes: report.total_allocated_bytes,
                reserved_bytes: report.total_reserved_bytes,
            })
    }
}

/// One interval in execution order. Slots use the same numbering as GpuMonitor.
/// Times include pass boundaries. An unavailable or reversed timer gives None.
#[derive(Debug, Clone, Copy)]
pub struct GpuLayerSample {
    pub slot: usize,
    pub layer: Option<usize>,
    pub backward: bool,
    pub elapsed_ns: Option<f64>,
    pub before: Option<GpuMemory>,
    pub after: Option<GpuMemory>,
}

impl Accelerated<'_> {
    /// Run a forward or VJP exactly once, retaining outputs and gradients.
    /// Synchronizes for timestamp readback but never downloads tensor data.
    /// On devices without timestamp support only memory snapshots are recorded.
    pub fn profile_layers(
        &self,
        inputs: &[&GpuTensor],
        seeds: Option<&[&GpuTensor]>,
    ) -> Result<(GraphGradients, Vec<GpuLayerSample>)> {
        let gpu = &self.gpu;
        for x in inputs {
            gpu.check(x)?;
        }
        self.with_routing(|route, layers, params| {
            let device = &gpu.0.device;
            let count = route.steps.len() * (1 + usize::from(seeds.is_some())) + 1;
            let queries = (device.features().contains(
                wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS | wgpu::Features::TIMESTAMP_QUERY,
            ) && count <= wgpu::QUERY_SET_MAX_QUERIES as usize)
                .then(|| {
                    device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("XiyiML layer timings"),
                        ty: wgpu::QueryType::Timestamp,
                        count: count as u32,
                    })
                });
            let mut marks = Vec::with_capacity(count);
            let mut mark = |slot, backward| {
                if let Some(q) = &queries {
                    gpu.record(|enc| {
                        enc.profiling_encoder()?
                            .write_timestamp(q, marks.len() as u32);
                        Ok(())
                    })?;
                }
                marks.push((slot, backward, gpu.memory_snapshot()));
                Ok(())
            };
            let (mut encoder, grads) = gpu.capture(|| {
                let mut ops = layers.to_vec();
                if seeds.is_some() {
                    training::first_trainable(&ops, params)?;
                    training::capture_layers(&mut ops);
                }
                let tape =
                    route.evaluate_traced(&ops, inputs, |op, x| op.run(x), |i| mark(i, false))?;
                let result = if let Some(seeds) = seeds {
                    let seeds: Vec<_> = seeds.iter().copied().cloned().collect();
                    route.backward_observed(
                        &mut ops,
                        params,
                        &tape,
                        &seeds,
                        None,
                        (true, |i, _: &GpuTensor| mark(i, true)),
                    )?
                } else {
                    GraphGradients {
                        outputs: route.outputs.iter().map(|&i| tape[i].clone()).collect(),
                        ..Default::default()
                    }
                };
                mark(0, false)?;
                Ok(result)
            })?;
            let ticks = if let Some(q) = queries {
                let size = marks.len() as u64 * 8;
                let dst = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("XiyiML timestamps"),
                    size,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                encoder
                    .profiling_encoder()?
                    .resolve_query_set(&q, 0..marks.len() as u32, &dst, 0);
                gpu.finish_readback(
                    encoder,
                    size,
                    |enc, out| enc.copy_buffer_to_buffer(&dst, 0, out, 0, size),
                    |bytes| {
                        Ok(bytes
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|t| u64::from_le_bytes(*t))
                            .collect::<Vec<_>>())
                    },
                )?
            } else {
                gpu.submit(encoder);
                gpu.synchronize()?;
                vec![]
            };
            let period = gpu.0.queue.get_timestamp_period() as f64;
            let samples = marks
                .windows(2)
                .enumerate()
                .filter_map(|(index, pair)| {
                    let (slot, backward, before) = pair[0];
                    let layer = match route.steps[slot - 1].op {
                        Op::Input(_) | Op::Alias => return None,
                        Op::Layer(i) => Some(i),
                        _ => None,
                    };
                    let elapsed_ns = ticks
                        .get(index + 1)
                        .and_then(|t| t.checked_sub(ticks[index]))
                        .map(|d| d as f64 * period);
                    Some(GpuLayerSample {
                        slot,
                        layer,
                        backward,
                        before,
                        after: pair[1].2,
                        elapsed_ns,
                    })
                })
                .collect();
            Ok((grads, samples))
        })
    }
}
