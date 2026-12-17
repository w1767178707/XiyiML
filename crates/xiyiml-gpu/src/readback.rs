use super::*;

pub(super) fn tensor(bytes: &[u8], shape: &[usize]) -> Result<Tensor> {
    let values = bytemuck::try_cast_slice::<u8, f32>(bytes).map_err(backend)?;
    Tensor::from_f32_values(values.to_vec(), shape.to_vec())
}

impl Gpu {
    /// Download several F32 tensors in order, sharing one synchronization per buffer-sized group.
    pub fn download(&self, tensors: &[&GpuTensor]) -> Result<Vec<Tensor>> {
        for t in tensors {
            self.check(t)?;
        }
        let mut values = Vec::with_capacity(tensors.len());
        let mut remaining = tensors;
        while !remaining.is_empty() {
            let mut size = 0;
            let mut count = 0;
            for t in remaining {
                if t.buffer.size() > self.0.limit - size {
                    break;
                }
                size += t.buffer.size();
                count += 1;
            }
            let (group, rest) = remaining.split_at(count);
            self.readback(
                size,
                |enc, staging| {
                    let mut pos = 0;
                    for t in group {
                        let n = t.buffer.size();
                        enc.copy_buffer_to_buffer(&t.buffer, 0, staging, pos, n);
                        pos += n;
                    }
                },
                |mut bytes| {
                    for t in group {
                        let (slice, tail) = bytes.split_at(t.buffer.size() as usize);
                        values.push(tensor(slice, t.shape())?);
                        bytes = tail;
                    }
                    Ok(())
                },
            )?;
            remaining = rest;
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
            |e, b| e.copy_buffer_to_buffer(&x.buffer, 0, b, 0, n),
            |bytes| tensor(bytes, x.shape()),
        )
    }

    pub(super) fn indices(
        &self,
        run: impl FnOnce() -> Result<GpuTensor>,
        axis: Option<usize>,
        min: bool,
    ) -> Result<Vec<usize>> {
        let (enc, out) = self.capture(|| {
            let x = run()?;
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
            let groups = (count as u32).div_ceil(128);
            self.record(|e| {
                self.dispatch(
                    e,
                    &self.0.argmax,
                    &[width as u32, stride as u32, count as u32, min as u32],
                    &[&x.buffer, &out.buffer],
                    [groups.min(65535), groups.div_ceil(65535)],
                )
            })?;
            Ok(out)
        })?;
        let n = out.buffer.size();
        self.finish_readback(
            enc,
            n,
            |e, b| e.copy_buffer_to_buffer(&out.buffer, 0, b, 0, n),
            |bytes| {
                Ok(bytemuck::try_cast_slice::<u8, u32>(bytes)
                    .map_err(backend)?
                    .iter()
                    .map(|&x| x as usize)
                    .collect())
            },
        )
    }

    pub(super) fn finish_readback<T>(
        &self,
        mut encoder: CommandEncoder,
        size: u64,
        copy: impl FnOnce(&mut CommandEncoder, &Buffer),
        decode: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        let cache = &self.0.staging;
        let cached = cache.lock().unwrap_or_else(|e| e.into_inner()).take();
        let staging = cached.filter(|b| b.size() >= size).unwrap_or_else(|| {
            self.0.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: Usage::MAP_READ | Usage::COPY_DST,
                mapped_at_creation: false,
            })
        });
        copy(&mut encoder, &staging);
        self.submit(encoder);
        self.0.counters.download.fetch_add(size, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(1);
        staging.map_async(wgpu::MapMode::Read, ..size, move |result| {
            let _ = tx.send(result);
        });
        self.synchronize()?;
        rx.recv().map_err(backend)?.map_err(backend)?;
        let value = decode(&staging.get_mapped_range(..size).map_err(backend)?);
        staging.unmap();
        if staging.size() <= 8 << 20 {
            *cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(staging);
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
