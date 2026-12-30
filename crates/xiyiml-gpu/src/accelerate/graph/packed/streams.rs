//! Retain one device RNG per stochastic layer. Repeated calls share the
//! stream, while each call has its own indices on the reverse tape.
use super::*;
use crate::accelerate::resume::{Records, integers, read_ints};

#[derive(Default, Debug)]
pub(super) struct Streams {
    host: Vec<pooling::HostStream>,
    pub(super) device: Vec<Buffer>,
}

impl Streams {
    pub(super) fn register(&mut self, stream: Buffer, host: pooling::HostStream) -> usize {
        if let Some(i) = self
            .host
            .iter()
            .position(|v| std::sync::Arc::ptr_eq(v, &host))
        {
            return i;
        }
        self.device.push(stream);
        self.host.push(host);
        self.host.len() - 1
    }
    pub(super) fn candidates(&self, gpu: &Gpu, enc: &mut CommandEncoder) -> Vec<Buffer> {
        self.device
            .iter()
            .map(|old| {
                let next = gpu.device_buffer16(2);
                enc.copy_buffer_to_buffer(old, 0, &next, 0, 8);
                next
            })
            .collect()
    }
    fn states(&self, gpu: &Gpu) -> Result<Vec<i64>> {
        if self.device.is_empty() {
            return Ok(Vec::new());
        }
        gpu.readback(
            8 * self.device.len() as u64,
            |enc, buf| {
                for (i, stream) in self.device.iter().enumerate() {
                    enc.copy_buffer_to_buffer(stream, 0, buf, 8 * i as u64, 8);
                }
            },
            |bytes| {
                Ok(bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(i64::from_le_bytes)
                    .collect())
            },
        )
    }
    pub(super) fn sync(&self, gpu: &Gpu) -> Result<()> {
        for (host, value) in self.host.iter().zip(self.states(gpu)?) {
            let mut rng = host.lock().unwrap_or_else(|e| e.into_inner());
            let mut state = rng.state_dict();
            state.state = value as u64;
            rng.load_state_dict(&state)?;
        }
        Ok(())
    }
}

impl Accelerated16 {
    pub(crate) fn save_streams16(&self, records: &mut Records) -> Result<()> {
        for (i, state) in self.streams.states(&self.gpu)?.into_iter().enumerate() {
            records.insert(format!("packed/stream/{i}"), integers(vec![state])?);
        }
        Ok(())
    }
    pub(crate) fn load_streams16(&self, records: &mut Records) -> Result<Vec<Buffer>> {
        (0..self.streams.device.len())
            .map(|i| {
                let [state] = read_ints(records, &format!("packed/stream/{i}"))?;
                Ok(self.gpu.init(
                    &[state as u32, (state as u64 >> 32) as u32],
                    Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
                ))
            })
            .collect()
    }
    pub(crate) fn commit_streams16(&mut self, streams: Vec<Buffer>) {
        self.streams.device = streams;
    }
}
