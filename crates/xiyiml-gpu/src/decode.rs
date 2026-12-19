use super::*;
use xiyiml::nn::AttentionOptions;

const PARTITIONS: usize = 256;
const KEYS_PER_PARTITION: usize = 256;

/// Bounded inference cache for projected [batch, heads, tokens, features]
/// tensors. Query heads may be any positive multiple of the KV head count.
/// Each layer and independent sequence batch needs its own cache.
#[derive(Debug)]
pub struct GpuKvCache {
    key: GpuTensor,
    value: GpuTensor,
    scratch: Option<GpuTensor>,
    len: usize,
}

impl GpuKvCache {
    /// Preallocate GPU storage. Key and value feature widths can differ.
    pub fn new(
        gpu: &Gpu,
        batch: usize,
        kv_heads: usize,
        capacity: usize,
        key_width: usize,
        value_width: usize,
    ) -> Result<Self> {
        let key = [batch, kv_heads, capacity, key_width];
        let value = [batch, kv_heads, capacity, value_width];
        gpu.bytes(&key)?;
        gpu.bytes(&value)?;
        let scratch = (capacity > KEYS_PER_PARTITION && value_width <= 128)
            .then(|| gpu.allocate(&[PARTITIONS, value_width + 2]))
            .transpose()?;
        Ok(Self {
            key: gpu.allocate(&key)?,
            value: gpu.allocate(&value)?,
            scratch,
            len: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.key.shape[2]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reuse the allocation for a new batch. No device memory is erased.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Keep only a prefix, for example after rejecting speculative tokens.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(invalid("cannot extend a KV cache by truncating it"));
        }
        self.len = len;
        Ok(())
    }

    /// Populate a prefix without computing any attention outputs.
    pub fn append(&mut self, key: &GpuTensor, value: &GpuTensor) -> Result<()> {
        self.run(None, key, value, None).map(|_| ())
    }

    /// Append the new K/V rows and attend through each query's own position.
    /// The result has shape [batch, query_heads, tokens, value_width].
    pub fn decode(
        &mut self,
        query: &GpuTensor,
        key: &GpuTensor,
        value: &GpuTensor,
    ) -> Result<GpuTensor> {
        self.decode_scaled(query, key, value, None)
    }

    /// As [Self::decode], with a scale in place of 1 / sqrt(key_width).
    pub fn decode_scaled(
        &mut self,
        query: &GpuTensor,
        key: &GpuTensor,
        value: &GpuTensor,
        scale: Option<f64>,
    ) -> Result<GpuTensor> {
        self.run(Some(query), key, value, scale)?
            .ok_or_else(|| invalid("missing attention output"))
    }

    fn run(
        &mut self,
        query: Option<&GpuTensor>,
        key: &GpuTensor,
        value: &GpuTensor,
        scale: Option<f64>,
    ) -> Result<Option<GpuTensor>> {
        let gpu = &self.key.gpu;
        gpu.check(key)?;
        gpu.check(value)?;
        let batch = self.key.shape[0];
        let heads = self.key.shape[1];
        let depth = self.key.shape[3];
        let width = self.value.shape[3];
        let Some(&tokens) = key.shape().get(2) else {
            return Err(invalid("expected rank-4 KV tensors"));
        };
        if key.shape() != [batch, heads, tokens, depth]
            || value.shape() != [batch, heads, tokens, width]
        {
            return Err(Error::InvalidShape(
                "KV chunk shape differs from cache".into(),
            ));
        }
        if tokens > self.capacity() - self.len {
            return Err(invalid("KV cache capacity exceeded"));
        }
        let mut query_heads = heads;
        if let Some(q) = query {
            gpu.check(q)?;
            query_heads = q.shape().get(1).copied().unwrap_or(0);
            if q.shape() != [batch, query_heads, tokens, depth]
                || !query_heads.is_multiple_of(heads)
            {
                return Err(Error::InvalidShape(
                    "query shape or grouped KV head count mismatch".into(),
                ));
            }
            gpu.bytes(&[batch, query_heads, tokens, width])?;
        }
        let factor = scale.unwrap_or_else(|| 1. / (depth as f64).sqrt()) as f32;
        if !factor.is_finite() {
            return Err(invalid("attention scale must be finite in F32"));
        }
        let rows = batch * query_heads * tokens;
        let short = tokens <= 4 && width <= 128 && rows <= 65535;
        let splits = (self.len + 1)
            .div_ceil(KEYS_PER_PARTITION)
            .min((PARTITIONS / rows).max(1));
        let params = [
            tokens as u32,
            depth as u32,
            width as u32,
            self.capacity() as u32,
            self.len as u32,
            (query_heads / heads) as u32,
            splits as u32,
            factor.to_bits(),
            (batch * heads) as u32,
        ];
        // Independent capture keeps the length change paired with submission.
        // Any failure (including a nested capture) discards the append too.
        let (encoder, output) = gpu.capture(|| {
            let blocks = (batch * heads * tokens * depth.max(width)).div_ceil(128) as u32;
            gpu.record(|enc| {
                gpu.dispatch(
                    enc,
                    &gpu.0.kv[0],
                    &params,
                    &[
                        &key.buffer,
                        &value.buffer,
                        &self.key.buffer,
                        &self.value.buffer,
                    ],
                    [blocks.min(65535), blocks.div_ceil(65535)],
                )
            })?;
            let Some(q) = query else { return Ok(None) };
            if !short {
                // The ordinary causal SDPA kernel uses capacity for the head
                // stride. The shifted diagonal restricts reads to the prefix.
                return gpu
                    .scaled_dot_product_attention_with_options(
                        q,
                        &self.key,
                        &self.value,
                        AttentionOptions {
                            causal: true,
                            causal_offset: self.len as isize,
                            scale,
                            enable_gqa: query_heads != heads,
                        },
                    )
                    .map(Some);
            }
            let result = gpu.allocate(&[batch, query_heads, tokens, width])?;
            let dst = if splits == 1 {
                &result
            } else {
                self.scratch
                    .as_ref()
                    .ok_or_else(|| invalid("missing KV decode workspace"))?
            };
            gpu.record(|enc| {
                gpu.dispatch(
                    enc,
                    &gpu.0.kv[1],
                    &params,
                    &[&q.buffer, &self.key.buffer, &self.value.buffer, &dst.buffer],
                    [rows as u32, splits as u32],
                )?;
                if splits > 1 {
                    gpu.dispatch(
                        enc,
                        &gpu.0.kv[2],
                        &params,
                        &[&dst.buffer, &result.buffer],
                        [rows as u32, 1],
                    )?;
                }
                Ok(())
            })?;
            Ok(Some(result))
        })?;
        gpu.submit(encoder);
        self.len += tokens;
        Ok(output)
    }
}
