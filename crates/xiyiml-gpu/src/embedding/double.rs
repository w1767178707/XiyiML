//! Double-precision tables share the index lists, bag boundaries and dense
//! gradient kernels with F32. Indices remain exact across the full u32 range.
use super::*;

pub(super) fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 6]> {
    gpu.cached_program(
        &gpu.0.embedding64,
        ENTRIES,
        &[],
        concat!(
            include_str!("../hh_real64.wgsl"),
            "\n",
            include_str!("../cable/math64.wgsl"),
            "\n",
            "fn embedding_inf()->Real{return inf64();}\n",
            "fn embedding_pow(x:Real,q:Real)->Real{return pow64(x,q);}\n",
            include_str!("../embedding.wgsl")
        ),
    )
}

impl Gpu {
    /// Upload integer IDs once for [GpuEmbedding64]. EmbeddingBag requires
    /// I64 source IDs. Ordinary embeddings accept exact integral floats too.
    pub fn tokens_f64(&self, input: &Tensor) -> Result<GpuCableTensor64> {
        if input.requires_grad() {
            return Err(invalid("embedding indices cannot require gradients"));
        }
        let shape = input.shape();
        self.check_cable_shape(&shape)?;
        let values = input.data();
        let mut max = 0;
        for &id in &values {
            if !(0.0..=u32::MAX as f64).contains(&id) || id.fract() != 0.0 {
                return Err(invalid("expected exact unsigned 32-bit token IDs"));
            }
            max = max.max(id as usize);
        }
        let mut tensor = self.upload_cable_f64(&Tensor::new(values, shape)?)?;
        tensor.tokens = Some(TokenInfo {
            max,
            integer: input.dtype() == DType::I64,
        });
        Ok(tensor)
    }
}

impl GpuEmbedding64 {
    pub(crate) fn checkpoint_config(&self) -> String {
        format!(
            "embedding/{}/{}/{}/{:?}/{}",
            self.mode, self.pad, self.scale, self.limit, self.include_last_offset
        )
    }

    pub(crate) fn mutable_state(&self) -> Option<&Buffer> {
        self.limit.map(|_| self.weight.buffer())
    }

    // The renorm update is outside autograd. For max bags the derivative
    // follows the first winning row of the primal, not the tangent maximum.
    pub(crate) fn tangent(
        &self,
        ids: &GpuCableTensor64,
        dw: &GpuCableTensor64,
    ) -> Result<GpuCableTensor64> {
        let (shape, mut params) = self.config(ids, None, None)?;
        let gpu = self.weight.gpu();
        let table = if self.mode == 3 {
            params[7] = 2;
            &self.weight
        } else {
            dw
        };
        let output = GpuCableTensor64::allocate(gpu, &shape)?;
        let ops = kernels(gpu)?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &ops[0],
                &params,
                &[
                    ids.buffer(),
                    table.buffer(),
                    output.buffer(),
                    &gpu.0.dummy,
                    dw.buffer(),
                ],
                grid_128(output.numel()),
            )
        })?;
        Ok(output)
    }
}
