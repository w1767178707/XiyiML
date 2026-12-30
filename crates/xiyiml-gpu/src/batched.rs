use super::*;

impl Gpu {
    /// Keep the right operand on the device. Call `write_input` on the binding
    /// for each subsequent F32 left operand of the same shape.
    pub fn bind_matmul_host(&self, left: &Tensor, right: &GpuTensor) -> Result<BoundInference<'_>> {
        self.check(right)?;
        if left.dtype() != xiyiml::DType::F32 {
            return Err(invalid("host matmul binding requires F32 input"));
        }
        let input = self.allocate(&left.shape())?;
        let (program, output) = self.trace(|| input.matmul(right))?;
        let mut binding = BoundInference::from_program(self, input, true, program, output);
        binding.write_input(left)?;
        Ok(binding)
    }
}

impl GpuTensor {
    /// Bind two resident tensors without submitting a command. Replays reuse
    /// the output buffer. Use `snapshot` if a result must outlive the next replay.
    pub fn bind_matmul(&self, right: &Self) -> Result<BoundInference<'_>> {
        let (program, output) = self.gpu.trace(|| self.matmul(right))?;
        Ok(BoundInference::from_program(
            &self.gpu,
            self.clone(),
            false,
            program,
            output,
        ))
    }

    /// Strict `[B, M, K] × [B, K, N]` product. Use matmul for batch broadcasting.
    pub fn bmm(&self, rhs: &Self) -> Result<Self> {
        if self.shape.len() != 3 || rhs.shape.len() != 3 || self.shape[0] != rhs.shape[0] {
            return Err(Error::InvalidShape(
                "bmm requires rank-three tensors with equal batch sizes".into(),
            ));
        }
        self.matmul(rhs)
    }

    pub(super) fn matrix_inputs(&self, rhs: &Self) -> Result<(Self, Self)> {
        let promote = |x: &Self, left: bool| match x.shape() {
            [] => Err(Error::InvalidShape("matmul needs rank >= 1".into())),
            &[k] => x.reshape(&if left { [1, k] } else { [k, 1] }),
            _ => Ok(x.clone()),
        };
        Ok((promote(self, true)?, promote(rhs, false)?))
    }

    /// Multiply by the last two axes of rhs transposed without copying rhs.
    pub fn matmul_transposed(&self, rhs: &Self) -> Result<Self> {
        self.gpu.check(rhs)?;
        if self.shape.len() < 2 || rhs.shape.len() < 2 {
            return Err(Error::InvalidShape(
                "expected two matrices or batches of matrices".into(),
            ));
        }
        self.gpu.0.products.run(&self.gpu, &[self, rhs], &[1], || {
            self.matrix_product(rhs, false, true)
        })
    }

    pub(super) fn reduced_scores(
        &self,
        rhs: &Self,
        mean: bool,
        keep: bool,
    ) -> Result<Option<Self>> {
        let ([batch, m, k], [b, n, l]) = (self.shape(), rhs.shape()) else {
            return Ok(None);
        };
        if batch != b || k != l || *m > 16 || *batch == 1 {
            return Ok(None);
        }
        let gpu = &self.gpu;
        gpu.check(rhs)?;
        let dst = gpu.allocate(&[*batch, *n])?;
        let groups = (batch * n.div_ceil(16)) as u32;
        let mut p = [0u32; 32];
        p[..8].copy_from_slice(&[
            *m as u32,
            *n as u32,
            *k as u32,
            1,
            0,
            1,
            groups,
            mean as u32,
        ]);
        p[8] = *batch as u32;
        p[16] = (m * k) as u32;
        p[24] = (n * k) as u32;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.reduced_product,
                &p,
                &[&self.buffer, &rhs.buffer, &dst.buffer],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })?;
        Ok(Some(if keep {
            dst.reshape(&[*batch, 1, *n])?
        } else {
            dst
        }))
    }

    // The transpose flags let the two backward products read the original layouts.
    pub(super) fn matrix_product(&self, rhs: &Self, ta: bool, tb: bool) -> Result<Self> {
        let g = &self.gpu;
        let (a, ma) = self.shape.split_at(self.shape.len() - 2);
        let (b, mb) = rhs.shape.split_at(rhs.shape.len() - 2);
        let (m, k) = (ma[ta as usize], ma[!ta as usize]);
        let (l, n) = (mb[tb as usize], mb[!tb as usize]);
        if k != l {
            return Err(Error::InvalidShape(
                "matmul inner dimension mismatch".into(),
            ));
        }
        if b.len() <= a.len() && b.iter().all(|&d| d == 1) && (!ta || a.is_empty()) {
            let rows = if ta { m } else { self.numel() / k };
            let mut shape = a.to_vec();
            shape.extend([m, n]);
            let result = g.allocate(&shape)?;
            let left = self.reshape(&[if ta { k } else { rows }, if ta { m } else { k }])?;
            let op = if ta {
                Product::WeightStep(0.)
            } else if tb {
                Product::Linear(None, false)
            } else {
                Product::Plain
            };
            let right = rhs.reshape(mb)?;
            let kernel = g.product(&left, &right, &result.reshape(&[rows, n])?, op)?;
            g.record(|e| {
                kernel.encode(e);
                Ok(())
            })?;
            return Ok(result);
        }
        if let Some(rounding) = g.rounded_operands() {
            return self
                .round_precision(rounding)?
                .batched_product(&rhs.round_precision(rounding)?, ta, tb, [m, n, k])?
                .round_precision(rounding);
        }
        self.batched_product(rhs, ta, tb, [m, n, k])
    }

    fn batched_product(
        &self,
        rhs: &Self,
        ta: bool,
        tb: bool,
        [m, n, k]: [usize; 3],
    ) -> Result<Self> {
        let g = &self.gpu;
        let a = &self.shape[..self.shape.len() - 2];
        let b = &rhs.shape[..rhs.shape.len() - 2];
        let rank = a.len().max(b.len());
        if rank > 8 {
            return Err(Error::InvalidShape(
                "matmul supports at most eight batch axes".into(),
            ));
        }
        let mut shape = vec![1; rank];
        let mut p = [0u32; 32];
        let mut strides = [(m * k) as u32, (k * n) as u32];
        for j in 0..rank {
            let dims = [a, b].map(|s| s.iter().rev().nth(j).copied().unwrap_or(1));
            let [x, y] = dims;
            if x != y && x != 1 && y != 1 {
                return Err(Error::InvalidShape(
                    "matmul batch dimensions do not broadcast".into(),
                ));
            }
            shape[rank - j - 1] = x.max(y);
            p[8 + j] = x.max(y) as u32;
            for (axis, d) in dims.into_iter().enumerate() {
                if d > 1 {
                    p[16 + axis * 8 + j] = strides[axis];
                    strides[axis] *= d as u32;
                }
            }
        }
        shape.extend([m, n]);
        let out = g.allocate(&shape)?;
        let batches = out.numel() / (m * n);
        let [ba, bb] = [a, b].map(|dims| dims.iter().product::<usize>());
        let height = m.div_ceil(64);
        let width = n.div_ceil(64);
        // Whole-matrix reuse and outer products of two independent batch axes
        // need no stride table. In the latter case pack the inner count and side.
        let layout = if [ba, bb].iter().all(|&count| count == 1 || count == batches) {
            Some(u32::from(ba == 1) | (u32::from(bb == 1) << 1))
        } else if rank == 2 && ba.checked_mul(bb) == Some(batches) {
            Some((p[8] << 1) | u32::from(p[16] != 0))
        } else {
            None
        };
        if m.min(n) >= 64
            && k >= 32
            && !(ta && tb)
            && let Some(broadcast) = layout
            && height * batches <= 65535
            && width <= 65535
            && let Some(pipelines) = g.vector_gemm(m as u32, n as u32, k as u32, ta)
        {
            let mode = if ta { 3 } else { usize::from(tb) };
            let (pipeline, width) = if mode == 0
                && let Some(wide) = g.wide_product(m as u32, n as u32, k as u32, batches)
            {
                (wide, width / 2)
            } else {
                (&pipelines[mode], width)
            };
            g.record(|enc| {
                g.dispatch(
                    enc,
                    pipeline,
                    &[
                        m as u32,
                        n as u32,
                        k as u32,
                        0,
                        0,
                        0,
                        height as u32,
                        broadcast,
                    ],
                    &[&self.buffer, &rhs.buffer, &g.0.dummy, &out.buffer],
                    [width as u32, (height * batches) as u32],
                )
            })?;
            return Ok(out);
        }
        let tiles = batches * m.div_ceil(16) * n.div_ceil(16);
        let groups = tiles as u32;
        p[..7].copy_from_slice(&[
            m as u32,
            n as u32,
            k as u32,
            rank as u32,
            ta as u32,
            tb as u32,
            groups,
        ]);
        g.record(|enc| {
            g.dispatch(
                enc,
                &g.0.batched,
                &p,
                &[&self.buffer, &rhs.buffer, &out.buffer],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })?;
        Ok(out)
    }

    pub(super) fn product_vjp(&self, rhs: &Self, dy: &Self, left: bool) -> Result<Self> {
        let (a, b) = self.matrix_inputs(rhs)?;
        let mut shape = dy.shape.clone();
        if rhs.shape.len() == 1 {
            shape.push(1);
        }
        if self.shape.len() == 1 {
            shape.insert(shape.len() - 1, 1);
        }
        let dy = dy.reshape(&shape)?;
        let grad = if left {
            dy.matrix_product(&b, false, true)?
        } else {
            a.matrix_product(&dy, true, false)?
        };
        if left && self.shape.len() == 1 || !left && rhs.shape.len() == 1 {
            let mut shape = grad.shape.clone();
            shape.remove(shape.len() - if left { 2 } else { 1 });
            grad.reshape(&shape)
        } else {
            Ok(grad)
        }
    }
}
