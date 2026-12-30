use super::*;
use xiyiml::nn::AttentionOptions;

#[derive(Debug)]
pub struct AttentionGrad<T = GpuTensor> {
    pub grad_query: T,
    pub grad_key: T,
    pub grad_value: T,
}

fn layout(shapes: [&[usize]; 3], grouped: bool) -> Result<(Vec<usize>, Vec<u32>)> {
    let rank = shapes.iter().map(|s| s.len()).max().unwrap();
    let mut batch = vec![1; rank - 2];
    let mut group = 1;
    if grouped {
        if shapes.iter().any(|s| s.len() < 3) {
            return Err(Error::InvalidShape("GQA requires explicit heads".into()));
        }
        let [q, k, v] = shapes.map(|s| s[s.len() - 3]);
        if k != v || !q.is_multiple_of(k) {
            return Err(Error::InvalidShape("invalid GQA head counts".into()));
        }
        group = q / k;
    }
    for (index, shape) in shapes.iter().enumerate() {
        for (i, &size) in shape[..shape.len() - 2].iter().rev().enumerate() {
            let dim = &mut batch[rank - 3 - i];
            let size = if i == 0 && index != 0 {
                size * group
            } else {
                size
            };
            if size != 1 && *dim != 1 && size != *dim {
                return Err(Error::InvalidShape(
                    "attention batch axes cannot broadcast".into(),
                ));
            }
            *dim = (*dim).max(size);
        }
    }
    let [q, k, v] = shapes;
    let [m, d] = [q[q.len() - 2], q[q.len() - 1]];
    let [n, width] = [k[k.len() - 2], v[v.len() - 1]];
    if d != k[k.len() - 1] || n != v[v.len() - 2] {
        return Err(Error::InvalidShape(
            "attention Q/K widths or K/V lengths differ".into(),
        ));
    }
    let blocks = width.div_ceil(64);
    let groups = batch
        .iter()
        .try_fold(blocks, |a, &b| a.checked_mul(b))
        .filter(|&count| count <= 65535 && m.div_ceil(16) <= 65535)
        .ok_or_else(|| Error::InvalidShape("attention dispatch exceeds device grid".into()))?;
    let mut offsets = Vec::new();
    let direct = shapes.iter().enumerate().all(|(i, s)| {
        let prefix = &s[..s.len() - 2];
        if i == 0 || group == 1 {
            prefix == batch
        } else {
            prefix.len() == batch.len() && prefix[..prefix.len() - 1] == batch[..batch.len() - 1]
        }
    });
    if !direct {
        offsets.reserve_exact(groups / blocks * 3);
        for head in 0..groups / blocks {
            for (index, s) in shapes.iter().enumerate() {
                let mut coord = head;
                let mut offset = 0;
                let mut stride = s[s.len() - 2] * s[s.len() - 1];
                for (i, &len) in s[..s.len() - 2].iter().rev().enumerate() {
                    let size = batch[rank - 3 - i];
                    let divisor = if index != 0 && i == 0 { group } else { 1 };
                    if len != 1 {
                        offset += stride * ((coord % size) / divisor);
                    }
                    coord /= size;
                    stride *= len;
                }
                offsets.push(offset as u32);
            }
        }
    }
    batch.extend([m, width]);
    Ok((batch, offsets))
}

pub(super) struct Heads {
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    count: usize,
    stride: u32,
}

impl GpuTensor {
    pub(super) fn append_attention_token(&self, bias: Option<&Self>, zero: bool) -> Result<Self> {
        let shape = self.shape();
        let axis = shape.len() - 2;
        let mut token = shape.to_vec();
        token[axis] = 1;
        let mut x = self.clone();
        if let Some(bias) = bias {
            let item = bias.reshape(&[shape[axis - 1], 1, shape[axis + 1]])?;
            x = x.concat(&item.broadcast_to(&token)?, axis)?;
        }
        if zero {
            x = x.concat(&self.gpu.allocate(&token)?, axis)?;
        }
        Ok(x)
    }

    pub(super) fn attention_token_bias_grad(&self, grad: &Self) -> Result<Self> {
        let shape = self.shape();
        let axis = shape.len() - 2;
        let slice = grad.narrow(axis, shape[axis], 1)?;
        slice
            .fold_to(&[shape[axis - 1], 1, shape[axis + 1]])?
            .reshape(&[1, 1, shape[axis - 1] * shape[axis + 1]])
    }

    pub(super) fn attention_token_input_grad(&self, grad: &Self) -> Result<Self> {
        let axis = self.shape().len() - 2;
        grad.narrow(axis, 0, self.shape()[axis])
    }

    // Called only after attention_layout has validated Q/K/V. A singleton
    // group axis on K and V broadcasts without physically repeating heads.
    pub(super) fn head_groups(&self, kv: &Self, grouped: bool) -> usize {
        if grouped {
            self.shape()[self.shape().len() - 3] / kv.shape()[kv.shape().len() - 3]
        } else {
            1
        }
    }

    pub(super) fn group_heads(&self, groups: usize, kv: bool) -> Result<Self> {
        if groups == 1 {
            Ok(self.clone())
        } else if kv {
            self.unsqueeze(-3)
        } else {
            self.unflatten(-3, &[-1, groups as isize])
        }
    }

    pub(super) fn ungroup_heads(&self, groups: usize) -> Result<Self> {
        if groups == 1 {
            Ok(self.clone())
        } else {
            self.flatten_range(-4, -3)
        }
    }
}

impl Heads {
    pub(super) fn new(q: &GpuTensor, k: &GpuTensor, v: &GpuTensor, count: usize) -> Result<Self> {
        let batch = |x: &GpuTensor| match x.shape() {
            [_, _] => Some(None),
            [b, _, _] => Some(Some(*b)),
            _ => None,
        };
        let stride = if count > 0 && batch(q) == batch(k) && batch(k) == batch(v) {
            count as u32
        } else {
            1
        };
        let view = |x: &GpuTensor| Self::view(x, count, stride);
        Ok(Self {
            q: view(q)?,
            k: view(k)?,
            v: view(v)?,
            count,
            stride,
        })
    }

    // Logical [B,H,T,D] shapes with physical [B,T,H,D] storage for strided kernels.
    fn view(x: &GpuTensor, count: usize, stride: u32) -> Result<GpuTensor> {
        if count == 0 {
            return Ok(x.clone());
        }
        if stride == 1 {
            return x.split_heads(count);
        }
        let mut shape = x.shape.clone();
        let n = shape.len();
        if !(2..=3).contains(&n) || !shape[n - 1].is_multiple_of(count) {
            return Err(invalid("invalid packed attention shape"));
        }
        shape[n - 1] /= count;
        shape.insert(n - 2, count);
        x.reshape(&shape)
    }
    fn restore(&self, x: GpuTensor) -> Result<GpuTensor> {
        if self.count == 0 {
            return Ok(x);
        }
        if self.stride == 1 {
            return x.merge_heads();
        }
        let mut shape = x.shape.clone();
        shape.remove(shape.len() - 3);
        *shape.last_mut().unwrap() *= self.count;
        x.reshape(&shape)
    }
    pub(super) fn forward(
        &self,
        options: AttentionOptions,
        mask: Option<&GpuTensor>,
    ) -> Result<GpuTensor> {
        self.restore(self.q.gpu.attention_strided(
            [&self.q, &self.k, &self.v],
            mask,
            options,
            self.stride,
        )?)
    }
    pub(super) fn backward(
        &self,
        dy: &GpuTensor,
        options: AttentionOptions,
        mask: Option<&GpuTensor>,
    ) -> Result<AttentionGrad> {
        let dy = Self::view(dy, self.count, self.stride)?;
        let g = self.q.gpu.attention_vjp_strided(
            [&self.q, &self.k, &self.v],
            mask,
            &dy,
            options,
            self.stride,
        )?;
        Ok(AttentionGrad {
            grad_query: self.restore(g.grad_query)?,
            grad_key: self.restore(g.grad_key)?,
            grad_value: self.restore(g.grad_value)?,
        })
    }
}

struct Layout {
    shape: Vec<usize>,
    offsets: Vec<u32>,
    params: [u32; 8],
    heads: u32,
}

impl Layout {
    // Key and query broadcasts only change the two innermost strides.
    // Encode common per-head and per-batch broadcasts directly. Irregular
    // layouts use a compact index table after the QKV offsets.
    fn mask_strides(&mut self, mask: Option<&GpuTensor>) -> Result<[u32; 3]> {
        let Some(mask) = mask else {
            return Ok([0; 3]);
        };
        let rank = self.shape.len();
        let src = mask.shape();
        if src.len() > rank {
            return Err(Error::InvalidShape(
                "attention mask rank exceeds score rank".into(),
            ));
        }
        let mut strides = vec![0; rank];
        let mut stride = 1;
        let mut sizes = self.shape.clone();
        sizes[rank - 1] = self.params[1] as usize;
        for (i, &size) in src.iter().enumerate().rev() {
            let axis = i + rank - src.len();
            if size != 1 {
                if size != sizes[axis] {
                    return Err(Error::InvalidShape(
                        "attention mask cannot broadcast to scores".into(),
                    ));
                }
                strides[axis] = stride;
                stride *= size;
            }
        }
        let rows = strides[rank - 2];
        let cols = strides[rank - 1];
        let head_stride = if strides[..rank - 2].iter().all(|&n| n == 0) {
            0
        } else if src[..src.len() - 2].iter().product::<usize>() == self.heads as usize {
            stride / self.heads as usize
        } else if rank >= 4 && strides[rank - 3] != 0 && strides[..rank - 3].iter().all(|&s| s == 0)
        {
            (1 << 30) | sizes[rank - 3]
        } else if rank >= 4
            && strides[rank - 3] == 0
            && (0..rank - 3).all(|i| sizes[i] == 1 || strides[i] != 0)
        {
            (3 << 30) | sizes[rank - 3]
        } else {
            let first = self.offsets.len();
            for mut head in 0..self.heads as usize {
                let mut base = 0;
                for i in (0..rank - 2).rev() {
                    base += (head % sizes[i]) * strides[i];
                    head /= sizes[i];
                }
                self.offsets.push(base as u32);
            }
            first | (1 << 31)
        };
        Ok([rows as u32, cols as u32, head_stride as u32])
    }
}

impl Gpu {
    /// Upload a reusable additive attention bias. Boolean true keeps a key;
    /// false becomes negative infinity. F32 masks already contain score biases.
    pub fn upload_attention_mask(&self, mask: &Tensor) -> Result<GpuTensor> {
        match mask.dtype() {
            xiyiml::DType::F32 => self.upload(mask),
            xiyiml::DType::Bool => {
                let shape = mask.shape();
                self.bytes(&shape)?;
                let bits: Vec<_> = mask
                    .data_bool()?
                    .into_iter()
                    .map(|keep| if keep { 0 } else { f32::NEG_INFINITY.to_bits() })
                    .collect();
                Ok(GpuTensor {
                    gpu: self.clone(),
                    buffer: self.init(&bits, Usage::STORAGE | Usage::COPY_SRC).into(),
                    tokens: None,
                    shape,
                })
            }
            _ => Err(invalid("attention mask must have Bool or F32 dtype")),
        }
    }

    fn attention_layout(
        &self,
        query: &GpuTensor,
        key: &GpuTensor,
        value: &GpuTensor,
        options: AttentionOptions,
    ) -> Result<Layout> {
        for t in [query, key, value] {
            self.check(t)?;
            if t.shape().len() < 2 {
                return Err(Error::InvalidShape("attention needs rank >= 2".into()));
            }
        }
        if !options.causal && options.causal_offset != 0 {
            return Err(invalid("causal offset requires causality"));
        }
        let q = query.shape();
        let k = key.shape();
        let d = q[q.len() - 1];
        let scale = options.scale.unwrap_or_else(|| 1. / (d as f64).sqrt()) as f32;
        if !scale.is_finite() {
            return Err(invalid("attention scale must be finite in F32"));
        }
        let (shape, offsets) = layout([q, k, value.shape()], options.enable_gqa)?;
        let m = q[q.len() - 2] as u32;
        let n = k[k.len() - 2] as u32;
        let width = shape[shape.len() - 1] as u32;
        let blocks = width.div_ceil(64);
        let heads = shape[..shape.len() - 2].iter().product::<usize>() as u32;
        let diagonal = if options.causal {
            options.causal_offset.clamp(-(m as isize), n as isize) as i32
        } else {
            n as i32
        };
        self.bytes(&shape)?;
        let indirect = if !offsets.is_empty() {
            1
        } else if options.enable_gqa && q[q.len() - 3] != k[k.len() - 3] {
            (q[q.len() - 3] / k[k.len() - 3]) as u32
        } else {
            0
        };
        Ok(Layout {
            shape,
            offsets,
            params: [
                m,
                n,
                d as u32,
                width,
                scale.to_bits(),
                diagonal as u32,
                blocks,
                indirect,
            ],
            heads,
        })
    }

    /// F32 inference with broadcast batch/head axes and optional upper-left causality.
    pub fn scaled_dot_product_attention(
        &self,
        query: &GpuTensor,
        key: &GpuTensor,
        value: &GpuTensor,
        causal: bool,
    ) -> Result<GpuTensor> {
        self.scaled_dot_product_attention_with_options(
            query,
            key,
            value,
            AttentionOptions {
                causal,
                ..Default::default()
            },
        )
    }

    /// Tiled online softmax for [..., M, D], [..., N, D], [..., N, V].
    /// Supports grouped-query heads and shifted causal masks. Fully masked rows return zero.
    pub fn scaled_dot_product_attention_with_options(
        &self,
        query: &GpuTensor,
        key: &GpuTensor,
        value: &GpuTensor,
        options: AttentionOptions,
    ) -> Result<GpuTensor> {
        self.attention_strided([query, key, value], None, options, 1)
    }

    /// Apply an additive GPU mask broadcastable to [..., queries, keys].
    /// Use [Self::upload_attention_mask] for boolean CPU masks.
    pub fn scaled_dot_product_attention_masked(
        &self,
        query: &GpuTensor,
        key: &GpuTensor,
        value: &GpuTensor,
        mask: &GpuTensor,
        options: AttentionOptions,
    ) -> Result<GpuTensor> {
        self.check(mask)?;
        self.attention_strided([query, key, value], Some(mask), options, 1)
    }

    fn attention_strided(
        &self,
        [query, key, value]: [&GpuTensor; 3],
        mask: Option<&GpuTensor>,
        options: AttentionOptions,
        stride: u32,
    ) -> Result<GpuTensor> {
        let mut layout = self.attention_layout(query, key, value, options)?;
        let strides = layout.mask_strides(mask)?;
        let bias = mask.map_or(&self.0.dummy, |t| &t.buffer);
        let Layout {
            shape,
            offsets,
            params,
            heads,
        } = layout;
        let [m, n, d, width, _, _, blocks, _] = params;
        let wide = if mask.is_some() {
            &self.0.masked_attention64
        } else {
            &self.0.attention64
        };
        let (pipeline, rows) = match wide {
            Some(wide) if d == 64 && width == 64 && m >= 64 && n >= 64 => (wide, 32),
            _ if mask.is_some() => (&self.0.masked_attention, 16),
            _ => (&self.0.attention[usize::from(stride > 1)], 16),
        };
        let mut uniform = [0; 12];
        uniform[..8].copy_from_slice(&params);
        uniform[8] = stride;
        uniform[9..].copy_from_slice(&strides);
        let mut grid = [m.div_ceil(rows), heads * blocks];
        if rows == 32 && (params[5] as i32) < n as i32 {
            grid.swap(0, 1);
        }
        let inputs: &[&GpuTensor] = match mask {
            Some(mask) => &[query, key, value, mask],
            None => &[query, key, value],
        };
        self.0.sdpa.run(self, inputs, &uniform, || {
            let result = self.allocate(&shape)?;
            let indices = (!offsets.is_empty()).then(|| self.init(&offsets, Usage::STORAGE));
            self.record(|enc| {
                self.dispatch(
                    enc,
                    pipeline,
                    &uniform,
                    &[
                        &query.buffer,
                        &key.buffer,
                        &value.buffer,
                        indices.as_ref().unwrap_or(&self.0.dummy),
                        &result.buffer,
                        bias,
                    ],
                    grid,
                )
            })?;
            Ok(result)
        })
    }

    /// Compute dQ, dK and dV without a host readback. The gradient has the forward
    /// output shape. Broadcast and grouped heads are summed into the input layouts.
    pub fn scaled_dot_product_attention_backward(
        &self,
        query: &GpuTensor,
        key: &GpuTensor,
        value: &GpuTensor,
        grad: &GpuTensor,
        options: AttentionOptions,
    ) -> Result<AttentionGrad> {
        self.attention_vjp_strided([query, key, value], None, grad, options, 1)
    }

    /// Compute dQ, dK, dV for a constant additive mask and optional causality.
    pub fn scaled_dot_product_attention_masked_backward(
        &self,
        query: &GpuTensor,
        key: &GpuTensor,
        value: &GpuTensor,
        mask: &GpuTensor,
        grad: &GpuTensor,
        options: AttentionOptions,
    ) -> Result<AttentionGrad> {
        self.check(mask)?;
        self.attention_vjp_strided([query, key, value], Some(mask), grad, options, 1)
    }

    fn attention_dual_kernels(&self) -> Result<&[ComputePipeline; 2]> {
        self.cached_program(
            &self.0.attention_tangent,
            ["scores", "softmax_pullback"],
            &[("directional", 1.)],
            include_str!("attention_grad.wgsl"),
        )
    }

    /// Last-axis softmax VJP and its directional derivative in one reduction.
    pub(super) fn softmax_dual_vjp(
        &self,
        [p, dp]: [&GpuTensor; 2],
        [g, dg]: [&GpuTensor; 2],
        scale: f32,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let shape = p.shape();
        if [dp, g, dg].iter().any(|v| v.shape() != shape) {
            return Err(invalid("softmax derivative shape mismatch"));
        }
        let width = *shape
            .last()
            .ok_or_else(|| invalid("expected a softmax dimension"))?;
        let rows = (p.numel() / width) as u32;
        let out = self.allocate(shape)?;
        let dout = self.allocate(shape)?;
        let mut params = [0u32; 16];
        params[0] = rows;
        params[1] = width as u32;
        params[4] = scale.to_bits();
        let kernels = self.attention_dual_kernels()?;
        self.record(|enc| {
            self.dispatch(
                enc,
                &kernels[1],
                &params,
                &[
                    &out.buffer,
                    &dout.buffer,
                    &p.buffer,
                    &dp.buffer,
                    &g.buffer,
                    &dg.buffer,
                ],
                [rows.min(65535), rows.div_ceil(65535)],
            )
        })?;
        Ok((out, dout))
    }

    /// Score and probability tangent in the same layout as the reverse kernel.
    /// Retain both matrices for the graph's subsequent adjoint sweep.
    pub(super) fn attention_probabilities(
        &self,
        [q, k, v]: [&GpuTensor; 3],
        tangents: Option<[&GpuTensor; 2]>,
        mask: Option<&GpuTensor>,
        options: AttentionOptions,
        causal_tail: u32,
    ) -> Result<(GpuTensor, GpuTensor, f32)> {
        let mut layout = self.attention_layout(q, k, v, options)?;
        let strides = layout.mask_strides(mask)?;
        let Layout {
            mut shape,
            offsets,
            params,
            heads,
        } = layout;
        let [m, n, d, w, scale, diag, _, indirect] = params;
        // 0 = no bias, 1 = additive bias, 2/3 = one/two always-visible suffix tokens.
        // For a causal suffix, visit the full row and mask only real future keys.
        let (diag, mask_mode) = if causal_tail > 0 {
            (n, 1 + causal_tail)
        } else {
            (diag, u32::from(mask.is_some()))
        };
        *shape.last_mut().unwrap() = n as usize;
        let p = self.allocate(&shape)?;
        let dp = self.allocate(if tangents.is_some() { &shape } else { &[1] })?;
        let indices = (!offsets.is_empty()).then(|| self.init(&offsets, Usage::STORAGE));
        let idx = indices.as_ref().unwrap_or(&self.0.dummy);
        let bias = mask.map_or(&self.0.dummy, |t| &t.buffer);
        let (scores, normalize, [dq, dk]) = if let Some(d) = tangents {
            (
                &self.attention_dual_kernels()?[0],
                &self.0.attention_grad[1][0],
                d,
            )
        } else {
            let [score, normalize] = self.cached_program(
                &self.0.attention_probabilities,
                ["scores", "normalize"],
                &[("probabilities_only", 1.)],
                include_str!("attention_grad.wgsl"),
            )?;
            (score, normalize, [q, k])
        };
        self.record(|enc| {
            let mut run = |pipeline: &ComputePipeline, tiles: u32, buffers: &[&Buffer]| {
                let total = tiles
                    .checked_mul(heads)
                    .ok_or_else(|| invalid("attention tangent grid overflow"))?;
                self.dispatch(
                    enc,
                    pipeline,
                    &[
                        m, n, d, w, scale, diag, indirect, heads, 0, m, tiles, 1, strides[0],
                        strides[1], strides[2], mask_mode,
                    ],
                    buffers,
                    [total.min(65535), total.div_ceil(65535)],
                )
            };
            run(
                scores,
                m.div_ceil(32) * n.div_ceil(32),
                &[
                    &p.buffer, &dp.buffer, idx, &q.buffer, &k.buffer, &dk.buffer, &dq.buffer, bias,
                ],
            )?;
            run(normalize, m, &[&p.buffer, &dp.buffer])
        })?;
        Ok((p, dp, f32::from_bits(scale)))
    }

    fn attention_vjp_strided(
        &self,
        [query, key, value]: [&GpuTensor; 3],
        mask: Option<&GpuTensor>,
        grad: &GpuTensor,
        options: AttentionOptions,
        head_stride: u32,
    ) -> Result<AttentionGrad> {
        self.check(grad)?;
        let mut layout = self.attention_layout(query, key, value, options)?;
        let strides = layout.mask_strides(mask)?;
        let bias = mask.map_or(&self.0.dummy, |t| &t.buffer);
        let Layout {
            shape,
            offsets,
            params,
            heads,
        } = layout;
        if grad.shape() != shape {
            return Err(Error::InvalidShape(
                "attention output gradient shape mismatch".into(),
            ));
        }
        let [m, n, d, w, scale, diag, _, indirect] = params;
        let indices = (!offsets.is_empty()).then(|| self.init(&offsets, Usage::STORAGE));
        let idx = indices.as_ref().unwrap_or(&self.0.dummy);
        let batch = &shape[..shape.len() - 2];
        let expanded = |rows: u32, cols: u32| {
            let mut shape = batch.to_vec();
            shape.extend([rows as usize, cols as usize]);
            self.allocate(&shape)
        };
        let dq = expanded(m, d)?;
        let dk = expanded(n, d)?;
        let dv = expanded(n, w)?;
        // Limit each scratch buffer to 8 MiB or one complete query row across heads.
        let stride = heads as usize * n as usize;
        let limit = (2 * 1024 * 1024 / stride).max(1);
        let block = if limit >= m as usize {
            m
        } else if limit >= 32 {
            (limit / 32 * 32) as u32
        } else {
            limit as u32
        };
        let prob = self.allocate(&[block as usize, stride])?;
        let ds = self.allocate(&[block as usize, stride])?;
        self.segment(|| {
            self.record(|enc| {
                for first in (0..m).step_by(block as usize) {
                    let rows = block.min(m - first);
                    let fast = self.0.attention_grad64.as_ref().filter(|_| {
                        d == 64
                            && w == 64
                            && n.is_multiple_of(32)
                            && rows.is_multiple_of(32)
                            && n >= 256
                    });
                    let mut run = |stage: usize, tiles: u32, buf: &[&Buffer]| {
                        let packed = usize::from(head_stride > 1);
                        let pipeline = match (stage, fast) {
                            (0, Some(p)) => &p[0][packed],
                            (0, _) if mask.is_some() => &self.0.masked_scores,
                            (2..=4, Some(p)) => &p[stage - 1][packed],
                            _ => &self.0.attention_grad[stage][packed],
                        };
                        let tiles = if stage >= 2 && fast.is_some() {
                            tiles / 2
                        } else {
                            tiles
                        };
                        let total = tiles
                            .checked_mul(heads)
                            .ok_or_else(|| invalid("attention gradient grid overflow"))?;
                        self.dispatch(
                            enc,
                            pipeline,
                            &[
                                m,
                                n,
                                d,
                                w,
                                scale,
                                diag,
                                indirect,
                                heads,
                                first,
                                rows,
                                tiles,
                                head_stride,
                                strides[0],
                                strides[1],
                                strides[2],
                                u32::from(mask.is_some()),
                            ],
                            buf,
                            [total.min(65535), total.div_ceil(65535)],
                        )
                    };
                    let scratch: [&Buffer; 2] = [&prob.buffer, &ds.buffer];
                    let tiles = |rows: u32, cols: u32| rows.div_ceil(32) * cols.div_ceil(32);
                    run(
                        0,
                        tiles(rows, n),
                        &[
                            scratch[0],
                            scratch[1],
                            idx,
                            &query.buffer,
                            &key.buffer,
                            &value.buffer,
                            &grad.buffer,
                            bias,
                        ],
                    )?;
                    run(1, rows, &scratch)?;
                    for (stage, src, dst, tiles) in [
                        (2, key, &dq, tiles(rows, d)),
                        (3, query, &dk, tiles(n, d)),
                        (4, grad, &dv, tiles(n, w)),
                    ] {
                        run(
                            stage,
                            tiles,
                            &[scratch[0], scratch[1], idx, &src.buffer, &dst.buffer],
                        )?;
                    }
                }
                Ok(())
            })?;
            let reduce = |mut dx: GpuTensor, x: &GpuTensor, grouped: bool| -> Result<GpuTensor> {
                if dx.shape() == x.shape() {
                    return Ok(dx);
                }
                let rank = dx.shape().len();
                let skip = rank - x.shape().len();
                if grouped {
                    let h = x.shape()[x.shape().len() - 3];
                    let mut dims = dx.shape().to_vec();
                    dims[rank - 3] /= h;
                    dims.insert(rank - 3, h);
                    dx = dx.reshape(&dims)?.sum_dim((rank - 2) as isize, false)?;
                }
                for i in 0..rank - 2 {
                    if dx.shape()[i] > 1 && (i < skip || x.shape()[i - skip] == 1) {
                        dx = dx.sum_dim(i as isize, true)?;
                    }
                }
                dx.reshape(x.shape())
            };
            Ok(AttentionGrad {
                grad_query: reduce(dq, query, false)?,
                grad_key: reduce(dk, key, options.enable_gqa)?,
                grad_value: reduce(dv, value, options.enable_gqa)?,
            })
        })
    }
}
