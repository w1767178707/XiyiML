//! The graph stores only geometry. All model, input, output and cotangent
//! buffers are compact, including for transposed convolutions.
use super::*;
use nn::ConvNdConfig;

#[derive(Debug)]
pub(super) enum Spatial {
    Conv(ConvNdConfig, bool),
    Norm {
        shape: Vec<usize>,
        weight: bool,
        bias: bool,
        eps: f32,
        rms: bool,
    },
    Tracked {
        batch: bool,
        dimensions: usize,
        channels: usize,
        eps: f32,
        momentum: f32,
        mode: u32,
        offset: usize,
    },
    Channel {
        channels: usize,
        groups: usize,
        spatial_rank: Option<usize>,
        eps: f32,
    },
}

pub(super) fn config(layer: &GpuConv2d) -> ConvNdConfig {
    layer.nd_config().cloned().unwrap_or_else(|| {
        let v = layer.config();
        ConvNdConfig {
            in_channels: v.in_channels,
            out_channels: v.out_channels,
            kernel_size: v.kernel_size.to_vec(),
            stride: v.stride.to_vec(),
            padding: v.padding.to_vec(),
            dilation: v.dilation.to_vec(),
            groups: v.groups,
            bias: v.bias,
            output_padding: vec![0, 0],
            transposed: false,
        }
    })
}

fn groups(n: usize) -> [u32; 2] {
    let n = n as u32;
    [n.min(65535), n.div_ceil(65535)]
}

// Reuse the F32 backend's checked geometry. Canonical input and output
// grids always describe a regular convolution. Transposition exchanges
// their roles for both the activation and the weight pullbacks.
struct Conv {
    cfg: [u32; 32],
    output: Vec<usize>,
    transpose: bool,
}

impl Conv {
    fn new(x: &V, desc: &ConvNdConfig, half_reduce: bool) -> Result<Self> {
        let rank = desc.kernel_size.len();
        let shape = x.shape();
        let (c, pad) = vision::normalize_conv(desc)?;
        if !(rank + 1..=rank + 2).contains(&shape.len())
            || shape[shape.len() - rank - 1] != desc.in_channels
        {
            return Err(invalid(
                "compact convolution input rank or channels mismatch",
            ));
        }
        let mut input = shape.to_vec();
        if rank == 1 {
            input.insert(input.len() - 1, 1);
        }
        let mut output =
            vision::Layout::new(&x.gpu, &input, c, None, 0, pad, (rank == 3).then_some(desc))?
                .output;
        if rank == 1 {
            output.remove(output.len() - 2);
        }
        let (a, b) = if desc.transposed {
            (output.as_slice(), shape)
        } else {
            (shape, output.as_slice())
        };
        let mut cfg = x.config(0, 0.);
        cfg[4] = if shape.len() == rank + 1 {
            1
        } else {
            shape[0] as u32
        };
        cfg[5] = (a[a.len() - rank - 1] / desc.groups) as u32;
        cfg[6] = (b[b.len() - rank - 1] / desc.groups) as u32;
        // Six vec4 slots, all spatial fields in D,H,W order.
        for (slot, values) in [
            &a[a.len() - rank..],
            &b[b.len() - rank..],
            &desc.kernel_size[..],
            &desc.stride,
            &desc.padding,
            &desc.dilation,
        ]
        .iter()
        .enumerate()
        {
            let v = &mut cfg[8 + slot * 4..11 + slot * 4];
            v.fill(u32::from(slot != 4));
            for (dst, &n) in v[3 - rank..].iter_mut().zip(*values) {
                *dst = n as u32;
            }
        }
        cfg[11] = a[a.len() - rank - 1] as u32;
        cfg[15] = b[b.len() - rank - 1] as u32;
        // The three spatial dilation components leave info[5].w free.
        cfg[31] = u32::from(half_reduce);
        Ok(Self {
            cfg,
            output,
            transpose: desc.transposed,
        })
    }
    fn apply(&self, x: &V, w: &[V], shape: &[usize], backward: bool, relu: bool) -> Result<V> {
        let out = V::allocate(&x.gpu, shape, x.dtype())?;
        let mut cfg = self.cfg;
        cfg[0] = out.numel() as u32;
        cfg[2] = u32::from(self.transpose != backward);
        cfg[7] = u32::from(!backward && w.len() > 1) | (u32::from(relu) << 1);
        let bias = w.get(1).unwrap_or(x);
        out.encode(
            14,
            &cfg,
            &[&x.buffer, &out.buffer, &w[0].buffer, &bias.buffer],
            grid_128(out.numel().div_ceil(2)),
        )?;
        Ok(out)
    }
    fn backward(&self, x: &V, w: &[V], dy: &V, need: [bool; 3]) -> Result<[Option<V>; 3]> {
        let dx = need[0]
            .then(|| self.apply(dy, w, x.shape(), true, false))
            .transpose()?;
        let dw = need[1]
            .then(|| {
                let (a, b) = if self.transpose { (dy, x) } else { (x, dy) };
                let out = V::allocate(&x.gpu, w[0].shape(), x.dtype())?;
                let mut cfg = self.cfg;
                cfg[0] = out.numel() as u32;
                out.encode(
                    15,
                    &cfg,
                    &[&a.buffer, &out.buffer, &b.buffer],
                    groups(out.numel().div_ceil(2)),
                )?;
                Ok::<_, Error>(out)
            })
            .transpose()?;
        let db = need[2]
            .then(|| {
                let out = V::allocate(&x.gpu, w[1].shape(), x.dtype())?;
                let mut cfg = out.config(0, 0.);
                cfg[4] = self.cfg[4];
                cfg[31] = self.cfg[31];
                cfg[5] = (dy.numel() / out.numel()) as u32 / cfg[4];
                out.encode(
                    16,
                    &cfg,
                    &[&dy.buffer, &out.buffer],
                    groups(out.numel().div_ceil(2)),
                )?;
                Ok::<_, Error>(out)
            })
            .transpose()?;
        Ok([dx, dw, db])
    }
}

impl Spatial {
    pub(super) fn set_training(&mut self, training: bool) {
        if let Self::Tracked { mode, .. } = self
            && *mode != 0
        {
            *mode = if training { 1 } else { 2 };
        }
    }

    pub(super) fn forward(
        &self,
        x: &V,
        w: &[V],
        running: &[GpuTensor],
        finite: Option<&GpuTensor>,
        half_reduce: bool,
    ) -> Result<V> {
        if let Self::Conv(desc, relu) = self {
            let conv = Conv::new(x, desc, half_reduce)?;
            return conv.apply(x, w, &conv.output, false, *relu);
        }
        let y = V::allocate(&x.gpu, x.shape(), x.dtype())?;
        let cfg = self.norm_config(x, w)?;
        let stats = (cfg[7] & 128 != 0)
            .then(|| x.gpu.allocate(&[cfg[4] as usize, 2]))
            .transpose()?;
        self.norm_rows(
            x,
            w.first(),
            w.get(1),
            Some(&y),
            stats.as_ref(),
            &cfg,
            running,
        )?;
        if let Some(stats) = stats {
            self.update(x, &cfg, &stats, running, finite)?;
        }
        Ok(y)
    }

    pub(super) fn backward(
        &self,
        x: &V,
        w: &[V],
        out: &V,
        dy: &V,
        need: [bool; 3],
        graph: &Accelerated16,
    ) -> Result<[Option<V>; 3]> {
        if let Self::Conv(desc, relu) = self {
            let conv = Conv::new(x, desc, graph.half_extended_sums())?;
            let masked;
            let g = if *relu {
                masked = out.relu_vjp(dy)?;
                &masked
            } else {
                dy
            };
            return conv.backward(x, w, g, need);
        }
        let mut cfg = self.norm_config(x, w)?;
        cfg[2] = 1;
        cfg[7] |= u32::from(need[0]) << 3 | u32::from(need[1]) << 4 | u32::from(need[2]) << 5;
        let gpu = &x.gpu;
        let alloc = |v: &V| V::allocate(gpu, v.shape(), x.dtype());
        let dx = need[0].then(|| alloc(x)).transpose()?;
        let dw = need[1].then(|| alloc(&w[0])).transpose()?;
        let db = need[2].then(|| alloc(&w[1])).transpose()?;
        // Only dWeight requires saved row statistics. The kernel producing
        // dInput also writes these two F32 scalars per row when requested.
        let stats = need[1]
            .then(|| gpu.allocate(&[cfg[4] as usize, 2]))
            .transpose()?;
        if need[0] || need[1] {
            self.norm_rows(
                x,
                w.first(),
                Some(dy),
                dx.as_ref(),
                stats.as_ref(),
                &cfg,
                &graph.running,
            )?;
        }
        if need[1] || need[2] {
            cfg[31] = u32::from(graph.half_extended_sums());
            let cache = stats.as_ref().map_or(&x.buffer, |s| &*s.buffer);
            x.encode(
                18,
                &cfg,
                &[
                    &x.buffer,
                    dw.as_ref().map_or(&gpu.0.dummy, |v| &v.buffer),
                    &dy.buffer,
                    cache,
                    db.as_ref().map_or(&gpu.0.dummy, |v| &v.buffer),
                ],
                groups((cfg[6] as usize).div_ceil(2)),
            )?;
        }
        Ok([dx, dw, db])
    }

    fn norm_config(&self, x: &V, w: &[V]) -> Result<[u32; 32]> {
        let (width, plane, features, eps, rms) = match self {
            Self::Norm {
                shape,
                weight,
                bias,
                eps,
                rms,
            } => {
                if shape.is_empty()
                    || !x.shape().ends_with(shape)
                    || w.len() != usize::from(*weight) + usize::from(*bias)
                    || w.iter().any(|v| v.shape() != shape)
                {
                    return Err(invalid(
                        "compact normalization requires matching trailing dimensions",
                    ));
                }
                let width = shape.iter().product();
                (width, 1, width, *eps, *rms)
            }
            &Self::Tracked {
                batch,
                dimensions,
                channels,
                eps,
                mode,
                ..
            } => {
                let (width, plane) = if batch {
                    let samples = batch_norm::BatchNorm::checked_samples(
                        x.shape(),
                        x.numel(),
                        dimensions,
                        channels,
                        mode,
                    )?;
                    (samples, samples / x.shape()[0])
                } else {
                    let [_, _, plane] = channel_norm::ChannelNorm::shape_layout(
                        x.shape(),
                        x.numel(),
                        channels,
                        channels,
                        Some(dimensions),
                        mode == 2,
                    )?;
                    (plane, plane)
                };
                (width, plane, channels, eps, false)
            }
            Self::Channel {
                channels,
                groups,
                spatial_rank,
                eps,
            } => {
                let [batch, _, plane] = channel_norm::ChannelNorm::shape_layout(
                    x.shape(),
                    x.numel(),
                    *channels,
                    *groups,
                    *spatial_rank,
                    false,
                )?;
                (x.numel() / batch / groups, plane, *channels, *eps, false)
            }
            Self::Conv(..) => unreachable!(),
        };
        if !eps.is_finite() || eps <= 0. {
            return Err(invalid("epsilon must be positive and finite"));
        }
        let flags =
            u32::from(!w.is_empty()) | (u32::from(w.len() == 2) << 1) | (u32::from(rms) << 2);
        let mut cfg = x.config(0, eps);
        cfg[4..9].copy_from_slice(&[
            (x.numel() / width) as u32,
            plane as u32,
            features as u32,
            flags,
            width as u32,
        ]);
        if let &Self::Tracked {
            batch,
            mode,
            momentum,
            ..
        } = self
        {
            cfg[7] |= u32::from(batch) << 6 | u32::from(mode == 1) << 7 | u32::from(mode == 2) << 8;
            cfg[9] = momentum.to_bits();
        }
        Ok(cfg)
    }

    fn update(
        &self,
        x: &V,
        cfg: &[u32; 32],
        stats: &GpuTensor,
        running: &[GpuTensor],
        finite: Option<&GpuTensor>,
    ) -> Result<()> {
        let &Self::Tracked {
            batch,
            offset,
            channels,
            momentum,
            ..
        } = self
        else {
            unreachable!()
        };
        let gpu = &x.gpu;
        let counter = if batch {
            &*running[offset + 2].buffer
        } else {
            &stats.buffer
        };
        let mut params = *cfg;
        params[10] = u32::from(finite.is_some());
        gpu.record(|enc| {
            if batch {
                let mut advance = [0u32; 8];
                advance[5] = momentum.to_bits();
                gpu.dispatch(enc, &gpu.0.batch_norm[0], &advance, &[counter], [1, 1])?;
            }
            gpu.dispatch(
                enc,
                &gpu.packed16_program()?[22],
                &params,
                &[
                    &stats.buffer,
                    &running[offset].buffer,
                    &running[offset + 1].buffer,
                    counter,
                    finite.map_or(&gpu.0.dummy, |f| &f.buffer),
                ],
                grid_128(channels),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_rows(
        &self,
        x: &V,
        w: Option<&V>,
        aux: Option<&V>,
        out: Option<&V>,
        stats: Option<&GpuTensor>,
        cfg: &[u32; 32],
        running: &[GpuTensor],
    ) -> Result<()> {
        let gpu = &x.gpu;
        let kernel = &gpu.packed16_program()?[17];
        let dst = out.map_or(&gpu.0.dummy, |t| &t.buffer);
        gpu.record(|enc| {
            let [mean, var] = if let &Self::Tracked {
                offset, mode: 2, ..
            } = self
            {
                [&*running[offset].buffer, &*running[offset + 1].buffer]
            } else {
                [&x.buffer, &x.buffer]
            };
            if out.is_some()
                && (!cfg[8].is_multiple_of(2) || cfg[7] & 64 != 0 && !cfg[5].is_multiple_of(2))
            {
                enc.clear_buffer(dst);
            }
            gpu.dispatch(
                enc,
                kernel,
                cfg,
                &[
                    &x.buffer,
                    dst,
                    &w.unwrap_or(x).buffer,
                    &aux.unwrap_or(x).buffer,
                    stats.map_or(&gpu.0.dummy, |s| &s.buffer),
                    mean,
                    var,
                ],
                groups(cfg[4] as usize),
            )
        })
    }
}
