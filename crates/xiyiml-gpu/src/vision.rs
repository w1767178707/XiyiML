use super::*;
mod packed_spike;
pub use packed_spike::GpuSpikeConv;
use xiyiml::nn::{Conv2d, Conv2dConfig, ConvNd, ConvNdConfig, MaxPool2d};

/// A device snapshot of an ordinary or transposed spatial convolution.
/// One-dimensional layers use a unit height internally, without a copy.
#[derive(Clone, Debug)]
pub struct GpuConv2d {
    config: Conv2dConfig,
    rank: usize,
    output_padding: Option<[usize; 2]>,
    nd: Option<Arc<ConvNdConfig>>,
    pub weight: GpuTensor,
    pub bias: Option<GpuTensor>,
}

#[derive(Debug)]
pub struct Conv2dGrad {
    pub grad_input: GpuTensor,
    pub grad_weight: GpuTensor,
    pub grad_bias: Option<GpuTensor>,
}

impl GpuConv2d {
    pub fn from_cpu(gpu: &Gpu, layer: &Conv2d) -> Result<Self> {
        let conv = Self {
            config: layer.config(),
            rank: 2,
            nd: None,
            output_padding: None,
            weight: gpu.upload(&layer.weight)?,
            bias: layer.bias.as_ref().map(|b| gpu.upload(b)).transpose()?,
        };
        conv.validate(gpu)?;
        Ok(conv)
    }

    /// A one-, two- or three-dimensional convolution or transposed convolution.
    pub fn from_nd(gpu: &Gpu, layer: &ConvNd) -> Result<Self> {
        let c = layer.config();
        Self::from_tensors(
            c,
            gpu.upload(&layer.weight)?,
            layer.bias.as_ref().map(|b| gpu.upload(b)).transpose()?,
        )
    }

    /// Use existing device parameters without transferring or rearranging weights.
    pub fn from_tensors(
        c: &ConvNdConfig,
        weight: GpuTensor,
        bias: Option<GpuTensor>,
    ) -> Result<Self> {
        let (config, output_padding) = normalize_conv(c)?;
        let conv = Self {
            config,
            rank: c.kernel_size.len(),
            nd: Some(Arc::new(c.clone())),
            output_padding,
            weight,
            bias,
        };
        conv.validate(&conv.weight.gpu)?;
        Ok(conv)
    }

    // Mixed precision spatial kernels round the unbiased convolution before
    // adding bias, so move just the ephemeral device view's bias to its epilogue.
    pub(crate) fn take_bias(&mut self) -> Option<GpuTensor> {
        let bias = self.bias.take()?;
        self.config.bias = false;
        if let Some(nd) = self.nd.as_mut() {
            Arc::make_mut(nd).bias = false;
        }
        Some(bias)
    }

    /// The logical channel counts and normalized height/width window.
    pub fn config(&self) -> Conv2dConfig {
        self.config
    }
    pub fn spatial_rank(&self) -> usize {
        self.rank
    }
    /// Full configuration for layers created via from_nd or from_tensors.
    pub fn nd_config(&self) -> Option<&ConvNdConfig> {
        self.nd.as_deref()
    }
    /// Height/width output padding. None for regular convolution.
    pub fn output_padding(&self) -> Option<[usize; 2]> {
        self.output_padding
    }

    fn validate(&self, gpu: &Gpu) -> Result<()> {
        let c = self.config;
        gpu.check(&self.weight)?;
        if let Some(bias) = &self.bias {
            gpu.check(bias)?;
        }
        if c.groups == 0
            || c.in_channels == 0
            || c.out_channels == 0
            || !c.in_channels.is_multiple_of(c.groups)
            || !c.out_channels.is_multiple_of(c.groups)
            || c.kernel_size.contains(&0)
            || c.stride.contains(&0)
            || c.dilation.contains(&0)
        {
            return Err(invalid(
                "invalid convolution groups, window or output padding",
            ));
        }
        let (major, minor) = if self.output_padding.is_some() {
            (c.in_channels, c.out_channels)
        } else {
            (c.out_channels, c.in_channels)
        };
        let shape = self.weight.shape();
        if shape.len() != self.rank + 2
            || shape[0] != major
            || shape[1] != minor / c.groups
            || &shape[2..]
                != self
                    .nd
                    .as_ref()
                    .map_or(c.kernel_size.as_slice(), |nd| &nd.kernel_size)
            || c.bias != self.bias.is_some()
            || self
                .bias
                .as_ref()
                .is_some_and(|b| b.shape() != [c.out_channels])
        {
            return Err(Error::InvalidShape(
                "convolution weights or bias do not match configuration".into(),
            ));
        }
        Ok(())
    }

    fn layout(&self, x: &GpuTensor) -> Result<Layout> {
        self.weight.gpu.check(x)?;
        self.layout_shape(x.shape())
    }

    fn layout_shape(&self, x: &[usize]) -> Result<Layout> {
        let gpu = &self.weight.gpu;
        self.validate(gpu)?;
        let rank = x.len();
        if !(rank == self.rank + 2 || (self.nd.is_some() && rank == self.rank + 1))
            || x[rank - 1 - self.rank] != self.config.in_channels
        {
            return Err(Error::InvalidShape(
                "convolution input rank or channels do not match".into(),
            ));
        }
        let mut expanded;
        let input = if self.rank == 1 {
            expanded = x.to_vec();
            expanded.insert(rank - 1, 1);
            &expanded[..]
        } else {
            x
        };
        let mut layout = Layout::new(
            gpu,
            input,
            self.config,
            None,
            0,
            self.output_padding,
            self.nd_config().filter(|_| self.rank == 3),
        )?;
        if self.rank == 1 {
            layout.output.remove(rank - 1);
        }
        Ok(layout)
    }

    pub fn forward(&self, input: &GpuTensor) -> Result<GpuTensor> {
        self.convolve(input, false)
    }

    /// Fuse bias and ReLU into the convolution writeback.
    pub fn forward_relu(&self, input: &GpuTensor) -> Result<GpuTensor> {
        self.convolve(input, true)
    }

    pub(super) fn resized(
        &self,
        x: &GpuTensor,
        relu: bool,
        resize: &xiyiml::nn::Upsample,
        padding: Option<(&[isize], xiyiml::nn::PaddingMode)>,
    ) -> Result<Option<GpuTensor>> {
        use xiyiml::nn::{InterpolationMode as I, PaddingMode as P};
        if self.rank != 2
            || self.output_padding.is_some()
            || resize.align_corners
            || x.shape.len() != 4
            || !matches!(resize.mode, I::Nearest | I::NearestExact | I::Bilinear)
        {
            return Ok(None);
        }
        let layout = self.layout(x)?;
        let a = layout.params;
        let (h, w) = (a[2] as usize, a[3] as usize);
        if a[7..13] != [1, 1, 1, 1, 0, 0] || a[15] > 4 || resize.output_size != [2 * h, 2 * w] {
            return Ok(None);
        }
        let (pad, mode) = padding.unwrap_or((&[0; 4], P::Constant(0.)));
        let &[left, right, top, bottom] = pad else {
            return Ok(None);
        };
        if pad.iter().any(|&x| !(0..=32).contains(&x)) {
            return Ok(None);
        }
        let width = mode.axis_layout(2 * w, left, right)?.output;
        let height = mode.axis_layout(2 * h, top, bottom)?.output;
        let gpu = &x.gpu;
        let shape = [x.shape[0], a[4] as usize, height, width];
        if gpu.bytes(&shape)? > 4 * 524288 {
            return Ok(None);
        }
        let (kind, fill) = match mode {
            P::Constant(f) => (0, f as f32),
            P::Reflect => (1, 0.),
            P::Replicate => (2, 0.),
            P::Circular => (3, 0.),
        };
        let out = gpu.allocate(&shape)?;
        let count = out.numel() as u32;
        let params = [
            count,
            a[2],
            a[3],
            height as u32,
            width as u32,
            a[1],
            a[4],
            a[15],
            a[16],
            a[18],
            relu as u32,
            matches!(resize.mode, I::Bilinear) as u32,
            top as u32,
            left as u32,
            kind,
            fill.to_bits(),
        ];
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &gpu.0.conv_resize,
                &params,
                &[
                    &x.buffer,
                    &self.weight.buffer,
                    self.bias.as_ref().map_or(&gpu.0.dummy, |b| &b.buffer),
                    &out.buffer,
                ],
                grid(count.div_ceil(128)),
            )
        })?;
        Ok(Some(out))
    }

    fn convolve(&self, x: &GpuTensor, relu: bool) -> Result<GpuTensor> {
        let gpu = &self.weight.gpu;
        let mut layout = self.layout(x)?;
        layout.params[19] = relu as u32;
        let out = gpu.allocate(&layout.output)?;
        let (pipeline, groups) = layout.kernel(&out, self.output_padding.is_some());
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.vision[pipeline],
                &layout.params,
                &[
                    &out.buffer,
                    &x.buffer,
                    &self.weight.buffer,
                    self.bias.as_ref().map_or(&gpu.0.dummy, |b| &b.buffer),
                ],
                grid(groups),
            )?;
            Ok(out)
        })
    }

    /// Seed the raw convolution output, before any activation.
    pub fn backward(&self, input: &GpuTensor, grad_output: &GpuTensor) -> Result<Conv2dGrad> {
        let (dx, dw, db) = self.backward_selected(input, grad_output, true, true, true)?;
        Ok(Conv2dGrad {
            grad_input: dx.unwrap(),
            grad_weight: dw.unwrap(),
            grad_bias: db,
        })
    }

    /// Compute only the requested gradients, e.g. skip the first layer's input.
    pub fn backward_selected(
        &self,
        x: &GpuTensor,
        grad_output: &GpuTensor,
        need_input: bool,
        need_weight: bool,
        need_bias: bool,
    ) -> Result<(Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>)> {
        let layout = self.layout(x)?;
        self.adjoints(
            layout,
            x.shape(),
            &x.buffer,
            None,
            grad_output,
            [need_input, need_weight, need_bias],
        )
    }

    fn adjoints(
        &self,
        mut layout: Layout,
        shape: &[usize],
        x: &Buffer,
        frame: Option<u32>,
        grad_output: &GpuTensor,
        [need_input, need_weight, need_bias]: [bool; 3],
    ) -> Result<(Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>)> {
        let gpu = &self.weight.gpu;
        layout.check_seed(gpu, grad_output)?;
        let grad_input = need_input.then(|| gpu.allocate(shape)).transpose()?;
        let grad_weight = need_weight
            .then(|| gpu.allocate(self.weight.shape()))
            .transpose()?;
        let grad_bias = self
            .bias
            .as_ref()
            .filter(|_| need_bias)
            .map(|v| gpu.allocate(v.shape()))
            .transpose()?;
        let transpose = self.output_padding.is_some();
        layout.params[18] = 0;
        layout.params[19] = if transpose { 2 } else { 0 };
        let p = gpu.uniform(&layout.params);
        gpu.record(|enc| {
            if let Some(dx) = &grad_input {
                let (kernel, groups) = layout.kernel(dx, !transpose);
                gpu.bind(
                    &gpu.0.vision[kernel],
                    &p,
                    &[
                        &dx.buffer,
                        &grad_output.buffer,
                        &self.weight.buffer,
                        &gpu.0.dummy,
                    ],
                    grid(groups),
                )?
                .encode(enc);
            }
            if let Some(dw) = &grad_weight {
                let dy = &*grad_output.buffer;
                let (a, b) = if transpose { (dy, x) } else { (x, dy) };
                if let Some(width) = frame {
                    let mut cfg = layout.params;
                    cfg[17] = width;
                    gpu.dispatch(
                        enc,
                        packed_spike::weight_kernel(gpu, self.rank)?,
                        &cfg,
                        &[&dw.buffer, a, b],
                        grid(elements(dw)),
                    )?;
                } else {
                    let (kernel, groups) = if self.rank == 3 {
                        (13, elements(dw))
                    } else if layout.same3() {
                        (9, elements(dw) / 3)
                    } else {
                        (3, elements(dw))
                    };
                    gpu.bind(&gpu.0.vision[kernel], &p, &[&dw.buffer, a, b], grid(groups))?
                        .encode(enc);
                }
            }
            if let Some(db) = &grad_bias {
                gpu.bind(
                    &gpu.0.vision[4],
                    &p,
                    &[&db.buffer, &grad_output.buffer],
                    grid(elements(db)),
                )?
                .encode(enc);
            }
            Ok((grad_input, grad_weight, grad_bias))
        })
    }
}

fn span(
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Result<usize> {
    let padded = padding.checked_mul(2).and_then(|v| input.checked_add(v));
    let field = kernel
        .checked_sub(1)
        .and_then(|v| v.checked_mul(dilation))
        .and_then(|v| v.checked_add(1));
    let limit = i32::MAX as usize;
    match (padded, field) {
        (Some(p), Some(f))
            if p >= f
                && p <= limit
                && (1..=limit).contains(&stride)
                && (1..=limit).contains(&dilation) =>
        {
            Ok((p - f) / stride + 1)
        }
        _ => Err(Error::InvalidShape(
            "invalid or oversized GPU window, stride, dilation or padding".into(),
        )),
    }
}

fn transposed_span(n: usize, k: usize, s: usize, p: usize, d: usize, op: usize) -> Result<usize> {
    if [k, s, p, d, op].into_iter().any(|x| x > i32::MAX as usize) {
        return Err(invalid("transposed window exceeds GPU indexing range"));
    }
    let padded = (n - 1) as u64 * s as u64 + (k - 1) as u64 * d as u64 + op as u64 + 1;
    if padded > i32::MAX as u64 || padded <= 2 * p as u64 {
        return Err(Error::InvalidShape(
            "invalid transposed convolution output size".into(),
        ));
    }
    Ok(padded as usize - 2 * p)
}

pub(crate) fn normalize_conv(c: &ConvNdConfig) -> Result<(Conv2dConfig, Option<[usize; 2]>)> {
    if !c.transposed && c.output_padding.iter().any(|&n| n != 0) {
        return Err(invalid("output padding requires a transposed convolution"));
    }
    let rank = c.kernel_size.len();
    let expand = |v: &[usize], neutral: usize| match v {
        [x] if rank == 1 => Ok([neutral, *x]),
        [y, x] if rank == 2 => Ok([*y, *x]),
        [_, y, x] if rank == 3 => Ok([*y, *x]),
        _ => Err(invalid("expected one to three matching spatial axes")),
    };
    let output_padding = expand(&c.output_padding, 0)?;
    if c.stride.len() != rank
        || c.dilation.len() != rank
        || c.kernel_size.contains(&0)
        || c.stride.contains(&0)
        || c.dilation.contains(&0)
        || (0..rank)
            .any(|i| c.output_padding[i] >= c.stride[i] && c.output_padding[i] >= c.dilation[i])
    {
        return Err(invalid("invalid convolution window or output padding"));
    }
    Ok((
        Conv2dConfig {
            in_channels: c.in_channels,
            out_channels: c.out_channels,
            groups: c.groups,
            bias: c.bias,
            kernel_size: expand(&c.kernel_size, 1)?,
            stride: expand(&c.stride, 1)?,
            padding: expand(&c.padding, 0)?,
            dilation: expand(&c.dilation, 1)?,
        },
        c.transposed.then_some(output_padding),
    ))
}

pub(crate) struct Layout {
    pub(crate) params: [u32; 26],
    pub(crate) output: Vec<usize>,
}

impl Layout {
    pub(crate) fn new(
        gpu: &Gpu,
        input: &[usize],
        c: Conv2dConfig,
        adaptive: Option<[usize; 2]>,
        kind: usize,
        output_padding: Option<[usize; 2]>,
        volume: Option<&ConvNdConfig>,
    ) -> Result<Self> {
        let (n, channels, depth, h, w) = match *input {
            [batch, ch, z, h, w] if volume.is_some() => (batch, ch, z, h, w),
            [ch, z, h, w] if volume.is_some() => (1, ch, z, h, w),
            [batch, ch, h, w] => (batch, ch, 1, h, w),
            [ch, h, w] => (1, ch, 1, h, w),
            _ => return Err(Error::InvalidShape("expected CHW or NCHW input".into())),
        };
        let [kh, kw] = c.kernel_size;
        let [sy, sx] = c.stride;
        let [py, px] = c.padding;
        let [dy, dx] = c.dilation;
        let [rows, cols] = match (adaptive, output_padding) {
            (Some([r, s]), _) => {
                if r == 0 || s == 0 || r > u32::MAX as usize / h || s > u32::MAX as usize / w {
                    return Err(Error::InvalidShape(
                        "invalid or oversized adaptive pooling grid".into(),
                    ));
                }
                [r, s]
            }
            (_, Some([ay, ax])) => [
                transposed_span(h, kh, sy, py, dy, ay)?,
                transposed_span(w, kw, sx, px, dx, ax)?,
            ],
            _ => [span(h, kh, sy, py, dy)?, span(w, kw, sx, px, dx)?],
        };
        let mut output = vec![c.out_channels, rows, cols];
        if input.len() == 4 + usize::from(volume.is_some()) {
            output.insert(0, n);
        }
        let mut params = [
            n,
            channels,
            h,
            w,
            c.out_channels,
            rows,
            cols,
            kh,
            kw,
            sy,
            sx,
            py,
            px,
            dy,
            dx,
            channels / c.groups,
            c.out_channels / c.groups,
            c.groups,
            c.bias as usize,
            kind,
            0,
            0,
            0,
            1,
            0,
            1,
        ]
        .map(|v| v as u32);
        if let Some(nd) = volume {
            let (k, s, p, d) = (
                nd.kernel_size[0],
                nd.stride[0],
                nd.padding[0],
                nd.dilation[0],
            );
            let planes = if nd.transposed {
                transposed_span(depth, k, s, p, d, nd.output_padding[0])?
            } else {
                span(depth, k, s, p, d)?
            };
            output.insert(output.len() - 2, planes);
            gpu.bytes(&output)?;
            params[2] = (depth * h) as u32;
            params[5] = (planes * rows) as u32;
            params[7] = (k * kh) as u32;
            params[20..].copy_from_slice(&[h, rows, kh, s, p, d].map(|v| v as u32));
        } else {
            gpu.bytes(&output)?;
        }
        // Transposition swaps the two grids. All three kernels share this convention.
        if output_padding.is_some() {
            params.swap(1, 4);
            params.swap(2, 5);
            params.swap(3, 6);
            params.swap(15, 16);
            params.swap(20, 21);
        }
        Ok(Self { params, output })
    }

    fn same3(&self) -> bool {
        self.params[7..15] == [3, 3, 1, 1, 1, 1, 1, 1]
    }

    fn kernel(&self, out: &GpuTensor, transpose: bool) -> (usize, u32) {
        let p = &self.params;
        if p[20] != 0 {
            return (if transpose { 12 } else { 11 }, elements(out).div_ceil(128));
        }
        let (inputs, filters, h, w) = if transpose {
            (p[16], p[15], p[2], p[3])
        } else {
            (p[15], p[16], p[5], p[6])
        };
        let pixels = h * w;
        let point = p[7..13] == [1, 1, 1, 1, 0, 0] && pixels >= 32 && filters.is_multiple_of(4);
        if point && pixels.is_multiple_of(4) && inputs.is_multiple_of(4) {
            (
                if transpose { 16 } else { 15 },
                elements(out).div_ceil(16 * 128),
            )
        } else if point && !transpose {
            (14, elements(out).div_ceil(4 * 128))
        } else if self.same3() && w.is_multiple_of(4) && inputs == 1 {
            (
                if transpose { 18 } else { 17 },
                elements(out).div_ceil(4 * 128),
            )
        } else if self.same3()
            && filters.is_multiple_of(16)
            && w.is_multiple_of(4)
            && pixels.is_multiple_of(64)
        {
            (if transpose { 8 } else { 7 }, elements(out) / 1024)
        } else if transpose {
            (2, elements(out).div_ceil(128))
        } else if filters >= 8 && pixels >= 16 {
            (1, p[0] * p[17] * filters.div_ceil(16) * pixels.div_ceil(32))
        } else {
            (0, elements(out).div_ceil(128))
        }
    }
    fn check_seed(&self, gpu: &Gpu, dy: &GpuTensor) -> Result<()> {
        gpu.check(dy)?;
        if dy.shape() != self.output {
            return Err(Error::InvalidShape(
                "output gradient must match forward output".into(),
            ));
        }
        Ok(())
    }
}

fn grid(groups: u32) -> [u32; 2] {
    [groups.min(65535), groups.div_ceil(65535)]
}
fn elements(t: &GpuTensor) -> u32 {
    (t.buffer.size() / 4) as u32
}

impl Gpu {
    fn conv_layer(
        &self,
        w: &GpuTensor,
        b: Option<&GpuTensor>,
        config: Conv2dConfig,
    ) -> Result<GpuConv2d> {
        self.check(w)?;
        Ok(GpuConv2d {
            config,
            rank: 2,
            nd: None,
            output_padding: None,
            weight: w.clone(),
            bias: b.cloned(),
        })
    }

    pub fn conv2d(
        &self,
        x: &GpuTensor,
        w: &GpuTensor,
        b: Option<&GpuTensor>,
        config: Conv2dConfig,
    ) -> Result<GpuTensor> {
        self.conv_layer(w, b, config)?.forward(x)
    }

    pub fn conv2d_relu(
        &self,
        x: &GpuTensor,
        w: &GpuTensor,
        b: Option<&GpuTensor>,
        config: Conv2dConfig,
    ) -> Result<GpuTensor> {
        self.conv_layer(w, b, config)?.forward_relu(x)
    }

    /// Input, OIHW weight and optional bias gradients, with one queue submission.
    pub fn conv2d_backward(
        &self,
        x: &GpuTensor,
        w: &GpuTensor,
        b: Option<&GpuTensor>,
        config: Conv2dConfig,
        grad_output: &GpuTensor,
    ) -> Result<Conv2dGrad> {
        self.conv_layer(w, b, config)?.backward(x, grad_output)
    }
    pub fn max_pool2d(
        &self,
        x: &GpuTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> Result<GpuTensor> {
        self.pool2d_run(x, Pool::window(kernel, stride, padding, 1)?, None)
    }

    pub fn max_pool2d_backward(
        &self,
        x: &GpuTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dy: &GpuTensor,
    ) -> Result<GpuTensor> {
        self.pool2d_run(x, Pool::window(kernel, stride, padding, 1)?, Some(dy))
    }

    pub fn avg_pool2d(
        &self,
        x: &GpuTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        count_include_pad: bool,
    ) -> Result<GpuTensor> {
        self.pool2d_run(
            x,
            Pool::window(kernel, stride, padding, 2 * count_include_pad as usize)?,
            None,
        )
    }

    pub fn avg_pool2d_backward(
        &self,
        x: &GpuTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        count_include_pad: bool,
        dy: &GpuTensor,
    ) -> Result<GpuTensor> {
        self.pool2d_run(
            x,
            Pool::window(kernel, stride, padding, 2 * count_include_pad as usize)?,
            Some(dy),
        )
    }

    pub fn adaptive_avg_pool2d(&self, x: &GpuTensor, output: [usize; 2]) -> Result<GpuTensor> {
        self.pool2d_run(x, Pool::adaptive(output, false), None)
    }

    pub fn adaptive_max_pool2d(&self, x: &GpuTensor, output: [usize; 2]) -> Result<GpuTensor> {
        self.pool2d_run(x, Pool::adaptive(output, true), None)
    }

    pub fn adaptive_avg_pool2d_backward(
        &self,
        x: &GpuTensor,
        output: [usize; 2],
        dy: &GpuTensor,
    ) -> Result<GpuTensor> {
        self.pool2d_run(x, Pool::adaptive(output, false), Some(dy))
    }

    pub fn adaptive_max_pool2d_backward(
        &self,
        x: &GpuTensor,
        output: [usize; 2],
        dy: &GpuTensor,
    ) -> Result<GpuTensor> {
        self.pool2d_run(x, Pool::adaptive(output, true), Some(dy))
    }

    fn pool2d_run(&self, x: &GpuTensor, op: Pool, dy: Option<&GpuTensor>) -> Result<GpuTensor> {
        self.check(x)?;
        let channels = x
            .shape()
            .iter()
            .rev()
            .nth(2)
            .copied()
            .ok_or_else(|| Error::InvalidShape("pooling expects CHW or NCHW input".into()))?;
        let c = Conv2dConfig {
            in_channels: channels,
            out_channels: channels,
            bias: false,
            kernel_size: op.kernel,
            stride: op.stride,
            padding: op.padding,
            ..Default::default()
        };
        let mut layout = Layout::new(&x.gpu, x.shape(), c, op.adaptive, op.kind, None, None)?;
        if let Some(dy) = dy {
            layout.check_seed(self, dy)?;
        }
        let out = self.allocate(if dy.is_some() {
            x.shape()
        } else {
            &layout.output
        })?;
        let partition = op.adaptive.is_none()
            && op.kernel == [2; 2]
            && op.stride == [2; 2]
            && op.padding == [0; 2]
            && layout.params[2].is_multiple_of(2)
            && layout.params[3].is_multiple_of(2);
        let save_indices = op.kind & 1 != 0 && dy.is_some();
        if save_indices {
            layout.params[19] |= 8;
        }
        let p = self.uniform(&layout.params);
        self.record(|enc| {
            let forward = |enc: &mut CommandEncoder, dest: &GpuTensor| -> Result<()> {
                self.bind(
                    &self.0.vision[if partition { 19 } else { 5 }],
                    &p,
                    &[&dest.buffer, &x.buffer],
                    grid(elements(dest).div_ceil(128)),
                )?
                .encode(enc);
                Ok(())
            };
            if let Some(dy) = dy {
                if partition {
                    self.bind(
                        &self.0.vision[10],
                        &p,
                        &[&out.buffer, &x.buffer, &dy.buffer],
                        grid(elements(dy).div_ceil(128)),
                    )?
                    .encode(enc);
                    return Ok(out);
                }
                // Resolve every maximum once, then gather overlapping windows.
                let winners;
                let src = if save_indices {
                    winners = self.allocate(&layout.output)?;
                    forward(enc, &winners)?;
                    &winners
                } else {
                    x
                };
                self.bind(
                    &self.0.vision[6],
                    &p,
                    &[&out.buffer, &src.buffer, &dy.buffer],
                    grid(elements(&out).div_ceil(128)),
                )?
                .encode(enc);
            } else {
                forward(enc, &out)?;
            }
            Ok(out)
        })
    }
}

struct Pool {
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    adaptive: Option<[usize; 2]>,
    kind: usize,
}
impl Pool {
    fn window(
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        kind: usize,
    ) -> Result<Self> {
        MaxPool2d::new(kernel, stride, padding)?;
        if kernel[0]
            .checked_mul(kernel[1])
            .is_none_or(|v| v > u32::MAX as usize)
        {
            return Err(invalid("pooling kernel exceeds GPU indexing range"));
        }
        Ok(Self {
            kernel,
            stride,
            padding,
            adaptive: None,
            kind,
        })
    }
    fn adaptive(output: [usize; 2], maximum: bool) -> Self {
        Self {
            kernel: [1; 2],
            stride: [1; 2],
            padding: [0; 2],
            adaptive: Some(output),
            kind: 4 + maximum as usize,
        }
    }
}
