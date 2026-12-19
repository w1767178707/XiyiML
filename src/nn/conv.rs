use super::{Module, checked_elements};
mod average_pool;
mod direct;
mod tiled;
use crate::{Error, Result, Tensor, random::Rng};
pub(super) use direct::{Span, three_tap_row, three_tap_weight_row};

/// NCHW convolution, including grouped and dilated convolution.
#[derive(Clone, Copy, Debug)]
pub struct Conv2dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
    pub bias: bool,
}

impl Default for Conv2dConfig {
    fn default() -> Self {
        Self {
            in_channels: 1,
            out_channels: 1,
            kernel_size: [3, 3],
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
            bias: true,
        }
    }
}

#[derive(Debug)]
pub struct Conv2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    config: Conv2dConfig,
}

impl Conv2d {
    fn validate_config(c: Conv2dConfig) -> Result<()> {
        if c.in_channels == 0
            || c.out_channels == 0
            || c.groups == 0
            || !c.in_channels.is_multiple_of(c.groups)
            || !c.out_channels.is_multiple_of(c.groups)
            || c.kernel_size.contains(&0)
            || c.stride.contains(&0)
            || c.dilation.contains(&0)
        {
            return Err(Error::InvalidArgument(
                "invalid convolution dimensions, stride, dilation, or groups".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn from_weights(
        config: Conv2dConfig,
        weight: Tensor,
        bias: Option<Tensor>,
    ) -> Result<Self> {
        Self::validate_config(config)?;
        let c = config;
        let [h, w] = c.kernel_size;
        if weight.shape_ref() != [c.out_channels, c.in_channels / c.groups, h, w]
            || !matches!(weight.dtype(), crate::DType::F32 | crate::DType::F64)
            || bias.is_some() != c.bias
            || bias.as_ref().is_some_and(|b| {
                b.shape_ref() != [c.out_channels] || b.dtype() != weight.dtype() || !b.all_finite()
            })
            || !weight.all_finite()
        {
            return Err(Error::Format(
                "expected finite, compatible convolution weights".into(),
            ));
        }
        Ok(Self {
            weight,
            bias,
            config,
        })
    }

    /// PyTorch-compatible uniform initialization, weight layout `[out, in/groups, kh, kw]`.
    pub fn new(config: Conv2dConfig, rng: &mut Rng) -> Result<Self> {
        Self::validate_config(config)?;
        let c = config;
        let fan_in = (c.in_channels / c.groups)
            .checked_mul(c.kernel_size[0])
            .and_then(|n| n.checked_mul(c.kernel_size[1]))
            .ok_or_else(|| Error::InvalidShape("convolution size overflows".into()))?;
        let count = checked_elements(&[fan_in, c.out_channels])?;
        let scale = 1.0 / (fan_in as f64).sqrt();
        let weight = Tensor::parameter(
            (0..count)
                .map(|_| (2.0 * rng.uniform() - 1.0) * scale)
                .collect(),
            vec![
                c.out_channels,
                c.in_channels / c.groups,
                c.kernel_size[0],
                c.kernel_size[1],
            ],
        )?;
        let bias = if c.bias {
            Some(Tensor::parameter(
                (0..c.out_channels)
                    .map(|_| (2.0 * rng.uniform() - 1.0) * scale)
                    .collect(),
                vec![c.out_channels],
            )?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            config,
        })
    }

    pub fn config(&self) -> Conv2dConfig {
        self.config
    }
    pub(super) fn with_fused_parameters(&self, weight: Tensor, bias: Tensor) -> Self {
        Self {
            weight,
            bias: Some(bias),
            config: Conv2dConfig {
                bias: true,
                ..self.config
            },
        }
    }
}

impl Module for Conv2d {
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        Self {
            weight: state.get("weight")?.clone(),
            bias: self
                .bias
                .as_ref()
                .map(|_| state.get("bias").cloned())
                .transpose()?,
            config: self.config,
        }
        .forward(input)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let mut operands = vec![input, &self.weight];
        operands.extend(self.bias.as_ref());
        if let Some(dtype) = crate::amp::lower_precision(&operands) {
            let cast = Self {
                weight: self.weight.to_dtype(dtype)?,
                bias: self.bias.as_ref().map(|b| b.to_dtype(dtype)).transpose()?,
                config: self.config,
            };
            return crate::amp::disabled(|| cast.forward(&input.to_dtype(dtype)?));
        }
        let _profile = crate::profiler::record_operation("nn::conv2d", &[input, &self.weight]);
        if !input.dtype().is_floating()
            || input.dtype() != self.weight.dtype()
            || self
                .bias
                .as_ref()
                .is_some_and(|bias| bias.dtype() != input.dtype())
        {
            return Err(Error::InvalidArgument(
                "convolution input, weight, and bias must have the same floating dtype".into(),
            ));
        }
        let shape = input.shape();
        let c = self.config;
        if shape.len() != 4 || shape[1] != c.in_channels {
            return Err(Error::InvalidShape(
                "convolution expects NCHW with matching input channels".into(),
            ));
        }
        let [n, _, h, w] = [shape[0], shape[1], shape[2], shape[3]];
        let oh = output_size(
            h,
            c.kernel_size[0],
            c.stride[0],
            c.padding[0],
            c.dilation[0],
        )?;
        let ow = output_size(
            w,
            c.kernel_size[1],
            c.stride[1],
            c.padding[1],
            c.dilation[1],
        )?;
        forward_rows(
            input,
            &self.weight,
            self.bias.as_ref(),
            c,
            [n, h, w],
            [oh, ow],
        )
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, x)| x)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = vec![("weight".into(), self.weight.clone())];
        if let Some(bias) = &self.bias {
            params.push(("bias".into(), bias.clone()));
        }
        params
    }
}

pub(super) fn forward_rows(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    c: Conv2dConfig,
    [n, h, w]: [usize; 3],
    [oh, ow]: [usize; 2],
) -> Result<Tensor> {
    // Conv1d is a single image row. Keep the original rank in outputs and graph VJPs.
    let offset = usize::from(input.ndim() == 3);
    let shape = weight.shape_ref();
    if shape.get(..2) != Some(&[c.out_channels, c.in_channels / c.groups])
        || shape.get(2..) != Some(&c.kernel_size[offset..])
        || bias.is_some_and(|b| b.shape_ref() != [c.out_channels])
    {
        return Err(Error::InvalidShape(
            "convolution parameters disagree with configured dimensions".into(),
        ));
    }
    let mut output_shape = vec![n, c.out_channels];
    output_shape.extend_from_slice(&[oh, ow][offset..]);
    let count = checked_elements(&output_shape)?;
    let biases = bias.map(Tensor::data);
    let track = crate::is_grad_enabled()
        && (input.requires_grad()
            || weight.requires_grad()
            || bias.is_some_and(Tensor::requires_grad));
    if !track && input.dtype() == crate::DType::F32 && count > 0 {
        let pointwise = c.kernel_size == [1, 1] && c.padding == [0, 0] && c.stride == [1, 1];
        let depthwise = c.groups == c.in_channels
            && c.kernel_size[1] == 3
            && c.stride == [1, 1]
            && c.dilation == [1, 1]
            && c.padding[1] <= 1
            && w >= 3;
        if pointwise || depthwise {
            let weights = weight.data();
            let b = biases.as_deref();
            let y = input.with_f32_data(|x| {
                if pointwise {
                    tiled::pointwise(x, &weights, b, c, oh * ow, count)
                } else {
                    direct::depthwise(x, &weights, b, c, [h, w], [oh, ow], count)
                }
            });
            return Tensor::from_f32_values(y, output_shape);
        }
    }
    let kernel = direct::ConvRows::new(c, [n, h, w], [oh, ow]);
    let run = |x: &[f64], weights: &[f64]| -> Result<_> {
        // Explicit padding is equivalent to skipped taps for finite weights,
        // except when adding zero would change a negative zero bias.
        let plan = tiled::Layout::new(c, [n, h, w], [oh, ow]).filter(|_| {
            tiled::finite(weights)
                && !biases
                    .as_ref()
                    .is_some_and(|b| b.iter().any(|v| v.to_bits() == (-0f64).to_bits()))
        });
        let output = if let Some(layout) = plan {
            layout.forward(x, weights, biases.as_deref(), output_shape, input.dtype())?
        } else {
            let mut output = vec![0.0; count];
            if !output.is_empty()
                && let Some(bias) = &biases
            {
                for (plane, values) in output.chunks_exact_mut(oh * ow).enumerate() {
                    values.fill(bias[plane % c.out_channels]);
                }
            }
            kernel.forward(x, weights, &mut output);
            Tensor::new_with_dtype(output, output_shape, input.dtype())?
        };
        Ok((output, plan))
    };
    if !track {
        return input
            .with_f64_data(|x| weight.with_f64_data(|w| run(x, w)))
            .map(|(output, _)| output);
    }
    let x = input.data();
    let weights = weight.data();
    let (output, plan) = run(&x, &weights)?;
    let has_bias = bias.is_some();
    let graph_input = input.clone();
    let graph_weight = weight.clone();
    let mut graph_config = super::ConvNdConfig::new(
        c.in_channels,
        c.out_channels,
        c.kernel_size[offset..].to_vec(),
    );
    graph_config.stride = c.stride[offset..].to_vec();
    graph_config.padding = c.padding[offset..].to_vec();
    graph_config.dilation = c.dilation[offset..].to_vec();
    graph_config.groups = c.groups;
    let mut parents = vec![input.clone(), weight.clone()];
    if let Some(bias) = bias {
        parents.push(bias.clone());
    }
    let needs = [
        input.requires_grad(),
        weight.requires_grad(),
        bias.is_some_and(Tensor::requires_grad),
    ];
    Ok(output.with_optional_vjp(
        parents,
        move |gradient| {
            let mut gx = needs[0].then(|| vec![0.0; x.len()]);
            let mut gw = needs[1].then(|| vec![0.0; weights.len()]);
            let mut dx = gx.as_deref_mut();
            let mut dw = gw.as_deref_mut();
            if let Some(layout) = plan {
                if let Some(buf) = dx.as_deref_mut()
                    && layout.grad_input(gradient, &weights, buf)
                {
                    dx = None;
                }
                if let Some(buf) = dw.as_deref_mut()
                    && layout.grad_weight(&x, gradient, buf)
                {
                    dw = None;
                }
            }
            kernel.backward(&x, &weights, gradient, dx, dw);
            let mut result = vec![gx, gw];
            if has_bias {
                result.push(needs[2].then(|| {
                    let mut gb = vec![0.0; c.out_channels];
                    if !gradient.is_empty() {
                        tiled::grad_bias(gradient, &mut gb, oh * ow);
                    }
                    gb
                }));
            }
            Ok(result)
        },
        move |g| {
            Ok(super::spatial::convolution_graph_vjp(
                &graph_input,
                &graph_weight,
                g,
                &graph_config,
                has_bias,
            )?
            .into_iter()
            .map(Some)
            .collect())
        },
    ))
}

/// CHW or NCHW maximum pooling. Equal maxima send their gradient to the first occurrence.
#[derive(Clone, Copy, Debug)]
pub struct MaxPool2d {
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
}
impl MaxPool2d {
    pub fn pool_config(&self) -> ([usize; 2], [usize; 2], [usize; 2]) {
        (self.kernel, self.stride, self.padding)
    }

    fn pooled_f32(value: f32) -> f32 {
        if value.is_nan() {
            f32::from_bits(value.to_bits() | 0x0040_0000)
        } else {
            value
        }
    }
    pub fn new(kernel: [usize; 2], stride: [usize; 2], padding: [usize; 2]) -> Result<Self> {
        validate_pool(kernel, stride, padding)?;
        Ok(Self {
            kernel,
            stride,
            padding,
        })
    }
    /// Return values and flattened spatial indices within each input channel.
    pub fn forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        let (windows, selected) = self.selections(input)?;
        let shape = windows.output_shape;
        let indices = selected
            .iter()
            .map(|&i| (i % (windows.height * windows.width)) as i64)
            .collect();
        Ok((
            input.take_map_with_f32(selected, shape.clone(), Self::pooled_f32)?,
            Tensor::from_i64(indices, shape)?,
        ))
    }
    fn selections(&self, input: &Tensor) -> Result<(PoolWindows, Vec<usize>)> {
        let windows = PoolWindows::new(input, self.kernel, self.stride, self.padding)?;
        let selected =
            match input.dtype() {
                crate::DType::I64 => windows.maxima(&input.data_i64()?, |a, b| a > b, |i, _| i)?,
                crate::DType::F32 => input
                    .with_f32_data(|x| windows.maxima(x, |a, b| (a > b) | a.is_nan(), |i, _| i))?,
                _ => input
                    .with_f64_data(|x| windows.maxima(x, |a, b| (a > b) | a.is_nan(), |i, _| i))?,
            };
        Ok((windows, selected))
    }
}
impl Module for MaxPool2d {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if matches!(input.dtype(), crate::DType::F32 | crate::DType::F64)
            && (!crate::is_grad_enabled() || !input.requires_grad())
        {
            let windows = PoolWindows::new(input, self.kernel, self.stride, self.padding)?;
            if input.dtype() == crate::DType::F32 {
                let values = input.with_f32_data(|x| {
                    windows.maxima(x, |a, b| (a > b) | a.is_nan(), |_, v| Self::pooled_f32(v))
                })?;
                return Tensor::from_f32_values(values, windows.output_shape);
            }
            let values = input
                .with_f64_data(|x| windows.maxima(x, |a, b| (a > b) | a.is_nan(), |_, v| v))?;
            return Tensor::new_with_dtype(values, windows.output_shape, input.dtype());
        }
        let (windows, selected) = self.selections(input)?;
        input.take_map_with_f32(selected, windows.output_shape, Self::pooled_f32)
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(input)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

/// CHW or NCHW average pooling. Padding contributes to the divisor by default.
#[derive(Clone, Copy, Debug)]
pub struct AvgPool2d {
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    count_include_pad: bool,
}
impl AvgPool2d {
    pub fn pool_config(&self) -> ([usize; 2], [usize; 2], [usize; 2], bool) {
        (
            self.kernel,
            self.stride,
            self.padding,
            self.count_include_pad,
        )
    }

    pub fn new(kernel: [usize; 2], stride: [usize; 2], padding: [usize; 2]) -> Result<Self> {
        validate_pool(kernel, stride, padding)?;
        Ok(Self {
            kernel,
            stride,
            padding,
            count_include_pad: true,
        })
    }
    pub fn count_include_pad(mut self, include: bool) -> Self {
        self.count_include_pad = include;
        self
    }
}
impl Module for AvgPool2d {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let windows = PoolWindows::new(input, self.kernel, self.stride, self.padding)?;
        windows.average(input, self.count_include_pad)
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(input)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

struct PoolWindows {
    height: usize,
    width: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    output_width: usize,
    output_height: usize,
    count: usize,
    output_shape: Vec<usize>,
}

impl PoolWindows {
    fn new(
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> Result<Self> {
        let mut shape = input.shape();
        let rank = shape.len();
        if !(3..=4).contains(&rank) {
            return Err(Error::InvalidShape(
                "pooling expects CHW or NCHW input".into(),
            ));
        }
        let height = shape[rank - 2];
        let width = shape[rank - 1];
        let oh = output_size(height, kernel[0], stride[0], padding[0], 1)?;
        let ow = output_size(width, kernel[1], stride[1], padding[1], 1)?;
        shape[rank - 2] = oh;
        shape[rank - 1] = ow;
        Ok(Self {
            height,
            width,
            kernel,
            stride,
            padding,
            output_width: ow,
            output_height: oh,
            count: checked_elements(&shape)?,
            output_shape: shape,
        })
    }

    fn ranges(&self, axis: usize, size: usize, out: usize) -> Result<Vec<std::ops::Range<usize>>> {
        (0..out)
            .map(|i| {
                let start = i * self.stride[axis];
                let first = start.saturating_sub(self.padding[axis]);
                let end = (start + self.kernel[axis])
                    .saturating_sub(self.padding[axis])
                    .min(size);
                if end <= first {
                    return Err(Error::InvalidShape(
                        "pooling window contains no input elements".into(),
                    ));
                }
                Ok(first..end)
            })
            .collect()
    }

    fn maxima<T: Copy, U: Copy + Default>(
        &self,
        x: &[T],
        better: impl Fn(T, T) -> bool,
        emit: impl Fn(usize, T) -> U,
    ) -> Result<Vec<U>> {
        if self.count == 0 {
            return Ok(Vec::new());
        }
        // In a common non-padded 2x2 downsampling, each adjacent pair is a
        // complete horizontal window. Read both rows in pairs and retain the
        // same selection order, including ties and NaNs.
        if self.kernel == [2, 2] && self.padding == [0, 0] && self.stride[1] == 2 {
            let mut result = vec![U::default(); self.count];
            let size = self.height * self.width;
            for (p, (plane, block)) in x
                .chunks_exact(size)
                .zip(result.chunks_exact_mut(self.output_height * self.output_width))
                .enumerate()
            {
                for (oy, out) in block.chunks_exact_mut(self.output_width).enumerate() {
                    let row = oy * self.stride[0] * self.width;
                    let top = &plane[row..row + self.width];
                    let bottom = &plane[row + self.width..row + 2 * self.width];
                    let (top, _) = top.as_chunks::<2>();
                    let (bottom, _) = bottom.as_chunks::<2>();
                    for (ox, ((a, b), dst)) in top.iter().zip(bottom).zip(out).enumerate() {
                        let mut index = 0;
                        let mut best = a[0];
                        for (offset, value) in
                            [(1, a[1]), (self.width, b[0]), (self.width + 1, b[1])]
                        {
                            if better(value, best) {
                                best = value;
                                index = offset;
                            }
                        }
                        *dst = emit(p * size + row + ox * 2 + index, best);
                    }
                }
            }
            return Ok(result);
        }
        let ys = self.ranges(0, self.height, self.output_height)?;
        let xs = self.ranges(1, self.width, self.output_width)?;
        let plane_size = self.height * self.width;
        let mut result = Vec::with_capacity(self.count);
        for (p, plane) in x.chunks_exact(plane_size).enumerate() {
            for yr in &ys {
                for xr in &xs {
                    let mut index = yr.start * self.width + xr.start;
                    let mut best = plane[index];
                    for y in yr.clone() {
                        let start = y * self.width + xr.start;
                        let slice = &plane[start..start + xr.len()];
                        for (j, &value) in slice.iter().enumerate() {
                            if better(value, best) {
                                index = start + j;
                                best = value;
                            }
                        }
                    }
                    result.push(emit(p * plane_size + index, best));
                }
            }
        }
        Ok(result)
    }
}

fn validate_pool(kernel: [usize; 2], stride: [usize; 2], padding: [usize; 2]) -> Result<()> {
    if kernel.contains(&0)
        || stride.contains(&0)
        || padding[0] > kernel[0] / 2
        || padding[1] > kernel[1] / 2
    {
        return Err(Error::InvalidArgument(
            "pooling needs positive kernel/stride and padding at most half the kernel".into(),
        ));
    }
    Ok(())
}

fn output_size(
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Result<usize> {
    let effective = kernel
        .checked_sub(1)
        .and_then(|n| n.checked_mul(dilation))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| Error::InvalidShape("effective kernel overflows".into()))?;
    let padded = padding
        .checked_mul(2)
        .and_then(|p| input.checked_add(p))
        .ok_or_else(|| Error::InvalidShape("padded input size overflows".into()))?;
    if padded < effective {
        return Err(Error::InvalidShape(
            "kernel is larger than padded input".into(),
        ));
    }
    Ok((padded - effective) / stride + 1)
}
