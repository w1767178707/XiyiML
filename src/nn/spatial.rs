//! Dimension-independent spatial kernels (one, two, or three spatial axes).
use super::{Module, checked_elements};
use crate::{Error, Result, Tensor, random::Rng};
mod convolution;
pub(super) mod pooling;

#[derive(Clone, Debug)]
pub struct ConvNdConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: Vec<usize>,
    pub stride: Vec<usize>,
    pub padding: Vec<usize>,
    pub dilation: Vec<usize>,
    pub groups: usize,
    pub bias: bool,
    pub output_padding: Vec<usize>,
    pub transposed: bool,
}
impl ConvNdConfig {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: impl Into<Vec<usize>>,
    ) -> Self {
        let kernel_size = kernel_size.into();
        let d = kernel_size.len();
        Self {
            in_channels,
            out_channels,
            kernel_size,
            stride: vec![1; d],
            padding: vec![0; d],
            dilation: vec![1; d],
            groups: 1,
            bias: true,
            output_padding: vec![0; d],
            transposed: false,
        }
    }
    fn validate(&self) -> Result<()> {
        let d = self.kernel_size.len();
        if !(1..=3).contains(&d)
            || self.in_channels == 0
            || self.out_channels == 0
            || self.groups == 0
            || !self.in_channels.is_multiple_of(self.groups)
            || !self.out_channels.is_multiple_of(self.groups)
            || self.stride.len() != d
            || self.padding.len() != d
            || self.dilation.len() != d
            || self.output_padding.len() != d
            || self.kernel_size.contains(&0)
            || self.stride.contains(&0)
            || self.dilation.contains(&0)
        {
            return Err(Error::InvalidArgument(
                "invalid ND convolution configuration".into(),
            ));
        }
        if !self.transposed && self.output_padding.iter().any(|&n| n != 0) {
            return Err(Error::InvalidArgument(
                "output padding requires a transposed convolution".into(),
            ));
        }
        for a in 0..d {
            if self.output_padding[a] >= self.stride[a]
                && self.output_padding[a] >= self.dilation[a]
            {
                return Err(Error::InvalidArgument(
                    "output padding must be less than stride or dilation".into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct ConvNd {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    config: ConvNdConfig,
}
impl ConvNd {
    /// Reuse the spatial kernel with explicit graph-connected parameters.
    pub(super) fn from_tensors(
        config: ConvNdConfig,
        weight: Tensor,
        bias: Option<Tensor>,
    ) -> Result<Self> {
        config.validate()?;
        let mut expected = if config.transposed {
            vec![config.in_channels, config.out_channels / config.groups]
        } else {
            vec![config.out_channels, config.in_channels / config.groups]
        };
        expected.extend(&config.kernel_size);
        if weight.shape() != expected
            || config.bias != bias.is_some()
            || bias
                .as_ref()
                .is_some_and(|b| b.shape() != [config.out_channels])
        {
            return Err(Error::InvalidShape(
                "explicit convolution parameters do not match configuration".into(),
            ));
        }
        Ok(Self {
            weight,
            bias,
            config,
        })
    }
    pub fn new(config: ConvNdConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let c = &config;
        let mut shape = if c.transposed {
            vec![c.in_channels, c.out_channels / c.groups]
        } else {
            vec![c.out_channels, c.in_channels / c.groups]
        };
        shape.extend(&c.kernel_size);
        let count = checked_elements(&shape)?;
        let fan_in = checked_elements(&shape[1..])?;
        let bound = 1.0 / (fan_in as f64).sqrt();
        Ok(Self {
            weight: Tensor::parameter(
                (0..count)
                    .map(|_| (rng.uniform() * 2.0 - 1.0) * bound)
                    .collect(),
                shape,
            )?,
            bias: if c.bias {
                Some(Tensor::parameter(
                    (0..c.out_channels)
                        .map(|_| (rng.uniform() * 2.0 - 1.0) * bound)
                        .collect(),
                    vec![c.out_channels],
                )?)
            } else {
                None
            },
            config,
        })
    }
    pub fn config(&self) -> &ConvNdConfig {
        &self.config
    }
}
impl Module for ConvNd {
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        let weight = state.get("weight")?.clone();
        let bias = self
            .bias
            .as_ref()
            .map(|_| state.get("bias").cloned())
            .transpose()?;
        Self::from_tensors(self.config.clone(), weight, bias)?.forward(input)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.ndim() == self.config.kernel_size.len() + 1 {
            return self.forward(&input.unsqueeze(0)?)?.squeeze(Some(0));
        }
        let mut operands = vec![input, &self.weight];
        operands.extend(self.bias.as_ref());
        if let Some(dtype) = crate::amp::lower_precision(&operands) {
            let cast = Self {
                weight: self.weight.to_dtype(dtype)?,
                bias: self.bias.as_ref().map(|b| b.to_dtype(dtype)).transpose()?,
                config: self.config.clone(),
            };
            return crate::amp::disabled(|| cast.forward(&input.to_dtype(dtype)?));
        }
        let _profile = crate::profiler::record_operation("nn::conv_nd", &[input, &self.weight]);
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
        let s = input.shape();
        let c = &self.config;
        let d = c.kernel_size.len();
        if s.len() != d + 2 || s[1] != c.in_channels {
            return Err(Error::InvalidShape(
                "ND convolution expects [N,C,spatial...]".into(),
            ));
        }
        let mut output_shape = vec![s[0], c.out_channels];
        for axis in 0..d {
            let n = s[axis + 2] as i128;
            let stride = c.stride[axis] as i128;
            let pad = c.padding[axis] as i128;
            let effective = (c.kernel_size[axis] as i128 - 1) * c.dilation[axis] as i128 + 1;
            let out = if c.transposed {
                (n - 1) * stride - 2 * pad + effective + c.output_padding[axis] as i128
            } else {
                if n + 2 * pad < effective {
                    return Err(Error::InvalidShape(
                        "convolution kernel exceeds input".into(),
                    ));
                }
                (n + 2 * pad - effective) / stride + 1
            };
            if out <= 0 || out > usize::MAX as i128 {
                return Err(Error::InvalidShape(
                    "convolution output size is invalid".into(),
                ));
            }
            output_shape.push(out as usize);
        }
        if d <= 2 && !c.transposed {
            let pair = |dims: &[usize], unit| {
                if d == 1 {
                    [unit, dims[0]]
                } else {
                    [dims[0], dims[1]]
                }
            };
            let [height, width] = pair(&s[2..], 1);
            return super::conv::forward_rows(
                input,
                &self.weight,
                self.bias.as_ref(),
                super::Conv2dConfig {
                    in_channels: c.in_channels,
                    out_channels: c.out_channels,
                    kernel_size: pair(&c.kernel_size, 1),
                    stride: pair(&c.stride, 1),
                    padding: pair(&c.padding, 0),
                    dilation: pair(&c.dilation, 1),
                    groups: c.groups,
                    bias: c.bias,
                },
                [s[0], height, width],
                pair(&output_shape[2..], 1),
            );
        }
        let weight_shape = self.weight.shape();
        let channels = if c.transposed {
            [c.in_channels, c.out_channels / c.groups]
        } else {
            [c.out_channels, c.in_channels / c.groups]
        };
        if weight_shape.get(..2) != Some(&channels)
            || weight_shape.get(2..) != Some(&c.kernel_size)
            || self
                .bias
                .as_ref()
                .is_some_and(|b| b.shape() != [c.out_channels])
        {
            return Err(Error::InvalidShape(
                "convolution parameters disagree with configured dimensions".into(),
            ));
        }
        let count = checked_elements(&output_shape)?;
        let output_spatial = if count == 0 {
            0
        } else {
            output_shape[2..].iter().product::<usize>()
        };
        let mut y = vec![0.0; count];
        if count != 0
            && let Some(bias) = &self.bias
        {
            bias.with_f64_data(|b| {
                for (plane, values) in y.chunks_exact_mut(output_spatial).enumerate() {
                    values.fill(b[plane % c.out_channels]);
                }
            });
        }
        let kernel = (count != 0 && input.numel() != 0)
            .then(|| convolution::Correlation::new(&s, &output_shape, c));
        let transposed = c.transposed;
        let forward = |x: &[f64], w: &[f64], y: &mut [f64]| {
            if let Some(k) = &kernel {
                if transposed {
                    k.apply::<true>(x, w, y);
                } else {
                    k.apply::<false>(x, w, y);
                }
            }
        };
        let needs = [
            input.requires_grad(),
            self.weight.requires_grad(),
            self.bias.as_ref().is_some_and(Tensor::requires_grad),
        ];
        if !crate::is_grad_enabled() || !needs.contains(&true) {
            input.with_f64_data(|x| self.weight.with_f64_data(|w| forward(x, w, &mut y)));
            return Tensor::new_with_dtype(y, output_shape, input.dtype());
        }
        let x = input.data();
        let w = self.weight.data();
        forward(&x, &w, &mut y);
        let mut parents = vec![input.clone(), self.weight.clone()];
        if let Some(b) = &self.bias {
            parents.push(b.clone());
        }
        let has_bias = self.bias.is_some();
        let out_channels = c.out_channels;
        let graph_config = c.clone();
        let graph_input = input.clone();
        let graph_weight = self.weight.clone();
        Tensor::operation_with_optional_vjp(
            y,
            output_shape,
            input.dtype(),
            parents,
            move |g| {
                let mut gx = needs[0].then(|| vec![0.0; x.len()]);
                let mut gw = needs[1].then(|| vec![0.0; w.len()]);
                if let Some(k) = &kernel {
                    if let Some(dx) = &mut gx {
                        if transposed {
                            k.apply::<false>(g, &w, dx);
                        } else {
                            k.apply::<true>(g, &w, dx);
                        }
                    }
                    if let Some(dw) = &mut gw {
                        let (samples, anchors) = if transposed {
                            (g, x.as_slice())
                        } else {
                            (x.as_slice(), g)
                        };
                        k.weight_gradient(samples, anchors, dw);
                    }
                }
                let mut result = vec![gx, gw];
                if has_bias {
                    result.push(needs[2].then(|| {
                        let mut gb = vec![0.0; out_channels];
                        if !g.is_empty() {
                            for (plane, row) in g.chunks_exact(output_spatial).enumerate() {
                                let sum = &mut gb[plane % out_channels];
                                for &v in row {
                                    *sum += v;
                                }
                            }
                        }
                        gb
                    }));
                }
                Ok(result)
            },
            move |g| {
                Ok(
                    convolution_graph_vjp(&graph_input, &graph_weight, g, &graph_config, has_bias)?
                        .into_iter()
                        .map(Some)
                        .collect(),
                )
            },
        )
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".into(), self.weight.clone())];
        if let Some(b) = &self.bias {
            p.push(("bias".into(), b.clone()));
        }
        p
    }
}

fn coordinates_into(mut index: usize, shape: &[usize], out: &mut [usize]) {
    for (coordinate, &extent) in out.iter_mut().zip(shape).rev() {
        *coordinate = index % extent;
        index /= extent;
    }
}
fn visit_connections(
    input: &[usize],
    output: &[usize],
    c: &ConvNdConfig,
    mut f: impl FnMut(usize, usize, usize),
) {
    if input[0] == 0 {
        return;
    }
    let ni: usize = input[2..].iter().product();
    let no: usize = output[2..].iter().product();
    let nk: usize = c.kernel_size.iter().product();
    let ci = c.in_channels / c.groups;
    let co = c.out_channels / c.groups;
    let (major, minor, positions, position_shape, mapped_shape) = if c.transposed {
        (c.in_channels, co, ni, &input[2..], &output[2..])
    } else {
        (c.out_channels, ci, no, &output[2..], &input[2..])
    };
    let mut point = [0; 3];
    let mut kernel_point = [0; 3];
    for batch in 0..input[0] {
        for channel in 0..major {
            for position in 0..positions {
                coordinates_into(position, position_shape, &mut point);
                for inner in 0..minor {
                    'kernel: for kernel in 0..nk {
                        coordinates_into(kernel, &c.kernel_size, &mut kernel_point);
                        let mut mapped = 0;
                        for (a, &bound) in mapped_shape.iter().enumerate() {
                            let value = point[a] as i128 * c.stride[a] as i128
                                + kernel_point[a] as i128 * c.dilation[a] as i128
                                - c.padding[a] as i128;
                            if value < 0 || value >= bound as i128 {
                                continue 'kernel;
                            }
                            mapped = mapped * bound + value as usize;
                        }
                        let wi = (channel * minor + inner) * nk + kernel;
                        if c.transposed {
                            let oc = (channel / ci) * co + inner;
                            f(
                                (batch * c.in_channels + channel) * ni + position,
                                wi,
                                (batch * c.out_channels + oc) * no + mapped,
                            );
                        } else {
                            let ic = (channel / co) * ci + inner;
                            f(
                                (batch * c.in_channels + ic) * ni + mapped,
                                wi,
                                (batch * c.out_channels + channel) * no + position,
                            );
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn convolution_graph_vjp(
    input: &Tensor,
    weight: &Tensor,
    g: &Tensor,
    config: &ConvNdConfig,
    has_bias: bool,
) -> Result<Vec<Tensor>> {
    let mut inputs = Vec::new();
    let mut weights = Vec::new();
    let mut outputs = Vec::new();
    visit_connections(&input.shape(), &g.shape(), config, |xi, wi, yi| {
        inputs.push(xi);
        weights.push(wi);
        outputs.push(yi);
    });
    let upstream = g.flatten()?.index_select(0, &outputs)?;
    let gx = super::higher::scatter_sum(
        &upstream.mul(&weight.flatten()?.index_select(0, &weights)?)?,
        &inputs,
        &input.shape(),
    )?;
    let gw = super::higher::scatter_sum(
        &upstream.mul(&input.flatten()?.index_select(0, &inputs)?)?,
        &weights,
        &weight.shape(),
    )?;
    let mut result = vec![gx, gw];
    if has_bias {
        let shape = g.shape();
        let spatial = if g.numel() == 0 {
            0
        } else {
            shape[2..].iter().product::<usize>()
        };
        result.push(
            g.reshape(&[shape[0], shape[1], spatial])?
                .sum_axis(0, false)?
                .sum_axis(1, false)?,
        );
    }
    Ok(result)
}

pub type Conv1d = ConvNd;
pub type Conv3d = ConvNd;
macro_rules! transpose_conv {
    ($name:ident,$d:expr) => {
        #[derive(Debug)]
        pub struct $name(ConvNd);
        impl $name {
            pub fn new(mut config: ConvNdConfig, rng: &mut Rng) -> Result<Self> {
                if config.kernel_size.len() != $d {
                    return Err(Error::InvalidShape(
                        "transpose convolution spatial rank mismatch".into(),
                    ));
                }
                config.transposed = true;
                Ok(Self(ConvNd::new(config, rng)?))
            }
        }
        impl std::ops::Deref for $name {
            type Target = ConvNd;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.0.forward(x)
            }
            fn forward_with_state(
                &self,
                x: &Tensor,
                state: &crate::func::FunctionalState<'_>,
            ) -> Result<Tensor> {
                self.0.forward_with_state(x, state)
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.0.parameters()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.0.named_parameters()
            }
        }
    };
}
transpose_conv!(ConvTranspose1d, 1);
transpose_conv!(ConvTranspose2d, 2);
transpose_conv!(ConvTranspose3d, 3);

#[derive(Clone, Debug)]
pub struct PoolConfig {
    pub kernel_size: Vec<usize>,
    pub stride: Vec<usize>,
    pub padding: Vec<usize>,
    pub dilation: Vec<usize>,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    pub divisor_override: Option<usize>,
}
impl PoolConfig {
    pub fn new(kernel: impl Into<Vec<usize>>) -> Self {
        let kernel_size = kernel.into();
        let d = kernel_size.len();
        Self {
            stride: kernel_size.clone(),
            kernel_size,
            padding: vec![0; d],
            dilation: vec![1; d],
            ceil_mode: false,
            count_include_pad: true,
            divisor_override: None,
        }
    }
}
#[derive(Debug, Clone)]
pub struct PoolNd {
    config: PoolConfig,
    maximum: bool,
}
impl PoolNd {
    pub fn config(&self) -> &PoolConfig {
        &self.config
    }
    pub fn is_max(&self) -> bool {
        self.maximum
    }

    pub fn max(config: PoolConfig) -> Result<Self> {
        Self::new(config, true)
    }
    pub fn avg(config: PoolConfig) -> Result<Self> {
        Self::new(config, false)
    }
    fn new(config: PoolConfig, maximum: bool) -> Result<Self> {
        let c = &config;
        let d = c.kernel_size.len();
        if !(1..=3).contains(&d)
            || c.stride.len() != d
            || c.padding.len() != d
            || c.dilation.len() != d
            || c.kernel_size.contains(&0)
            || c.stride.contains(&0)
            || c.dilation.contains(&0)
            || c.divisor_override == Some(0)
            || (0..d).any(|a| c.padding[a] > c.kernel_size[a] / 2)
            || (!maximum && c.dilation.iter().any(|&v| v != 1))
        {
            return Err(Error::InvalidArgument(
                "invalid pooling configuration".into(),
            ));
        }
        checked_elements(&c.kernel_size)?;
        Ok(Self { config, maximum })
    }
    pub fn forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Vec<usize>)> {
        if !self.maximum {
            return Err(Error::InvalidArgument(
                "only maximum pooling returns selected indices".into(),
            ));
        }
        self.compute(input, true)
    }
    fn compute(&self, input: &Tensor, indices: bool) -> Result<(Tensor, Vec<usize>)> {
        let s = input.shape();
        let c = &self.config;
        let d = c.kernel_size.len();
        if s.len() == d + 1 {
            let (output, selections) = self.compute(&input.unsqueeze(0)?, indices)?;
            return Ok((output.squeeze(Some(0))?, selections));
        }
        if s.len() != d + 2 || s[1..].contains(&0) {
            return Err(Error::InvalidShape(
                "pooling requires positive channel and spatial dimensions".into(),
            ));
        }
        if !self.maximum && d == 3 && s[2..].iter().zip(&c.kernel_size).any(|(n, k)| n < k) {
            return Err(Error::InvalidShape(
                "3-D average pool kernel exceeds input".into(),
            ));
        }
        let mut os = s[..2].to_vec();
        for a in 0..d {
            let n = s[a + 2] as i128;
            let kernel = (c.kernel_size[a] as i128 - 1) * c.dilation[a] as i128 + 1;
            let numer = n + 2 * c.padding[a] as i128 - kernel;
            let stride = c.stride[a] as i128;
            let mut out = if c.ceil_mode {
                (numer + stride - 1).div_euclid(stride) + 1
            } else {
                numer.div_euclid(stride) + 1
            };
            if c.ceil_mode && (out - 1) * stride >= n + c.padding[a] as i128 {
                out -= 1;
            }
            if out <= 0 || out > usize::MAX as i128 {
                return Err(Error::InvalidShape("pooling output size is invalid".into()));
            }
            os.push(out as usize);
        }
        let count = checked_elements(&os)?;
        if count == 0 {
            return Ok((input.take_map(Vec::new(), os)?, Vec::new()));
        }
        let plan = pooling::Windows::new(&s, &os, Some(c))?;
        if self.maximum {
            plan.maximum(input, os, count, indices)
        } else {
            Ok((plan.average(input, os, count)?, Vec::new()))
        }
    }
}
impl Module for PoolNd {
    fn forward_with_state(
        &self,
        x: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(x)
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.compute(x, false)?.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
macro_rules! pool_wrapper {
    ($name:ident,$max:expr,$d:expr) => {
        #[derive(Debug)]
        pub struct $name(PoolNd);
        impl std::ops::Deref for $name {
            type Target = PoolNd;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl $name {
            pub fn new(config: PoolConfig) -> Result<Self> {
                if config.kernel_size.len() != $d {
                    return Err(Error::InvalidShape("pooling spatial rank mismatch".into()));
                }
                Ok(Self(PoolNd::new(config, $max)?))
            }
            pub fn forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Vec<usize>)> {
                self.0.forward_with_indices(input)
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.0.forward(x)
            }
            fn forward_with_state(
                &self,
                x: &Tensor,
                s: &crate::func::FunctionalState<'_>,
            ) -> Result<Tensor> {
                self.0.forward_with_state(x, s)
            }
            fn parameters(&self) -> Vec<Tensor> {
                Vec::new()
            }
        }
    };
}
pool_wrapper!(MaxPool1d, true, 1);
pool_wrapper!(MaxPool3d, true, 3);
pool_wrapper!(AvgPool1d, false, 1);
pool_wrapper!(AvgPool3d, false, 3);

#[derive(Debug, Clone)]
pub struct AdaptivePoolNd {
    output_size: Vec<usize>,
    maximum: bool,
}
impl AdaptivePoolNd {
    pub fn output_size(&self) -> &[usize] {
        &self.output_size
    }
    pub fn is_max(&self) -> bool {
        self.maximum
    }

    pub fn new(output_size: impl Into<Vec<usize>>, maximum: bool) -> Result<Self> {
        let output_size = output_size.into();
        if !(1..=3).contains(&output_size.len()) || output_size.contains(&0) {
            return Err(Error::InvalidShape(
                "adaptive pooling output must have 1-3 positive dimensions".into(),
            ));
        }
        checked_elements(&output_size)?;
        Ok(Self {
            output_size,
            maximum,
        })
    }

    /// Return maxima and the flattened spatial offsets within each channel.
    /// Indices have the output shape and I64 dtype, including unbatched inputs.
    pub fn forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        if !self.maximum {
            return Err(Error::InvalidArgument(
                "only maximum pooling returns selected indices".into(),
            ));
        }
        let mut indices = Vec::new();
        let output = self.compute(input, Some(&mut indices))?;
        let indices = Tensor::from_i64(indices, output.shape())?;
        Ok((output, indices))
    }

    fn compute(&self, input: &Tensor, indices: Option<&mut Vec<i64>>) -> Result<Tensor> {
        let s = input.shape();
        let d = self.output_size.len();
        if s.len() == d + 1 {
            if self.maximum && s[0] == 0 && !s[1..].contains(&0) && input.dtype().is_floating() {
                let mut os = vec![0];
                os.extend(&self.output_size);
                return input.take_map(Vec::new(), os);
            }
            return self
                .compute(&input.unsqueeze(0)?, indices)?
                .squeeze(Some(0));
        }
        if s.len() != d + 2 {
            return Err(Error::InvalidShape(
                "adaptive pool spatial rank mismatch".into(),
            ));
        }
        let mut os = s[..2].to_vec();
        os.extend(&self.output_size);
        let count = checked_elements(&os)?;
        if self.maximum && (s[1] == 0 || !input.dtype().is_floating()) {
            return Err(Error::InvalidShape(
                "adaptive max pooling requires floating input with nonempty channels".into(),
            ));
        }
        if s[2..].contains(&0) {
            if self.maximum || self.output_size.iter().any(|&n| n != 1) {
                return Err(Error::InvalidShape(
                    "adaptive pooling window has empty input".into(),
                ));
            }
            return super::higher::linear_operation(
                input,
                vec![f64::NAN; count],
                os,
                vec![Vec::new(); count],
            );
        }
        if count == 0 {
            return input.take_map(Vec::new(), os);
        }
        let ni: usize = s[2..].iter().product();
        let no: usize = self.output_size.iter().product();
        if self.maximum {
            // Reuse window bounds for every plane. A single gather map also
            // gives the adjoint, including repeated winners in overlapping bins.
            let mut dims = [1; 3];
            let mut bins = [1; 3];
            dims[3 - d..].copy_from_slice(&s[2..]);
            bins[3 - d..].copy_from_slice(&self.output_size);
            let bounds: [Vec<_>; 3] = std::array::from_fn(|a| {
                let (n, m) = (dims[a] as u128, bins[a] as u128);
                (0..m)
                    .map(|i| (i * n / m) as usize..((i + 1) * n).div_ceil(m) as usize)
                    .collect()
            });
            let select = |x: &[f64]| adaptive_max_map(x, dims, &bounds, count);
            let map = input
                .with_contiguous_f32(|x| adaptive_max_map(x, dims, &bounds, count))
                .unwrap_or_else(|| input.with_f64_data(select));
            if let Some(indices) = indices {
                indices.extend(map.iter().map(|i| (i % ni) as i64));
            }
            return input.take_map(map, os);
        }
        if no == 1 {
            let values = input
                .with_contiguous_f32(|x| {
                    x.chunks_exact(ni)
                        .map(|row| row.iter().copied().map(f64::from).sum::<f64>() / ni as f64)
                        .collect()
                })
                .unwrap_or_else(|| {
                    input.with_f64_data(|x| {
                        x.chunks_exact(ni)
                            .map(|row| row.iter().sum::<f64>() / ni as f64)
                            .collect()
                    })
                });
            let factor = 1. / ni as f64;
            return Tensor::operation_with_graph(
                values,
                os,
                vec![input.clone()],
                move |g| {
                    let mut dx = Vec::with_capacity(g.len() * ni);
                    for &v in g {
                        dx.extend(std::iter::repeat_n(0. + v * factor, ni));
                    }
                    Ok(vec![dx])
                },
                move |g| {
                    let weight = Tensor::full(&[], factor, g.dtype())?;
                    Ok(vec![g.mul(&weight)?.expand(&s)?])
                },
            );
        }
        pooling::Windows::new(&s, &os, None)?.average(input, os, count)
    }
}

fn adaptive_max_map<T: Copy + PartialOrd>(
    x: &[T],
    dims: [usize; 3],
    bounds: &[Vec<std::ops::Range<usize>>; 3],
    count: usize,
) -> Vec<usize> {
    let mut map = Vec::with_capacity(count);
    for base in (0..x.len()).step_by(dims.iter().product()) {
        max_plane(x, dims, bounds, base, &mut map);
    }
    map
}

pub(super) fn max_plane<T: Copy + PartialOrd>(
    x: &[T],
    dims: [usize; 3],
    bounds: &[Vec<std::ops::Range<usize>>; 3],
    base: usize,
    map: &mut Vec<usize>,
) {
    let xs = &bounds[2];
    let span = xs[0].len();
    match span {
        2 if xs.iter().all(|r| r.len() == 2) => max_rows::<_, 2>(x, dims, bounds, base, map),
        3 if xs.iter().all(|r| r.len() == 3) => max_rows::<_, 3>(x, dims, bounds, base, map),
        _ => max_rows::<_, 0>(x, dims, bounds, base, map),
    }
}

fn max_rows<T: Copy + PartialOrd, const WIDTH: usize>(
    x: &[T],
    [_, height, width]: [usize; 3],
    [zs, ys, xs]: &[Vec<std::ops::Range<usize>>; 3],
    base: usize,
    map: &mut Vec<usize>,
) {
    for z in zs {
        for y in ys {
            for w in xs {
                let mut best = base + (z.start * height + y.start) * width + w.start;
                let mut maximum = x[best];
                for plane in z.clone() {
                    for row in y.clone() {
                        let start = base + (plane * height + row) * width + w.start;
                        let span = if WIDTH == 0 { w.len() } else { WIDTH };
                        let strip = &x[start..start + span];
                        for (col, &v) in strip.iter().enumerate() {
                            // Finite ties keep the first column. An unordered
                            // candidate replaces the winner only for a new NaN.
                            if v > maximum || v.partial_cmp(&v).is_none() {
                                maximum = v;
                                best = start + col;
                            }
                        }
                    }
                }
                map.push(best);
            }
        }
    }
}

impl Module for AdaptivePoolNd {
    fn forward_with_state(
        &self,
        x: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(x)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.compute(input, None)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
/// Adaptive pooling that preserves the input size on axes specified as `None`.
/// Resolve dimensions at every forward, including for unbatched inputs.
#[derive(Clone, Copy, Debug)]
pub struct AdaptivePoolAxes<const D: usize> {
    size: [Option<usize>; D],
    maximum: bool,
}

impl<const D: usize> AdaptivePoolAxes<D> {
    pub fn new(size: [Option<usize>; D], maximum: bool) -> Result<Self> {
        if !(1..=3).contains(&D) || size.contains(&Some(0)) {
            return Err(Error::InvalidShape(
                "adaptive pool expects 1-3 positive or preserved axes".into(),
            ));
        }
        Ok(Self { size, maximum })
    }
    /// Requested output sizes. None preserves the corresponding input axis.
    pub fn output_size(&self) -> &[Option<usize>; D] {
        &self.size
    }

    pub fn is_max(&self) -> bool {
        self.maximum
    }
    /// Resolve preserved axes before selecting per-channel I64 offsets.
    pub fn forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        self.resolve(input)?.forward_with_indices(input)
    }
    fn resolve(&self, input: &Tensor) -> Result<AdaptivePoolNd> {
        let shape = input.shape();
        if shape.len() != D + 1 && shape.len() != D + 2 {
            return Err(Error::InvalidShape(
                "adaptive pool spatial rank mismatch".into(),
            ));
        }
        let size: Vec<_> = self
            .size
            .iter()
            .zip(&shape[shape.len() - D..])
            .map(|(v, &n)| v.unwrap_or(n))
            .collect();
        AdaptivePoolNd::new(size, self.maximum)
    }
}
impl<const D: usize> Module for AdaptivePoolAxes<D> {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.resolve(input)?.forward(input)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(input)
    }
}

macro_rules! adaptive_wrapper {
    ($name:ident,$max:expr,$d:expr) => {
        #[derive(Debug)]
        pub struct $name(AdaptivePoolNd);
        impl std::ops::Deref for $name {
            type Target = AdaptivePoolNd;
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
        impl $name {
            pub fn output_size(&self) -> &[usize] {
                &self.0.output_size
            }

            pub fn with_axes(size: [Option<usize>; $d]) -> Result<AdaptivePoolAxes<$d>> {
                AdaptivePoolAxes::new(size, $max)
            }
            pub fn new(output_size: [usize; $d]) -> Result<Self> {
                Ok(Self(AdaptivePoolNd::new(output_size.to_vec(), $max)?))
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.0.forward(x)
            }
            fn forward_with_state(
                &self,
                x: &Tensor,
                s: &crate::func::FunctionalState<'_>,
            ) -> Result<Tensor> {
                self.0.forward_with_state(x, s)
            }
            fn parameters(&self) -> Vec<Tensor> {
                Vec::new()
            }
        }
    };
}
adaptive_wrapper!(AdaptiveAvgPool1d, false, 1);
adaptive_wrapper!(AdaptiveAvgPool2d, false, 2);
adaptive_wrapper!(AdaptiveAvgPool3d, false, 3);
adaptive_wrapper!(AdaptiveMaxPool1d, true, 1);
adaptive_wrapper!(AdaptiveMaxPool2d, true, 2);
adaptive_wrapper!(AdaptiveMaxPool3d, true, 3);
