//! Dimension-independent spatial kernels (one, two, or three spatial axes).
use super::{Module, checked_elements};
use crate::{Error, Result, Tensor, random::Rng};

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
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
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
        if d == 2 && !c.transposed {
            let pair = |dims: &[usize]| [dims[0], dims[1]];
            return super::conv::forward_2d(
                input,
                &self.weight,
                self.bias.as_ref(),
                super::Conv2dConfig {
                    in_channels: c.in_channels,
                    out_channels: c.out_channels,
                    kernel_size: pair(&c.kernel_size),
                    stride: pair(&c.stride),
                    padding: pair(&c.padding),
                    dilation: pair(&c.dilation),
                    groups: c.groups,
                    bias: c.bias,
                },
                [s[0], s[2], s[3]],
                [output_shape[2], output_shape[3]],
            );
        }
        let count = checked_elements(&output_shape)?;
        let x = input.data();
        let w = self.weight.data();
        let b = self.bias.as_ref().map(Tensor::data);
        let output_spatial: usize = output_shape[2..].iter().product();
        let mut y = vec![0.0; count];
        if let Some(b) = &b {
            for (n, value) in y.iter_mut().enumerate() {
                *value = b[(n / output_spatial) % c.out_channels];
            }
        }
        visit_connections(&s, &output_shape, c, |xi, wi, yi| {
            y[yi] += x[xi] * w[wi];
        });
        let mut parents = vec![input.clone(), self.weight.clone()];
        if let Some(b) = &self.bias {
            parents.push(b.clone());
        }
        let has_bias = self.bias.is_some();
        let config = c.clone();
        let graph_config = c.clone();
        let graph_input = input.clone();
        let graph_weight = self.weight.clone();
        let os = output_shape.clone();
        Tensor::operation(y, output_shape, parents, move |g| {
            let mut gx = vec![0.0; x.len()];
            let mut gw = vec![0.0; w.len()];
            visit_connections(&s, &os, &config, |xi, wi, yi| {
                gx[xi] += g[yi] * w[wi];
                gw[wi] += g[yi] * x[xi];
            });
            let mut result = vec![gx, gw];
            if has_bias {
                let mut gb = vec![0.0; config.out_channels];
                for (i, &v) in g.iter().enumerate() {
                    gb[(i / output_spatial) % config.out_channels] += v;
                }
                result.push(gb);
            }
            Ok(result)
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                convolution_graph_vjp(&graph_input, &graph_weight, g, &graph_config, has_bias)
            })
        })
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

fn coordinates(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    for a in (0..shape.len()).rev() {
        out[a] = index % shape[a];
        index /= shape[a];
    }
    out
}
fn flattened(coords: &[usize], shape: &[usize]) -> usize {
    coords
        .iter()
        .zip(shape)
        .fold(0, |n, (&x, &dim)| n * dim + x)
}
fn visit_connections(
    input: &[usize],
    output: &[usize],
    c: &ConvNdConfig,
    mut f: impl FnMut(usize, usize, usize),
) {
    let ni: usize = input[2..].iter().product();
    let no: usize = output[2..].iter().product();
    let nk: usize = c.kernel_size.iter().product();
    let ci = c.in_channels / c.groups;
    let co = c.out_channels / c.groups;
    let (major, minor, positions) = if c.transposed {
        (c.in_channels, co, ni)
    } else {
        (c.out_channels, ci, no)
    };
    for batch in 0..input[0] {
        for channel in 0..major {
            for position in 0..positions {
                let point = coordinates(
                    position,
                    if c.transposed {
                        &input[2..]
                    } else {
                        &output[2..]
                    },
                );
                for inner in 0..minor {
                    for kernel in 0..nk {
                        let kernel_point = coordinates(kernel, &c.kernel_size);
                        let mut mapped = vec![0; point.len()];
                        let mut valid = true;
                        for a in 0..point.len() {
                            let value = point[a] as i128 * c.stride[a] as i128
                                + kernel_point[a] as i128 * c.dilation[a] as i128
                                - c.padding[a] as i128;
                            let bound = if c.transposed {
                                output[a + 2]
                            } else {
                                input[a + 2]
                            };
                            if value < 0 || value >= bound as i128 {
                                valid = false;
                                break;
                            }
                            mapped[a] = value as usize;
                        }
                        if valid {
                            let wi = (channel * minor + inner) * nk + kernel;
                            if c.transposed {
                                let oc = (channel / ci) * co + inner;
                                f(
                                    (batch * c.in_channels + channel) * ni + position,
                                    wi,
                                    (batch * c.out_channels + oc) * no
                                        + flattened(&mapped, &output[2..]),
                                );
                            } else {
                                let ic = (channel / co) * ci + inner;
                                f(
                                    (batch * c.in_channels + ic) * ni
                                        + flattened(&mapped, &input[2..]),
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
        let spatial: usize = shape[2..].iter().product();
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
        let (output, indices) = self.compute(input)?;
        let spatial: usize = input.shape()[2..].iter().product();
        Ok((
            output,
            indices.into_iter().map(|index| index % spatial).collect(),
        ))
    }
    fn compute(&self, input: &Tensor) -> Result<(Tensor, Vec<usize>)> {
        let s = input.shape();
        let c = &self.config;
        let d = c.kernel_size.len();
        if s.len() != d + 2 {
            return Err(Error::InvalidShape("pooling spatial rank mismatch".into()));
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
        let ni: usize = s[2..].iter().product();
        let no: usize = os[2..].iter().product();
        let nk: usize = c.kernel_size.iter().product();
        let x = input.data();
        let mut y = vec![0.0; count];
        let mut selections = vec![0; count];
        let mut contributions: Vec<Vec<(usize, f64)>> = vec![Vec::new(); count];
        for flat in 0..count {
            let point = coordinates(flat % no, &os[2..]);
            let mut valid = Vec::new();
            let mut padded_count = 0;
            for kernel in 0..nk {
                let kp = coordinates(kernel, &c.kernel_size);
                let mut mapped = vec![0; d];
                let mut inside = true;
                let mut inside_padding = true;
                for a in 0..d {
                    let pos = point[a] as i128 * c.stride[a] as i128
                        + kp[a] as i128 * c.dilation[a] as i128
                        - c.padding[a] as i128;
                    if pos < -(c.padding[a] as i128)
                        || pos >= s[a + 2] as i128 + c.padding[a] as i128
                    {
                        inside_padding = false;
                    }
                    if pos < 0 || pos >= s[a + 2] as i128 {
                        inside = false;
                    } else {
                        mapped[a] = pos as usize;
                    }
                }
                if inside_padding {
                    padded_count += 1;
                }
                if inside {
                    valid.push(flat / no * ni + flattened(&mapped, &s[2..]));
                }
            }
            if valid.is_empty() {
                return Err(Error::InvalidShape(
                    "pooling window contains no valid input".into(),
                ));
            }
            if self.maximum {
                let mut best = valid[0];
                for &i in &valid {
                    if x[i] > x[best] || x[i].is_nan() {
                        best = i;
                    }
                }
                y[flat] = x[best];
                selections[flat] = best;
                contributions[flat].push((best, 1.0));
            } else {
                let divisor = c.divisor_override.unwrap_or(if c.count_include_pad {
                    padded_count
                } else {
                    valid.len()
                });
                y[flat] = valid.iter().map(|&i| x[i]).sum::<f64>() / divisor as f64;
                contributions[flat] = valid
                    .into_iter()
                    .map(|i| (i, 1.0 / divisor as f64))
                    .collect();
            }
        }
        let output = super::higher::linear_operation(input, y, os, contributions)?;
        Ok((output, selections))
    }
}
impl Module for PoolNd {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.compute(x)?.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
macro_rules! pool_wrapper {
    ($name:ident,$max:expr,$d:expr) => {
        #[derive(Debug)]
        pub struct $name(PoolNd);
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
}
impl Module for AdaptivePoolNd {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let s = input.shape();
        let d = self.output_size.len();
        if s.len() != d + 2 {
            return Err(Error::InvalidShape(
                "adaptive pool spatial rank mismatch".into(),
            ));
        }
        let mut os = s[..2].to_vec();
        os.extend(&self.output_size);
        let count = checked_elements(&os)?;
        let ni: usize = s[2..].iter().product();
        let no: usize = self.output_size.iter().product();
        let x = input.data();
        let mut out = vec![0.0; count];
        let mut edges = vec![Vec::new(); count];
        for flat in 0..count {
            let p = coordinates(flat % no, &self.output_size);
            let starts: Vec<_> = (0..d)
                .map(|a| p[a] * s[a + 2] / self.output_size[a])
                .collect();
            let sizes: Vec<_> = (0..d)
                .map(|a| ((p[a] + 1) * s[a + 2]).div_ceil(self.output_size[a]) - starts[a])
                .collect();
            let window: usize = sizes.iter().product();
            let mut indices = Vec::with_capacity(window);
            for index in 0..window {
                let mut point = coordinates(index, &sizes);
                for a in 0..d {
                    point[a] += starts[a];
                }
                indices.push(flat / no * ni + flattened(&point, &s[2..]));
            }
            if self.maximum {
                let mut best = indices[0];
                for &i in &indices {
                    if x[i] > x[best] || x[i].is_nan() {
                        best = i;
                    }
                }
                out[flat] = x[best];
                edges[flat].push((best, 1.0));
            } else {
                out[flat] = indices.iter().map(|&i| x[i]).sum::<f64>() / window as f64;
                edges[flat] = indices
                    .into_iter()
                    .map(|i| (i, 1.0 / window as f64))
                    .collect();
            }
        }
        super::higher::linear_operation(input, out, os, edges)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
macro_rules! adaptive_wrapper {
    ($name:ident,$max:expr,$d:expr) => {
        #[derive(Debug)]
        pub struct $name(AdaptivePoolNd);
        impl $name {
            pub fn new(output_size: [usize; $d]) -> Result<Self> {
                Ok(Self(AdaptivePoolNd::new(output_size.to_vec(), $max)?))
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.0.forward(x)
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
