//! Safe reference integer convolution and graph-based fake-quantized training.
use super::*;
use crate::{
    nn::{Conv2d, ConvNd, ConvNdConfig, Module},
    random::Rng,
};
use std::collections::BTreeMap;

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn validate_config(c: &ConvNdConfig) -> Result<()> {
    let d = c.kernel_size.len();
    if !(1..=3).contains(&d)
        || c.in_channels == 0
        || c.out_channels == 0
        || c.groups == 0
        || !c.in_channels.is_multiple_of(c.groups)
        || !c.out_channels.is_multiple_of(c.groups)
        || c.stride.len() != d
        || c.padding.len() != d
        || c.dilation.len() != d
        || c.output_padding.len() != d
        || c.kernel_size.contains(&0)
        || c.stride.contains(&0)
        || c.dilation.contains(&0)
        || c.transposed
        || c.output_padding.iter().any(|&v| v != 0)
    {
        return Err(invalid(
            "quantized convolution needs a valid non-transposed 1D/2D/3D configuration",
        ));
    }
    elements(&weight_shape(c))?;
    Ok(())
}
fn weight_shape(c: &ConvNdConfig) -> Vec<usize> {
    let mut s = vec![c.out_channels, c.in_channels / c.groups];
    s.extend_from_slice(&c.kernel_size);
    s
}
fn geometry(c: &ConvNdConfig) -> Result<Vec<i64>> {
    validate_config(c)?;
    let mut values = vec![1, c.kernel_size.len() as i64];
    for n in [c.in_channels, c.out_channels, c.groups, usize::from(c.bias)]
        .into_iter()
        .chain(
            c.kernel_size
                .iter()
                .chain(&c.stride)
                .chain(&c.padding)
                .chain(&c.dilation)
                .copied(),
        )
    {
        values.push(i64::try_from(n).map_err(|_| invalid("convolution geometry overflows I64"))?);
    }
    Ok(values)
}
fn check_weight(c: &ConvNdConfig, w: &Tensor, b: Option<&Tensor>) -> Result<()> {
    validate_config(c)?;
    if w.shape() != weight_shape(c)
        || !matches!(w.dtype(), DType::F32 | DType::F64)
        || c.bias != b.is_some()
        || w.data().iter().any(|v| !v.is_finite())
        || b.is_some_and(|b| {
            b.shape() != [c.out_channels]
                || b.dtype() != w.dtype()
                || b.data().iter().any(|v| !v.is_finite())
        })
    {
        return Err(invalid(
            "convolution weight/bias shape, floating dtype, or finite values mismatch",
        ));
    }
    Ok(())
}
fn output_shape(c: &ConvNdConfig, input: &[usize]) -> Result<Vec<usize>> {
    if input.len() != c.kernel_size.len() + 2
        || input[1] != c.in_channels
        || input[2..].contains(&0)
    {
        return Err(Error::InvalidShape(
            "quantized convolution expects [N,C,nonempty spatial...]".into(),
        ));
    }
    let mut output = vec![input[0], c.out_channels];
    for a in 0..c.kernel_size.len() {
        let effective = (c.kernel_size[a] - 1)
            .checked_mul(c.dilation[a])
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| invalid("convolution effective kernel overflows"))?;
        let padded = c.padding[a]
            .checked_mul(2)
            .and_then(|v| v.checked_add(input[a + 2]))
            .ok_or_else(|| invalid("convolution padding overflows"))?;
        if effective > padded {
            return Err(Error::InvalidShape(
                "convolution kernel exceeds padded input".into(),
            ));
        }
        output.push((padded - effective) / c.stride[a] + 1);
    }
    elements(&output)?;
    Ok(output)
}
fn coords(mut n: usize, s: &[usize]) -> [usize; 3] {
    let mut c = [0; 3];
    for a in (0..s.len()).rev() {
        c[a] = n % s[a];
        n /= s[a];
    }
    c
}
fn input_position(
    point: &[usize],
    kernel: &[usize],
    shape: &[usize],
    c: &ConvNdConfig,
) -> Option<usize> {
    let mut flat = 0usize;
    for a in 0..shape.len() {
        let v = point[a]
            .checked_mul(c.stride[a])?
            .checked_add(kernel[a].checked_mul(c.dilation[a])?)?
            .checked_sub(c.padding[a])?;
        if v >= shape[a] {
            return None;
        }
        flat = flat * shape[a] + v;
    }
    Some(flat)
}
fn accumulate_three_taps(sum: &mut [i32], x: &[i32], [a, b, c]: [i32; 3]) {
    let width = sum.len();
    sum[0] += x[0] * b + x[1] * c;
    for (((dst, &left), &center), &right) in sum[1..width - 1]
        .iter_mut()
        .zip(x)
        .zip(&x[1..])
        .zip(&x[2..])
    {
        *dst += left * a + center * b + right * c;
    }
    sum[width - 1] += x[width - 2] * a + x[width - 1] * b;
}

fn adapted(c: Conv2d) -> Result<ConvNd> {
    let original = c.config();
    let mut config = ConvNdConfig::new(
        original.in_channels,
        original.out_channels,
        original.kernel_size.to_vec(),
    );
    config.stride = original.stride.to_vec();
    config.padding = original.padding.to_vec();
    config.dilation = original.dilation.to_vec();
    config.groups = original.groups;
    config.bias = original.bias;
    let mut nd = ConvNd::new(config, &mut Rng::new(0))?;
    nd.weight = c.weight;
    nd.bias = c.bias;
    Ok(nd)
}

/// Frozen 1D/2D/3D grouped convolution. Weights occupy one packed byte each;
/// integer dots use checked I64, or I32 when the full sum is proven to fit, then dequantize to F32/F64.
/// This reference kernel does not fuse output requantization or an activation.
#[derive(Debug)]
pub struct QuantizedConvNd {
    config: ConvNdConfig,
    spatial_metadata: Tensor,
    packed: QuantizedLinear,
}
impl QuantizedConvNd {
    pub(crate) fn packed_linear(&self) -> &QuantizedLinear {
        &self.packed
    }
    pub fn from_conv(layer: &ConvNd) -> Result<Self> {
        Self::from_tensors(
            &layer.weight,
            layer.bias.as_ref(),
            layer.config().clone(),
            ActivationQuantization::default(),
            true,
        )
    }
    pub fn from_conv2d(layer: &Conv2d) -> Result<Self> {
        let c = layer.config();
        let mut config = ConvNdConfig::new(c.in_channels, c.out_channels, c.kernel_size.to_vec());
        config.stride = c.stride.to_vec();
        config.padding = c.padding.to_vec();
        config.dilation = c.dilation.to_vec();
        config.groups = c.groups;
        config.bias = c.bias;
        Self::from_tensors(
            &layer.weight,
            layer.bias.as_ref(),
            config,
            ActivationQuantization::default(),
            true,
        )
    }
    pub fn from_tensors(
        weight: &Tensor,
        bias: Option<&Tensor>,
        config: ConvNdConfig,
        activation: ActivationQuantization,
        per_channel: bool,
    ) -> Result<Self> {
        check_weight(&config, weight, bias)?;
        let flat = weight.reshape(&[config.out_channels, weight.numel() / config.out_channels])?;
        let packed = QuantizedLinear::from_tensors(&flat, bias, activation, per_channel)?;
        Self::with_packed(config, packed)
    }
    pub fn from_quantized(
        weight: QuantizedTensor,
        bias: Option<&Tensor>,
        config: ConvNdConfig,
        activation: ActivationQuantization,
    ) -> Result<Self> {
        validate_config(&config)?;
        if weight.shape() != weight_shape(&config)
            || weight.params().axis.is_some_and(|a| a != 0)
            || config.bias != bias.is_some()
            || !matches!(weight.source_dtype(), DType::F32 | DType::F64)
        {
            return Err(invalid(
                "quantized convolution weight shape/channel axis/dtype mismatch",
            ));
        }
        let flat = QuantizedTensor::from_int_repr(
            weight.int_repr(),
            vec![config.out_channels, elements(&weight_shape(&config)[1..])?],
            weight.params().clone(),
            weight.source_dtype(),
        )?;
        Self::with_packed(
            config,
            QuantizedLinear::from_quantized(flat, bias, activation)?,
        )
    }
    fn with_packed(config: ConvNdConfig, packed: QuantizedLinear) -> Result<Self> {
        let metadata = geometry(&config)?;
        let n = metadata.len();
        Ok(Self {
            config,
            packed,
            spatial_metadata: Tensor::from_i64(metadata, vec![n])?,
        })
    }
    pub fn config(&self) -> &ConvNdConfig {
        &self.config
    }
    pub fn quantized_weight(&self) -> Result<QuantizedTensor> {
        let weight = self.packed.quantized_weight()?;
        QuantizedTensor::from_int_repr(
            weight.int_repr(),
            weight_shape(&self.config),
            weight.params().clone(),
            weight.source_dtype(),
        )
    }
    pub fn weight_storage_bytes(&self) -> usize {
        self.packed.weight_storage_bytes()
    }
    fn decode(&self) -> Result<(QuantizedTensor, ActivationQuantization)> {
        if self.spatial_metadata.data_i64()? != geometry(&self.config)? {
            return Err(invalid("quantized convolution geometry metadata mismatch"));
        }
        self.packed.decode()
    }
    /// Accept an explicit per-tensor quantized activation, keeping its exact
    /// integer representation and qparams rather than observing it again.
    pub fn forward_quantized(&self, input: &QuantizedTensor) -> Result<Tensor> {
        let (weight, _) = self.decode()?;
        if input.params().axis.is_some() || input.source_dtype() != weight.source_dtype() {
            return Err(invalid(
                "convolution activations need matching F32/F64 per-tensor quantization",
            ));
        }
        self.integer_forward(input, &weight)
    }
    /// Requantize the floating result using caller-supplied output qparams.
    pub fn forward_requantized(
        &self,
        input: &Tensor,
        output: QuantizationParams,
    ) -> Result<QuantizedTensor> {
        QuantizedTensor::quantize(&self.forward(input)?, output)
    }
    fn integer_forward(&self, input: &QuantizedTensor, weight: &QuantizedTensor) -> Result<Tensor> {
        let c = &self.config;
        let out_shape = output_shape(c, input.shape())?;
        if out_shape[0] == 0 {
            return Tensor::full(&out_shape, 0., input.source_dtype());
        }
        let spatial = &input.shape()[2..];
        let si = elements(spatial)?;
        let so = elements(&out_shape[2..])?;
        let sk = elements(&c.kernel_size)?;
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        let mut x = input.int_repr();
        let w = weight.int_repr();
        let bias = self
            .packed
            .named_buffers()
            .into_iter()
            .find(|(n, _)| n == "bias")
            .map(|(_, v)| v.data());
        let wp = weight.params();
        let xp = input.params();
        let mut out = vec![0.; elements(&out_shape)?];
        let fan = ci * sk;
        let dequantize = |acc: i64, oc: usize, wc: usize| -> Result<f64> {
            let value =
                acc as f64 * xp.scales[0] * wp.scales[wc] + bias.as_ref().map_or(0., |b| b[oc]);
            if !value.is_finite()
                || input.source_dtype() == DType::F32 && !(value as f32).is_finite()
            {
                return Err(invalid("quantized convolution output is not representable"));
            }
            Ok(value)
        };
        // A centered byte has magnitude at most 255. This bounds every partial I32 sum.
        if c.kernel_size == [3, 3]
            && c.stride == [1, 1]
            && c.padding == [1, 1]
            && c.dilation == [1, 1]
            && spatial[1] >= 4
            && si >= 16
            && fan <= i32::MAX as usize / (255 * 255)
        {
            let (height, width) = (spatial[0], spatial[1]);
            for v in &mut x {
                *v -= xp.zero_points[0];
            }
            crate::cpu::try_row_groups(&mut out, fan, so, 262_144, |first, planes| {
                let mut sums = vec![0i32; width];
                for (i, plane) in planes.chunks_exact_mut(so).enumerate() {
                    let oc = (first + i) % c.out_channels;
                    let wc = usize::from(wp.axis.is_some()) * oc;
                    let batch = (first + i) / c.out_channels;
                    let base = (batch * c.in_channels + oc / co * ci) * si;
                    let inputs = &x[base..base + ci * si];
                    let filters = &w[oc * fan..(oc + 1) * fan];
                    for (row, output) in plane.chunks_exact_mut(width).enumerate() {
                        sums.fill(0);
                        for (channel, filter) in
                            inputs.chunks_exact(si).zip(filters.as_chunks::<9>().0)
                        {
                            let first_y = usize::from(row == 0);
                            let end_y = 3 - usize::from(row + 1 == height);
                            for ky in first_y..end_y {
                                let src = (row + ky - 1) * width;
                                let taps = std::array::from_fn(|j| {
                                    filter[ky * 3 + j] - wp.zero_points[wc]
                                });
                                accumulate_three_taps(&mut sums, &channel[src..src + width], taps);
                            }
                        }
                        for (dst, &acc) in output.iter_mut().zip(&sums) {
                            *dst = dequantize(i64::from(acc), oc, wc)?;
                        }
                    }
                }
                Ok(())
            })?;
            return Tensor::new_with_dtype(out, out_shape, input.source_dtype());
        }
        // Bound the coordinate table per worker and share each tile across its output planes.
        const MAX_POSITIONS: usize = 32 * 1024;
        let tile = (MAX_POSITIONS / sk).clamp(1, so);
        crate::cpu::try_row_groups(&mut out, fan, so, 262_144, |first, planes| {
            let mut table = if sk <= MAX_POSITIONS {
                vec![0; tile * sk]
            } else {
                Vec::new()
            };
            for begin in (0..so).step_by(tile) {
                let count = tile.min(so - begin);
                for (p, taps) in table.chunks_exact_mut(sk).take(count).enumerate() {
                    let point = coords(begin + p, &out_shape[2..]);
                    for (k, at) in taps.iter_mut().enumerate() {
                        *at = input_position(&point, &coords(k, &c.kernel_size), spatial, c)
                            .unwrap_or(usize::MAX);
                    }
                }
                for (i, plane) in planes.chunks_exact_mut(so).enumerate() {
                    let oc = (first + i) % c.out_channels;
                    let batch = (first + i) / c.out_channels;
                    let wc = usize::from(wp.axis.is_some()) * oc;
                    let group_start = (batch * c.in_channels + oc / co * ci) * si;
                    let inputs = &x[group_start..group_start + ci * si];
                    let weights = &w[oc * fan..(oc + 1) * fan];
                    let zero_weight = wp.zero_points[wc];
                    for (p, dst) in plane[begin..begin + count].iter_mut().enumerate() {
                        let point = coords(begin + p, &out_shape[2..]);
                        let mut acc = 0i64;
                        for (channel, taps) in inputs.chunks_exact(si).zip(weights.chunks_exact(sk))
                        {
                            for (k, &weight) in taps.iter().enumerate() {
                                let at = if table.is_empty() {
                                    input_position(&point, &coords(k, &c.kernel_size), spatial, c)
                                        .unwrap_or(usize::MAX)
                                } else {
                                    table[p * sk + k]
                                };
                                if let Some(&value) = channel.get(at) {
                                    let a = i64::from(value - xp.zero_points[0]);
                                    let b = i64::from(weight - zero_weight);
                                    acc = acc.checked_add(a * b).ok_or_else(|| {
                                        invalid("integer convolution accumulation overflow")
                                    })?;
                                }
                            }
                        }
                        *dst = dequantize(acc, oc, wc)?;
                    }
                }
            }
            Ok(())
        })?;
        Tensor::new_with_dtype(out, out_shape, input.source_dtype())
    }
}
impl Module for QuantizedConvNd {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if crate::is_grad_enabled() && input.requires_grad() {
            return Err(Error::Autograd(
                "quantized convolution is inference-only; use QatConvNd or no_grad".into(),
            ));
        }
        let (weight, activation) = self.decode()?;
        output_shape(&self.config, &input.shape())?;
        if input.dtype() != weight.source_dtype() {
            return Err(invalid(
                "convolution input and output floating dtype mismatch",
            ));
        }
        if input.numel() == 0 {
            return Tensor::full(
                &output_shape(&self.config, &input.shape())?,
                0.,
                input.dtype(),
            );
        }
        let params = match activation {
            ActivationQuantization::Static(p) => p,
            ActivationQuantization::Dynamic { dtype, scheme } => {
                QuantizationParams::dynamic(input, dtype, scheme)?
            }
        };
        self.integer_forward(&QuantizedTensor::quantize(input, params)?, &weight)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut state = vec![("convolution_metadata".into(), self.spatial_metadata.clone())];
        state.extend(
            self.packed
                .named_buffers()
                .into_iter()
                .map(|(n, t)| (format!("packed.{n}"), t)),
        );
        state
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let metadata = state
            .get("convolution_metadata")
            .ok_or_else(|| invalid("missing convolution metadata"))?;
        if metadata.shape() != self.spatial_metadata.shape()
            || metadata.data_i64()? != geometry(&self.config)?
        {
            return Err(invalid("candidate convolution geometry mismatch"));
        }
        self.packed
            .validate_state_dict(&crate::nn::state_children(state, "packed"))
    }
    fn load_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.validate_state_dict(state)?;
        crate::checkpoint::restore_named_tensors(
            &self.named_buffers(),
            &state
                .iter()
                .map(|(n, t)| (n.clone(), t.clone()))
                .collect::<Vec<_>>(),
        )
    }
    fn to_dtype(&self, dtype: DType) -> Result<()> {
        if !matches!(dtype, DType::F32 | DType::F64) {
            return Err(invalid("quantized convolution outputs support F32/F64"));
        }
        self.packed.to_dtype(dtype)
    }
}

/// Trainable fake-quantized convolution. A gather/matmul reference graph retains
/// STE and mixed high-order derivatives; inference conversion freezes a copy.
#[derive(Debug)]
pub struct QatConvNd {
    conv: ConvNd,
    spatial_metadata: Tensor,
    activation_fake_quant: FakeQuantize,
    weight_fake_quant: FakeQuantize,
    training: bool,
}
impl QatConvNd {
    pub fn new(config: ConvNdConfig, rng: &mut Rng) -> Result<Self> {
        validate_config(&config)?;
        Self::from_conv(ConvNd::new(config, rng)?)
    }
    pub fn from_conv2d(conv: Conv2d) -> Result<Self> {
        Self::from_conv(adapted(conv)?)
    }
    pub fn from_conv(conv: ConvNd) -> Result<Self> {
        check_weight(conv.config(), &conv.weight, conv.bias.as_ref())?;
        let channels = conv.config().out_channels;
        let metadata = geometry(conv.config())?;
        let metadata_len = metadata.len();
        Ok(Self {
            conv,
            spatial_metadata: Tensor::from_i64(metadata, vec![metadata_len])?,
            activation_fake_quant: FakeQuantize::new(MinMaxObserver::new(
                QuantizedDType::U8,
                QuantizationScheme::Affine,
            )?)?,
            weight_fake_quant: FakeQuantize::new(MinMaxObserver::per_channel(
                QuantizedDType::I8,
                QuantizationScheme::Symmetric,
                0,
                channels,
            )?)?,
            training: true,
        })
    }
    pub fn float_layer(&self) -> &ConvNd {
        &self.conv
    }
    pub fn activation_fake_quant(&self) -> &FakeQuantize {
        &self.activation_fake_quant
    }
    pub fn weight_fake_quant(&self) -> &FakeQuantize {
        &self.weight_fake_quant
    }
    pub fn freeze_observers(&self) -> Result<()> {
        self.activation_fake_quant.enable_observer(false)?;
        self.weight_fake_quant.enable_observer(false)
    }
    pub fn enable_fake_quant(&self, enabled: bool) -> Result<()> {
        self.activation_fake_quant.enable_fake_quant(enabled)?;
        self.weight_fake_quant.enable_fake_quant(enabled)
    }
    pub fn convert(&self) -> Result<QuantizedConvNd> {
        if !self.activation_fake_quant.observer().is_initialized()?
            || !self.weight_fake_quant.observer().is_initialized()?
        {
            return Err(invalid("calibrate QAT convolution before conversion"));
        }
        QuantizedConvNd::from_quantized(
            QuantizedTensor::quantize(
                &self.conv.weight,
                self.weight_fake_quant.calculate_qparams()?,
            )?,
            self.conv.bias.as_ref(),
            self.conv.config().clone(),
            ActivationQuantization::Static(self.activation_fake_quant.calculate_qparams()?),
        )
    }
}
fn floating_convolution(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    c: &ConvNdConfig,
) -> Result<Tensor> {
    let os = output_shape(c, &input.shape())?;
    let so = elements(&os[2..])?;
    let si = elements(&input.shape()[2..])?;
    let sk = elements(&c.kernel_size)?;
    let ci = c.in_channels / c.groups;
    let co = c.out_channels / c.groups;
    let fan = ci * sk;
    let patch_shape = vec![os[0], c.groups, so, fan];
    let count = elements(&patch_shape)?;
    let mut indices = Vec::with_capacity(count);
    let kernels = (0..sk)
        .map(|k| coords(k, &c.kernel_size))
        .collect::<Vec<_>>();
    for n in 0..os[0] {
        for group in 0..c.groups {
            for p in 0..so {
                let point = coords(p, &os[2..]);
                for ic in 0..ci {
                    for kernel in &kernels {
                        indices.push(
                            input_position(&point, kernel, &input.shape()[2..], c)
                                .map_or(input.numel(), |i| {
                                    (n * c.in_channels + group * ci + ic) * si + i
                                }) as i64,
                        );
                    }
                }
            }
        }
    }
    let with_zero = Tensor::concat(
        &[input.flatten()?, Tensor::full(&[1], 0., input.dtype())?],
        0,
    )?;
    let patches = with_zero.take(&Tensor::from_i64(indices, patch_shape)?)?;
    let weights = weight
        .reshape(&[c.groups, co, fan])?
        .transpose_dim(-2, -1)?;
    let mut result = patches
        .matmul(&weights)?
        .permute(&[0, 1, 3, 2])?
        .reshape(&os)?;
    if let Some(bias) = bias {
        let mut s = vec![1, c.out_channels];
        s.extend(vec![1; c.kernel_size.len()]);
        result = result.add(&bias.reshape(&s)?)?;
    }
    Ok(result)
}
impl Module for QatConvNd {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        check_weight(
            self.conv.config(),
            &self.conv.weight,
            self.conv.bias.as_ref(),
        )?;
        output_shape(self.conv.config(), &input.shape())?;
        if input.dtype() != self.conv.weight.dtype() || input.data().iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "QAT convolution needs matching finite floating input",
            ));
        }
        if input.numel() == 0 {
            return self.conv.forward(input);
        }
        floating_convolution(
            &self.activation_fake_quant.forward(input)?,
            &self.weight_fake_quant.forward(&self.conv.weight)?,
            self.conv.bias.as_ref(),
            self.conv.config(),
        )
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.conv.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.conv
            .named_parameters()
            .into_iter()
            .map(|(n, t)| (format!("conv.{n}"), t))
            .collect()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut buffers = vec![("convolution_metadata".into(), self.spatial_metadata.clone())];
        buffers.extend(
            [
                ("activation_fake_quant", &self.activation_fake_quant),
                ("weight_fake_quant", &self.weight_fake_quant),
            ]
            .into_iter()
            .flat_map(|(p, m)| {
                m.named_buffers()
                    .into_iter()
                    .map(move |(n, t)| (format!("{p}.{n}"), t))
            }),
        );
        buffers
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let metadata = state
            .get("convolution_metadata")
            .ok_or_else(|| invalid("missing QAT convolution metadata"))?;
        if metadata.shape() != self.spatial_metadata.shape()
            || metadata.data_i64()? != geometry(self.conv.config())?
        {
            return Err(invalid("candidate QAT convolution geometry mismatch"));
        }
        let weight = state
            .get("conv.weight")
            .ok_or_else(|| invalid("missing QAT convolution weight"))?;
        let bias = if self.conv.bias.is_some() {
            Some(
                state
                    .get("conv.bias")
                    .ok_or_else(|| invalid("missing QAT convolution bias"))?,
            )
        } else {
            None
        };
        check_weight(self.conv.config(), weight, bias)?;
        self.conv
            .validate_state_dict(&crate::nn::state_children(state, "conv"))?;
        self.activation_fake_quant
            .validate_state_dict(&crate::nn::state_children(state, "activation_fake_quant"))?;
        self.weight_fake_quant
            .validate_state_dict(&crate::nn::state_children(state, "weight_fake_quant"))
    }
    fn train(&mut self) {
        self.training = true;
        self.activation_fake_quant.train();
        self.weight_fake_quant.train();
    }
    fn eval(&mut self) {
        self.training = false;
        self.activation_fake_quant.eval();
        self.weight_fake_quant.eval();
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        vec![
            (String::new(), self.training),
            (
                "activation_fake_quant".into(),
                self.activation_fake_quant.is_training(),
            ),
            (
                "weight_fake_quant".into(),
                self.weight_fake_quant.is_training(),
            ),
        ]
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        let mode = |name: &str| {
            states
                .iter()
                .find(|(n, _)| n == name)
                .expect("validated mode schema")
                .1
        };
        self.training = mode("");
        self.activation_fake_quant
            .load_mode_states(&[(String::new(), mode("activation_fake_quant"))])?;
        self.weight_fake_quant
            .load_mode_states(&[(String::new(), mode("weight_fake_quant"))])
    }
    fn to_dtype(&self, dtype: DType) -> Result<()> {
        if !matches!(dtype, DType::F32 | DType::F64) {
            return Err(invalid("QAT convolution supports F32/F64"));
        }
        self.conv.to_dtype(dtype)?;
        self.activation_fake_quant.to_dtype(dtype)?;
        self.weight_fake_quant.to_dtype(dtype)
    }
}
