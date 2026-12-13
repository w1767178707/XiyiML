use super::*;
use crate::nn::{Linear, Module};
use std::cell::{OnceCell, RefCell};
mod batch;

#[derive(Clone, Debug)]
pub enum ActivationQuantization {
    Dynamic {
        dtype: QuantizedDType,
        scheme: QuantizationScheme,
    },
    Static(QuantizationParams),
}
impl Default for ActivationQuantization {
    fn default() -> Self {
        Self::Dynamic {
            dtype: QuantizedDType::U8,
            scheme: QuantizationScheme::Affine,
        }
    }
}
/// Reference integer-dot Linear inference. Persistent weights occupy one byte
/// per coefficient (rounded to an I64 word). A derived inference cache uses
/// two extra bytes per coefficient and refreshes when a registered buffer changes.
/// The native batched kernel may cache four more bytes per coefficient for
/// its measured shape. Outputs are floating and inference-only.
#[derive(Debug)]
pub struct QuantizedLinear {
    in_features: usize,
    out_features: usize,
    packed_weight: Tensor,
    weight_scales: Tensor,
    weight_zero_points: Tensor,
    metadata: Tensor,
    input_scale: Tensor,
    input_zero_point: Tensor,
    bias: Option<Tensor>,
    cache: RefCell<Option<PreparedLinear>>,
}

#[derive(Debug)]
struct PreparedLinear {
    versions: [u64; 7],
    centered_weights: Vec<i16>,
    tiles: OnceCell<Vec<[f32; 16]>>,
    scales: Vec<f64>,
    bias: Vec<f64>,
    dtype: DType,
    activation: ActivationQuantization,
}

fn centered_dot(x: &[i16], w: &[i16]) -> Result<i64> {
    // Each centered byte is in [-255,255]. 32768 * 255^2 fits in i32,
    // so each sub-reduction can be vectorized without overflowing.
    x.chunks(32768)
        .zip(w.chunks(32768))
        .try_fold(0_i64, |sum, (a, b)| {
            let block: i32 = a
                .iter()
                .zip(b)
                .map(|(&u, &v)| i32::from(u) * i32::from(v))
                .sum();
            sum.checked_add(i64::from(block)).ok_or_else(|| {
                Error::InvalidArgument("integer Linear accumulation overflow".into())
            })
        })
}
fn dtype_tag(dtype: QuantizedDType) -> i64 {
    if dtype == QuantizedDType::I8 { 0 } else { 1 }
}
fn parse_dtype(tag: i64) -> Result<QuantizedDType> {
    match tag {
        0 => Ok(QuantizedDType::I8),
        1 => Ok(QuantizedDType::U8),
        _ => Err(Error::InvalidArgument("unknown quantized dtype".into())),
    }
}
impl QuantizedLinear {
    pub fn from_linear(layer: &Linear) -> Result<Self> {
        Self::from_tensors(
            &layer.weight,
            layer.bias.as_ref(),
            ActivationQuantization::default(),
            true,
        )
    }
    pub fn from_tensors(
        weight: &Tensor,
        bias: Option<&Tensor>,
        activation: ActivationQuantization,
        per_channel: bool,
    ) -> Result<Self> {
        let shape = weight.shape();
        if shape.len() != 2 || shape.contains(&0) {
            return Err(Error::InvalidShape(
                "quantized Linear requires a nonempty weight matrix".into(),
            ));
        }
        let observer = if per_channel {
            MinMaxObserver::per_channel(
                QuantizedDType::I8,
                QuantizationScheme::Symmetric,
                0,
                shape[0],
            )?
        } else {
            MinMaxObserver::new(QuantizedDType::I8, QuantizationScheme::Symmetric)?
        };
        observer.observe(weight)?;
        Self::from_quantized(
            QuantizedTensor::quantize(weight, observer.calculate_qparams()?)?,
            bias,
            activation,
        )
    }
    pub fn from_quantized(
        weight: QuantizedTensor,
        bias: Option<&Tensor>,
        activation: ActivationQuantization,
    ) -> Result<Self> {
        validate_scales(weight.source_dtype, &weight.params)?;
        if weight.shape.len() != 2
            || weight.shape.contains(&0)
            || weight.params.axis.is_some_and(|a| a != 0)
            || bias.is_some_and(|b| {
                b.shape() != [weight.shape[0]]
                    || b.dtype() != weight.source_dtype
                    || b.data().iter().any(|v| !v.is_finite())
            })
        {
            return Err(Error::InvalidArgument(
                "quantized Linear weight/bias or channel axis mismatch".into(),
            ));
        }
        let (
            activation_kind,
            activation_dtype,
            activation_scheme,
            input_scale,
            input_zp,
            input_min,
            input_max,
        ) = match activation {
            ActivationQuantization::Dynamic { dtype, scheme } => {
                let (lo, hi) = dtype.range();
                (
                    0,
                    dtype,
                    if scheme == QuantizationScheme::Affine {
                        0
                    } else {
                        1
                    },
                    1.0,
                    0,
                    lo,
                    hi,
                )
            }
            ActivationQuantization::Static(params) => {
                params.validate()?;
                if params.axis.is_some() {
                    return Err(Error::InvalidArgument(
                        "Linear activations need per-tensor quantization".into(),
                    ));
                }
                validate_scales(weight.source_dtype, &params)?;
                (
                    1,
                    params.dtype,
                    0,
                    params.scales[0],
                    params.zero_points[0],
                    params.quant_min,
                    params.quant_max,
                )
            }
        };
        let words = weight.packed_words();
        let word_count = words.len();
        let metadata = vec![
            1,
            weight.shape[0] as i64,
            weight.shape[1] as i64,
            dtype_tag(weight.params.dtype),
            if weight.source_dtype == DType::F32 {
                0
            } else {
                1
            },
            i64::from(weight.params.axis.is_some()),
            i64::from(weight.params.quant_min),
            i64::from(weight.params.quant_max),
            activation_kind,
            dtype_tag(activation_dtype),
            activation_scheme,
            i64::from(input_min),
            i64::from(input_max),
        ];
        let channels = weight.params.scales.len();
        Ok(Self {
            in_features: weight.shape[1],
            out_features: weight.shape[0],
            packed_weight: Tensor::from_i64(words, vec![word_count])?,
            weight_scales: Tensor::new(weight.params.scales, vec![channels])?,
            weight_zero_points: Tensor::from_i64(
                weight
                    .params
                    .zero_points
                    .iter()
                    .map(|&v| i64::from(v))
                    .collect(),
                vec![channels],
            )?,
            metadata: Tensor::from_i64(metadata, vec![13])?,
            input_scale: Tensor::new(vec![input_scale], vec![])?,
            input_zero_point: Tensor::from_i64(vec![i64::from(input_zp)], vec![])?,
            bias: bias.map(|b| b.detach().copy()),
            cache: RefCell::default(),
        })
    }
    pub(super) fn decode(&self) -> Result<(QuantizedTensor, ActivationQuantization)> {
        let m = self.metadata.data_i64()?;
        if m.len() != 13
            || m[0] != 1
            || m[1] <= 0
            || m[2] <= 0
            || !(0..=1).contains(&m[4])
            || !(0..=1).contains(&m[5])
            || !(0..=1).contains(&m[8])
            || !(0..=1).contains(&m[10])
            || usize::try_from(m[1]).ok() != Some(self.out_features)
            || usize::try_from(m[2]).ok() != Some(self.in_features)
        {
            return Err(Error::InvalidArgument(
                "invalid quantized Linear metadata".into(),
            ));
        }
        let shape = vec![m[1] as usize, m[2] as usize];
        let float_dtype = if m[4] == 0 { DType::F32 } else { DType::F64 };
        let zeros = self
            .weight_zero_points
            .data_i64()?
            .into_iter()
            .map(|v| {
                i32::try_from(v)
                    .map_err(|_| Error::InvalidArgument("weight zero point overflow".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut params = QuantizationParams::new(
            self.weight_scales.data(),
            zeros,
            if m[5] == 0 { None } else { Some(0) },
            parse_dtype(m[3])?,
        )?;
        params.quant_min = i32::try_from(m[6])
            .map_err(|_| Error::InvalidArgument("weight quant_min overflow".into()))?;
        params.quant_max = i32::try_from(m[7])
            .map_err(|_| Error::InvalidArgument("weight quant_max overflow".into()))?;
        validate_scales(float_dtype, &params)?;
        let weight = QuantizedTensor::from_packed_words(
            &self.packed_weight.data_i64()?,
            shape,
            params,
            float_dtype,
        )?;
        let activation = if m[8] == 0 {
            let dtype = parse_dtype(m[9])?;
            if (m[11], m[12]) != (i64::from(dtype.range().0), i64::from(dtype.range().1)) {
                return Err(Error::InvalidArgument(
                    "dynamic activation range mismatch".into(),
                ));
            }
            ActivationQuantization::Dynamic {
                dtype,
                scheme: if m[10] == 0 {
                    QuantizationScheme::Affine
                } else {
                    QuantizationScheme::Symmetric
                },
            }
        } else {
            let scales = self.input_scale.data();
            let zp = self.input_zero_point.data_i64()?;
            if scales.len() != 1 || zp.len() != 1 {
                return Err(Error::InvalidShape(
                    "activation qparams must be scalar".into(),
                ));
            }
            let zp = i32::try_from(zp[0])
                .map_err(|_| Error::InvalidArgument("activation zero point overflow".into()))?;
            let qmin = i32::try_from(m[11])
                .map_err(|_| Error::InvalidArgument("activation quant_min overflow".into()))?;
            let qmax = i32::try_from(m[12])
                .map_err(|_| Error::InvalidArgument("activation quant_max overflow".into()))?;
            let params = QuantizationParams::per_tensor(scales[0], zp, parse_dtype(m[9])?)?
                .with_range(qmin, qmax)?;
            validate_scales(float_dtype, &params)?;
            ActivationQuantization::Static(params)
        };
        if self.bias.as_ref().is_some_and(|b| {
            b.shape() != [weight.shape[0]]
                || b.dtype() != float_dtype
                || b.data().iter().any(|v| !v.is_finite())
        }) {
            return Err(Error::InvalidArgument(
                "quantized Linear bias mismatch".into(),
            ));
        }
        Ok((weight, activation))
    }
    pub fn quantized_weight(&self) -> Result<QuantizedTensor> {
        Ok(self.decode()?.0)
    }
    pub fn weight_storage_bytes(&self) -> usize {
        self.packed_weight.numel() * size_of::<i64>()
    }

    /// Bytes currently occupied by derived weight coefficients. Scales, bias,
    /// temporary activations and persistent checkpoint buffers are excluded.
    pub fn cached_weight_bytes(&self) -> usize {
        self.cache.borrow().as_ref().map_or(0, |p| {
            size_of_val(p.centered_weights.as_slice())
                + p.tiles.get().map_or(0, |v| size_of_val(v.as_slice()))
        })
    }

    /// Release derived inference buffers. The next forward rebuilds them.
    pub fn clear_inference_cache(&self) {
        self.cache.borrow_mut().take();
    }

    /// Apply this layer and a ReLU, preserving the floating output rounding.
    pub fn forward_relu(&self, input: &Tensor) -> Result<Tensor> {
        self.forward(input)?.relu_linear_output()
    }

    fn prepare(&self, versions: [u64; 7]) -> Result<PreparedLinear> {
        let (weight, activation) = self.decode()?;
        let mut centered_weights = Vec::with_capacity(weight.bytes.len());
        let mut scales = Vec::with_capacity(self.out_features);
        for (out, row) in weight.bytes.chunks_exact(self.in_features).enumerate() {
            let c = if weight.params.axis.is_some() { out } else { 0 };
            let zp = weight.params.zero_points[c] as i16;
            if weight.params.dtype == QuantizedDType::I8 {
                centered_weights.extend(row.iter().map(|&w| i16::from(w as i8) - zp));
            } else {
                centered_weights.extend(row.iter().map(|&w| i16::from(w) - zp));
            }
            scales.push(weight.params.scales[c]);
        }
        let bias = self
            .bias
            .as_ref()
            .map_or_else(|| vec![0.0; self.out_features], Tensor::data);
        Ok(PreparedLinear {
            versions,
            centered_weights,
            tiles: OnceCell::new(),
            scales,
            bias,
            dtype: weight.source_dtype,
            activation,
        })
    }
}
impl Module for QuantizedLinear {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if crate::is_grad_enabled() && input.requires_grad() {
            return Err(Error::Autograd("quantized Linear is inference-only; use QatLinear for training or no_grad for inference".into()));
        }
        let versions = [
            self.packed_weight.version(),
            self.weight_scales.version(),
            self.weight_zero_points.version(),
            self.metadata.version(),
            self.input_scale.version(),
            self.input_zero_point.version(),
            self.bias.as_ref().map_or(0, Tensor::version),
        ];
        let mut cache = self.cache.borrow_mut();
        if cache.as_ref().is_none_or(|c| c.versions != versions) {
            *cache = Some(self.prepare(versions)?);
        }
        let prepared = cache.as_ref().expect("prepared quantized Linear");
        let (out_features, in_features) = (self.out_features, self.in_features);
        if input.dtype() != prepared.dtype || input.shape().last() != Some(&in_features) {
            return Err(Error::InvalidShape(
                "quantized Linear input dtype or feature count mismatch".into(),
            ));
        }
        let dynamic;
        let params = match &prepared.activation {
            ActivationQuantization::Static(params) => {
                if !input.all_finite() {
                    return Err(Error::InvalidArgument(
                        "quantization requires finite floating input".into(),
                    ));
                }
                params
            }
            ActivationQuantization::Dynamic { dtype, scheme } => {
                dynamic = QuantizationParams::dynamic(input, *dtype, *scheme)?;
                validate_scales(input.dtype(), &dynamic)?;
                &dynamic
            }
        };
        let x = map_per_tensor(input, params, std::convert::identity);
        let mut shape = input.shape();
        *shape.last_mut().expect("validated input rank") = out_features;
        let count = elements(&shape)?;
        let mut output = vec![0.0; count];
        if input.dtype() == DType::F32 && batch::supports(in_features, out_features, x.len()) {
            let tiles = prepared
                .tiles
                .get_or_init(|| batch::pack(&prepared.centered_weights));
            batch::run(
                &x,
                tiles,
                params.scales[0],
                &prepared.scales,
                &prepared.bias,
                &mut output,
            );
            return Tensor::new_with_dtype(output, shape, input.dtype());
        }
        let weights = &prepared.centered_weights;
        let scales = &prepared.scales;
        let bias = &prepared.bias;
        crate::cpu::try_row_groups(
            &mut output,
            in_features,
            out_features,
            524_288,
            |start, chunk| {
                for (row, dst) in x[start * in_features..]
                    .chunks_exact(in_features)
                    .zip(chunk.chunks_exact_mut(out_features))
                {
                    for (out, filter) in weights.chunks_exact(in_features).enumerate() {
                        let acc = centered_dot(row, filter)?;
                        dst[out] = acc as f64 * params.scales[0] * scales[out] + bias[out];
                    }
                }
                Ok(())
            },
        )?;
        Tensor::new_with_dtype(output, shape, input.dtype())
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut values = vec![
            ("packed_weight".into(), self.packed_weight.clone()),
            ("weight_scales".into(), self.weight_scales.clone()),
            ("weight_zero_points".into(), self.weight_zero_points.clone()),
            ("quantization_metadata".into(), self.metadata.clone()),
            ("input_scale".into(), self.input_scale.clone()),
            ("input_zero_point".into(), self.input_zero_point.clone()),
        ];
        if let Some(bias) = &self.bias {
            values.push(("bias".into(), bias.clone()));
        }
        values
    }
    fn load_state_dict(&self, state: &std::collections::BTreeMap<String, Tensor>) -> Result<()> {
        self.validate_state_dict(state)?;
        crate::checkpoint::restore_named_tensors(
            &self.named_buffers(),
            &state
                .iter()
                .map(|(n, t)| (n.clone(), t.clone()))
                .collect::<Vec<_>>(),
        )
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        // Validate a detached candidate before committing any persistent buffers.
        let get = |name: &str| {
            state
                .get(name)
                .cloned()
                .ok_or_else(|| Error::InvalidArgument(format!("missing quantized state {name}")))
        };
        let candidate = Self {
            cache: RefCell::default(),
            in_features: self.in_features,
            out_features: self.out_features,
            packed_weight: get("packed_weight")?,
            weight_scales: get("weight_scales")?,
            weight_zero_points: get("weight_zero_points")?,
            metadata: get("quantization_metadata")?,
            input_scale: get("input_scale")?,
            input_zero_point: get("input_zero_point")?,
            bias: if self.bias.is_some() {
                Some(get("bias")?)
            } else {
                None
            },
        };
        candidate.decode()?;
        Ok(())
    }
    fn to_dtype(&self, dtype: DType) -> Result<()> {
        let metadata = self.prepare_dtype(dtype)?;
        self.apply_dtype(dtype, &metadata)
    }
}

impl QuantizedLinear {
    pub(crate) fn prepare_dtype(&self, dtype: DType) -> Result<Tensor> {
        if !matches!(dtype, DType::F32 | DType::F64) {
            return Err(Error::InvalidArgument(
                "quantized Linear floating output dtype required".into(),
            ));
        }
        let mut metadata = self.metadata.data_i64()?;
        let (weight, activation) = self.decode()?;
        validate_scales(dtype, &weight.params)?;
        if let ActivationQuantization::Static(params) = activation {
            validate_scales(dtype, &params)?;
        }
        if dtype == DType::F32
            && self
                .bias
                .as_ref()
                .is_some_and(|b| b.data().iter().any(|&v| !(v as f32).is_finite()))
        {
            return Err(Error::InvalidArgument(
                "quantized Linear bias is not representable in F32".into(),
            ));
        }
        metadata[4] = if dtype == DType::F32 { 0 } else { 1 };
        Tensor::from_i64(metadata, vec![13])
    }

    pub(crate) fn apply_dtype(&self, dtype: DType, metadata: &Tensor) -> Result<()> {
        if let Some(bias) = &self.bias {
            bias.to_dtype_in_place(dtype)?;
        }
        self.metadata.assign_tensor(metadata)
    }
}

/// Inference counterpart of a floating `nn::LinearRelu`. Its checkpoint
/// buffer names match those of the contained quantized Linear.
#[derive(Debug)]
pub struct QuantizedLinearRelu {
    pub linear: QuantizedLinear,
}

impl From<QuantizedLinear> for QuantizedLinearRelu {
    fn from(linear: QuantizedLinear) -> Self {
        Self { linear }
    }
}

impl QuantizedLinearRelu {
    pub fn from_linear(layer: &Linear) -> Result<Self> {
        Ok(QuantizedLinear::from_linear(layer)?.into())
    }
}

impl Module for QuantizedLinearRelu {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.linear.forward_relu(input)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.linear.named_buffers()
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        self.linear.validate_state_dict(state)
    }
    fn load_state_dict(&self, state: &std::collections::BTreeMap<String, Tensor>) -> Result<()> {
        self.linear.load_state_dict(state)
    }
    fn to_dtype(&self, dtype: DType) -> Result<()> {
        self.linear.to_dtype(dtype)
    }
}
