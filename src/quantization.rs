//! Explicit affine INT8/UINT8 storage, reference inference, and fake quantization.
//! Quantized tensors are inference values, separate from the floating Tensor
//! dtype system. Fake quantization retains floating storage with an explicit STE.
use crate::{DType, Error, Result, Tensor};
mod conv;
mod linear;
mod observer;
mod qat;
pub use crate::nn::dynamic_quantization::{
    ConvertedLinear, DynamicLinearConfig, DynamicQuantizationReport, preview_dynamic_quantization,
    quantize_dynamic,
};
pub use conv::{QatConvNd, QuantizedConvNd};
pub use linear::{ActivationQuantization, QuantizedLinear, QuantizedLinearRelu};
pub use observer::{FakeQuantize, MinMaxObserver, QuantizationScheme};
pub use qat::QatLinear;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizedDType {
    I8,
    U8,
}
impl QuantizedDType {
    pub fn range(self) -> (i32, i32) {
        match self {
            Self::I8 => (-128, 127),
            Self::U8 => (0, 255),
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizationParams {
    pub scales: Vec<f64>,
    pub zero_points: Vec<i32>,
    pub axis: Option<usize>,
    pub dtype: QuantizedDType,
    pub quant_min: i32,
    pub quant_max: i32,
}
impl QuantizationParams {
    pub fn per_tensor(scale: f64, zero_point: i32, dtype: QuantizedDType) -> Result<Self> {
        Self::new(vec![scale], vec![zero_point], None, dtype)
    }
    pub fn per_channel(
        scales: Vec<f64>,
        zero_points: Vec<i32>,
        axis: usize,
        dtype: QuantizedDType,
    ) -> Result<Self> {
        Self::new(scales, zero_points, Some(axis), dtype)
    }
    fn new(
        scales: Vec<f64>,
        zero_points: Vec<i32>,
        axis: Option<usize>,
        dtype: QuantizedDType,
    ) -> Result<Self> {
        let (quant_min, quant_max) = dtype.range();
        let params = Self {
            scales,
            zero_points,
            axis,
            dtype,
            quant_min,
            quant_max,
        };
        params.validate()?;
        Ok(params)
    }
    pub fn with_range(mut self, quant_min: i32, quant_max: i32) -> Result<Self> {
        self.quant_min = quant_min;
        self.quant_max = quant_max;
        self.validate()?;
        Ok(self)
    }
    pub fn validate(&self) -> Result<()> {
        let (min, max) = self.dtype.range();
        if self.scales.len() != self.zero_points.len()
            || self.axis.is_none() && self.scales.len() != 1
            || self.quant_min < min
            || self.quant_max > max
            || self.quant_min >= self.quant_max
            || self.scales.iter().any(|s| !s.is_finite() || *s <= 0.0)
            || self
                .zero_points
                .iter()
                .any(|&z| z < self.quant_min || z > self.quant_max)
        {
            return Err(Error::InvalidArgument(
                "invalid affine quantization parameters".into(),
            ));
        }
        Ok(())
    }
    pub fn validate_shape(&self, shape: &[usize]) -> Result<()> {
        self.validate()?;
        if self
            .axis
            .is_some_and(|a| shape.get(a).is_none_or(|&n| n != self.scales.len()))
        {
            return Err(Error::InvalidShape(
                "quantization axis/channel count mismatch".into(),
            ));
        }
        Ok(())
    }
    fn channel(&self, index: usize, shape: &[usize]) -> usize {
        self.axis.map_or(0, |a| {
            let inner: usize = shape[a + 1..].iter().product();
            index / inner % shape[a]
        })
    }
}
fn elements(shape: &[usize]) -> Result<usize> {
    if shape.len() > 32 {
        return Err(Error::InvalidShape("quantization rank must be <=32".into()));
    }
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("quantized shape overflows".into()))
    })
}
fn validate_input(input: &Tensor, params: &QuantizationParams) -> Result<()> {
    params.validate_shape(&input.shape())?;
    if !input.dtype().is_floating() || !input.all_finite() {
        return Err(Error::InvalidArgument(
            "quantization requires finite floating input".into(),
        ));
    }
    validate_scales(input.dtype(), params)
}
fn validate_scales(dtype: DType, params: &QuantizationParams) -> Result<()> {
    if !matches!(dtype, DType::F32 | DType::F64) {
        return Err(Error::InvalidArgument(
            "quantization currently requires F32/F64 tensors".into(),
        ));
    }
    if dtype == DType::F32
        && params.scales.iter().any(|&s| {
            let scale = s as f32;
            !scale.is_finite() || scale <= 0.0 || !scale.recip().is_finite()
        })
    {
        return Err(Error::InvalidArgument(
            "scale is not representable for F32 quantization".into(),
        ));
    }
    Ok(())
}
fn rounded(input: f64, scale: f64, zero_point: i32, dtype: DType) -> f64 {
    // CPU float kernels multiply by a floating inverse scale before nearbyint.
    let scaled = if dtype == DType::F32 {
        f64::from(input as f32 * (scale as f32).recip())
    } else {
        input / scale
    };
    scaled.round_ties_even() + f64::from(zero_point)
}
fn dequantized(integer: f64, scale: f64, dtype: DType) -> f64 {
    if dtype == DType::F32 {
        f64::from(integer as f32 * scale as f32)
    } else {
        integer * scale
    }
}

// The integer after rounding is already centered. Shifting the clamp bounds
// by the zero point gives exactly clamp(round(x/s)+zp, min, max)-zp.
fn map_per_tensor<T>(
    input: &Tensor,
    params: &QuantizationParams,
    map: impl Fn(i16) -> T,
) -> Vec<T> {
    let zero = params.zero_points[0];
    let lower = params.quant_min - zero;
    let upper = params.quant_max - zero;
    let scale = params.scales[0];
    if input.dtype() == DType::F32 {
        let inverse = (scale as f32).recip();
        input.with_f32_data(|xs| {
            xs.iter()
                .map(|&x| {
                    map((x * inverse)
                        .round_ties_even()
                        .clamp(lower as f32, upper as f32) as i16)
                })
                .collect()
        })
    } else {
        input.with_f64_data(|xs| {
            xs.iter()
                .map(|&x| {
                    map((x / scale)
                        .round_ties_even()
                        .clamp(f64::from(lower), f64::from(upper)) as i16)
                })
                .collect()
        })
    }
}
#[derive(Clone, Debug)]
pub struct QuantizedTensor {
    bytes: Vec<u8>,
    shape: Vec<usize>,
    params: QuantizationParams,
    source_dtype: DType,
}
impl QuantizedTensor {
    /// Calibrate and quantize one activation with per-tensor statistics.
    pub fn quantize_dynamic(
        input: &Tensor,
        dtype: QuantizedDType,
        scheme: QuantizationScheme,
    ) -> Result<Self> {
        Self::quantize(input, QuantizationParams::dynamic(input, dtype, scheme)?)
    }
    pub fn quantize(input: &Tensor, params: QuantizationParams) -> Result<Self> {
        validate_input(input, &params)?;
        let shape = input.shape();
        let source_dtype = input.dtype();
        let bytes = if params.axis.is_none() {
            let zero = params.zero_points[0] as i16;
            map_per_tensor(input, &params, |centered| (centered + zero) as u8)
        } else {
            input
                .data()
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let c = params.channel(i, &shape);
                    let q = rounded(x, params.scales[c], params.zero_points[c], source_dtype)
                        .clamp(f64::from(params.quant_min), f64::from(params.quant_max))
                        as i32;
                    if params.dtype == QuantizedDType::I8 {
                        q as i8 as u8
                    } else {
                        q as u8
                    }
                })
                .collect()
        };
        Ok(Self {
            bytes,
            shape,
            params,
            source_dtype: input.dtype(),
        })
    }
    pub fn from_int_repr(
        values: Vec<i32>,
        shape: Vec<usize>,
        params: QuantizationParams,
        source_dtype: DType,
    ) -> Result<Self> {
        params.validate_shape(&shape)?;
        if !source_dtype.is_floating()
            || elements(&shape)? != values.len()
            || values
                .iter()
                .any(|&v| v < params.quant_min || v > params.quant_max)
        {
            return Err(Error::InvalidArgument(
                "invalid quantized integer representation".into(),
            ));
        }
        let bytes = values
            .iter()
            .map(|&q| {
                if params.dtype == QuantizedDType::I8 {
                    q as i8 as u8
                } else {
                    q as u8
                }
            })
            .collect();
        Ok(Self {
            bytes,
            shape,
            params,
            source_dtype,
        })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn params(&self) -> &QuantizationParams {
        &self.params
    }
    pub fn source_dtype(&self) -> DType {
        self.source_dtype
    }
    pub fn storage_bytes(&self) -> usize {
        self.bytes.len()
    }
    pub fn int_repr(&self) -> Vec<i32> {
        self.bytes
            .iter()
            .map(|&q| {
                if self.params.dtype == QuantizedDType::I8 {
                    i32::from(q as i8)
                } else {
                    i32::from(q)
                }
            })
            .collect()
    }
    pub fn dequantize(&self) -> Result<Tensor> {
        let values = self
            .int_repr()
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                let c = self.params.channel(i, &self.shape);
                dequantized(
                    f64::from(q - self.params.zero_points[c]),
                    self.params.scales[c],
                    if self.params.axis.is_some() {
                        DType::F64
                    } else {
                        self.source_dtype
                    },
                )
            })
            .collect();
        Tensor::new_with_dtype(values, self.shape.clone(), self.source_dtype)
    }
    /// Eight bytes per I64 word, preserving every bit in the standard checkpoint.
    pub fn packed_words(&self) -> Vec<i64> {
        self.bytes
            .chunks(8)
            .map(|chunk| {
                let mut word = [0u8; 8];
                word[..chunk.len()].copy_from_slice(chunk);
                i64::from_le_bytes(word)
            })
            .collect()
    }
    pub fn from_packed_words(
        words: &[i64],
        shape: Vec<usize>,
        params: QuantizationParams,
        source_dtype: DType,
    ) -> Result<Self> {
        let count = elements(&shape)?;
        if words.len() != count.div_ceil(8) {
            return Err(Error::InvalidShape(
                "quantized packed length mismatch".into(),
            ));
        }
        let mut bytes = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>();
        if bytes[count..].iter().any(|&v| v != 0) {
            return Err(Error::InvalidArgument(
                "nonzero quantized packing padding".into(),
            ));
        }
        bytes.truncate(count);
        let values = bytes
            .iter()
            .map(|&q| {
                if params.dtype == QuantizedDType::I8 {
                    i32::from(q as i8)
                } else {
                    i32::from(q)
                }
            })
            .collect();
        Self::from_int_repr(values, shape, params, source_dtype)
    }
}
/// Straight-through derivative is one only when the rounded integer is in range.
/// Quantization parameters are fixed hyperparameters, not learned tensors.
pub fn fake_quantize(input: &Tensor, params: &QuantizationParams) -> Result<Tensor> {
    validate_input(input, params)?;
    let shape = input.shape();
    let mut values = Vec::with_capacity(input.numel());
    let mut mask = Vec::with_capacity(input.numel());
    for (i, &x) in input.data().iter().enumerate() {
        let c = params.channel(i, &shape);
        let q = rounded(x, params.scales[c], params.zero_points[c], input.dtype());
        mask.push(f64::from(
            q >= f64::from(params.quant_min) && q <= f64::from(params.quant_max),
        ));
        values.push(dequantized(
            q.clamp(f64::from(params.quant_min), f64::from(params.quant_max))
                - f64::from(params.zero_points[c]),
            params.scales[c],
            input.dtype(),
        ));
    }
    let graph_mask = Tensor::new_with_dtype(mask.clone(), shape.clone(), input.dtype())?;
    Tensor::operation_with_dtype(
        values,
        shape,
        input.dtype(),
        vec![input.clone()],
        move |g| Ok(vec![g.iter().zip(&mask).map(|(g, m)| g * m).collect()]),
    )
    .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&graph_mask)?])))
}
