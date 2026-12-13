//! Opt-in CPU autocast and simulated float8. Float8 operands are packed in software.
//! Master parameters, accumulation, outputs and straight-through derivatives use F32.
mod attention;
use crate::{
    DType, Error, Result, Tensor, amp,
    func::FunctionalState,
    nn::{
        self, Module,
        functional::{
            self, LowPrecisionFormat, Scale, ScaleValues, ScaledOperand, ScalingType, SwizzleType,
        },
    },
};
pub use attention::{Float8Attention, Float8MultiheadAttention, scaled_dot_product_attention};
use std::{cell::RefCell, rc::Rc};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionPolicy {
    #[default]
    Fp32,
    Fp16,
    Bf16,
}
impl PrecisionPolicy {
    /// FP32 disables autocast without downcasting existing F64 tensors.
    pub fn run<T>(self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        amp::autocast(
            amp::AutocastConfig {
                enabled: self != Self::Fp32,
                dtype: if self == Self::Fp16 {
                    DType::F16
                } else {
                    DType::BF16
                },
            },
            f,
        )
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Float8 {
    E4M3Fn,
    E5M2,
}
impl Float8 {
    pub fn max_value(self) -> f32 {
        self.layout().3
    }
    fn format(self) -> LowPrecisionFormat {
        match self {
            Self::E4M3Fn => LowPrecisionFormat::E4M3Fn,
            Self::E5M2 => LowPrecisionFormat::E5M2,
        }
    }
    fn layout(self) -> (u32, i32, u8, f32) {
        match self {
            Self::E4M3Fn => (3, 7, 126, 448.),
            Self::E5M2 => (2, 15, 123, 57344.),
        }
    }
    fn encode(self, x: f32) -> u8 {
        let (m, bias, max_code, max_value) = self.layout();
        let sign = ((x.to_bits() >> 24) & 128) as u8;
        let v = x.abs();
        if v >= max_value {
            return sign | max_code;
        }
        let bits = v.to_bits();
        let exponent = (bits >> 23) as i32 - 127 + bias;
        let code = if exponent <= 0 {
            (v * ((1u32 << (bias - 1 + m as i32)) as f32)).round_ties_even() as u8
        } else {
            let shift = 23 - m;
            let high = ((exponent as u32) << m) | ((bits & 0x7fffff) >> shift);
            let low = bits & ((1 << shift) - 1);
            let mid = 1 << (shift - 1);
            (high + u32::from(low > mid || low == mid && high & 1 == 1)) as u8
        };
        sign | code
    }
    fn decode(self, b: u8) -> f32 {
        let (m, bias, _, _) = self.layout();
        let exp = ((b & 127) >> m) as i32;
        let mantissa = (b as u32) & ((1 << m) - 1);
        let mag = if exp == 0 {
            mantissa as f32 / ((1u32 << (bias - 1 + m as i32)) as f32)
        } else {
            f32::from_bits((((exp - bias + 127) as u32) << 23) | (mantissa << (23 - m)))
        };
        if b & 128 == 0 { mag } else { -mag }
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scaling {
    TensorWise,
    RowWise,
    /// Independent F32 factors for each block of 32 consecutive columns.
    BlockWise1x32,
    /// Positive decoding factor. Inputs outside the representable range saturate.
    Fixed(f32),
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recipe {
    pub format: Float8,
    pub activation: Scaling,
    pub weight: Scaling,
}
impl Default for Recipe {
    fn default() -> Self {
        Self {
            format: Float8::E4M3Fn,
            activation: Scaling::RowWise,
            weight: Scaling::RowWise,
        }
    }
}
fn invalid() -> Error {
    Error::InvalidArgument(
        "float8 requires finite nonempty F32 operands, valid scales and compatible shapes".into(),
    )
}
/// Row-major FP8 storage with one scale per matrix, row or block.
#[derive(Debug, Clone)]
pub struct Float8Matrix {
    bytes: Vec<u8>,
    scales: Vec<f32>,
    shape: [usize; 2],
    format: Float8,
    scaling: Scaling,
}
impl Float8Matrix {
    pub fn pack(t: &Tensor, format: Float8, scaling: Scaling) -> Result<Self> {
        let [rows, cols] = t.shape()[..] else {
            return Err(invalid());
        };
        if t.dtype() != DType::F32 || t.numel() == 0 {
            return Err(invalid());
        }
        let mut bytes = Vec::with_capacity(t.numel());
        let width = match scaling {
            Scaling::RowWise => cols,
            Scaling::BlockWise1x32 if cols.is_multiple_of(32) => 32,
            Scaling::BlockWise1x32 => {
                return Err(Error::InvalidArgument(
                    "block scaling requires a multiple of 32 columns".into(),
                ));
            }
            _ => t.numel(),
        };
        let max = format.layout().3;
        let mut scales = Vec::with_capacity(t.numel() / width);
        let bits = t.data_f32_bits()?;
        for row in bits.chunks_exact(width) {
            let mut peak = 0f32;
            for &v in row {
                let f = f32::from_bits(v);
                if !f.is_finite() {
                    return Err(invalid());
                }
                peak = peak.max(f.abs());
            }
            let scale = match scaling {
                Scaling::Fixed(s) if s.is_finite() && s > 0. && (s * max).is_finite() => s,
                Scaling::Fixed(_) => return Err(invalid()),
                _ if peak == 0. => 1.,
                _ => {
                    let s = (peak / max).max(f32::from_bits(1));
                    if (s * max).is_finite() {
                        s
                    } else {
                        s.next_down()
                    }
                }
            };
            scales.push(scale);
            bytes.extend(
                row.iter()
                    .map(|&v| format.encode(f32::from_bits(v) / scale)),
            );
        }
        Ok(Self {
            bytes,
            scales,
            shape: [rows, cols],
            format,
            scaling,
        })
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    pub fn format(&self) -> Float8 {
        self.format
    }
    pub fn scaling(&self) -> Scaling {
        self.scaling
    }
    /// Packed values and F32 scale factors, excluding shape metadata.
    pub fn storage_bytes(&self) -> usize {
        self.bytes.len() + self.scales.len() * size_of::<f32>()
    }

    /// Restore finite raw FP8 encodings and positive decoding factors.
    pub fn from_parts(
        bytes: Vec<u8>,
        scales: Vec<f32>,
        shape: [usize; 2],
        format: Float8,
        scaling: Scaling,
    ) -> Result<Self> {
        let [rows, cols] = shape;
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(bytes.len()) {
            return Err(invalid());
        }
        let count = match scaling {
            Scaling::Fixed(s) if scales.as_slice() != [s] => return Err(invalid()),
            Scaling::TensorWise | Scaling::Fixed(_) => 1,
            Scaling::RowWise => rows,
            Scaling::BlockWise1x32 if cols.is_multiple_of(32) => bytes.len() / 32,
            _ => return Err(invalid()),
        };
        if count != scales.len()
            || scales
                .iter()
                .any(|&s| s <= 0. || !(s * format.max_value()).is_finite())
            || bytes.iter().any(|&v| v & 127 > format.layout().2)
        {
            return Err(invalid());
        }
        Ok(Self {
            bytes,
            scales,
            shape,
            format,
            scaling,
        })
    }
    fn scale(&self) -> Scale<'_> {
        if self.scales.len() == 1 {
            Scale::tensor(self.scales[0])
        } else {
            Scale {
                recipe: if self.scaling == Scaling::BlockWise1x32 {
                    ScalingType::BlockWise1x32
                } else {
                    ScalingType::RowWise
                },
                swizzle: SwizzleType::NoSwizzle,
                values: ScaleValues::F32(&self.scales),
            }
        }
    }
    pub fn unpack(&self) -> Result<Tensor> {
        let mut values = Vec::with_capacity(self.bytes.len());
        for (chunk, &s) in self
            .bytes
            .chunks_exact(self.bytes.len() / self.scales.len())
            .zip(&self.scales)
        {
            values.extend(chunk.iter().map(|&b| self.format.decode(b) * s));
        }
        Tensor::from_f32_values(values, self.shape.to_vec())
    }
    /// Multiplies packed inputs by a packed [output, input] weight matrix.
    pub fn linear(&self, w: &Self, bias: Option<&Tensor>) -> Result<Tensor> {
        let a = [self.scale()];
        let b = [w.scale()];
        let x = ScaledOperand::new(&self.bytes, &self.shape, self.format.format(), &a)?;
        let weight = ScaledOperand::new(&w.bytes, &w.shape, w.format.format(), &b)?.transpose();
        if bias.is_some_and(|v| v.dtype() != DType::F32) {
            return Err(invalid());
        }
        functional::scaled_mm(&x, &weight, bias, DType::F32)
    }
}
/// Straight-through quantization, including saturated values. Scales are detached.
pub fn fake_quantize(t: &Tensor, format: Float8, scaling: Scaling) -> Result<Tensor> {
    let last = t.shape().last().copied().unwrap_or(1);
    if t.numel() == 0 {
        return Err(invalid());
    }
    let x = t.reshape(&[t.numel() / last, last])?;
    let packed = Float8Matrix::pack(&x, format, scaling)?;
    unpack_ste(t, &packed)
}

fn unpack_ste(t: &Tensor, packed: &Float8Matrix) -> Result<Tensor> {
    let y = packed.unpack()?;
    if !crate::is_grad_enabled() || !t.requires_grad() {
        return y.reshape(&t.shape());
    }
    Tensor::operation_with_graph(
        y.data(),
        t.shape(),
        vec![t.clone()],
        |g| Ok(vec![g.to_vec()]),
        |g| Ok(vec![g.clone()]),
    )
}
/// Linear projection over the last dimension. Recomputes dynamic scales for each call.
pub fn linear(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    recipe: Recipe,
) -> Result<Tensor> {
    project(input, weight, bias, recipe, None)
}

fn project(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    recipe: Recipe,
    packed: Option<Rc<Float8Matrix>>,
) -> Result<Tensor> {
    let mut shape = input.shape();
    let k = *shape.last().ok_or_else(invalid)?;
    let [out, features] = weight.shape()[..] else {
        return Err(invalid());
    };
    if k != features
        || input.numel() == 0
        || out == 0
        || bias.is_some_and(|b| b.dtype() != DType::F32 || b.shape() != [out])
    {
        return Err(invalid());
    }
    let n = input.numel() / k;
    let x = input.reshape(&[n, k])?;
    let a = Float8Matrix::pack(&x, recipe.format, recipe.activation)?;
    let w = match packed {
        Some(w) => w,
        None => Rc::new(Float8Matrix::pack(weight, recipe.format, recipe.weight)?),
    };
    let mut y = a.linear(&w, None)?;
    if crate::is_grad_enabled() && (x.requires_grad() || weight.requires_grad()) {
        let a = Rc::new(a);
        let (ag, wg) = (a.clone(), w.clone());
        let (source, master) = (x.clone(), weight.clone());
        y = Tensor::operation_with_graph(
            y.data(),
            vec![n, out],
            vec![x, weight.clone()],
            move |gradient| {
                PrecisionPolicy::Fp32.run(|| {
                    let g = Tensor::new_with_dtype(gradient.to_vec(), [n, out], DType::F32)?;
                    Ok(vec![
                        g.matmul(&w.unpack()?)?.data(),
                        g.transpose(0, 1)?.matmul(&a.unpack()?)?.data(),
                    ])
                })
            },
            move |g| {
                PrecisionPolicy::Fp32.run(|| {
                    let input = unpack_ste(&source, &ag)?;
                    let weight = unpack_ste(&master, &wg)?;
                    Ok(vec![g.matmul(&weight)?, g.transpose(0, 1)?.matmul(&input)?])
                })
            },
        )?;
    }
    if let Some(b) = bias {
        y = y.add(b)?;
    }
    *shape.last_mut().ok_or_else(invalid)? = out;
    y.reshape(&shape)
}
/// Explicit wrapper for linear projections and ungrouped pointwise Conv1d.
/// Keeps the original parameter names, shapes and optimizer identities.
#[derive(Debug)]
pub struct Float8Layer {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub recipe: Recipe,
    pointwise: bool,
    cache: RefCell<Option<PackedWeight>>,
}

#[derive(Debug)]
struct PackedWeight {
    source: Tensor,
    version: u64,
    packed: Rc<Float8Matrix>,
}
impl Float8Layer {
    pub fn linear(layer: &nn::Linear, recipe: Recipe) -> Result<Self> {
        Self::new(&layer.weight, layer.bias.as_ref(), recipe, false)
    }
    pub fn pointwise_conv1d(layer: &nn::ConvNd, recipe: Recipe) -> Result<Self> {
        let c = layer.config();
        if c.transposed
            || c.groups != 1
            || c.kernel_size != [1]
            || c.stride != [1]
            || c.dilation != [1]
            || c.padding != [0]
        {
            return Err(Error::InvalidArgument("expected ungrouped pointwise Conv1d with unit stride and dilation and zero padding".into()));
        }
        Self::new(&layer.weight, layer.bias.as_ref(), recipe, true)
    }
    fn new(w: &Tensor, bias: Option<&Tensor>, recipe: Recipe, pointwise: bool) -> Result<Self> {
        if w.dtype() != DType::F32 || bias.is_some_and(|v| v.dtype() != DType::F32) {
            return Err(invalid());
        }
        let shape = w.shape();
        if shape.len() != if pointwise { 3 } else { 2 }
            || shape.contains(&0)
            || pointwise && shape[2] != 1
            || bias.is_some_and(|v| v.shape() != [shape[0]])
        {
            return Err(invalid());
        }
        for s in [recipe.activation, recipe.weight] {
            match s {
                Scaling::Fixed(f) if f <= 0. || !(f * recipe.format.layout().3).is_finite() => {
                    return Err(invalid());
                }
                Scaling::BlockWise1x32 if !shape[1].is_multiple_of(32) => return Err(invalid()),
                _ => {}
            }
        }
        Ok(Self {
            weight: w.clone(),
            bias: bias.cloned(),
            recipe,
            pointwise,
            cache: RefCell::new(None),
        })
    }
    pub fn clear_cache(&self) {
        self.cache.replace(None);
    }
    fn packed(&self, w: &Tensor) -> Result<Rc<Float8Matrix>> {
        if let Some(cache) = self.cache.borrow().as_ref()
            && cache.source.id() == w.id()
            && cache.version == w.version()
            && cache.packed.format() == self.recipe.format
            && cache.packed.scaling() == self.recipe.weight
        {
            return Ok(cache.packed.clone());
        }
        let matrix = if self.pointwise {
            w.squeeze(Some(-1))?
        } else {
            w.clone()
        };
        let packed = Rc::new(Float8Matrix::pack(
            &matrix,
            self.recipe.format,
            self.recipe.weight,
        )?);
        if w.id() == self.weight.id() && w.is_leaf() {
            self.cache.replace(Some(PackedWeight {
                source: w.clone(),
                version: w.version(),
                packed: packed.clone(),
            }));
        }
        Ok(packed)
    }
    fn apply(&self, x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
        if w.shape() != self.weight.shape() {
            return Err(invalid());
        }
        if !self.pointwise {
            return project(x, w, b, self.recipe, Some(self.packed(w)?));
        }
        if !(3..=4).contains(&x.ndim()) {
            return Err(invalid());
        }
        let a = x.ndim() - 2;
        let x = x.transpose(a, a + 1)?;
        project(
            &x,
            &w.squeeze(Some(-1))?,
            b,
            self.recipe,
            Some(self.packed(w)?),
        )?
        .transpose(a, a + 1)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversionReport {
    pub converted: Vec<String>,
    pub unchanged: Vec<String>,
}
/// Convert selected immediate children after validating the entire selection.
/// Only explicit targets change. Optimizers continue to own the same F32 tensors.
pub fn convert_sequential(
    model: &mut nn::Sequential,
    names: &[&str],
    recipe: Recipe,
) -> Result<ConversionReport> {
    let mut pending = std::collections::BTreeSet::from_iter(names.iter().copied());
    if pending.len() != names.len() {
        return Err(Error::InvalidArgument("duplicate float8 target".into()));
    }
    let mut replacements = vec![];
    let mut report = ConversionReport {
        converted: vec![],
        unchanged: vec![],
    };
    for (i, (name, _)) in model.iter_named().enumerate() {
        if !pending.remove(name) {
            report.unchanged.push(name.to_owned());
            continue;
        }
        let layer = if let Some(fc) = model.get_as::<nn::Linear>(i) {
            Float8Layer::linear(fc, recipe)?
        } else if let Some(c) = model.get_as::<nn::ConvNd>(i) {
            Float8Layer::pointwise_conv1d(c, recipe)?
        } else {
            return Err(Error::InvalidArgument(format!(
                "unsupported float8 layer {name}"
            )));
        };
        replacements.push(layer);
        report.converted.push(name.to_owned());
    }
    if !pending.is_empty() {
        return Err(Error::InvalidArgument("unknown float8 target".into()));
    }
    for (name, layer) in report.converted.iter().zip(replacements) {
        model.replace_named(name, layer)?;
    }
    Ok(report)
}
impl Module for Float8Layer {
    fn parameters(&self) -> Vec<Tensor> {
        std::iter::once(self.weight.clone())
            .chain(self.bias.clone())
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".into(), self.weight.clone())];
        if let Some(v) = &self.bias {
            p.push(("bias".into(), v.clone()));
        }
        p
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.apply(x, &self.weight, self.bias.as_ref())
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        self.apply(
            x,
            state.get("weight")?,
            self.bias.as_ref().map(|_| state.get("bias")).transpose()?,
        )
    }
}
