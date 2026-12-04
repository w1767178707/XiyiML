use super::*;
use crate::nn::Module;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizationScheme {
    Affine,
    Symmetric,
}

fn f32_range_params(
    lo: f32,
    hi: f32,
    dtype: QuantizedDType,
    scheme: QuantizationScheme,
    eps: f32,
) -> (f64, i32) {
    let (qmin, qmax) = dtype.range();
    let levels = (qmax - qmin) as f32;
    let lo = lo.min(0.0);
    let hi = hi.max(0.0);
    let (scale, zero) = match scheme {
        QuantizationScheme::Affine => {
            let s = ((hi - lo) / levels).max(eps);
            (
                s,
                (qmin as f32 - (lo / s).round_ties_even()).clamp(qmin as f32, qmax as f32) as i32,
            )
        }
        QuantizationScheme::Symmetric => (
            (lo.abs().max(hi.abs()) / (levels / 2.0)).max(eps),
            if dtype == QuantizedDType::I8 {
                0
            } else {
                (qmin + qmax + 1) / 2
            },
        ),
    };
    (f64::from(scale), zero)
}

impl QuantizationParams {
    /// Per-tensor calibration for one activation, matching a fresh default
    /// MinMaxObserver (including its F32 statistics for F64 inputs).
    pub fn dynamic(
        input: &Tensor,
        dtype: QuantizedDType,
        scheme: QuantizationScheme,
    ) -> Result<Self> {
        if !matches!(input.dtype(), DType::F32 | DType::F64) {
            return Err(Error::InvalidArgument(
                "dynamic quantization needs F32 or F64".into(),
            ));
        }
        if input.numel() == 0 {
            return Self::per_tensor(1., 0, dtype);
        }
        fn range(xs: impl Iterator<Item = f32>) -> Result<(f32, f32)> {
            let mut lo = 0.0_f32;
            let mut hi = 0.0_f32;
            for x in xs {
                if !x.is_finite() {
                    return Err(Error::InvalidArgument(
                        "observer requires finite F32 statistics".into(),
                    ));
                }
                lo = lo.min(x);
                hi = hi.max(x);
            }
            Ok((lo, hi))
        }
        let (lo, hi) = if input.dtype() == DType::F32 {
            input.with_f32_data(|x| range(x.iter().copied()))
        } else {
            input.with_f64_data(|x| range(x.iter().map(|&v| v as f32)))
        }?;
        let (scale, zero) = f32_range_params(lo, hi, dtype, scheme, f32::EPSILON);
        Self::per_tensor(scale, zero, dtype)
    }
}
/// Calibrate fixed per-tensor or per-channel quantization parameters. Empty
/// inputs do not update statistics. Uninitialized observers return scale=1,zp=0.
#[derive(Debug)]
pub struct MinMaxObserver {
    dtype: QuantizedDType,
    scheme: QuantizationScheme,
    axis: Option<usize>,
    channels: usize,
    averaging_constant: Option<f64>,
    eps: f64,
    min_val: Tensor,
    max_val: Tensor,
    initialized: Tensor,
}
impl MinMaxObserver {
    pub fn new(dtype: QuantizedDType, scheme: QuantizationScheme) -> Result<Self> {
        Self::build(dtype, scheme, None, 1)
    }
    pub fn per_channel(
        dtype: QuantizedDType,
        scheme: QuantizationScheme,
        axis: usize,
        channels: usize,
    ) -> Result<Self> {
        if channels == 0 || axis >= 32 {
            return Err(Error::InvalidArgument(
                "observer needs positive channels and axis < 32".into(),
            ));
        }
        Self::build(dtype, scheme, Some(axis), channels)
    }
    fn build(
        dtype: QuantizedDType,
        scheme: QuantizationScheme,
        axis: Option<usize>,
        channels: usize,
    ) -> Result<Self> {
        let shape = if axis.is_some() {
            vec![channels]
        } else {
            vec![]
        };
        Ok(Self {
            dtype,
            scheme,
            axis,
            channels,
            averaging_constant: None,
            eps: f64::from(f32::EPSILON),
            min_val: Tensor::full(&shape, 0.0, DType::F32)?,
            max_val: Tensor::full(&shape, 0.0, DType::F32)?,
            initialized: Tensor::from_bool(vec![false], vec![])?,
        })
    }
    pub fn moving_average(mut self, averaging_constant: f64) -> Result<Self> {
        if !averaging_constant.is_finite() || !(0.0..=1.0).contains(&averaging_constant) {
            return Err(Error::InvalidArgument(
                "averaging constant must be in [0,1]".into(),
            ));
        }
        self.averaging_constant = Some(averaging_constant);
        Ok(self)
    }
    pub fn epsilon(mut self, eps: f64) -> Result<Self> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::InvalidArgument(
                "observer epsilon must be finite positive".into(),
            ));
        }
        self.eps = eps;
        Ok(self)
    }
    pub fn is_initialized(&self) -> Result<bool> {
        Ok(self.initialized.data_bool()?[0])
    }
    pub fn observe(&self, input: &Tensor) -> Result<()> {
        if !matches!(input.dtype(), DType::F32 | DType::F64)
            || self
                .axis
                .is_some_and(|a| input.shape().get(a) != Some(&self.channels))
        {
            return Err(Error::InvalidShape(
                "observer requires floating input with matching channels".into(),
            ));
        }
        let values = input.data();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument(
                "observer requires finite values".into(),
            ));
        }
        if values.is_empty() {
            return Ok(());
        }
        let mut low = vec![f64::INFINITY; self.channels];
        let mut high = vec![f64::NEG_INFINITY; self.channels];
        let shape = input.shape();
        let inner = self
            .axis
            .map_or(1, |a| shape[a + 1..].iter().product::<usize>());
        for (i, &x) in values.iter().enumerate() {
            let x = if self.min_val.dtype() == DType::F32 {
                f64::from(x as f32)
            } else {
                x
            };
            let c = if self.axis.is_some() {
                i / inner % self.channels
            } else {
                0
            };
            low[c] = low[c].min(x);
            high[c] = high[c].max(x);
        }
        if self.is_initialized()? {
            let previous_low = self.min_val.data();
            let previous_high = self.max_val.data();
            for c in 0..self.channels {
                if let Some(alpha) = self.averaging_constant {
                    if self.min_val.dtype() == DType::F32 {
                        low[c] = f64::from(
                            previous_low[c] as f32
                                + alpha as f32 * (low[c] as f32 - previous_low[c] as f32),
                        );
                        high[c] = f64::from(
                            previous_high[c] as f32
                                + alpha as f32 * (high[c] as f32 - previous_high[c] as f32),
                        );
                    } else {
                        low[c] = (1.0 - alpha) * previous_low[c] + alpha * low[c];
                        high[c] = (1.0 - alpha) * previous_high[c] + alpha * high[c];
                    }
                } else {
                    low[c] = low[c].min(previous_low[c]);
                    high[c] = high[c].max(previous_high[c]);
                }
            }
        }
        if low.iter().chain(&high).any(|&v| {
            !v.is_finite() || self.min_val.dtype() == DType::F32 && !(v as f32).is_finite()
        }) {
            return Err(Error::InvalidArgument(
                "observer statistics overflow".into(),
            ));
        }
        self.min_val.assign(&low)?;
        self.max_val.assign(&high)?;
        self.initialized
            .assign_tensor(&Tensor::from_bool(vec![true], vec![])?)
    }
    pub fn calculate_qparams(&self) -> Result<QuantizationParams> {
        if !self.is_initialized()? {
            return QuantizationParams::new(
                vec![1.0; self.channels],
                vec![0; self.channels],
                self.axis,
                self.dtype,
            );
        }
        let low = self.min_val.data();
        let high = self.max_val.data();
        let (qmin, qmax) = self.dtype.range();
        let levels = f64::from(qmax - qmin);
        let mut scales = Vec::with_capacity(self.channels);
        let mut zeros = Vec::with_capacity(self.channels);
        for (&lo, &hi) in low.iter().zip(&high) {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(Error::InvalidArgument("invalid observer statistics".into()));
            }
            let lo = lo.min(0.0);
            let hi = hi.max(0.0);
            let (scale, zero) = if self.min_val.dtype() == DType::F32 {
                f32_range_params(
                    lo as f32,
                    hi as f32,
                    self.dtype,
                    self.scheme,
                    self.eps as f32,
                )
            } else {
                match self.scheme {
                    QuantizationScheme::Affine => {
                        let scale = (hi / levels - lo / levels).max(self.eps);
                        (
                            scale,
                            (f64::from(qmin) - (lo / scale).round_ties_even())
                                .clamp(f64::from(qmin), f64::from(qmax))
                                as i32,
                        )
                    }
                    QuantizationScheme::Symmetric => (
                        (lo.abs().max(hi.abs()) / (levels / 2.0)).max(self.eps),
                        if self.dtype == QuantizedDType::I8 {
                            0
                        } else {
                            (qmin + qmax + 1) / 2
                        },
                    ),
                }
            };
            scales.push(scale);
            zeros.push(zero);
        }
        QuantizationParams::new(scales, zeros, self.axis, self.dtype)
    }
    pub fn reset(&self) -> Result<()> {
        self.min_val.assign(&vec![0.0; self.channels])?;
        self.max_val.assign(&vec![0.0; self.channels])?;
        self.initialized
            .assign_tensor(&Tensor::from_bool(vec![false], vec![])?)
    }
}
impl Module for MinMaxObserver {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.observe(input)?;
        Ok(input.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("min_val".into(), self.min_val.clone()),
            ("max_val".into(), self.max_val.clone()),
            ("initialized".into(), self.initialized.clone()),
        ]
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        let get = |name: &str| {
            state
                .get(name)
                .ok_or_else(|| Error::InvalidArgument(format!("missing observer state {name}")))
        };
        let low = get("min_val")?;
        let high = get("max_val")?;
        let flag = get("initialized")?;
        if low.shape() != self.min_val.shape()
            || high.shape() != self.max_val.shape()
            || !flag.shape().is_empty()
            || !low.dtype().is_floating()
            || high.dtype() != low.dtype()
            || flag.data_bool()?.len() != 1
        {
            return Err(Error::InvalidShape("invalid observer state schema".into()));
        }
        let low_values = low.data();
        let high_values = high.data();
        if low_values
            .iter()
            .zip(&high_values)
            .any(|(a, b)| !a.is_finite() || !b.is_finite() || a > b)
        {
            return Err(Error::InvalidArgument(
                "invalid observer min/max state".into(),
            ));
        }
        let candidate = Self {
            dtype: self.dtype,
            scheme: self.scheme,
            axis: self.axis,
            channels: self.channels,
            averaging_constant: self.averaging_constant,
            eps: self.eps,
            min_val: low.clone(),
            max_val: high.clone(),
            initialized: flag.clone(),
        };
        candidate.calculate_qparams()?;
        Ok(())
    }
}

/// Observer plus affine quantize/dequantize with a clipping straight-through VJP.
/// Observer and fake-quant flags are independent of train/eval, as in PyTorch.
#[derive(Debug)]
pub struct FakeQuantize {
    observer: MinMaxObserver,
    observer_enabled: Tensor,
    fake_quant_enabled: Tensor,
    training: bool,
}
impl FakeQuantize {
    pub fn new(observer: MinMaxObserver) -> Result<Self> {
        Ok(Self {
            observer,
            observer_enabled: Tensor::from_bool(vec![true], vec![])?,
            fake_quant_enabled: Tensor::from_bool(vec![true], vec![])?,
            training: true,
        })
    }
    pub fn observer(&self) -> &MinMaxObserver {
        &self.observer
    }
    pub fn enable_observer(&self, enabled: bool) -> Result<()> {
        self.observer_enabled
            .assign_tensor(&Tensor::from_bool(vec![enabled], vec![])?)
    }
    pub fn enable_fake_quant(&self, enabled: bool) -> Result<()> {
        self.fake_quant_enabled
            .assign_tensor(&Tensor::from_bool(vec![enabled], vec![])?)
    }
    pub fn calculate_qparams(&self) -> Result<QuantizationParams> {
        self.observer.calculate_qparams()
    }
}
impl Module for FakeQuantize {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if self.observer_enabled.data_bool()?[0] {
            self.observer.observe(input)?;
        }
        if !self.fake_quant_enabled.data_bool()?[0] {
            return Ok(input.clone());
        }
        fake_quantize(input, &self.observer.calculate_qparams()?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut buffers = self
            .observer
            .named_buffers()
            .into_iter()
            .map(|(n, t)| (format!("observer.{n}"), t))
            .collect::<Vec<_>>();
        buffers.push(("observer_enabled".into(), self.observer_enabled.clone()));
        buffers.push(("fake_quant_enabled".into(), self.fake_quant_enabled.clone()));
        buffers
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        self.observer
            .validate_state_dict(&crate::nn::state_children(state, "observer"))?;
        for name in ["observer_enabled", "fake_quant_enabled"] {
            let flag = state.get(name).ok_or_else(|| {
                Error::InvalidArgument(format!("missing fake quantization flag {name}"))
            })?;
            if !flag.shape().is_empty() || flag.data_bool()?.len() != 1 {
                return Err(Error::InvalidShape("invalid fake quantization flag".into()));
            }
        }
        Ok(())
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
