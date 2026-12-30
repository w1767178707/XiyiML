//! CPU simulation of Lava's fixed-point leaky integrator and straight-through gradients.
use super::*;
use crate::snn::SpikingCell;
fn bad() -> Error {
    Error::InvalidArgument("invalid Lava scale, input, state or decay".into())
}
const UNIT: f64 = 4096.;

pub fn time_last(x: &Tensor) -> Result<Tensor> {
    if x.ndim() < 2 {
        return Err(bad());
    }
    x.permute(&(1..x.ndim()).chain([0]).collect::<Vec<_>>())
}
pub fn time_first(x: &Tensor) -> Result<Tensor> {
    if x.ndim() < 2 {
        return Err(bad());
    }
    x.permute(
        &std::iter::once(x.ndim() - 1)
            .chain(0..x.ndim() - 1)
            .collect::<Vec<_>>(),
    )
}
pub fn right_shift_to_zero(x: &Tensor, bits: u32) -> Result<Tensor> {
    if x.dtype() != DType::I64 || bits >= 64 {
        return Err(bad());
    }
    Tensor::from_i64(
        x.data_i64()?
            .into_iter()
            .map(|v| (i128::from(v) / (1i128 << bits)) as i64)
            .collect(),
        x.shape(),
    )
}
fn straight(x: &Tensor, values: Vec<f64>) -> Result<Tensor> {
    Tensor::operation_with_graph(
        values,
        x.shape(),
        vec![x.clone()],
        |g| Ok(vec![g.to_vec()]),
        |g| Ok(vec![g.clone()]),
    )
}
fn round_step(x: &Tensor, step: f64) -> Result<Tensor> {
    if !matches!(x.dtype(), DType::F32 | DType::F64) || !step.is_finite() || step <= 0. {
        return Err(bad());
    }
    let mut values = x.data();
    for v in &mut values {
        let q = super::super::storage_scalar(*v / step, x.dtype());
        if !q.is_finite() {
            return Err(bad());
        }
        *v = q.round_ties_even() * step;
    }
    straight(x, values)
}
pub fn quantize_8bit(x: &Tensor, scale: f64, descale: bool) -> Result<Tensor> {
    if !scale.is_finite() || scale <= 0. || !(256. / scale).is_finite() {
        return Err(bad());
    }
    let q = round_step(x, 2. / scale)?.clamp(-256. / scale, 255. / scale)?;
    if descale { q.scale(scale) } else { Ok(q) }
}
/// Decay is expressed in ticks out of 4096. State and input are truncated independently.
pub fn leaky_integrator(
    x: &Tensor,
    decay: &Tensor,
    state: &Tensor,
    state_scale: u32,
) -> Result<Tensor> {
    if state_scale == 0
        || !matches!(x.dtype(), DType::F32 | DType::F64)
        || state.shape() != x.shape()
        || state.dtype() != x.dtype()
        || decay.dtype() != x.dtype()
    {
        return Err(bad());
    }
    let scale = f64::from(state_scale);
    let expanded = decay.expand(&x.shape())?.data();
    let mut values = x.data();
    let to_int = |v: f64| -> Result<i64> {
        let q = super::super::storage_scalar(v * scale, x.dtype());
        if !q.is_finite() || q.abs() >= i64::MAX as f64 {
            return Err(bad());
        }
        Ok(q as i64)
    };
    for ((v, s), d) in values.iter_mut().zip(state.data()).zip(expanded) {
        if !(0. ..=UNIT).contains(&d) {
            return Err(bad());
        }
        let prior = to_int(s)?.checked_mul(4096 - d as i64).ok_or_else(bad)? / 4096;
        *v = prior.checked_add(to_int(*v)?).ok_or_else(bad)? as f64 / scale;
    }
    if !crate::is_grad_enabled()
        || !(x.requires_grad() || state.requires_grad() || decay.requires_grad())
    {
        return Tensor::new_with_dtype(values, x.shape(), x.dtype());
    }
    let proxy = x.add(&state.mul(&decay.scale(-1. / UNIT)?.add_scalar(1.)?)?)?;
    straight(&proxy, values)
}

/// Firing convention in the fixed-point host simulator.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ThresholdMode {
    /// SpikingJelly and Slayer CUBA add 0.01 of a state tick to the threshold.
    #[default]
    Slayer,
    /// Match XiyiML IF/LIF on the quantized voltage, including exact equality.
    Inclusive,
}

/// The explicit state consists of synaptic current and membrane voltage, in that order.
#[derive(Debug)]
pub struct CubaLif {
    pub current_decay: Tensor,
    pub voltage_decay: Tensor,
    config: NeuronConfig,
    scale: u32,
    trainable: bool,
    threshold_mode: ThresholdMode,
}
impl CubaLif {
    /// Supply both decay fractions in the unit interval. Registered values are in ticks.
    pub fn new(
        current: f64,
        voltage: f64,
        config: NeuronConfig,
        scale: u32,
        trainable: bool,
        dtype: DType,
    ) -> Result<Self> {
        if config.reset != Reset::Hard(0.)
            || scale == 0
            || scale.checked_mul(64).is_none()
            || !matches!(dtype, DType::F32 | DType::F64)
        {
            return Err(bad());
        }
        Neuron::integrate_and_fire(config)?;
        let param = |d: f64| -> Result<Tensor> {
            if !(0. ..=1.).contains(&d) {
                return Err(bad());
            }
            let p = Tensor::full(&[], d * UNIT, dtype)?;
            p.set_requires_grad(trainable)?;
            Ok(p)
        };
        Ok(Self {
            current_decay: param(current)?,
            voltage_decay: param(voltage)?,
            config,
            scale,
            trainable,
            threshold_mode: ThresholdMode::default(),
        })
    }
    /// Choose how the simulator treats equality. Does not alter hardware parameters.
    pub fn with_threshold_mode(mut self, mode: ThresholdMode) -> Self {
        self.threshold_mode = mode;
        self
    }
    pub fn quantize_8bit(&self, x: &Tensor, descale: bool) -> Result<Tensor> {
        quantize_8bit(x, f64::from(self.scale), descale)
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; 2]>,
    ) -> Result<(Tensor, [Tensor; 2])> {
        self.run(x, initial, None, None)
    }
    pub fn normalized(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; 2]>,
        norm: &BatchNorm2d,
    ) -> Result<(Tensor, [Tensor; 2])> {
        self.run(x, initial, None, Some(norm))
    }
    fn run(
        &self,
        x: &Tensor,
        initial: Option<&[Tensor; 2]>,
        params: Option<&FunctionalState<'_>>,
        norm: Option<&BatchNorm2d>,
    ) -> Result<(Tensor, [Tensor; 2])> {
        let shape = x.shape();
        if shape.len() < 2 || shape.contains(&0) {
            return Err(bad());
        }
        let [mut current, mut voltage] = if let Some(a) = initial {
            a.clone()
        } else {
            let z = Tensor::full(&shape[1..], 0., x.dtype())?;
            [z.clone(), z]
        };
        let get = |name: &str, d: &Tensor| -> Result<Tensor> {
            let t = match params {
                Some(p) => p.get(name)?,
                None => d,
            };
            round_step(&t.clamp(0., UNIT)?, 1.)
        };
        let dc = get("current_decay", &self.current_decay)?;
        let dv = get("voltage_decay", &self.voltage_decay)?;
        let s = self.scale * 64;
        let threshold = match self.threshold_mode {
            ThresholdMode::Slayer => self.config.threshold + 0.01 / f64::from(s),
            ThresholdMode::Inclusive => self.config.threshold,
        };
        let mut spikes = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            current = leaky_integrator(&x.select(0, i as isize)?, &dc, &current, s)?;
            if let Some(bn) = norm {
                current = bn.apply(&current, Some(f64::from(self.scale)))?;
            }
            let pre = leaky_integrator(&current, &dv, &voltage, s)?;
            let y = self.config.surrogate.spike(&pre.add_scalar(-threshold)?)?;
            let gate = if self.config.detach_reset {
                y.detach()
            } else {
                y.clone()
            };
            voltage = pre.mul(&gate.neg()?.add_scalar(1.)?)?;
            spikes.push(y);
        }
        Ok((Tensor::stack(&spikes, 0)?, [current, voltage]))
    }
    fn values(&self) -> Vec<(String, Tensor)> {
        vec![
            ("current_decay".into(), self.current_decay.clone()),
            ("voltage_decay".into(), self.voltage_decay.clone()),
        ]
    }
}
impl SpikingCell for CubaLif {
    fn forward_sequence(&self, x: &Tensor, s: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        Ok(self.run(x, None, s, None)?.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        if self.trainable {
            self.values()
        } else {
            vec![]
        }
    }
    fn cell_buffers(&self) -> Vec<(String, Tensor)> {
        if self.trainable {
            vec![]
        } else {
            self.values()
        }
    }
}

#[derive(Debug)]
pub struct BatchNorm2d {
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub eps: f64,
    pub momentum: f64,
    pub weight_exp_bits: u32,
    pub track_running_stats: bool,
    training: bool,
}
impl BatchNorm2d {
    pub fn new(channels: usize, dtype: DType) -> Result<Self> {
        if channels == 0 || !matches!(dtype, DType::F32 | DType::F64) {
            return Err(bad());
        }
        Ok(Self {
            running_mean: Tensor::full(&[channels], 0., dtype)?,
            running_var: Tensor::full(&[1], 0., dtype)?,
            eps: 1e-5,
            momentum: 0.1,
            weight_exp_bits: 3,
            track_running_stats: true,
            training: true,
        })
    }
    fn apply(&self, x: &Tensor, scale: Option<f64>) -> Result<Tensor> {
        let shape = x.shape();
        if shape.len() != 4
            || shape.contains(&0)
            || shape[1] != self.running_mean.numel()
            || x.dtype() != self.running_mean.dtype()
            || !self.eps.is_finite()
            || self.eps <= 0.
            || !(0. ..=1.).contains(&self.momentum)
            || self.weight_exp_bits > 30
        {
            return Err(bad());
        }
        let (mean, var) = if self.training && self.track_running_stats {
            let mean = x.mean_dims(&[0, 2, 3], true)?;
            let var = x.var_dims(&[0, 1, 2, 3], 0, false)?.item()?;
            let m = self.momentum;
            let n = (x.numel() / shape[1]) as f64;
            let next = self
                .running_mean
                .data()
                .into_iter()
                .zip(mean.data())
                .map(|(a, b)| (1. - m) * a + m * b)
                .collect::<Vec<_>>();
            self.running_mean.assign(&next)?;
            self.running_var
                .assign(&[(1. - m) * self.running_var.item()? + m * var * n / (n + 1.)])?;
            (mean, var)
        } else {
            (
                self.running_mean.reshape(&[1, shape[1], 1, 1])?,
                self.running_var.item()?,
            )
        };
        let mean = match scale {
            Some(s) => quantize_8bit(&mean, s, false)?,
            None => mean,
        };
        let bound = f64::from(self.weight_exp_bits);
        let power = (var + self.eps).sqrt().log2().ceil().clamp(-bound, bound);
        x.sub(&mean)?.scale(2f64.powf(-power))
    }
}
impl Module for BatchNorm2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.apply(x, None)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("running_mean".into(), self.running_mean.clone()),
            ("running_var".into(), self.running_var.clone()),
        ]
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn train(&mut self) {
        self.training = true
    }
    fn eval(&mut self) {
        self.training = false
    }
}
