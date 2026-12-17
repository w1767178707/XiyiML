//! Trainable temporal projections. Module inputs are batch-first, explicit inputs time-first.
use super::{SpikingCell, Surrogate};
use crate::{DType, Error, Result, Tensor, func::FunctionalState, nn::Module, random::Rng};
use std::cell::RefCell;

fn invalid() -> Error {
    Error::InvalidArgument("invalid temporal dimensions, parameters or stream position".into())
}
fn finite(t: &Tensor) -> bool {
    t.data().iter().all(|z| z.is_finite())
}
fn trainable(t: Tensor) -> Result<Tensor> {
    t.set_requires_grad(true)?;
    Ok(t)
}
fn parameter<'a>(
    state: Option<&'a FunctionalState<'_>>,
    key: &str,
    t: &'a Tensor,
    dtype: DType,
) -> Result<&'a Tensor> {
    let p = match state {
        None => t,
        Some(s) => s.get(key)?,
    };
    if p.shape() != t.shape() || p.dtype() != dtype || !finite(p) {
        return Err(invalid());
    }
    Ok(p)
}
macro_rules! temporal_layer {
    ($ty:ty) => {
        impl Module for $ty {
            sequence_module!(0);
            fn supports_step_mode(&self, mode: crate::nn::StepMode) -> bool {
                mode != crate::nn::StepMode::Single || self.supports_single_step()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.cell_parameters()
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.cell_parameters().into_iter().map(|p| p.1).collect()
            }
        }
    };
}
#[derive(Debug, Clone, Copy)]
pub enum PsnPattern {
    Dense(usize),
    Masked {
        steps: usize,
        order: usize,
        lambda: f64,
    },
    Sliding(usize),
}
use PsnPattern as Pattern;

#[derive(Debug, Clone)]
pub struct PsnState {
    pub position: usize,
    pub history: Option<Tensor>,
}
impl PsnState {
    pub fn detach(&self) -> Self {
        Self {
            position: self.position,
            history: self.history.as_ref().map(Tensor::detach),
        }
    }
}
impl super::online::OnlineState for PsnState {
    fn truncated(&self) -> Result<Self> {
        if self.history.as_ref().is_some_and(|h| !finite(h)) {
            return Err(invalid());
        }
        Ok(self.detach())
    }
}

#[derive(Debug)]
pub struct Psn {
    mode: crate::nn::StepMode,
    pub weight: Tensor,
    pub bias: Tensor,
    pattern: Pattern,
    surrogate: Surrogate,
    stream: RefCell<Option<PsnState>>,
}
impl Psn {
    pub fn pattern(&self) -> PsnPattern {
        self.pattern
    }
    pub fn surrogate(&self) -> Surrogate {
        self.surrogate
    }

    pub fn new(steps: usize, surrogate: Surrogate, rng: &mut Rng) -> Result<Self> {
        surrogate.validate()?;
        let n = steps
            .checked_mul(steps)
            .filter(|n| *n != 0)
            .ok_or_else(invalid)?;
        let mut values = Vec::new();
        values.try_reserve_exact(n).map_err(|_| invalid())?;
        let scale = (steps as f64).sqrt().recip();
        values.extend((0..n).map(|_| (rng.uniform() * 2. - 1.) * scale));
        Ok(Self {
            weight: Tensor::parameter(values, [steps, steps])?,
            bias: Tensor::parameter(vec![-1.; steps], [steps, 1])?,
            pattern: Pattern::Dense(steps),
            surrogate,
            mode: crate::nn::StepMode::BatchFirst,
            stream: RefCell::default(),
        })
    }
    pub fn masked(
        steps: usize,
        order: usize,
        lambda: f64,
        surrogate: Surrogate,
        rng: &mut Rng,
    ) -> Result<Self> {
        if order == 0 || !(0.0..=1.0).contains(&lambda) {
            return Err(invalid());
        }
        let mut p = Self::new(steps, surrogate, rng)?;
        p.pattern = Pattern::Masked {
            steps,
            order,
            lambda,
        };
        Ok(p)
    }
    pub fn set_lambda(&mut self, value: f64) -> Result<()> {
        if !(0.0..=1.0).contains(&value) {
            return Err(invalid());
        }
        let Pattern::Masked { ref mut lambda, .. } = self.pattern else {
            return Err(invalid());
        };
        *lambda = value;
        self.reset();
        Ok(())
    }
    pub fn sliding(order: usize, surrogate: Surrogate) -> Result<Self> {
        surrogate.validate()?;
        if order == 0 {
            return Err(invalid());
        }
        let mut values = Vec::new();
        values.try_reserve_exact(order).map_err(|_| invalid())?;
        values.extend((0..order).rev().map(|i| 2f64.powf(-(i as f64))));
        Ok(Self {
            weight: Tensor::parameter(values, [order])?,
            bias: Tensor::parameter(vec![-1.], [])?,
            pattern: Pattern::Sliding(order),
            surrogate,
            mode: crate::nn::StepMode::BatchFirst,
            stream: RefCell::default(),
        })
    }
    fn scan(
        &self,
        x: &Tensor,
        initial: Option<&PsnState>,
        params: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, PsnState)> {
        let shape = x.shape();
        if shape.is_empty() || shape.contains(&0) || !x.dtype().is_floating() || !finite(x) {
            return Err(invalid());
        }
        let t = shape[0];
        let pos = initial.map_or(0, |s| s.position);
        let end = pos.checked_add(t).ok_or_else(invalid)?;
        let w = parameter(params, "weight", &self.weight, x.dtype())?;
        let b = parameter(params, "bias", &self.bias, x.dtype())?;
        let valid = match self.pattern {
            Pattern::Dense(n) | Pattern::Masked { steps: n, .. } => {
                w.shape() == [n, n] && b.shape() == [n, 1]
            }
            Pattern::Sliding(k) => w.shape() == [k] && b.ndim() == 0,
        };
        if !valid {
            return Err(invalid());
        }
        let k = match self.pattern {
            Pattern::Dense(steps) if t == steps && initial.is_none() => 0,
            Pattern::Masked {
                order,
                lambda: 1.,
                steps,
            } if end <= steps => order,
            Pattern::Masked { steps, .. } if t == steps && initial.is_none() => 0,
            Pattern::Sliding(k) => k,
            _ => return Err(invalid()),
        };
        let h = pos.min(k.saturating_sub(1));
        let all = match initial.and_then(|s| s.history.as_ref()) {
            None if h == 0 => x.clone(),
            Some(old)
                if h > 0
                    && old.shape().first() == Some(&h)
                    && old.shape()[1..] == shape[1..]
                    && old.dtype() == x.dtype()
                    && finite(old) =>
            {
                Tensor::concat(&[old.clone(), x.clone()], 0)?
            }
            _ => return Err(invalid()),
        };
        let flat = all.reshape(&[t + h, x.numel() / t])?;
        let y = match self.pattern {
            Pattern::Dense(_) => w.matmul(&flat)?.add(b)?,
            Pattern::Masked { order, lambda, .. } => {
                let block = w.narrow(0, pos, t)?.narrow(1, pos - h, t + h)?;
                let mask = Tensor::new_with_dtype(
                    (0..block.numel())
                        .map(|i| {
                            let r = h + i / (t + h);
                            let c = i % (t + h);
                            if c <= r && r - c < order {
                                1.
                            } else {
                                1. - lambda
                            }
                        })
                        .collect(),
                    block.shape(),
                    x.dtype(),
                )?;
                block
                    .mul(&mask)?
                    .matmul(&flat)?
                    .add(&b.narrow(0, pos, t)?)?
            }
            Pattern::Sliding(order) => {
                let mut sum = flat
                    .narrow(0, h, t)?
                    .mul(&w.select(0, (order - 1) as isize)?)?;
                for lag in 1..order.min(t + h) {
                    let pad = lag.saturating_sub(h);
                    let value = flat
                        .narrow(0, h.saturating_sub(lag), t - pad)?
                        .mul(&w.select(0, (order - 1 - lag) as isize)?)?;
                    let shifted = if pad == 0 {
                        value
                    } else {
                        Tensor::concat(
                            &[Tensor::full(&[pad, x.numel() / t], 0., x.dtype())?, value],
                            0,
                        )?
                    };
                    sum = sum.add(&shifted)?;
                }
                sum.add(b)?
            }
        };
        if !finite(&y) {
            return Err(invalid());
        }
        let keep = end.min(k.saturating_sub(1));
        let history = if keep > 0 {
            Some(all.narrow(0, t + h - keep, keep)?.copy())
        } else {
            None
        };
        Ok((
            self.surrogate.spike(&y)?.reshape(&shape)?,
            PsnState {
                position: end,
                history,
            },
        ))
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&PsnState>,
    ) -> Result<(Tensor, PsnState)> {
        self.scan(x, initial, None)
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&PsnState>,
    ) -> Result<(Tensor, PsnState)> {
        let (y, s) = self.scan(&x.unsqueeze(0)?, initial, None)?;
        Ok((y.squeeze(Some(0))?, s))
    }
    pub fn state(&self) -> Option<PsnState> {
        self.stream.borrow().clone()
    }
    pub fn reset(&self) {
        self.stream.replace(None);
    }
    pub fn detach_state(&self) {
        let v = self.state();
        self.stream.replace(v.map(|s| s.detach()));
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        if !matches!(
            self.pattern,
            Pattern::Sliding(_) | Pattern::Masked { lambda: 1., .. }
        ) {
            return self.forward_sequence(x, None);
        }
        let (y, s) = self.scan(x, self.state().as_ref(), None)?;
        self.stream.replace(Some(s));
        Ok(y)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(&x.unsqueeze(0)?)?.squeeze(Some(0))
    }
}
impl Psn {
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.forward_sequence(x, state)
    }
}
impl SpikingCell for Psn {
    fn supports_single_step(&self) -> bool {
        matches!(
            self.pattern,
            Pattern::Sliding(_) | Pattern::Masked { lambda: 1., .. }
        )
    }
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn forward_sequence(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.scan(x, None, state).map(|p| p.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight".into(), self.weight.clone()),
            ("bias".into(), self.bias.clone()),
        ]
    }
}
temporal_layer!(Psn);

#[derive(Debug, Clone, Copy)]
pub struct GateConfig {
    pub channels: Option<usize>,
    pub tau: f64,
    pub threshold: f64,
    pub linear_decay: Option<f64>,
    pub subreset: Option<f64>,
    pub conduct: f64,
    pub surrogate: Surrogate,
}
impl Default for GateConfig {
    fn default() -> Self {
        Self {
            channels: None,
            tau: 0.25,
            threshold: 0.5,
            linear_decay: None,
            subreset: None,
            conduct: 0.5,
            surrogate: Surrogate::Sigmoid { alpha: 4. },
        }
    }
}
#[derive(Debug, Clone)]
pub struct GatedState {
    pub voltage: Tensor,
    pub spike: Tensor,
    pub position: usize,
}
impl super::online::OnlineState for GatedState {
    fn truncated(&self) -> Result<Self> {
        if !finite(&self.voltage) || !finite(&self.spike) {
            return Err(invalid());
        }
        Ok(Self {
            voltage: self.voltage.detach(),
            spike: self.spike.detach(),
            position: self.position,
        })
    }
}
#[derive(Debug)]
pub struct GatedLif {
    mode: crate::nn::StepMode,
    stream: RefCell<Option<GatedState>>,
    parameters: Vec<(String, Tensor)>,
    steps: usize,
    config: GateConfig,
}
impl GatedLif {
    pub fn new(steps: usize, cfg: GateConfig, rng: &mut Rng) -> Result<Self> {
        cfg.surrogate.validate()?;
        let n = cfg.channels.unwrap_or(1);
        let total = steps
            .checked_mul(n)
            .filter(|v| *v > 0 && *v <= isize::MAX as usize / 8)
            .ok_or_else(invalid)?;
        let shape = cfg.channels.into_iter().collect::<Vec<_>>();
        let mut parameters = Vec::with_capacity(8);
        let logit = |x: f64| -> Result<f64> {
            if !(x > 0. && x < 1.) {
                return Err(invalid());
            }
            Ok(x.ln() - (-x).ln_1p())
        };
        let init = [
            ("tau", logit(cfg.tau)?),
            ("v_threshold", logit(cfg.threshold)?),
            (
                "linear_decay",
                logit(
                    cfg.linear_decay
                        .unwrap_or(cfg.threshold / (steps as f64 * 2.)),
                )?,
            ),
            ("v_subreset", logit(cfg.subreset.unwrap_or(cfg.threshold))?),
        ];
        let conduct = logit(cfg.conduct)?;
        for name in ["alpha", "beta", "gamma"] {
            parameters.push((
                name.to_string(),
                Tensor::parameter(
                    (0..n).map(|_| 0.2 * (rng.uniform() - 0.5)).collect(),
                    shape.clone(),
                )?,
            ));
        }
        for (name, value) in init {
            parameters.push((
                name.into(),
                trainable(Tensor::full(&shape, value, DType::F64)?)?,
            ))
        }
        let mut dims = shape;
        dims.insert(0, steps);
        parameters.push((
            "conduct".into(),
            Tensor::parameter(vec![conduct; total], dims)?,
        ));
        Ok(Self {
            parameters,
            steps,
            mode: crate::nn::StepMode::BatchFirst,
            stream: RefCell::new(None),
            config: cfg,
        })
    }
    fn scan(
        &self,
        x: &Tensor,
        initial: Option<&GatedState>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, GatedState)> {
        let shape = x.shape();
        let pos = initial.map_or(0, |s| s.position);
        if shape.len() < 2
            || shape.contains(&0)
            || !x.dtype().is_floating()
            || !finite(x)
            || pos >= self.steps
            || shape[0] > self.steps - pos
        {
            return Err(invalid());
        }
        let frame = &shape[1..];
        let mut dims = vec![1; frame.len()];
        if let Some(n) = self.config.channels {
            if frame.get(1) != Some(&n) {
                return Err(invalid());
            }
            dims[1] = n;
        }
        let value = |i: usize| {
            let (name, p) = &self.parameters[i];
            parameter(state, name, p, x.dtype())?.sigmoid()
        };
        let field = |i| value(i)?.reshape(&dims);
        let complement = |t: &Tensor| t.neg()?.add_scalar(1.);
        let (a, b, g) = (field(0)?, field(1)?, field(2)?);
        let retention = complement(&a.mul(&complement(&field(3)?)?)?)?;
        let th = field(4)?;
        let linear = complement(&a)?.mul(&field(5)?)?;
        let reset = complement(&g)?.mul(&field(6)?)?;
        let conduct = value(7)?;
        let (mut v, mut spike) = if let Some(s) = initial {
            if [&s.voltage, &s.spike]
                .iter()
                .any(|z| z.shape() != frame || z.dtype() != x.dtype() || !finite(z))
            {
                return Err(invalid());
            }
            (s.voltage.clone(), s.spike.clone())
        } else {
            let zero = Tensor::full(frame, 0., x.dtype())?;
            (zero.clone(), zero)
        };
        let mut all = Vec::with_capacity(shape[0]);
        for t in 0..shape[0] {
            let k = conduct.select(0, (pos + t) as isize)?.reshape(&dims)?;
            let input = x
                .select(0, t as isize)?
                .mul(&complement(&b.mul(&complement(&k)?)?)?)?;
            let retained = retention.mul(&v)?;
            v = retained
                .sub(&linear)?
                .add(&input)?
                .sub(&retained.mul(&g)?.mul(&spike)?)?
                .sub(&reset.mul(&spike)?)?;
            if !finite(&v) {
                return Err(invalid());
            }
            spike = self.config.surrogate.spike(&v.sub(&th)?)?;
            all.push(spike.clone());
        }
        Ok((
            Tensor::stack(&all, 0)?,
            GatedState {
                voltage: v,
                spike,
                position: pos + shape[0],
            },
        ))
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&GatedState>,
    ) -> Result<(Tensor, GatedState)> {
        self.scan(x, initial, None)
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&GatedState>,
    ) -> Result<(Tensor, GatedState)> {
        let (y, s) = self.scan(&x.unsqueeze(0)?, initial, None)?;
        Ok((y.squeeze(Some(0))?, s))
    }
}
impl GatedLif {
    pub fn state(&self) -> Option<GatedState> {
        self.stream.borrow().clone()
    }
    pub fn reset(&self) {
        self.stream.replace(None);
    }
    pub fn detach_state(&self) {
        if let Some(s) = self.stream.borrow_mut().as_mut() {
            s.spike = s.spike.detach();
            s.voltage = s.voltage.detach();
        }
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        let (out, next) = self.single_step_with_state(x, self.state().as_ref())?;
        self.stream.replace(Some(next));
        Ok(out)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (out, next) = self.multi_step_with_state(x, self.state().as_ref())?;
        self.stream.replace(Some(next));
        Ok(out)
    }
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        if self.mode == crate::nn::StepMode::Single {
            self.scan(x, None, state).map(|o| o.0)
        } else {
            self.forward_sequence(x, state)
        }
    }
}
impl crate::nn::TemporalMemory for GatedLif {
    stream_memory!(stream, "gated");
}
impl SpikingCell for GatedLif {
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn forward_sequence(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        if x.shape().first() != Some(&self.steps) {
            return Err(invalid());
        }
        self.scan(x, None, state).map(|p| p.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        self.parameters.clone()
    }
}
temporal_layer!(GatedLif);

impl crate::nn::TemporalMemory for Psn {
    stream_memory!(stream, "history");
}
