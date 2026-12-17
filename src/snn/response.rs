use super::{Neuron, SpikingCell, Surrogate};
use crate::{DType, Error, Result, Tensor, func::FunctionalState, is_grad_enabled};
use std::cell::RefCell;
mod backward;

/// Sampled spike-response kernels. The first input tap is the current frame.
/// Feedback and threshold taps start at a lag of one frame.
#[derive(Clone, Debug)]
pub struct SrmConfig {
    /// One row per number of complete frames since last firing. The final
    /// row applies to longer intervals and to cells that have never fired.
    pub epsilon: Vec<Vec<f64>>,
    pub eta: Vec<f64>,
    pub threshold_kernel: Vec<f64>,
    pub resting: f64,
    pub threshold: f64,
    pub absolute_refractory: usize,
    pub surrogate: Surrogate,
    pub detach_reset: bool,
    pub trainable: bool,
}
impl Default for SrmConfig {
    fn default() -> Self {
        Self {
            epsilon: vec![vec![0.5, 1., 0.75, 0.5, 0.25]],
            eta: vec![-1., -0.5, -0.25],
            threshold_kernel: vec![0.4, 0.2, 0.1],
            resting: 0.,
            threshold: 1.,
            absolute_refractory: 1,
            surrogate: Surrogate::Sigmoid { alpha: 4. },
            detach_reset: false,
            trainable: true,
        }
    }
}

/// Input and spike history are newest first. Age is an I64 tensor, saturated
/// once all age-dependent kernels and the absolute refractory period expire.
#[derive(Clone, Debug)]
pub struct SrmState {
    pub inputs: Tensor,
    pub spikes: Tensor,
    pub age: Tensor,
    pub voltage: Tensor,
}
impl SrmState {
    pub fn detach(&self) -> Self {
        Self {
            inputs: self.inputs.detach(),
            spikes: self.spikes.detach(),
            age: self.age.detach(),
            voltage: self.voltage.detach(),
        }
    }
}

#[derive(Debug)]
pub struct Srm {
    kernels: [Tensor; 3],
    resting: f64,
    threshold: f64,
    refractory: usize,
    detach_reset: bool,
    surrogate: Surrogate,
    state: RefCell<Option<SrmState>>,
}
const NAMES: [&str; 3] = ["epsilon", "eta", "threshold_kernel"];

impl Neuron {
    pub fn srm(config: SrmConfig, dtype: DType) -> Result<Srm> {
        config.surrogate.validate()?;
        let rows = config.epsilon.len();
        let taps = config.epsilon.first().map_or(0, Vec::len);
        if !dtype.is_floating()
            || !config.threshold.is_finite()
            || !config.resting.is_finite()
            || config.absolute_refractory > i64::MAX as usize
            || taps == 0
            || config.epsilon.iter().any(|k| k.len() != taps)
            || config.eta.is_empty()
            || config.threshold_kernel.is_empty()
        {
            return Err(invalid());
        }
        let tensor = |v: Vec<f64>, shape: Vec<usize>| {
            if v.iter()
                .any(|&x| !x.is_finite() || !dtype.can_represent_finite(x))
            {
                return Err(invalid());
            }
            let t = Tensor::new_with_dtype(v, shape, dtype)?;
            t.set_requires_grad(config.trainable)?;
            Ok(t)
        };
        let eta_len = config.eta.len();
        let theta_len = config.threshold_kernel.len();
        let kernels = [
            tensor(
                config.epsilon.into_iter().flatten().collect(),
                vec![rows, taps],
            )?,
            tensor(config.eta, vec![eta_len])?,
            tensor(config.threshold_kernel, vec![theta_len])?,
        ];
        Ok(Srm {
            kernels,
            resting: config.resting,
            threshold: config.threshold,
            refractory: config.absolute_refractory,
            detach_reset: config.detach_reset,
            surrogate: config.surrogate,
            state: RefCell::new(None),
        })
    }
}

fn invalid() -> Error {
    Error::InvalidArgument("invalid SRM kernel, input or history".into())
}

impl Srm {
    pub fn resting(&self) -> f64 {
        self.resting
    }
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
    pub fn absolute_refractory(&self) -> usize {
        self.refractory
    }
    pub fn surrogate(&self) -> Surrogate {
        self.surrogate
    }
    pub fn detach_reset(&self) -> bool {
        self.detach_reset
    }
    pub fn state(&self) -> Option<SrmState> {
        self.state.borrow().clone()
    }
    pub fn voltage(&self) -> Option<Tensor> {
        self.state.borrow().as_ref().map(|s| s.voltage.clone())
    }
    pub fn reset(&self) {
        self.state.replace(None);
    }
    pub fn detach_state(&self) {
        let state = self.state().map(|s| s.detach());
        self.state.replace(state);
    }
    pub fn parameters(&self) -> Vec<Tensor> {
        self.kernels.to_vec()
    }
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        NAMES
            .into_iter()
            .zip(&self.kernels)
            .map(|(name, t)| (name.into(), t.clone()))
            .collect()
    }
    pub fn single_step(&self, input: &Tensor) -> Result<Tensor> {
        let (s, state) = self.single_step_with_state(input, self.state().as_ref())?;
        self.state.replace(Some(state));
        Ok(s)
    }
    pub fn multi_step(&self, input: &Tensor) -> Result<Tensor> {
        let (s, state) = self.multi_step_with_state(input, self.state().as_ref())?;
        self.state.replace(Some(state));
        Ok(s)
    }
    pub fn single_step_with_state(
        &self,
        input: &Tensor,
        initial: Option<&SrmState>,
    ) -> Result<(Tensor, SrmState)> {
        let (s, state) = self.multi_step_with_state(&input.unsqueeze(0)?, initial)?;
        Ok((s.squeeze(Some(0))?, state))
    }
    pub fn multi_step_with_state(
        &self,
        input: &Tensor,
        initial: Option<&SrmState>,
    ) -> Result<(Tensor, SrmState)> {
        self.run(input, initial, self.kernels.each_ref())
    }

    pub(super) fn run(
        &self,
        input: &Tensor,
        initial: Option<&SrmState>,
        kernels: [&Tensor; 3],
    ) -> Result<(Tensor, SrmState)> {
        let dtype = input.dtype();
        let shape = input.shape();
        if shape.is_empty() || shape.contains(&0) || !dtype.is_floating() {
            return Err(Error::InvalidShape(
                "SRM expects a nonempty floating time-major sequence".into(),
            ));
        }
        for (own, k) in self.kernels.iter().zip(kernels) {
            if k.dtype() != dtype
                || k.shape() != own.shape()
                || k.data().iter().any(|v| !v.is_finite())
            {
                return Err(invalid());
            }
        }
        let frame = &shape[1..];
        let width = input.numel() / shape[0];
        let rows = kernels[0].shape()[0];
        let taps = kernels[0].shape()[1];
        let lags = kernels[1].numel().max(kernels[2].numel());
        let max_age = self.refractory.max(rows - 1);
        let history_shape = |length| {
            [length]
                .into_iter()
                .chain(frame.iter().copied())
                .collect::<Vec<_>>()
        };
        let (inputs, spikes, age) = if let Some(s) = initial {
            if s.inputs.shape() != history_shape(taps - 1)
                || s.spikes.shape() != history_shape(lags)
                || s.age.shape() != frame
                || s.voltage.shape() != frame
                || s.age.dtype() != DType::I64
                || s.spikes.dtype() != dtype
                || s.spikes.data().iter().any(|&x| x != 0. && x != 1.)
                || [&s.inputs, &s.voltage]
                    .iter()
                    .any(|t| t.dtype() != dtype || t.data().iter().any(|x| !x.is_finite()))
            {
                return Err(invalid());
            }
            (s.inputs.clone(), s.spikes.clone(), s.age.data_i64()?)
        } else {
            (
                Tensor::full(&history_shape(taps - 1), 0., dtype)?,
                Tensor::full(&history_shape(lags), 0., dtype)?,
                vec![max_age as i64; width],
            )
        };
        if age.iter().any(|&a| a < 0 || a as usize > max_age) {
            return Err(invalid());
        }
        let track = is_grad_enabled()
            && kernels
                .into_iter()
                .chain([input, &inputs, &spikes])
                .any(Tensor::requires_grad);
        let history = History {
            inputs,
            spikes,
            age,
            rows,
            taps,
            lags,
            max_age,
            width,
        };
        if track {
            self.numeric::<true>(input, history, kernels)
        } else {
            self.numeric::<false>(input, history, kernels)
        }
    }
}

#[derive(Clone)]
struct History {
    inputs: Tensor,
    spikes: Tensor,
    age: Vec<i64>,
    rows: usize,
    taps: usize,
    lags: usize,
    max_age: usize,
    width: usize,
}
impl History {
    fn tick(&mut self, output: &[f64]) {
        for (age, &s) in self.age.iter_mut().zip(output) {
            *age = if s != 0. {
                0
            } else {
                age.saturating_add(1).min(self.max_age as i64)
            };
        }
    }
    fn finish(
        self,
        input: &Tensor,
        inputs: Tensor,
        spikes: Tensor,
        voltage: Tensor,
    ) -> Result<SrmState> {
        let frame = input.shape()[1..].to_vec();
        let cast = |t: Tensor, shape: &[usize]| t.reshape(shape)?.to_dtype(input.dtype());
        let voltage = cast(voltage, &frame)?;
        if voltage.data().iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        Ok(SrmState {
            inputs: cast(inputs, &self.inputs.shape())?,
            spikes: cast(spikes, &self.spikes.shape())?,
            age: Tensor::from_i64(self.age, frame)?,
            voltage,
        })
    }
}

impl Srm {
    fn graph(
        &self,
        input: &Tensor,
        mut h: History,
        kernels: [&Tensor; 3],
    ) -> Result<(Tensor, SrmState)> {
        let [eps, eta, theta] = kernels;
        let steps = input.shape()[0];
        let x = input.reshape(&[steps, h.width])?.to_dtype(DType::F64)?;
        if x.data().iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        let eps = eps.to_dtype(DType::F64)?;
        let eta = eta.to_dtype(DType::F64)?.unsqueeze(1)?;
        let theta = theta.to_dtype(DType::F64)?.unsqueeze(1)?;
        let mut xs = h
            .inputs
            .reshape(&[h.taps - 1, h.width])?
            .to_dtype(DType::F64)?;
        let mut ys = h.spikes.reshape(&[h.lags, h.width])?.to_dtype(DType::F64)?;
        if self.detach_reset {
            ys = ys.detach();
        }
        let mut output = Vec::with_capacity(steps);
        let mut v = Tensor::scalar(0.);
        for t in 0..steps {
            let window = Tensor::concat(&[x.narrow(0, t, 1)?, xs], 0)?;
            let filter = if h.rows == 1 {
                eps.transpose(0, 1)?
            } else {
                let rows = h
                    .age
                    .iter()
                    .map(|&a| (a as usize).min(h.rows - 1))
                    .collect::<Vec<_>>();
                eps.index_select(0, &rows)?.transpose(0, 1)?
            };
            let feedback = |k: &Tensor| ys.narrow(0, 0, k.numel())?.mul(k)?.sum_dim(0, false);
            v = window
                .mul(&filter)?
                .sum_dim(0, false)?
                .add_scalar(self.resting)?
                .add(&feedback(&eta)?)?;
            let over = v.sub(&feedback(&theta)?.add_scalar(self.threshold)?)?;
            if over.data().iter().any(|x| !x.is_finite())
                || v.data()
                    .iter()
                    .any(|&x| !input.dtype().can_represent_finite(x))
            {
                return Err(invalid());
            }
            let allowed = Tensor::new(
                h.age
                    .iter()
                    .map(|&a| f64::from(a as usize >= self.refractory))
                    .collect(),
                [h.width],
            )?;
            let spike = self.surrogate.spike(&over)?.mul(&allowed)?;
            h.tick(&spike.data());
            let feedback = if self.detach_reset {
                spike.detach()
            } else {
                spike.clone()
            };
            ys = Tensor::concat(&[feedback.unsqueeze(0)?, ys.narrow(0, 0, h.lags - 1)?], 0)?;
            xs = window.narrow(0, 0, h.taps - 1)?;
            output.push(spike);
        }
        let result = Tensor::stack(&output, 0)?
            .reshape(&input.shape())?
            .to_dtype(input.dtype())?;
        Ok((result, h.finish(input, xs, ys, v)?))
    }

    fn numeric<const TRACK: bool>(
        &self,
        input: &Tensor,
        mut h: History,
        kernels: [&Tensor; 3],
    ) -> Result<(Tensor, SrmState)> {
        let dtype = input.dtype();
        let mut trace = TRACK.then(|| backward::Trace::new(self, input, &h, kernels));
        let [eps, eta, theta] = kernels.map(Tensor::data);
        let mut xs = h.inputs.data();
        let mut ys = h.spikes.data();
        let mut v = vec![0.; h.width];
        let mut out = input.data();
        let mut frame = vec![0.; h.width];
        let mut feedback = vec![0.; h.width];
        let accumulate = |values: &mut [f64], history: &[f64], kernel: &[f64]| {
            values.fill(0.);
            for (lag, &tap) in history.chunks_exact(values.len()).zip(kernel) {
                for (y, &x) in values.iter_mut().zip(lag) {
                    *y += tap * x;
                }
            }
        };
        for u in out.chunks_exact_mut(h.width) {
            accumulate(&mut feedback, &ys, &eta);
            accumulate(&mut frame, &ys, &theta);
            for i in 0..h.width {
                let row = (h.age[i] as usize).min(h.rows - 1) * h.taps;
                let mut response = eps[row] * u[i];
                for lag in 1..h.taps {
                    response += eps[row + lag] * xs[(lag - 1) * h.width + i];
                }
                v[i] = response + self.resting + feedback[i];
                let over = v[i] - (frame[i] + self.threshold);
                if !over.is_finite() || !dtype.can_represent_finite(v[i]) {
                    return Err(invalid());
                }
                let allowed = h.age[i] as usize >= self.refractory;
                if let Some(trace) = &mut trace {
                    trace.record(row, over, allowed);
                }
                frame[i] = f64::from(allowed && over >= 0.);
            }
            if !xs.is_empty() {
                xs.copy_within(..(h.taps - 2) * h.width, h.width);
                xs[..h.width].copy_from_slice(u);
            }
            ys.copy_within(..(h.lags - 1) * h.width, h.width);
            ys[..h.width].copy_from_slice(&frame);
            h.tick(&frame);
            u.copy_from_slice(&frame);
        }
        if let Some(trace) = trace {
            return trace.finish(h, out, v, [eps, eta, theta]);
        }
        let flat = |values: Vec<f64>| {
            let n = values.len();
            Tensor::new(values, [n])
        };
        Ok((
            Tensor::new_with_dtype(out, input.shape(), input.dtype())?,
            h.finish(input, flat(xs)?, flat(ys)?, flat(v)?)?,
        ))
    }
}

impl SpikingCell for Srm {
    fn stream_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        Some(self)
    }
    fn stream_step(&self, x: &Tensor) -> Result<Tensor> {
        self.single_step(x)
    }
    fn forward_sequence(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        let kernels = match state {
            Some(s) => [s.get(NAMES[0])?, s.get(NAMES[1])?, s.get(NAMES[2])?],
            None => self.kernels.each_ref(),
        };
        self.run(input, None, kernels).map(|v| v.0)
    }
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_parameters()
    }
}

impl crate::nn::TemporalMemory for Srm {
    stream_memory!(state, "state");
}
