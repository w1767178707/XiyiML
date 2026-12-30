//! Time-major CPU encoders. Population codes and poisson_pass support gradients.
mod stream;
use crate::{
    DType, Error, Result, Tensor,
    random::{Rng, RngState},
};
pub use stream::{
    EncoderState, Period, Periodic, StatefulEncoder, StatelessEncoder, WeightedPhase,
};

fn invalid() -> Error {
    Error::InvalidArgument(
        "expected finite, nonempty floating input and a positive encoding length".into(),
    )
}
fn values(input: &Tensor, steps: usize, unit: bool) -> Result<(Vec<f64>, Vec<usize>, Vec<f64>)> {
    let mut shape = input.shape();
    let v = input.data();
    if !input.dtype().is_floating()
        || steps == 0
        || v.is_empty()
        || v.iter()
            .any(|x| !x.is_finite() || unit && !(0.0..=1.0).contains(x))
    {
        return Err(invalid());
    }
    let n = steps.checked_mul(v.len()).ok_or_else(invalid)?;
    let mut output = Vec::new();
    output.try_reserve_exact(n).map_err(|_| invalid())?;
    shape.insert(0, steps);
    Ok((v, shape, output))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Latency {
    Linear,
    Logarithmic,
}
impl Latency {
    /// Exactly one spike per element, including the final frame for zero intensity.
    pub fn encode(self, input: &Tensor, steps: usize) -> Result<Tensor> {
        let (v, shape, mut y) = values(input, steps, true)?;
        y.resize(v.len() * steps, 0.);
        let last = (steps - 1) as f64;
        for (i, &x) in v.iter().enumerate() {
            let delay = match self {
                Self::Linear => {
                    let remaining = super::storage_scalar(1. - x, input.dtype());
                    super::storage_scalar(last * remaining, input.dtype())
                }
                Self::Logarithmic if x == 0. => last,
                Self::Logarithmic if input.dtype() != DType::F64 => {
                    let x = x as f32;
                    let a = x.ln();
                    let b = (-x).ln_1p() - last as f32;
                    -f64::from(a.max(b) + (-(a - b).abs()).exp().ln_1p())
                }
                Self::Logarithmic => -(x + (1. - x) * (-last).exp()).ln(),
            };
            let t = (delay.round_ties_even() as usize).min(steps - 1);
            y[t * v.len() + i] = 1.;
        }
        Tensor::new_with_dtype(y, shape, input.dtype())
    }
}

#[derive(Clone, Debug)]
pub struct PoissonEncoder {
    rng: std::cell::RefCell<Rng>,
}
impl PoissonEncoder {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: std::cell::RefCell::new(Rng::new(seed)),
        }
    }
    pub fn state(&self) -> RngState {
        self.rng.borrow().snapshot()
    }
    pub fn restore(&self, state: &RngState) -> Result<()> {
        self.rng.borrow_mut().restore(state)
    }
    pub fn single_step(&mut self, input: &Tensor) -> Result<Tensor> {
        self.encode(input, 1)?.squeeze(Some(0))
    }
    /// Independent Bernoulli samples with probability equal to the supplied frame.
    pub fn encode(&mut self, input: &Tensor, steps: usize) -> Result<Tensor> {
        self.draw(input, steps, true)
    }
    fn draw(&self, input: &Tensor, steps: usize, strict: bool) -> Result<Tensor> {
        let (v, shape, mut y) = values(input, steps, strict)?;
        let mut rng = self.rng.borrow().clone();
        for _ in 0..steps {
            y.extend(v.iter().map(|&p| f64::from(rng.uniform() < p)));
        }
        let output = Tensor::new_with_dtype(y, shape, input.dtype())?;
        self.rng.replace(rng);
        Ok(output)
    }
    /// Rates in Hz, time in seconds. Emit one event if the interval has any arrivals.
    pub fn rates(&mut self, hz: &Tensor, dt: f64, steps: usize) -> Result<Tensor> {
        if !dt.is_finite()
            || dt <= 0.
            || !hz.dtype().is_floating()
            || hz.data().iter().any(|&x| x < 0. || !x.is_finite())
        {
            return Err(invalid());
        }
        let p = crate::no_grad(|| hz.scale(-dt)?.expm1()?.neg())?;
        self.encode(&p, steps)
    }
}

/// Stateless Bernoulli comparison across all axes. Finite intensities outside
/// [0,1] saturate, as in rand_like(x) < x. The explicit encode method instead
/// checks probabilities and adds a time axis. Use poisson_pass for an STE.
impl crate::nn::Module for PoissonEncoder {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.draw(x, 1, false)?.squeeze(Some(0))
    }
    fn forward_with_state(
        &self,
        x: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.clone().forward(x)
    }
    fn forward_frames_with_state(
        &self,
        x: &Tensor,
        s: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward_with_state(x, s)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        vec![("sampler".into(), self.state())]
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        match s {
            [(name, value)] if name == "sampler" => self.restore(value),
            _ => Err(invalid()),
        }
    }
}

pub fn weighted_phase(input: &Tensor, bits: usize) -> Result<Tensor> {
    if !(1..=53).contains(&bits) {
        return Err(Error::InvalidArgument(
            "phase coding requires 1..=53 bits".into(),
        ));
    }
    let (mut rem, shape, mut y) = values(input, bits, true)?;
    if rem.iter().any(|&x| x > 1. - 2f64.powi(-(bits as i32))) {
        return Err(Error::InvalidArgument(
            "phase code input exceeds 1 - 2^-bits".into(),
        ));
    }
    let mut w = 0.5;
    for _ in 0..bits {
        for x in &mut rem {
            let s = f64::from(*x >= w);
            y.push(s);
            *x -= s * w;
        }
        w *= 0.5;
    }
    Tensor::new_with_dtype(y, shape, input.dtype())
}

pub fn decode_phase(spikes: &Tensor) -> Result<Tensor> {
    let shape = spikes.shape();
    if shape.is_empty() || shape.contains(&0) || shape[0] > 53 || !spikes.dtype().is_floating() {
        return Err(invalid());
    }
    let mut dims = vec![1; shape.len()];
    dims[0] = shape[0];
    let w = Tensor::new(
        (1..=shape[0]).map(|i| 2f64.powi(-(i as i32))).collect(),
        dims,
    )?;
    spikes
        .to_dtype(DType::F64)?
        .mul(&w)?
        .sum_dim(0, false)?
        .to_dtype(spikes.dtype())
}

/// First-order error feedback. Each lane retains its un-emitted residual.
pub fn sigma_delta(
    input: &Tensor,
    threshold: f64,
    initial: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let shape = input.shape();
    if shape.is_empty()
        || shape.contains(&0)
        || !threshold.is_finite()
        || threshold <= 0.
        || !input.dtype().is_floating()
    {
        return Err(invalid());
    }
    let width = input.numel() / shape[0];
    let mut r = match initial {
        Some(s) if s.shape() == shape[1..] && s.dtype() == input.dtype() => s.data(),
        Some(_) => return Err(invalid()),
        None => vec![0.; width],
    };
    let mut y = input.data();
    for frame in y.chunks_exact_mut(width) {
        for (x, a) in frame.iter_mut().zip(&mut r) {
            *a += *x;
            *x = (*a / threshold).trunc();
            *a = super::storage_scalar(*a - *x * threshold, input.dtype());
            if !a.is_finite() || super::storage_scalar(*x, input.dtype()) != *x {
                return Err(invalid());
            }
        }
    }
    Ok((
        Tensor::new_with_dtype(y, shape.clone(), input.dtype())?,
        Tensor::new_with_dtype(r, shape[1..].to_vec(), input.dtype())?,
    ))
}

/// A periodic source. Repetition and indexing preserve gradients to the period.
#[derive(Clone, Debug)]
pub struct PeriodicEncoder {
    period: Tensor,
    index: usize,
}
impl PeriodicEncoder {
    pub fn new(period: Tensor) -> Result<Self> {
        if period.ndim() == 0 || period.numel() == 0 {
            return Err(invalid());
        }
        Ok(Self { period, index: 0 })
    }
    pub fn reset(&mut self) {
        self.index = 0;
    }
    pub fn position(&self) -> usize {
        self.index
    }
    pub fn single_step(&mut self) -> Result<Tensor> {
        let frame = self.period.select(0, self.index as isize)?;
        self.index = (self.index + 1) % self.period.shape()[0];
        Ok(frame)
    }
    pub fn multi_step(&mut self, steps: usize) -> Result<Tensor> {
        let n = self.period.shape()[0];
        if steps == 0 || steps.checked_mul(self.period.numel() / n).is_none() {
            return Err(invalid());
        }
        let mut indices = Vec::new();
        indices.try_reserve_exact(steps).map_err(|_| invalid())?;
        indices.extend((0..steps).map(|i| (self.index + i) % n));
        let y = self.period.index_select(0, &indices)?;
        self.index = (self.index + steps) % n;
        Ok(y)
    }
}

impl PoissonEncoder {
    /// Bernoulli forward with a straight-through probability gradient.
    pub fn poisson_pass(&self, p: &Tensor) -> Result<Tensor> {
        let spikes = self.draw(p, 1, true)?.squeeze(Some(0))?;
        if !p.requires_grad() || !crate::is_grad_enabled() {
            return Ok(spikes);
        }
        Tensor::operation_with_graph(
            spikes.data(),
            p.shape(),
            vec![p.clone()],
            |g| Ok(vec![g.to_vec()]),
            |g| Ok(vec![g.clone()]),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopulationMode {
    Analog,
    Deterministic,
    Poisson,
}

#[derive(Debug)]
pub struct PopulationEncoder {
    pub mean: Tensor,
    pub std: Tensor,
    steps: usize,
    mode: PopulationMode,
    sampler: PoissonEncoder,
}
impl PopulationEncoder {
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn mode(&self) -> PopulationMode {
        self.mode
    }

    pub fn new(
        features: usize,
        population: usize,
        steps: usize,
        range: (f64, f64),
        std: f64,
        mode: PopulationMode,
        seed: u64,
    ) -> Result<Self> {
        let size = features
            .checked_mul(population)
            .filter(|n| *n > 0)
            .ok_or_else(invalid)?;
        if steps == 0
            || !range.0.is_finite()
            || !range.1.is_finite()
            || range.0 > range.1
            || !std.is_finite()
            || std <= 0.
            || steps.checked_mul(size).is_none()
        {
            return Err(invalid());
        }
        let mut means = Vec::new();
        means.try_reserve_exact(size).map_err(|_| invalid())?;
        for n in 0..size {
            let a = (n % population) as f64 / (population - 1).max(1) as f64;
            means.push((1. - a) * range.0 + a * range.1);
        }
        let dims = [1, features, population];
        Ok(Self {
            mean: Tensor::parameter(means, dims)?,
            std: Tensor::parameter(vec![std; size], dims)?,
            steps,
            mode,
            sampler: PoissonEncoder::new(seed),
        })
    }
    fn run(&self, x: &Tensor, state: Option<&crate::func::FunctionalState<'_>>) -> Result<Tensor> {
        let (m, s) = match state {
            Some(p) => (p.get("mean")?, p.get("std")?),
            None => (&self.mean, &self.std),
        };
        let dims = m.shape();
        if x.ndim() != 2
            || x.numel() == 0
            || dims.len() != 3
            || dims[0] != 1
            || dims.contains(&0)
            || !x.dtype().is_floating()
            || dims != self.mean.shape()
            || s.shape() != dims
            || x.shape()[1] != dims[1]
            || x.dtype() != m.dtype()
            || x.dtype() != s.dtype()
            || s.data().iter().any(|v| !v.is_finite() || *v <= 0.)
            || m.data()
                .iter()
                .chain(x.data().iter())
                .any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        let batch = x.shape()[0];
        let width = m.numel();
        let n = batch
            .checked_mul(width)
            .and_then(|n| n.checked_mul(self.steps))
            .ok_or_else(invalid)?;
        if n > isize::MAX as usize / 8 {
            return Err(invalid());
        }
        let activity = x
            .unsqueeze(2)?
            .sub(m)?
            .div(s)?
            .square()?
            .scale(-0.5)?
            .exp()?
            .reshape(&[batch, width])?;
        let input = activity.unsqueeze(0)?.expand(&[self.steps, batch, width])?;
        match self.mode {
            PopulationMode::Analog => Ok(input),
            PopulationMode::Poisson => {
                if state.is_some() {
                    return self.sampler.clone().poisson_pass(&input);
                }
                self.sampler.poisson_pass(&input)
            }
            PopulationMode::Deterministic => {
                super::Neuron::integrate_and_fire(super::NeuronConfig {
                    threshold: 0.999,
                    reset: super::Reset::Soft,
                    detach_reset: true,
                    surrogate: super::Surrogate::DeterministicPass,
                })?
                .multi_step(&input)
            }
        }
    }
    /// Return [time,batch,features * population]. Module::forward returns batch first.
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
}
impl crate::nn::Module for PopulationEncoder {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.encode(x)?.transpose(0, 1)
    }
    fn forward_with_state(
        &self,
        x: &Tensor,
        s: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.run(x, Some(s))?.transpose(0, 1)
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("mean".into(), self.mean.clone()),
            ("std".into(), self.std.clone()),
        ]
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.mean.clone(), self.std.clone()]
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        if self.mode == PopulationMode::Poisson {
            vec![("sampler".into(), self.sampler.state())]
        } else {
            vec![]
        }
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        match s {
            [(name, value)] if name == "sampler" && self.mode == PopulationMode::Poisson => {
                self.sampler.restore(value)
            }
            [] if self.mode != PopulationMode::Poisson => Ok(()),
            _ => Err(invalid()),
        }
    }
}
