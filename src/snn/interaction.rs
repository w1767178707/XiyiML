//! Grouped one-step feedback, power-law noise and non-spiking readout.
use super::{Neuron, NeuronConfig, Reset, base::Charge};
use crate::{
    DType, Error, Result, Tensor, fft,
    func::FunctionalState,
    nn::{Module, functional},
    random::{Rng, RngState},
};
use std::cell::{Cell, RefCell};

fn invalid() -> Error {
    Error::InvalidArgument("invalid population, dynamics, input, parameter or noise".into())
}
fn finite(t: &Tensor) -> bool {
    t.data().iter().all(|x| x.is_finite())
}

/// Independent real processes [channels, samples]. fmin is in cycles/sample.
pub fn powerlaw_psd_gaussian(
    beta: f64,
    channels: usize,
    samples: usize,
    fmin: f64,
    rng: &mut Rng,
) -> Result<Tensor> {
    if !beta.is_finite()
        || !(0.0..=0.5).contains(&fmin)
        || channels == 0
        || samples == 0
        || channels
            .checked_mul(samples)
            .is_none_or(|n| n > isize::MAX as usize / 8)
    {
        return Err(invalid());
    }
    let mut next = rng.clone();
    let bins = samples / 2 + 1;
    let first = ((fmin * samples as f64).ceil() as usize)
        .max(1)
        .min((bins - 1).max(1));
    let mut scale = Vec::new();
    scale.try_reserve_exact(bins).map_err(|_| invalid())?;
    scale.extend((0..bins).map(|i| (i.max(first) as f64 / samples as f64).powf(-0.5 * beta)));
    let even = samples.is_multiple_of(2);
    let sigma = if samples == 1 {
        1.
    } else {
        2. * scale
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, s)| {
                let q = if even && i == bins - 1 { 0.5 * s } else { *s };
                q * q
            })
            .sum::<f64>()
            .sqrt()
            / samples as f64
    };
    if !sigma.is_finite() || sigma <= 0. {
        return Err(invalid());
    }
    let mut draw = |imag: bool| -> Result<Tensor> {
        let mut y = Vec::new();
        y.try_reserve_exact(channels * bins)
            .map_err(|_| invalid())?;
        for _ in 0..channels {
            for (i, s) in scale.iter().enumerate() {
                let mut z = next.normal() * s;
                if i == 0 || (even && i == bins - 1) {
                    if imag {
                        z = 0.;
                    } else if samples > 1 {
                        z *= std::f64::consts::SQRT_2;
                    }
                }
                y.push(z);
            }
        }
        Tensor::new(y, [channels, bins])
    };
    let spectrum = fft::ComplexTensor::new(draw(false)?, draw(true)?)?;
    let result =
        fft::irfft(&spectrum, Some(samples), -1, fft::FftNorm::Backward)?.scale(1. / sigma)?;
    if !finite(&result) {
        return Err(invalid());
    }
    *rng = next;
    Ok(result)
}

#[derive(Debug, Clone, Copy)]
pub enum IlcKind {
    If,
    Lif { v_decay: f64 },
    CubaLif { c_decay: f64, v_decay: f64 },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decode {
    Sequence,
    Max,
    MaxAbs,
    Mean,
    Last,
}
#[derive(Debug, Clone, Copy)]
pub struct NoiseConfig {
    pub sigma_init: f64,
    pub beta: f64,
    pub fmin: f64,
    pub seed: u64,
}
impl Default for NoiseConfig {
    fn default() -> Self {
        Self {
            sigma_init: 0.5,
            beta: 0.,
            fmin: 0.,
            seed: 0,
        }
    }
}
#[derive(Debug)]
struct Noise {
    cfg: NoiseConfig,
    rng: Rng,
    queue: Option<Tensor>,
    step: Tensor,
    loaded: Option<Tensor>,
    last: Option<Tensor>,
}
#[derive(Debug)]
struct Feedback {
    actions: usize,
    population: usize,
    weight: Tensor,
    bias: Tensor,
}

#[derive(Debug)]
pub struct Interaction {
    nodes: usize,
    dtype: Cell<DType>,
    config: NeuronConfig,
    kind: IlcKind,
    feedback: Option<Feedback>,
    noise: RefCell<Option<Noise>>,
    decode: Option<Decode>,
    sigma: Option<Tensor>,
    train: bool,
}

impl Interaction {
    pub(super) fn base(
        nodes: usize,
        dtype: DType,
        kind: IlcKind,
        config: NeuronConfig,
    ) -> Result<Self> {
        let valid = |d: f64| (0.0..=1.).contains(&d);
        let ok = match kind {
            IlcKind::If => true,
            IlcKind::Lif { v_decay } => valid(v_decay),
            IlcKind::CubaLif { v_decay, c_decay } => valid(v_decay) && valid(c_decay),
        };
        if nodes == 0 || nodes > isize::MAX as usize / 16 || !dtype.is_floating() || !ok {
            return Err(invalid());
        }
        let config = config.for_dtype(dtype);
        Neuron::integrate_and_fire(config)?;
        Ok(Self {
            nodes,
            dtype: Cell::new(dtype),
            config,
            kind,
            feedback: None,
            noise: RefCell::new(None),
            decode: None,
            sigma: None,
            train: true,
        })
    }
    /// Each action has an independent learned [population, population] matrix.
    pub fn ilc(
        actions: usize,
        population: usize,
        kind: IlcKind,
        config: NeuronConfig,
        dtype: DType,
        rng: &mut Rng,
    ) -> Result<Self> {
        let nodes = actions.checked_mul(population).ok_or_else(invalid)?;
        let mut model = Self::base(nodes, dtype, kind, config)?;
        let count = nodes
            .checked_mul(population)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .ok_or_else(invalid)?;
        let bound = 1. / (population as f64).sqrt();
        let mut init = |n: usize, shape: Vec<usize>| -> Result<Tensor> {
            let mut v = Vec::new();
            v.try_reserve_exact(n).map_err(|_| invalid())?;
            v.extend((0..n).map(|_| (2. * rng.uniform() - 1.) * bound));
            let t = Tensor::new_with_dtype(v, shape, dtype)?;
            t.set_requires_grad(true)?;
            Ok(t)
        };
        model.feedback = Some(Feedback {
            actions,
            population,
            weight: init(count, vec![nodes, 1, population])?,
            bias: init(nodes, vec![nodes])?,
        });
        Ok(model)
    }
    pub fn noisy_cuba(
        nodes: usize,
        c_decay: f64,
        v_decay: f64,
        config: NeuronConfig,
        noise: NoiseConfig,
        dtype: DType,
    ) -> Result<Self> {
        Self::base(nodes, dtype, IlcKind::CubaLif { v_decay, c_decay }, config)?.with_noise(noise)
    }
    pub fn noisy_non_spiking_if(
        nodes: usize,
        decode: Decode,
        noise: NoiseConfig,
        dtype: DType,
    ) -> Result<Self> {
        let mut model = Self::base(nodes, dtype, IlcKind::If, Default::default())?;
        model.decode = Some(decode);
        model.with_noise(noise)
    }
    pub fn with_noise(mut self, cfg: NoiseConfig) -> Result<Self> {
        if !cfg.sigma_init.is_finite()
            || cfg.sigma_init < 0.
            || !cfg.beta.is_finite()
            || !(0.0..=0.5).contains(&cfg.fmin)
        {
            return Err(invalid());
        }
        let amplitude = cfg.sigma_init / (self.nodes as f64).sqrt();
        if !self.dtype.get().can_represent_finite(amplitude) {
            return Err(invalid());
        }
        if self.decode.is_some() {
            let sigma = Tensor::full(&[self.nodes], amplitude, self.dtype.get())?;
            sigma.set_requires_grad(true)?;
            self.sigma = Some(sigma);
        }
        self.noise.replace(Some(Noise {
            cfg,
            rng: Rng::new(cfg.seed),
            queue: None,
            step: Tensor::from_i64(vec![0], vec![])?,
            loaded: None,
            last: None,
        }));
        Ok(self)
    }
    fn channels(&self) -> usize {
        if self.decode.is_some() {
            self.nodes
        } else {
            2 * self.nodes
        }
    }
    fn draw(&self, steps: usize, cfg: NoiseConfig, rng: &mut Rng) -> Result<Tensor> {
        let y = powerlaw_psd_gaussian(cfg.beta, self.channels(), steps, cfg.fmin, rng)?
            .transpose(0, 1)?
            .to_dtype(self.dtype.get())?;
        if !finite(&y) {
            return Err(invalid());
        }
        Ok(y)
    }
    /// Generate one continuous trace and split it into calls sharing noise across the batch.
    pub fn reset_noise(&self, segments: usize, steps: usize) -> Result<()> {
        let mut state = self.noise.borrow_mut();
        let n = state.as_mut().ok_or_else(invalid)?;
        let mut rng = n.rng.clone();
        let total = segments.checked_mul(steps).ok_or_else(invalid)?;
        let q = self
            .draw(total, n.cfg, &mut rng)?
            .reshape(&[segments, steps, self.channels()])?;
        n.rng = rng;
        n.queue = Some(q);
        n.step = Tensor::from_i64(vec![0], vec![])?;
        n.last = None;
        n.loaded = None;
        Ok(())
    }
    /// Replay `[B,T,channels]` or shared `[T,channels]` noise. Voltage channels come first.
    pub fn load_colored_noise(&self, x: &Tensor) -> Result<()> {
        let mut state = self.noise.borrow_mut();
        let n = state.as_mut().ok_or_else(invalid)?;
        if !(2..=3).contains(&x.ndim())
            || x.numel() == 0
            || x.shape().last() != Some(&self.channels())
            || x.dtype() != self.dtype.get()
            || !finite(x)
        {
            return Err(invalid());
        }
        n.loaded = Some(x.clone());
        Ok(())
    }
    pub fn cancel_load(&self) {
        if let Some(n) = self.noise.borrow_mut().as_mut() {
            n.loaded = None;
        }
    }
    pub fn get_colored_noise(&self) -> Option<Tensor> {
        self.noise
            .borrow()
            .as_ref()
            .and_then(|n| n.last.as_ref().map(Tensor::copy))
    }
    /// Start a fresh time-major sequence [T,B,actions * population].
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None, None)
    }
    pub(super) fn run(
        &self,
        x: &Tensor,
        state: Option<&FunctionalState<'_>>,
        custom: Option<&dyn Charge>,
    ) -> Result<Tensor> {
        let dims = x.shape();
        if dims.len() != 3
            || x.numel() == 0
            || dims[2] != self.nodes
            || x.dtype() != self.dtype.get()
            || !finite(x)
        {
            return Err(invalid());
        }
        let (t, b) = (dims[0], dims[1]);
        let param = |name: &str, value: &Tensor| -> Result<Tensor> {
            let v = if let Some(s) = state {
                s.get(name)?
            } else {
                value
            };
            if v.dtype() != self.dtype.get() || v.shape() != value.shape() || !finite(v) {
                return Err(invalid());
            }
            Ok(v.clone())
        };
        let sigma = self.sigma.as_ref().map(|v| param("sigma", v)).transpose()?;
        let conn = self
            .feedback
            .as_ref()
            .map(|f| -> Result<_> {
                Ok((
                    f,
                    param("conn.weight", &f.weight)?,
                    param("conn.bias", &f.bias)?,
                ))
            })
            .transpose()?;
        let mut next_rng = None;
        let mut advance = None;
        let mut amplitude = 0.;
        let noise = if let Some(n) = self.noise.borrow().as_ref().filter(|_| self.train) {
            amplitude = n.cfg.sigma_init / (self.nodes as f64).sqrt();
            let cn = if let Some(y) = &n.loaded {
                y.clone()
            } else if let Some(q) = &n.queue {
                let cursor = if let Some(s) = state {
                    s.buffer_for_update("noise_position")?
                } else {
                    &n.step
                };
                let index = cursor.data_i64()?[0];
                if index < 0 || index as usize >= q.shape()[0] {
                    return Err(invalid());
                }
                let q = if let Some(s) = state {
                    s.get("noise_queue")?
                } else {
                    q
                };
                advance = Some((cursor.clone(), index + 1));
                q.select(0, index as isize)?
            } else if let Some(s) = state {
                s.with_rng("noise", |rng| self.draw(t, n.cfg, rng))?
            } else {
                let mut rng = n.rng.clone();
                let y = self.draw(t, n.cfg, &mut rng)?;
                next_rng = Some(rng);
                y
            };
            if (cn.shape() != [t, self.channels()] && cn.shape() != [b, t, self.channels()])
                || !finite(&cn)
            {
                return Err(invalid());
            }
            Some(cn)
        } else {
            None
        };
        let charge_state = state.map(|s| s.child("charge"));
        let mut v = Tensor::full(&dims[1..], self.config.reset.resting(), self.dtype.get())?;
        let threshold = custom
            .map(|_| Tensor::full(&[], self.config.threshold, x.dtype()))
            .transpose()?;
        let mut c = v.zeros_like()?;
        let mut recurrent = None;
        let mut i = 0usize;
        let seq = super::functional::multi_step_forward(x, |source| {
            let mut frame = source.clone();
            if let Some(h) = recurrent.take() {
                frame = frame.add(&h)?;
            }
            let eps = noise
                .as_ref()
                .map(|z| z.select((z.ndim() - 2) as isize, i as isize))
                .transpose()?;
            if let Some(z) = &eps {
                let current = z.narrow(z.ndim() - 1, 0, self.nodes)?;
                frame = frame.add(&if let Some(s) = &sigma {
                    current.mul(s)?
                } else {
                    current.scale(amplitude)?
                })?;
            }
            v = if let Some(charge) = custom {
                let h = charge.charge(&frame, &v, None, charge_state.as_ref())?;
                if h.shape() != dims[1..] || h.dtype() != x.dtype() {
                    return Err(invalid());
                }
                h
            } else {
                match self.kind {
                    IlcKind::If => v.add(&frame)?,
                    IlcKind::Lif { v_decay } => v.scale(v_decay)?.add(&frame)?,
                    IlcKind::CubaLif { v_decay, c_decay } => {
                        c = c.scale(c_decay)?.add(&frame)?;
                        v.scale(v_decay)?.add(&c)?
                    }
                }
            };
            if !finite(&v) {
                return Err(invalid());
            }
            if self.decode.is_some() {
                i += 1;
                return Ok(v.clone());
            }
            let spike = if let (Some(rule), Some(th)) = (custom, &threshold) {
                let y = rule.fire(&v, th, self.config)?;
                if y.shape() != v.shape() || y.dtype() != x.dtype() || !finite(&y) {
                    return Err(invalid());
                }
                v = rule.reset_voltage(&v, &y, th, self.config)?;
                if v.shape() != dims[1..] || v.dtype() != x.dtype() || !finite(&v) {
                    return Err(invalid());
                }
                y
            } else {
                let spike = self
                    .config
                    .surrogate
                    .spike(&v.add_scalar(-self.config.threshold)?)?;
                let gate = if self.config.detach_reset {
                    spike.detach()
                } else {
                    spike.clone()
                };
                v = match self.config.reset {
                    Reset::Hard(r) => gate.neg()?.add_scalar(1.)?.mul(&v)?.add(&gate.scale(r)?)?,
                    Reset::Soft => v.sub(&gate.scale(self.config.threshold)?)?,
                };
                spike
            };
            let y = if let Some(z) = eps {
                spike.add(
                    &z.narrow(z.ndim() - 1, self.nodes, self.nodes)?
                        .scale(amplitude)?,
                )?
            } else {
                spike
            };
            if i + 1 < t
                && let Some((f, w, bias)) = &conn
            {
                recurrent = Some(
                    functional::conv1d(
                        &y.reshape(&[b, f.actions, f.population])?,
                        w,
                        Some(bias),
                        functional::ConvOptions {
                            groups: f.actions,
                            ..Default::default()
                        },
                    )?
                    .reshape(&[b, self.nodes])?,
                );
            }
            i += 1;
            Ok(y)
        })?;
        if !finite(&seq) {
            return Err(invalid());
        }
        let result = decode(seq, self.decode.unwrap_or(Decode::Sequence))?;
        if let Some((cursor, step)) = advance {
            cursor.assign_tensor(&Tensor::from_i64(vec![step], vec![])?)?;
        }
        if state.is_none()
            && let Some(y) = noise
        {
            let mut state = self.noise.borrow_mut();
            let n = state.as_mut().ok_or_else(invalid)?;
            if let Some(r) = next_rng {
                n.rng = r;
            }

            n.last = Some(y.detach());
        }
        Ok(result)
    }
    fn batch(&self, x: &Tensor, s: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let out = self.run(&x.transpose(0, 1)?, s, None)?;
        if out.ndim() == 3 {
            out.transpose(0, 1)
        } else {
            Ok(out)
        }
    }
}
impl Module for Interaction {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.batch(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.batch(x, Some(s))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|p| p.1).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut list = vec![];
        if let Some(f) = &self.feedback {
            list.push(("conn.weight".into(), f.weight.clone()));
            list.push(("conn.bias".into(), f.bias.clone()));
        }
        if let Some(s) = &self.sigma {
            list.push(("sigma".into(), s.clone()));
        }
        list
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        let mem = self.noise.borrow();
        let Some(noise) = mem.as_ref() else {
            return vec![];
        };
        vec![("noise".into(), noise.rng.snapshot())]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        match self.noise.borrow().as_ref() {
            Some(n) if n.queue.is_some() => vec![
                ("noise_position".into(), n.step.clone()),
                ("noise_queue".into(), n.queue.as_ref().unwrap().clone()),
            ],
            _ => vec![],
        }
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        if let Some(noise) = self.noise.borrow_mut().as_mut() {
            let saved = &states
                .iter()
                .find(|x| x.0 == "noise")
                .ok_or_else(invalid)?
                .1;
            noise.rng.restore(saved)?;
        }
        Ok(())
    }
    fn apply_dtype_preference(&self, dtype: DType) -> Result<()> {
        if !dtype.is_floating() {
            return Err(invalid());
        }
        if let Some(n) = self.noise.borrow_mut().as_mut() {
            let cast = |v: &Option<Tensor>| v.as_ref().map(|x| x.to_dtype(dtype)).transpose();
            let queue = cast(&n.queue)?;
            let loaded = cast(&n.loaded)?;
            let last = cast(&n.last)?;
            n.queue = queue;
            n.loaded = loaded;
            n.last = last;
        }
        self.dtype.set(dtype);
        Ok(())
    }
    fn train(&mut self) {
        self.train = true;
    }
    fn eval(&mut self) {
        self.train = false;
    }
    fn is_training(&self) -> bool {
        self.train
    }
}

pub(super) fn decode(seq: Tensor, kind: Decode) -> Result<Tensor> {
    Ok(match kind {
        Decode::Sequence => seq,
        Decode::Mean => seq.mean_dim(0, false)?,
        Decode::Last => seq.select(0, seq.shape()[0] as isize - 1)?,
        Decode::Max | Decode::MaxAbs => {
            let high = seq.gather(0, &seq.argmax_dim(0, true)?)?.squeeze(Some(0))?;
            if kind == Decode::Max {
                high
            } else {
                let low = seq.gather(0, &seq.argmin(0, true)?)?.squeeze(Some(0))?;
                Tensor::where_cond(&high.abs()?.gt(&low.abs()?)?, &high, &low)?
            }
        }
    })
}
