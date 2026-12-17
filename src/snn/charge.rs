use super::nonlinear::Nonlinear;
use super::{NeuronConfig, Reset};
use crate::{DType, Error, Result, Tensor, is_grad_enabled};

pub(super) fn invalid_voltage() -> Error {
    Error::InvalidArgument(
        "nonfinite membrane potential; check current, state and neuron parameters".into(),
    )
}

pub(super) fn f32_values(tensor: &Tensor) -> Result<Vec<f32>> {
    tensor.cpu_read(<[f32]>::to_vec, |_| unreachable!("validated F32 tensor"))
}

pub(super) enum Factor<T = Tensor> {
    Multiply(T),
    Divide(T),
}

impl Factor {
    pub(super) fn apply(&self, input: &Tensor) -> Result<Tensor> {
        // CPU half and bfloat16 scalar multiplication/division use float opmath.
        let dtype = input.dtype();
        let result = match self {
            Self::Multiply(rate) => input.to_dtype(rate.dtype())?.mul(rate)?,
            Self::Divide(tau) => input.to_dtype(tau.dtype())?.div(tau)?,
        };
        result.to_dtype(dtype)
    }

    fn tracks_grad(&self) -> bool {
        match self {
            Self::Multiply(x) | Self::Divide(x) => x.requires_grad(),
        }
    }

    pub(super) fn value(&self) -> Result<Factor<f64>> {
        Ok(match self {
            Self::Multiply(x) => Factor::Multiply(x.item()?),
            Self::Divide(x) => Factor::Divide(x.item()?),
        })
    }
}

pub(super) enum Charge<F = Factor> {
    Integrate,
    ScaledInput(F),
    DecayInput(F),
    Retain(F),
    Leak(F),
    Nonlinear(Nonlinear<F>),
}

impl Charge {
    pub(super) fn apply(&self, x: &Tensor, v: &Tensor, rest: f64) -> Result<Tensor> {
        let relative = || {
            if rest == 0. {
                Ok(v.clone())
            } else {
                v.add_scalar(-rest)
            }
        };
        match self {
            Self::Integrate => v.add(x),
            Self::ScaledInput(gain) => v.add(&gain.apply(x)?),
            Self::DecayInput(rate) => v.add(&rate.apply(&x.sub(&relative()?)?)?),
            Self::Retain(rate) => rate.apply(v)?.add(x),
            Self::Leak(rate) => v.sub(&rate.apply(&relative()?)?)?.add(x),
            Self::Nonlinear(model) => model.apply(x, v),
        }
    }

    pub(super) fn can_fuse(&self, input: &Tensor, voltage: Option<&Tensor>) -> bool {
        if !matches!(input.dtype(), DType::F32 | DType::F64) {
            return false;
        }
        let learned_grad = match self {
            Self::ScaledInput(f) | Self::DecayInput(f) | Self::Retain(f) | Self::Leak(f) => {
                f.tracks_grad()
            }
            Self::Integrate | Self::Nonlinear(_) => false,
        };
        !is_grad_enabled()
            || !(input.requires_grad()
                || voltage.is_some_and(Tensor::requires_grad)
                || learned_grad)
    }

    pub(super) fn values(&self) -> Result<Charge<Factor<f64>>> {
        Ok(match self {
            Self::Integrate => Charge::Integrate,
            Self::ScaledInput(f) => Charge::ScaledInput(f.value()?),
            Self::DecayInput(f) => Charge::DecayInput(match f.value()? {
                // A power-of-two divisor has an exact binary reciprocal.
                Factor::Divide(tau)
                    if tau >= 1. && tau.is_finite() && tau.to_bits().trailing_zeros() >= 52 =>
                {
                    Factor::Multiply(tau.recip())
                }
                factor => factor,
            }),
            Self::Retain(f) => Charge::Retain(f.value()?),
            Self::Leak(f) => Charge::Leak(f.value()?),
            Self::Nonlinear(model) => Charge::Nonlinear(model.values()?),
        })
    }

    pub(super) fn inference(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        frame: Vec<usize>,
        steps: usize,
        config: NeuronConfig,
    ) -> Result<(Tensor, Tensor)> {
        let charge = self.values()?;
        if input.dtype() == DType::F32 {
            let mut v = match initial {
                Some(v) => f32_values(v)?,
                None => vec![config.reset.resting() as f32; input.numel() / steps],
            };
            let spikes = input.cpu_map_detached(
                |x| charge.infer(x, &mut v, config),
                |_| unreachable!("validated F32 tensor"),
            )?;
            return Ok((spikes, Tensor::from_f32_values(v, frame)?));
        }
        let mut v = match initial {
            Some(v) => v.data(),
            None => vec![config.reset.resting(); input.numel() / steps],
        };
        let spikes = input.cpu_map_detached(
            |_| unreachable!("validated F64 tensor"),
            |x| charge.infer(x, &mut v, config),
        )?;
        Ok((spikes, Tensor::new(v, frame)?))
    }
}

pub(super) trait Lane:
    Copy
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
{
    fn from_f64(x: f64) -> Self;
    fn as_f64(self) -> f64;
}

impl Lane for f32 {
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
}
impl Lane for f64 {
    fn from_f64(x: f64) -> Self {
        x
    }
    fn as_f64(self) -> f64 {
        self
    }
}

pub(super) enum Scan<'a, R> {
    Spikes(&'a mut [R]),
    Recorded {
        spikes: &'a mut [R],
        charged: &'a mut [R],
    },
    Rate {
        input: &'a [R],
        sums: &'a mut [R],
    },
}

impl Charge<Factor<f64>> {
    fn infer<R: Lane>(&self, spikes: &mut [R], v: &mut [R], config: NeuronConfig) -> Result<()> {
        if !v.is_empty() {
            match (self, config.reset) {
                (Self::Integrate, Reset::Hard(0.)) => {
                    hard_zero(spikes, v, config.threshold, |x, v| v + x);
                }
                (Self::DecayInput(Factor::Multiply(rate)), Reset::Hard(rest)) if rest == 0. => {
                    let rate = R::from_f64(*rate);
                    let rest = R::from_f64(rest);
                    hard_zero(spikes, v, config.threshold, |x, v| {
                        v + (x - (v - rest)) * rate
                    });
                }
                _ => self.scan(spikes, v, config, |a| a, |_, _, _| {}),
            }
        }
        if v.iter()
            .fold(false, |bad, value| bad | !value.as_f64().is_finite())
        {
            return Err(invalid_voltage());
        }
        Ok(())
    }

    pub(super) fn rates<R: Lane + Send + Sync>(
        &self,
        data: &[R],
        sample: usize,
        width: usize,
        config: NeuronConfig,
    ) -> Result<Vec<R>> {
        let batches = data.len() / sample;
        let mut out = vec![R::from_f64(0.); batches * width];
        let steps = (sample / width) as f64;
        let run = |data: &[R], out: &mut [R]| {
            let rest = R::from_f64(config.reset.resting());
            let mut voltage = vec![rest; width];
            let mut invalid = false;
            for (input, sums) in data.chunks_exact(sample).zip(out.chunks_exact_mut(width)) {
                voltage.fill(rest);
                self.scan_into(
                    Scan::Rate { input, sums },
                    &mut voltage,
                    config,
                    |x| x,
                    |_, _, _| {},
                );
                for (sum, v) in sums.iter_mut().zip(&voltage) {
                    invalid |= !v.as_f64().is_finite();
                    *sum = R::from_f64(sum.as_f64() / steps);
                }
            }
            invalid
        };
        let workers = (data.len() / 131_072).min(batches).min(8);
        let workers = if workers > 1 {
            workers.min(crate::cpu::num_threads())
        } else {
            1
        };
        let invalid = if workers == 1 {
            run(data, &mut out)
        } else {
            std::thread::scope(|scope| {
                let group = batches.div_ceil(workers);
                let mut chunks = data
                    .chunks(group * sample)
                    .zip(out.chunks_mut(group * width));
                let (input, sums) = chunks.next().expect("nonempty batch");
                let tasks: Vec<_> = chunks
                    .map(|(x, y)| scope.spawn(move || run(x, y)))
                    .collect();
                let mut invalid = run(input, sums);
                for task in tasks {
                    invalid |= task.join().expect("rate worker");
                }
                invalid
            })
        };
        if invalid {
            Err(invalid_voltage())
        } else {
            Ok(out)
        }
    }

    pub(super) fn scan<R: Lane>(
        &self,
        spikes: &mut [R],
        voltage: &mut [R],
        config: NeuronConfig,
        round: impl Fn(R) -> R,
        record: impl FnMut(R, R, R),
    ) {
        self.scan_into(Scan::Spikes(spikes), voltage, config, round, record)
    }

    pub(super) fn scan_into<R: Lane>(
        &self,
        output: Scan<'_, R>,
        voltage: &mut [R],
        config: NeuronConfig,
        round: impl Fn(R) -> R,
        record: impl FnMut(R, R, R),
    ) {
        let rest = R::from_f64(config.reset.resting());
        macro_rules! scan {
            ($charge:expr) => {
                scan_with_reset(output, voltage, config, &round, $charge, record)
            };
        }
        match self {
            Self::Integrate => scan!(|x, v| round(v + x)),
            Self::ScaledInput(Factor::Multiply(k)) => {
                let k = R::from_f64(*k);
                scan!(|x, v| round(v + round(x * k)))
            }
            Self::ScaledInput(Factor::Divide(tau)) => {
                let tau = R::from_f64(*tau);
                scan!(|x, v| round(v + round(x / tau)))
            }
            Self::DecayInput(Factor::Multiply(k)) => {
                let k = R::from_f64(*k);
                scan!(|x, v| round(v + round(round(x - round(v - rest)) * k)))
            }
            Self::DecayInput(Factor::Divide(tau)) => {
                let tau = R::from_f64(*tau);
                scan!(|x, v| round(v + round(round(x - round(v - rest)) / tau)))
            }
            Self::Retain(Factor::Multiply(k)) => {
                let k = R::from_f64(*k);
                scan!(|x, v| round(round(v * k) + x))
            }
            Self::Retain(Factor::Divide(tau)) => {
                let tau = R::from_f64(*tau);
                scan!(|x, v| round(round(v / tau) + x))
            }
            Self::Leak(Factor::Multiply(k)) => {
                let k = R::from_f64(*k);
                scan!(|x, v| round(round(v - round(round(v - rest) * k)) + x))
            }
            Self::Leak(Factor::Divide(tau)) => {
                let tau = R::from_f64(*tau);
                scan!(|x, v| round(round(v - round(round(v - rest) / tau)) + x))
            }
            Self::Nonlinear(Nonlinear::Quadratic {
                tau: Factor::Divide(tau),
                rest,
                critical,
                a0: Factor::Multiply(a0),
            }) => {
                let (tau, rest, critical, a0) = (
                    R::from_f64(*tau),
                    R::from_f64(*rest),
                    R::from_f64(*critical),
                    R::from_f64(*a0),
                );
                scan!(|x, v| {
                    let drift = round(round(a0 * round(v - rest)) * round(v - critical));
                    round(v + round(round(x + drift) / tau))
                })
            }
            Self::Nonlinear(Nonlinear::Exponential {
                tau: Factor::Divide(tau),
                rest,
                rheobase,
                divide_delta: Factor::Divide(divisor),
                multiply_delta: Factor::Multiply(scale),
            }) => {
                let (tau, rest, rheobase, divisor, scale) = (
                    R::from_f64(*tau),
                    R::from_f64(*rest),
                    R::from_f64(*rheobase),
                    R::from_f64(*divisor),
                    R::from_f64(*scale),
                );
                scan!(|x: R, v: R| {
                    let exponent = round(round(v - rheobase) / divisor);
                    let current = round(scale * round(R::from_f64(exponent.as_f64().exp())));
                    let drive = round(round(round(x + rest) - v) + current);
                    round(v + round(drive / tau))
                })
            }
            Self::Nonlinear(_) => unreachable!("inconsistent nonlinear coefficient kinds"),
        }
    }
}

fn hard_zero<R: Lane>(
    spikes: &mut [R],
    voltage: &mut [R],
    threshold: f64,
    charge: impl Fn(R, R) -> R,
) {
    let threshold = R::from_f64(threshold);
    let zero = R::from_f64(0.);
    let one = R::from_f64(1.);
    for row in spikes.chunks_exact_mut(voltage.len()) {
        for (x, v) in row.iter_mut().zip(&mut *voltage) {
            let h = charge(*x, *v);
            *x = if h >= threshold { one } else { zero };
            *v = h * (one - *x);
        }
    }
}

fn scan_with_reset<R: Lane>(
    output: Scan<'_, R>,
    voltage: &mut [R],
    config: NeuronConfig,
    round: impl Fn(R) -> R,
    charge: impl Fn(R, R) -> R,
    mut record: impl FnMut(R, R, R),
) {
    let zero = R::from_f64(0.);
    let one = R::from_f64(1.);
    let threshold = R::from_f64(config.threshold);
    macro_rules! apply {
        ($reset:expr) => {{
            let reset = $reset;
            let mut step = |x, v: &mut R| {
                let h = charge(x, *v);
                record(x, *v, h);
                let s = if round(h - threshold) >= zero {
                    one
                } else {
                    zero
                };
                *v = reset(h, s);
                (s, h)
            };
            match output {
                Scan::Spikes(spikes) => {
                    for row in spikes.chunks_exact_mut(voltage.len()) {
                        for (x, v) in row.iter_mut().zip(&mut *voltage) {
                            *x = step(*x, v).0;
                        }
                    }
                }
                Scan::Recorded { spikes, charged } => {
                    let width = voltage.len();
                    for (row, history) in spikes
                        .chunks_exact_mut(width)
                        .zip(charged.chunks_exact_mut(width))
                    {
                        for ((x, h), v) in row.iter_mut().zip(history).zip(&mut *voltage) {
                            (*x, *h) = step(*x, v);
                        }
                    }
                }
                Scan::Rate { input, sums } => {
                    for row in input.chunks_exact(voltage.len()) {
                        for ((&x, v), sum) in row.iter().zip(&mut *voltage).zip(&mut *sums) {
                            *sum = *sum + step(x, v).0;
                        }
                    }
                }
            }
        }};
    }
    match config.reset {
        Reset::Soft => apply!(|h, s| round(h - round(s * threshold))),
        Reset::Hard(0.) => apply!(|h, s| round(h * (one - s))),
        Reset::Hard(rest) => {
            let rest = R::from_f64(rest);
            apply!(|h, s| round(round(h * (one - s)) + round(s * rest)))
        }
    }
}
