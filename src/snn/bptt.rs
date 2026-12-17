use super::{
    Charge, Factor, Neuron, NeuronConfig, Reset,
    charge::{Lane, Scan, f32_values},
    nonlinear::Nonlinear,
};
use crate::{DType, Result, Tensor, func};
use std::rc::Rc;

#[derive(Clone, Copy)]
enum Equation {
    Integrate,
    ScaledInput,
    DecayInput,
    Retain,
    Leak,
    Quadratic {
        tau: f64,
        rest: f64,
        critical: f64,
        a0: f64,
    },
    Exponential {
        tau: f64,
        rest: f64,
        rheobase: f64,
        delta: f64,
    },
}

#[derive(Clone, Copy)]
struct Rule {
    equation: Equation,
    divide: bool,
}

impl Rule {
    fn from_charge<'a>(
        charge: &'a Charge,
        kernel: &Charge<Factor<f64>>,
    ) -> Option<(Self, Option<&'a Tensor>)> {
        let (equation, factor) = match charge {
            Charge::Integrate => {
                return Some((
                    Self {
                        equation: Equation::Integrate,
                        divide: false,
                    },
                    None,
                ));
            }
            Charge::ScaledInput(f) => (Equation::ScaledInput, f),
            Charge::DecayInput(f) => (Equation::DecayInput, f),
            Charge::Retain(f) => (Equation::Retain, f),
            Charge::Leak(f) => (Equation::Leak, f),
            Charge::Nonlinear(_) => {
                let equation = match kernel {
                    Charge::Nonlinear(Nonlinear::Quadratic {
                        tau: Factor::Divide(tau),
                        rest,
                        critical,
                        a0: Factor::Multiply(a0),
                    }) => Equation::Quadratic {
                        tau: *tau,
                        rest: *rest,
                        critical: *critical,
                        a0: *a0,
                    },
                    Charge::Nonlinear(Nonlinear::Exponential {
                        tau: Factor::Divide(tau),
                        rest,
                        rheobase,
                        divide_delta: Factor::Divide(delta),
                        ..
                    }) => Equation::Exponential {
                        tau: *tau,
                        rest: *rest,
                        rheobase: *rheobase,
                        delta: *delta,
                    },
                    _ => return None,
                };
                return Some((
                    Self {
                        equation,
                        divide: false,
                    },
                    None,
                ));
            }
        };
        let (scalar, divide) = match factor {
            Factor::Multiply(v) => (v, false),
            Factor::Divide(v) => (v, true),
        };
        Some((Self { equation, divide }, Some(scalar)))
    }

    fn replay(self, config: NeuronConfig, args: &[Tensor], output: Output) -> Result<Tensor> {
        let factor = || {
            if self.divide {
                Factor::Divide(args[2].clone())
            } else {
                Factor::Multiply(args[2].clone())
            }
        };
        let charge = match self.equation {
            Equation::Integrate => Charge::Integrate,
            Equation::ScaledInput => Charge::ScaledInput(factor()),
            Equation::DecayInput => Charge::DecayInput(factor()),
            Equation::Retain => Charge::Retain(factor()),
            Equation::Leak => Charge::Leak(factor()),
            Equation::Quadratic {
                tau,
                rest,
                critical,
                a0,
            } => Charge::Nonlinear(Nonlinear::quadratic(
                tau,
                rest,
                critical,
                a0,
                args[0].dtype(),
            )?),
            Equation::Exponential {
                tau,
                rest,
                rheobase,
                delta,
            } => Charge::Nonlinear(Nonlinear::exponential(
                tau,
                rest,
                rheobase,
                delta,
                args[0].dtype(),
            )?),
        };
        let mut v = args[1].clone();
        let mut spikes = Vec::new();
        for t in 0..args[0].shape()[0] {
            let (s, next) = Neuron::advance(&args[0].select(0, t as isize)?, &v, &charge, config)?;
            if !matches!(output, Output::Voltage) {
                spikes.push(s);
            }
            v = next;
        }
        match output {
            Output::Spikes => Tensor::stack(&spikes, 0),
            Output::Count => Tensor::stack(&spikes, 0)?.sum_dim(0, false),
            Output::Voltage => Ok(v),
        }
    }
}

#[derive(Clone, Copy)]
enum Output {
    Spikes,
    Count,
    Voltage,
}

thread_local! {
    static LAST_TRACE: std::cell::Cell<Option<Values>> = const { std::cell::Cell::new(None) };
}
const REUSE_BYTES: std::ops::RangeInclusive<usize> = 262_144..=8_388_608;

struct Trace<R> {
    recycle: fn(Vec<R>) -> Values,
    rule: Rule,
    config: NeuronConfig,
    dtype: DType,
    width: usize,
    batches: usize,
    batch_first: bool,
    gain: f64,
    coefficient_squared: f64,
    has_factor: bool,
    charged: Vec<R>,
    factor_sensitivities: Vec<R>,
    prior_voltage: Vec<R>,
}

impl<R> Drop for Trace<R> {
    fn drop(&mut self) {
        // The last owner of both VJPs releases the scratch buffer.
        if REUSE_BYTES.contains(&(self.charged.capacity() * size_of::<R>())) {
            let _ = LAST_TRACE.try_with(|slot| {
                slot.set(Some((self.recycle)(std::mem::take(&mut self.charged))));
            });
        }
    }
}

impl<R: Lane + Sync> Trace<R> {
    fn backward(&self, g: &[f64], output: Output) -> Vec<Vec<f64>> {
        use super::Surrogate;
        match self.config.surrogate {
            Surrogate::ATan { alpha } => {
                self.propagate(g, output, move |x| Surrogate::ATan { alpha }.slope(x))
            }
            Surrogate::Sigmoid { alpha } => {
                self.propagate(g, output, move |x| Surrogate::Sigmoid { alpha }.slope(x))
            }
            other => self.propagate(g, output, move |x| other.slope(x)),
        }
    }
    fn propagate(
        &self,
        g: &[f64],
        output: Output,
        slope: impl Fn(f64) -> f64 + Sync,
    ) -> Vec<Vec<f64>> {
        let mut dv = match output {
            Output::Spikes | Output::Count => vec![0.; self.width],
            Output::Voltage => g.to_vec(),
        };
        let mut dx = vec![0.; self.charged.len()];
        let mut df = 0.;
        let scaled_input = matches!(self.rule.equation, Equation::ScaledInput);
        let steps = self.charged.len() / self.width;
        let features = self.width / self.batches;
        let sample = steps * features;
        let factor_grad = !self.factor_sensitivities.is_empty();
        let back_row =
            |offset: usize, count_offset: usize, grad: &mut [f64], voltage: &mut [f64]| {
                let row = &self.charged[offset..offset + grad.len()];
                if !factor_grad
                    && !self.config.detach_reset
                    && let Reset::Hard(rest) = self.config.reset
                    && matches!(
                        self.rule.equation,
                        Equation::Integrate | Equation::DecayInput
                    )
                    && !matches!(output, Output::Voltage)
                {
                    let start = if matches!(output, Output::Count) {
                        count_offset
                    } else {
                        offset
                    };
                    let seed = &g[start..start + row.len()];
                    macro_rules! hard {
                        ($update:expr) => {{
                            let update = $update;
                            for (((&value, &direct), carry), dst) in
                                row.iter().zip(seed).zip(&mut *voltage).zip(&mut *grad)
                            {
                                let h = value.as_f64();
                                let z = R::from_f64(h - self.config.threshold).as_f64();
                                let hold = *carry * (1. - f64::from(z >= 0.));
                                let reset = *carry * rest - *carry * h;
                                let dh = hold + (direct + reset) * slope(z);
                                (*dst, *carry) = update(dh);
                            }
                        }};
                    }
                    if matches!(self.rule.equation, Equation::Integrate) {
                        hard!(|dh| (dh, dh));
                    } else {
                        hard!(|dh| {
                            let scaled = dh * self.gain;
                            (scaled, dh - scaled)
                        });
                    }
                    return;
                }
                for (c, ((&h, carry), dst)) in row.iter().zip(&mut *voltage).zip(grad).enumerate() {
                    let i = offset + c;
                    let h = h.as_f64();
                    let z = R::from_f64(h - self.config.threshold).as_f64();
                    let spike = f64::from(z >= 0.);
                    let direct_spike = match output {
                        Output::Spikes => g[i],
                        Output::Count => g[count_offset + c],
                        Output::Voltage => 0.,
                    };
                    let (hold, reset) = match self.config.reset {
                        Reset::Soft => (*carry, -*carry * self.config.threshold),
                        Reset::Hard(rest) => (*carry * (1. - spike), *carry * rest - *carry * h),
                    };
                    let ds = if self.config.detach_reset {
                        direct_spike
                    } else {
                        direct_spike + reset
                    };
                    let dh = hold + ds * slope(z);
                    let (input_grad, prior_grad) = match self.rule.equation {
                        Equation::Integrate | Equation::ScaledInput => (dh, dh),
                        Equation::DecayInput => {
                            let scaled = dh * self.gain;
                            (if factor_grad { dh } else { scaled }, dh - scaled)
                        }
                        Equation::Retain => (dh, dh * self.gain),
                        Equation::Leak => (dh, dh - dh * self.gain),
                        Equation::Quadratic {
                            tau,
                            rest,
                            critical,
                            a0,
                        } => {
                            let prior = self.prior_voltage[i].as_f64();
                            let round = |x| super::storage_scalar(x, self.dtype);
                            let scaled = dh * tau.recip();
                            let first = round(a0 * round(prior - rest));
                            let second = round(prior - critical);
                            (scaled, dh + scaled * first + scaled * second * a0)
                        }
                        Equation::Exponential {
                            tau,
                            rheobase,
                            delta,
                            ..
                        } => {
                            let round = |x| super::storage_scalar(x, self.dtype);
                            let scaled = dh * tau.recip();
                            let exp =
                                round(round(self.prior_voltage[i].as_f64() - rheobase) / delta)
                                    .exp();
                            (scaled, dh + scaled * delta * exp * delta.recip() - scaled)
                        }
                    };
                    *dst = input_grad;
                    *carry = prior_grad;
                }
            };
        let propagate = |start: usize, dx: &mut [f64], dv: &mut [f64]| {
            for (local, (input, voltage)) in dx
                .chunks_exact_mut(sample)
                .zip(dv.chunks_exact_mut(features))
                .enumerate()
            {
                let b = start + local;
                for (t, grad) in input.chunks_exact_mut(features).enumerate().rev() {
                    back_row((b * steps + t) * features, b * features, grad, voltage);
                }
            }
        };
        let lanes = if self.batches == 1 {
            features / 1024
        } else {
            self.batches
        };
        let capacity = (dx.len() / 65_536).min(lanes).min(8);
        let workers = if capacity > 1 {
            capacity.min(crate::cpu::num_threads())
        } else {
            1
        };
        if workers == 1 {
            propagate(0, &mut dx, &mut dv);
        } else if self.batches == 1 {
            // Time-major inputs share a frame stride. A worker owns the same
            // channels at every time, so voltage and reverse order stay local.
            let width = features.div_ceil(workers).next_multiple_of(16);
            let mut stripes: Vec<Vec<&mut [f64]>> = dv
                .chunks(width)
                .map(|_| Vec::with_capacity(steps))
                .collect();
            for row in dx.chunks_exact_mut(features) {
                for (stripe, chunk) in stripes.iter_mut().zip(row.chunks_mut(width)) {
                    stripe.push(chunk);
                }
            }
            let run = |start, stripe: Vec<&mut [f64]>, v: &mut [f64]| {
                for (t, grad) in stripe.into_iter().enumerate().rev() {
                    back_row(t * features + start, start, grad, v);
                }
            };
            std::thread::scope(|scope| {
                let mut chunks = stripes.into_iter().zip(dv.chunks_mut(width));
                let (first_x, first_v) = chunks.next().expect("nonempty frame");
                let run = &run;
                for (i, (x, v)) in chunks.enumerate() {
                    scope.spawn(move || run((i + 1) * width, x, v));
                }
                run(0, first_x, first_v);
            });
        } else {
            let group = self.batches.div_ceil(workers);
            std::thread::scope(|scope| {
                let mut chunks = dx
                    .chunks_mut(group * sample)
                    .zip(dv.chunks_mut(group * features));
                let (first_x, first_v) = chunks.next().expect("nonempty batch");
                let propagate = &propagate;
                for (i, (x, v)) in chunks.enumerate() {
                    scope.spawn(move || propagate((i + 1) * group, x, v));
                }
                propagate(0, first_x, first_v);
            });
        }
        let sensitivity = |drive: R| {
            if self.rule.divide {
                -drive.as_f64() / self.coefficient_squared
            } else {
                drive.as_f64()
            }
        };
        if scaled_input {
            // Keep the same reduction order as multiplying the entire input by one gain.
            for (d, x) in dx.iter().zip(&self.factor_sensitivities) {
                df += d * sensitivity(*x);
            }
            for d in &mut dx {
                *d *= self.gain;
            }
        } else if factor_grad {
            // Workers leave dh in the input buffer. Reduce in reverse time,
            // then batch/feature order to match an unfused parameter gradient.
            for t in (0..steps).rev() {
                let mut step = 0.;
                for b in 0..self.batches {
                    let start = (b * steps + t) * features;
                    let range = start..start + features;
                    for (d, x) in dx[range.clone()]
                        .iter()
                        .zip(&self.factor_sensitivities[range])
                    {
                        step += d * sensitivity(*x);
                    }
                }
                df += step;
            }
            if matches!(self.rule.equation, Equation::DecayInput) {
                for d in &mut dx {
                    *d *= self.gain;
                }
            }
        }
        let mut gradients = vec![dx, dv];
        if self.has_factor {
            gradients.push(vec![df]);
        }
        gradients
    }
}

enum Values {
    F32(Vec<f32>),
    F64(Vec<f64>),
}
fn attach<R: Lane + Sync + 'static>(
    output: Output,
    data: Values,
    shape: Vec<usize>,
    trace: Rc<Trace<R>>,
    parents: &[Tensor],
) -> Result<Tensor> {
    let rule = trace.rule;
    let batch_first = trace.batch_first;
    let config = trace.config;
    let inputs = parents.to_vec();
    let backward = move |g: &[f64]| Ok(trace.backward(g, output));
    let graph = move |g: &Tensor| {
        // Independent argument positions preserve partials when an initial
        // voltage or an explicit weight is itself derived from the input.
        let (_, pullback) = func::vjp(
            |args| {
                if !batch_first {
                    return Ok(vec![rule.replay(config, args, output)?]);
                }
                let mut args = args.to_vec();
                args[0] = args[0].transpose(0, 1)?;
                let y = rule.replay(config, &args, output)?;
                Ok(vec![match output {
                    Output::Spikes => y.transpose(0, 1)?,
                    Output::Count | Output::Voltage => y,
                }])
            },
            &inputs,
        )?;
        pullback.apply(std::slice::from_ref(g), true)
    };
    match data {
        Values::F32(v) => {
            Tensor::operation_f32_with_graph(v, shape, parents.to_vec(), backward, graph)
        }
        Values::F64(v) => Tensor::operation_with_graph(v, shape, parents.to_vec(), backward, graph),
    }
}

pub(super) fn sequence(
    input: &Tensor,
    initial: &Tensor,
    charge: &Charge,
    config: NeuronConfig,
) -> Result<Option<(Tensor, Tensor)>> {
    scan_layout(input, initial, charge, config, None, false)
}

pub(super) fn scan_layout(
    input: &Tensor,
    initial: &Tensor,
    charge: &Charge,
    config: NeuronConfig,
    batch_first: Option<usize>,
    rate: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    if !matches!(input.dtype(), DType::F32 | DType::F64)
        || initial.numel() == 0
        || !config.threshold.is_finite()
    {
        return Ok(None);
    }
    let kernel = charge.values()?;
    let Some((rule, factor)) = Rule::from_charge(charge, &kernel) else {
        return Ok(None);
    };
    let coefficient = factor.map(Tensor::item).transpose()?.unwrap_or(1.);
    if !coefficient.is_finite() {
        return Ok(None);
    }
    let mut parents = vec![input.clone(), initial.clone()];
    parents.extend(factor.cloned());
    let needs_factor_grad = factor.is_some_and(Tensor::requires_grad);
    let batches = batch_first.unwrap_or(1);
    let nonlinear = matches!(charge, Charge::Nonlinear(_));
    macro_rules! scan {
        ($data:ident, $lane:ty, $kind:ident, $voltage:expr) => {{
            // Every recorded value is already rounded to the forward lane.
            // The reverse pass widens it before accumulating any gradients.
            let len = input.numel();
            let direct = !rate && !nonlinear && !needs_factor_grad;
            let cached = if REUSE_BYTES.contains(&(len * size_of::<$lane>())) {
                LAST_TRACE.try_with(std::cell::Cell::take).ok().flatten()
            } else {
                None
            };
            let mut charged = match cached {
                Some(Values::$kind(v)) if v.capacity() == len => v,
                _ => Vec::with_capacity(len),
            };
            if direct {
                charged.resize(len, 0.);
            } else {
                charged.clear();
            }
            let mut trace: Trace<$lane> = Trace {
                recycle: Values::$kind,
                rule,
                config,
                dtype: input.dtype(),
                width: initial.numel(),
                batches,
                batch_first: batch_first.is_some(),
                coefficient_squared: coefficient * coefficient,
                gain: if rule.divide {
                    1. / coefficient
                } else {
                    coefficient
                },
                has_factor: factor.is_some(),
                charged,
                prior_voltage: if matches!(charge, Charge::Nonlinear(_)) {
                    Vec::with_capacity(input.numel())
                } else {
                    Vec::new()
                },
                factor_sensitivities: if needs_factor_grad {
                    Vec::with_capacity(input.numel())
                } else {
                    Vec::new()
                },
            };
            let mut voltage = $voltage;
            let rest = config.reset.resting() as $lane;
            let mut record = |x: $lane, v: $lane, h: $lane| {
                trace.charged.push(h);
                if nonlinear {
                    trace.prior_voltage.push(v);
                }
                if needs_factor_grad {
                    let relative = v - rest;
                    let drive = match rule.equation {
                        Equation::ScaledInput => x,
                        Equation::DecayInput => x - relative,
                        Equation::Retain => v,
                        Equation::Leak => -relative,
                        Equation::Integrate
                        | Equation::Quadratic { .. }
                        | Equation::Exponential { .. } => 0.,
                    };
                    trace.factor_sensitivities.push(drive);
                }
            };
            let sample = input.numel() / batches;
            let width = initial.numel() / batches;
            let states = voltage.chunks_exact_mut(width);
            let output = if rate {
                let mut out = vec![0.; initial.numel()];
                for ((input, sums), mem) in $data
                    .chunks_exact(sample)
                    .zip(out.chunks_exact_mut(width))
                    .zip(states)
                {
                    kernel.scan_into(Scan::Rate { input, sums }, mem, config, |x| x, &mut record);
                }
                Values::$kind(out)
            } else {
                let mut spikes = $data.to_vec();
                if direct {
                    for ((spikes, charged), mem) in spikes
                        .chunks_exact_mut(sample)
                        .zip(trace.charged.chunks_exact_mut(sample))
                        .zip(states)
                    {
                        kernel.scan_into(
                            Scan::Recorded { spikes, charged },
                            mem,
                            config,
                            |x| x,
                            |_, _, _| {},
                        );
                    }
                } else {
                    for (sequence, mem) in spikes.chunks_exact_mut(sample).zip(states) {
                        kernel.scan(sequence, mem, config, |x| x, &mut record);
                    }
                }
                Values::$kind(spikes)
            };
            if voltage.iter().fold(false, |bad, v| bad | !v.is_finite()) {
                return Err(super::charge::invalid_voltage());
            }
            attach_sequence(
                input,
                initial,
                output,
                Values::$kind(voltage),
                trace,
                &parents,
                rate,
            )
        }};
    }
    input.cpu_read(
        |x| scan!(x, f32, F32, f32_values(initial)?),
        |x| scan!(x, f64, F64, initial.data()),
    )?
}

fn attach_sequence<R: Lane + Sync + 'static>(
    input: &Tensor,
    initial: &Tensor,
    spikes: Values,
    voltage: Values,
    trace: Trace<R>,
    parents: &[Tensor],
    rate: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    let trace = Rc::new(trace);
    let spikes = attach(
        if rate { Output::Count } else { Output::Spikes },
        spikes,
        if rate { initial.shape() } else { input.shape() },
        trace.clone(),
        parents,
    )?;
    // Keep the mean's dtype boundary for Tensor::gradients. Scalar backward
    // retains the wider unrounded VJP until it reaches a leaf.
    let spikes = if rate {
        let steps = (input.numel() / initial.numel()) as f64;
        let scale = steps.recip();
        Tensor::operation_with_graph(
            spikes.data().into_iter().map(|v| v / steps).collect(),
            initial.shape(),
            vec![spikes],
            move |g| Ok(vec![g.iter().map(|v| v * scale).collect()]),
            move |g| Ok(vec![g.scale(scale)?]),
        )?
    } else {
        spikes
    };
    let voltage = attach(Output::Voltage, voltage, initial.shape(), trace, parents)?;
    Ok(Some((spikes, voltage)))
}
