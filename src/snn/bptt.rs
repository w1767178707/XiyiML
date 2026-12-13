use super::{
    Charge, Factor, Neuron, NeuronConfig, Reset,
    charge::{Lane, f32_values},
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
            if matches!(output, Output::Spikes) {
                spikes.push(s);
            }
            v = next;
        }
        match output {
            Output::Spikes => Tensor::stack(&spikes, 0),
            Output::Voltage => Ok(v),
        }
    }
}

#[derive(Clone, Copy)]
enum Output {
    Spikes,
    Voltage,
}

struct Trace {
    rule: Rule,
    config: NeuronConfig,
    dtype: DType,
    width: usize,
    batches: usize,
    gain: f64,
    has_factor: bool,
    charged: Vec<f64>,
    factor_sensitivities: Vec<f64>,
    prior_voltage: Vec<f64>,
}

impl Trace {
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
    fn propagate(&self, g: &[f64], output: Output, slope: impl Fn(f64) -> f64) -> Vec<Vec<f64>> {
        let mut dv = match output {
            Output::Spikes => vec![0.; self.width],
            Output::Voltage => g.to_vec(),
        };
        let mut dx = vec![0.; self.charged.len()];
        let mut df = 0.;
        let scaled_input = matches!(self.rule.equation, Equation::ScaledInput);
        let steps = self.charged.len() / self.width;
        let features = self.width / self.batches;
        for t in (0..steps).rev() {
            let mut step_factor_grad = 0.;
            for (b, voltage) in dv.chunks_exact_mut(features).enumerate() {
                let offset = (b * steps + t) * features;
                let row = &self.charged[offset..offset + features];
                for (c, (&h, carry)) in row.iter().zip(voltage).enumerate() {
                    let i = offset + c;
                    let z = h - self.config.threshold;
                    let z = if self.dtype == DType::F32 {
                        f64::from(z as f32)
                    } else {
                        z
                    };
                    let spike = f64::from(z >= 0.);
                    let direct_spike = match output {
                        Output::Spikes => g[i],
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
                            (scaled, dh - scaled)
                        }
                        Equation::Retain => (dh, dh * self.gain),
                        Equation::Leak => (dh, dh - dh * self.gain),
                        Equation::Quadratic {
                            tau,
                            rest,
                            critical,
                            a0,
                        } => {
                            let prior = self.prior_voltage[i];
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
                            let exp = round(round(self.prior_voltage[i] - rheobase) / delta).exp();
                            (scaled, dh + scaled * delta * exp * delta.recip() - scaled)
                        }
                    };
                    dx[i] = input_grad;
                    *carry = prior_grad;
                    if !scaled_input && !self.factor_sensitivities.is_empty() {
                        step_factor_grad += dh * self.factor_sensitivities[i];
                    }
                }
            }
            df += step_factor_grad;
        }
        if scaled_input {
            // Keep the same reduction order as multiplying the entire input by one gain.
            for (d, x) in dx.iter().zip(&self.factor_sensitivities) {
                df += d * x;
            }
            for d in &mut dx {
                *d *= self.gain;
            }
        }
        let mut gradients = vec![dx, dv];
        if self.has_factor {
            gradients.push(vec![df]);
        }
        gradients
    }
}

fn attach(
    output: Output,
    data: Vec<f64>,
    shape: Vec<usize>,
    trace: Rc<Trace>,
    parents: &[Tensor],
) -> Result<Tensor> {
    let rule = trace.rule;
    let batch_first = trace.batches > 1;
    let config = trace.config;
    let inputs = parents.to_vec();
    Tensor::operation_with_graph(
        data,
        shape,
        parents.to_vec(),
        move |g| Ok(trace.backward(g, output)),
        move |g| {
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
                        Output::Voltage => y,
                    }])
                },
                &inputs,
            )?;
            pullback.apply(std::slice::from_ref(g), true)
        },
    )
}

pub(super) fn sequence(
    input: &Tensor,
    initial: &Tensor,
    charge: &Charge,
    config: NeuronConfig,
) -> Result<Option<(Tensor, Tensor)>> {
    scan_layout(input, initial, charge, config, 1)
}

pub(super) fn scan_layout(
    input: &Tensor,
    initial: &Tensor,
    charge: &Charge,
    config: NeuronConfig,
    batches: usize,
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
    let mut trace = Trace {
        rule,
        config,
        dtype: input.dtype(),
        width: initial.numel(),
        batches,
        gain: if rule.divide {
            1. / coefficient
        } else {
            coefficient
        },
        has_factor: factor.is_some(),
        charged: Vec::with_capacity(input.numel()),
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
    let nonlinear = matches!(charge, Charge::Nonlinear(_));
    macro_rules! scan {
        ($spikes:expr, $voltage:expr, $lane:ty, $round:expr) => {{
            let round = $round;
            let rest = config.reset.resting() as $lane;
            let mut record = |x: $lane, v: $lane, h: $lane| {
                trace.charged.push(h.as_f64());
                if nonlinear {
                    trace.prior_voltage.push(v.as_f64());
                }
                if needs_factor_grad {
                    let relative = round(v - rest);
                    let drive = match rule.equation {
                        Equation::ScaledInput => x,
                        Equation::DecayInput => round(x - relative),
                        Equation::Retain => v,
                        Equation::Leak => -relative,
                        Equation::Integrate
                        | Equation::Quadratic { .. }
                        | Equation::Exponential { .. } => 0.,
                    }
                    .as_f64();
                    trace.factor_sensitivities.push(if rule.divide {
                        -drive / (coefficient * coefficient)
                    } else {
                        drive
                    });
                }
            };
            for (sample, mem) in ($spikes)
                .chunks_exact_mut(input.numel() / batches)
                .zip(($voltage).chunks_exact_mut(initial.numel() / batches))
            {
                kernel.scan(sample, mem, config, round, &mut record);
            }
        }};
    }
    // IF and PIF reuse the wide buffers required by the gradient tape.
    let (spikes, voltage) = if input.dtype() == DType::F32
        && !matches!(charge, Charge::Integrate | Charge::ScaledInput(_))
    {
        let mut spikes = f32_values(input)?;
        let mut voltage = f32_values(initial)?;
        scan!(&mut spikes, &mut voltage, f32, |x| x);
        (
            spikes.into_iter().map(f64::from).collect(),
            voltage.into_iter().map(f64::from).collect(),
        )
    } else {
        let mut spikes = input.data();
        let mut voltage = initial.data();
        if input.dtype() == DType::F32 {
            scan!(&mut spikes, &mut voltage, f64, |x| f64::from(x as f32));
        } else {
            scan!(&mut spikes, &mut voltage, f64, |x| x);
        }
        (spikes, voltage)
    };
    if !voltage.iter().all(|v| v.is_finite()) {
        return Err(super::charge::invalid_voltage());
    }
    let trace = Rc::new(trace);
    let spikes = attach(
        Output::Spikes,
        spikes,
        input.shape(),
        trace.clone(),
        &parents,
    )?;
    let voltage = attach(Output::Voltage, voltage, initial.shape(), trace, &parents)?;
    Ok(Some((spikes, voltage)))
}
