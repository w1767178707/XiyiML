use super::*;

#[derive(Debug, Clone, Copy)]
pub struct TempotronConfig {
    pub duration: f64,
    pub tau: f64,
    pub tau_s: f64,
    pub threshold: f64,
}
impl TempotronConfig {
    pub fn new(duration: f64) -> Self {
        Self {
            duration,
            tau: 15.,
            tau_s: 3.75,
            threshold: 1.,
        }
    }
    pub(super) fn validate(self) -> Result<()> {
        Psp::new(self).map(|_| ())
    }
}
#[derive(Debug)]
pub struct TempotronOutput {
    pub maximum: Tensor,
    pub peak_time: Tensor,
    pub spike_time: Tensor,
}
#[derive(Clone, Copy)]
struct Psp {
    slow: f64,
    fast: f64,
    delta: f64,
    norm: f64,
}
impl Psp {
    fn new(c: TempotronConfig) -> Result<Self> {
        if ![c.duration, c.threshold, c.tau, c.tau_s]
            .into_iter()
            .all(valid)
            || c.tau == c.tau_s
        {
            return Err(invalid(
                "invalid Tempotron time constants, duration or threshold",
            ));
        }
        let (slow, fast) = (c.tau.max(c.tau_s), c.tau.min(c.tau_s));
        let delta = (slow - fast) / slow / fast;
        let mut p = Self {
            slow,
            fast,
            delta,
            norm: 1.,
        };
        let peak = (delta * slow).ln_1p() / delta;
        p.norm = (-peak / slow).exp() * p.phi(peak);
        if !valid(delta) || !valid(p.norm) {
            return Err(invalid("invalid PSP normalization"));
        }
        Ok(p)
    }
    fn phi(self, t: f64) -> f64 {
        let z = self.delta * t;
        if z.abs() < f64::EPSILON.sqrt() {
            t * (1. - z * 0.5 + z * z / 6.)
        } else {
            -(-z).exp_m1() / self.delta
        }
    }
    fn derivatives(self, t: f64) -> (f64, f64, f64) {
        let a = (-t / self.slow).exp() / self.norm;
        let b = (-t * self.delta).exp();
        let p = self.phi(t);
        (
            a * p,
            a * (b - p / self.slow),
            a * (p / self.slow / self.slow - (2. / self.slow + self.delta) * b),
        )
    }
    fn stationary(self, v: f64, i: f64) -> f64 {
        let ratio = v / i;
        let denom = 1. + self.delta * ratio;
        let z = self.delta * (self.slow - ratio) / denom;
        if denom > 0. && z.is_finite() && z > -1. {
            z.ln_1p() / self.delta
        } else {
            f64::INFINITY
        }
    }
}
#[derive(Clone, Copy)]
enum Peak {
    Stationary,
    Event(usize),
    Endpoint,
}
#[derive(Clone, Copy)]
struct Trace {
    max: f64,
    peak: f64,
    spike: f64,
    kind: Peak,
}
impl Trace {
    fn observe(&mut self, value: f64, time: f64, kind: Peak) {
        if value > self.max {
            self.max = value;
            self.peak = time;
            self.kind = kind;
        }
    }
}
fn scan(p: &Prepared, events: &[usize], out: usize, c: TempotronConfig, k: Psp) -> Result<Trace> {
    let mut trace = Trace {
        max: 0.,
        peak: 0.,
        spike: f64::INFINITY,
        kind: Peak::Endpoint,
    };
    let mut v = 0.;
    let mut current = 0.;
    let mut offset = 0;
    while offset < events.len() {
        let first = events[offset];
        let start = p.t[first];
        let mut impulse = 0.;
        while offset < events.len() && p.t[events[offset]] == start {
            impulse += p.w[p.weight(out, events[offset])];
            offset += 1;
        }
        current += impulse;
        let end = events.get(offset).map_or(c.duration, |&i| p.t[i]);
        let width = end - start;
        let value = |t: f64| {
            let decay = (-t / k.slow).exp();
            let y = v * decay / k.norm + current * (decay * k.phi(t) / k.norm);
            (
                y,
                (current * (-t / k.fast).exp() - y * k.norm / k.slow) / k.norm,
            )
        };
        let critical = k.stationary(v, current);
        let mid = if critical > 0. && critical < width {
            critical
        } else {
            width
        };
        let mut lo = 0.;
        for hi in [mid, width] {
            if hi <= lo {
                continue;
            }
            let (left, s1) = value(lo);
            let (right, s2) = value(hi);
            if !left.is_finite() || !right.is_finite() {
                return Err(invalid("nonfinite Tempotron state"));
            }
            let stationary =
                critical > 0. && (critical - hi).abs() <= 8. * f64::EPSILON * (hi + hi.min(k.fast));
            let hit = right == c.threshold && !stationary && s2 > 0.;
            let rising = lo == 0. && left == c.threshold && s1 > 0.;
            if (left < c.threshold && (right > c.threshold || hit)) || rising {
                let spike = if rising {
                    start.next_up()
                } else if hit {
                    start + hi
                } else {
                    start
                        + solver::rising(lo, hi, |t| {
                            let (y, s) = value(t);
                            (y - c.threshold, s)
                        })?
                };
                if spike <= start || spike > c.duration + 8. * f64::EPSILON * c.duration {
                    return Err(invalid("Tempotron spike outside interval"));
                }
                let interior = critical > spike - start && critical < c.duration - start;
                let tail = if interior {
                    critical
                } else {
                    c.duration - start
                };
                return Ok(Trace {
                    max: value(tail).0,
                    peak: start + tail,
                    spike,
                    kind: if interior {
                        Peak::Stationary
                    } else {
                        Peak::Endpoint
                    },
                });
            }
            trace.observe(
                right,
                start + hi,
                if hi < width {
                    Peak::Stationary
                } else if end < c.duration {
                    Peak::Event(events[offset])
                } else {
                    Peak::Endpoint
                },
            );
            lo = hi;
        }
        v = value(width).0 * k.norm;
        current *= (-width / k.fast).exp();
    }
    Ok(trace)
}
#[derive(Clone, Copy)]
enum Field {
    Maximum,
    Peak,
    Spike,
}

/// After the first upcrossing the neuron rejects further events and its
/// existing response continues to its maximum or the end of the interval.
pub fn tempotron(x: &SpikeBatch, weight: &Tensor, c: TempotronConfig) -> Result<TempotronOutput> {
    let k = Psp::new(c)?;
    let p = Rc::new(x.prepare(weight, c.duration)?);
    let shape = vec![x.batches(), p.outputs];
    let mut traces = Vec::with_capacity(checked(&shape)?);
    for r in &p.ranges {
        for o in 0..p.outputs {
            traces.push(scan(&p, &p.order[r.clone()], o, c, k)?);
        }
    }
    let traces = Rc::new(traces);
    let output = |field: Field| -> Result<Tensor> {
        let p = p.clone();
        let traces = traces.clone();
        let data: Vec<_> = traces
            .iter()
            .map(|y| match field {
                Field::Maximum => y.max,
                Field::Peak => y.peak,
                Field::Spike => y.spike,
            })
            .collect();
        if !matches!(field, Field::Spike) {
            finite(p.dtype, &data)?;
        }
        Tensor::operation(
            data,
            shape.clone(),
            vec![x.times.clone(), weight.clone()],
            move |g| {
                let mut dt = vec![0.; p.t.len()];
                let mut dw = vec![0.; p.w.len()];
                for (j, (y, &seed)) in traces.iter().zip(g).enumerate() {
                    if seed == 0. {
                        continue;
                    }
                    let out = j % p.outputs;
                    let events = &p.order[p.ranges[j / p.outputs].clone()];
                    let at = if matches!(field, Field::Spike) {
                        y.spike
                    } else {
                        y.peak
                    };
                    if !at.is_finite() {
                        continue;
                    }
                    if matches!(field, Field::Peak) {
                        match y.kind {
                            Peak::Event(i) => {
                                dt[i] += seed;
                                continue;
                            }
                            Peak::Endpoint => continue,
                            Peak::Stationary => {}
                        }
                    }
                    let end = events.partition_point(|&i| p.t[i] < at.min(y.spike));
                    let active = &events[..end];
                    let mut factor = seed;
                    if !matches!(field, Field::Maximum) {
                        let mut slope = 0.;
                        for &i in active {
                            let (_, d, dd) = k.derivatives(at - p.t[i]);
                            slope += p.w[p.weight(out, i)]
                                * if matches!(field, Field::Spike) { d } else { dd };
                        }
                        if !slope.is_finite()
                            || if matches!(field, Field::Spike) {
                                slope <= 0.
                            } else {
                                slope >= 0.
                            }
                        {
                            return Err(invalid("singular Tempotron derivative"));
                        }
                        factor = -seed / slope;
                    }
                    let mut boundary = 0.;
                    for &i in active {
                        let col = p.weight(out, i);
                        let (v, d, dd) = k.derivatives(at - p.t[i]);
                        let (basis, slope) = if matches!(field, Field::Peak) {
                            (d, dd)
                        } else {
                            (v, d)
                        };
                        dw[col] += factor * basis;
                        let delta = factor * p.w[col] * slope;
                        dt[i] -= delta;
                        boundary += delta;
                    }
                    if matches!(field, Field::Maximum)
                        && let Peak::Event(i) = y.kind
                    {
                        dt[i] += boundary;
                    }
                }
                p.grad(dt, dw)
            },
        )
    };
    Ok(TempotronOutput {
        maximum: output(Field::Maximum)?,
        peak_time: output(Field::Peak)?,
        spike_time: output(Field::Spike)?,
    })
}
