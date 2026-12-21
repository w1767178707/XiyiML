//! Sparse Hodgkin–Huxley adjoint. The tape stores one input and one four-value
//! checkpoint per frame. Integrator stages are recomputed locally in reverse.
use super::{
    Model, Scalar, Solver, StatefulNeuron, Step, integrate_with,
    scalar::{Arena, Dual, Symbol},
    sequence::{Prepared, array},
};
use crate::{
    DType, Error, Result, Tensor, func, is_grad_enabled,
    snn::{HhConfig, HhReadout, ionic::hh_rates, storage_scalar},
};

type State = [f64; 4];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    Only(HhReadout),
    Final,
    Trace,
}

impl Output {
    fn state_len(self, count: usize, width: usize) -> usize {
        match self {
            Self::Only(_) => 0,
            Self::Final => width,
            Self::Trace => count,
        }
    }
}

impl StatefulNeuron<HhConfig, 4> {
    /// Apply shared log-conductance gains in [Na, K, leak] order. A zero
    /// vector reproduces the configured cell. The input is time-major.
    /// Returns spike counts and final [v, m, h, n] without changing the stream.
    pub fn hh_with_log_gains(
        &self,
        input: &Tensor,
        initial: Option<&[Tensor; 4]>,
        log_gains: &Tensor,
    ) -> Result<(Tensor, [Tensor; 4])> {
        self.hh_scan(input, initial, Some(log_gains), false)
    }

    /// Like [Self::hh_with_log_gains], returning all post-frame states.
    /// Each time-major state and the spike tensor has the input shape.
    pub fn hh_trace_with_log_gains(
        &self,
        input: &Tensor,
        initial: Option<&[Tensor; 4]>,
        log_gains: &Tensor,
    ) -> Result<(Tensor, [Tensor; 4])> {
        self.hh_scan(input, initial, Some(log_gains), true)
    }

    pub(super) fn hh_scan(
        &self,
        input: &Tensor,
        initial: Option<&[Tensor; 4]>,
        log_gains: Option<&Tensor>,
        trace: bool,
    ) -> Result<(Tensor, [Tensor; 4])> {
        let output = if trace { Output::Trace } else { Output::Final };
        let packed = self.hh_packed(input, initial, log_gains, output)?;
        let shape = input.shape();
        let count = input.numel();
        let state_len = output.state_len(count, count / shape[0]);
        let spikes = packed.narrow(0, 0, count)?.reshape(&shape)?;
        let state_shape = if trace { &shape[..] } else { &shape[1..] };
        let states = array((0..4).map(|j| {
            let state = packed
                .narrow(0, count + j * state_len, state_len)?
                .reshape(state_shape)?;
            // A detached stream need only keep the last frame alive.
            Ok(if trace { state } else { state.copy() })
        }))?;
        Ok((spikes, states))
    }

    pub(in crate::snn) fn hh_readout(
        &self,
        input: &Tensor,
        log_gains: &Tensor,
        readout: HhReadout,
    ) -> Result<Tensor> {
        self.hh_packed(input, None, Some(log_gains), Output::Only(readout))?
            .reshape(&input.shape())
    }

    fn hh_packed(
        &self,
        input: &Tensor,
        initial: Option<&[Tensor; 4]>,
        log_gains: Option<&Tensor>,
        output: Output,
    ) -> Result<Tensor> {
        let Prepared {
            mut parents, state, ..
        } = self.prepare(input, initial)?;
        let dtype = input.dtype();
        let step = self.step;
        let mut cell = step;
        if let Some(gains) = log_gains {
            if gains.shape() != [3] || gains.dtype() != dtype {
                return Err(Error::InvalidArgument(
                    "HH log gains must have shape [3] and the input dtype".into(),
                ));
            }
            let values = gains.data();
            let mut effective = cell.model.conductances();
            for (g, value) in effective.iter_mut().zip(values) {
                *g *= value.exp();
                if !value.is_finite() || !g.is_finite() {
                    return Err(Error::InvalidArgument(
                        "nonfinite HH gain or conductance".into(),
                    ));
                }
            }
            [cell.model.g_na, cell.model.g_k, cell.model.g_leak] = effective;
            parents.push(gains.clone());
        }
        let record = is_grad_enabled() && parents.iter().any(Tensor::requires_grad);
        let width = state.len();
        let drive = input.data();
        let plan = Plan {
            cell,
            width,
            output,
            gains: log_gains.is_some(),
        };
        let (values, history) = plan.forward(&drive, state, dtype, record)?;
        let len = values.len();
        // All outputs share one backward traversal, even when the loss reads
        // several trajectories as well as the spike counts.
        if record {
            let args = parents.clone();
            Tensor::operation_with_graph(
                values,
                vec![len],
                parents,
                move |g| plan.backward(&drive, &history, g),
                move |g| {
                    let (_, pullback) =
                        func::vjp(|args| Ok(vec![replay(step, args, output)?]), &args)?;
                    pullback.apply(std::slice::from_ref(g), true)
                },
            )
        } else {
            Tensor::new_with_dtype(values, vec![len], dtype)
        }
    }
}

struct Plan {
    cell: Step<HhConfig>,
    width: usize,
    output: Output,
    gains: bool,
}

// A worker owns the same contiguous lane range in every time row. Keep the
// common serial path allocation-free, including very long single-lane runs.
enum Rows<'a, T> {
    Full(&'a mut [T]),
    Stripe(Vec<&'a mut [T]>),
}

impl<T> Rows<'_, T> {
    #[inline]
    fn put(&mut self, row: usize, col: usize, width: usize, value: T) {
        match self {
            Self::Full(data) => data[row * width + col] = value,
            Self::Stripe(rows) => rows[row][col] = value,
        }
    }
}

fn stripes<T>(data: &mut [T], width: usize, span: usize) -> Vec<Rows<'_, T>> {
    let mut strips: Vec<Vec<_>> = (0..width.div_ceil(span))
        .map(|_| Vec::with_capacity(data.len() / width))
        .collect();
    for row in data.chunks_exact_mut(width) {
        for (strip, segment) in strips.iter_mut().zip(row.chunks_mut(span)) {
            strip.push(segment);
        }
    }
    strips.into_iter().map(Rows::Stripe).collect()
}

impl Plan {
    fn lanes(
        &self,
        count: usize,
        state: &mut [State],
        output: &mut [f64],
        history: &mut [State],
        run: impl Fn(usize, &mut [State], Rows<f64>, Rows<State>) -> Result<[f64; 3]> + Sync,
    ) -> Result<[f64; 3]> {
        let work = count.saturating_mul(self.cell.substeps);
        let capacity = (work / 4096).min(self.width / 8).min(8);
        let workers = if capacity > 1 {
            capacity.min(crate::cpu::num_threads())
        } else {
            1
        };
        if workers == 1 {
            return run(0, state, Rows::Full(output), Rows::Full(history));
        }
        let span = self.width.div_ceil(workers).next_multiple_of(8);
        let mut chunks = state
            .chunks_mut(span)
            .zip(stripes(output, self.width, span))
            .zip(stripes(history, self.width, span));
        std::thread::scope(|scope| {
            let ((v, y), tape) = chunks.next().expect("nonempty lane range");
            let run = &run;
            let jobs: Vec<_> = chunks
                .enumerate()
                .map(|(i, ((v, y), tape))| scope.spawn(move || run((i + 1) * span, v, y, tape)))
                .collect();
            let mut total = run(0, v, y, tape)?;
            // Fixed stripe order, without atomic additions in the inner loop.
            for job in jobs {
                for (acc, delta) in total.iter_mut().zip(job.join().expect("HH lane worker")?) {
                    *acc += delta;
                }
            }
            Ok(total)
        })
    }

    fn forward(
        &self,
        drive: &[f64],
        mut state: Vec<State>,
        dtype: DType,
        record: bool,
    ) -> Result<(Vec<f64>, Vec<State>)> {
        let count = drive.len();
        let len = self.output.state_len(count, self.width);
        let mut packed = vec![0.; count + 4 * len];
        let mut history = if record {
            vec![[0.; 4]; count]
        } else {
            Vec::new()
        };
        let steps = count / self.width;
        self.lanes(
            count,
            &mut state,
            &mut packed,
            &mut history,
            |start, lanes, mut out, mut tape| {
                for t in 0..steps {
                    for (i, lane) in lanes.iter_mut().enumerate() {
                        let current = drive[t * self.width + start + i];
                        if !current.is_finite() {
                            return Err(Error::InvalidArgument("nonfinite HH input".into()));
                        }
                        if record {
                            tape.put(t, i, self.width, *lane);
                        }
                        let (spike, next) = self.cell.advance(*lane, [current, 0., 0.])?;
                        if storage_scalar(spike, dtype) != spike {
                            return Err(Error::InvalidArgument(
                                "frame spike count is inexact in the input dtype".into(),
                            ));
                        }
                        *lane = next.map(|v| storage_scalar(v, dtype));
                        self.cell.model.validate_state(*lane)?;
                        let voltage = self.output == Output::Only(HhReadout::Voltage);
                        out.put(t, i, self.width, if voltage { lane[0] } else { spike });
                        if self.output == Output::Trace
                            || (self.output == Output::Final && t + 1 == steps)
                        {
                            let idx = if self.output == Output::Trace { t } else { 0 };
                            for (k, &v) in lane.iter().enumerate() {
                                out.put(steps + k * (len / self.width) + idx, i, self.width, v);
                            }
                        }
                    }
                }
                Ok([0.; 3])
            },
        )?;
        Ok((packed, history))
    }

    fn backward(&self, drive: &[f64], history: &[State], grad: &[f64]) -> Result<Vec<Vec<f64>>> {
        let count = drive.len();
        let len = self.output.state_len(count, self.width);
        let mut dx = vec![0.; count];
        let mut carry = vec![[0.; 4]; self.width];
        let steps = count / self.width;
        let dg = self.lanes(
            count,
            &mut carry,
            &mut dx,
            &mut [],
            |start, lanes, mut grad_input, _| {
                let mut dg = [0.; 3];
                let mut stages = Vec::new();
                for t in (0..steps).rev() {
                    for (i, q) in lanes.iter_mut().enumerate() {
                        let j = t * self.width + start + i;
                        let mut seed = grad[j];
                        if self.output == Output::Only(HhReadout::Voltage) {
                            q[0] += seed;
                            seed = 0.;
                        } else if self.output == Output::Trace
                            || (self.output == Output::Final && t + 1 == steps)
                        {
                            let idx = if self.output == Output::Trace {
                                j
                            } else {
                                start + i
                            };
                            for k in 0..4 {
                                q[k] += grad[count + k * len + idx];
                            }
                        }
                        let d = self.pullback(history[j], drive[j], seed, q, &mut dg, &mut stages);
                        grad_input.put(t, i, self.width, d);
                    }
                }
                Ok(dg)
            },
        )?;
        let mut grads = vec![dx];
        grads.extend((0..4).map(|j| carry.iter().map(|s| s[j]).collect()));
        if self.gains {
            grads.push(dg.to_vec());
        }
        Ok(grads)
    }

    fn pullback(
        &self,
        mut x: State,
        drive: f64,
        seed: f64,
        q: &mut State,
        dg: &mut [f64; 3],
        stages: &mut Vec<Stage>,
    ) -> f64 {
        let cell = self.cell;
        let dt = cell.model.dt / cell.substeps as f64;
        let threshold = cell.model.threshold;
        stages.clear();
        for _ in 0..cell.substeps {
            let mut stage = Stage::default();
            let mut i = 0;
            let next = integrate_with(x, dt, cell.solver, |state| {
                let (flow, jac) = Jacobian::at(&cell.model, state, drive);
                stage.jac[i] = jac;
                i += 1;
                flow
            });
            if seed != 0. {
                if x[0] < threshold {
                    stage.after = seed * cell.surrogate.slope(next[0] - threshold);
                }
                if next[0] >= threshold {
                    stage.before = -seed * cell.surrogate.slope(x[0] - threshold);
                }
            }
            stages.push(stage);
            x = next;
        }
        let mut dx = 0.;
        for stage in stages.iter().rev() {
            q[0] += stage.after;
            let mut back = |i: usize, seed: State| {
                dx += seed[0] / cell.model.capacitance;
                let jac = &stage.jac[i];
                if self.gains {
                    for (d, current) in dg.iter_mut().zip(jac.currents) {
                        *d -= seed[0] * current / cell.model.capacitance;
                    }
                }
                jac.apply(seed)
            };
            let add = |u: State, v: State| std::array::from_fn(|i| u[i] + v[i]);
            let scale = |v: State, a: f64| v.map(|x| x * a);
            *q = match cell.solver {
                Solver::Euler => add(*q, back(0, scale(*q, dt))),
                Solver::Midpoint => {
                    let j2 = back(1, scale(*q, dt));
                    add(add(*q, j2), back(0, scale(j2, dt * 0.5)))
                }
                Solver::Rk4 => {
                    let k4 = scale(*q, dt / 6.);
                    let k23 = scale(k4, 2.);
                    let u4 = back(3, k4);
                    let u3 = back(2, add(k23, scale(u4, dt)));
                    let u2 = back(1, add(k23, scale(u3, dt * 0.5)));
                    let u1 = back(0, add(k4, scale(u2, dt * 0.5)));
                    add(add(add(add(*q, u4), u3), u2), u1)
                }
            };
            q[0] += stage.before;
        }
        dx
    }
}

#[derive(Default)]
struct Stage {
    jac: [Jacobian; 4],
    before: f64,
    after: f64,
}

// Only voltage couples the gates. A single tangent through the shared rate
// equations gives all three d(gate')/dv, including the removable singularities.
#[derive(Default)]
struct Jacobian {
    voltage: State,
    d_v: [f64; 3],
    d_gate: [f64; 3],
    currents: [f64; 3],
}

impl Jacobian {
    fn at(model: &HhConfig, state: State, drive: f64) -> (State, Self) {
        let [v, m, h, n] = state;
        let rates = hh_rates(Dual::<1>::variable(v, 0));
        let changes = std::array::from_fn::<_, 3, _>(|i| {
            rates[i].change(Dual::constant(state[i + 1])) * model.rate_scale
        });
        let currents = model.currents(state, model.conductances());
        let [na, k, leak] = currents;
        let c = model.capacitance;
        let flow = [
            (drive - na - k - leak) / c,
            changes[0].value,
            changes[1].value,
            changes[2].value,
        ];
        let sodium = m * m * model.g_na;
        let potassium = n * n * n * model.g_k;
        let voltage = [
            -(sodium * m * h + potassium * n + model.g_leak) / c,
            -3. * sodium * h * (v - model.e_na) / c,
            -sodium * m * (v - model.e_na) / c,
            -4. * potassium * (v - model.e_k) / c,
        ];
        let d_v = changes.map(|g| g.partials[0]);
        let d_gate = rates.map(|r| -(r.open.value + r.close.value) * model.rate_scale);
        (
            flow,
            Self {
                voltage,
                d_v,
                d_gate,
                currents,
            },
        )
    }

    fn apply(&self, q: State) -> State {
        let mut out = self.voltage.map(|v| v * q[0]);
        for j in 0..3 {
            out[0] += self.d_v[j] * q[j + 1];
            out[j + 1] += self.d_gate[j] * q[j + 1];
        }
        out
    }
}

// Replay only for graph-building VJPs. Use the same equations and frame
// rounding as the numeric path, including the derivative of exp(log_gain).
fn replay(step: Step<HhConfig>, args: &[Tensor], output: Output) -> Result<Tensor> {
    let input = args[0].flatten()?.to_dtype(DType::F64)?;
    let width = args[1].numel();
    let dtype = args[0].dtype();
    let mut state: [Tensor; 4] = array(args[1..5].iter().map(Tensor::flatten))?;
    let mut spikes = Vec::new();
    let mut traces: [Vec<Tensor>; 4] = std::array::from_fn(|_| Vec::new());
    let dt = step.model.dt / step.substeps as f64;
    let threshold = step.model.threshold;
    let log = args.get(5).map(|g| g.to_dtype(DType::F64)).transpose()?;
    let voltage_only = output == Output::Only(HhReadout::Voltage);
    for t in 0..args[0].shape()[0] {
        let mut next: [Vec<Tensor>; 4] = std::array::from_fn(|_| Vec::with_capacity(width));
        for i in 0..width {
            let arena = Arena::default();
            let mut x = std::array::from_fn(|j| {
                arena.insert(
                    state[j]
                        .select(0, i as isize)
                        .and_then(|v| v.to_dtype(DType::F64)),
                )
            });
            let current = arena.insert(input.select(0, (t * width + i) as isize));
            let mut gains = step.model.conductances().map(Symbol::constant);
            if let Some(log) = &log {
                for (j, g) in gains.iter_mut().enumerate() {
                    *g = *g * arena.insert(log.select(0, j as isize)).exp();
                }
            }
            let mut count = Symbol::constant(0.);
            for _ in 0..step.substeps {
                let y = integrate_with(x, dt, step.solver, |s| step.model.flow(s, current, gains));
                if !voltage_only {
                    count = count
                        + (Symbol::constant(1.) - (x[0] - threshold).spike(step.surrogate))
                            * (y[0] - threshold).spike(step.surrogate);
                }
                x = y;
            }
            arena.check()?;
            if !voltage_only {
                spikes.push(count.tensor());
            }
            for (values, v) in next.iter_mut().zip(x) {
                values.push(v.tensor());
            }
        }
        state = array(
            next.into_iter()
                .map(|row| Tensor::stack(&row, 0)?.to_dtype(dtype)),
        )?;
        if output == Output::Trace {
            for (row, v) in traces.iter_mut().zip(&state) {
                row.push(v.clone());
            }
        } else if voltage_only {
            traces[0].push(state[0].clone());
        }
    }
    if voltage_only {
        return Tensor::concat(&traces[0], 0);
    }
    let spikes = Tensor::stack(&spikes, 0)?.to_dtype(dtype)?;
    if output == Output::Only(HhReadout::Spikes) {
        return Ok(spikes);
    }
    let mut parts = vec![spikes];
    if output == Output::Trace {
        for row in traces {
            parts.push(Tensor::concat(&row, 0)?);
        }
    } else {
        parts.extend(state);
    }
    Tensor::concat(&parts, 0)
}
