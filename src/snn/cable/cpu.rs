//! CPU sequence scan. Workers own whole independent trajectories, including
//! all branches and synapses. Only states, never dense Jacobians, enter the tape.
mod system;
pub use system::refinement::{HhRefinement, HhRefinementReport};

use super::{HhReadout, Model, Spec};
use crate::{DType, Error, Result, snn::storage_scalar};
use system::{Row, System};

fn invalid() -> Error {
    Error::InvalidArgument(
        "nonfinite HH cable value, invalid gate or nonpositive coefficient".into(),
    )
}

fn too_large() -> Error {
    Error::InvalidShape("HH cable sequence exceeds available storage".into())
}

fn zeros(size: usize) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    values.try_reserve_exact(size).map_err(|_| too_large())?;
    values.resize(size, 0.);
    Ok(values)
}

struct Plan {
    system: System,
    geometry_len: usize,
    span: usize,
    n: usize,
    width: usize,
    batch: usize,
    steps: usize,
    substeps: usize,
    dtype: DType,
    voltage: bool,
}

pub(super) struct Tape {
    plan: Plan,
    // Unrounded states [trajectory, steps * substeps + 1, width].
    pub(super) history: Vec<f64>,
}

pub(super) fn forward(
    spec: &Spec,
    params: (&[f64], &[f64], &[f64]),
    input: &[f64],
    batch: usize,
    initial: Option<&[f64]>,
    dtype: DType,
    record: bool,
) -> Result<(Vec<f64>, Option<Tape>)> {
    let n = spec.morphology.len();
    let system = System::new(spec, params.0, params.1, params.2)?;
    let capacity = workers(input.len(), spec.substeps);
    // A worker may span the tail and head of two independent populations.
    // No divisibility constraint: a prime population still uses wide blocks.
    // Higher-order replay and coupled networks require whole trajectories.
    let span = if batch < capacity
        && spec.synapses.is_empty()
        && !system.has_axial
        && !spec.higher_order
    {
        (batch * n).div_ceil(capacity)
    } else {
        batch.div_ceil(capacity) * n
    };
    let width = 4 * n + spec.synapses.len();
    let steps = input.len() / (batch * n);
    let plan = Plan {
        system,
        geometry_len: params.2.len(),
        span,
        n,
        width,
        batch,
        steps,
        substeps: spec.substeps,
        dtype,
        voltage: spec.readout == HhReadout::Voltage,
    };
    let samples = batch.checked_mul(width).ok_or_else(too_large)?;
    let mut packed = zeros(input.len().checked_add(samples).ok_or_else(too_large)?)?;
    let (output, final_state) = packed.split_at_mut(input.len());
    if let Some(init) = initial {
        final_state.copy_from_slice(init);
    } else {
        let base = spec.base.initial().map(|x| storage_scalar(x, dtype));
        for state in final_state.chunks_exact_mut(width) {
            for cell in state[..4 * n].as_chunks_mut::<4>().0 {
                cell.copy_from_slice(&base);
            }
        }
    }
    let mut history = if record {
        let sub = steps
            .checked_mul(spec.substeps)
            .and_then(|t| t.checked_add(1))
            .ok_or_else(too_large)?;
        zeros(samples.checked_mul(sub).ok_or_else(too_large)?)?
    } else {
        Vec::new()
    };
    plan.batches(output, final_state, &mut history, |mut chunk| {
        let capacity = span.min(n);
        let mut rows = vec![Row::default(); capacity];
        let mut scratch = if record {
            Vec::new()
        } else {
            vec![0.; 4 * capacity + spec.synapses.len()]
        };
        let height = chunk.history.len() / chunk.states.len();
        for segment in plan.segments(chunk.start) {
            let Segment {
                col,
                offset,
                n,
                width,
                state_start,
            } = segment;
            let state = &mut chunk.states[state_start..][..width];
            let network = plan.system.partition(offset, n);
            validate(state, n)?;
            let tape = &mut chunk.history[state_start * height..][..width * height];
            if record {
                tape[..width].copy_from_slice(state);
            }
            for t in 0..steps {
                let j = t * batch * plan.n + chunk.start + col;
                let y = chunk.rows.at(t, col, n);
                for sub in 0..spec.substeps {
                    let (old, next) = if record {
                        let k = (t * spec.substeps + sub + 1) * width;
                        let (history, tail) = tape.split_at_mut(k);
                        let previous = if sub == 0 && dtype != DType::F64 {
                            &*state
                        } else {
                            &history[k - width..]
                        };
                        (previous, &mut tail[..width])
                    } else {
                        (&*state, &mut scratch[..width])
                    };
                    network.step(old, next, &input[j..j + n], y, &mut rows[..n])?;
                    validate(next, n)?;
                    if sub + 1 == spec.substeps && dtype == DType::F32 {
                        for (dst, &x) in state.iter_mut().zip(next.iter()) {
                            *dst = f64::from(x as f32);
                        }
                    } else if !record || (sub + 1 == spec.substeps && t + 1 == steps) {
                        state.copy_from_slice(next);
                    }
                }
                if dtype == DType::F32 {
                    // Rounding a valid gate cannot leave [0, 1]. Only the
                    // unbounded voltages can overflow on conversion to F32.
                    for (j, out) in y.iter_mut().enumerate() {
                        let v = state[4 * j];
                        if !v.is_finite() {
                            return Err(invalid());
                        }
                        if plan.voltage {
                            *out = v;
                        } else if f64::from(*out as f32) != *out {
                            return Err(invalid());
                        }
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok((packed, record.then_some(Tape { plan, history })))
}

impl Tape {
    pub(super) fn backward(&self, grad: &[f64]) -> Result<Vec<Vec<f64>>> {
        let p = &self.plan;
        let n = p.n;
        let (seed, initial) = grad.split_at(p.batch * p.steps * n);
        let mut initial = initial.to_vec();
        let mut dx = zeros(seed.len())?;
        let height = self.history.len() / p.batch / p.width;
        let synapses = p.width - 4 * n;
        // Partitioned populations have no edges. Neither isolated areas
        // nor their inactive axial gains influence a density-driven cell.
        let geometry = if p.system.has_axial || synapses > 0 {
            p.geometry_len
        } else {
            0
        };
        let columns = 10 * n + synapses + geometry;
        let mut parts = p
            .batches(&mut dx, &mut initial, &mut [], |mut chunk| {
                let capacity = n.min(p.span);
                let mut dp = zeros(10 * capacity + synapses + geometry)?;
                let mut adjoint = p.system.adjoint(capacity);
                let round = p.dtype == DType::F32 && p.steps > 1;
                let mut rounded = if round {
                    vec![0.; 4 * capacity + synapses]
                } else {
                    Vec::new()
                };
                let base = p.state_offset(chunk.start);
                for segment in p.segments(chunk.start) {
                    let Segment {
                        col,
                        offset,
                        n,
                        width,
                        state_start,
                    } = segment;
                    let carry = &mut chunk.states[state_start..][..width];
                    let network = p.system.partition(offset, n);
                    let partial = &mut dp[10 * (col % p.n)..][..10 * n + synapses + geometry];
                    let tape = &self.history[(base + state_start) * height..][..width * height];
                    for t in (0..p.steps).rev() {
                        let k = t * p.batch * p.n + chunk.start + col;
                        let dy = &seed[k..k + n];
                        if p.voltage {
                            for (j, g) in dy.iter().enumerate() {
                                carry[4 * j] += g;
                            }
                        }
                        let input_grad = chunk.rows.at(t, col, n);
                        for sub in (0..p.substeps).rev() {
                            let start = (t * p.substeps + sub) * width;
                            let (mut old, next) = tape[start..start + 2 * width].split_at(width);
                            // Keep the unrounded last substep for its pullback. Only
                            // the state used to begin a new frame is rounded.
                            if round && sub == 0 && t != 0 {
                                for (dst, &x) in rounded.iter_mut().zip(old) {
                                    *dst = f64::from(x as f32);
                                }
                                old = &rounded[..width];
                            }
                            network.reverse(
                                old,
                                next,
                                dy,
                                carry,
                                (input_grad, partial),
                                &mut adjoint,
                            )?;
                        }
                    }
                }
                Ok(((chunk.start % n) * 10, dp))
            })?
            .into_iter();
        let (_, mut dp) = parts.next().ok_or_else(invalid)?;
        dp.resize(columns, 0.);
        for (start, chunk) in parts {
            // A worker may straddle the end of the population and resume
            // at its first compartment in the next batch item.
            let (prefix, suffix) = dp.split_at_mut(start);
            for (x, g) in suffix.iter_mut().chain(prefix).zip(chunk) {
                *x += g;
            }
        }
        if dx.iter().chain(&dp).chain(&initial).any(|x| !x.is_finite()) {
            return Err(Error::Autograd("nonfinite HH cable gradient".into()));
        }
        let mut geometry = dp.split_off(10 * n + synapses);
        geometry.resize(p.geometry_len, 0.);
        let gains = dp.split_off(10 * n);
        Ok(vec![dx, dp, gains, geometry, initial])
    }
}

struct Batch<'a> {
    start: usize,
    rows: Rows<'a>,
    states: &'a mut [f64],
    history: &'a mut [f64],
}

enum Rows<'a> {
    Full(&'a mut [f64], usize),
    Section(Vec<&'a mut [f64]>),
}

impl Rows<'_> {
    fn at(&mut self, t: usize, col: usize, n: usize) -> &mut [f64] {
        match self {
            Self::Full(y, stride) => &mut y[t * *stride + col..][..n],
            Self::Section(strips) => &mut strips[t][col..col + n],
        }
    }
}

fn workers(len: usize, substeps: usize) -> usize {
    let capacity = (len.saturating_mul(substeps) / 4096).min(8);
    if capacity > 1 {
        capacity.min(crate::cpu::num_threads())
    } else {
        1
    }
}

fn validate(state: &[f64], n: usize) -> Result<()> {
    let (nodes, synapses) = state.split_at(n * 4);
    let valid = |v: &f64| (0. ..=1.).contains(v);
    for [v, m, h, n] in nodes.as_chunks::<4>().0 {
        if !v.is_finite() || !valid(m) || !valid(h) || !valid(n) {
            return Err(invalid());
        }
    }
    if !synapses.iter().all(valid) {
        return Err(invalid());
    }
    Ok(())
}

struct Segment {
    col: usize,
    offset: usize,
    n: usize,
    width: usize,
    state_start: usize,
}

impl Plan {
    fn state_offset(&self, col: usize) -> usize {
        (col / self.n) * self.width + (col % self.n) * 4
    }

    fn segments(&self, start: usize) -> impl Iterator<Item = Segment> {
        let end = (self.n * self.batch - start).min(self.span);
        let mut col = 0;
        std::iter::from_fn(move || {
            if col >= end {
                return None;
            }
            let offset = (start + col) % self.n;
            let n = (self.n - offset).min(end - col);
            let width = 4 * n + (self.width - 4 * self.n);
            let segment = Segment {
                col,
                offset,
                n,
                width,
                state_start: self.state_offset(col),
            };
            col += n;
            Some(segment)
        })
    }

    fn batches<T: Send>(
        &self,
        output: &mut [f64],
        states: &mut [f64],
        history: &mut [f64],
        run: impl Fn(Batch<'_>) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let stride = self.n * self.batch;
        if self.span == stride {
            return Ok(vec![run(Batch {
                start: 0,
                rows: Rows::Full(output, stride),
                states,
                history,
            })?]);
        }
        let span = self.span;
        let mut strips: Vec<Vec<_>> = (0..stride.div_ceil(span))
            .map(|_| Vec::with_capacity(self.steps))
            .collect();
        for y in output.chunks_exact_mut(stride) {
            for (rows, strip) in strips.iter_mut().zip(y.chunks_mut(span)) {
                rows.push(strip);
            }
        }
        let tape_per_state = history.len() / states.len();
        let mut remaining = history;
        let mut work = states
            .chunks_mut(self.state_offset(span))
            .zip(strips)
            .enumerate()
            .map(|(idx, (states, rows))| {
                let (history, rest) =
                    std::mem::take(&mut remaining).split_at_mut(tape_per_state * states.len());
                remaining = rest;
                Batch {
                    start: idx * span,
                    rows: Rows::Section(rows),
                    states,
                    history,
                }
            });
        std::thread::scope(|scope| {
            let first = work.next().ok_or_else(invalid)?;
            let run = &run;
            let workers: Vec<_> = work.map(|part| scope.spawn(move || run(part))).collect();
            let mut partials = vec![run(first)?];
            for worker in workers {
                partials.push(worker.join().map_err(|_| invalid())??);
            }
            Ok(partials)
        })
    }
}
