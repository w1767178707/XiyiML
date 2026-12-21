use super::{
    Model, Scalar, StatefulNeuron, Step,
    scalar::{Arena, Dual, Symbol},
};
use crate::{DType, Error, Result, Tensor, func, is_grad_enabled};
use std::rc::Rc;

#[derive(Clone, Copy)]
enum Output {
    Spikes,
    Final(usize),
    Trajectory(usize),
}

struct Jacobians<const N: usize> {
    width: usize,
    channels: usize,
    partials: Vec<f64>,
}

impl<const N: usize> Jacobians<N> {
    fn backward(&self, output: Output, g: &[f64]) -> Vec<Vec<f64>> {
        let cols = N + self.channels;
        let rows = N + 1;
        let count = self.partials.len() / (cols * rows);
        let mut dx = vec![0.; count * self.channels];
        let mut carry = vec![[0.; N]; self.width];
        if let Output::Final(j) = output {
            for (lane, &seed) in carry.iter_mut().zip(g) {
                lane[j] = seed;
            }
        }
        for (i, jacobian) in self.partials.chunks_exact(cols * rows).enumerate().rev() {
            let state = &mut carry[i % self.width];
            if let Output::Trajectory(j) = output {
                state[j] += g[i];
            }
            let spike = if matches!(output, Output::Spikes) {
                g[i]
            } else {
                0.
            };
            let mut partial = [0.; 7];
            for (row, seed) in jacobian
                .chunks_exact(cols)
                .zip(state.iter().copied().chain([spike]))
            {
                for (p, &v) in partial.iter_mut().zip(row) {
                    *p += v * seed;
                }
            }
            state.copy_from_slice(&partial[..N]);
            dx[i * self.channels..(i + 1) * self.channels].copy_from_slice(&partial[N..cols]);
        }
        let mut gradients = vec![dx];
        gradients.extend((0..N).map(|j| carry.iter().map(|s| s[j]).collect()));
        gradients
    }
}

pub(super) fn array<T, const N: usize>(items: impl Iterator<Item = Result<T>>) -> Result<[T; N]> {
    items
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| Error::InvalidShape("incorrect neuron state count".into()))
}

pub(super) struct Prepared<const N: usize> {
    pub shape: Vec<usize>,
    pub parents: Vec<Tensor>,
    pub state: Vec<[f64; N]>,
}

impl<M: Model<N>, const N: usize> StatefulNeuron<M, N> {
    pub(super) fn prepare(
        &self,
        input: &Tensor,
        initial: Option<&[Tensor; N]>,
    ) -> Result<Prepared<N>> {
        let mut shape = input.shape();
        let dtype = input.dtype();
        if !dtype.is_floating() {
            return Err(Error::InvalidArgument(
                "neuron input must be floating point".into(),
            ));
        }
        if M::CHANNELS > 1 && shape.pop() != Some(M::CHANNELS) {
            return Err(Error::InvalidShape(format!(
                "expected {} input channels on last axis",
                M::CHANNELS
            )));
        }
        if shape.is_empty() || shape.contains(&0) {
            return Err(Error::InvalidShape(
                "expected nonempty time-major neuron input".into(),
            ));
        }
        let frame = &shape[1..];
        let count = input.numel() / M::CHANNELS;
        let width = count / shape[0];
        let model = self.model();
        let state_types: [DType; N] = std::array::from_fn(|j| {
            if model.high_precision_state(j) {
                DType::F64
            } else {
                dtype
            }
        });
        let mut parents = vec![input.clone()];
        let initial: [Tensor; N] = match initial {
            Some(initial) => {
                if initial.iter().enumerate().any(|(j, v)| {
                    v.shape() != frame || (v.dtype() != state_types[j] && v.dtype() != dtype)
                }) {
                    return Err(Error::InvalidShape(
                        "neuron state must match frame shape and dtype".into(),
                    ));
                }
                array(
                    initial
                        .iter()
                        .zip(state_types)
                        .map(|(t, kind)| t.to_dtype(kind)),
                )?
            }
            None => array(
                model
                    .initial()
                    .into_iter()
                    .zip(state_types)
                    .map(|(x, kind)| Tensor::full(frame, x, kind)),
            )?,
        };
        let initial_values = initial.each_ref().map(Tensor::data);
        parents.extend(initial);
        let mut state = Vec::with_capacity(width);
        for (i, _) in initial_values[0].iter().enumerate() {
            let lane = std::array::from_fn(|j| initial_values[j][i]);
            if lane.iter().any(|v| !v.is_finite()) {
                return Err(invalid_value());
            }
            model.validate_state(lane)?;
            state.push(lane);
        }
        Ok(Prepared {
            shape,
            parents,
            state,
        })
    }

    pub(super) fn scan(
        &self,
        input: &Tensor,
        initial: Option<&[Tensor; N]>,
        trace: bool,
    ) -> Result<(Tensor, [Tensor; N])> {
        if let Some(hh) =
            (self as &dyn std::any::Any).downcast_ref::<StatefulNeuron<crate::snn::HhConfig, 4>>()
        {
            let initial = initial.map(|s| s.as_slice().try_into().expect("four HH states"));
            let (spikes, states) = hh.hh_scan(input, initial, None, trace)?;
            return Ok((spikes, array(states.into_iter().map(Ok))?));
        }
        let Prepared {
            shape,
            parents,
            mut state,
        } = self.prepare(input, initial)?;
        let model = self.model();
        let dtype = input.dtype();
        let frame = &shape[1..];
        let count = input.numel() / M::CHANNELS;
        let width = state.len();
        let state_types: [DType; N] = std::array::from_fn(|j| parents[1 + j].dtype());
        let record = is_grad_enabled() && parents.iter().any(Tensor::requires_grad);
        let cols = N + M::CHANNELS;
        let mut partials = Vec::new();
        if record {
            let size = count
                .checked_mul((N + 1) * cols)
                .ok_or_else(invalid_value)?;
            partials.try_reserve_exact(size).map_err(|_| {
                Error::InvalidShape("neuron Jacobian exceeds available memory".into())
            })?;
        }
        let mut spikes = Vec::with_capacity(count);
        let mut history = if trace {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        for (i, raw) in input.data().chunks_exact(M::CHANNELS).enumerate() {
            let mut drive = [0.; 3];
            drive[..M::CHANNELS].copy_from_slice(raw);
            if !raw.iter().all(|v| v.is_finite()) {
                return Err(invalid_value());
            }
            model.validate_drive(drive)?;
            let lane = &mut state[i % width];
            let (spike, next) = if record {
                let x: [Dual; N] = std::array::from_fn(|j| Dual::variable(lane[j], j));
                let u = std::array::from_fn(|j| Dual::variable(drive[j], N + j));
                let (s, y) = self.step.advance(x, u)?;
                for v in y.iter().chain([&s]) {
                    partials.extend_from_slice(&v.partials[..cols]);
                }
                (s.value, y.map(|v| v.value))
            } else {
                self.step.advance(*lane, drive)?
            };
            *lane = std::array::from_fn(|j| super::super::storage_scalar(next[j], state_types[j]));
            if !lane.iter().all(|v| v.is_finite()) {
                return Err(invalid_value());
            }
            if super::super::storage_scalar(spike, dtype) != spike {
                return Err(Error::InvalidArgument(
                    "frame spike count is inexact in the input dtype".into(),
                ));
            }
            model.validate_state(*lane)?;
            spikes.push(spike);
            if trace {
                history.push(*lane);
            }
        }
        let derivatives = Rc::new(Jacobians::<N> {
            width,
            channels: M::CHANNELS,
            partials,
        });
        let step = self.step;
        let attach = |values: Vec<f64>, shape: &[usize], output: Output| {
            let kind = match output {
                Output::Spikes => dtype,
                Output::Final(j) | Output::Trajectory(j) => state_types[j],
            };
            if !record {
                return Tensor::new_with_dtype(values, shape.to_vec(), kind);
            }
            let jac = derivatives.clone();
            let args = parents.clone();
            Tensor::operation_with_graph(
                values,
                shape.to_vec(),
                parents.clone(),
                move |g| Ok(jac.backward(output, g)),
                move |g| {
                    let (_, pullback) = func::vjp(
                        |args| Ok(vec![replay(step, args, output)?.to_dtype(g.dtype())?]),
                        &args,
                    )?;
                    pullback.apply(std::slice::from_ref(g), true)
                },
            )?
            .to_dtype(kind)
        };
        let spikes = attach(spikes, &shape, Output::Spikes)?;
        let states = array((0..N).map(|j| {
            if trace {
                attach(
                    history.iter().map(|s| s[j]).collect(),
                    &shape,
                    Output::Trajectory(j),
                )
            } else {
                attach(
                    state.iter().map(|s| s[j]).collect(),
                    frame,
                    Output::Final(j),
                )
            }
        }))?;
        Ok((spikes, states))
    }
}

fn invalid_value() -> Error {
    Error::InvalidArgument(
        "nonfinite neuron input or state; check parameters, dt and substeps".into(),
    )
}

fn replay<M: Model<N>, const N: usize>(
    step: Step<M>,
    args: &[Tensor],
    output: Output,
) -> Result<Tensor> {
    let dtype = args[0].dtype();
    let steps = args[0].shape()[0];
    let width = args[1].numel();
    let input = args[0].flatten()?.to_dtype(DType::F64)?;
    let mut state: [Tensor; N] = array(args[1..].iter().map(Tensor::flatten))?;
    let mut frames = Vec::new();
    for t in 0..steps {
        let mut next: [Vec<Tensor>; N] = std::array::from_fn(|_| Vec::with_capacity(width));
        let mut spikes = Vec::with_capacity(width);
        for i in 0..width {
            let arena = Arena::default();
            let x = std::array::from_fn(|j| {
                arena.insert(
                    state[j]
                        .select(0, i as isize)
                        .and_then(|v| v.to_dtype(DType::F64)),
                )
            });
            let drive = std::array::from_fn(|j| {
                if j >= M::CHANNELS {
                    return Symbol::constant(0.);
                }
                arena.insert(input.select(0, ((t * width + i) * M::CHANNELS + j) as isize))
            });
            let (s, y) = step.advance(x, drive)?;
            arena.check()?;
            spikes.push(s.tensor());
            for (values, v) in next.iter_mut().zip(y) {
                values.push(v.tensor());
            }
        }
        state = array(
            next.into_iter()
                .zip(&args[1..])
                .map(|(values, x)| Tensor::stack(&values, 0)?.to_dtype(x.dtype())),
        )?;
        match output {
            Output::Spikes => frames.push(Tensor::stack(&spikes, 0)?.to_dtype(dtype)?),
            Output::Trajectory(j) => frames.push(state[j].clone()),
            Output::Final(_) => {}
        }
    }
    let mut shape = args[1].shape();
    if let Output::Final(j) = output {
        return state[j].reshape(&shape);
    }
    shape.insert(0, steps);
    Tensor::stack(&frames, 0)?.reshape(&shape)
}
