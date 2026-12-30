//! Carry causal temporal layers across graph calls. Window states are oldest
//! first, zero-padded on the left, independent of the graph's time layout.
use super::*;
use crate::spikes::Capture;

pub(crate) struct Pass {
    pub value: GpuTensor,
    pub state: GpuTensor,
    pub weights: Vec<GpuTensor>,
}

impl GpuTemporal {
    pub(super) fn time_major(&self) -> Self {
        let mut op = self.clone();
        op.mode = StepMode::TimeMajor;
        op.config[17] = 0;
        op
    }

    pub(crate) fn window(&self) -> Result<Option<usize>> {
        Ok(match self.op {
            Op::Delay(k) => Some(k),
            Op::Project(PsnPattern::Sliding(k), _) => Some(k - 1),
            Op::Filter(_) | Op::Norm(..) => None,
            _ => {
                return Err(invalid(
                    "only causal sliding PSN supports chunked streaming",
                ));
            }
        })
    }

    /// Forward and VJP use identical boundary validation and layout conversions.
    pub(crate) fn stream(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        dy: Option<&GpuTensor>,
        terminal: Option<&GpuTensor>,
        capture: Capture,
    ) -> Result<Pass> {
        let trace = capture == Capture::Trace;
        let x = input.spike_layout(self.mode, true)?;
        let op = self.time_major();
        let mut cfg = op.layout(&x)?.cfg;
        let steps = x.shape()[0];
        let frame = &x.shape()[1..];
        let window = self.window()?;
        let mut state = frame.to_vec();
        if let Some(k) = window {
            state.insert(0, k);
        } else if matches!(self.op, Op::Norm(..)) {
            state[1] = 1;
        }
        let mut history = state.clone();
        if trace {
            history.insert(0, steps);
        }
        for (v, shape) in [(initial, state.as_slice()), (terminal, history.as_slice())] {
            if let Some(v) = v {
                self.gpu.check(v)?;
                if v.tokens.is_some() || v.shape() != shape {
                    return Err(invalid("wrong temporal state or state gradient shape"));
                }
            }
        }
        let rate = self.config[17] != 0;
        let seed = dy
            .map(|g| {
                self.gpu.check(g)?;
                if g.tokens.is_some() || g.shape() != if rate { frame } else { input.shape() } {
                    return Err(invalid("wrong temporal readout gradient"));
                }
                if rate {
                    g.unsqueeze(0)?
                        .broadcast_to(x.shape())?
                        .scale(1. / steps as f32)
                } else {
                    g.spike_layout(self.mode, true)
                }
            })
            .transpose()?;

        let mut pass = if let Some(k) = window {
            let prev = match initial {
                Some(v) => v.clone(),
                None => self.gpu.allocate(&state)?,
            };
            let full = prev.concat(&x, 0)?;
            if let Some(seed) = seed {
                let zero = self.gpu.allocate(&state)?;
                let (mut dx, weights) = if matches!(self.op, Op::Delay(_)) {
                    (seed.concat(&zero, 0)?, Vec::new())
                } else {
                    let g = op.vjp(&full, &zero.concat(&seed, 0)?)?;
                    (g.grad_input, g.grad_parameters)
                };
                if let Some(boundary) = terminal {
                    dx = self.rolling(&dx, Some(boundary), k, steps, trace, dx.shape())?;
                }
                Pass {
                    value: dx.narrow(0, k, steps)?,
                    state: dx.narrow(0, 0, k)?,
                    weights,
                }
            } else {
                let value = if matches!(self.op, Op::Delay(_)) {
                    full.narrow(0, 0, steps)?
                } else {
                    op.forward(&full)?.narrow(0, k, steps)?
                };
                let state = if trace {
                    self.rolling(&full, None, k, steps, false, &history)?
                } else {
                    full.narrow(0, steps, k)?
                };
                Pass {
                    value,
                    state,
                    weights: Vec::new(),
                }
            }
        } else {
            // Boundary and optional weight partials share one writable binding.
            // In reverse the first seed frame is consumed before d(initial) replaces it.
            let words = history
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or_else(|| invalid("temporal state overflow"))?;
            let partial = if seed.is_some() && !self.params.is_empty() {
                cfg[5] as usize
            } else {
                0
            };
            let scratch = self.gpu.allocate(&[words
                .checked_add(partial)
                .ok_or_else(|| invalid("temporal workspace overflow"))?])?;
            cfg[18] = 1
                | (u32::from(initial.is_some()) << 1)
                | (u32::from(terminal.is_some()) << 2)
                | (u32::from(trace) << 3);
            cfg[19] = words as u32;
            let value = self.gpu.allocate(x.shape())?;
            let mut weights = Vec::new();
            if let Some(seed) = seed {
                if let Some(end) = terminal {
                    self.gpu.record(|e| {
                        e.copy_buffer_to_buffer(
                            &end.buffer,
                            0,
                            &scratch.buffer,
                            0,
                            end.buffer.size(),
                        );
                        Ok(())
                    })?;
                }
                let y = if matches!(self.op, Op::Filter(_)) {
                    let out = self.gpu.allocate(x.shape())?;
                    let mut forward = cfg;
                    forward[18] &= 2;
                    self.dispatch(&forward, [&x, &x, &x], &out, &self.gpu.0.dummy, initial)?;
                    out
                } else {
                    x.clone()
                };
                cfg[1] = 1;
                self.dispatch(&cfg, [&x, &seed, &y], &value, &scratch.buffer, initial)?;
                if let Some(w) = self.params.first() {
                    weights.push(weight_grad(&scratch.narrow(0, words, partial)?, w)?);
                }
                let state = scratch.narrow(0, 0, cfg[2] as usize)?.reshape(&state)?;
                Pass {
                    value,
                    state,
                    weights,
                }
            } else {
                self.dispatch(&cfg, [&x, &x, &x], &value, &scratch.buffer, initial)?;
                Pass {
                    value,
                    state: scratch.reshape(&history)?,
                    weights,
                }
            }
        };
        pass.value = if rate && dy.is_none() {
            pass.value.mean_dim(0, false)?
        } else {
            pass.value.spike_layout(self.mode, false)?
        };
        Ok(pass)
    }

    fn rolling(
        &self,
        x: &GpuTensor,
        seed: Option<&GpuTensor>,
        k: usize,
        steps: usize,
        trace: bool,
        shape: &[usize],
    ) -> Result<GpuTensor> {
        let out = self.gpu.allocate(shape)?;
        let mut cfg = [0; 20];
        cfg[0] = 6;
        cfg[1] = u32::from(seed.is_some());
        cfg[2] = out.numel() as u32;
        cfg[3] = steps as u32;
        cfg[5] = (x.numel() / (steps + k)) as u32;
        cfg[6] = k as u32;
        cfg[18] = trace as u32;
        self.run(&cfg, x, seed.unwrap_or(x), x, &out, &self.gpu.0.dummy)?;
        Ok(out)
    }
}
