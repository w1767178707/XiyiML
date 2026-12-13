use super::{History, Srm, SrmState};
use crate::{Result, Tensor, func};
use std::{cell::RefCell, rc::Rc};

pub(super) struct Trace {
    cell: Srm,
    prior: History,
    input: Tensor,
    events: Vec<(usize, f64)>,
}

impl Trace {
    pub(super) fn new(cell: &Srm, input: &Tensor, prior: &History, kernels: [&Tensor; 3]) -> Self {
        Self {
            cell: Srm {
                kernels: kernels.map(Clone::clone),
                resting: cell.resting,
                threshold: cell.threshold,
                refractory: cell.refractory,
                detach_reset: cell.detach_reset,
                surrogate: cell.surrogate,
                state: RefCell::new(None),
            },
            prior: prior.clone(),
            input: input.clone(),
            events: Vec::with_capacity(input.numel()),
        }
    }

    pub(super) fn record(&mut self, row: usize, over: f64, allowed: bool) {
        let slope = if allowed {
            self.cell.surrogate.slope(over)
        } else {
            0.
        };
        self.events.push((row, slope));
    }

    pub(super) fn finish(
        self,
        h: History,
        out: Vec<f64>,
        v: Vec<f64>,
        kernels: [Vec<f64>; 3],
    ) -> Result<(Tensor, SrmState)> {
        let w = h.width;
        let n = out.len();
        let with_prefix = |old: &Tensor, current: &[f64]| {
            let mut values = Vec::with_capacity(old.numel() + n);
            for frame in old.data().chunks_exact(w).rev() {
                values.extend_from_slice(frame);
            }
            values.extend_from_slice(current);
            values
        };
        let trace = Rc::new(Sequence {
            xs: with_prefix(&h.inputs, &self.input.data()),
            ys: with_prefix(&h.spikes, &out),
            kernels,
            trace: self,
        });
        let input = &trace.trace.input;
        let spikes = trace.attach(out, input.shape(), false)?;
        let voltage = trace.attach(v, input.shape()[1..].to_vec(), true)?;
        let history = |old: &Tensor, current: &Tensor| -> Result<Tensor> {
            let len = old.shape()[0];
            if len == 0 {
                return Ok(old.clone());
            }
            let steps = current.shape()[0];
            let take = len.min(steps);
            let recent = current.narrow(0, steps - take, take)?.flip(&[0])?;
            if take == len {
                Ok(recent)
            } else {
                Tensor::concat(&[recent, old.narrow(0, 0, len - take)?], 0)
            }
        };
        let inputs = history(&h.inputs, input)?;
        let feedback = history(&h.spikes, &spikes)?;
        let feedback = if trace.trace.cell.detach_reset {
            feedback.detach()
        } else {
            feedback
        };
        Ok((spikes, h.finish(input, inputs, feedback, voltage)?))
    }
}

struct Sequence {
    trace: Trace,
    kernels: [Vec<f64>; 3],
    xs: Vec<f64>,
    ys: Vec<f64>,
}

impl Sequence {
    fn attach(
        self: &Rc<Self>,
        values: Vec<f64>,
        shape: Vec<usize>,
        voltage: bool,
    ) -> Result<Tensor> {
        let t = &self.trace;
        let mut args = vec![
            t.input.clone(),
            t.prior.inputs.clone(),
            t.prior.spikes.clone(),
        ];
        args.extend(t.cell.kernels.iter().cloned());
        let numeric = self.clone();
        let graph = self.clone();
        Tensor::operation_with_graph(
            values,
            shape,
            args.clone(),
            move |g| Ok(numeric.backward(g, voltage)),
            move |g| {
                let t = &graph.trace;
                let (_, vjp) = func::vjp(
                    |a| {
                        let mut h = t.prior.clone();
                        h.inputs = a[1].clone();
                        h.spikes = a[2].clone();
                        let (s, state) = t.cell.graph(&a[0], h, [&a[3], &a[4], &a[5]])?;
                        Ok(vec![if voltage { state.voltage } else { s }])
                    },
                    &args,
                )?;
                vjp.apply(std::slice::from_ref(g), true)
            },
        )
    }

    fn backward(&self, g: &[f64], voltage: bool) -> Vec<Vec<f64>> {
        let t = &self.trace;
        let h = &t.prior;
        let w = h.width;
        let n = t.events.len();
        let x0 = self.xs.len() - n;
        let y0 = self.ys.len() - n;
        let [eps, eta, theta] = &self.kernels;
        let mut dx = vec![0.; self.xs.len()];
        let mut dy = vec![0.; self.ys.len()];
        let [mut de, mut da, mut dt] = self.kernels.each_ref().map(|v| vec![0.; v.len()]);
        if !voltage {
            dy[y0..].copy_from_slice(g);
        }
        for (i, &(row, slope)) in t.events.iter().enumerate().rev() {
            let event = dy[y0 + i] * slope;
            let dv = if voltage && i >= n - w {
                event + g[i + w - n]
            } else {
                event
            };
            for k in 0..h.taps {
                let j = x0 + i - k * w;
                de[row + k] += dv * self.xs[j];
                dx[j] += dv * eps[row + k];
            }
            for k in 0..h.lags {
                let j = y0 + i - (k + 1) * w;
                let mut feedback = 0.;
                if k < eta.len() {
                    da[k] += dv * self.ys[j];
                    feedback += dv * eta[k];
                }
                if k < theta.len() {
                    dt[k] -= event * self.ys[j];
                    feedback -= event * theta[k];
                }
                if !t.cell.detach_reset {
                    dy[j] += feedback;
                }
            }
        }
        // The forward arrays are chronological. Public histories are newest first.
        let history = |prefix: &[f64]| prefix.chunks_exact(w).rev().flatten().copied().collect();
        let current = dx.split_off(x0);
        vec![current, history(&dx), history(&dy[..y0]), de, da, dt]
    }
}
