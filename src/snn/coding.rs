//! Rate-coded DSR training and table-driven few-spike decoding.
mod few_spike;
pub use few_spike::{FewSpikeNode, FewSpikeTable, HgNode, OutlierAwareThresholdNode};

use super::{SpikingCell, storage_scalar};
use crate::{DType, Error, Result, Tensor, func::FunctionalState, is_grad_enabled, nn::Module};

fn invalid() -> Error {
    Error::InvalidArgument("invalid coding parameters, state, dtype or time dimension".into())
}

#[derive(Debug, Clone, Copy)]
pub struct DsrConfig {
    pub steps: usize,
    pub threshold: f64,
    pub alpha: f64,
    pub train_threshold: bool,
    pub threshold_grad_scale: f64,
    pub lower_bound: f64,
}
impl Default for DsrConfig {
    fn default() -> Self {
        Self {
            steps: 20,
            threshold: 6.,
            alpha: 0.5,
            train_threshold: true,
            threshold_grad_scale: 1.,
            lower_bound: 0.01,
        }
    }
}
impl DsrConfig {
    pub fn lif() -> Self {
        Self {
            threshold: 1.,
            alpha: 0.3,
            lower_bound: 0.1,
            ..Self::default()
        }
    }
}

/// Differentiation of spike representation. Each forward uses a fresh time-major
/// sequence. Use SpikingLayer for batch-first input.
#[derive(Debug)]
pub struct DsrNeuron {
    config: DsrConfig,
    leak: Option<(f64, f64)>,
    pub threshold: Tensor,
}

impl DsrNeuron {
    pub fn integrate_and_fire(c: DsrConfig, dtype: DType) -> Result<Self> {
        if c.steps == 0
            || !dtype.is_floating()
            || !c.lower_bound.is_finite()
            || c.lower_bound <= 0.
            || !c.threshold.is_finite()
            || c.threshold < c.lower_bound
            || !(c.alpha > 0. && c.alpha <= 1.)
            || !c.threshold_grad_scale.is_finite()
            || storage_scalar(c.lower_bound, dtype) <= 0.
            || !storage_scalar(c.threshold, dtype).is_finite()
        {
            return Err(invalid());
        }
        let threshold = Tensor::full(&[], c.threshold, dtype)?;
        threshold.set_requires_grad(c.train_threshold)?;
        Ok(Self {
            config: c,
            leak: None,
            threshold,
        })
    }
    pub fn lif(tau: f64, delta_t: f64, config: DsrConfig, dtype: DType) -> Result<Self> {
        if !tau.is_finite()
            || !delta_t.is_finite()
            || tau <= 0.
            || delta_t <= 0.
            || !(delta_t / tau).is_finite()
            || (-delta_t / tau).exp() == 1.
        {
            return Err(invalid());
        }
        let mut result = Self::integrate_and_fire(config, dtype)?;
        result.leak = Some((tau, delta_t));
        Ok(result)
    }
    /// Static dynamics, with optional LIF (tau, delta_t). The threshold lives in the parameter tensor.
    pub fn dynamics(&self) -> (DsrConfig, Option<(f64, f64)>) {
        (self.config, self.leak)
    }
    fn weights(&self) -> Vec<f64> {
        let steps = self.config.steps;
        (0..steps)
            .map(|t| {
                self.leak.map_or(1., |(tau, dt)| {
                    (-((steps - 1 - t) as f64) * (dt / tau)).exp()
                })
            })
            .collect()
    }
    /// Normalized temporal average, exponentially weighted for leaky dynamics.
    pub fn rate(&self, x: &Tensor) -> Result<Tensor> {
        if x.shape().first() != Some(&self.config.steps)
            || !x.dtype().is_floating()
            || x.numel() == 0
        {
            return Err(invalid());
        }
        let mut dims = vec![1; x.ndim()];
        dims[0] = self.config.steps;
        if self.leak.is_none() {
            return x.mean_dim(0, false);
        }
        let weights = Tensor::new_with_dtype(self.weights(), dims, x.dtype())?;
        x.mul(&weights)?.sum_dim(0, false)?.div(&weights.sum()?)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_sequence(x, None)
    }
}

impl SpikingCell for DsrNeuron {
    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("v_threshold".into(), self.threshold.clone())]
    }
    fn forward_sequence(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let p = match state {
            Some(s) => s.get("v_threshold")?,
            None => &self.threshold,
        };
        let c = self.config;
        let shape = x.shape();
        let dtype = x.dtype();
        if shape.first() != Some(&c.steps)
            || x.numel() == 0
            || p.ndim() != 0
            || dtype != p.dtype()
            || !dtype.is_floating()
        {
            return Err(invalid());
        }
        let round = |x| storage_scalar(x, dtype);
        let raw = p.item()?;
        let min = round(c.lower_bound);
        let threshold = raw.max(min);
        let fire = round(threshold * c.alpha);
        let (tau, dt) = self.leak.unwrap_or((1., 1.));
        let beta = if self.leak.is_some() {
            (-dt / tau).exp()
        } else {
            0.
        };
        let limit = round(round(threshold / dt) * tau);
        let amplitude = round(threshold / dt);
        if !raw.is_finite() || !amplitude.is_finite() || !limit.is_finite() || fire <= 0. {
            return Err(invalid());
        }
        let train = is_grad_enabled() && (x.requires_grad() || p.requires_grad());
        let width = x.numel() / c.steps;
        let mut v = vec![0.; width];
        let mut data = x.data();
        let mut rates = if train { vec![0.; width] } else { vec![] };
        let mut weights = if train { self.weights() } else { vec![] };
        for (t, row) in data.chunks_exact_mut(width).enumerate() {
            for (j, current) in row.iter_mut().enumerate() {
                if train {
                    rates[j] += weights[t] * *current;
                }
                let h = round(if self.leak.is_some() {
                    round(v[j] * beta) + round(*current * (1. - beta))
                } else {
                    v[j] + *current
                });
                if !h.is_finite() {
                    return Err(invalid());
                }
                let fired = h >= fire;
                v[j] = if fired { round(h - threshold) } else { h };
                *current = if fired { amplitude } else { 0. };
            }
        }
        if !train {
            return Tensor::new_with_dtype(data, shape, dtype);
        }
        let mut pass = vec![0.; width];
        let mut high = vec![0.; width];
        // Normalize after accumulation so an exact IF upper bound stays inclusive.
        let sum = weights.iter().sum::<f64>();
        for w in &mut weights {
            *w /= sum;
        }
        for (j, value) in rates.into_iter().enumerate() {
            let r = round(value / sum);
            let active = if self.leak.is_some() {
                r > 0. && r < limit
            } else {
                r >= 0. && r <= limit
            };
            if active {
                pass[j] = 1. / tau;
            }
            if r > limit && raw >= min {
                high[j] = c.steps as f64 * dt * c.threshold_grad_scale;
            }
        }
        let mut wdims = vec![1; shape.len()];
        wdims[0] = c.steps;
        let wt = Tensor::new_with_dtype(weights.clone(), wdims, dtype)?;
        let dx = Tensor::new_with_dtype(pass.clone(), &shape[1..], dtype)?;
        let dv = Tensor::new_with_dtype(high.clone(), &shape[1..], dtype)?;
        Tensor::operation_with_graph(
            data,
            shape,
            vec![x.clone(), p.clone()],
            move |grad| {
                let mut coded = vec![0.; width];
                for (row, w) in grad.chunks_exact(width).zip(&weights) {
                    for (g, x) in coded.iter_mut().zip(row) {
                        *g += x * w;
                    }
                }
                let threshold = coded.iter().zip(&high).map(|(a, b)| a * b).sum();
                for (x, m) in coded.iter_mut().zip(&pass) {
                    *x *= m;
                }
                Ok(vec![coded.repeat(c.steps), vec![threshold]])
            },
            move |grad| {
                let coded = grad.mul(&wt)?.sum_dim(0, false)?;
                Ok(vec![
                    coded.mul(&dx)?.unsqueeze(0)?.expand(&grad.shape())?,
                    coded.mul(&dv)?.sum()?,
                ])
            },
        )
    }
}
impl Module for DsrNeuron {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.threshold.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.cell_parameters()
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.forward_sequence(x, Some(s))
    }
}
