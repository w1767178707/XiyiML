use super::super::{Neuron, Reset, Surrogate, functional::multi_level_spike_count, storage_scalar};
use super::{invalid, validate};
use crate::{DType, Result, Tensor, nn::Module};
use std::cell::Cell;

/// Normalized residual and net integer count. Half inputs retain F32 states.
#[derive(Debug, Clone)]
pub struct StbifState {
    pub q: Tensor,
    pub acc_q: Tensor,
}

/// Inference-only signed ternary bounded IF. Each spike has amplitude ±threshold.
#[derive(Debug)]
pub struct Stbif {
    threshold: f64,
    lower: i64,
    upper: i64,
    state: Option<StbifState>,
}
impl Stbif {
    pub(super) fn amplitude(&self, dtype: DType) -> f64 {
        storage_scalar(self.threshold, dtype)
    }

    pub fn new(threshold: f64, level: usize, symmetric: bool) -> Result<Self> {
        if !(2..=1 << 25).contains(&level) {
            return Err(invalid("invalid SpikeZIP quantizer level"));
        }
        let lo = if symmetric {
            -(level.div_ceil(2) as i64)
        } else {
            0
        };
        Self::with_bounds(threshold, lo, lo + level as i64 - 1)
    }
    pub fn with_bounds(threshold: f64, lower: i64, upper: i64) -> Result<Self> {
        if !threshold.is_finite()
            || threshold <= 0.
            || lower > 0
            || upper < 0
            || lower >= upper
            || lower < -(1 << 24)
            || upper > 1 << 24
        {
            return Err(invalid("invalid SpikeZIP bounds or threshold"));
        }
        Ok(Self {
            threshold,
            lower,
            upper,
            state: None,
        })
    }
    pub fn state(&self) -> Option<StbifState> {
        self.state.as_ref().map(|s| StbifState {
            q: s.q.copy(),
            acc_q: s.acc_q.copy(),
        })
    }
    pub fn reset(&mut self) {
        self.state = None;
    }
    pub fn accumulated(&self) -> Result<Tensor> {
        let s = self
            .state
            .as_ref()
            .ok_or_else(|| invalid("no accumulated spikes before forward"))?;
        let y = s
            .acc_q
            .scale(storage_scalar(self.threshold, s.acc_q.dtype()))?;
        validate(&y)?;
        Ok(y)
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        prior: Option<&StbifState>,
    ) -> Result<(Tensor, StbifState)> {
        let shape = x.shape();
        if shape.len() < 2 || shape.contains(&0) || !x.dtype().is_floating() || x.requires_grad() {
            return Err(invalid(
                "STBIF requires a detached [T,N,...] floating sequence",
            ));
        }
        let frame = &shape[1..];
        let n = x.numel() / shape[0];
        let dtype = if x.dtype() == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let cast = |a| storage_scalar(a, dtype);
        let scale = cast(self.threshold);
        let amplitude = storage_scalar(scale, x.dtype());
        if !amplitude.is_finite() || amplitude <= 0. {
            return Err(invalid("STBIF scale outside dtype range"));
        }
        let (mut q, mut count) = match prior {
            Some(s) => {
                for t in [&s.q, &s.acc_q] {
                    if t.shape() != frame || t.dtype() != dtype || t.requires_grad() {
                        return Err(invalid("invalid STBIF state"));
                    }
                }
                (s.q.data(), s.acc_q.data())
            }
            None => (vec![0.5; n], vec![0.; n]),
        };
        for a in &mut count {
            *a = a.round_ties_even();
            if !(self.lower as f64..=self.upper as f64).contains(a) {
                return Err(invalid("STBIF count outside bounds"));
            }
        }
        let mut y = x.data();
        for row in y.chunks_exact_mut(n) {
            for ((x, v), a) in row.iter_mut().zip(&mut q).zip(&mut count) {
                let h = cast(*v + cast(*x / scale));
                let emit = if h >= 1. && *a < self.upper as f64 {
                    1.
                } else if h < 0. && *a > self.lower as f64 {
                    -1.
                } else {
                    0.
                };
                *v = cast(h - emit);
                *a += emit;
                *x = emit * amplitude;
            }
        }
        if q.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite STBIF residual"));
        }
        Ok((
            Tensor::new_with_dtype(y, shape.clone(), x.dtype())?,
            StbifState {
                q: Tensor::new_with_dtype(q, frame, dtype)?,
                acc_q: Tensor::new_with_dtype(count, frame, dtype)?,
            },
        ))
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        prior: Option<&StbifState>,
    ) -> Result<(Tensor, StbifState)> {
        let (y, s) = self.multi_step_with_state(&x.unsqueeze(0)?, prior)?;
        Ok((y.squeeze(Some(0))?, s))
    }
    pub fn single_step(&mut self, x: &Tensor) -> Result<Tensor> {
        let (y, s) = self.single_step_with_state(x, self.state.as_ref())?;
        self.state = Some(s);
        Ok(y)
    }
    pub fn multi_step(&mut self, x: &Tensor) -> Result<Tensor> {
        let (y, s) = self.multi_step_with_state(x, self.state.as_ref())?;
        self.state = Some(s);
        Ok(y)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct QcfsStatistics {
    pub positive_spike_rate: f64,
    pub negative_spike_rate: f64,
    pub positive_spike_count: usize,
    pub negative_spike_count: usize,
    pub spike_value_count: usize,
    pub boundary_correction_fraction: f64,
    pub local_relative_l2: f64,
    pub membrane_abs_max: f64,
}

#[derive(Debug)]
pub struct SignedQcfsSequenceEncoder {
    pub(super) scale: Tensor,
    steps: usize,
    axis: isize,
    statistics: Cell<Option<QcfsStatistics>>,
    collect: bool,
}
struct Channel {
    spikes: Tensor,
    counts: Vec<f64>,
    mismatch: Vec<bool>,
    membrane: Tensor,
}
impl SignedQcfsSequenceEncoder {
    pub fn new(scale: &Tensor, time_steps: usize, channel_dim: isize) -> Result<Self> {
        validate(scale)?;
        if scale.ndim() != 1 || scale.data().iter().any(|&s| s <= 0.) || time_steps == 0 {
            return Err(invalid(
                "QCFS needs a positive scale vector and time step count",
            ));
        }
        Ok(Self {
            scale: scale.detach().copy(),
            steps: time_steps,
            axis: channel_dim,
            statistics: Cell::default(),
            collect: true,
        })
    }
    pub fn collect_statistics(mut self, enabled: bool) -> Self {
        self.collect = enabled;
        self.statistics.set(None);
        self
    }
    pub fn statistics(&self) -> Option<QcfsStatistics> {
        self.statistics.get()
    }
    fn prepare(&self, x: &Tensor) -> Result<(usize, Tensor, Tensor)> {
        validate(x)?;
        let n = x.ndim() as isize;
        if !(-n..n).contains(&self.axis) {
            return Err(invalid("invalid QCFS channel axis"));
        }
        let axis = self.axis.rem_euclid(n) as usize;
        let vector = self.scale.to_dtype(x.dtype())?;
        if vector.numel() != x.shape()[axis]
            || vector.data().iter().any(|&v| v <= 0. || !v.is_finite())
        {
            return Err(invalid(
                "scale must match the QCFS channel axis and input dtype",
            ));
        }
        let mut dims = vec![1; x.ndim()];
        dims[axis] = vector.numel();
        Ok((axis, vector.clone(), vector.reshape(&dims)?))
    }
    /// Quantized temporal sum with the inclusive spike-count gradient window.
    pub fn reconstruct(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, scale) = self.prepare(x)?;
        let count = |x: &Tensor| multi_level_spike_count(&x.relu()?.div(&scale)?, self.steps, None);
        let y = count(x)?.sub(&count(&x.neg()?)?)?.mul(&scale)?;
        validate(&y)?;
        Ok(y)
    }
    fn channel(&self, x: &Tensor, vector: &Tensor, scale: &Tensor) -> Result<Channel> {
        let node = Neuron::activation_aware_if(
            vector.clone(),
            vector.scale(0.5)?,
            self.axis,
            Reset::Soft,
            Surrogate::DeterministicPass,
            false,
        )?;
        let counts = multi_level_spike_count(&x.div(scale)?, self.steps, None)?.data();
        let mut dims = x.shape();
        dims.insert(0, self.steps);
        if x.numel()
            .checked_mul(self.steps)
            .is_none_or(|n| n > isize::MAX as usize / 8)
        {
            return Err(invalid("QCFS output size overflow"));
        }
        let drive = x
            .scale(1. / self.steps as f64)?
            .unsqueeze(0)?
            .expand(&dims)?;
        let (mut spikes, [mut membrane]) = node.multi_step_with_state(&drive, None)?;
        let mismatch = spikes
            .sum_dim(0, false)?
            .data()
            .iter()
            .zip(&counts)
            .map(|(a, b)| a != b)
            .collect::<Vec<_>>();
        if mismatch.iter().any(|&m| m) {
            // Replay threshold-sized currents only for ties and accumulated roundoff.
            let pulses = (0..self.steps)
                .flat_map(|t| counts.iter().map(move |&c| f64::from((t as f64) < c)))
                .collect();
            let replay = Tensor::new_with_dtype(pulses, dims, x.dtype())?.mul(scale)?;
            let (corrected, [v]) = node.multi_step_with_state(&replay, None)?;
            let mask = Tensor::from_bool(mismatch.clone(), x.shape())?;
            spikes = Tensor::where_cond(&mask, &corrected, &spikes)?;
            membrane = Tensor::where_cond(&mask, &v, &membrane)?;
            if spikes.sum_dim(0, false)?.data() != counts {
                return Err(invalid("QCFS replay failed"));
            }
        }
        Ok(Channel {
            spikes,
            counts,
            mismatch,
            membrane,
        })
    }
    /// Convert one static frame into a signed [T,...] sequence.
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        self.encode_with_mask(x, None)
    }
    pub fn encode_with_mask(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (axis, vector, scale) = self.prepare(x)?;
        let shape = x.shape();
        let inner = shape[axis + 1..].iter().product::<usize>();
        let selected = if let Some(m) = mask {
            let mut expected = shape.clone();
            expected.remove(axis);
            if m.dtype() != DType::Bool || m.shape() != expected {
                return Err(invalid("invalid QCFS statistics mask"));
            }
            let v = m.data_bool()?;
            if !v.iter().any(|&v| v) {
                return Err(invalid("empty QCFS statistics mask"));
            }
            Some(v)
        } else {
            None
        };
        let pos = self.channel(&x.relu()?, &vector, &scale)?;
        let neg = self.channel(&x.neg()?.relu()?, &vector, &scale)?;
        let y = pos.spikes.sub(&neg.spikes)?.mul(&scale)?;
        if self.collect {
            let mut s = QcfsStatistics::default();
            let mut norm = 0f64;
            let mut error = 0f64;
            let mut changed = 0;
            let mut size = 0;
            let recon = y.sum_dim(0, false)?.data();
            for (i, a) in x.data().into_iter().enumerate() {
                let index = (i / inner / shape[axis]) * inner + i % inner;
                if selected.as_ref().is_some_and(|m| !m[index]) {
                    continue;
                }
                size += 1;
                norm = norm.hypot(a);
                error = error.hypot(a - recon[i]);
                changed += usize::from(pos.mismatch[i]) + usize::from(neg.mismatch[i]);
                s.positive_spike_count += pos.counts[i] as usize;
                s.negative_spike_count += neg.counts[i] as usize;
            }
            s.spike_value_count = size * self.steps;
            s.positive_spike_rate = s.positive_spike_count as f64 / s.spike_value_count as f64;
            s.negative_spike_rate = s.negative_spike_count as f64 / s.spike_value_count as f64;
            s.local_relative_l2 = error / norm.max(1e-12);
            if !s.local_relative_l2.is_finite() {
                return Err(invalid("QCFS reconstruction error overflow"));
            }
            s.boundary_correction_fraction = changed as f64 / (2. * size as f64);
            s.membrane_abs_max = pos
                .membrane
                .data()
                .into_iter()
                .chain(neg.membrane.data())
                .map(f64::abs)
                .fold(0., f64::max);
            self.statistics.set(Some(s));
        }
        Ok(y)
    }
}
impl Module for SignedQcfsSequenceEncoder {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() < 2 || x.numel() == 0 || !x.dtype().is_floating() {
            return Err(invalid("QCFS expects nonempty [T,...]"));
        }
        self.encode(&x.sum_dim(0, false)?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("scale".into(), self.scale.clone())]
    }
}
