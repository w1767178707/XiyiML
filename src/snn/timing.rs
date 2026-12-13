//! Continuous-time neurons. Sparse times are differentiable, offsets and feature indices are discrete.
use crate::{
    DType, Error, Result, Tensor,
    func::FunctionalState,
    nn::{self, Module},
    random::Rng,
};
use std::rc::Rc;
mod cubic;
mod layers;
mod solver;
mod tempotron;
pub use cubic::{CubicConfig, cubic_conv2d, cubic_srm};
pub use layers::{CubicConv2d, CubicSrm, GaussianTuning, Srm, Tempotron};
pub use solver::{Response, first_spike_time};
pub use tempotron::{TempotronConfig, TempotronOutput, tempotron};

fn invalid(msg: &str) -> Error {
    Error::InvalidArgument(msg.into())
}
fn valid(x: f64) -> bool {
    x.is_finite() && x > 0.
}
fn checked(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| invalid("event tensor size overflow"))
}
fn finite(dtype: DType, values: &[f64]) -> Result<()> {
    if values
        .iter()
        .any(|&x| !super::storage_scalar(x, dtype).is_finite())
    {
        return Err(invalid("nonfinite or unrepresentable timing result"));
    }
    Ok(())
}
fn train(t: &Tensor, w: &Tensor) -> bool {
    crate::is_grad_enabled() && (t.requires_grad() || w.requires_grad())
}

#[derive(Debug, Clone)]
pub struct SpikeBatch {
    times: Tensor,
    indices: Vec<usize>,
    offsets: Vec<usize>,
}
impl SpikeBatch {
    pub fn new(times: Tensor, indices: Vec<usize>, offsets: Vec<usize>) -> Result<Self> {
        if !matches!(times.dtype(), DType::F32 | DType::F64)
            || times.shape() != [indices.len()]
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&indices.len())
            || !offsets.is_sorted()
            || times.data().iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "expected finite floating times, matching indices and monotone offsets from zero to the event count",
            ));
        }
        Ok(Self {
            times,
            indices,
            offsets,
        })
    }
    pub fn from_tensors(times: &Tensor, indices: &Tensor, offsets: &Tensor) -> Result<Self> {
        let parse = |x: &Tensor| -> Result<Vec<usize>> {
            if x.ndim() != 1 || x.dtype() != DType::I64 {
                return Err(invalid("timing indices must be Int64 vectors"));
            }
            x.data_i64()?
                .into_iter()
                .map(|v| usize::try_from(v).map_err(|_| invalid("negative timing index")))
                .collect()
        };
        Self::new(times.clone(), parse(indices)?, parse(offsets)?)
    }
    pub fn times(&self) -> &Tensor {
        &self.times
    }
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }
    pub fn batches(&self) -> usize {
        self.offsets.len() - 1
    }
    /// One spike time per feature. Positive infinity denotes silence.
    pub fn from_dense(x: &Tensor) -> Result<Self> {
        let shape = x.shape();
        if shape.len() != 2 || shape[1] == 0 || !matches!(x.dtype(), DType::F32 | DType::F64) {
            return Err(invalid("expected floating times [batch,features]"));
        }
        let mut indices = Vec::new();
        let mut map = Vec::new();
        let mut offsets = vec![0];
        for (b, row) in x.data().chunks_exact(shape[1]).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                if v == f64::INFINITY {
                    continue;
                }
                if !v.is_finite() {
                    return Err(invalid("invalid time"));
                }
                indices.push(i);
                map.push(b * shape[1] + i);
            }
            offsets.push(indices.len());
        }
        Ok(Self {
            times: x.reshape(&[x.numel()])?.index_select(0, &map)?,
            indices,
            offsets,
        })
    }
    /// Scatter earliest times, resolving equal arrival times by input order.
    pub fn first_times(&self, features: usize) -> Result<Tensor> {
        let count = checked(&[self.batches(), features])?;
        if features == 0 || self.indices.iter().any(|&i| i >= features) {
            return Err(invalid("feature outside the target shape"));
        }
        let mut winners = vec![usize::MAX; count];
        let mut output = vec![f64::INFINITY; count];
        let values = self.times.data();
        finite(self.times.dtype(), &values)?;
        for (b, w) in self.offsets.windows(2).enumerate() {
            for i in w[0]..w[1] {
                let slot = b * features + self.indices[i];
                if values[i] < output[slot] {
                    output[slot] = values[i];
                    winners[slot] = i;
                }
            }
        }
        Tensor::operation(
            output,
            vec![self.batches(), features],
            vec![self.times.clone()],
            move |g| {
                let mut dt = vec![0.; values.len()];
                for (&i, &v) in winners.iter().zip(g) {
                    if i != usize::MAX {
                        dt[i] = v;
                    }
                }
                Ok(vec![dt])
            },
        )
    }
    fn prepare(&self, weight: &Tensor, duration: f64) -> Result<Prepared> {
        let shape = weight.shape();
        if shape.len() != 2
            || shape.contains(&0)
            || weight.dtype() != self.times.dtype()
            || !matches!(weight.dtype(), DType::F32 | DType::F64)
            || self.indices.iter().any(|&i| i >= shape[1])
            || !valid(duration)
        {
            return Err(invalid(
                "invalid timing weight, duration, dtype or input feature",
            ));
        }
        let t = self.times.data();
        let w = weight.data();
        finite(weight.dtype(), &w)?;
        finite(weight.dtype(), &t)?;
        let mut order = Vec::with_capacity(t.len());
        let mut ranges = Vec::with_capacity(self.batches());
        for b in self.offsets.windows(2) {
            let start = order.len();
            order.extend((b[0]..b[1]).filter(|&i| t[i] >= 0. && t[i] <= duration));
            let range = start..order.len();
            order[range.clone()].sort_by(|&a, &b| t[a].partial_cmp(&t[b]).unwrap());
            ranges.push(range);
        }
        Ok(Prepared {
            t,
            w,
            cols: self.indices.clone(),
            order,
            ranges,
            inputs: shape[1],
            outputs: shape[0],
            dtype: weight.dtype(),
        })
    }
}

struct Prepared {
    t: Vec<f64>,
    w: Vec<f64>,
    cols: Vec<usize>,
    order: Vec<usize>,
    ranges: Vec<std::ops::Range<usize>>,
    inputs: usize,
    outputs: usize,
    dtype: DType,
}
impl Prepared {
    fn weight(&self, out: usize, index: usize) -> usize {
        out * self.inputs + self.cols[index]
    }
    fn grad(&self, dt: Vec<f64>, dw: Vec<f64>) -> Result<Vec<Vec<f64>>> {
        finite(self.dtype, &dt)?;
        finite(self.dtype, &dw)?;
        Ok(vec![dt, dw])
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SrmConfig {
    pub duration: f64,
    pub threshold: f64,
    pub max_spikes: usize,
}
impl SrmConfig {
    pub fn new(duration: f64) -> Self {
        Self {
            duration,
            threshold: 1.,
            max_spikes: 64,
        }
    }
    fn validate(self) -> Result<()> {
        if !valid(self.duration)
            || !valid(self.threshold)
            || self.max_spikes == 0
            || !valid(self.threshold * self.max_spikes as f64)
        {
            return Err(invalid("invalid SRM time, threshold or capacity"));
        }
        Ok(())
    }
}

/// Exact piecewise-linear integration. Each upward crossing of a new multiple of threshold emits an event.
pub fn srm(x: &SpikeBatch, weight: &Tensor, c: SrmConfig) -> Result<SpikeBatch> {
    c.validate()?;
    let p = x.prepare(weight, c.duration)?;
    let record = train(x.times(), weight);
    let mut values = Vec::new();
    let mut indices = Vec::new();
    let mut offsets = vec![0];
    let mut tape = Vec::new();
    for (batch, r) in p.ranges.iter().enumerate() {
        let events = &p.order[r.clone()];
        for out in 0..p.outputs {
            let mut current = 0.;
            let mut voltage = 0.;
            let mut emitted = 0;
            for (j, &i) in events.iter().enumerate() {
                let left = p.t[i];
                let right = events.get(j + 1).map_or(c.duration, |&n| p.t[n]);
                current += p.w[p.weight(out, i)];
                let next = voltage + current * (right - left);
                if !current.is_finite() || !next.is_finite() {
                    return Err(invalid("SRM state overflow"));
                }
                let count = (next / c.threshold).floor();
                if count > c.max_spikes as f64
                    || count >= (isize::MAX as usize / size_of::<f64>()) as f64
                {
                    return Err(invalid("SRM exceeded max_spikes"));
                }
                let additional = (count as usize).saturating_sub(emitted);
                if additional > 0 {
                    let capacity = |_| invalid("SRM spike storage exceeds available memory");
                    values.try_reserve(additional).map_err(capacity)?;
                    indices.try_reserve(additional).map_err(capacity)?;
                    if record {
                        tape.try_reserve(additional).map_err(capacity)?;
                    }
                }
                while emitted < count as usize {
                    emitted += 1;
                    let time = left + (emitted as f64 * c.threshold - voltage) / current;
                    if current <= 0.
                        || time <= left
                        || time > right + 8. * f64::EPSILON * c.duration
                        || !time.is_finite()
                    {
                        return Err(invalid("SRM root is not representable"));
                    }
                    if record {
                        tape.push((batch, out, j, time, current));
                    }
                    values.push(time);
                    indices.push(out);
                }
                voltage = next;
            }
        }
        offsets.push(indices.len());
    }
    finite(p.dtype, &values)?;
    let n = values.len();
    let times = Tensor::operation(
        values,
        vec![n],
        vec![x.times.clone(), weight.clone()],
        move |g| {
            let mut dt = vec![0.; p.t.len()];
            let mut dw = vec![0.; p.w.len()];
            let mut end = tape.len();
            while end > 0 {
                let (b, out, last, _, _) = tape[end - 1];
                let events = &p.order[p.ranges[b].clone()];
                let (mut gain, mut weighted) = (0., 0.);
                for j in (0..=last).rev() {
                    while end > 0
                        && (tape[end - 1].0, tape[end - 1].1, tape[end - 1].2) == (b, out, j)
                    {
                        end -= 1;
                        let scale = g[end] / tape[end].4;
                        gain += scale;
                        weighted += scale * tape[end].3;
                    }
                    let i = events[j];
                    let k = p.weight(out, i);
                    dt[i] += gain * p.w[k];
                    dw[k] += gain * p.t[i] - weighted;
                }
            }
            p.grad(dt, dw)
        },
    )?;
    Ok(SpikeBatch {
        times,
        indices,
        offsets,
    })
}
