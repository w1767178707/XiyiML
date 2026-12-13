use super::*;

#[derive(Debug, Clone, Copy)]
pub struct CubicConfig {
    pub duration: f64,
    pub support: f64,
    pub threshold: f64,
}
impl CubicConfig {
    pub fn new(duration: f64) -> Self {
        Self {
            duration,
            support: 2.,
            threshold: 1.,
        }
    }
    pub(super) fn validate(self) -> Result<()> {
        self.validate_for(DType::F64)
    }
    fn validate_for(self, dtype: DType) -> Result<()> {
        if ![
            self.duration,
            self.support,
            self.threshold,
            self.duration / self.support,
            self.support / self.duration,
        ]
        .into_iter()
        .all(|v| valid(v) && valid(super::super::storage_scalar(v, dtype)))
        {
            return Err(invalid(
                "cubic parameters must be positive and representable in the input dtype",
            ));
        }
        Ok(())
    }
}
const SCALE: f64 = 27. / 4.;
#[derive(Clone, Copy)]
struct Marker {
    time: f64,
    index: usize,
    arrive: bool,
}

fn markers(p: &Prepared, events: &[usize], c: CubicConfig) -> Result<Vec<Marker>> {
    let mut points = Vec::with_capacity(events.len() * 2);
    let mut expiring = 0;
    for &i in events {
        let t = p.t[i];
        if super::super::storage_scalar(t + c.support, p.dtype) <= t {
            return Err(invalid("cubic support shorter than timestamp resolution"));
        }
        while expiring < events.len() && p.t[events[expiring]] + c.support <= t {
            let index = events[expiring];
            points.push(Marker {
                time: p.t[index] + c.support,
                index,
                arrive: false,
            });
            expiring += 1;
        }
        points.push(Marker {
            time: t,
            index: i,
            arrive: true,
        });
    }
    for &i in &events[expiring..] {
        let time = p.t[i] + c.support;
        if time >= c.duration {
            break;
        }
        points.push(Marker {
            time,
            index: i,
            arrive: false,
        });
    }
    Ok(points)
}

// Between support boundaries the total voltage is a cubic polynomial.
// Split at both stationary points before searching for the earliest rising root.
fn first(coeff: [f64; 4], width: f64, eps: f64) -> Result<Option<f64>> {
    let [a, b, c, d] = coeff;
    let f = |x: f64| {
        (
            (((d * x + c) * x + b) * x + a) - 1.,
            (3. * d * x + 2. * c) * x + b,
        )
    };
    let mut cuts = [width; 3];
    let disc = c * c - 3. * d * b;
    let mut add = |j: usize, x: f64| {
        if x > 0. && x < width {
            cuts[j] = x;
        }
    };
    if d == 0. {
        if c != 0. {
            add(0, -b / (2. * c));
        }
    } else if disc >= 0. {
        let q = -c - disc.sqrt().copysign(c);
        add(0, q / (3. * d));
        if q != 0. {
            add(1, b / q);
        }
    }
    cuts.sort_by(f64::total_cmp);
    let mut lo = 0.;
    for hi in cuts {
        if hi <= lo {
            continue;
        }
        let (l, ls) = f(lo);
        let (r, rs) = f(hi);
        let margin = if hi < width || rs.abs() <= 32. * f64::EPSILON {
            64. * eps * (1. + l.abs() + r.abs())
        } else {
            0.
        };
        if l == 0. && ls > 0. && r > 0. {
            return Ok(Some(lo));
        }
        if l < 0. && (r > margin || r == 0. && margin == 0. && rs > 0.) {
            return Ok(Some(if r == 0. {
                hi
            } else {
                solver::rising(lo, hi, f)?
            }));
        }
        lo = hi;
    }
    Ok(None)
}

fn crossing(p: &Prepared, points: &[Marker], out: usize, c: CubicConfig) -> Result<Option<f64>> {
    let eps = if p.dtype == DType::F64 {
        f64::EPSILON
    } else {
        f64::from(f32::EPSILON)
    };
    let mut j = 0;
    let mut active = 0;
    let mut coeff = [0.; 4];
    while j < points.len() {
        let origin = points[j].time;
        let mut arrival = 0.;
        let mut expiry = 0.;
        while j < points.len() && points[j].time == origin {
            let m = points[j];
            let delta = SCALE * p.w[p.weight(out, m.index)] / c.threshold;
            if m.arrive {
                active += 1;
                arrival += delta;
            } else {
                active -= 1;
                expiry += delta;
            }
            j += 1;
        }
        if active == 0 {
            coeff = [0.; 4];
            continue;
        }
        coeff[1] += arrival;
        coeff[2] -= 2. * arrival + expiry;
        coeff[3] += arrival - expiry;
        let end = points.get(j).map_or(c.duration, |m| m.time);
        let x = (end - origin) / c.support;
        if let Some(z) = first(coeff, x, eps)? {
            return Ok(Some(origin + z * c.support));
        }
        let [a, b, k, d] = coeff;
        coeff = [
            ((d * x + k) * x + b) * x + a,
            (3. * d * x + 2. * k) * x + b,
            3. * d * x + k,
            d,
        ];
        finite(DType::F64, &coeff)?;
    }
    Ok(None)
}

fn kernel(t: f64, support: f64) -> (f64, f64) {
    let z = t / support;
    (
        SCALE * z * (1. - z).powi(2),
        SCALE * (1. - z) * (1. - 3. * z) / support,
    )
}

pub fn cubic_srm(x: &SpikeBatch, weight: &Tensor, c: CubicConfig) -> Result<SpikeBatch> {
    c.validate_for(weight.dtype())?;
    let p = x.prepare(weight, c.duration)?;
    let mut values = Vec::new();
    let mut indices = Vec::new();
    let mut offsets = vec![0];
    let mut tape = Vec::new();
    let record = train(&x.times, weight);
    for (batch, r) in p.ranges.iter().enumerate() {
        let points = markers(&p, &p.order[r.clone()], c)?;
        if !points.is_empty() {
            for out in 0..p.outputs {
                if let Some(t) = crossing(&p, &points, out, c)? {
                    values.push(t);
                    indices.push(out);
                    if record {
                        tape.push((batch, out, t));
                    }
                }
            }
        }
        offsets.push(values.len());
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
            for (&(batch, out, t), &seed) in tape.iter().zip(g) {
                if seed == 0. {
                    continue;
                }
                let events = &p.order[p.ranges[batch].clone()];
                let start = events.partition_point(|&i| t - p.t[i] >= c.support);
                let end = events.partition_point(|&i| p.t[i] < t);
                let mut slope = 0.;
                for &i in &events[start..end] {
                    slope += p.w[p.weight(out, i)] * kernel(t - p.t[i], c.support).1;
                }
                if !valid(slope) {
                    return Err(invalid("non-transverse cubic crossing"));
                }
                let gain = seed / slope;
                for &i in &events[start..end] {
                    let col = p.weight(out, i);
                    let (v, d) = kernel(t - p.t[i], c.support);
                    dt[i] += gain * p.w[col] * d;
                    dw[col] -= gain * v;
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

/// Sparse convolution with flattened CHW event indices and spatially shared weights.
pub fn cubic_conv2d(
    x: &SpikeBatch,
    weight: &Tensor,
    input: [usize; 2],
    stride: usize,
    padding: usize,
    c: CubicConfig,
) -> Result<SpikeBatch> {
    c.validate_for(weight.dtype())?;
    let [co, ci, k, kw] = *weight
        .shape()
        .as_array::<4>()
        .ok_or_else(|| invalid("expected OIHW weights"))?;
    let [h, w] = input;
    let features = checked(&[ci, h, w])?;
    if [co, ci, k, h, w, stride].contains(&0)
        || k != kw
        || x.indices.iter().any(|&i| i >= features)
        || x.times.dtype() != weight.dtype()
    {
        return Err(invalid(
            "invalid cubic convolution dimensions, stride, dtype or events",
        ));
    }
    let output_size = |d: usize| {
        d.checked_add(padding)
            .and_then(|n| n.checked_add(padding))
            .and_then(|n| n.checked_sub(k))
            .map(|n| n / stride + 1)
            .ok_or_else(|| invalid("invalid convolution output size"))
    };
    let (oh, ow) = (output_size(h)?, output_size(w)?);
    let locations = checked(&[oh, ow])?;
    checked(&[co, locations])?;
    let mut patches = std::collections::BTreeMap::<(usize, usize), Vec<(usize, usize)>>::new();
    let times = x.times.data();
    finite(weight.dtype(), &times)?;
    for (b, window) in x.offsets.windows(2).enumerate() {
        for (j, &time) in times[window[0]..window[1]].iter().enumerate() {
            if !(0. ..=c.duration).contains(&time) {
                continue;
            }
            let event = window[0] + j;
            let id = x.indices[event];
            let ch = id / (h * w);
            let y = id / w % h + padding;
            let x = id % w + padding;
            for ky in (y % stride..k.min(y + 1)).step_by(stride) {
                let r = (y - ky) / stride;
                if r >= oh {
                    continue;
                }
                for kx in (x % stride..k.min(x + 1)).step_by(stride) {
                    let col = (x - kx) / stride;
                    if col < ow {
                        patches
                            .entry((b, r * ow + col))
                            .or_default()
                            .push((event, (ch * k + ky) * k + kx));
                    }
                }
            }
        }
    }
    let mut offsets = vec![0];
    let mut map = Vec::new();
    let mut indices = Vec::new();
    for patch in patches.values() {
        for &(i, col) in patch {
            map.push(i);
            indices.push(col);
        }
        offsets.push(indices.len());
    }
    let local = SpikeBatch {
        times: x.times.index_select(0, &map)?,
        indices,
        offsets,
    };
    let result = cubic_srm(&local, &weight.reshape(&[co, ci * k * k])?, c)?;
    let mut ordered = Vec::new();
    let mut offsets = vec![0; x.batches() + 1];
    for (&(b, loc), o) in patches.keys().zip(result.offsets.windows(2)) {
        offsets[b + 1] += o[1] - o[0];
        for (j, &channel) in result.indices[o[0]..o[1]].iter().enumerate() {
            ordered.push((b, channel * locations + loc, o[0] + j));
        }
    }
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
    ordered.sort_unstable();
    let (indices, order): (Vec<_>, Vec<_>) = ordered.into_iter().map(|(_, i, j)| (i, j)).unzip();
    Ok(SpikeBatch {
        times: result.times.index_select(0, &order)?,
        indices,
        offsets,
    })
}
