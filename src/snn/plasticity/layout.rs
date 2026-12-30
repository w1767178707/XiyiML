use super::{invalid, shape};
use crate::{Result, Tensor, nn, no_grad};

#[derive(Debug)]
pub(super) struct Layout {
    groups: usize,
    stride: Vec<usize>,
    dilation: Vec<usize>,
    padding: Vec<[usize; 2]>,
    mode: nn::ConvPaddingMode,
}

impl Layout {
    pub fn linear() -> Self {
        Self {
            groups: 1,
            stride: vec![],
            dilation: vec![],
            padding: vec![],
            mode: nn::ConvPaddingMode::Zeros,
        }
    }
    pub fn from_nd(c: &nn::ConvNdConfig) -> Self {
        Self {
            groups: c.groups,
            stride: c.stride.clone(),
            dilation: c.dilation.clone(),
            padding: c.padding.iter().map(|&p| [p, p]).collect(),
            mode: nn::ConvPaddingMode::Zeros,
        }
    }
    pub fn conv<const D: usize>(w: &Tensor, c: nn::ConfiguredConvOptions<D>) -> Result<Self> {
        if !(1..=3).contains(&D) || w.ndim() != D + 2 || w.shape().contains(&0) {
            return Err(shape(
                "STDP convolution needs 1–3 spatial axes and a matching kernel",
            ));
        }
        let pads = match c.padding {
            nn::ConvPadding::Valid => vec![[0, 0]; D],
            nn::ConvPadding::Symmetric(p) => p.map(|x| [x, x]).to_vec(),
            nn::ConvPadding::Explicit(p) => p.to_vec(),
            nn::ConvPadding::Same => {
                if c.stride != [1; D] {
                    return Err(invalid("same padding requires unit stride"));
                }
                w.shape()[2..]
                    .iter()
                    .zip(c.dilation)
                    .map(|(&k, d)| {
                        let total = d
                            .checked_mul(k - 1)
                            .ok_or_else(|| shape("STDP kernel overflows"))?;
                        Ok([total / 2, total - total / 2])
                    })
                    .collect::<Result<_>>()?
            }
        };
        Ok(Self {
            groups: c.groups,
            stride: c.stride.to_vec(),
            dilation: c.dilation.to_vec(),
            padding: pads,
            mode: c.padding_mode,
        })
    }
    pub fn validate(&self, w: &Tensor) -> Result<()> {
        let dims = w.shape();
        if !w.dtype().is_floating()
            || dims.len() != self.stride.len() + 2
            || dims.contains(&0)
            || self.groups == 0
            || !dims[0].is_multiple_of(self.groups)
            || dims[1].checked_mul(self.groups).is_none()
            || self.stride.contains(&0)
            || self.dilation.contains(&0)
        {
            return Err(invalid(
                "STDP needs floating [out, in/groups, ...kernel] weights and positive groups, stride and dilation",
            ));
        }
        Ok(())
    }

    pub(super) fn matching_axes(&self, w: &[usize], a: &[usize], b: &[usize]) -> bool {
        a.len() == w.len() + 1
            && b.len() == a.len()
            && a[..2] == b[..2]
            && a[2] == w[1] * self.groups
            && b[2] == w[0]
    }

    pub fn prepare(&self, w: &[usize], pre: &Tensor, post: &Tensor) -> Result<(Tensor, Plan)> {
        let mut a = pre.shape();
        let b = post.shape();
        if !pre.dtype().is_floating()
            || !post.dtype().is_floating()
            || a.contains(&0)
            || b.contains(&0)
            || !self.matching_axes(w, &a, &b)
        {
            return Err(shape(
                "expected matching nonempty floating [T,B,C,...] presynaptic and postsynaptic trains",
            ));
        }
        if self.stride.is_empty() {
            return Ok((pre.clone(), Plan::Linear));
        }
        let mut padding = Vec::new();
        for axis in (0..self.stride.len()).rev() {
            let pad = self.padding[axis];
            let extent = a[3 + axis]
                .checked_add(pad[0])
                .and_then(|x| x.checked_add(pad[1]))
                .ok_or_else(|| shape("STDP padding overflows"))?;
            let last = self.dilation[axis]
                .checked_mul(w[axis + 2] - 1)
                .ok_or_else(|| shape("STDP kernel overflows"))?;
            if extent <= last || (extent - last - 1) / self.stride[axis] + 1 != b[axis + 3] {
                return Err(shape(
                    "postsynaptic spatial size disagrees with the convolution",
                ));
            }
            a[axis + 3] = extent;
            for p in pad {
                padding.push(
                    isize::try_from(p).map_err(|_| shape("STDP padding exceeds signed index"))?,
                );
            }
        }
        a.iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or_else(|| shape("STDP padded shape overflows"))?;
        let pre = if padding.iter().any(|&p| p != 0) {
            let mode = match self.mode {
                nn::ConvPaddingMode::Zeros => nn::PaddingMode::Constant(0.),
                nn::ConvPaddingMode::Reflect => nn::PaddingMode::Reflect,
                nn::ConvPaddingMode::Replicate => nn::PaddingMode::Replicate,
                nn::ConvPaddingMode::Circular => nn::PaddingMode::Circular,
            };
            no_grad(|| nn::pad(pre, &padding, mode))?
        } else {
            pre.clone()
        };
        // Store only K tap offsets and P window starts, shared by all channels and frames.
        let offsets = |dims: &[usize], steps: &[usize]| -> Vec<usize> {
            (0..dims.iter().product())
                .map(|mut i| {
                    let mut index = 0;
                    let mut factor = 1;
                    for axis in (0..dims.len()).rev() {
                        index += (i % dims[axis]) * steps[axis] * factor;
                        i /= dims[axis];
                        factor *= a[3 + axis];
                    }
                    index
                })
                .collect()
        };
        Ok((
            pre,
            Plan::Conv {
                out_per_group: w[0] / self.groups,
                in_per_group: w[1],
                in_size: a[3..].iter().product(),
                windows: offsets(&b[3..], &self.stride),
                taps: offsets(&w[2..], &self.dilation),
                triples: w.last() == Some(&3) && self.dilation.last() == Some(&1),
            },
        ))
    }
}

pub(super) enum Plan {
    Linear,
    Conv {
        out_per_group: usize,
        in_per_group: usize,
        in_size: usize,
        windows: Vec<usize>,
        taps: Vec<usize>,
        triples: bool,
    },
}

impl Plan {
    pub fn evaluate<const ADD: bool>(
        &self,
        out: &mut [f64],
        factors: &[[f64; 2]],
        (x, p): (&[f64], &[f64]),
        (y, q): (&[f64], &[f64]),
    ) {
        match self {
            Self::Linear => {
                for (j, (row, coeff)) in out
                    .chunks_exact_mut(x.len())
                    .zip(factors.chunks_exact(x.len()))
                    .enumerate()
                {
                    let (spike, trace) = (y[j], q[j]);
                    if spike == 0. && trace == 0. {
                        if !ADD {
                            row.fill(0.);
                        }
                        continue;
                    }
                    for ((value, &[depress, potentiate]), (&s, &t)) in
                        row.iter_mut().zip(coeff).zip(x.iter().zip(p))
                    {
                        let delta = potentiate * (t * spike) - depress * (trace * s);
                        *value = if ADD { *value + delta } else { delta };
                    }
                }
            }
            Self::Conv {
                out_per_group,
                in_per_group,
                in_size,
                windows,
                taps,
                triples,
            } => {
                if *triples {
                    // Three adjacent taps share each pair of postsynaptic values.
                    let rows = taps.len() / 3;
                    for (index, (totals, coeff)) in out
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(factors.as_chunks::<3>().0)
                        .enumerate()
                    {
                        let c = index / rows;
                        let o = c / in_per_group;
                        let i = (o / out_per_group) * in_per_group + c % in_per_group;
                        let offset = i * in_size + taps[3 * (index % rows)];
                        let post = o * windows.len();
                        let pulses = &y[post..post + windows.len()];
                        let histories = &q[post..post + windows.len()];
                        let mut ltp = [0.; 3];
                        let mut ltd = [0.; 3];
                        for ((&start, &pulse), &history) in
                            windows.iter().zip(pulses).zip(histories)
                        {
                            let a = offset + start;
                            let spikes = &x[a..a + 3];
                            let traces = &p[a..a + 3];
                            for k in 0..3 {
                                ltp[k] += traces[k] * pulse;
                                ltd[k] += spikes[k] * history;
                            }
                        }
                        for k in 0..3 {
                            let delta = coeff[k][1] * ltp[k] - coeff[k][0] * ltd[k];
                            totals[k] = if ADD { totals[k] + delta } else { delta };
                        }
                    }
                    return;
                }
                for (index, (total, &[depress, potentiate])) in
                    out.iter_mut().zip(factors).enumerate()
                {
                    let c = index / taps.len();
                    let o = c / in_per_group;
                    let i = (o / out_per_group) * in_per_group + c % in_per_group;
                    let offset = i * in_size + taps[index % taps.len()];
                    let post = o * windows.len();
                    let mut ltp = 0.;
                    let mut ltd = 0.;
                    for (j, &start) in windows.iter().enumerate() {
                        ltp += p[offset + start] * y[post + j];
                        ltd += x[offset + start] * q[post + j];
                    }
                    let delta = potentiate * ltp - depress * ltd;
                    *total = if ADD { *total + delta } else { delta };
                }
            }
        }
    }
}
