//! Direct NCHW convolution over valid horizontal spans. Padding is represented
//! by omitted products, including when a kernel weight is nonfinite.
use super::Conv2dConfig;
use crate::cpu::row_groups;
use std::ops::Range;

const MACS_PER_WORKER: usize = 262_144;

#[derive(Clone, Copy)]
pub(in crate::nn) struct Span {
    pub(in crate::nn) input: usize,
    pub(in crate::nn) output: usize,
    pub(in crate::nn) len: usize,
}

impl Span {
    pub(in crate::nn) fn for_tap(
        input: usize,
        output: usize,
        stride: usize,
        pad: usize,
        tap: u128,
    ) -> Self {
        // The ND interface permits wide intermediate padded coordinates. All
        // indices stored in the span fall inside one of the validated tensors.
        let (pad, stride, output) = (pad as u128, stride as u128, output as u128);
        let first = pad.saturating_sub(tap).div_ceil(stride).min(output);
        let end = (input as u128 + pad)
            .saturating_sub(tap)
            .div_ceil(stride)
            .min(output);
        Self {
            input: if first < end {
                (first * stride + tap - pad) as usize
            } else {
                0
            },
            output: first as usize,
            len: (end - first) as usize,
        }
    }
}

#[inline]
pub(in crate::nn) fn three_tap_row(row: &[f64], weights: [f64; 3], pad: usize, dst: &mut [f64]) {
    three_forward::<1>(row, weights, pad, dst);
}

#[inline]
fn three_forward<const S: usize>(
    row: &[impl Into<f64> + Copy],
    [a, b, c]: [f64; 3],
    pad: usize,
    dst: &mut [f64],
) {
    let w = row.len();
    let ow = dst.len();
    if pad == 1 {
        dst[0] = (dst[0] + row[0].into() * b) + row[1].into() * c;
        if (w - 1).is_multiple_of(S) {
            dst[ow - 1] = (dst[ow - 1] + row[w - 2].into() * a) + row[w - 1].into() * b;
        }
    }
    // Skip the incomplete first window. array_windows excludes right padding.
    for (v, &[l, m, r]) in dst[pad..]
        .iter_mut()
        .zip(row[pad * (S - 1)..].array_windows::<3>().step_by(S))
    {
        *v = ((*v + l.into() * a) + m.into() * b) + r.into() * c;
    }
}

pub(super) fn depthwise(
    x: &[f32],
    weights: &[f64],
    bias: Option<&[f64]>,
    c: Conv2dConfig,
    [h, w]: [usize; 2],
    [oh, ow]: [usize; 2],
    count: usize,
) -> Vec<f32> {
    let kh = c.kernel_size[0];
    let co = c.out_channels / c.groups;
    let mut output = vec![0.; count];
    row_groups(&mut output, kh * 3, oh * ow, 1, 1_048_576, |start, part| {
        let mut row = vec![0.; ow];
        for (i, dst) in part.chunks_exact_mut(oh * ow).enumerate() {
            let plane = start + i;
            let oc = plane % c.out_channels;
            let src = &x[plane / co * h * w..][..h * w];
            let taps = &weights[oc * kh * 3..][..kh * 3];
            let b = bias.map_or(0., |v| v[oc]);
            for (y, out) in dst.chunks_exact_mut(ow).enumerate() {
                row.fill(b);
                for (k, &filter) in taps.as_chunks::<3>().0.iter().enumerate() {
                    let iy = (y + k).wrapping_sub(c.padding[0]);
                    if iy < h {
                        three_forward::<1>(&src[iy * w..][..w], filter, c.padding[1], &mut row);
                    }
                }
                for (v, &sum) in out.iter_mut().zip(&row) {
                    *v = sum as f32;
                }
            }
        }
    });
    output
}

#[inline]
pub(in crate::nn) fn three_tap_weight_row(
    row: &[f64],
    grad: &[f64],
    pad: usize,
    weights: &mut [f64],
) {
    three_weight::<1>(row, grad, pad, weights)
}

#[inline]
fn three_weight<const S: usize>(row: &[f64], grad: &[f64], pad: usize, weights: &mut [f64]) {
    let w = row.len();
    let ow = grad.len();
    let [mut a, mut b, mut c] = weights[..].try_into().unwrap();
    if pad == 1 {
        b += grad[0] * row[0];
        c += grad[0] * row[1];
    }
    for (&v, &[l, m, r]) in grad[pad..]
        .iter()
        .zip(row[pad * (S - 1)..].array_windows::<3>().step_by(S))
    {
        a += v * l;
        b += v * m;
        c += v * r;
    }
    if pad == 1 && (w - 1).is_multiple_of(S) {
        a += grad[ow - 1] * row[w - 2];
        b += grad[ow - 1] * row[w - 1];
    }
    weights.copy_from_slice(&[a, b, c]);
}

fn stride_two_input(g: &[f64], [a, b, c]: [f64; 3], pad: usize, dx: &mut [f64]) {
    if pad == 0 {
        dx[0] += g[0] * a;
    }
    dx[1 - pad] += g[0] * b;
    // Consecutive windows share just one sample. Add its two contributions in output order.
    for (pair, &[left, right]) in dx[2 - pad..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(g.array_windows::<2>())
    {
        pair[0] = (pair[0] + left * c) + right * a;
        pair[1] += right * b;
    }
    if let Some(last) = dx.get_mut(2 * g.len() - pad) {
        *last += g[g.len() - 1] * c;
    }
}

fn patch_forward<const K: usize>(x: &[f64], w: &[f64], dst: &mut [f64]) {
    let weights: &[f64; K] = w.try_into().unwrap();
    for (patch, sum) in x.as_chunks::<K>().0.iter().zip(dst) {
        let mut value = *sum;
        for j in 0..K {
            value += patch[j] * weights[j];
        }
        *sum = value;
    }
}

fn patch_weight<const K: usize>(x: &[f64], g: &[f64], dw: &mut [f64]) {
    let mut sums: [f64; K] = dw[..].try_into().unwrap();
    for (patch, &v) in x.as_chunks::<K>().0.iter().zip(g) {
        for j in 0..K {
            sums[j] += v * patch[j];
        }
    }
    dw.copy_from_slice(&sums);
}

fn patch_input<const K: usize>(g: &[f64], w: &[f64], dx: &mut [f64]) {
    let weights: &[f64; K] = w.try_into().unwrap();
    for (patch, &v) in dx.as_chunks_mut::<K>().0.iter_mut().zip(g) {
        for j in 0..K {
            patch[j] += v * weights[j];
        }
    }
}

#[derive(Clone, Copy)]
enum RowKernel {
    Three,
    StrideTwo,
    Patch2,
    Patch4,
}

// Select the horizontal width and stride once per worker, outside the hot loops.
macro_rules! dispatch {
    ($kernel:expr, $this:ident.$method:ident($($arg:expr),+)) => {
        match $kernel {
            RowKernel::Three => $this.$method::<3, 1>($($arg),+),
            RowKernel::StrideTwo => $this.$method::<3, 2>($($arg),+),
            RowKernel::Patch2 => $this.$method::<2, 2>($($arg),+),
            RowKernel::Patch4 => $this.$method::<4, 4>($($arg),+),
        }
    }
}

pub(super) struct ConvRows {
    c: Conv2dConfig,
    input: [usize; 3],
    output: [usize; 2],
    vertical: Vec<Span>,
    horizontal: Vec<Span>,
}

impl ConvRows {
    pub(super) fn new(c: Conv2dConfig, input: [usize; 3], output: [usize; 2]) -> Self {
        let spans = |axis: usize| {
            (0..c.kernel_size[axis])
                .map(|k| {
                    Span::for_tap(
                        input[axis + 1],
                        output[axis],
                        c.stride[axis],
                        c.padding[axis],
                        k as u128 * c.dilation[axis] as u128,
                    )
                })
                .collect()
        };
        Self {
            c,
            input,
            output,
            vertical: spans(0),
            horizontal: spans(1),
        }
    }

    // Each callback covers a run of outputs for one channel and kernel tap.
    // Reverse tap order makes the numeric input gradient accumulate in the
    // same output-coordinate order as the scalar adjoint.
    fn visit<const REVERSE: bool>(
        &self,
        planes: impl Iterator<Item = (usize, usize)>,
        channels: Range<usize>,
        mut row: impl FnMut(usize, usize, usize, usize),
    ) {
        let [batch, height, width] = self.input;
        let [oh, ow] = self.output;
        if batch == 0 || height == 0 || width == 0 {
            return;
        }
        let c = self.c;
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        let [kh, kw] = c.kernel_size;
        let whole_plane = c.kernel_size == [1, 1] && c.padding == [0, 0] && c.stride == [1, 1];
        for (n, oc) in planes {
            let input_group = (n * c.in_channels + (oc / co) * ci) * height * width;
            let output_plane = (n * c.out_channels + oc) * oh * ow;
            for ic in channels.clone() {
                let input_plane = input_group + ic * height * width;
                let kernel_start = (oc * ci + ic) * kh * kw;
                if whole_plane {
                    row(input_plane, output_plane, kernel_start, height * width);
                    continue;
                }
                for y in 0..kh {
                    let ky = if REVERSE { kh - 1 - y } else { y };
                    let ys = self.vertical[ky];
                    for x in 0..kw {
                        let kx = if REVERSE { kw - 1 - x } else { x };
                        let xs = self.horizontal[kx];
                        if xs.len == 0 {
                            continue;
                        }
                        for i in 0..ys.len {
                            let src = input_plane + (ys.input + i * c.stride[0]) * width + xs.input;
                            let dst = output_plane + (ys.output + i) * ow + xs.output;
                            row(src, dst, kernel_start + ky * kw + kx, xs.len);
                        }
                    }
                }
            }
        }
    }

    fn row_kernel(&self) -> Option<RowKernel> {
        let c = self.c;
        match (c.kernel_size[1], c.stride[1], c.dilation[1], c.padding[1]) {
            (3, 1, 1, 0..=1) if self.input[2] >= 3 => Some(RowKernel::Three),
            (3, 2, 1, 0..=1) if self.input[2] >= 3 => Some(RowKernel::StrideTwo),
            (2, 2, 1, 0) => Some(RowKernel::Patch2),
            (4, 4, 1, 0) => Some(RowKernel::Patch4),
            _ => None,
        }
    }

    // Visit batch and output rows in order for each weight's reduction.
    fn visit_rows<const K: usize>(
        &self,
        planes: impl Iterator<Item = (usize, usize)>,
        mut f: impl FnMut(usize, usize, usize),
    ) {
        let [_, h, w] = self.input;
        let [oh, ow] = self.output;
        let c = self.c;
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        let kh = c.kernel_size[0];
        for (n, oc) in planes {
            let inp = (n * c.in_channels + oc / co * ci) * h * w;
            let out = (n * c.out_channels + oc) * oh * ow;
            for ic in 0..ci {
                for (ky, span) in self.vertical.iter().enumerate() {
                    let k = ((oc * ci + ic) * kh + ky) * K;
                    let src = inp + (ic * h + span.input) * w;
                    let dst = out + span.output * ow;
                    for r in 0..span.len {
                        f(src + r * c.stride[0] * w, dst + r * ow, k);
                    }
                }
            }
        }
    }

    fn rows_forward<const K: usize, const S: usize>(
        &self,
        x: &[f64],
        weights: &[f64],
        out: &mut [f64],
        first: usize,
        planes: impl Iterator<Item = (usize, usize)>,
    ) {
        let w = self.input[2];
        let ow = self.output[1];
        let pad = self.c.padding[1];
        self.visit_rows::<K>(planes, |i, o, k| {
            let row = &x[i..i + w];
            let o = o - first;
            let dst = &mut out[o..o + ow];
            let weights = &weights[k..k + K];
            if K == 3 {
                three_forward::<S>(row, weights.try_into().unwrap(), pad, dst);
            } else {
                patch_forward::<K>(row, weights, dst);
            }
        });
    }

    fn rows_weight<const K: usize, const S: usize>(
        &self,
        x: &[f64],
        g: &[f64],
        dw: &mut [f64],
        first: usize,
        planes: impl Iterator<Item = (usize, usize)>,
    ) {
        let w = self.input[2];
        let ow = self.output[1];
        let pad = self.c.padding[1];
        self.visit_rows::<K>(planes, |i, o, k| {
            let k = k - first;
            let row = &x[i..i + w];
            let grad = &g[o..o + ow];
            let dw = &mut dw[k..k + K];
            if K == 3 {
                three_weight::<S>(row, grad, pad, dw);
            } else {
                patch_weight::<K>(row, grad, dw);
            }
        });
    }

    fn visit_input_rows<const K: usize>(
        &self,
        channel: usize,
        mut row: impl FnMut(usize, usize, usize),
    ) {
        let c = self.c;
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        let [_, _, width] = self.input;
        let [oh, ow] = self.output;
        let batch = channel / c.in_channels;
        let first = channel % c.in_channels / ci * co;
        for oc in first..first + co {
            for (ky, span) in self.vertical.iter().enumerate().rev() {
                let k = ((oc * ci + channel % ci) * c.kernel_size[0] + ky) * K;
                for r in 0..span.len {
                    let src = ((batch * c.out_channels + oc) * oh + span.output + r) * ow;
                    let dst = (span.input + r * c.stride[0]) * width;
                    row(src, dst, k);
                }
            }
        }
    }

    fn rows_input<const K: usize, const S: usize>(
        &self,
        channel: usize,
        w: &[f64],
        g: &[f64],
        dx: &mut [f64],
    ) {
        let width = self.input[2];
        let ow = self.output[1];
        let pad = self.c.padding[1];
        self.visit_input_rows::<K>(channel, |src, dst, k| {
            let weights = &w[k..k + K];
            let grad = &g[src..src + ow];
            let row = &mut dx[dst..dst + width];
            if K != 3 {
                patch_input::<K>(grad, weights, row);
            } else if S == 2 {
                stride_two_input(grad, weights.try_into().unwrap(), pad, row);
            } else {
                let [a, b, d] = weights.try_into().unwrap();
                let trim = 1 - pad;
                if trim == 1 {
                    row[0] += grad[0] * a;
                    row[width - 1] += grad[ow - 1] * d;
                }
                three_tap_row(grad, [d, b, a], 1, &mut row[trim..width - trim]);
            }
        });
    }

    pub(super) fn forward(&self, x: &[f64], weights: &[f64], out: &mut [f64]) {
        if out.is_empty() || x.is_empty() {
            return;
        }
        let plane = self.output[0] * self.output[1];
        let c = self.c;
        let ci = c.in_channels / c.groups;
        let fan_in = ci * c.kernel_size[0] * c.kernel_size[1];
        row_groups(out, fan_in, plane, 1, MACS_PER_WORKER, |start, out| {
            let planes = (start..start + out.len() / plane)
                .map(|i| (i / c.out_channels, i % c.out_channels));
            let offset = start * plane;
            if let Some(kernel) = self.row_kernel() {
                dispatch!(kernel, self.rows_forward(x, weights, out, offset, planes));
                return;
            }
            let stride = c.stride[1];
            self.visit::<false>(planes, 0..ci, |i, o, k, len| {
                let o = o - offset;
                let w = weights[k];
                let values = &mut out[o..o + len];
                if stride == 1 {
                    for (v, &a) in values.iter_mut().zip(&x[i..i + len]) {
                        *v += a * w;
                    }
                } else {
                    for (v, &a) in values.iter_mut().zip(x[i..].iter().step_by(stride)) {
                        *v += a * w;
                    }
                }
            });
        });
    }

    pub(super) fn backward(
        &self,
        x: &[f64],
        w: &[f64],
        g: &[f64],
        dx: Option<&mut [f64]>,
        dw: Option<&mut [f64]>,
    ) {
        if x.is_empty() || g.is_empty() {
            return;
        }
        let c = self.c;
        let [batch, h, width] = self.input;
        let [oh, ow] = self.output;
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        let [kh, kw] = c.kernel_size;
        let stride = c.stride[1];
        if let Some(dx) = dx {
            let plane = h * width;
            let work = co
                .saturating_mul(kh)
                .saturating_mul(kw)
                .saturating_mul(oh)
                .saturating_mul(ow)
                .div_ceil(plane);
            row_groups(dx, work, plane, 1, MACS_PER_WORKER, |start, part| {
                for (index, dst) in part.chunks_exact_mut(plane).enumerate() {
                    let channel = start + index;
                    if let Some(kernel) = self.row_kernel()
                        && ow >= 2
                    {
                        dispatch!(kernel, self.rows_input(channel, w, g, dst));
                        continue;
                    }
                    let n = channel / c.in_channels;
                    let ic = channel % ci;
                    let first_oc = channel % c.in_channels / ci * co;
                    let planes = (first_oc..first_oc + co).map(|oc| (n, oc));
                    self.visit::<true>(planes, ic..ic + 1, |i, o, k, len| {
                        let i = i - channel * plane;
                        let upstream = &g[o..o + len];
                        let weight = w[k];
                        if stride == 1 {
                            for (v, &d) in dst[i..i + len].iter_mut().zip(upstream) {
                                *v += d * weight;
                            }
                        } else {
                            for (v, &d) in dst[i..].iter_mut().step_by(stride).zip(upstream) {
                                *v += d * weight;
                            }
                        }
                    });
                }
            });
        }
        if let Some(dw) = dw {
            let fan_in = ci * kh * kw;
            row_groups(
                dw,
                batch.saturating_mul(oh).saturating_mul(ow),
                fan_in,
                1,
                MACS_PER_WORKER,
                |start, dw| {
                    let end = start + dw.len() / fan_in;
                    let planes = (0..batch).flat_map(|n| (start..end).map(move |oc| (n, oc)));
                    let offset = start * fan_in;
                    if let Some(kernel) = self.row_kernel() {
                        dispatch!(kernel, self.rows_weight(x, g, dw, offset, planes));
                        return;
                    }
                    self.visit::<true>(planes, 0..ci, |i, o, k, len| {
                        let upstream = &g[o..o + len];
                        let mut sum = dw[k - offset];
                        if stride == 1 {
                            for (&a, &d) in x[i..i + len].iter().zip(upstream) {
                                sum += d * a;
                            }
                        } else {
                            for (&a, &d) in x[i..].iter().step_by(stride).zip(upstream) {
                                sum += d * a;
                            }
                        }
                        dw[k - offset] = sum;
                    });
                },
            );
        }
    }
}
