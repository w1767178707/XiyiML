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
pub(in crate::nn) fn three_tap_row(row: &[f64], [a, b, c]: [f64; 3], pad: usize, dst: &mut [f64]) {
    let w = row.len();
    let ow = dst.len();
    if pad == 1 {
        dst[0] = (dst[0] + row[0] * b) + row[1] * c;
        dst[w - 1] = (dst[w - 1] + row[w - 2] * a) + row[w - 1] * b;
    }
    for (((v, &l), &m), &r) in dst[pad..ow - pad]
        .iter_mut()
        .zip(row)
        .zip(&row[1..])
        .zip(&row[2..])
    {
        *v = ((*v + l * a) + m * b) + r * c;
    }
}

#[inline]
pub(in crate::nn) fn three_tap_weight_row(
    row: &[f64],
    grad: &[f64],
    pad: usize,
    weights: &mut [f64],
) {
    let w = row.len();
    let ow = grad.len();
    let [mut a, mut b, mut c] = weights[..].try_into().unwrap();
    if pad == 1 {
        b += grad[0] * row[0];
        c += grad[0] * row[1];
    }
    for (((&v, &l), &m), &r) in grad[pad..ow - pad]
        .iter()
        .zip(row)
        .zip(&row[1..])
        .zip(&row[2..])
    {
        a += v * l;
        b += v * m;
        c += v * r;
    }
    if pad == 1 {
        a += grad[w - 1] * row[w - 2];
        b += grad[w - 1] * row[w - 1];
    }
    weights.copy_from_slice(&[a, b, c]);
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
        for (n, oc) in planes {
            let input_group = (n * c.in_channels + (oc / co) * ci) * height * width;
            let output_plane = (n * c.out_channels + oc) * oh * ow;
            for ic in channels.clone() {
                let input_plane = input_group + ic * height * width;
                let kernel_start = (oc * ci + ic) * kh * kw;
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

    fn unit_width_three(&self) -> bool {
        self.c.kernel_size[1] == 3
            && self.c.stride[1] == 1
            && self.c.dilation[1] == 1
            && self.c.padding[1] <= 1
            && self.input[2] >= 3
    }

    // A horizontal three-tap filter with unit stride and dilation has a single
    // contiguous interior. Only its first and last columns may need padding.
    // Visit batch and output rows in order for each weight's reduction.
    fn visit_three_rows(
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
                    let k = ((oc * ci + ic) * kh + ky) * 3;
                    let src = inp + (ic * h + span.input) * w;
                    let dst = out + span.output * ow;
                    for r in 0..span.len {
                        f(src + r * c.stride[0] * w, dst + r * ow, k);
                    }
                }
            }
        }
    }

    fn three_forward(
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
        self.visit_three_rows(planes, |i, o, k| {
            let row = &x[i..i + w];
            let o = o - first;
            let dst = &mut out[o..o + ow];
            three_tap_row(row, weights[k..k + 3].try_into().unwrap(), pad, dst);
        });
    }

    fn three_weight(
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
        self.visit_three_rows(planes, |i, o, k| {
            let k = k - first;
            let row = &x[i..i + w];
            let grad = &g[o..o + ow];
            three_tap_weight_row(row, grad, pad, &mut dw[k..k + 3]);
        });
    }

    fn three_input_plane(&self, channel: usize, w: &[f64], g: &[f64], dx: &mut [f64]) {
        let c = self.c;
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        let [_, _, width] = self.input;
        let [oh, ow] = self.output;
        let batch = channel / c.in_channels;
        let first = channel % c.in_channels / ci * co;
        for oc in first..first + co {
            for (ky, span) in self.vertical.iter().enumerate().rev() {
                let k = ((oc * ci + channel % ci) * c.kernel_size[0] + ky) * 3;
                let [a, b, d] = w[k..k + 3].try_into().unwrap();
                for r in 0..span.len {
                    let src = ((batch * c.out_channels + oc) * oh + span.output + r) * ow;
                    let dst = (span.input + r * c.stride[0]) * width;
                    let grad = &g[src..src + ow];
                    let row = &mut dx[dst..dst + width];
                    row[0] = (row[0] + grad[0] * b) + grad[1] * a;
                    row[width - 1] = (row[width - 1] + grad[width - 2] * d) + grad[width - 1] * b;
                    for (((v, &left), &center), &right) in row[1..width - 1]
                        .iter_mut()
                        .zip(grad)
                        .zip(&grad[1..])
                        .zip(&grad[2..])
                    {
                        *v = ((*v + left * d) + center * b) + right * a;
                    }
                }
            }
        }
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
            if self.unit_width_three() && c.kernel_size[0] >= 2 {
                self.three_forward(x, weights, out, offset, planes);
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
                    if self.unit_width_three() && c.padding[1] == 1 {
                        self.three_input_plane(channel, w, g, dst);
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
                    if self.unit_width_three() {
                        self.three_weight(x, g, dw, offset, planes);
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
