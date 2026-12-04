//! Direct NCHW convolution over valid horizontal spans. Padding is represented
//! by omitted products, including when a kernel weight is nonfinite.
use super::Conv2dConfig;

#[derive(Clone, Copy)]
struct Span {
    input: usize,
    output: usize,
    len: usize,
}

impl Span {
    fn for_tap(input: usize, output: usize, stride: usize, pad: usize, tap: u128) -> Self {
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
    fn visit<const REVERSE: bool>(&self, mut row: impl FnMut(usize, usize, usize, usize)) {
        let [batch, height, width] = self.input;
        let [oh, ow] = self.output;
        if batch == 0 || height == 0 || width == 0 {
            return;
        }
        let c = self.c;
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        let [kh, kw] = c.kernel_size;
        for n in 0..batch {
            for oc in 0..c.out_channels {
                let input_group = (n * c.in_channels + (oc / co) * ci) * height * width;
                let output_plane = (n * c.out_channels + oc) * oh * ow;
                for ic in 0..ci {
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
                                let src =
                                    input_plane + (ys.input + i * c.stride[0]) * width + xs.input;
                                let dst = output_plane + (ys.output + i) * ow + xs.output;
                                row(src, dst, kernel_start + ky * kw + kx, xs.len);
                            }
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
    fn visit_three_rows(&self, mut f: impl FnMut(usize, usize, usize)) {
        let [batch, h, w] = self.input;
        let [oh, ow] = self.output;
        let c = self.c;
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        let kh = c.kernel_size[0];
        for n in 0..batch {
            for oc in 0..c.out_channels {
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
    }

    fn three_forward(&self, x: &[f64], weights: &[f64], out: &mut [f64]) {
        let w = self.input[2];
        let ow = self.output[1];
        let pad = self.c.padding[1];
        self.visit_three_rows(|i, o, k| {
            let row = &x[i..i + w];
            let dst = &mut out[o..o + ow];
            let [a, b, c] = weights[k..k + 3].try_into().unwrap();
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
        });
    }

    fn three_weight(&self, x: &[f64], g: &[f64], dw: &mut [f64]) {
        let w = self.input[2];
        let ow = self.output[1];
        let pad = self.c.padding[1];
        self.visit_three_rows(|i, o, k| {
            let row = &x[i..i + w];
            let grad = &g[o..o + ow];
            let [mut a, mut b, mut c] = dw[k..k + 3].try_into().unwrap();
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
            dw[k..k + 3].copy_from_slice(&[a, b, c]);
        });
    }

    pub(super) fn forward(&self, x: &[f64], weights: &[f64], out: &mut [f64]) {
        if self.unit_width_three() && self.c.kernel_size[0] >= 2 {
            self.three_forward(x, weights, out);
            return;
        }
        let stride = self.c.stride[1];
        self.visit::<false>(|i, o, k, len| {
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
    }

    pub(super) fn backward(
        &self,
        x: &[f64],
        w: &[f64],
        g: &[f64],
        mut dx: Option<&mut [f64]>,
        mut dw: Option<&mut [f64]>,
    ) {
        if dx.is_none()
            && self.unit_width_three()
            && let Some(dw) = dw.as_deref_mut()
        {
            self.three_weight(x, g, dw);
            return;
        }
        if dx.is_none() && dw.is_none() {
            return;
        }
        let stride = self.c.stride[1];
        self.visit::<true>(|i, o, k, len| {
            let upstream = &g[o..o + len];
            if let Some(dx) = dx.as_deref_mut() {
                let weight = w[k];
                if stride == 1 {
                    for (v, &d) in dx[i..i + len].iter_mut().zip(upstream) {
                        *v += d * weight;
                    }
                } else {
                    for (v, &d) in dx[i..].iter_mut().step_by(stride).zip(upstream) {
                        *v += d * weight;
                    }
                }
            }
            if let Some(dw) = dw.as_deref_mut() {
                let mut sum = dw[k];
                if stride == 1 {
                    for (&a, &d) in x[i..i + len].iter().zip(upstream) {
                        sum += d * a;
                    }
                } else {
                    for (&a, &d) in x[i..].iter().step_by(stride).zip(upstream) {
                        sum += d * a;
                    }
                }
                dw[k] = sum;
            }
        });
    }
}
