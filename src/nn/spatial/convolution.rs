use super::ConvNdConfig;
use crate::{
    cpu::row_groups,
    nn::conv::{Span, three_tap_row, three_tap_weight_row},
};

const MACS_PER_WORKER: usize = 262_144;

/// A filter tap connects rectangular spans on the input and output of a
/// correlation. A transposed convolution reads and writes the opposite sides.
pub(super) struct Correlation {
    batch: usize,
    groups: usize,
    outputs_per_group: usize,
    inputs_per_group: usize,
    input: [usize; 3],
    output: [usize; 3],
    stride: [usize; 3],
    spans: [Vec<Span>; 3],
    taps: usize,
    centered_three: bool,
}

fn spatial(shape: &[usize]) -> [usize; 3] {
    let mut result = [1; 3];
    result[3 - shape.len()..].copy_from_slice(shape);
    result
}

impl Correlation {
    pub(super) fn new(input: &[usize], output: &[usize], config: &ConvNdConfig) -> Self {
        let (input, output) = if config.transposed {
            (output, input)
        } else {
            (input, output)
        };
        let batch = input[0];
        let inputs_per_group = input[1] / config.groups;
        let outputs_per_group = output[1] / config.groups;
        let input = spatial(&input[2..]);
        let output = spatial(&output[2..]);
        let stride = spatial(&config.stride);
        let dilation = spatial(&config.dilation);
        let kernel = spatial(&config.kernel_size);
        let mut pad = [0; 3];
        pad[3 - config.padding.len()..].copy_from_slice(&config.padding);
        let spans = std::array::from_fn(|axis| {
            (0..kernel[axis])
                .map(|k| {
                    Span::for_tap(
                        input[axis],
                        output[axis],
                        stride[axis],
                        pad[axis],
                        k as u128 * dilation[axis] as u128,
                    )
                })
                .collect()
        });
        Self {
            batch,
            groups: config.groups,
            outputs_per_group,
            inputs_per_group,
            input,
            output,
            stride,
            spans,
            taps: kernel.iter().product(),
            centered_three: kernel[2] == 3
                && stride[2] == 1
                && dilation[2] == 1
                && pad[2] == 1
                && input[2] >= 2
                && input[2] == output[2],
        }
    }

    #[inline]
    fn rows<const REVERSE: bool, const THREE: bool>(
        &self,
        mut row: impl FnMut(usize, usize, usize, usize),
    ) {
        let [zs, ys, xs] = &self.spans;
        for z in 0..zs.len() {
            let kz = if REVERSE { zs.len() - 1 - z } else { z };
            let depth = zs[kz];
            for y in 0..ys.len() {
                let ky = if REVERSE { ys.len() - 1 - y } else { y };
                let height = ys[ky];
                for x in 0..if THREE { 1 } else { xs.len() } {
                    let kx = if REVERSE && !THREE {
                        xs.len() - 1 - x
                    } else {
                        x
                    };
                    let width = if THREE {
                        Span {
                            input: 0,
                            output: 0,
                            len: self.input[2],
                        }
                    } else {
                        xs[kx]
                    };
                    if width.len == 0 {
                        continue;
                    }
                    let tap = (kz * ys.len() + ky) * xs.len() + kx;
                    for d in 0..depth.len {
                        let i = (depth.input + d * self.stride[0]) * self.input[1] + height.input;
                        let o = (depth.output + d) * self.output[1] + height.output;
                        for h in 0..height.len {
                            row(
                                (i + h * self.stride[1]) * self.input[2] + width.input,
                                (o + h) * self.output[2] + width.output,
                                tap,
                                width.len,
                            );
                        }
                    }
                }
            }
        }
    }

    // Gather in increasing tap order. Scatter in reverse tap order so each
    // destination sums contributions in increasing source-position order.
    pub(super) fn apply<const TRANSPOSE: bool>(
        &self,
        source: &[f64],
        weights: &[f64],
        dest: &mut [f64],
    ) {
        let input_plane: usize = self.input.iter().product();
        let output_plane: usize = self.output.iter().product();
        let (src_plane, dst_plane, src_group, dst_group) = if TRANSPOSE {
            (
                output_plane,
                input_plane,
                self.outputs_per_group,
                self.inputs_per_group,
            )
        } else {
            (
                input_plane,
                output_plane,
                self.inputs_per_group,
                self.outputs_per_group,
            )
        };
        let stride = self.stride[2];
        row_groups(
            dest,
            src_group.saturating_mul(self.taps),
            dst_plane,
            1,
            MACS_PER_WORKER,
            |start, part| {
                for (j, dst) in part.chunks_exact_mut(dst_plane).enumerate() {
                    let plane = start + j;
                    let group = plane / dst_group % self.groups;
                    for local in 0..src_group {
                        let offset = ((plane / dst_group) * src_group + local) * src_plane;
                        let src = &source[offset..offset + src_plane];
                        let channel = if TRANSPOSE {
                            (group * self.outputs_per_group + local) * self.inputs_per_group
                                + plane % dst_group
                        } else {
                            (plane % (self.groups * dst_group)) * src_group + local
                        };
                        let filter = &weights[channel * self.taps..(channel + 1) * self.taps];
                        if self.centered_three {
                            self.rows::<TRANSPOSE, true>(|i, o, k, n| {
                                let (s, d, taps) = if TRANSPOSE {
                                    (o, i, [filter[k + 2], filter[k + 1], filter[k]])
                                } else {
                                    (i, o, [filter[k], filter[k + 1], filter[k + 2]])
                                };
                                three_tap_row(&src[s..s + n], taps, 1, &mut dst[d..d + n]);
                            });
                            continue;
                        }
                        self.rows::<TRANSPOSE, false>(|i, o, k, n| {
                            let w = filter[k];
                            if stride == 1 {
                                let (s, d) = if TRANSPOSE { (o, i) } else { (i, o) };
                                for (v, &a) in dst[d..d + n].iter_mut().zip(&src[s..s + n]) {
                                    *v += a * w;
                                }
                            } else if TRANSPOSE {
                                for (v, &a) in
                                    dst[i..].iter_mut().step_by(stride).zip(&src[o..o + n])
                                {
                                    *v += a * w;
                                }
                            } else {
                                for (v, &a) in dst[o..o + n]
                                    .iter_mut()
                                    .zip(src[i..].iter().step_by(stride))
                                {
                                    *v += a * w;
                                }
                            }
                        });
                    }
                }
            },
        );
    }

    pub(super) fn weight_gradient(&self, input: &[f64], output: &[f64], weights: &mut [f64]) {
        let input_plane: usize = self.input.iter().product();
        let output_plane: usize = self.output.iter().product();
        let stride = self.stride[2];
        let cin = self.inputs_per_group * self.groups;
        let cout = self.outputs_per_group * self.groups;
        row_groups(
            weights,
            self.batch.saturating_mul(output_plane),
            self.taps,
            1,
            MACS_PER_WORKER,
            |start, part| {
                for (j, filter) in part.chunks_exact_mut(self.taps).enumerate() {
                    let index = start + j;
                    let oc = index / self.inputs_per_group;
                    let ic = oc / self.outputs_per_group * self.inputs_per_group
                        + index % self.inputs_per_group;
                    for batch in 0..self.batch {
                        let x = &input[(batch * cin + ic) * input_plane
                            ..(batch * cin + ic + 1) * input_plane];
                        let y = &output[(batch * cout + oc) * output_plane
                            ..(batch * cout + oc + 1) * output_plane];
                        if self.centered_three {
                            self.rows::<false, true>(|i, o, k, n| {
                                three_tap_weight_row(
                                    &x[i..i + n],
                                    &y[o..o + n],
                                    1,
                                    &mut filter[k..k + 3],
                                );
                            });
                            continue;
                        }
                        self.rows::<false, false>(|i, o, k, n| {
                            let upstream = &y[o..o + n];
                            let sum = &mut filter[k];
                            if stride == 1 {
                                for (&a, &g) in x[i..i + n].iter().zip(upstream) {
                                    *sum += g * a;
                                }
                            } else {
                                for (&a, &g) in x[i..].iter().step_by(stride).zip(upstream) {
                                    *sum += g * a;
                                }
                            }
                        });
                    }
                }
            },
        );
    }
}
