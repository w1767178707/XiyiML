//! Channel tiles for stride-one pointwise and 3×3 convolution.
use super::Conv2dConfig;
use crate::cpu::{linear::workers, row_groups};

const CHANNELS: usize = 4;
const PIXELS: usize = 8;
const WORK: usize = 512 * 1024;
type Column = [f64; CHANNELS];
type Tile = [f64; PIXELS];

// Medium projections and weight reductions can share the resident Linear team.
// Larger jobs keep borrowed inputs and write directly into the destination.
fn tiled_rows<T: Copy + Default + Send + 'static>(
    pool: &workers::Outputs<T>,
    [rows, reduction, width]: [usize; 3],
    x: &[f64],
    other: &[f64],
    compute: impl Fn(usize, &mut [T], &[f64], &[f64]) + Send + Sync + 'static,
) -> Vec<T> {
    let len = rows * width;
    let work = len.saturating_mul(reduction);
    if (2 * WORK..32 * WORK).contains(&work)
        && x.len() + other.len() + len <= (2 << 20) / size_of::<f64>()
    {
        let team = crate::cpu::num_threads().min(4).min(rows / CHANNELS);
        if team > 1 {
            let x = x.to_vec();
            let other = other.to_vec();
            return pool.collect(rows, width, CHANNELS, team, move |range, part| {
                compute(range.start, part, &x, &other)
            });
        }
    }
    let mut out = vec![T::default(); len];
    row_groups(&mut out, reduction, width, CHANNELS, WORK, |start, part| {
        compute(start, part, x, other)
    });
    out
}

#[derive(Clone, Copy)]
struct Image {
    channels: usize,
    h: usize,
    w: usize,
}

impl Image {
    fn size(self) -> usize {
        self.h * self.w
    }

    fn pack(self, src: &[f64], patch: &mut [Tile], [py, px]: [usize; 2], y: usize, x: usize) {
        for (channel, kernel) in src
            .chunks_exact(self.size())
            .zip(patch.as_chunks_mut::<9>().0)
        {
            for (ky, row) in kernel.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let iy = (y + ky).wrapping_sub(py);
                if iy >= self.h {
                    row.fill([0.; PIXELS]);
                    continue;
                }
                let input = &channel[iy * self.w..][..self.w];
                if px == 1 && x + PIXELS <= self.w {
                    if x == 0 {
                        row[0][0] = 0.;
                        row[0][1..].copy_from_slice(&input[..PIXELS - 1]);
                    } else {
                        row[0].copy_from_slice(&input[x - 1..][..PIXELS]);
                    }
                    row[1].copy_from_slice(&input[x..][..PIXELS]);
                    if x + PIXELS == self.w {
                        row[2][PIXELS - 1] = 0.;
                        row[2][..PIXELS - 1].copy_from_slice(&input[x + 1..]);
                    } else {
                        row[2].copy_from_slice(&input[x + 1..][..PIXELS]);
                    }
                } else if x >= px && x - px + PIXELS + 2 <= self.w {
                    let run = &input[x - px..][..PIXELS + 2];
                    for i in 0..3 {
                        row[i].copy_from_slice(&run[i..i + PIXELS]);
                    }
                } else {
                    // The three taps share one contiguous input span, including
                    // at the left/right edges of the transposed convolution.
                    let mut run = [0.; PIXELS + 2];
                    let left = px.saturating_sub(x);
                    let start = x.saturating_sub(px).min(self.w);
                    let len = (self.w - start).min(run.len() - left);
                    run[left..left + len].copy_from_slice(&input[start..start + len]);
                    for i in 0..3 {
                        row[i].copy_from_slice(&run[i..i + PIXELS]);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    batch: usize,
    groups: usize,
    input: Image,
    output: Image,
    pad: [usize; 2],
}

impl Layout {
    pub(super) fn new(
        c: Conv2dConfig,
        [batch, h, w]: [usize; 3],
        [oh, ow]: [usize; 2],
    ) -> Option<Self> {
        let ci = c.in_channels / c.groups;
        let co = c.out_channels / c.groups;
        if c.kernel_size != [3, 3]
            || c.dilation != [1, 1]
            || c.padding.iter().any(|&p| p > 1)
            || c.stride != [1, 1]
            || co < 8
            || !co.is_multiple_of(CHANNELS)
            || ow < PIXELS
            || oh < 3
            || ci < 2
            || batch == 0
            || ci > 512
            || co > 512
            || oh * ow < 64
        {
            return None;
        }
        Some(Self {
            batch,
            groups: c.groups,
            input: Image { channels: ci, h, w },
            output: Image {
                channels: co,
                h: oh,
                w: ow,
            },
            pad: c.padding,
        })
    }

    // The transposed input adjoint is another convolution with reversed taps.
    fn adjoint(self) -> Self {
        Self {
            input: self.output,
            output: self.input,
            pad: self.pad.map(|p| 2 - p),
            ..self
        }
    }

    fn project<const DX: bool, const SINGLE: bool, T: Copy + Default + Send + 'static>(
        self,
        x: &[f64],
        weights: &[f64],
        bias: Option<&[f64]>,
        pool: &workers::Outputs<T>,
        convert: impl Fn(f64) -> T + Send + Sync + 'static,
    ) -> Vec<T> {
        let Self {
            input,
            output,
            groups,
            ..
        } = self;
        let (ci, co) = (input.channels, output.channels);
        let plane = output.size();
        let fan_in = ci * 9;
        let mut packed = vec![[0.; CHANNELS]; weights.len() / CHANNELS];
        for (i, kernel) in packed.chunks_exact_mut(fan_in).enumerate() {
            let group = i * CHANNELS / co;
            let oc = i * CHANNELS % co;
            let base = group * co * fan_in;
            for (k, p) in kernel.iter_mut().enumerate() {
                for (d, v) in p.iter_mut().enumerate() {
                    *v = if DX {
                        weights[base + ((k / 9) * co + oc + d) * 9 + (8 - k % 9)]
                    } else {
                        weights[base + (oc + d) * fan_in + k]
                    };
                }
            }
        }

        tiled_rows(
            pool,
            [self.batch * groups * co, fan_in, plane],
            x,
            bias.unwrap_or_default(),
            move |start, mut part, x, bias| {
                let mut patch = vec![[0.; PIXELS]; fan_in];
                let mut base = start;
                while !part.is_empty() {
                    let count = (co - base % co).min(part.len() / plane);
                    let (dst, tail) = part.split_at_mut(count * plane);
                    let src = &x[(base / co) * ci * input.size()..][..ci * input.size()];
                    let oc = base % (groups * co);
                    let kernels = &packed[oc / CHANNELS * fan_in..][..count / CHANNELS * fan_in];
                    for y in 0..output.h {
                        for x0 in (0..output.w).step_by(PIXELS) {
                            let offset = y * output.w + x0;
                            let len = (output.w - x0).min(PIXELS);
                            input.pack(src, &mut patch, self.pad, y, x0);
                            for (i, (k, block)) in kernels
                                .chunks_exact(fan_in)
                                .zip(dst.chunks_exact_mut(CHANNELS * plane))
                                .enumerate()
                            {
                                let b = if bias.is_empty() {
                                    [0.; CHANNELS]
                                } else {
                                    std::array::from_fn(|j| bias[oc + i * CHANNELS + j])
                                };
                                let sums = product::<SINGLE>(k, patch.iter().copied(), b);
                                for (channel, row) in block.chunks_exact_mut(plane).zip(sums) {
                                    let values = row.map(&convert);
                                    if len == PIXELS {
                                        channel[offset..][..PIXELS].copy_from_slice(&values);
                                    } else {
                                        channel[offset..][..len].copy_from_slice(&values[..len]);
                                    }
                                }
                            }
                        }
                    }
                    part = tail;
                    base += count;
                }
            },
        )
    }

    pub(super) fn forward(
        self,
        x: &[f64],
        weights: &[f64],
        bias: Option<&[f64]>,
        shape: Vec<usize>,
        dtype: crate::DType,
    ) -> crate::Result<crate::Tensor> {
        if dtype == crate::DType::F32 {
            let out =
                self.project::<false, true, _>(x, weights, bias, &workers::SINGLE, |v| v as f32);
            crate::Tensor::from_f32_values(out, shape)
        } else {
            let out = self.project::<false, false, _>(x, weights, bias, &workers::WIDE, |v| v);
            crate::Tensor::new_with_dtype(out, shape, dtype)
        }
    }

    pub(super) fn grad_input(self, g: &[f64], weights: &[f64]) -> Option<Vec<f64>> {
        self.input.channels.is_multiple_of(CHANNELS).then(|| {
            self.adjoint()
                .project::<true, false, _>(g, weights, None, &workers::WIDE, |v| v)
        })
    }

    pub(super) fn grad_weight(self, x: &[f64], g: &[f64]) -> Option<Vec<f64>> {
        let n = self.batch;
        let ci = self.input.channels;
        let co = self.output.channels;
        let size = self.output.size();
        let fan_in = ci * 9;
        let [py, px] = self.pad;
        // Keep scratch space bounded and preserve the omission of padded taps.
        if size > 65536 || self.pad != [0, 0] && !finite(g) {
            return None;
        }
        Some(tiled_rows(
            &workers::WIDE,
            [self.groups * co, n * size, fan_in],
            x,
            g,
            move |start, dw, x, g| {
                // The team can return scratch previously used by a different shape.
                dw.fill(0.);
                let mut transposed = vec![[0.; CHANNELS]; size];
                let pitch = self.output.w + 2;
                let mut pad = vec![0.; pitch * (self.output.h + 2)];
                for (index, dst) in dw.chunks_exact_mut(fan_in * CHANNELS).enumerate() {
                    let oc = start + index * CHANNELS;
                    let group = oc / co;
                    for batch in 0..n {
                        let dy = &g[(batch * self.groups * co + oc) * size..][..size * CHANNELS];
                        for (c, grads) in dy.chunks_exact(size).enumerate() {
                            for (v, &g) in transposed.iter_mut().zip(grads) {
                                v[c] = g;
                            }
                        }
                        let image_size = self.input.size() * ci;
                        let image = &x[(batch * self.groups + group) * image_size..][..image_size];
                        for (ic, src) in image.chunks_exact(self.input.size()).enumerate() {
                            for (s, t) in src
                                .chunks_exact(self.input.w)
                                .zip(pad[py * pitch..].chunks_exact_mut(pitch))
                            {
                                t[px..px + self.input.w].copy_from_slice(s);
                            }
                            let offset = ic * 9;
                            let sums = weight_product(
                                &pad,
                                &transposed,
                                self.output.w,
                                std::array::from_fn(|k| {
                                    std::array::from_fn(|d| dst[d * fan_in + offset + k])
                                }),
                            );
                            for (d, channel) in dst.chunks_exact_mut(fan_in).enumerate() {
                                for k in 0..9 {
                                    channel[offset + k] = sums[k][d];
                                }
                            }
                        }
                    }
                }
            },
        ))
    }
}

// Accumulate adjacent channels independently without changing the order of
// the additions within any channel.
pub(super) fn grad_bias(g: &[f64], bias: &mut [f64], plane: usize) {
    for batch in g.chunks_exact(plane * bias.len()) {
        let (groups, tail) = bias.as_chunks_mut::<CHANNELS>();
        let mut blocks = batch.chunks_exact(plane * CHANNELS);
        for (values, sum) in blocks.by_ref().zip(groups) {
            let rows: [&[f64]; CHANNELS] =
                std::array::from_fn(|i| &values[i * plane..(i + 1) * plane]);
            let mut accum = *sum;
            for (j, _) in rows[0].iter().enumerate() {
                for i in 0..CHANNELS {
                    accum[i] += rows[i][j];
                }
            }
            *sum = accum;
        }
        for (row, sum) in blocks.remainder().chunks_exact(plane).zip(tail) {
            for &value in row {
                *sum += value;
            }
        }
    }
}

pub(super) fn finite(values: &[f64]) -> bool {
    values.iter().fold(true, |ok, v| ok & v.is_finite())
}

// Separate loops let LLVM vectorize independent accumulators while retaining
// the original batch, row and column order of each reduction.
#[inline(never)]
fn weight_product(
    pad: &[f64],
    transposed: &[Column],
    w: usize,
    mut sums: [Column; 9],
) -> [Column; 9] {
    let pitch = w + 2;
    for (y, row) in transposed.chunks_exact(w).enumerate() {
        let src = &pad[y * pitch..][..3 * pitch];
        for (x, g) in row.iter().enumerate() {
            for (k, sum) in sums.iter_mut().enumerate() {
                let value = src[x + k / 3 * pitch + k % 3];
                for d in 0..CHANNELS {
                    sum[d] += value * g[d];
                }
            }
        }
    }
    sums
}

#[inline(always)]
fn product<const SINGLE: bool>(
    k: &[Column],
    patch: impl Iterator<Item = Tile>,
    bias: Column,
) -> [Tile; CHANNELS] {
    let mut sums = bias.map(|v| [v; PIXELS]);
    for (a, b) in k.iter().zip(patch) {
        for d in 0..CHANNELS {
            for j in 0..PIXELS {
                // A pair of widened F32 operands has an exact F64 product.
                sums[d][j] = if SINGLE && cfg!(target_feature = "fma") {
                    a[d].mul_add(b[j], sums[d][j])
                } else {
                    sums[d][j] + a[d] * b[j]
                };
            }
        }
    }
    sums
}

pub(super) fn pointwise(
    x: &[f32],
    weights: &[f64],
    bias: Option<&[f64]>,
    c: Conv2dConfig,
    plane: usize,
    count: usize,
) -> Vec<f32> {
    let ci = c.in_channels / c.groups;
    let co = c.out_channels / c.groups;
    if ci == 1 {
        let mut output = Vec::with_capacity(count);
        for (i, src) in x.chunks_exact(plane).enumerate() {
            let oc = i % c.groups * co;
            for (d, &w) in weights[oc..oc + co].iter().enumerate() {
                let b = bias.map_or(0., |v| v[oc + d]);
                output.extend(src.iter().map(|&value| (b + value as f64 * w) as f32));
            }
        }
        return output;
    }
    let mut output = vec![0.; count];
    if !co.is_multiple_of(CHANNELS) || !plane.is_multiple_of(PIXELS) {
        row_groups(&mut output, ci, plane, 1, WORK, |start, part| {
            let mut sums = vec![0.; plane];
            for (i, dst) in part.chunks_exact_mut(plane).enumerate() {
                let oc = (start + i) % c.out_channels;
                sums.fill(bias.map_or(0., |v| v[oc]));
                let src = &x[(start + i) / co * ci * plane..];
                for (row, &w) in src.chunks_exact(plane).zip(&weights[oc * ci..][..ci]) {
                    for (sum, &v) in sums.iter_mut().zip(row) {
                        *sum += v as f64 * w;
                    }
                }
                for (value, &sum) in dst.iter_mut().zip(&sums) {
                    *value = sum as f32;
                }
            }
        });
        return output;
    }
    let mut packed = vec![[0.; CHANNELS]; weights.len() / CHANNELS];
    for (rows, kernel) in weights
        .chunks_exact(ci * CHANNELS)
        .zip(packed.chunks_exact_mut(ci))
    {
        for (k, a) in kernel.iter_mut().enumerate() {
            *a = std::array::from_fn(|j| rows[j * ci + k]);
        }
    }
    let tiles = x.as_chunks::<PIXELS>().0;
    let steps = plane / PIXELS;
    row_groups(
        &mut output,
        ci,
        plane,
        CHANNELS,
        4_194_304,
        |start, part| {
            for (i, dst) in part.chunks_exact_mut(plane * CHANNELS).enumerate() {
                let first = start + i * CHANNELS;
                let oc = first % c.out_channels;
                let src = &tiles[first / co * ci * steps..][..ci * steps];
                let k = &packed[oc / CHANNELS * ci..][..ci];
                let b = bias.map_or([0.; CHANNELS], |v| std::array::from_fn(|d| v[oc + d]));
                for pos in 0..steps {
                    let patch = src[pos..]
                        .iter()
                        .step_by(steps)
                        .map(|tile| tile.map(f64::from));
                    let sums = product::<true>(k, patch, b);
                    for (row, values) in dst.chunks_exact_mut(plane).zip(sums) {
                        row[pos * PIXELS..][..PIXELS].copy_from_slice(&values.map(|v| v as f32));
                    }
                }
            }
        },
    );
    output
}
