//! CPU affine map over the final dimension. Each lane accumulates one output in
//! input-feature order, so vectorization across lanes preserves dot-product order.
use crate::{DType, Error, Result, Tensor, is_grad_enabled};
use std::{
    array,
    cell::RefCell,
    fmt,
    sync::{Arc, OnceLock},
};
mod single;
mod workers;

const LANES: usize = 8;
// An AVX vector holds four doubles. A wider row tile can stay in registers
// on that target; portable x86-64 builds use the narrower SSE2 tile.
const TILE_ROWS: usize = if cfg!(target_feature = "avx") { 4 } else { 2 };
const F32_TILE_ROWS: usize = if cfg!(target_feature = "fma") {
    6
} else {
    TILE_ROWS
};

#[inline(always)]
fn accumulate<const EXACT_FMA: bool>(sum: f64, a: f64, b: f64) -> f64 {
    if EXACT_FMA {
        // Two binary32 operands have an exact binary64 product, including
        // binary32 subnormals. Fusing that exact product changes no rounding.
        a.mul_add(b, sum)
    } else {
        sum + a * b
    }
}

#[inline(always)]
fn panel_product<const R: usize, const EXACT_FMA: bool>(
    left: &[[f64; R]],
    panel: &[[f64; LANES]],
) -> [[f64; LANES]; R] {
    let mut sums = [[0.0; LANES]; R];
    for (values, weights) in left.iter().zip(panel) {
        for (sum, &v) in sums.iter_mut().zip(values) {
            for (cell, &w) in sum.iter_mut().zip(weights) {
                *cell = accumulate::<EXACT_FMA>(*cell, v, w);
            }
        }
    }
    sums
}

pub(super) struct Packed {
    panels: Vec<[f64; LANES]>,
    // A partial panel has the same reduction order as a full one. Projections
    // narrower than a panel keep compact weights for their scalar dots.
    tail: Vec<f64>,
    inputs: usize,
    outputs: usize,
    finite: OnceLock<bool>,
}

// Copy contiguous lane groups for a row-major RHS, or transpose a small
// block of weight rows into the packed panel. Chunking the reduction axis
// proves the bounds once for each block instead of once per scalar load.
fn pack_row_panels<T: Copy + Into<U>, U: Copy, const L: usize>(
    rhs: &[T],
    outputs: usize,
    full: usize,
    packed: &mut Vec<[U; L]>,
) {
    for column in (0..full).step_by(L) {
        packed.extend(rhs.chunks_exact(outputs).map(|row| {
            let values: &[T; L] = row[column..column + L].try_into().expect("full panel");
            values.map(Into::into)
        }));
    }
}
fn pack_weight_panels<T: Copy + Into<U>, U: Copy, const L: usize>(
    weights: &[T],
    inputs: usize,
    full: usize,
    packed: &mut Vec<[U; L]>,
) {
    const BLOCK: usize = 8;
    for block in weights[..full * inputs].chunks_exact(L * inputs) {
        let rows: [&[T]; L] = array::from_fn(|r| &block[r * inputs..(r + 1) * inputs]);
        for start in (0..inputs / BLOCK * BLOCK).step_by(BLOCK) {
            let chunk: [&[T; BLOCK]; L] =
                rows.map(|row| row[start..start + BLOCK].try_into().expect("full block"));
            packed.extend((0..BLOCK).map(|p| array::from_fn(|r| chunk[r][p].into())));
        }
        let tail = inputs / BLOCK * BLOCK;
        for (offset, _) in rows[0][tail..].iter().enumerate() {
            let p = tail + offset;
            packed.push(array::from_fn(|r| rows[r][p].into()));
        }
    }
}
// Locate contiguous leading and trailing zero rows in padded or masked batches.
// Dense inputs normally terminate both checks at the first coefficient.
fn zero_row_edges<T: Copy + Into<f64>>(data: &[T], width: usize) -> (usize, usize) {
    let rows = data.chunks_exact(width);
    let zero = |row: &&[T]| {
        if row[0].into() != 0. {
            return false;
        }
        let (blocks, tail) = row.as_chunks::<8>();
        blocks
            .iter()
            .all(|b| b.iter().fold(true, |ok, &v| ok & (v.into() == 0.)))
            && tail.iter().all(|&v| v.into() == 0.)
    };
    let leading = rows.clone().take_while(zero).count();
    if leading == rows.len() {
        return (leading, 0);
    }
    let trailing = rows.rev().take_while(zero).count();
    (leading, trailing)
}

fn all_finite<T: Copy + Into<f64>>(data: &[T]) -> bool {
    let (blocks, tail) = data.as_chunks::<8>();
    blocks
        .iter()
        .all(|b| b.iter().fold(true, |ok, &v| ok & v.into().is_finite()))
        && tail.iter().all(|&v| v.into().is_finite())
}

impl Packed {
    // Pack a conventional [inputs, outputs] right operand. The forward pass
    // instead receives a Linear weight in [outputs, inputs] order.
    pub(super) fn from_rows<T: Copy + Into<f64>>(rhs: &[T], inputs: usize, outputs: usize) -> Self {
        let full = outputs / LANES * LANES;
        let mut panels = Vec::with_capacity(full / LANES * inputs);
        pack_row_panels(rhs, outputs, full, &mut panels);
        let width = outputs - full;
        let mut tail = Vec::new();
        if width != 0 {
            if outputs < LANES {
                for c in 0..outputs {
                    tail.extend(rhs.chunks_exact(outputs).map(|row| row[c].into()));
                }
            } else {
                tail.reserve(inputs * LANES);
                for row in rhs.chunks_exact(outputs) {
                    let mut lanes = [0.; LANES];
                    for (dst, &v) in lanes.iter_mut().zip(&row[full..]) {
                        *dst = v.into();
                    }
                    tail.extend(lanes);
                }
            }
        }
        Self {
            panels,
            tail,
            inputs,
            outputs,
            finite: OnceLock::new(),
        }
    }
    fn weight(weight: &Tensor, inputs: usize, outputs: usize) -> Self {
        weight
            .with_contiguous_f32(|raw| Self::new(raw, inputs, outputs))
            .unwrap_or_else(|| weight.with_f64_data(|raw| Self::new(raw, inputs, outputs)))
    }

    pub(super) fn new<T: Copy + Into<f64>>(raw: &[T], inputs: usize, outputs: usize) -> Self {
        let full = outputs / LANES * LANES;
        let mut packed = Self {
            panels: Vec::with_capacity(full / LANES * inputs),
            tail: Vec::new(),
            inputs,
            outputs,
            finite: OnceLock::new(),
        };
        packed.refill(raw);
        packed
    }

    fn finite(&self) -> bool {
        *self.finite.get_or_init(|| {
            self.panels
                .iter()
                .flatten()
                .chain(&self.tail)
                .all(|v| v.is_finite())
        })
    }

    fn refill<T: Copy + Into<f64>>(&mut self, raw: &[T]) {
        self.finite.take();
        self.panels.clear();
        self.tail.clear();
        let full = self.outputs / LANES * LANES;
        pack_weight_panels(raw, self.inputs, full, &mut self.panels);
        if self.outputs < LANES {
            self.tail.extend(raw.iter().copied().map(Into::into));
        } else if full < self.outputs {
            self.tail.resize(self.inputs * LANES, 0.);
            for (j, row) in raw[full * self.inputs..]
                .chunks_exact(self.inputs)
                .enumerate()
            {
                for (lanes, &w) in self.tail.as_chunks_mut::<LANES>().0.iter_mut().zip(row) {
                    lanes[j] = w.into();
                }
            }
        }
    }

    fn tile<const ROWS: usize, const EXACT_FMA: bool>(&self, x: &[f64], y: &mut [f64]) {
        let inputs: [&[f64]; ROWS] = array::from_fn(|r| &x[r * self.inputs..(r + 1) * self.inputs]);
        let product = |panel: &[[f64; LANES]]| {
            let mut sums = [[0.0; LANES]; ROWS];
            for (p, weights) in panel.iter().enumerate() {
                for (sum, row) in sums.iter_mut().zip(&inputs) {
                    let a = row[p];
                    for (cell, &w) in sum.iter_mut().zip(weights) {
                        *cell = accumulate::<EXACT_FMA>(*cell, a, w);
                    }
                }
            }
            sums
        };
        for (tile, panel) in self.panels.chunks_exact(self.inputs).enumerate() {
            let sums = product(panel);
            for (r, sums) in sums.iter().enumerate() {
                let start = r * self.outputs + tile * LANES;
                y[start..start + LANES].copy_from_slice(sums);
            }
        }
        let full = self.outputs / LANES * LANES;
        if !self.tail.is_empty() {
            let width = self.outputs - full;
            for (row, sums) in y
                .chunks_exact_mut(self.outputs)
                .zip(product(self.tail.as_chunks::<LANES>().0))
            {
                row[full..].copy_from_slice(&sums[..width]);
            }
        }
    }

    fn rows<const R: usize, const EXACT_FMA: bool>(&self, x: &[f64], y: &mut [f64]) {
        let pack_left = R >= 4 && self.outputs >= 64 && y.len() / self.outputs >= R;
        let mut left = if pack_left {
            vec![[0.0; R]; self.inputs]
        } else {
            Vec::new()
        };
        for (input, output) in x
            .chunks(R * self.inputs)
            .zip(y.chunks_mut(R * self.outputs))
        {
            if input.len() == R * self.inputs {
                if pack_left {
                    for (r, row) in input.chunks_exact(self.inputs).enumerate() {
                        for (values, &v) in left.iter_mut().zip(row) {
                            values[r] = v;
                        }
                    }
                    self.packed_tile::<R, EXACT_FMA>(&left, output);
                } else {
                    self.tile::<R, EXACT_FMA>(input, output);
                }
            } else if R >= 4 && input.len() >= 2 * self.inputs {
                // One triple handles an odd tail, leaving only pairs.
                let triple = if (input.len() / self.inputs).is_multiple_of(2) {
                    0
                } else {
                    self.tile::<3, EXACT_FMA>(input, output);
                    3
                };
                for (pair, dest) in input[triple * self.inputs..]
                    .chunks_exact(2 * self.inputs)
                    .zip(output[triple * self.outputs..].chunks_exact_mut(2 * self.outputs))
                {
                    self.tile::<2, EXACT_FMA>(pair, dest);
                }
            } else {
                for (row, out_row) in input
                    .chunks_exact(self.inputs)
                    .zip(output.chunks_exact_mut(self.outputs))
                {
                    self.tile::<1, EXACT_FMA>(row, out_row);
                }
            }
        }
    }

    fn packed_tile<const R: usize, const EXACT_FMA: bool>(
        &self,
        left: &[[f64; R]],
        output: &mut [f64],
    ) {
        for (j, panel) in self.panels.chunks_exact(self.inputs).enumerate() {
            let sums = panel_product::<R, EXACT_FMA>(left, panel);
            for (row, sum) in output.chunks_exact_mut(self.outputs).zip(sums) {
                row[j * LANES..(j + 1) * LANES].copy_from_slice(&sum);
            }
        }
        let full = self.outputs / LANES * LANES;
        if !self.tail.is_empty() {
            let sums = panel_product::<R, EXACT_FMA>(left, self.tail.as_chunks::<LANES>().0);
            for (row, sum) in output.chunks_exact_mut(self.outputs).zip(sums) {
                row[full..].copy_from_slice(&sum[..self.outputs - full]);
            }
        }
    }

    pub(super) fn run(&self, x: &[f64], out: &mut [f64], f32_operands: bool) {
        if self.outputs < LANES {
            self.row_groups(out, |first, group| {
                for (row, dst) in x[first * self.inputs..]
                    .chunks_exact(self.inputs)
                    .zip(group.chunks_exact_mut(self.outputs))
                {
                    matrix_vector(row, &self.tail, dst, |s, a, b| s + a * b);
                }
            });
            return;
        }
        // A single cached projection cannot hide dot-product latency across
        // batch rows. Keep independent output panels in flight instead.
        if cfg!(target_feature = "avx")
            && x.len() == self.inputs
            && self.inputs >= 32
            && self.outputs.is_multiple_of(32)
        {
            if cfg!(target_feature = "fma") && f32_operands {
                self.vector_panels::<true>(x, out);
            } else {
                self.vector_panels::<false>(x, out);
            }
            return;
        }
        let sparse = self.use_sparse_rows(x);
        self.row_groups(out, |first, out| {
            let start = first * self.inputs;
            let count = out.len() / self.outputs * self.inputs;
            let x = &x[start..start + count];
            if sparse {
                self.sparse_rows(x, out, |v, _| v);
            } else if cfg!(target_feature = "fma") && f32_operands {
                self.rows::<6, true>(x, out);
            } else {
                self.rows::<TILE_ROWS, false>(x, out);
            }
        });
    }

    fn vector_panels<const EXACT_FMA: bool>(&self, x: &[f64], out: &mut [f64]) {
        for (group, dst) in self
            .panels
            .chunks_exact(4 * self.inputs)
            .zip(out.as_chunks_mut::<{ 4 * LANES }>().0)
        {
            let panels: [&[[f64; LANES]]; 4] =
                array::from_fn(|j| &group[j * self.inputs..(j + 1) * self.inputs]);
            let mut sums = [[0.; LANES]; 4];
            for (p, &a) in x.iter().enumerate() {
                for (sum, panel) in sums.iter_mut().zip(panels) {
                    for (cell, &weight) in sum.iter_mut().zip(&panel[p]) {
                        *cell = accumulate::<EXACT_FMA>(*cell, a, weight);
                    }
                }
            }
            dst.copy_from_slice(sums.as_flattened());
        }
    }

    // For a batch of F32 inputs, widen each row tile just once and finish each
    // dot directly in its F32 destination. Bias is added after the F32 cast.
    fn run_f32_output(&self, x: &[f32], out: &mut [f32], bias: Option<&[f32]>) {
        debug_assert!(self.outputs >= LANES);
        let (mut x, mut out) = (x, out);
        if x.len() / self.inputs >= 8 && self.outputs >= 32 {
            let (prefix, suffix) = zero_row_edges(x, self.inputs);
            if prefix + suffix >= 4 && self.finite() && all_finite(x) {
                let end = x.len() / self.inputs - suffix;
                x = &x[prefix * self.inputs..end * self.inputs];
                let (head, after) = out.split_at_mut(prefix * self.outputs);
                let (active, tail) = after.split_at_mut(x.len() / self.inputs * self.outputs);
                for fill in [head, tail] {
                    if let Some(b) = bias {
                        for row in fill.chunks_exact_mut(self.outputs) {
                            for (v, &bias) in row.iter_mut().zip(b) {
                                *v = 0.0 + bias;
                            }
                        }
                    } else {
                        fill.fill(0.);
                    }
                }
                if active.is_empty() {
                    return;
                }
                out = active;
            }
        }
        if self.use_sparse_rows(x) {
            row_groups(
                out,
                self.inputs,
                self.outputs,
                1,
                4_194_304,
                |first, group| {
                    let count = group.len() / self.outputs;
                    let x = &x[first * self.inputs..(first + count) * self.inputs];
                    self.sparse_rows(x, group, |v, j| bias.map_or(v as f32, |b| v as f32 + b[j]));
                },
            );
        } else if cfg!(target_feature = "fma") {
            self.f32_output_rows::<6, true>(x, out, bias);
        } else {
            self.f32_output_rows::<TILE_ROWS, false>(x, out, bias);
        }
    }

    fn use_sparse_rows<T: Copy + Into<f64>>(&self, x: &[T]) -> bool {
        // The native dense FMA tile amortizes its weight loads across more
        // rows and remains faster until substantially more inputs are zero.
        let threshold = if cfg!(target_feature = "avx") { 88 } else { 44 };
        use_panels(x.len() / self.inputs, self.inputs, self.outputs)
            && sampled_zero_percent(x) >= threshold
            && self.finite()
    }

    fn sparse_rows<T: Copy + Into<f64>, Y>(
        &self,
        x: &[T],
        out: &mut [Y],
        finish: impl Fn(f64, usize) -> Y,
    ) {
        let mut active = vec![(0., 0usize); self.inputs];
        let full = self.outputs / LANES * LANES;
        for (input, output) in x
            .chunks_exact(self.inputs)
            .zip(out.chunks_exact_mut(self.outputs))
        {
            let mut count = 0;
            for (i, &v) in input.iter().enumerate() {
                let v = v.into();
                active[count] = (v, i);
                count += usize::from(v != 0.);
            }
            let active = &active[..count];
            for (j, panel) in self.panels.chunks_exact(self.inputs).enumerate() {
                let mut sums = [0.; LANES];
                for &(v, i) in active {
                    for (sum, &weight) in sums.iter_mut().zip(&panel[i]) {
                        *sum += v * weight;
                    }
                }
                let start = j * LANES;
                for (lane, sum) in sums.into_iter().enumerate() {
                    output[start + lane] = finish(sum, start + lane);
                }
            }
            if !self.tail.is_empty() {
                let mut sums = [0.; LANES];
                for &(v, i) in active {
                    for (cell, &w) in sums.iter_mut().zip(&self.tail.as_chunks::<LANES>().0[i]) {
                        *cell += v * w;
                    }
                }
                for (j, (dst, sum)) in output[full..].iter_mut().zip(sums).enumerate() {
                    *dst = finish(sum, full + j);
                }
            }
        }
    }

    fn f32_output_rows<const R: usize, const EXACT_FMA: bool>(
        &self,
        x: &[f32],
        out: &mut [f32],
        bias: Option<&[f32]>,
    ) {
        row_groups(
            out,
            self.inputs,
            self.outputs,
            R,
            4_194_304,
            |first, group| {
                let mut left = vec![[0.; R]; self.inputs];
                let x = &x[first * self.inputs..];
                for (rows, dest) in x
                    .chunks(R * self.inputs)
                    .zip(group.chunks_mut(R * self.outputs))
                {
                    for (r, values) in rows.chunks_exact(self.inputs).enumerate() {
                        for (tile, &v) in left.iter_mut().zip(values) {
                            tile[r] = f64::from(v);
                        }
                    }
                    for (j, panel) in self.panels.chunks_exact(self.inputs).enumerate() {
                        let sums = panel_product::<R, EXACT_FMA>(&left, panel);
                        let start = j * LANES;
                        for (row, sum) in dest.chunks_exact_mut(self.outputs).zip(sums) {
                            let rounded = sum.map(|v| v as f32);
                            let dst = &mut row[start..start + LANES];
                            if let Some(b) = bias {
                                for ((v, a), &b) in dst.iter_mut().zip(rounded).zip(&b[start..]) {
                                    *v = a + b;
                                }
                            } else {
                                dst.copy_from_slice(&rounded);
                            }
                        }
                    }
                    let full = self.panels.len() / self.inputs * LANES;
                    if !self.tail.is_empty() {
                        let sums =
                            panel_product::<R, EXACT_FMA>(&left, self.tail.as_chunks::<LANES>().0);
                        for (row, sums) in dest.chunks_exact_mut(self.outputs).zip(sums) {
                            for (j, (dst, sum)) in row[full..].iter_mut().zip(sums).enumerate() {
                                let dot = sum as f32;
                                *dst = bias.map_or(dot, |b| dot + b[full + j]);
                            }
                        }
                    }
                }
            },
        );
    }

    // Weight VJP uses gᵀ as its left operand. Read neighbouring columns
    // together into one reusable tile, avoiding the full gᵀ allocation.
    pub(super) fn run_transposed(&self, g: &[f64], out: &mut [f64]) {
        let stride = out.len() / self.outputs;
        self.row_groups(out, |first, out| {
            self.transposed_rows(g, stride, first, out);
        });
    }

    fn transposed_rows(&self, g: &[f64], stride: usize, first: usize, out: &mut [f64]) {
        debug_assert!(self.outputs >= LANES);
        let mut left = vec![[0.0; TILE_ROWS]; self.inputs];
        for (tile, result) in out.chunks_mut(TILE_ROWS * self.outputs).enumerate() {
            let column = first + tile * TILE_ROWS;
            let width = result.len() / self.outputs;
            for (values, row) in left.iter_mut().zip(g.chunks_exact(stride)) {
                values[..width].copy_from_slice(&row[column..column + width]);
            }
            self.packed_tile::<TILE_ROWS, false>(&left, result);
        }
    }

    fn row_groups(&self, out: &mut [f64], compute: impl Fn(usize, &mut [f64]) + Sync) {
        row_groups(
            out,
            self.inputs,
            self.outputs,
            TILE_ROWS,
            4_194_304,
            compute,
        )
    }
}

pub(crate) fn row_groups<T: Send>(
    out: &mut [T],
    inputs: usize,
    outputs: usize,
    tile_rows: usize,
    per_worker: usize,
    compute: impl Fn(usize, &mut [T]) + Sync,
) {
    let rows = out.len() / outputs;
    // Scoped workers have a setup cost. Budget arithmetic work for each
    // worker, rather than spawning a whole team when a threshold is crossed.
    let work = out.len().saturating_mul(inputs);
    let capacity = (work / per_worker).min(32).min(rows);
    let workers = if capacity > 1 {
        capacity.min(super::num_threads())
    } else {
        1
    };
    if workers <= 1 {
        compute(0, out);
        return;
    }
    let per = rows.div_ceil(workers).next_multiple_of(tile_rows);
    std::thread::scope(|scope| {
        let mut groups = out.chunks_mut(per * outputs);
        let first = groups.next().expect("nonempty parallel output");
        let compute = &compute;
        for (i, group) in groups.enumerate() {
            scope.spawn(move || super::with_thread_budget(1, || compute((i + 1) * per, group)));
        }
        super::with_thread_budget(1, || compute(0, first));
    });
}

/// Holding the original handle prevents identity reuse if a public weight is
/// replaced. Shared-storage writes and dtype migrations advance its version.
#[derive(Default)]
pub(crate) struct WeightCache {
    wide: CacheSlot<Packed>,
    single: CacheSlot<single::Packed>,
}

impl WeightCache {
    /// Reuse a packed affine map across inference steps or worker blocks.
    /// Widened F32 storage still rounds before adding the bias.
    pub(crate) fn inference(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
    ) -> impl Fn(&[f64], &mut [f64]) + use<> {
        let (n, k) = (weight.shape_ref()[0], weight.shape_ref()[1]);
        let packed = self.wide.weight(weight, k, n);
        let bias = bias.map(Tensor::data);
        let f32_storage = weight.dtype() == DType::F32;
        move |input, output| {
            packed.run(input, output, f32_storage);
            if let Some(b) = &bias {
                for row in output.chunks_exact_mut(n) {
                    if f32_storage {
                        for (v, &add) in row.iter_mut().zip(b) {
                            *v = f64::from(*v as f32 + add as f32);
                        }
                    } else {
                        for (v, &add) in row.iter_mut().zip(b) {
                            *v += add;
                        }
                    }
                }
            } else if f32_storage {
                for v in output {
                    *v = f64::from(*v as f32);
                }
            }
        }
    }
}

pub(crate) struct InferenceAffine<'a> {
    pub weight: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub cache: &'a WeightCache,
}

impl InferenceAffine<'_> {
    fn prepare(&self) -> (Arc<Packed>, Option<Vec<f32>>) {
        let shape = self.weight.shape_ref();
        let pack = self.cache.wide.weight(self.weight, shape[1], shape[0]);
        (pack, self.bias.map(|b| b.with_f32_data(<[f32]>::to_vec)))
    }
}

/// Run both projections of a feed-forward block on the same workers. Only
/// the final output crosses the channel, keeping the hidden rows local.
pub(crate) fn parallel_feed_forward(
    input: &Tensor,
    first: InferenceAffine<'_>,
    second: InferenceAffine<'_>,
) -> Option<Result<Tensor>> {
    let &[hidden, inputs] = first.weight.shape_ref() else {
        return None;
    };
    let &[outputs, width] = second.weight.shape_ref() else {
        return None;
    };
    let rows = input.numel() / inputs;
    if input.shape_ref().last() != Some(&inputs)
        || width != hidden
        || !use_panels(rows, inputs, hidden)
        || !use_panels(rows, hidden, outputs)
        || rows.checked_mul(hidden)? > isize::MAX as usize / size_of::<f64>()
        || rows.checked_mul(outputs)? > isize::MAX as usize / size_of::<f64>()
    {
        return None;
    }
    let team = workers::forward_count(rows, inputs, hidden, false);
    if team <= 1 || workers::forward_count(rows, hidden, outputs, false) <= 1 {
        return None;
    }
    let mut shape = input.shape();
    *shape.last_mut().expect("validated last dimension") = outputs;
    if input.dtype() == DType::F64 {
        let values = input.data();
        let left = first.cache.inference(first.weight, first.bias);
        let right = second.cache.inference(second.weight, second.bias);
        let result = workers::collect(rows, outputs, TILE_ROWS, team, move |range| {
            let mut activation = vec![0.; range.len() * hidden];
            let mut output = vec![0.; range.len() * outputs];
            left(
                &values[range.start * inputs..range.end * inputs],
                &mut activation,
            );
            for v in &mut activation {
                *v = crate::tensor::positive_part(*v);
            }
            right(&activation, &mut output);
            output
        });
        return Some(Tensor::new(result, shape));
    }
    let values = input.with_f32_data(<[f32]>::to_vec);
    let (left, left_bias) = first.prepare();
    let (right, right_bias) = second.prepare();
    let result = workers::collect(rows, outputs, F32_TILE_ROWS, team, move |range| {
        let mut activation = vec![0.; range.len() * hidden];
        let mut output = vec![0.; range.len() * outputs];
        left.run_f32_output(
            &values[range.start * inputs..range.end * inputs],
            &mut activation,
            left_bias.as_deref(),
        );
        for v in &mut activation {
            *v = crate::tensor::positive_part_f32(*v);
        }
        right.run_f32_output(&activation, &mut output, right_bias.as_deref());
        output
    });
    Some(Tensor::from_f32_values(result, shape))
}
struct CacheSlot<T>(RefCell<Option<(Tensor, u64, Arc<T>)>>);
impl<T> Default for CacheSlot<T> {
    fn default() -> Self {
        Self(RefCell::new(None))
    }
}
impl fmt::Debug for WeightCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightCache").finish_non_exhaustive()
    }
}
impl<T> CacheSlot<T> {
    fn packed(&self, weight: &Tensor, build: impl FnOnce() -> T) -> Arc<T> {
        let mut cell = self.0.borrow_mut();
        if let Some((source, version, packed)) = cell.as_ref()
            && source.id() == weight.id()
            && *version == weight.version()
        {
            return Arc::clone(packed);
        }
        let packed = Arc::new(build());
        *cell = Some((weight.clone(), weight.version(), Arc::clone(&packed)));
        packed
    }
}

impl CacheSlot<Packed> {
    fn weight(&self, weight: &Tensor, k: usize, n: usize) -> Arc<Packed> {
        if let Some((source, version, packed)) = self.0.borrow_mut().as_mut()
            && source.id() == weight.id()
        {
            if *version == weight.version() {
                return Arc::clone(packed);
            }
            // An optimizer update usually invalidates the values but leaves
            // the panel layout unchanged. Refill the existing allocation.
            if let Some(p) = Arc::get_mut(packed)
                && (p.inputs, p.outputs) == (k, n)
            {
                if weight.dtype() == DType::F32 {
                    weight.with_f32_data(|w| p.refill(w));
                } else {
                    weight.with_f64_data(|w| p.refill(w));
                }
                *version = weight.version();
                return Arc::clone(packed);
            }
        }
        self.packed(weight, || Packed::weight(weight, k, n))
    }
}

fn backward_input<T: Copy + Into<f64>>(
    g: &[f64],
    w: &[T],
    rows: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let mut dx = vec![0.; rows * k];
    if use_gradient_panels::<T>(rows, k, n) {
        Packed::from_rows(w, n, k).run(g, &mut dx, false);
        return dx;
    }
    for (row, upstream) in dx.chunks_exact_mut(k).zip(g.chunks_exact(n)) {
        for (&v, weights) in upstream.iter().zip(w.chunks_exact(k)) {
            for (out, &a) in row.iter_mut().zip(weights) {
                *out += v * a.into();
            }
        }
    }
    dx
}

fn backward_weight<T: Copy + Into<f64>>(g: &[f64], x: &[T], k: usize, n: usize) -> Vec<f64> {
    if x.len() == k {
        let mut dw = Vec::with_capacity(n * k);
        for &a in g {
            dw.extend(x.iter().map(|&b| 0.0 + a * b.into()));
        }
        return dw;
    }
    let (mut x, mut g) = (x, g);
    let rows = x.len() / k;
    if n >= 64 && use_panels(rows, k, n) {
        let (mut prefix, mut suffix) = zero_row_edges(g, n);
        if prefix + suffix < 4 {
            (prefix, suffix) = zero_row_edges(x, k);
        }
        // A removed row contributes exactly zero for finite operands. Retain
        // the original nonfinite arithmetic, and avoid shrinking a dense
        // contraction below the size where its packed kernel pays off.
        let remaining = rows - prefix - suffix;
        if prefix + suffix >= 4
            && (remaining == 0 || use_panels(remaining, k, n))
            && all_finite(x)
            && all_finite(g)
        {
            if remaining == 0 {
                return vec![0.; k * n];
            }
            x = &x[prefix * k..(rows - suffix) * k];
            g = &g[prefix * n..(rows - suffix) * n];
        }
    }
    let rows = x.len() / k;
    // ReLU and masks often remove half of the upstream contributions. Compact
    // each channel in batch order, then update each output vector with four
    // active rows per memory pass. Nonfinite inputs require the dense product
    // because zero times infinity or NaN is observable.
    let packed = use_gradient_panels::<T>(rows, k, n);
    let zero_percent = if packed { sampled_zero_percent(g) } else { 0 };
    if zero_percent >= 44 && x.iter().all(|&v| v.into().is_finite()) {
        let mut dw = vec![0.; n * k];
        if zero_percent >= 80 {
            // With very few active rows, branching directly costs less than
            // writing a compacted index for every sample.
            for (j, dst) in dw.chunks_exact_mut(k).enumerate() {
                for (up, input) in g.chunks_exact(n).zip(x.chunks_exact(k)) {
                    let v = up[j];
                    if v != 0.0 {
                        for (sum, &a) in dst.iter_mut().zip(input) {
                            *sum += v * a.into();
                        }
                    }
                }
            }
            return dw;
        }
        let mut active = vec![(0.0, &x[..k]); rows];
        for (j, dst) in dw.chunks_exact_mut(k).enumerate() {
            let mut count = 0;
            for (up, row) in g.chunks_exact(n).zip(x.chunks_exact(k)) {
                active[count] = (up[j], row);
                count += usize::from(up[j] != 0.0);
            }
            let (groups, last) = active[..count].as_chunks::<4>();
            for &[(a, first), (b, second), (c, third), (d, fourth)] in groups {
                for ((((sum, &w), &x), &y), &z) in
                    dst.iter_mut().zip(first).zip(second).zip(third).zip(fourth)
                {
                    *sum += a * w.into();
                    *sum += b * x.into();
                    *sum += c * y.into();
                    *sum += d * z.into();
                }
            }
            for &(a, row) in last {
                for (sum, &v) in dst.iter_mut().zip(row) {
                    *sum += a * v.into();
                }
            }
        }
        return dw;
    }
    let team = workers::count(n, rows, k);
    if team > 1 && !cfg!(target_feature = "avx") && packed {
        let packed = Packed::from_rows(x, rows, k);
        let g = g.to_vec();
        return workers::collect(n, k, TILE_ROWS, team, move |range| {
            let mut dw = vec![0.; range.len() * k];
            packed.transposed_rows(&g, n, range.start, &mut dw);
            dw
        });
    }
    let mut dw = vec![0.; k * n];
    if packed {
        Packed::from_rows(x, rows, k).run_transposed(g, &mut dw);
        return dw;
    }
    for (input, upstream) in x.chunks_exact(k).zip(g.chunks_exact(n)) {
        for (&v, weights) in upstream.iter().zip(dw.chunks_exact_mut(k)) {
            for (out, &a) in weights.iter_mut().zip(input) {
                *out += v * a.into();
            }
        }
    }
    dw
}

fn sampled_zero_percent<T: Copy + Into<f64>>(g: &[T]) -> usize {
    // Inspect small contiguous runs distributed through the batch. Sampling
    // affects only the choice of equivalent contraction kernels.
    let mut zeros = 0;
    let mut total = 0;
    for part in g.chunks(g.len().div_ceil(8)) {
        let sample = &part[..part.len().min(16)];
        zeros += sample.iter().filter(|&&v| v.into() == 0.0).count();
        total += sample.len();
    }
    zeros * 100 / total
}

pub(super) fn use_panels(rows: usize, k: usize, n: usize) -> bool {
    rows >= LANES && k >= LANES && n >= LANES && rows.saturating_mul(k).saturating_mul(n) >= 262_144
}

// For moderate affine maps the F32 output kernel avoids widening the entire
// input and re-reading an intermediate F64 result just to apply the bias.
fn use_affine_panels(rows: usize, k: usize, n: usize) -> bool {
    use_panels(rows, k, n)
        || (rows >= 16 && k >= 16 && n >= 16 && rows.saturating_mul(k).saturating_mul(n) >= 32_768)
}

fn use_gradient_panels<T>(rows: usize, k: usize, n: usize) -> bool {
    // Widening and packing an F32 operand costs more for small adjoints.
    if size_of::<T>() == size_of::<f64>() {
        use_affine_panels(rows, k, n)
    } else {
        use_panels(rows, k, n)
    }
}

// A single training sample needs one dot per output channel. Interleave eight
// independent accumulators so the next multiply need not wait for the previous
// channel's partial sum. Per-channel input order stays unchanged.
fn matrix_vector<A: Copy + Default, W: Copy>(
    x: &[A],
    weights: &[W],
    output: &mut [A],
    mac: impl Fn(A, A, W) -> A,
) {
    const CHANNELS: usize = 8;
    let k = x.len();
    let mut blocks = weights.chunks_exact(CHANNELS * k);
    let (destinations, tail) = output.as_chunks_mut::<CHANNELS>();
    for (block, dst) in blocks.by_ref().zip(destinations) {
        let rows: [&[W]; CHANNELS] = array::from_fn(|i| &block[i * k..(i + 1) * k]);
        let mut sums = [A::default(); CHANNELS];
        for (p, &a) in x.iter().enumerate() {
            for (sum, row) in sums.iter_mut().zip(&rows) {
                *sum = mac(*sum, a, row[p]);
            }
        }
        dst.copy_from_slice(&sums);
    }
    for (dst, row) in tail.iter_mut().zip(blocks.remainder().chunks_exact(k)) {
        *dst = x
            .iter()
            .zip(row)
            .fold(A::default(), |s, (&a, &b)| mac(s, a, b));
    }
}

// Consecutive blocks make the per-channel bounds check independent of the
// inner dot and retain the multiply / add order for each feature.
fn matrix_vector_f32(x: &[f64], weights: &[f32], output: &mut [f64]) {
    const CHANNELS: usize = 8;
    const BLOCK: usize = 4;
    if x.len() < 64
        || output.len() < 32
        || !x.len().is_multiple_of(BLOCK)
        || !output.len().is_multiple_of(CHANNELS)
    {
        return matrix_vector(x, weights, output, |s, a, b| s + a * f64::from(b));
    }
    let k = x.len();
    for (dst, group) in output
        .as_chunks_mut::<CHANNELS>()
        .0
        .iter_mut()
        .zip(weights.chunks_exact(CHANNELS * k))
    {
        let rows: [&[[f32; BLOCK]]; CHANNELS] =
            array::from_fn(|r| group[r * k..(r + 1) * k].as_chunks::<BLOCK>().0);
        let mut sums = [0.; CHANNELS];
        for (p, values) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
            for (sum, row) in sums.iter_mut().zip(&rows) {
                for (&a, &b) in values.iter().zip(&row[p]) {
                    *sum += a * f64::from(b);
                }
            }
        }
        *dst = sums;
    }
}

/// Both callers validate equal F32/F64 operands and positive feature sizes.
pub(crate) fn affine(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    cache: Option<&WeightCache>,
) -> Result<Tensor> {
    let ws = weight.shape_ref();
    let (n, k) = (ws[0], ws[1]);
    let rows = input.numel() / k;
    let count = rows
        .checked_mul(n)
        .filter(|&c| c <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| Error::InvalidShape("linear output size overflows".into()))?;
    let mut shape = input.shape();
    *shape.last_mut().expect("validated final input dimension") = n;
    let tracked = is_grad_enabled()
        && (input.requires_grad()
            || weight.requires_grad()
            || bias.is_some_and(Tensor::requires_grad));
    // A tracked input can still reuse a frozen projection. Batched trainable
    // leaves are reusable between accumulation steps until their version changes.
    let cache = cache.filter(|_| weight.is_leaf() && (!tracked || rows > 1));
    let single =
        input.dtype() == DType::F32 && super::linear_precision() == super::LinearPrecision::Float32;
    let result = if single {
        Tensor::from_f32_values(
            single::forward(input, weight, bias, cache, k, n, count),
            shape,
        )?
    } else if input.dtype() == DType::F32 && use_affine_panels(rows, k, n) {
        let packed = match cache {
            Some(cache) => cache.wide.weight(weight, k, n),
            None => Arc::new(Packed::weight(weight, k, n)),
        };
        let baseline = workers::count(rows, k, n);
        let candidate = workers::forward_count(rows, k, n, tracked);
        // A smaller block can lose the sparse kernel. Avoid gathering a
        // strided input just to sample it.
        let team = if candidate > baseline
            && input.with_contiguous_f32(|x| sampled_zero_percent(x) < 80) == Some(true)
        {
            candidate
        } else {
            baseline
        };
        let out = if team > 1 {
            let input = input.with_f32_data(<[f32]>::to_vec);
            let bias = bias.map(|b| b.with_f32_data(<[f32]>::to_vec));
            workers::collect(rows, n, F32_TILE_ROWS, team, move |range| {
                let mut out = vec![0.; range.len() * n];
                packed.run_f32_output(
                    &input[range.start * k..range.end * k],
                    &mut out,
                    bias.as_deref(),
                );
                out
            })
        } else {
            let mut out = vec![0.; count];
            input.with_f32_data(|x| match bias {
                Some(b) => b.with_f32_data(|b| packed.run_f32_output(x, &mut out, Some(b))),
                None => packed.run_f32_output(x, &mut out, None),
            });
            out
        };
        Tensor::from_f32_values(out, shape)?
    } else {
        let mut out = vec![0.; count];
        if count != 0 {
            let f32_product = input.dtype() == DType::F32;
            input.with_f64_data(|x| {
                if let Some(cache) = cache {
                    cache
                        .wide
                        .weight(weight, k, n)
                        .run(x, &mut out, f32_product);
                } else if rows == 1 && f32_product {
                    weight.with_f32_data(|raw| {
                        matrix_vector_f32(x, raw, &mut out);
                    });
                } else if rows == 1 {
                    weight.with_f64_data(|raw| {
                        matrix_vector(x, raw, &mut out, |s, a, b| s + a * b);
                    });
                } else {
                    Packed::weight(weight, k, n).run(x, &mut out, f32_product);
                }
            });
        }
        if let Some(bias) = bias
            && input.dtype() == DType::F32
        {
            // Round the dot product to F32 before bias addition. Construct the
            // final typed buffer directly, including when the bias is strided.
            let typed = bias.with_f32_data(|b| {
                let mut values = Vec::with_capacity(count);
                for row in out.chunks_exact(n) {
                    values.extend(row.iter().zip(b).map(|(&v, &b)| v as f32 + b));
                }
                values
            });
            Tensor::from_f32_values(typed, shape)?
        } else {
            if let Some(bias) = bias {
                bias.with_f64_data(|b| {
                    for row in out.chunks_exact_mut(n) {
                        for (v, &add) in row.iter_mut().zip(b) {
                            *v += add;
                        }
                    }
                });
            }
            Tensor::new_with_dtype(out, shape, input.dtype())?
        }
    };
    if !tracked {
        return Ok(result);
    }
    let x = input.clone();
    let w = weight.clone();
    let b = bias.cloned();
    let graph_x = x.clone();
    let graph_w = w.clone();
    let has_bias = bias.is_some();
    let mut parents = vec![x.clone(), w.clone()];
    parents.extend(b.iter().cloned());
    Ok(result.with_optional_vjp(
        parents,
        move |g| {
            if single {
                return Ok(single::backward(g, &x, &w, b.as_ref(), k, n));
            }
            let dx = x.requires_grad().then(|| match w.dtype() {
                DType::F32 => w.with_f32_data(|v| backward_input(g, v, rows, k, n)),
                _ => w.with_f64_data(|v| backward_input(g, v, rows, k, n)),
            });
            let dw = w.requires_grad().then(|| match x.dtype() {
                DType::F32 => x.with_f32_data(|v| backward_weight(g, v, k, n)),
                _ => x.with_f64_data(|v| backward_weight(g, v, k, n)),
            });
            let mut v = vec![dx, dw];
            if let Some(b) = &b {
                v.push(b.requires_grad().then(|| {
                    let mut db = vec![0.; n];
                    for row in g.chunks_exact(n) {
                        for (out, &a) in db.iter_mut().zip(row) {
                            *out += a;
                        }
                    }
                    db
                }));
            }
            Ok(v)
        },
        move |g| {
            if single {
                return single::graph_vjp(g, &graph_x, &graph_w, has_bias);
            }
            let g = g.reshape(&[rows, n])?;
            let dx = g.matmul(&graph_w)?.reshape(graph_x.shape_ref())?;
            let dw = g.transpose(0, 1)?.matmul(&graph_x.reshape(&[rows, k])?)?;
            let mut v = vec![Some(dx), Some(dw)];
            if has_bias {
                v.push(Some(g.sum_axis(0, false)?));
            }
            Ok(v)
        },
    ))
}
