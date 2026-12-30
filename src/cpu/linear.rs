//! CPU affine map over the final dimension. Each lane accumulates one output in
//! input-feature order, so vectorization across lanes preserves dot-product order.
use crate::{DType, Error, Result, Tensor, is_grad_enabled, tensor::JoinGradients};
use std::{
    array,
    cell::{Cell, RefCell},
    fmt,
    sync::{Arc, OnceLock},
};
mod single;
pub(crate) use single::{matmul_vjp, tensor_vjp};
pub(crate) mod workers;

// Both the 4x4 SSE2 tile and the 4x8 AVX tile use eight vector accumulators.
// On SSE2, four rows reuse each RHS load twice as often as a 2x8 tile, and
// a 512-element reduction streams a 16 KiB RHS panel instead of 32 KiB.
const LANES: usize = if cfg!(target_feature = "avx") { 8 } else { 4 };
const TILE_ROWS: usize = 4;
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

// On SSE2 the separate kernel keeps the eight accumulators in registers
// instead of spilling them into the surrounding packing and store loops.
#[cfg_attr(target_feature = "avx", inline(always))]
#[cfg_attr(not(target_feature = "avx"), inline(never))]
fn panel_product<const R: usize, const EXACT_FMA: bool>(
    left: &[[f64; R]],
    panel: &[[f64; LANES]],
) -> [[f64; LANES]; R] {
    panel_accumulate::<R, EXACT_FMA>(left, panel, [[0.0; LANES]; R])
}

#[inline(always)]
fn panel_accumulate<const R: usize, const EXACT_FMA: bool>(
    left: &[[f64; R]],
    panel: &[[f64; LANES]],
    mut sums: [[f64; LANES]; R],
) -> [[f64; LANES]; R] {
    debug_assert_eq!(left.len(), panel.len());
    if cfg!(all(target_arch = "x86_64", not(target_feature = "avx"))) && R == 4 {
        // Pair consecutive K steps to overlap loads while preserving the
        // reduction order. Wider unrolling can spill or scalarize the
        // eight SSE2 accumulators at release opt-level 3.
        let (xs, x_tail) = left.as_chunks::<2>();
        let (ws, w_tail) = panel.as_chunks::<2>();
        for (x, w) in xs.iter().zip(ws) {
            sums = panel_steps::<R, EXACT_FMA>(x, w, sums);
        }
        panel_steps::<R, EXACT_FMA>(x_tail, w_tail, sums)
    } else {
        panel_steps::<R, EXACT_FMA>(left, panel, sums)
    }
}

#[inline(always)]
fn panel_steps<const R: usize, const EXACT_FMA: bool>(
    left: &[[f64; R]],
    panel: &[[f64; LANES]],
    mut sums: [[f64; LANES]; R],
) -> [[f64; LANES]; R] {
    // Keep fixed array extents visible to LLVM even with LTO disabled.
    for p in 0..left.len().min(panel.len()) {
        for i in 0..R {
            for j in 0..LANES {
                sums[i][j] = accumulate::<EXACT_FMA>(sums[i][j], left[p][i], panel[p][j]);
            }
        }
    }
    sums
}

// A packed panel row streams through the cache once for several register
// tiles. Keep the full K dimension intact so every dot retains its order.
fn block_panels(k: usize, n: usize) -> bool {
    // Start sharing panels once the RHS outgrows the local cache.
    if cfg!(target_feature = "fma") {
        (256..=2048).contains(&k) && n >= 256 && k * n >= 131_072
    } else {
        (128..=2048).contains(&k) && n >= 96 && k * n >= 32_768
    }
}

// Pack consecutive or transposed rows in reduction order. In a partial
// tile, callers only store the rows that were actually packed.
#[inline]
fn pack_left<A: Copy + Into<T>, T, const R: usize>(
    x: &[A],
    tile: &mut [[T; R]],
    start: usize,
    count: usize,
    transposed_stride: Option<usize>,
) {
    if let Some(stride) = transposed_stride {
        let source = tile.iter_mut().zip(x.chunks_exact(stride));
        if count == R {
            for (dst, src) in source {
                let part: &[A; R] = src[start..start + R].try_into().unwrap();
                *dst = part.map(Into::into);
            }
        } else {
            for (dst, src) in source {
                for (a, &v) in dst.iter_mut().zip(&src[start..start + count]) {
                    *a = v.into();
                }
            }
        }
    } else {
        let k = tile.len();
        for (i, row) in x[start * k..(start + count) * k]
            .chunks_exact(k)
            .enumerate()
        {
            for (value, &v) in tile.iter_mut().zip(row) {
                value[i] = v.into();
            }
        }
    }
}

// A dense worker packs many consecutive row ranges. Keep one small
// workspace per precision on that worker, never references to tensors.
trait PanelElement: Copy + Default + 'static {
    fn workspace() -> &'static std::thread::LocalKey<Cell<Vec<Self>>>;
}

impl PanelElement for f64 {
    fn workspace() -> &'static std::thread::LocalKey<Cell<Vec<Self>>> {
        thread_local! { static LEFT: Cell<Vec<f64>> = const { Cell::new(Vec::new()) }; }
        &LEFT
    }
}

impl PanelElement for f32 {
    fn workspace() -> &'static std::thread::LocalKey<Cell<Vec<Self>>> {
        thread_local! { static LEFT: Cell<Vec<f32>> = const { Cell::new(Vec::new()) }; }
        &LEFT
    }
}

fn blocked<A: Copy + Into<T>, T: PanelElement, U, const R: usize, const L: usize>(
    x: &[A],
    panels: (&[[T; L]], &[[T; L]]),
    out: &mut [U],
    [k, n]: [usize; 2],
    transposed: Option<(usize, usize)>,
    product: impl Fn(&[[T; R]], &[[T; L]]) -> [[T; L]; R],
    store: impl Fn(&mut [U], [T; L], usize),
) {
    if out.is_empty() {
        return;
    }
    let (bytes, limit) = if size_of::<T>() == 4 {
        (512 * 1024, 12)
    } else {
        (256 * 1024, 8)
    };
    let block = (bytes / (size_of::<T>() * R * k))
        .clamp(1, limit)
        .min((out.len() / n).div_ceil(R));
    let mut storage = T::workspace().take();
    let len = block * k * R;
    if storage.len() < len {
        storage.reserve_exact(len - storage.len());
        storage.resize(len, T::default());
    }
    let left = storage[..len].as_chunks_mut::<R>().0;
    for (part, dest) in out.chunks_mut(block * R * n).enumerate() {
        let rows = dest.len() / n;
        let tiles = &mut left[..rows.div_ceil(R) * k];
        for (i, tile) in tiles.chunks_exact_mut(k).enumerate() {
            let first = (part * block + i) * R;
            let count = R.min(rows - i * R);
            let start = first + transposed.map_or(0, |(offset, _)| offset);
            pack_left(x, tile, start, count, transposed.map(|(_, stride)| stride));
        }
        let (full, tail) = panels;
        for (j, panel) in full.chunks_exact(k).chain(tail.chunks_exact(k)).enumerate() {
            let start = j * L;
            let end = (start + L).min(n);
            for (tile, rows) in tiles.chunks_exact(k).zip(dest.chunks_mut(R * n)) {
                let sums = product(tile, panel);
                for (row, sum) in rows.chunks_exact_mut(n).zip(sums) {
                    store(&mut row[start..end], sum, start);
                }
            }
        }
    }
    if storage.capacity() <= (64 << 10) / size_of::<T>() {
        T::workspace().set(storage);
    }
}

pub(super) enum MatmulPanel {
    Wide(Packed),
    Single(single::Packed),
}

impl MatmulPanel {
    pub(super) fn new(rhs: &[f32], k: usize, n: usize, single: bool) -> Self {
        if single {
            Self::Single(single::Packed::pack::<false>(rhs, k, n))
        } else {
            Self::Wide(Packed::from_rows(rhs, k, n))
        }
    }

    pub(super) fn refill(&mut self, rhs: &[f32]) {
        match self {
            Self::Single(p) => p.refill::<false>(rhs),
            Self::Wide(p) => p.refill_rows(rhs),
        }
    }

    pub(super) fn apply(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Single(p) => p.run(x, out),
            Self::Wide(p) => p.run_f32_output(x, out, None),
        }
    }

    pub(super) fn uncached_single(rhs: &[f32], k: usize, n: usize, x: &[f32], out: &mut [f32]) {
        single::Packed::with_rows(rhs, k, n, |p| p.run(x, out));
    }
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

thread_local! {
    static GRAD_PANEL: Cell<Vec<[f64; LANES]>> = const { Cell::new(Vec::new()) };
}

// Copy contiguous lane groups for a row-major RHS, or transpose a small
// block of weight rows into the packed panel.
fn pack_row_panels<T: Copy + Into<U>, U: Copy, const L: usize>(
    rhs: &[T],
    outputs: usize,
    full: usize,
    packed: &mut Vec<[U; L]>,
) {
    for column in (0..full).step_by(L) {
        packed.extend(rhs.chunks_exact(outputs).map(|row| {
            let values: &[T; L] = row[column..column + L].try_into().expect("full panel");
            array::from_fn(|i| values[i].into())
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
    // Four source rows can be transposed directly in a single streaming
    // loop. Wider panels benefit from proving bounds once per input block.
    let blocked = if L <= 4 { 0 } else { inputs / BLOCK * BLOCK };
    for block in weights[..full * inputs].chunks_exact(L * inputs) {
        let rows: [&[T]; L] = array::from_fn(|r| &block[r * inputs..(r + 1) * inputs]);
        for start in (0..blocked).step_by(BLOCK) {
            let chunk: [&[T; BLOCK]; L] = array::from_fn(|r| {
                rows[r][start..start + BLOCK]
                    .try_into()
                    .expect("full block")
            });
            packed.extend((0..BLOCK).map(|p| array::from_fn(|r| chunk[r][p].into())));
        }
        packed.extend((blocked..inputs).map(|p| array::from_fn(|r| rows[r][p].into())));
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
        let mut p = Self::empty(inputs, outputs);
        p.refill_rows(rhs);
        p
    }

    pub(super) fn refill_rows<T: Copy + Into<f64>>(&mut self, rhs: &[T]) {
        self.finite.take();
        self.tail.clear();
        let (inputs, outputs) = (self.inputs, self.outputs);
        let full = outputs / LANES * LANES;
        // Refill neighbouring panels together so each input cache line is
        // consumed in one pass. Only use already initialized storage: zeroing
        // a fresh buffer costs more than the locality gain.
        if inputs >= 256
            && outputs >= 4 * LANES
            && rhs.len() >= 65_536
            && outputs.is_multiple_of(4 * LANES)
            && self.panels.len() >= rhs.len() / LANES
        {
            self.panels.truncate(rhs.len() / LANES);
            for (group, block) in self.panels.chunks_exact_mut(4 * inputs).enumerate() {
                let (a, rest) = block.split_at_mut(inputs);
                let (b, rest) = rest.split_at_mut(inputs);
                let (c, d) = rest.split_at_mut(inputs);
                let col = group * 4 * LANES;
                for (row, (((a, b), c), d)) in rhs
                    .chunks_exact(outputs)
                    .zip(a.iter_mut().zip(b).zip(c).zip(d))
                {
                    let src = row[col..col + 4 * LANES].as_chunks::<LANES>().0;
                    *a = src[0].map(Into::into);
                    *b = src[1].map(Into::into);
                    *c = src[2].map(Into::into);
                    *d = src[3].map(Into::into);
                }
            }
            return;
        }
        self.panels.clear();
        pack_row_panels(rhs, outputs, full, &mut self.panels);
        if outputs < LANES {
            for c in 0..outputs {
                self.tail
                    .extend(rhs.chunks_exact(outputs).map(|row| row[c].into()));
            }
        } else if full < outputs {
            self.tail.reserve(inputs * LANES);
            for row in rhs.chunks_exact(outputs) {
                let mut lanes = [0.; LANES];
                for (dst, &v) in lanes.iter_mut().zip(&row[full..]) {
                    *dst = v.into();
                }
                self.tail.extend(lanes);
            }
        }
    }

    // Reuse storage only. A new contraction must refill every panel.
    pub(super) fn scratch(inputs: usize, outputs: usize) -> Self {
        Self::with_panels(inputs, outputs, GRAD_PANEL.take())
    }

    fn gradient<T: Copy + Into<f64>>(rhs: &[T], inputs: usize, outputs: usize) -> Self {
        let mut packed = Self::scratch(inputs, outputs);
        packed.refill_rows(rhs);
        packed
    }

    pub(super) fn recycle_gradient(self) {
        if self.panels.capacity() <= (4 << 20) / size_of::<[f64; LANES]>() {
            GRAD_PANEL.set(self.panels);
        }
    }
    fn weight(weight: &Tensor, inputs: usize, outputs: usize) -> Self {
        weight
            .with_contiguous_f32(|raw| Self::new(raw, inputs, outputs))
            .unwrap_or_else(|| weight.with_f64_data(|raw| Self::new(raw, inputs, outputs)))
    }

    fn empty(inputs: usize, outputs: usize) -> Self {
        Self::with_panels(inputs, outputs, Vec::new())
    }

    fn with_panels(inputs: usize, outputs: usize, mut panels: Vec<[f64; LANES]>) -> Self {
        panels.reserve_exact((outputs / LANES * inputs).saturating_sub(panels.len()));
        Self {
            panels,
            tail: Vec::new(),
            inputs,
            outputs,
            finite: OnceLock::new(),
        }
    }

    pub(super) fn new<T: Copy + Into<f64>>(raw: &[T], inputs: usize, outputs: usize) -> Self {
        let mut packed = Self::empty(inputs, outputs);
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

    pub(super) fn refill<T: Copy + Into<f64>>(&mut self, raw: &[T]) {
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
                for i in 0..ROWS {
                    let a = inputs[i][p];
                    for j in 0..LANES {
                        sums[i][j] = accumulate::<EXACT_FMA>(sums[i][j], a, weights[j]);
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
        if block_panels(self.inputs, self.outputs) && y.len() / self.outputs >= R {
            return self.blocked_rows::<_, R, EXACT_FMA>(x, y, None);
        }
        let pack_left = R >= 2 && self.outputs >= 64 && y.len() / self.outputs >= R;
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
                    self.packed_tile::<R, EXACT_FMA, false>(&left, output);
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

    // dX, dW and F64 forwards can use the same cache traversal. The weight
    // adjoint reads successive columns of the upstream gradient directly.
    fn blocked_rows<A: Copy + Into<f64>, const R: usize, const EXACT_FMA: bool>(
        &self,
        x: &[A],
        out: &mut [f64],
        transposed: Option<(usize, usize)>,
    ) {
        blocked(
            x,
            (&self.panels, self.tail.as_chunks::<LANES>().0),
            out,
            [self.inputs, self.outputs],
            transposed,
            panel_product::<R, EXACT_FMA>,
            |dst, sum, _| dst.copy_from_slice(&sum[..dst.len()]),
        );
    }

    fn packed_tile<const R: usize, const EXACT_FMA: bool, const ADD: bool>(
        &self,
        left: &[[f64; R]],
        output: &mut [f64],
    ) {
        for (j, panel) in self
            .panels
            .chunks_exact(self.inputs)
            .chain(self.tail.as_chunks::<LANES>().0.chunks_exact(self.inputs))
            .enumerate()
        {
            let start = j * LANES;
            let width = LANES.min(self.outputs - start);
            let mut sums = [[0.; LANES]; R];
            // Shared gradients continue the previous batch's ordered sum.
            if ADD {
                for (sum, row) in sums.iter_mut().zip(output.chunks_exact(self.outputs)) {
                    sum[..width].copy_from_slice(&row[start..start + width]);
                }
            }
            let sums = panel_accumulate::<R, EXACT_FMA>(left, panel, sums);
            for (row, sum) in output.chunks_exact_mut(self.outputs).zip(sums) {
                if width == LANES {
                    row[start..start + LANES].copy_from_slice(&sum);
                } else {
                    row[start..].copy_from_slice(&sum[..width]);
                }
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
    pub(super) fn run_f32_output(&self, x: &[f32], out: &mut [f32], bias: Option<&[f32]>) {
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
        let threshold = if cfg!(target_feature = "avx") { 88 } else { 72 };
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
                    for j in 0..LANES {
                        sums[j] += v * panel[i][j];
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

    // For long reductions, reuse each 8 KiB panel segment across four
    // six-row register tiles, carrying unrounded sums between segments.
    fn wide_fma(&self, x: &[f32], out: &mut [f32], bias: Option<&[f32]>) {
        let (k, n) = (self.inputs, self.outputs);
        panel_groups(out, k, n, 6, 4_194_304, |first, group| {
            const B: usize = 4;
            const STEP: usize = 128;
            let mut left = vec![[0.; 6]; k * B];
            for (input, output) in x[first * k..]
                .chunks(k * B * 6)
                .zip(group.chunks_mut(n * B * 6))
            {
                let count = (output.len() / n).div_ceil(6);
                let left = &mut left[..k * count];
                for (tile, rows) in left.chunks_exact_mut(k).zip(input.chunks(6 * k)) {
                    for (j, row) in rows.chunks_exact(k).enumerate() {
                        for (dst, &v) in tile.iter_mut().zip(row) {
                            dst[j] = f64::from(v);
                        }
                    }
                }
                for (j, panel) in self
                    .panels
                    .chunks_exact(k)
                    .chain(self.tail.as_chunks::<LANES>().0.chunks_exact(k))
                    .enumerate()
                {
                    let mut sums = [[[0.; LANES]; 6]; B];
                    for (z, weights) in panel.chunks(STEP).enumerate() {
                        for (tile, buf) in left.chunks_exact(k).zip(&mut sums) {
                            let start = z * STEP;
                            let tile = &tile[start..start + weights.len()];
                            let mut sum = *buf;
                            for p in 0..weights.len().min(tile.len()) {
                                for a in 0..6 {
                                    for b in 0..LANES {
                                        sum[a][b] = tile[p][a].mul_add(weights[p][b], sum[a][b]);
                                    }
                                }
                            }
                            *buf = sum;
                        }
                    }
                    for (sum, rows) in sums.into_iter().zip(output.chunks_mut(n * 6)) {
                        for (row, sum) in rows.chunks_exact_mut(n).zip(sum) {
                            let start = j * LANES;
                            let rounded = sum.map(|s| s as f32);
                            let dst = &mut row[start..(start + LANES).min(n)];
                            if let Some(b) = bias {
                                for ((v, a), &offset) in
                                    dst.iter_mut().zip(rounded).zip(&b[start..])
                                {
                                    *v = a + offset;
                                }
                            } else {
                                dst.copy_from_slice(&rounded[..dst.len()]);
                            }
                        }
                    }
                }
            }
        });
    }

    fn f32_output_rows<const R: usize, const EXACT_FMA: bool>(
        &self,
        x: &[f32],
        out: &mut [f32],
        bias: Option<&[f32]>,
    ) {
        if EXACT_FMA
            && (768..=2048).contains(&self.inputs)
            && self.outputs >= 256
            && self.inputs * self.outputs >= 524_288
            && super::num_threads() >= 4
        {
            return self.wide_fma(x, out, bias);
        }
        // Balance medium panels dynamically. Extra splits on larger weights
        // force workers to stream the full RHS too often.
        let schedule = if (!cfg!(target_feature = "avx")
            && out.len().saturating_mul(self.inputs) >= PANEL_WORK)
            || (262_144..524_288).contains(&(self.inputs * self.outputs))
        {
            panel_groups
        } else {
            row_groups
        };
        schedule(
            out,
            self.inputs,
            self.outputs,
            R,
            4_194_304,
            |first, group: &mut [f32]| {
                if block_panels(self.inputs, self.outputs) {
                    return blocked(
                        &x[first * self.inputs..],
                        (&self.panels, self.tail.as_chunks::<LANES>().0),
                        group,
                        [self.inputs, self.outputs],
                        None,
                        panel_product::<R, EXACT_FMA>,
                        |dst, sum, start| {
                            let rounded = sum.map(|v| v as f32);
                            if let Some(b) = bias {
                                for ((v, a), &offset) in
                                    dst.iter_mut().zip(rounded).zip(&b[start..])
                                {
                                    *v = a + offset;
                                }
                            } else {
                                dst.copy_from_slice(&rounded[..dst.len()]);
                            }
                        },
                    );
                }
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
                            let rounded: [f32; LANES] = array::from_fn(|j| sum[j] as f32);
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
    pub(super) fn run_transposed<T: Copy + Into<f64> + Sync>(
        &self,
        g: &[T],
        out: &mut [f64],
        exact_fma: bool,
    ) {
        let stride = out.len() / self.outputs;
        if exact_fma {
            row_groups(
                out,
                self.inputs,
                self.outputs,
                6,
                4_194_304,
                |first, out| {
                    self.gather_rows::<_, 6, true, false>(g, Some(stride), first, out);
                },
            );
        } else {
            self.row_groups(out, |first, out| {
                self.gather_rows::<_, TILE_ROWS, false, false>(g, Some(stride), first, out);
            });
        }
    }

    fn gather_rows<T: Copy + Into<f64>, const R: usize, const EXACT_FMA: bool, const ADD: bool>(
        &self,
        x: &[T],
        transposed_stride: Option<usize>,
        first: usize,
        out: &mut [f64],
    ) {
        debug_assert!(self.outputs >= LANES);
        let k = self.inputs;
        if !ADD && block_panels(k, self.outputs) && out.len() / self.outputs >= 2 * R {
            let source = if transposed_stride.is_some() {
                x
            } else {
                &x[first * k..]
            };
            return self.blocked_rows::<_, R, EXACT_FMA>(
                source,
                out,
                transposed_stride.map(|stride| (first, stride)),
            );
        }
        let mut left = vec![[0.; R]; k];
        for (i, rows) in out.chunks_mut(R * self.outputs).enumerate() {
            let start = first + i * R;
            let count = rows.len() / self.outputs;
            pack_left(x, &mut left, start, count, transposed_stride);
            self.packed_tile::<R, EXACT_FMA, ADD>(&left, rows);
        }
    }

    pub(super) fn add_product<T: Copy + Into<f64> + Sync>(
        &self,
        x: &[T],
        out: &mut [f64],
        transpose: bool,
    ) {
        let stride = transpose.then_some(out.len() / self.outputs);
        self.row_groups(out, |first, group| {
            self.gather_rows::<_, TILE_ROWS, false, true>(x, stride, first, group);
        });
    }

    fn row_groups(&self, out: &mut [f64], compute: impl Fn(usize, &mut [f64]) + Sync) {
        let schedule = if cfg!(target_feature = "avx") {
            row_groups
        } else {
            panel_groups
        };
        schedule(
            out,
            self.inputs,
            self.outputs,
            TILE_ROWS,
            if cfg!(target_feature = "avx") {
                4_194_304
            } else {
                2_097_152
            },
            compute,
        )
    }
}

// Minimum work for distributing multiple row ranges to each worker.
const PANEL_WORK: usize = 32 * 1024 * 1024;

// CPU cores may complete panels at very different rates. Only the work queue
// is shared. A worker owns complete rows and the full reduction dimension.
pub(super) fn panel_groups<T: Send>(
    out: &mut [T],
    inputs: usize,
    outputs: usize,
    tile: usize,
    per_worker: usize,
    compute: impl Fn(usize, &mut [T]) + Sync,
) {
    let work = out.len().saturating_mul(inputs);
    let rows = out.len() / outputs;
    if work < PANEL_WORK {
        return row_groups(out, inputs, outputs, tile, per_worker, compute);
    }
    // Starting another scoped worker is expensive on short products.
    // Scale past 16 in increments of 4 Mi multiply-adds per
    // additional worker. The caller's configured budget is still an upper bound.
    let team_limit = work.div_ceil(4 * 1024 * 1024).clamp(16, 32);
    let workers = (work / per_worker)
        .min(team_limit)
        .min(super::num_threads());
    if workers < 2 || rows < workers * 3 * tile {
        return row_groups(out, inputs, outputs, tile, per_worker, compute);
    }
    let jobs_per_worker = if inputs >= 1024 && outputs >= 1024 {
        2
    } else if team_limit == 16 || inputs.saturating_mul(outputs) < 131_072 {
        // More ranges help uneven row counts without splitting a dot product.
        6
    } else {
        4
    };
    let block = rows
        .div_ceil(workers * jobs_per_worker)
        .next_multiple_of(tile);
    schedule(
        workers,
        out.chunks_mut(block * outputs).enumerate(),
        |(i, chunk)| compute(i * block, chunk),
    );
}

// A single scoped team can consume different disjoint output slices. All
// borrows end when the final worker joins, without copying large operands.
fn schedule<T: Send>(
    workers: usize,
    jobs: impl Iterator<Item = T> + Send,
    compute: impl Fn(T) + Sync,
) {
    let jobs = std::sync::Mutex::new(jobs);
    let run = || {
        super::with_thread_budget(1, || {
            loop {
                let job = jobs.lock().unwrap().next();
                let Some(item) = job else { break };
                compute(item);
            }
        })
    };
    std::thread::scope(|scope| {
        for started in 1..workers {
            // Earlier workers can consume several ranges while the OS is
            // starting the team. Avoid spawning more workers for the last few ranges.
            if jobs
                .lock()
                .unwrap()
                .size_hint()
                .1
                .is_some_and(|n| n <= started)
            {
                break;
            }
            scope.spawn(run);
        }
        run();
    });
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
        let result = workers::WIDE.collect(rows, outputs, TILE_ROWS, team, move |range, output| {
            let mut activation = vec![0.; range.len() * hidden];
            left(
                &values[range.start * inputs..range.end * inputs],
                &mut activation,
            );
            for v in &mut activation {
                *v = crate::tensor::positive_part(*v);
            }
            right(&activation, output);
        });
        return Some(Tensor::new(result, shape));
    }
    let values = input.with_f32_data(<[f32]>::to_vec);
    let (left, left_bias) = first.prepare();
    let (right, right_bias) = second.prepare();
    let result =
        workers::SINGLE.collect(rows, outputs, F32_TILE_ROWS, team, move |range, output| {
            let mut activation = vec![0.; range.len() * hidden];
            left.run_f32_output(
                &values[range.start * inputs..range.end * inputs],
                &mut activation,
                left_bias.as_deref(),
            );
            for v in &mut activation {
                *v = crate::tensor::positive_part_f32(*v);
            }
            right.run_f32_output(&activation, output, right_bias.as_deref());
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

// Per caller, cache one input per dtype (1 MiB F32, 2 MiB F64) and one
// 2 MiB cotangent. These snapshots retain neither tensors nor graphs.
struct WorkerCopy<T> {
    source: Option<(u64, u64)>,
    values: Arc<Vec<T>>,
}
type WorkerSlot<T> = std::thread::LocalKey<RefCell<Option<WorkerCopy<T>>>>;

thread_local! {
    static INPUT_COPY: RefCell<Option<WorkerCopy<f32>>> = const { RefCell::new(None) };
    static WIDE_INPUT: RefCell<Option<WorkerCopy<f64>>> = const { RefCell::new(None) };
    static GRAD_COPY: RefCell<Option<WorkerCopy<f64>>> = const { RefCell::new(None) };
}

fn worker_copy<T: Copy + 'static>(
    storage: &'static WorkerSlot<T>,
    src: &[T],
    source: Option<(u64, u64)>,
) -> Arc<Vec<T>> {
    if !(16_384..=262_144).contains(&src.len()) {
        return Arc::new(src.to_vec());
    }
    storage.with_borrow_mut(|slot| {
        if let Some(last) = slot
            && last.values.len() == src.len()
        {
            // Only versioned input snapshots can skip the copy. A fresh
            // backward must replace all values even for the same seed slice.
            if source.is_some() && source == last.source {
                return Arc::clone(&last.values);
            }
            // An enclosing frame may still read the previous snapshot.
            if let Some(dst) = Arc::get_mut(&mut last.values) {
                dst.copy_from_slice(src);
                last.source = source;
                return Arc::clone(&last.values);
            }
        }
        let values = Arc::new(src.to_vec());
        *slot = Some(WorkerCopy {
            source,
            values: Arc::clone(&values),
        });
        values
    })
}

// Both contractions read the same upstream values within one backward.
#[derive(Default)]
struct Upstream(std::cell::OnceCell<Arc<Vec<f64>>>);

impl Upstream {
    fn share(&self, values: &[f64]) -> Arc<Vec<f64>> {
        self.0
            .get_or_init(|| worker_copy(&GRAD_COPY, values, None))
            .clone()
    }
}

// dX and dW use independent right operands. A reusable panel never owns
// an autograd node, and alias writes invalidate it via the storage version.
struct GradientSource {
    identity: u64,
    version: u64,
    panel: Arc<Packed>,
}

fn retained_gradient<T: Copy + Into<f64>>(
    source: &Tensor,
    data: &[T],
    inputs: usize,
    outputs: usize,
    weight: bool,
) -> Option<Arc<Packed>> {
    // Share 4 MiB across both operands. A padded weight can exceed half
    // this budget even when the input occupies only a small fraction.
    // Sliced batches cannot be identified by identity and version alone.
    const LIMIT: usize = (4 << 20) / size_of::<f64>();
    if data.len() != source.numel()
        || !(16_384..=LIMIT).contains(&(inputs.saturating_mul(outputs.next_multiple_of(LANES))))
    {
        return None;
    }
    thread_local! {
        static PANELS: RefCell<[Option<GradientSource>; 2]> = const { RefCell::new([None, None]) };
    }
    let index = usize::from(weight);
    let identity = source.cache_identity();
    let version = source.version();
    let entry = match PANELS.with_borrow_mut(|slots| slots[index].take()) {
        Some(mut old) if old.panel.inputs == inputs && old.panel.outputs == outputs => {
            if old.identity != identity || old.version != version {
                Arc::get_mut(&mut old.panel)?.refill_rows(data);
                old.identity = identity;
                old.version = version;
            }
            old
        }
        _ => GradientSource {
            identity,
            version,
            panel: Arc::new(Packed::from_rows(data, inputs, outputs)),
        },
    };
    let panel = Arc::clone(&entry.panel);
    PANELS.with_borrow_mut(|slots| {
        let capacity = |p: &Packed| p.panels.capacity() * LANES + p.tail.capacity();
        let used = capacity(&panel);
        if used <= LIMIT {
            let other = &mut slots[1 - index];
            if other
                .as_ref()
                .is_some_and(|p| capacity(&p.panel) > LIMIT - used)
            {
                *other = None;
            }
            slots[index] = Some(entry);
        }
    });
    Some(panel)
}

fn backward_input<T: Copy + Into<f64>>(
    g: &[f64],
    shared_g: &Upstream,
    w: &[T],
    rows: usize,
    k: usize,
    n: usize,
    source: &Tensor,
) -> Vec<f64> {
    if use_gradient_panels::<T>(rows, k, n) {
        let weights = retained_gradient(source, w, n, k, true)
            .unwrap_or_else(|| Arc::new(Packed::gradient(w, n, k)));
        let exact = exact_f32_gradient::<T>(g, k);
        let team = workers::wide_count(rows, n, k);
        let dx = if team > 1 && rows.min(k).min(n) >= 32 {
            let g = shared_g.share(g);
            let shared = Arc::clone(&weights);
            workers::WIDE.contract([rows, n, k], TILE_ROWS, team, move |range, dx| {
                shared.run(&g[range.start * n..range.end * n], dx, exact);
            })
        } else {
            let mut dx = vec![0.; rows * k];
            weights.run(g, &mut dx, exact);
            dx
        };
        if let Some(weights) = Arc::into_inner(weights) {
            weights.recycle_gradient();
        }
        return dx;
    }
    let mut dx = vec![0.; rows * k];
    for (row, upstream) in dx.chunks_exact_mut(k).zip(g.chunks_exact(n)) {
        for (&v, weights) in upstream.iter().zip(w.chunks_exact(k)) {
            for (out, &a) in row.iter_mut().zip(weights) {
                *out += v * a.into();
            }
        }
    }
    dx
}

// User-supplied gradients are F64 even for F32 tensors. Fuse only when
// every product is exact in F64, retaining the original summation order.
pub(super) fn exact_f32_gradient<T>(g: &[f64], width: usize) -> bool {
    if !cfg!(target_feature = "fma")
        || size_of::<T>() != size_of::<f32>()
        || width < 96
        || g.len().saturating_mul(width) < 1_048_576
    {
        return false;
    }
    let exact = |&v: &f64| v.is_finite() & (f64::from(v as f32) == v);
    let (chunks, tail) = g.as_chunks::<8>();
    chunks
        .iter()
        .all(|chunk| chunk.iter().fold(true, |ok, v| ok & exact(v)))
        && tail.iter().all(exact)
}

struct Frame {
    identity: u64,
    version: u64,
    packed: Option<Arc<Packed>>,
    values: Option<Arc<Vec<f32>>>,
}

thread_local! {
    static FRAME: RefCell<Option<Frame>> = const { RefCell::new(None) };
}

impl Frame {
    fn matches(&self, t: &Tensor) -> bool {
        self.identity == t.cache_identity() && self.version == t.version()
    }
}

fn worker_input(input: &Tensor) -> Arc<Vec<f32>> {
    let copy = || {
        input.with_f32_data(|src| {
            worker_copy(
                &INPUT_COPY,
                src,
                Some((input.cache_identity(), input.version())),
            )
        })
    };
    FRAME.with_borrow_mut(|frame| match frame {
        Some(f) if f.matches(input) => Arc::clone(f.values.get_or_insert_with(copy)),
        _ => copy(),
    })
}

// Train and probe reuse the same immutable input, while weights change.
#[doc(hidden)]
pub fn cache_online_input(input: &Tensor) -> impl Drop + '_ {
    struct Restore<'a> {
        saved: Option<Frame>,
        _input: &'a Tensor,
    }
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            if let Some(frame) = FRAME.replace(self.saved.take())
                && let Some(packed) = frame.packed.and_then(Arc::into_inner)
            {
                packed.recycle_gradient();
            }
        }
    }
    let frame = Frame {
        identity: input.cache_identity(),
        version: input.version(),
        packed: None,
        values: None,
    };
    Restore {
        saved: FRAME.replace(Some(frame)),
        _input: input,
    }
}

fn backward_weight<T: Copy + Into<f64> + Sync>(
    g: &[f64],
    shared_g: &Upstream,
    x: &[T],
    k: usize,
    n: usize,
    source: &Tensor,
) -> Vec<f64> {
    if x.len() == k {
        let mut dw = Vec::with_capacity(n * k);
        for &a in g {
            dw.extend(x.iter().map(|&b| 0.0 + a * b.into()));
        }
        return dw;
    }
    let (mut x, mut g) = (x, g);
    let full_len = g.len();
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
    // Half-active ReLU gradients still benefit from vectorized dense tiles.
    // Skip signed zeros only for finite inputs, preserving 0 * NaN and 0 * inf.
    let packed = use_gradient_panels::<T>(rows, k, n);
    let zero_percent = if packed { sampled_zero_percent(g) } else { 0 };
    if zero_percent >= 72 && all_finite(x) {
        let mut dw = vec![0.; n * k];
        if zero_percent >= 80 {
            // With very few active rows, branching directly costs less than
            // writing a compacted index for every sample.
            let active_rows = rows.saturating_mul(100 - zero_percent).div_ceil(100);
            row_groups(&mut dw, active_rows, k, 1, 4_194_304, |first, block| {
                for (j, dst) in block.chunks_exact_mut(k).enumerate() {
                    for (up, input) in g.chunks_exact(n).zip(x.chunks_exact(k)) {
                        let v = up[first + j];
                        if v != 0.0 {
                            for (sum, &a) in dst.iter_mut().zip(input) {
                                *sum += v * a.into();
                            }
                        }
                    }
                }
            });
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
    let team = workers::wide_count(n, rows, k);
    if packed {
        let exact = exact_f32_gradient::<T>(g, k);
        // A prepared batch can span multiple train_prepared calls. Pin its
        // versioned panel for this call, even if a later layer evicts it
        // from the bounded per-thread cache. Trimmed inputs never qualify.
        let retain = || retained_gradient(source, x, rows, k, false);
        let cached = FRAME
            .with_borrow_mut(|frame| {
                let f = frame.as_mut()?;
                if source.numel() != x.len() || !f.matches(source) {
                    return None;
                }
                let panel = f.packed.get_or_insert_with(|| {
                    retain().unwrap_or_else(|| Arc::new(Packed::gradient(x, rows, k)))
                });
                Some(Arc::clone(panel))
            })
            .or_else(retain);
        if team > 1 && (!cfg!(target_feature = "avx") || (exact && cached.is_some())) {
            // Reuse the same input panels across successive training steps.
            // A trimmed contraction has different row offsets and cannot
            // share either the input panels or the full upstream buffer.
            let panel = cached.unwrap_or_else(|| Arc::new(Packed::gradient(x, rows, k)));
            let shared = Arc::clone(&panel);
            let g = if g.len() == full_len {
                shared_g.share(g)
            } else {
                worker_copy(&GRAD_COPY, g, None)
            };
            let tile = if exact { 6 } else { TILE_ROWS };
            let dw = workers::WEIGHT.contract([n, rows, k], tile, team, move |range, block| {
                if exact {
                    shared.gather_rows::<_, 6, true, false>(&g, Some(n), range.start, block);
                } else {
                    shared.gather_rows::<_, TILE_ROWS, false, false>(
                        &g,
                        Some(n),
                        range.start,
                        block,
                    );
                }
            });
            if let Some(panel) = Arc::into_inner(panel) {
                panel.recycle_gradient();
            }
            return dw;
        }
        let mut dw = JoinGradients::weight(k * n);
        if let Some(panel) = cached {
            panel.run_transposed(g, &mut dw, exact);
        } else {
            let panel = Packed::gradient(x, rows, k);
            panel.run_transposed(g, &mut dw, exact);
            panel.recycle_gradient();
        }
        return dw;
    }
    let mut dw = vec![0.; k * n];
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
    // Keep skinny products on their existing path regardless of SIMD width.
    rows.min(k).min(n) >= 8 && rows.saturating_mul(k).saturating_mul(n) >= 262_144
}

// For moderate affine maps the F32 output kernel avoids widening the entire
// input and re-reading an intermediate F64 result just to apply the bias.
pub(super) fn use_affine_panels(rows: usize, k: usize, n: usize) -> bool {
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
    // A proven exact forward does not change the user's VJP precision policy.
    let exact = !single
        && input.dtype() == DType::F32
        && rows.min(n) >= 64
        && k >= 32
        && super::exact::product(input, weight, k);
    let team = if input.dtype() == DType::F64 {
        workers::wide_count(rows, k, n)
    } else {
        workers::count(rows, k, n)
    };
    let result = if single || exact {
        single::forward(input, weight, bias, cache, k, n, shape)?
    } else if input.dtype() == DType::F32 && use_affine_panels(rows, k, n) {
        let packed = match cache {
            Some(cache) => cache.wide.weight(weight, k, n),
            None => Arc::new(Packed::weight(weight, k, n)),
        };
        let baseline = team;
        let candidate = workers::projection_count(rows, k, n, tracked);
        // A smaller block can lose the sparse kernel. Avoid gathering a
        // strided input just to sample it.
        let team = if candidate > baseline
            && input.with_contiguous_f32(|x| sampled_zero_percent(x) < 80) == Some(true)
        {
            candidate
        } else {
            baseline
        };
        // Expanding a medium projection packs a larger result than its input.
        // On native FMA targets avoid the pool's input copy and result gather.
        let expand_locally = cfg!(target_feature = "fma")
            && n / 2 >= k
            && (3_145_728..=4_194_304).contains(&count.saturating_mul(k));
        if team > 1 && !expand_locally {
            let input = worker_input(input);
            let bias = bias.map(|b| b.with_f32_data(<[f32]>::to_vec));
            let out =
                workers::SINGLE.contract([rows, k, n], F32_TILE_ROWS, team, move |range, out| {
                    packed.run_f32_output(
                        &input[range.start * k..range.end * k],
                        out,
                        bias.as_deref(),
                    );
                });
            Tensor::from_f32_values(out, shape)?
        } else {
            // Every lane is overwritten, including padded rows and tails.
            Tensor::cpu_f32_destination(shape, |out| {
                input.with_f32_data(|x| match bias {
                    Some(b) => b.with_f32_data(|b| packed.run_f32_output(x, out, Some(b))),
                    None => packed.run_f32_output(x, out, None),
                });
            })?
        }
    } else if input.dtype() == DType::F64 && team > 1 && rows.min(k).min(n) >= 32 {
        let local = WeightCache::default();
        let project = cache.unwrap_or(&local).inference(weight, bias);
        let data = if input.is_contiguous() {
            input.with_f64_data(|x| {
                worker_copy(
                    &WIDE_INPUT,
                    x,
                    Some((input.cache_identity(), input.version())),
                )
            })
        } else {
            // Gathering a strided view already gives us an owned vector.
            Arc::new(input.data())
        };
        let out = workers::WIDE.contract([rows, k, n], TILE_ROWS, team, move |range, out| {
            project(&data[range.start * k..range.end * k], out);
        });
        Tensor::new(out, shape)?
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
    // Preserve the event-driven sparse path and the small projection kernels.
    let typed = input.dtype() == DType::F32
        && weight.dtype() == DType::F32
        && bias.is_none_or(|b| b.dtype() == DType::F32)
        && rows.min(k).min(n) >= 64
        && count.saturating_mul(k) >= 4_194_304
        && input.with_contiguous_f32(|x| sampled_zero_percent(x) < 95) == Some(true);
    let result = result.with_shared_vjp(
        parents,
        move |g, owned| {
            if single {
                return Ok(single::backward(g, &x, &w, b.as_ref(), k, n));
            }
            Ok(wide_backward(g, owned, &x, &w, b.as_ref(), [rows, k, n]))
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
    );
    Ok(if !typed {
        result
    } else if single {
        result.with_tensor_vjp(single::tensor_vjp::<false>)
    } else {
        result.with_tensor_vjp(wide_tensor_vjp)
    })
}

fn bias_gradient<T: Copy + Into<f64>>(g: &[T], n: usize) -> Vec<f64> {
    let mut db = vec![0.; n];
    for row in g.chunks_exact(n) {
        for (out, &a) in db.iter_mut().zip(row) {
            *out += a.into();
        }
    }
    db
}

fn wide_backward(
    g: &[f64],
    owned: Option<&Arc<Vec<f64>>>,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    [rows, k, n]: [usize; 3],
) -> Vec<Option<Vec<f64>>> {
    let shared_g = Upstream::default();
    if let Some(values) = owned {
        shared_g.0.get_or_init(|| Arc::clone(values));
    }
    let dx = x.requires_grad().then(|| match w.dtype() {
        DType::F32 => w.with_f32_data(|v| backward_input(g, &shared_g, v, rows, k, n, w)),
        _ => w.with_f64_data(|v| backward_input(g, &shared_g, v, rows, k, n, w)),
    });
    let dw = w.requires_grad().then(|| match x.dtype() {
        DType::F32 => x.with_f32_data(|v| backward_weight(g, &shared_g, v, k, n, x)),
        _ => x.with_f64_data(|v| backward_weight(g, &shared_g, v, k, n, x)),
    });
    let mut v = vec![dx, dw];
    if let Some(b) = bias {
        v.push(b.requires_grad().then(|| bias_gradient(g, n)));
    }
    v
}

// A functional F32 VJP returns F32 tensors. Keep the seed compact, widen
// each tile in the existing ordered kernel and round only on final store.
// Leaf backward still retains its full F64 gradients.
fn wide_tensor_vjp(parents: &[(Tensor, u64)], seed: &Tensor) -> Result<Vec<Option<Tensor>>> {
    let (x, w) = (&parents[0].0, &parents[1].0);
    let (n, k) = (w.shape_ref()[0], w.shape_ref()[1]);
    let m = seed.numel() / n;
    let bias = parents.get(2).map(|p| &p.0);
    seed.with_f32_data(|g| {
        // Keep the event-driven and padded-batch paths for sparse seeds.
        if sampled_zero_percent(g) >= 72 {
            return wide_backward(&seed.data(), None, x, w, bias, [m, k, n])
                .into_iter()
                .zip(parents)
                .map(|(v, (p, _))| {
                    v.map(|d| Tensor::new_with_dtype(d, p.shape(), DType::F32))
                        .transpose()
                })
                .collect();
        }
        thread_local! {
            static SEED: RefCell<Option<WorkerCopy<f32>>> = const { RefCell::new(None) };
        }
        let shared = std::cell::OnceCell::new();
        let contract = |dst: &Tensor,
                        source: &Tensor,
                        rows: usize,
                        inner: usize,
                        transpose: bool|
         -> Result<Option<Tensor>> {
            if !dst.requires_grad() {
                return Ok(None);
            }
            let panel = source.with_f32_data(|values| {
                retained_gradient(source, values, inner, k, !transpose)
                    .unwrap_or_else(|| Arc::new(Packed::gradient(values, inner, k)))
            });
            let team = workers::wide_count(rows, inner, k);
            let packed = Arc::clone(&panel);
            let compute = move |seed: &[f32], first: usize, out: &mut [f32]| {
                blocked(
                    if transpose {
                        seed
                    } else {
                        &seed[first * inner..]
                    },
                    (&packed.panels, packed.tail.as_chunks::<LANES>().0),
                    out,
                    [inner, k],
                    transpose.then_some((first, n)),
                    panel_product::<F32_TILE_ROWS, { cfg!(target_feature = "fma") }>,
                    |dst, sum, _| {
                        let rounded = sum.map(|v| v as f32);
                        dst.copy_from_slice(&rounded[..dst.len()]);
                    },
                )
            };
            let result = if team > 1 {
                let seed = Arc::clone(shared.get_or_init(|| {
                    worker_copy(&SEED, g, Some((seed.cache_identity(), seed.version())))
                }));
                let values = workers::SINGLE.contract(
                    [rows, inner, k],
                    F32_TILE_ROWS,
                    team,
                    move |range, out| compute(&seed, range.start, out),
                );
                Tensor::from_f32_values(values, dst.shape())
            } else {
                Tensor::cpu_f32_destination(dst.shape(), |out| {
                    panel_groups(
                        out,
                        inner,
                        k,
                        F32_TILE_ROWS,
                        2_097_152,
                        move |first, block| compute(g, first, block),
                    );
                })
            };
            if let Some(panel) = Arc::into_inner(panel) {
                panel.recycle_gradient();
            }
            result.map(Some)
        };
        let mut gradients = vec![contract(x, w, m, n, false)?, contract(w, x, n, m, true)?];
        if let Some(b) = bias {
            gradients.push(
                b.requires_grad()
                    .then(|| Tensor::new_with_dtype(bias_gradient(g, n), b.shape(), DType::F32))
                    .transpose()?,
            );
        }
        Ok(gradients)
    })
}

#[cfg(test)]
mod packed_tests {
    use super::*;

    #[test]
    fn shared_intermediate_preserves_accumulation_retention_and_version_checks() -> crate::Result<()>
    {
        for dtype in [DType::F32, DType::F64] {
            let input = Tensor::full(&[128, 128], 0.5, dtype)?;
            let weight = Tensor::full(&[128, 128], 0.25, dtype)?;
            input.set_requires_grad(true)?;
            weight.set_requires_grad(true)?;
            let y = affine(&input, &weight, None, None)?;
            let z = y.add(&y)?;
            let seed = vec![0.25; z.numel()];

            // Two consumers contribute before a worker can take ownership.
            z.backward_with_grad(&seed)?;
            assert!(y.grad().is_none());
            assert_eq!(input.grad().unwrap(), vec![16.; input.numel()]);
            assert_eq!(weight.grad().unwrap(), vec![32.; weight.numel()]);

            y.retain_grad();
            z.backward_with_grad(&seed)?;
            assert_eq!(y.grad().unwrap(), vec![0.5; y.numel()]);
            assert_eq!(input.grad().unwrap(), vec![32.; input.numel()]);
            assert_eq!(weight.grad().unwrap(), vec![64.; weight.numel()]);

            weight.detach().assign(&vec![1.; weight.numel()])?;
            assert!(z.backward_with_grad(&seed).is_err());
            assert_eq!(input.grad().unwrap(), vec![32.; input.numel()]);
            assert_eq!(weight.grad().unwrap(), vec![64.; weight.numel()]);
        }
        Ok(())
    }

    #[test]
    fn functional_wide_vjp_rounds_once_for_dense_and_sparse_seeds() -> crate::Result<()> {
        let (m, k, n) = (65, 257, 259);
        let make = |shape: Vec<usize>, offset: usize| {
            Tensor::from_f32_values(
                (0..shape.iter().product::<usize>())
                    .map(|i| ((i + offset) % 79) as f32 / 37. - 1.)
                    .collect(),
                shape,
            )
        };
        let x = make(vec![m, k], 3)?;
        let w = make(vec![n, k], 7)?;
        let b = make(vec![n], 11)?;
        let parents = [x.clone(), w.clone(), b.clone()];
        for p in &parents {
            p.set_requires_grad(true)?;
        }
        let y = affine(&x, &w, Some(&b), None)?;
        let seed = make(vec![m, n], 13)?;
        for sparse in [false, true] {
            if sparse {
                let mut values = seed.data();
                values[..(m - 3) * n].fill(0.);
                seed.detach().assign(&values)?;
            }
            let grads = crate::autograd::gradients(
                std::slice::from_ref(&y),
                &parents,
                &[Some(&seed)],
                false,
            )?;
            y.backward_with_grad(&seed.data())?;
            for (g, p) in grads.iter().zip(&parents) {
                let expected: Vec<_> = p
                    .grad()
                    .unwrap()
                    .into_iter()
                    .map(|v| (v as f32).to_bits())
                    .collect();
                assert_eq!(g.data_f32_bits()?, expected);
                p.zero_grad();
            }
        }
        Ok(())
    }

    #[test]
    fn worker_snapshots_survive_alias_writes_and_nested_input_frames() -> crate::Result<()> {
        let first = Tensor::full(&[256, 256], 1., DType::F32)?;
        let other = Tensor::full(&[256, 256], -1., DType::F32)?;
        let original = worker_input(&first);
        let _outer = cache_online_input(&first);
        assert!(Arc::ptr_eq(&original, &worker_input(&first)));
        {
            let _inner = cache_online_input(&other);
            assert!(worker_input(&other).iter().all(|&v| v == -1.));
        }
        assert!(Arc::ptr_eq(&original, &worker_input(&first)));
        first.detach().assign(&vec![2.; first.numel()])?;
        let updated = worker_input(&first);
        assert!(updated.iter().all(|&v| v == 2.));
        assert!(original.iter().all(|&v| v == 1.));
        assert!(Arc::ptr_eq(&updated, &worker_input(&first)));
        Ok(())
    }

    #[test]
    fn successive_backwards_refresh_the_entire_worker_seed() {
        let mut seed = vec![1.; 65_536];
        let old = Upstream::default().share(&seed);
        seed.fill(-2.);
        let next = Upstream::default().share(&seed);
        assert_eq!(next.as_slice(), seed);
        assert!(old.iter().all(|&v| v == 1.));
        let address = next.as_ptr();
        drop(next);
        seed.fill(3.);
        let refreshed = Upstream::default().share(&seed);
        assert_eq!(address, refreshed.as_ptr());
        assert_eq!(refreshed.as_slice(), seed);
    }

    #[test]
    fn panel_reduction_preserves_order_across_full_blocks_and_tails() {
        let values = [1e30, 1.0, -1e30, 3.5, -2.0, 0.25, -1e30, 1e30, 7.0];
        for k in 0..=values.len() {
            let xs = values[..k].iter().map(|&v| [v; 4]).collect::<Vec<_>>();
            let ws = vec![[1.; LANES]; k];
            let init = array::from_fn(|i| array::from_fn(|j| (i + j) as f64));
            let actual = panel_accumulate::<4, false>(&xs, &ws, init);
            for (i, row) in actual.iter().enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    let expected = values[..k].iter().fold(init[i][j], |a, &b| a + b);
                    assert_eq!(value.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn prepared_calls_share_only_unchanged_input_panels() -> crate::Result<()> {
        let input = Tensor::full(&[256, 256], 1., DType::F32)?;
        let run = || {
            let _frame = cache_online_input(&input);
            let dw = input.with_f32_data(|x| {
                backward_weight(&[1.; 256 * 8], &Upstream::default(), x, 256, 8, &input)
            });
            let panel =
                FRAME.with_borrow(|f| Arc::clone(f.as_ref().unwrap().packed.as_ref().unwrap()));
            (dw, panel)
        };
        let (a, first) = run();
        let (b, second) = run();
        assert_eq!(a, b);
        assert!(Arc::ptr_eq(&first, &second));
        input.detach().assign(&vec![2.; 256 * 256])?;
        let (c, third) = run();
        assert!(!Arc::ptr_eq(&first, &third));
        assert_eq!(c, vec![512.; 256 * 8]);
        Ok(())
    }

    #[test]
    fn recycled_rows_replace_all_lanes_when_the_contraction_changes() {
        let mut packed = Packed::from_rows(&vec![f64::NAN; 512 * 512], 512, 512);
        assert!(!packed.finite());
        for (k, n) in [
            (512, 512),
            (256, 512),
            (256, 512),
            (257, 259),
            (513, 256),
            (257, 32),
        ] {
            packed.recycle_gradient();
            packed = Packed::scratch(k, n);
            let raw: Vec<f32> = (0..k * n)
                .map(|i| ((i * 223) % 10009) as f32 - 123.)
                .collect();
            packed.refill_rows(&raw);
            let fresh = Packed::from_rows(&raw, k, n);
            assert_eq!(packed.panels, fresh.panels);
            assert_eq!(packed.tail, fresh.tail);
            assert!(packed.finite());
            let rev: Vec<f64> = raw.iter().rev().map(|&v| v as f64 + 1e-10).collect();
            packed.refill_rows(&rev);
            let wide = Packed::from_rows(&rev, k, n);
            assert_eq!(packed.panels, wide.panels);
            assert_eq!(packed.tail, wide.tail);
        }
    }
}
