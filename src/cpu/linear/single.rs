//! Single-precision contractions for same-dtype F32 affine layers.
use super::{WeightCache, row_groups};
use crate::{
    DType, Result, Tensor,
    cpu::{LinearPrecision, with_linear_precision},
};
use std::{array, cell::Cell, sync::OnceLock};

const LANES: usize = 16;
const ROWS: usize = if cfg!(target_feature = "avx") { 4 } else { 2 };

#[inline(always)]
fn accumulate(sum: f32, a: f32, b: f32) -> f32 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, sum)
    } else {
        sum + a * b
    }
}

// Isolate the reduction from the packing loops. On portable x86 builds,
// inlining these loops together spills the wide accumulators to memory.
#[inline(never)]
fn portable_product(left: &[[f32; ROWS]], panel: &[[f32; LANES]]) -> [[f32; LANES]; ROWS] {
    let mut sums = [[0.; LANES]; ROWS];
    for p in 0..left.len().min(panel.len()) {
        for i in 0..ROWS {
            for j in 0..LANES {
                sums[i][j] = accumulate(sums[i][j], left[p][i], panel[p][j]);
            }
        }
    }
    sums
}

struct SpikeRows {
    columns: Vec<usize>,
    offsets: Vec<usize>,
}

impl SpikeRows {
    fn detect(x: &[f32], k: usize, n: usize) -> Option<Self> {
        if n < 64
            || k < 64
            || !super::use_panels(x.len() / k, k, n)
            || super::sampled_zero_percent(x) < 95
        {
            return None;
        }
        let limit = x.len() / 16;
        let mut columns = Vec::with_capacity(limit);
        let mut offsets = Vec::with_capacity(x.len() / k + 1);
        offsets.push(0);
        for row in x.chunks_exact(k) {
            for (i, &v) in row.iter().enumerate() {
                if v != 0. {
                    if v != 1. || columns.len() >= limit {
                        return None;
                    }
                    columns.push(i);
                }
            }
            offsets.push(columns.len());
        }
        Some(Self { columns, offsets })
    }

    fn rows(&self, first: usize) -> impl Iterator<Item = &[usize]> {
        self.offsets[first..]
            .windows(2)
            .map(|r| &self.columns[r[0]..r[1]])
    }

    fn weight_grad(&self, g: &[f32], k: usize, n: usize) -> Vec<f64> {
        let mut dw = vec![0.; n * k];
        let work = self.columns.len().div_ceil(k).max(1);
        row_groups(&mut dw, work, k, 1, 1_048_576, |first, group| {
            let mut sum = vec![0.; k];
            for (j, row) in group.chunks_exact_mut(k).enumerate() {
                sum.fill(0.);
                for (active, up) in self.rows(0).zip(g.chunks_exact(n)) {
                    let v = up[first + j];
                    for &column in active {
                        sum[column] += v;
                    }
                }
                for (dst, &v) in row.iter_mut().zip(&sum) {
                    *dst = f64::from(v);
                }
            }
        });
        dw
    }
}

pub(in crate::cpu) struct Packed {
    panels: Vec<[f32; LANES]>,
    inputs: usize,
    outputs: usize,
    finite: OnceLock<bool>,
}

// The two products in an affine VJP alternate between weights and inputs.
// Keep those panels separate and bounded. A cache key never owns a Tensor,
// and every alias write increments the shared storage version.
struct GradientPanel {
    id: u64,
    version: u64,
    transposed: bool,
    packed: Packed,
}

impl Packed {
    fn with_gradient<const TRANSPOSE: bool, const DX: bool, R>(
        source: &Tensor,
        values: &[f32],
        inputs: usize,
        outputs: usize,
        run: impl FnOnce(&Self) -> R,
    ) -> R {
        thread_local! {
            static LEFT: Cell<Option<GradientPanel>> = const { Cell::new(None) };
            static RIGHT: Cell<Option<GradientPanel>> = const { Cell::new(None) };
        }
        let size = inputs * outputs.div_ceil(LANES) * LANES;
        if !(16_384..=1_048_576).contains(&size) {
            return if TRANSPOSE {
                run(&Self::pack::<true>(values, inputs, outputs))
            } else {
                Self::with_rows(values, inputs, outputs, run)
            };
        }
        let slot = if DX { &LEFT } else { &RIGHT };
        let id = source.cache_identity();
        let version = source.version();
        let entry = match slot.take() {
            Some(mut old) if old.packed.inputs == inputs && old.packed.outputs == outputs => {
                if (old.id, old.version, old.transposed) != (id, version, TRANSPOSE) {
                    old.packed.refill::<TRANSPOSE>(values);
                    old.id = id;
                    old.version = version;
                    old.transposed = TRANSPOSE;
                }
                old
            }
            _ => GradientPanel {
                id,
                version,
                transposed: TRANSPOSE,
                packed: Self::pack::<TRANSPOSE>(values, inputs, outputs),
            },
        };
        let result = run(&entry.packed);
        slot.set(Some(entry));
        result
    }

    // dX and dW have disjoint lifetimes. Reuse only the allocation and refill
    // every lane from the current operand, including the last partial panel.
    pub(super) fn with_rows<T>(
        right: &[f32],
        inputs: usize,
        outputs: usize,
        run: impl FnOnce(&Self) -> T,
    ) -> T {
        thread_local! {
            static SCRATCH: Cell<Vec<[f32; LANES]>> = const { Cell::new(Vec::new()) };
        }
        let mut panels = SCRATCH.take();
        panels.reserve_exact(outputs.div_ceil(LANES) * inputs);
        let mut packed = Self {
            panels,
            inputs,
            outputs,
            finite: OnceLock::new(),
        };
        packed.refill::<false>(right);
        let result = run(&packed);
        if packed.panels.capacity() * size_of::<[f32; LANES]>() <= 4 * 1024 * 1024 {
            packed.panels.clear();
            SCRATCH.set(packed.panels);
        }
        result
    }

    pub(super) fn pack<const WEIGHT: bool>(right: &[f32], inputs: usize, outputs: usize) -> Self {
        let mut packed = Self {
            panels: Vec::with_capacity(outputs.div_ceil(LANES) * inputs),
            inputs,
            outputs,
            finite: OnceLock::new(),
        };
        packed.refill::<WEIGHT>(right);
        packed
    }

    pub(super) fn refill<const WEIGHT: bool>(&mut self, right: &[f32]) {
        self.finite.take();
        let (inputs, outputs) = (self.inputs, self.outputs);
        let full = outputs / LANES * LANES;
        self.panels.clear();
        if WEIGHT {
            super::pack_weight_panels(right, inputs, full, &mut self.panels);
        } else {
            super::pack_row_panels(right, outputs, full, &mut self.panels);
        }
        // Pad only the final panel. Even narrow classifiers then use parallel
        // lanes instead of one long dependent scalar dot product per class.
        if full < outputs {
            let width = outputs - full;
            if WEIGHT {
                self.panels.extend((0..inputs).map(|i| {
                    let mut panel = [0.; LANES];
                    for (dst, row) in panel[..width]
                        .iter_mut()
                        .zip(right[full * inputs..].chunks_exact(inputs))
                    {
                        *dst = row[i];
                    }
                    panel
                }));
            } else {
                self.panels.extend(right.chunks_exact(outputs).map(|row| {
                    let mut panel = [0.; LANES];
                    panel[..width].copy_from_slice(&row[full..]);
                    panel
                }));
            }
        }
    }

    pub(super) fn weight(weight: &Tensor, inputs: usize, outputs: usize) -> Self {
        weight.with_f32_data(|v| Self::pack::<true>(v, inputs, outputs))
    }
    fn tile<const R: usize>(&self, x: &[f32], y: &mut [f32]) {
        let k = self.inputs;
        let rows: [&[f32]; R] = array::from_fn(|i| &x[i * k..(i + 1) * k]);
        for (tile, panel) in self.panels.chunks_exact(k).enumerate() {
            let mut sums = [[0.; LANES]; R];
            for (p, weights) in panel.iter().enumerate() {
                for i in 0..R {
                    let value = rows[i][p];
                    for j in 0..LANES {
                        sums[i][j] = accumulate(sums[i][j], value, weights[j]);
                    }
                }
            }
            for (row, sum) in y.chunks_exact_mut(self.outputs).zip(&sums) {
                let len = LANES.min(self.outputs - tile * LANES);
                row[tile * LANES..][..len].copy_from_slice(&sum[..len]);
            }
        }
    }
    fn use_dense(&self, rows: usize) -> bool {
        if !cfg!(target_feature = "fma") {
            return rows >= 16 && super::block_panels(self.inputs, self.outputs);
        }
        rows >= 24
            && self.outputs >= 4
            && (self.inputs >= 64 || (self.inputs >= 32 && self.outputs <= 32))
    }

    // Six independent rows keep twelve 8-wide FMA accumulators live. Each
    // accumulator still visits the input features in increasing order.
    fn dense<const TRANSPOSE: bool, T: From<f32> + Send>(&self, x: &[f32], y: &mut [T]) {
        self.dense_from::<TRANSPOSE, T>(x, y, 0);
    }
    fn dense_from<const TRANSPOSE: bool, T: From<f32> + Send>(
        &self,
        x: &[f32],
        y: &mut [T],
        offset: usize,
    ) {
        if !cfg!(target_feature = "fma") {
            // Portable builds have fewer vector lanes. Reuse the same cache
            // blocking as the wide kernel, with the smaller register tile.
            let (k, n) = (self.inputs, self.outputs);
            let m = if TRANSPOSE { x.len() / k } else { y.len() / n };
            return super::panel_groups(y, k, n, ROWS, 2_097_152, |first, ys| {
                super::blocked(
                    if TRANSPOSE { x } else { &x[first * k..] },
                    (&self.panels, &[]),
                    ys,
                    [k, n],
                    TRANSPOSE.then_some((offset + first, m)),
                    portable_product,
                    |dst, sum, _| {
                        for (v, a) in dst.iter_mut().zip(sum) {
                            *v = a.into()
                        }
                    },
                )
            });
        }
        const R: usize = 6;
        #[inline(always)]
        fn outer(sums: &mut [[f32; LANES]; R], values: [f32; R], panel: &[f32; LANES]) {
            let update = |sum: &mut [f32; LANES], value| {
                for lane in 0..LANES {
                    sum[lane] = accumulate(sum[lane], value, panel[lane]);
                }
            };
            update(&mut sums[0], values[0]);
            update(&mut sums[1], values[1]);
            update(&mut sums[2], values[2]);
            update(&mut sums[3], values[3]);
            update(&mut sums[4], values[4]);
            update(&mut sums[5], values[5]);
        }

        // Keep widening stores out of the vectorized F32 contraction.
        #[inline(never)]
        fn product(left: &[[f32; R]], panel: &[[f32; LANES]]) -> [[f32; LANES]; R] {
            let mut sums = [[0.; LANES]; R];
            for p in 0..left.len().min(panel.len()) {
                outer(&mut sums, left[p], &panel[p]);
            }
            sums
        }

        // Keep the six rows and their strides across adjacent complete panels.
        #[inline(never)]
        fn sweep<const K: usize, T: From<f32>>(
            x: &[f32],
            panels: &[[f32; LANES]],
            y: &mut [T],
            n: usize,
        ) {
            let rows = x.as_chunks::<K>().0;
            let panels = panels.as_chunks::<K>().0;
            for (index, tile) in y.chunks_mut(R * n).enumerate() {
                let len = tile.len() / n;
                let input: [&[f32; K]; R] = array::from_fn(|i| &rows[index * R + i.min(len - 1)]);
                for (j, panel) in panels.iter().enumerate() {
                    let mut sums = [[0.; LANES]; R];
                    for (p, weights) in panel.iter().enumerate() {
                        outer(&mut sums, array::from_fn(|r| input[r][p]), weights);
                    }
                    for (row, sum) in tile.chunks_exact_mut(n).zip(sums) {
                        let dst: &mut [T; LANES] =
                            (&mut row[j * LANES..(j + 1) * LANES]).try_into().unwrap();
                        for i in 0..LANES {
                            dst[i] = sum[i].into();
                        }
                    }
                }
            }
        }
        #[inline(never)]
        fn fixed<const K: usize>(rows: [&[f32]; R], panel: &[[f32; LANES]]) -> [[f32; LANES]; R] {
            let rows: [&[f32; K]; R] = rows.map(|row| row.try_into().expect("complete row"));
            let panel: &[[f32; LANES]; K] = panel.try_into().expect("complete panel");
            let mut sums = [[0.; LANES]; R];
            for p in 0..K {
                outer(&mut sums, array::from_fn(|j| rows[j][p]), &panel[p]);
            }
            sums
        }

        #[inline(never)]
        fn direct([a, b, c, d, e, f]: [&[f32]; R], panel: &[[f32; LANES]]) -> [[f32; LANES]; R] {
            let mut sums = [[0.; LANES]; R];
            let k = panel
                .len()
                .min(a.len())
                .min(b.len())
                .min(c.len())
                .min(d.len())
                .min(e.len())
                .min(f.len());
            for p in 0..k {
                outer(&mut sums, [a[p], b[p], c[p], d[p], e[p], f[p]], &panel[p]);
            }
            sums
        }
        let (k, n) = (self.inputs, self.outputs);
        let m = if TRANSPOSE { x.len() / k } else { y.len() / n };
        let work = y.len().saturating_mul(k);
        let per_worker = if work >= 32 * 1024 * 1024 {
            work.div_ceil(16).max(10 * 1024 * 1024)
        } else {
            4 * 1024 * 1024
        };
        super::panel_groups(y, k, n, R, per_worker, |first, ys| {
            if n.is_multiple_of(LANES) && super::block_panels(k, n) {
                return super::blocked(
                    if TRANSPOSE { x } else { &x[first * k..] },
                    (&self.panels, &[]),
                    ys,
                    [k, n],
                    TRANSPOSE.then_some((offset + first, m)),
                    product,
                    |dst, sum, _| {
                        let dst: &mut [T; LANES] = dst.try_into().expect("full panel");
                        for i in 0..LANES {
                            dst[i] = sum[i].into();
                        }
                    },
                );
            }
            if !TRANSPOSE && n.is_multiple_of(LANES) && n <= 256 {
                let input = &x[first * k..];
                match k {
                    32 => return sweep::<32, _>(input, &self.panels, ys, n),
                    64 => return sweep::<64, _>(input, &self.panels, ys, n),
                    128 => return sweep::<128, _>(input, &self.panels, ys, n),
                    256 => return sweep::<256, _>(input, &self.panels, ys, n),
                    _ => {}
                }
            }
            // Narrow projections cannot amortize transposing the left tile.
            let pack = TRANSPOSE || n > 192;
            let mut left = if pack { vec![[0.; R]; k] } else { Vec::new() };
            for (tile, out) in ys.chunks_mut(R * n).enumerate() {
                let start = offset + first + tile * R;
                let rows = out.len() / n;
                if TRANSPOSE {
                    // Gather a tile of the upstream gradient directly for dW.
                    for (dst, row) in left.iter_mut().zip(x.chunks_exact(m)) {
                        dst[..rows].copy_from_slice(&row[start..start + rows]);
                    }
                } else if pack {
                    for (i, row) in x[start * k..(start + rows) * k].chunks_exact(k).enumerate() {
                        for (a, &v) in left.iter_mut().zip(row) {
                            a[i] = v;
                        }
                    }
                }
                let input = if pack {
                    None
                } else {
                    Some(array::from_fn(|j| {
                        let i = start + j.min(rows - 1);
                        &x[i * k..][..k]
                    }))
                };
                for (j, panel) in self.panels.chunks_exact(k).enumerate() {
                    let sums = match input {
                        Some(rows) if k == 32 => fixed::<32>(rows, panel),
                        Some(rows) if k == 128 => fixed::<128>(rows, panel),
                        Some(rows) if k == 256 => fixed::<256>(rows, panel),
                        Some(rows) => direct(rows, panel),
                        None => product(&left, panel),
                    };
                    for (row, sum) in out.chunks_exact_mut(n).zip(sums) {
                        let chunk = &mut row[j * LANES..];
                        if chunk.len() >= LANES {
                            let lanes: &mut [T; LANES] = (&mut chunk[..LANES]).try_into().unwrap();
                            for i in 0..LANES {
                                lanes[i] = sum[i].into();
                            }
                        } else {
                            for (dst, value) in chunk.iter_mut().zip(sum) {
                                *dst = value.into();
                            }
                        }
                    }
                }
            }
        });
    }
    // With binary spikes and finite weights, summing active columns in input
    // order has exactly the same rounding as the dense F32 contraction.
    fn spike_rows(&self, spikes: &SpikeRows, y: &mut [f32]) {
        let (k, n) = (self.inputs, self.outputs);
        row_groups(y, k.div_ceil(16), n, 1, 4_194_304, |first, ys| {
            for (active, out) in spikes.rows(first).zip(ys.chunks_exact_mut(n)) {
                for (dst, panel) in out.chunks_mut(LANES).zip(self.panels.chunks_exact(k)) {
                    let mut sum = [0.; LANES];
                    for &p in active {
                        for (s, v) in sum.iter_mut().zip(panel[p]) {
                            *s += v;
                        }
                    }
                    dst.copy_from_slice(&sum[..dst.len()]);
                }
            }
        });
    }
    pub(super) fn run(&self, x: &[f32], y: &mut [f32]) {
        if let Some(spikes) = SpikeRows::detect(x, self.inputs, self.outputs)
            && *self
                .finite
                .get_or_init(|| super::all_finite(self.panels.as_flattened()))
        {
            return self.spike_rows(&spikes, y);
        }
        if self.use_dense(y.len() / self.outputs) {
            return self.dense::<false, _>(x, y);
        }
        row_groups(
            y,
            self.inputs,
            self.outputs,
            ROWS,
            4_194_304,
            |first, ys| {
                let m = ys.len() / self.outputs;
                let xs = &x[first * self.inputs..(first + m) * self.inputs];
                // Transposing each row tile groups its broadcasts alongside the
                // packed weights. LLVM can vectorize the fixed-size FMA loops
                // without bounds checks on the reduction index.
                let pack_left = m >= ROWS
                    && self.outputs >= LANES
                    && (cfg!(target_feature = "fma") || self.outputs >= 64);
                let mut left = if pack_left {
                    vec![[0.; ROWS]; self.inputs]
                } else {
                    Vec::new()
                };
                for (xs, ys) in xs
                    .chunks(ROWS * self.inputs)
                    .zip(ys.chunks_mut(ROWS * self.outputs))
                {
                    if pack_left && xs.len() == ROWS * self.inputs {
                        for (i, row) in xs.chunks_exact(self.inputs).enumerate() {
                            for (a, &v) in left.iter_mut().zip(row) {
                                a[i] = v;
                            }
                        }
                        self.packed_tile(&left, ys);
                    } else if xs.len() == ROWS * self.inputs {
                        self.tile::<ROWS>(xs, ys);
                    } else {
                        for (x, y) in xs
                            .chunks_exact(self.inputs)
                            .zip(ys.chunks_exact_mut(self.outputs))
                        {
                            self.tile::<1>(x, y);
                        }
                    }
                }
            },
        );
    }
    fn packed_tile(&self, left: &[[f32; ROWS]], y: &mut [f32]) {
        for (j, panel) in self.panels.chunks_exact(self.inputs).enumerate() {
            let sums = portable_product(left, panel);
            for (row, sum) in y.chunks_exact_mut(self.outputs).zip(sums) {
                let len = LANES.min(self.outputs - j * LANES);
                row[j * LANES..][..len].copy_from_slice(&sum[..len]);
            }
        }
    }
}

impl super::CacheSlot<Packed> {
    fn single_weight(&self, weight: &Tensor, k: usize, n: usize) -> std::sync::Arc<Packed> {
        use std::sync::Arc;
        if let Some((source, version, packed)) = self.0.borrow_mut().as_mut()
            && source.id() == weight.id()
        {
            if *version == weight.version() {
                return Arc::clone(packed);
            }
            if let Some(p) = Arc::get_mut(packed)
                && (p.inputs, p.outputs) == (k, n)
            {
                weight.with_f32_data(|w| p.refill::<true>(w));
                *version = weight.version();
                return Arc::clone(packed);
            }
        }
        self.packed(weight, || Packed::weight(weight, k, n))
    }
}

pub(super) fn forward(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    cache: Option<&WeightCache>,
    k: usize,
    n: usize,
    shape: Vec<usize>,
) -> Result<Tensor> {
    let count = x.numel() / k * n;
    if count == 0 {
        return Tensor::from_f32_values(Vec::new(), shape);
    }
    let rows = count / n;
    let team = super::workers::count(rows, k, n);
    let add_bias = |out: &mut [f32]| {
        if let Some(b) = b {
            b.with_f32_data(|b| {
                for row in out.chunks_exact_mut(n) {
                    for (v, &bias) in row.iter_mut().zip(b) {
                        *v += bias;
                    }
                }
            });
        }
    };
    if team > 1 && !cfg!(target_feature = "fma") && super::block_panels(k, n) {
        let panel = cache.map_or_else(
            || std::sync::Arc::new(Packed::weight(w, k, n)),
            |c| c.single.single_weight(w, k, n),
        );
        let input = super::worker_input(x);
        let mut out = super::workers::SINGLE.collect(rows, n, ROWS, team, move |range, out| {
            panel.run(&input[range.start * k..range.end * k], out);
        });
        add_bias(&mut out);
        return Tensor::from_f32_values(out, shape);
    }
    Tensor::cpu_f32_destination(shape, |out| {
        x.with_f32_data(|x| {
            if n < 4 {
                w.with_f32_data(|w| {
                    for (row, dst) in x.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
                        super::matrix_vector(row, w, dst, accumulate);
                    }
                });
            } else if let Some(cache) = cache {
                cache.single.single_weight(w, k, n).run(x, out);
            } else if x.len() == k {
                w.with_f32_data(|w| {
                    super::matrix_vector(x, w, out, accumulate);
                });
            } else {
                Packed::weight(w, k, n).run(x, out);
            }
        });
        add_bias(out);
    })
}

fn pair_threads(m: usize, k: usize, n: usize) -> usize {
    if m.min(k).min(n) < 96 {
        return 1;
    }
    let work = m.saturating_mul(k).saturating_mul(n);
    (work / 4_194_304).min(crate::cpu::num_threads()).min(16)
}

fn paired_rows<T: From<f32> + Send>(
    workers: usize,
    (a, g, dx): (&Packed, &[f32], &mut [T]),
    (b, left, dw): (&Packed, &[f32], &mut [T]),
) {
    // Interleave both adjoints on one team. Each job owns complete rows.
    let block = |rows: usize| rows.div_ceil(workers * 4).next_multiple_of(6);
    let di = block(dx.len() / a.outputs);
    let dj = block(dw.len() / b.outputs);
    let mut da = dx.chunks_mut(di * a.outputs).enumerate();
    let mut db = dw.chunks_mut(dj * b.outputs).enumerate();
    let mut prefer_b = true;
    let tasks = std::iter::from_fn(move || {
        prefer_b = !prefer_b;
        if (prefer_b && db.len() != 0) || da.len() == 0 {
            db.next().map(|(i, out)| (true, i * dj, out))
        } else {
            da.next().map(|(i, out)| (false, i * di, out))
        }
    });
    super::schedule(workers, tasks, |(transpose, first, out)| {
        if transpose {
            b.dense_from::<true, _>(left, out, first);
        } else {
            let end = first + out.len() / a.outputs;
            a.dense::<false, _>(&g[first * a.inputs..end * a.inputs], out);
        }
    });
}

fn paired_vjp<const MATMUL: bool>(
    x: &Tensor,
    w: &Tensor,
    seed: &Tensor,
    g: &[f32],
    [m, k, n]: [usize; 3],
    workers: usize,
) -> Result<Vec<Option<Tensor>>> {
    let mut dw = None;
    let dx = Tensor::cpu_f32_destination(x.shape(), |dx| {
        dw = Some(Tensor::cpu_f32_destination(w.shape(), |dw| {
            let contract = |a: &Packed| {
                x.with_f32_data(|input| {
                    let (source, left, right, width) = if MATMUL {
                        (seed, input, g, n)
                    } else {
                        (x, g, input, k)
                    };
                    Packed::with_gradient::<false, false, _>(source, right, m, width, |b| {
                        paired_rows(workers, (a, g, dx), (b, left, dw));
                    })
                })
            };
            w.with_f32_data(|values| {
                Packed::with_gradient::<MATMUL, true, _>(w, values, n, k, contract)
            })
        }));
    })?;
    Ok(vec![Some(dx), Some(dw.expect("destination initialized")?)])
}

// Functional gradients can write directly into same-dtype results. The
// ordinary backward path still widens for accumulation into leaf gradients.
pub(crate) fn tensor_vjp<const MATMUL: bool>(
    parents: &[(Tensor, u64)],
    seed: &Tensor,
) -> Result<Vec<Option<Tensor>>> {
    let (x, w) = (&parents[0].0, &parents[1].0);
    let n = *seed.shape_ref().last().expect("dense output width");
    let m = seed.numel() / n;
    let k = x.numel() / m;
    seed.with_f32_data(|g| {
        let workers = pair_threads(m, k, n);
        let mut result = if workers > 1 && x.requires_grad() && w.requires_grad() {
            paired_vjp::<MATMUL>(x, w, seed, g, [m, k, n], workers)?
        } else {
            let dx = x
                .requires_grad()
                .then(|| {
                    Tensor::cpu_f32_destination(x.shape(), |out| {
                        w.with_f32_data(|values| {
                            Packed::with_gradient::<MATMUL, true, _>(w, values, n, k, |p| {
                                p.dense::<false, _>(g, out)
                            });
                        })
                    })
                })
                .transpose()?;
            let dw = w
                .requires_grad()
                .then(|| {
                    Tensor::cpu_f32_destination(w.shape(), |out| {
                        x.with_f32_data(|values| {
                            let (source, left, right, width) = if MATMUL {
                                (seed, values, g, n)
                            } else {
                                (x, g, values, k)
                            };
                            Packed::with_gradient::<false, false, _>(
                                source,
                                right,
                                m,
                                width,
                                |p| p.dense::<true, _>(left, out),
                            );
                        })
                    })
                })
                .transpose()?;
            vec![dx, dw]
        };
        if let Some((bias, _)) = parents.get(2) {
            result.push(
                bias.requires_grad()
                    .then(|| Tensor::from_f32_values(bias_grad(g, n), bias.shape()))
                    .transpose()?,
            );
        }
        Ok(result)
    })
}

fn bias_grad(g: &[f32], n: usize) -> Vec<f32> {
    let mut db = vec![0.; n];
    for row in g.chunks_exact(n) {
        for (v, &a) in db.iter_mut().zip(row) {
            *v += a;
        }
    }
    db
}

/// For one dense product, compute dA = G Bᵀ and dB = Aᵀ G directly.
/// Pack B in transposed layout, and gather A by column in the left tile.
/// Each output is widened only on its final store to the autograd buffer.
pub(crate) fn matmul_vjp(
    a: Option<&[f32]>,
    b: Option<(&Tensor, &[f32])>,
    grad: &[f64],
    [m, k, n]: [usize; 3],
) -> Vec<Option<Vec<f64>>> {
    Tensor::with_f32_seed(grad, |g| {
        if let (Some(input), Some((tensor, values))) = (a, b)
            && let workers = pair_threads(m, k, n)
            && workers > 1
        {
            let mut da = vec![0.; m * k];
            let mut db = super::JoinGradients::weight(k * n);
            Packed::with_gradient::<true, true, _>(tensor, values, n, k, |a| {
                Packed::with_rows(g, m, n, |b| {
                    paired_rows(workers, (a, g, &mut da), (b, input, &mut db))
                })
            });
            return vec![Some(da), Some(db)];
        }
        let da = b.map(|(tensor, values)| {
            let mut out = vec![0.; m * k];
            Packed::with_gradient::<true, true, _>(tensor, values, n, k, |p| {
                p.dense::<false, _>(g, &mut out)
            });
            out
        });
        let db = a.map(|a| {
            let mut out = vec![0.; k * n];
            Packed::with_rows(g, m, n, |panel| panel.dense::<true, _>(a, &mut out));
            out
        });
        vec![da, db]
    })
}

pub(super) fn backward(
    g: &[f64],
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    k: usize,
    n: usize,
) -> Vec<Option<Vec<f64>>> {
    let rows = g.len() / n;
    // Narrow heads can use the same vector accumulators across input
    // features, widening directly to the autograd buffer on the last store.
    let head = cfg!(target_feature = "fma") && k >= 64 && (8..=32).contains(&n) && rows >= 32;
    Tensor::with_f32_seed(g, |g| {
        let widen = |data: Vec<f32>| data.into_iter().map(f64::from).collect();
        if x.requires_grad()
            && w.requires_grad()
            && let workers = pair_threads(rows, k, n)
            && workers > 1
            && let Some(mut result) = x.with_f32_data(|input| {
                if super::sampled_zero_percent(input) >= 95 {
                    return None;
                }
                let mut dx = vec![0.; rows * k];
                let mut dw = super::JoinGradients::weight(n * k);
                let contract = |a: &Packed| {
                    Packed::with_gradient::<false, false, _>(x, input, rows, k, |b| {
                        paired_rows(workers, (a, g, &mut dx), (b, g, &mut dw))
                    })
                };
                w.with_f32_data(|v| Packed::with_gradient::<false, true, _>(w, v, n, k, contract));
                Some(vec![Some(dx), Some(dw)])
            })
        {
            if let Some(b) = b {
                result.push(b.requires_grad().then(|| widen(bias_grad(g, n))));
            }
            return result;
        }
        let (input, weight) = (x, w);
        let dx = x.requires_grad().then(|| {
            w.with_f32_data(|w| {
                if head || super::use_panels(rows, k, n) {
                    return Packed::with_gradient::<false, true, _>(weight, w, n, k, |packed| {
                        if head || packed.use_dense(rows) {
                            let mut dx = vec![0.; rows * k];
                            packed.dense::<false, _>(g, &mut dx);
                            return dx;
                        }
                        let mut dx = vec![0.; rows * k];
                        packed.run(g, &mut dx);
                        widen(dx)
                    });
                }
                let mut dx = vec![0.; rows * k];
                for (out, up) in dx.chunks_exact_mut(k).zip(g.chunks_exact(n)) {
                    for (&a, weights) in up.iter().zip(w.chunks_exact(k)) {
                        for (v, &weight) in out.iter_mut().zip(weights) {
                            *v = accumulate(*v, a, weight);
                        }
                    }
                }
                widen(dx)
            })
        });
        let dw = w.requires_grad().then(|| {
            x.with_f32_data(|x| {
                if rows == 1 {
                    // The engine stores leaf gradients as doubles. A rank-one
                    // update can widen each rounded product straight into its slot.
                    let mut dw = Vec::with_capacity(k * n);
                    for &a in g.iter() {
                        dw.extend(x.iter().map(|&b| f64::from(accumulate(0., a, b))));
                    }
                    return dw;
                }
                if let Some(spikes) = SpikeRows::detect(x, k, n)
                    && super::all_finite(g)
                {
                    return spikes.weight_grad(g, k, n);
                }
                if head || super::use_panels(rows, k, n) {
                    return Packed::with_gradient::<false, false, _>(input, x, rows, k, |packed| {
                        if head || packed.use_dense(n) {
                            let mut dw = super::JoinGradients::weight(k * n);
                            packed.dense::<true, _>(g, &mut dw);
                            return dw;
                        }
                        let mut dw = vec![0.; k * n];
                        let mut gt = vec![0.; g.len()];
                        for (j, col) in gt.chunks_exact_mut(rows).enumerate() {
                            for (v, row) in col.iter_mut().zip(g.chunks_exact(n)) {
                                *v = row[j];
                            }
                        }
                        packed.run(&gt, &mut dw);
                        widen(dw)
                    });
                }
                let mut dw = vec![0.; k * n];
                for (up, input) in g.chunks_exact(n).zip(x.chunks_exact(k)) {
                    for (&a, row) in up.iter().zip(dw.chunks_exact_mut(k)) {
                        for (v, &b) in row.iter_mut().zip(input) {
                            *v = accumulate(*v, a, b);
                        }
                    }
                }
                widen(dw)
            })
        });
        let mut v = vec![dx, dw];
        if let Some(b) = b {
            v.push(b.requires_grad().then(|| widen(bias_grad(g, n))));
        }
        v
    })
}

/// Build dx = g W and dw = gᵀ x with the same accumulation as the numerical
/// VJP. Calling affine with explicit transposes also keeps these contractions
/// differentiable for the next reverse pass.
pub(super) fn graph_vjp(
    g: &Tensor,
    x: &Tensor,
    w: &Tensor,
    has_bias: bool,
) -> Result<Vec<Option<Tensor>>> {
    let shape = w.shape();
    let (n, k) = (shape[0], shape[1]);
    let rows = x.numel() / k;
    let g = g.reshape(&[rows, n])?.to_dtype(DType::F32)?;
    let x_shape = x.shape();
    let x = x.reshape(&[rows, k])?;
    with_linear_precision(LinearPrecision::Float32, || {
        let dx = super::affine(&g, &w.transpose(0, 1)?, None, None)?.reshape(&x_shape)?;
        // Empty contractions have no input-feature dimension for affine.
        let gt = g.transpose(0, 1)?;
        let dw = if rows == 0 {
            gt.matmul(&x)?
        } else {
            super::affine(&gt, &x.transpose(0, 1)?, None, None)?
        };
        let mut contributions = vec![Some(dx), Some(dw)];
        if has_bias {
            let db = if rows == 0 {
                g.sum_axis(0, false)?
            } else {
                let ones = Tensor::full(&[rows], 1., DType::F32)?;
                super::affine(&ones, &gt, None, None)?
            };
            contributions.push(Some(db));
        }
        Ok(contributions)
    })
}
