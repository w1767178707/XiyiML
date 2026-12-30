//! Safe CPU kernel configuration. Tensor graphs stay local; kernels parallelize
//! borrowed numeric slices without sharing graph nodes.
mod exact;
pub(crate) mod linear;
use crate::{Error, Result};
#[doc(hidden)]
pub use linear::cache_online_input;
pub(crate) use linear::row_groups;
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) fn try_row_groups<T: Send>(
    out: &mut [T],
    inputs: usize,
    outputs: usize,
    per_worker: usize,
    compute: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    let error = std::sync::OnceLock::new();
    row_groups(out, inputs, outputs, 1, per_worker, |start, chunk| {
        if let Err(e) = compute(start, chunk) {
            let _ = error.set(e);
        }
    });
    error.into_inner().map_or(Ok(()), Err)
}

/// Accumulation for same-dtype F32 CPU Linear layers and functional Linear.
/// Float64 preserves the default dot-product and bias rounding. Float32 uses
/// single-precision forward and numerical VJP contractions, with fused multiply-add
/// on builds that target FMA. Differentiable VJPs use the same F32 contractions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LinearPrecision {
    #[default]
    Float64,
    Float32,
}
thread_local! {
    static THREAD_BUDGET: Cell<usize> = const { Cell::new(usize::MAX) };
    static SINGLE_VJP: Cell<bool> = const { Cell::new(false) };
    static MATMUL_PRECISION: Cell<MatmulPrecision> = const { Cell::new(MatmulPrecision::Float64) };
    static LINEAR_PRECISION: std::cell::Cell<LinearPrecision> = const {
        std::cell::Cell::new(LinearPrecision::Float64)
    };
}

/// Accumulation preference for packed F32 matrix products.
pub type MatmulPrecision = LinearPrecision;

pub fn matmul_precision() -> MatmulPrecision {
    MATMUL_PRECISION.get()
}

/// Select F32 or widened F64 accumulation for packed F32 matmul forwards.
/// Small scalar products and numerical gradients retain their wider sums.
/// This setting is independent of the Linear policy and local to this thread.
pub fn with_matmul_precision<T>(policy: MatmulPrecision, f: impl FnOnce() -> T) -> T {
    struct Restore(MatmulPrecision);
    impl Drop for Restore {
        fn drop(&mut self) {
            MATMUL_PRECISION.set(self.0);
        }
    }
    let _restore = Restore(MATMUL_PRECISION.replace(policy));
    f()
}

/// Run F32 Linear layers and packed matrix products with single-precision
/// accumulation. This scope leaves F64 tensors unchanged and restores both
/// policies on return or panic. Linear and large, dense single-matrix
/// products (including a shared RHS) retain this precision for numerical
/// VJPs. Use the individual policies for widened matmul gradients.
pub fn with_fast_f32<T>(f: impl FnOnce() -> T) -> T {
    with_single_vjp(true, || {
        with_linear_precision(LinearPrecision::Float32, || {
            with_matmul_precision(MatmulPrecision::Float32, f)
        })
    })
}

pub(crate) fn single_vjp() -> bool {
    SINGLE_VJP.get()
}

pub(crate) fn with_single_vjp<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SINGLE_VJP.set(self.0);
        }
    }
    let _restore = Restore(SINGLE_VJP.replace(enabled));
    f()
}

/// Dot product for row reductions. Accumulate independent partial sums in
/// double precision even for a single-precision saved tensor.
#[inline]
pub(crate) fn row_dot<A: Copy + Into<f64>, T: Copy + Into<f64>>(a: &[A], b: &[T]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (left, at) = a.as_chunks::<4>();
    let (right, bt) = b.as_chunks::<4>();
    let mut sums = [0.; 4];
    for (u, v) in left.iter().zip(right) {
        for j in 0..4 {
            sums[j] += u[j].into() * v[j].into();
        }
    }
    sums.into_iter().sum::<f64>()
        + at.iter()
            .zip(bt)
            .map(|(&u, &v)| u.into() * v.into())
            .sum::<f64>()
}

/// Current thread's F32 Linear accumulation policy.
pub fn linear_precision() -> LinearPrecision {
    LINEAR_PRECISION.get()
}

/// Use a precision policy within this callback. A numerical backward pass uses
/// the policy captured by its forward, even after the scope has ended. Nested
/// scopes and unwinding restore the previous policy.
pub fn with_linear_precision<T>(policy: LinearPrecision, f: impl FnOnce() -> T) -> T {
    struct Restore(LinearPrecision);
    impl Drop for Restore {
        fn drop(&mut self) {
            LINEAR_PRECISION.set(self.0);
        }
    }
    let _restore = Restore(LINEAR_PRECISION.replace(policy));
    f()
}
static THREADS: AtomicUsize = AtomicUsize::new(0);
/// Effective parallel kernel limit on the current thread.
pub fn num_threads() -> usize {
    let n = THREADS.load(Ordering::Relaxed);
    let global = if n == 0 {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        n
    };
    global.min(THREAD_BUDGET.get())
}

pub(crate) fn with_thread_budget<T>(limit: usize, f: impl FnOnce() -> T) -> T {
    debug_assert!(limit > 0);
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            THREAD_BUDGET.set(self.0);
        }
    }
    let _restore = Restore(THREAD_BUDGET.replace(THREAD_BUDGET.get().min(limit)));
    f()
}

/// Set the process-wide upper bound for parallel CPU kernels.
pub fn set_num_threads(n: usize) -> Result<()> {
    if n == 0 || n > 256 {
        return Err(Error::InvalidArgument(
            "CPU thread count must be 1..=256".into(),
        ));
    }
    THREADS.store(n, Ordering::Relaxed);
    Ok(())
}

pub(crate) struct Matmul {
    pub batches_a: Vec<usize>,
    pub batches_b: Vec<usize>,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

struct RhsPanels {
    identity: u64,
    version: u64,
    single: bool,
    matrices: Vec<std::sync::OnceLock<linear::MatmulPanel>>,
}

thread_local! {
    static LAST_RHS: Cell<Option<RhsPanels>> = const { Cell::new(None) };
}

impl Matmul {
    pub fn use_single_vjp(&self) -> bool {
        single_vjp()
            && matmul_precision() == MatmulPrecision::Float32
            && self.batches_a.len() == 1
            && self.m.min(self.k).min(self.n) >= 96
            && self.m.saturating_mul(self.k).saturating_mul(self.n) >= 4_194_304
    }

    pub fn packed_f32(&self) -> bool {
        linear::use_affine_panels(self.m, self.k, self.n)
    }

    // Ordered F64 sums remain the default. The selected precision travels
    // with the packing job, including on worker threads.
    pub fn run_f32(&self, lhs: &crate::Tensor, a: &[f32], rhs: &crate::Tensor, out: &mut [f32]) {
        // Retain at most one 8 MiB packed operand per caller, never a graph.
        // Views have distinct identities and share their storage's version.
        let (left, right, size) = (self.m * self.k, self.k * self.n, self.m * self.n);
        let matrices = rhs.numel() / right;
        let single = matmul_precision() == MatmulPrecision::Float32
            || (self.m.min(self.n) >= 64 && self.k >= 32 && exact::product(lhs, rhs, self.k));
        let (lanes, limit) = if single {
            (16, 2_097_152)
        } else {
            (8, 1_048_576)
        };
        let cacheable = self
            .n
            .next_multiple_of(lanes)
            .saturating_mul(self.k)
            .saturating_mul(matrices)
            <= limit;
        if right < 65_536 || !cacheable {
            if single {
                return rhs.with_f32_data(|b| {
                    self.matrix_groups(out, self.k, size, |first, chunk| {
                        for (i, dst) in chunk.chunks_exact_mut(size).enumerate() {
                            let a0 = self.batches_a[first + i] * left;
                            let b0 = self.batches_b[first + i] * right;
                            linear::MatmulPanel::uncached_single(
                                &b[b0..b0 + right],
                                self.k,
                                self.n,
                                &a[a0..a0 + left],
                                dst,
                            );
                        }
                    })
                });
            }
            return rhs
                .with_f32_data(|b| self.packed(a, b, out, |w, x, y| w.run_f32_output(x, y, None)));
        }
        let identity = rhs.cache_identity();
        let version = rhs.version();
        // Refill old storage on a version change. The first worker that needs
        // a RHS matrix takes its buffers, then packs outside the lock.
        let mut reusable = Vec::new();
        let cached = LAST_RHS
            .take()
            .filter(|p| p.identity == identity && p.single == single)
            .and_then(|p| {
                if p.version == version {
                    Some(p)
                } else {
                    reusable = p
                        .matrices
                        .into_iter()
                        .map(|m| std::sync::Mutex::new(m.into_inner()))
                        .collect();
                    None
                }
            });
        let hit = cached.is_some();
        let packed = cached.unwrap_or_else(|| RhsPanels {
            single,
            identity,
            version,
            matrices: (0..matrices).map(|_| std::sync::OnceLock::new()).collect(),
        });
        // Share one row queue across uneven batches, including the first call.
        // OnceLock lets adjacent workers safely share a newly packed matrix.
        let split = self.batches_b.len() > 1
            && out.len().saturating_mul(self.k) >= 32 * 1024 * 1024
            && !(self.batches_b.len().is_multiple_of(num_threads().min(32))
                && self.batches_b.iter().copied().eq(0..self.batches_b.len()));
        let mut run = |b: Option<&[f32]>| {
            let weights = |batch: usize| {
                let bi = self.batches_b[batch];
                let slot = &packed.matrices[bi];
                match b {
                    Some(b) => slot.get_or_init(|| {
                        let raw = &b[bi * right..][..right];
                        if let Some(mut p) = reusable.get(bi).and_then(|m| m.lock().unwrap().take())
                        {
                            p.refill(raw);
                            p
                        } else {
                            linear::MatmulPanel::new(raw, self.k, self.n, single)
                        }
                    }),
                    None => slot
                        .get()
                        .expect("each RHS matrix participates in a nonempty product"),
                }
            };
            if split {
                linear::panel_groups(out, self.k, self.n, 6, 4_194_304, |mut row, mut dst| {
                    while !dst.is_empty() {
                        let batch = row / self.m;
                        let local = row % self.m;
                        let rows = (self.m - local).min(dst.len() / self.n);
                        let (block, rest) = dst.split_at_mut(rows * self.n);
                        let start = self.batches_a[batch] * left + local * self.k;
                        weights(batch).apply(&a[start..start + rows * self.k], block);
                        row += rows;
                        dst = rest;
                    }
                });
            } else {
                self.matrix_groups(out, self.k, size, |first, chunk| {
                    for (offset, result) in chunk.chunks_exact_mut(size).enumerate() {
                        let ai = self.batches_a[first + offset];
                        weights(first + offset).apply(&a[ai * left..][..left], result);
                    }
                });
            }
        };
        if hit {
            run(None);
        } else {
            rhs.with_f32_data(|b| run(Some(b)));
        }
        LAST_RHS.set(Some(packed));
    }

    fn packed<T: Copy + Into<f64> + Send + Sync>(
        &self,
        a: &[T],
        b: &[T],
        out: &mut [T],
        multiply: impl Fn(&linear::Packed, &[T], &mut [T]) + Sync,
    ) {
        let (left, right, size) = (self.m * self.k, self.k * self.n, self.m * self.n);
        let batches = |first: usize, chunk: &mut [T]| {
            let mut cached = None;
            for (offset, result) in chunk.chunks_exact_mut(size).enumerate() {
                let ai = self.batches_a[first + offset];
                let bi = self.batches_b[first + offset];
                let pack = || linear::Packed::from_rows(&b[bi * right..][..right], self.k, self.n);
                let (source, rhs) = cached.get_or_insert_with(|| (bi, pack()));
                if *source != bi {
                    *source = bi;
                    rhs.refill_rows(&b[bi * right..][..right]);
                }
                multiply(rhs, &a[ai * left..][..left], result);
            }
        };
        self.matrix_groups(out, self.k, size, batches);
    }

    fn matrix_groups<T: Send>(
        &self,
        out: &mut [T],
        inner: usize,
        size: usize,
        compute: impl Fn(usize, &mut [T]) + Sync,
    ) {
        let count = out.len() / size;
        // A balanced batch can parallelize packing too. Keep row parallelism for
        // large uneven batches and preserve reuse of a broadcast right operand.
        if count > 1
            && (size.saturating_mul(inner) < 8_388_608
                || (count.is_multiple_of(num_threads().min(32))
                    && self.batches_b.iter().copied().eq(0..count)))
        {
            row_groups(out, inner, size, 1, 2_097_152, compute);
        } else {
            compute(0, out);
        }
    }

    pub fn run(&self, a: &[f64], b: &[f64], out: &mut [f64]) {
        if out.is_empty() || self.k == 0 {
            return;
        }
        if linear::use_panels(self.m, self.k, self.n)
            && self.m.saturating_mul(self.k).saturating_mul(self.n) >= 1_048_576
        {
            self.packed(a, b, out, |rhs, x, y| rhs.run(x, y, false));
            return;
        }
        // Amortize scoped thread creation for a batch of small matrix products.
        linear::row_groups(out, self.k, self.n, 1, 1_048_576, |first, part| {
            self.rows(a, b, part, first)
        });
    }

    fn rows(&self, a: &[f64], b: &[f64], out: &mut [f64], start: usize) {
        for (local, row) in out.chunks_mut(self.n).enumerate() {
            let global = start + local;
            let batch = global / self.m;
            let i = global % self.m;
            let ai = self.batches_a[batch] * self.m * self.k + i * self.k;
            let bi = self.batches_b[batch] * self.k * self.n;
            let a = &a[ai..ai + self.k];
            let b = &b[bi..bi + self.k * self.n];
            for (&av, weights) in a.iter().zip(b.chunks_exact(self.n)) {
                for (value, &weight) in row.iter_mut().zip(weights) {
                    *value += av * weight;
                }
            }
        }
    }

    fn gradient_groups(
        &self,
        out: &mut [f64],
        indices: &[usize],
        [m, k, n]: [usize; 3],
        compute: impl Fn(usize, &mut linear::Packed, &mut [f64], bool) + Sync,
    ) {
        let matrix = m * n;
        let shared = out.len() / matrix < indices.len();
        let run = |first: usize, output: &mut [f64]| {
            let mut packed = linear::Packed::scratch(k, n);
            if shared {
                for (i, &batch) in indices.iter().enumerate() {
                    compute(
                        i,
                        &mut packed,
                        &mut output[batch * matrix..][..matrix],
                        true,
                    );
                }
            } else {
                for (i, dst) in output.chunks_exact_mut(matrix).enumerate() {
                    compute(first + i, &mut packed, dst, false);
                }
            }
            packed.recycle_gradient();
        };
        if shared {
            run(0, out);
        } else {
            self.matrix_groups(out, k, matrix, run);
        }
    }

    pub fn backward<T: Copy + Into<f64> + Sync>(
        &self,
        a: Option<&[T]>,
        b: Option<&[T]>,
        grad: &[f64],
        [a_len, b_len]: [usize; 2],
    ) -> Vec<Option<Vec<f64>>> {
        let mut da = b.map(|_| vec![0.; a_len]);
        let mut db = a.map(|_| vec![0.; b_len]);
        if grad.is_empty() {
            return vec![da, db];
        }
        if linear::use_panels(self.m, self.k, self.n) {
            let (m, k, n) = (self.m, self.k, self.n);
            let upstream = |i: usize| &grad[i * m * n..][..m * n];
            if let (Some(b), Some(out)) = (b, &mut da) {
                self.gradient_groups(out, &self.batches_a, [m, n, k], |i, packed, dst, shared| {
                    let rhs = &b[self.batches_b[i] * k * n..][..k * n];
                    packed.refill(rhs);
                    let g = upstream(i);
                    if shared {
                        packed.add_product(g, dst, false);
                    } else {
                        packed.run(g, dst, linear::exact_f32_gradient::<T>(g, k));
                    }
                });
            }
            if let (Some(a), Some(out)) = (a, &mut db) {
                self.gradient_groups(out, &self.batches_b, [k, m, n], |i, packed, dst, shared| {
                    let lhs = &a[self.batches_a[i] * m * k..][..m * k];
                    let g = upstream(i);
                    packed.refill_rows(g);
                    if shared {
                        packed.add_product(lhs, dst, true);
                    } else {
                        packed.run_transposed(lhs, dst, linear::exact_f32_gradient::<T>(g, k));
                    }
                });
            }
            return vec![da, db];
        }
        for (batch, (&ai, &bi)) in self.batches_a.iter().zip(&self.batches_b).enumerate() {
            let b_offset = bi * self.k * self.n;
            let br = b_offset..b_offset + self.k * self.n;
            for i in 0..self.m {
                let a_offset = (ai * self.m + i) * self.k;
                let grad_offset = (batch * self.m + i) * self.n;
                let upstream = &grad[grad_offset..grad_offset + self.n];
                if let (Some(b), Some(da)) = (b, &mut da) {
                    let dx = &mut da[a_offset..a_offset + self.k];
                    for (v, weights) in dx.iter_mut().zip(b[br.clone()].chunks_exact(self.n)) {
                        for (&gv, &weight) in upstream.iter().zip(weights) {
                            *v += gv * weight.into();
                        }
                    }
                }
                if let (Some(a), Some(db)) = (a, &mut db) {
                    let x = &a[a_offset..a_offset + self.k];
                    for (&av, dw) in x.iter().zip(db[br.clone()].chunks_exact_mut(self.n)) {
                        for (&gv, value) in upstream.iter().zip(dw) {
                            *value += gv * av.into();
                        }
                    }
                }
            }
        }
        vec![da, db]
    }
}

#[cfg(test)]
mod thread_tests {
    use super::*;
    use std::{collections::HashSet, sync::Mutex, thread};

    #[test]
    fn row_groups_execute_on_distinct_threads_within_the_nested_limit() {
        let previous = THREADS.swap(4, Ordering::Relaxed);
        struct Restore(usize);
        impl Drop for Restore {
            fn drop(&mut self) {
                THREADS.store(self.0, Ordering::Relaxed);
            }
        }
        let _restore = Restore(previous);
        for budget in [1, 2, 4] {
            let workers = Mutex::new(HashSet::new());
            let mut values = [0; 16];
            with_thread_budget(budget, || {
                with_thread_budget(8, || {
                    assert_eq!(num_threads(), budget);
                    row_groups(&mut values, 1, 1, 1, 1, |start, part| {
                        assert_eq!(num_threads(), 1);
                        workers.lock().unwrap().insert(thread::current().id());
                        for (i, dst) in part.iter_mut().enumerate() {
                            *dst = start + i;
                        }
                    });
                });
            });
            assert_eq!(workers.into_inner().unwrap().len(), budget);
            assert_eq!(values, std::array::from_fn(|i| i));
            assert_eq!(num_threads(), 4);
        }
    }
}
