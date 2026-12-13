//! Safe CPU kernel configuration. Tensor graphs stay local; kernels parallelize
//! borrowed numeric slices without sharing graph nodes or introducing locks.
pub(crate) mod linear;
use crate::{Error, Result};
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
    static LINEAR_PRECISION: std::cell::Cell<LinearPrecision> = const {
        std::cell::Cell::new(LinearPrecision::Float64)
    };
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
impl Matmul {
    pub fn run(&self, a: &[f64], b: &[f64], out: &mut [f64]) {
        if out.is_empty() || self.k == 0 {
            return;
        }
        if linear::use_panels(self.m, self.k, self.n)
            && self.m.saturating_mul(self.k).saturating_mul(self.n) >= 1_048_576
        {
            let mut cached = None;
            for ((&ai, &bi), result) in self
                .batches_a
                .iter()
                .zip(&self.batches_b)
                .zip(out.chunks_exact_mut(self.m * self.n))
            {
                let (source, packed) = cached.get_or_insert_with(|| (bi, self.pack_rhs(b, bi)));
                if *source != bi {
                    *source = bi;
                    *packed = self.pack_rhs(b, bi);
                }
                let a = &a[ai * self.m * self.k..][..self.m * self.k];
                packed.run(a, result, false);
            }
            return;
        }
        // Amortize scoped thread creation for a batch of small matrix products.
        linear::row_groups(out, self.k, self.n, 1, 1_048_576, |first, part| {
            self.rows(a, b, part, first)
        });
    }

    fn pack_rhs(&self, b: &[f64], batch: usize) -> linear::Packed {
        let b = &b[batch * self.k * self.n..][..self.k * self.n];
        linear::Packed::from_rows(b, self.k, self.n)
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

    pub fn backward(&self, a: &[f64], b: &[f64], grad: &[f64]) -> Vec<Vec<f64>> {
        let mut da = vec![0.; a.len()];
        let mut db = vec![0.; b.len()];
        // Independent matrices can write each complete contraction directly.
        // Broadcast gradients keep the original cross-batch summation order.
        if linear::use_panels(self.m, self.k, self.n)
            && a.len() / self.m / self.k == self.batches_a.len()
            && b.len() / self.k / self.n == self.batches_b.len()
        {
            for (batch, (&ai, &bi)) in self.batches_a.iter().zip(&self.batches_b).enumerate() {
                let ar = ai * self.m * self.k..(ai + 1) * self.m * self.k;
                let br = bi * self.k * self.n..(bi + 1) * self.k * self.n;
                let g = &grad[batch * self.m * self.n..][..self.m * self.n];
                linear::Packed::new(&b[br.clone()], self.n, self.k).run(
                    g,
                    &mut da[ar.clone()],
                    false,
                );
                linear::Packed::from_rows(g, self.m, self.n).run_transposed(&a[ar], &mut db[br]);
            }
            return vec![da, db];
        }
        for (batch, (&ai, &bi)) in self.batches_a.iter().zip(&self.batches_b).enumerate() {
            let b_offset = bi * self.k * self.n;
            let b = &b[b_offset..b_offset + self.k * self.n];
            let db = &mut db[b_offset..b_offset + b.len()];
            for i in 0..self.m {
                let a_offset = (ai * self.m + i) * self.k;
                let grad_offset = (batch * self.m + i) * self.n;
                let upstream = &grad[grad_offset..grad_offset + self.n];
                for (p, (weights, dw)) in b
                    .chunks_exact(self.n)
                    .zip(db.chunks_exact_mut(self.n))
                    .enumerate()
                {
                    let av = a[a_offset + p];
                    let dx = &mut da[a_offset + p];
                    for (&gv, &weight) in upstream.iter().zip(weights) {
                        *dx += gv * weight;
                    }
                    for (&gv, value) in upstream.iter().zip(dw) {
                        *value += gv * av;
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
