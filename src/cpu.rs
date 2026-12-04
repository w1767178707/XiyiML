//! Safe CPU kernel configuration. Tensor graphs stay local; kernels parallelize
//! borrowed numeric slices without sharing graph nodes or introducing locks.
pub(crate) mod linear;
use crate::{Error, Result};
use std::sync::atomic::{AtomicUsize, Ordering};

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
pub fn num_threads() -> usize {
    let n = THREADS.load(Ordering::Relaxed);
    if n == 0 {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        n
    }
}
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
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub batches_a: Vec<usize>,
    pub batches_b: Vec<usize>,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}
impl Matmul {
    pub fn run(&self, out: &mut [f64]) {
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
                let (source, packed) = cached.get_or_insert_with(|| (bi, self.pack_rhs(bi)));
                if *source != bi {
                    *source = bi;
                    *packed = self.pack_rhs(bi);
                }
                let a = &self.a[ai * self.m * self.k..][..self.m * self.k];
                packed.run(a, result, false);
            }
            return;
        }
        // Amortize scoped thread creation for a batch of small matrix products.
        linear::row_groups(out, self.k, self.n, 1, 1_048_576, |first, part| {
            self.rows(part, first)
        });
    }

    fn pack_rhs(&self, batch: usize) -> linear::Packed {
        let b = &self.b[batch * self.k * self.n..][..self.k * self.n];
        linear::Packed::from_rows(b, self.k, self.n)
    }

    fn rows(&self, out: &mut [f64], start: usize) {
        for (local, row) in out.chunks_mut(self.n).enumerate() {
            let global = start + local;
            let batch = global / self.m;
            let i = global % self.m;
            let ai = self.batches_a[batch] * self.m * self.k + i * self.k;
            let bi = self.batches_b[batch] * self.k * self.n;
            let a = &self.a[ai..ai + self.k];
            let b = &self.b[bi..bi + self.k * self.n];
            for (&av, weights) in a.iter().zip(b.chunks_exact(self.n)) {
                for (value, &weight) in row.iter_mut().zip(weights) {
                    *value += av * weight;
                }
            }
        }
    }

    pub fn backward(&self, grad: &[f64]) -> Vec<Vec<f64>> {
        let mut da = vec![0.; self.a.len()];
        let mut db = vec![0.; self.b.len()];
        // Independent matrices can write each complete contraction directly.
        // Broadcast gradients keep the original cross-batch summation order.
        if linear::use_panels(self.m, self.k, self.n)
            && self.a.len() / self.m / self.k == self.batches_a.len()
            && self.b.len() / self.k / self.n == self.batches_b.len()
        {
            for (batch, (&ai, &bi)) in self.batches_a.iter().zip(&self.batches_b).enumerate() {
                let ar = ai * self.m * self.k..(ai + 1) * self.m * self.k;
                let br = bi * self.k * self.n..(bi + 1) * self.k * self.n;
                let g = &grad[batch * self.m * self.n..][..self.m * self.n];
                linear::Packed::new(&self.b[br.clone()], self.n, self.k).run(
                    g,
                    &mut da[ar.clone()],
                    false,
                );
                linear::Packed::from_rows(g, self.m, self.n)
                    .run_transposed(&self.a[ar], &mut db[br]);
            }
            return vec![da, db];
        }
        for (batch, (&ai, &bi)) in self.batches_a.iter().zip(&self.batches_b).enumerate() {
            let b_offset = bi * self.k * self.n;
            let b = &self.b[b_offset..b_offset + self.k * self.n];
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
                    let av = self.a[a_offset + p];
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
