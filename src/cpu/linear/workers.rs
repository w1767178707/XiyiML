//! A bounded pool for dense matrix products. Jobs own their numeric buffers;
//! Tensor handles and autograd graphs never leave the caller's thread.
use std::{
    cell::Cell,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread::LocalKey,
};

type Job = Box<dyn FnOnce() + Send>;
static WORKERS: Mutex<Vec<mpsc::Sender<Job>>> = Mutex::new(Vec::new());

const SPARE_BYTES: usize = 2 << 20;

// Limit the number of times each worker streams the same RHS.
fn block_rows(rows: usize, tile: usize, count: usize) -> usize {
    let parts = if count > 4 { 4 } else { 8 };
    rows.div_ceil(count * parts)
        .next_multiple_of(tile)
        .min(rows)
}

// The first block goes directly into the final allocation. Charge only
// rows returned by workers against the spare-buffer budget, so matrices
// with a short tail can use the same resident team as aligned matrices.
fn dense_team(rows: usize, inputs: usize, outputs: usize) -> Option<usize> {
    let team = super::super::num_threads().min(32);
    let work = rows.saturating_mul(inputs).saturating_mul(outputs);
    (!cfg!(target_feature = "avx")
        && team >= 8
        && rows.min(inputs).min(outputs) >= 128
        && (super::PANEL_WORK..=4 * super::PANEL_WORK).contains(&work)
        && rows * inputs <= SPARE_BYTES / size_of::<f64>()
        && (rows - block_rows(rows, super::TILE_ROWS, team)) * outputs
            <= SPARE_BYTES / size_of::<f64>())
    .then_some(team)
}

pub(super) fn projection_count(rows: usize, inputs: usize, outputs: usize, tracked: bool) -> usize {
    dense_team(rows, inputs, outputs)
        .unwrap_or_else(|| forward_count(rows, inputs, outputs, tracked))
}

pub(super) fn wide_count(rows: usize, inputs: usize, outputs: usize) -> usize {
    dense_team(rows, inputs, outputs).unwrap_or_else(|| count(rows, inputs, outputs))
}

pub(super) fn forward_count(rows: usize, inputs: usize, outputs: usize, tracked: bool) -> usize {
    // Forward workers share cached weights and return compact F32 rows. The
    // smaller result amortizes dispatch earlier than a full F64 weight VJP.
    let work = rows.saturating_mul(inputs).saturating_mul(outputs);
    if rows >= 32 && inputs >= 64 && outputs >= 32 && (524_288..=2_097_152).contains(&work) {
        let team = super::super::num_threads().min(4);
        // Tracked projections refill weights after each update. Keep the
        // lower dispatch threshold within the measured four-worker band.
        if !tracked
            || (cfg!(target_feature = "avx")
                && team == 4
                && outputs >= 64
                && (1_048_576..=1_572_864).contains(&work))
        {
            return team;
        }
    }
    count(rows, inputs, outputs)
}

pub(super) fn count(rows: usize, inputs: usize, outputs: usize) -> usize {
    let work = rows.saturating_mul(inputs).saturating_mul(outputs);
    // Native AVX row kernels finish smaller contractions more cheaply on
    // their calling thread; portable kernels amortize dispatch earlier.
    let minimum = if cfg!(target_feature = "avx") {
        3_145_728
    } else {
        1_048_576
    };
    // Medium dense layers still benefit from worker reuse at 8 Mi MACs.
    // A skinny projection would copy too many values for that much compute.
    let limit = if !cfg!(target_feature = "avx")
        && rows.min(inputs).min(outputs) >= 128
        && super::super::num_threads() <= 4
    {
        // Keep the resident team for 256 x 512 x 512 training. Launching
        // scoped threads per projection costs more than the copies here.
        128 * 1024 * 1024
    } else if rows.min(inputs).min(outputs) >= 32 {
        16_777_216
    } else {
        8_388_608
    };
    if !(minimum..limit).contains(&work) || rows < 16 {
        return 1;
    }
    super::super::num_threads().min(4).min(work / 524_288)
}

// The calling thread owns a bounded set of reusable worker outputs.
// A worker receives its buffer by value, writes every row, and sends
// ownership back. No references cross the worker channel.
thread_local! {
    static SINGLE_ROWS: Cell<Vec<Vec<f32>>> = const { Cell::new(Vec::new()) };
    static WIDE_ROWS: Cell<Vec<Vec<f64>>> = const { Cell::new(Vec::new()) };
}

pub(crate) struct Outputs<T: 'static> {
    spare: &'static LocalKey<Cell<Vec<Vec<T>>>>,
    prefix: fn(usize, usize) -> Vec<T>,
}

fn prefix<T: Default + Clone>(capacity: usize, len: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(capacity);
    out.resize(len, T::default());
    out
}

pub(crate) const SINGLE: Outputs<f32> = Outputs {
    spare: &SINGLE_ROWS,
    prefix,
};
pub(crate) const WIDE: Outputs<f64> = Outputs {
    spare: &WIDE_ROWS,
    prefix,
};
pub(super) const WEIGHT: Outputs<f64> = Outputs {
    spare: &WIDE_ROWS,
    prefix: super::JoinGradients::weight_prefix,
};

// Queue only owned jobs. Drop each closure (and thus its weight references)
// before returning its result so the caller can immediately refill the cache.
fn launch<R, F>(jobs: impl Iterator<Item = F>) -> Vec<mpsc::Receiver<std::thread::Result<R>>>
where
    R: Send + 'static,
    F: FnOnce() -> R + Send + 'static,
{
    let mut pending = Vec::with_capacity(jobs.size_hint().0);
    let mut workers = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
    for (i, job) in jobs.enumerate() {
        if i == workers.len() {
            let (tx, rx) = mpsc::channel::<Job>();
            std::thread::spawn(move || {
                for job in rx {
                    job();
                }
            });
            workers.push(tx);
        }
        let (tx, rx) = mpsc::sync_channel(1);
        workers[i]
            .send(Box::new(move || {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    super::super::with_thread_budget(1, job)
                }));
                let _ = tx.send(result);
            }))
            .expect("matrix worker stopped");
        pending.push(rx);
    }
    pending
}

fn join<R>(pending: Vec<mpsc::Receiver<std::thread::Result<R>>>) -> impl Iterator<Item = R> {
    pending.into_iter().map(|rx| {
        rx.recv()
            .expect("matrix worker stopped")
            .unwrap_or_else(|e| resume_unwind(e))
    })
}

fn destination<T: Default + Copy>(part: &mut Vec<T>, len: usize) -> &mut [T] {
    if part.len() < len {
        part.reserve_exact(len - part.len());
        part.resize(len, T::default());
    }
    &mut part[..len]
}

impl<T: Copy + Default + Send + 'static> Outputs<T> {
    /// The first block runs on the caller. The kernel must overwrite
    /// every output, including partial tiles and all-zero input rows.
    pub(crate) fn collect(
        &self,
        rows: usize,
        width: usize,
        tile: usize,
        count: usize,
        compute: impl Fn(Range<usize>, &mut [T]) + Send + Sync + 'static,
    ) -> Vec<T> {
        let tiles = rows.div_ceil(tile);
        let count = count.min(tiles).max(1);
        let mut blocks = self.spare.take();
        let offset = |i: usize| ((tiles / count * i + i.min(tiles % count)) * tile).min(rows);
        let compute = Arc::new(compute);
        let pending = launch((1..count).map(|i| {
            let compute = Arc::clone(&compute);
            let range = offset(i)..offset(i + 1);
            let mut part = blocks.pop().unwrap_or_default();
            move || {
                let len = range.len() * width;
                compute(range, destination(&mut part, len));
                (part, len)
            }
        }));
        let mut output = (self.prefix)(rows * width, offset(1) * width);
        super::super::with_thread_budget(1, || compute(0..offset(1), &mut output));
        for (part, len) in join(pending) {
            output.extend_from_slice(&part[..len]);
            blocks.push(part);
        }
        self.recycle(blocks);
        output
    }

    // A static split makes a whole contraction wait for its slowest core.
    // On large jobs each worker can instead claim additional complete rows.
    // The first rows stay on the caller for gradient storage reuse.
    pub(super) fn contract(
        &self,
        [rows, inner, width]: [usize; 3],
        tile: usize,
        count: usize,
        compute: impl Fn(Range<usize>, &mut [T]) + Send + Sync + 'static,
    ) -> Vec<T> {
        if count < 2 || rows.saturating_mul(width).saturating_mul(inner) < super::PANEL_WORK {
            return self.collect(rows, width, tile, count, compute);
        }
        let block = block_rows(rows, tile, count);
        // Each range owns its destination, including the short last range.
        // A zero length marks an unpublished block. The mutex publishes
        // both the length and its values, so claiming only needs uniqueness.
        let mut blocks = self.spare.take();
        let slots = Arc::new(
            (block..rows)
                .step_by(block)
                .map(|_| Mutex::new((blocks.pop().unwrap_or_default(), 0)))
                .collect::<Vec<_>>(),
        );
        blocks.clear();
        let compute = Arc::new(compute);
        let claim = Arc::new({
            let next = AtomicUsize::new(0);
            let slots = Arc::clone(&slots);
            let compute = Arc::clone(&compute);
            move || {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(index) else {
                    return false;
                };
                let start = (index + 1) * block;
                let range = start..(start + block).min(rows);
                let len = range.len() * width;
                let mut slot = slot.lock().unwrap();
                compute(range, destination(&mut slot.0, len));
                slot.1 = len;
                true
            }
        });
        let pending = launch((1..count).map(|_| {
            let claim = Arc::clone(&claim);
            move || while claim() {}
        }));
        let mut output = (self.prefix)(rows * width, block * width);
        super::super::with_thread_budget(1, || compute(0..block, &mut output));
        // Copy completed prefixes while other workers are still computing.
        // A slow early block never stalls the caller from claiming more work.
        let mut drain = || {
            while let Some(slot) = slots.get(blocks.len()) {
                let Ok(mut slot) = slot.try_lock() else { break };
                if slot.1 == 0 {
                    break;
                }
                output.extend_from_slice(&slot.0[..slot.1]);
                blocks.push(std::mem::take(&mut slot.0));
            }
        };
        super::super::with_thread_budget(1, || {
            while claim() {
                drain();
            }
        });
        for () in join(pending) {}
        drain();
        debug_assert_eq!(output.len(), rows * width);
        // Pop the short final tile last when this shape is reused.
        blocks.reverse();
        self.recycle(blocks);
        output
    }

    fn recycle(&self, blocks: Vec<Vec<T>>) {
        if blocks.iter().map(Vec::capacity).sum::<usize>() <= SPARE_BYTES / size_of::<T>() {
            self.spare.set(blocks);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_rows_preserve_order_and_exclude_larger_previous_tails() {
        let _ = WIDE.collect(128, 257, 2, 4, |_, out| out.fill(f64::NAN));
        for (rows, cols, count) in [(73, 11, 2), (19, 103, 4), (47, 97, 3)] {
            let values = WEIGHT.collect(rows, cols, 2, count, move |range, out| {
                assert_eq!(out.len(), range.len() * cols);
                for (i, value) in out.iter_mut().enumerate() {
                    *value = (range.start * cols + i) as f64;
                }
            });
            assert_eq!(values.len(), rows * cols);
            assert!(values.iter().enumerate().all(|(i, &v)| v == i as f64));
        }
        assert!(!WIDE_ROWS.take().is_empty());
        let _ = WIDE.collect(1024, 512, 2, 4, |_, out| out.fill(1.));
        assert!(WIDE_ROWS.take().is_empty());
    }

    #[test]
    fn each_dynamic_range_is_written_once_when_a_partial_block_changes_size() {
        // Exercise the F32 output pool with several complete and incomplete
        // final tiles. Reused buffers can be longer than the published rows.
        const WIDTH: usize = 33;
        for rows in [132, 129, 135, 131] {
            let visits = Arc::new((0..rows).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
            let seen = Arc::clone(&visits);
            let values = SINGLE.contract([rows, 8192, WIDTH], 4, 16, move |range, dst| {
                assert_eq!(range.start % 4, 0);
                if range.start % 16 == 4 {
                    std::thread::yield_now();
                }
                for (i, row) in range.zip(dst.as_chunks_mut::<WIDTH>().0) {
                    seen[i].fetch_add(1, Ordering::Relaxed);
                    row.fill((rows + i) as f32);
                }
            });
            assert_eq!(values.len(), rows * WIDTH);
            assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
            assert!(
                values
                    .iter()
                    .enumerate()
                    .all(|(i, &x)| x == (rows + i / WIDTH) as f32)
            );
        }
    }

    #[test]
    fn dynamic_ranges_reassemble_partial_rows_after_shape_changes() {
        for (rows, inner, cols) in [(256, 512, 512), (513, 129, 513), (129, 513, 513)] {
            let result = WIDE.contract([rows, inner, cols], 2, 4, move |range, out| {
                assert_eq!(range.start % 2, 0);
                assert_eq!(out.len(), range.len() * cols);
                for (v, i) in out.iter_mut().zip(range.start * cols..) {
                    *v = (i + rows) as f64;
                }
            });
            assert_eq!(result.len(), rows * cols);
            assert!(
                result
                    .iter()
                    .enumerate()
                    .all(|(i, &x)| x == (i + rows) as f64)
            );
        }
    }
}
