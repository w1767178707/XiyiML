//! A bounded pool for medium matrix products. Jobs own their numeric buffers;
//! Tensor handles and autograd graphs never leave the caller's thread.
use std::{
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{Arc, Mutex, mpsc},
};

type Job = Box<dyn FnOnce() + Send>;
static WORKERS: Mutex<Vec<mpsc::Sender<Job>>> = Mutex::new(Vec::new());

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
    if !(minimum..8_388_608).contains(&work) || rows < 16 {
        return 1;
    }
    super::super::num_threads().min(4).min(work / 524_288)
}

/// Keep separate output slices in their original row order. The first block
/// runs on the caller while the pool completes the remaining independent rows.
pub(crate) fn collect<T: Send + 'static>(
    rows: usize,
    width: usize,
    tile: usize,
    count: usize,
    compute: impl Fn(Range<usize>) -> Vec<T> + Send + Sync + 'static,
) -> Vec<T> {
    let tiles = rows.div_ceil(tile);
    let count = count.min(tiles).max(1);
    if count == 1 {
        return super::super::with_thread_budget(1, || compute(0..rows));
    }
    let offset = |i: usize| ((tiles / count * i + i.min(tiles % count)) * tile).min(rows);
    let compute = Arc::new(compute);
    let mut pending = Vec::with_capacity(count - 1);
    {
        let mut workers = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        for i in 0..count - 1 {
            if i == workers.len() {
                let (tx, rx) = mpsc::channel::<Job>();
                std::thread::spawn(move || {
                    for job in rx {
                        job();
                    }
                });
                workers.push(tx);
            }
            let compute = Arc::clone(&compute);
            let (tx, rx) = mpsc::sync_channel(1);
            let range = offset(i + 1)..offset(i + 2);
            workers[i]
                .send(Box::new(move || {
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        super::super::with_thread_budget(1, || compute(range))
                    }));
                    // The caller can immediately refill shared weight panels.
                    drop(compute);
                    let _ = tx.send(result);
                }))
                .expect("matrix worker stopped");
            pending.push(rx);
        }
    }
    let mut output = super::super::with_thread_budget(1, || compute(0..offset(1)));
    output.reserve_exact(rows * width - output.len());
    for rx in pending {
        match rx.recv().expect("matrix worker stopped") {
            Ok(mut part) => output.append(&mut part),
            Err(panic) => resume_unwind(panic),
        }
    }
    output
}
