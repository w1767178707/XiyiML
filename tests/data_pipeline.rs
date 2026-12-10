use std::{
    collections::HashMap,
    rc::Rc,
    sync::{
        Arc, Barrier, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};
use xiyiml::{DType, Error, Result, Tensor, data::*, random::Rng};

fn fixtures() -> HashMap<&'static str, Vec<i64>> {
    include_str!("fixtures/data_pipeline_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('=').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|v| !v.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn dataset() -> Result<TensorDataset> {
    TensorDataset::new(
        Tensor::from_i64((0..10).map(|i| (1_i64 << 53) + i).collect(), vec![5, 2])?,
        Tensor::from_bool(vec![true, false, true, false, true], vec![5])?,
    )
}
fn flatten(dataset: &impl Dataset) -> Result<(Vec<i64>, Vec<i64>)> {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..dataset.len() {
        let s = dataset.get(i)?;
        x.extend(s.input.data_i64()?);
        y.extend(s.target.data_bool()?.into_iter().map(i64::from));
    }
    Ok((x, y))
}
#[test]
fn composed_datasets_preserve_exact_typed_values_and_match_pytorch() -> Result<()> {
    let source = dataset()?;
    let oracle = fixtures();
    let subset = Subset::new(&source, vec![3, 0, 3])?;
    let (x, y) = flatten(&subset)?;
    assert_eq!(x, oracle["subset.input"]);
    assert_eq!(y, oracle["subset.target"]);
    let empty = Subset::new(&source, vec![])?;
    let concat = ConcatDataset::new(vec![&empty, &subset, &source])?;
    let (x, y) = flatten(&concat)?;
    assert_eq!(x, oracle["concat.input"]);
    assert_eq!(y, oracle["concat.target"]);
    assert_eq!(concat.cumulative_sizes(), [0, 3, 8]);
    assert!(concat.get(8).is_err());
    assert!(Subset::new(&source, vec![5]).is_err());
    let stack = StackDataset::new(vec![&source, &source])?;
    assert_eq!(stack.get(2)?.input.data_i64()?, oracle["stack.input"]);
    assert_eq!(stack.get(2)?.target.shape(), [2]);
    assert!(StackDataset::new(vec![&source, &subset]).is_err());
    assert!(ConcatDataset::new(vec![]).is_err());
    Ok(())
}
#[test]
fn fractional_splits_reproduce_sizes_disjointness_and_rng_transactionality() -> Result<()> {
    let source = OwnedTensorDataset::new(
        OwnedTensor::new(OwnedTensorData::I64((0..11).collect()), vec![11])?,
        OwnedTensor::new(OwnedTensorData::Bool(vec![true; 11]), vec![11])?,
    )?;
    let mut rng = Rng::new(5);
    let mut other = Rng::new(5);
    let splits = random_split_fractions(&source, &[0.3, 0.3, 0.4], &mut rng)?;
    assert_eq!(
        splits.iter().map(|s| s.len() as i64).collect::<Vec<_>>(),
        fixtures()["fraction.lengths"]
    );
    let direct = random_split(&source, &[4, 3, 4], &mut other)?;
    for (a, b) in splits.iter().zip(direct) {
        assert_eq!(a.indices(), b.indices());
    }
    let mut all = splits
        .iter()
        .flat_map(|s| s.indices().iter().copied())
        .collect::<Vec<_>>();
    all.sort();
    assert_eq!(all, (0..11).collect::<Vec<_>>());
    let before = rng.state_dict();
    assert!(random_split(&source, &[2, 3], &mut rng).is_err());
    assert!(random_split_fractions(&source, &[0.3, 0.4], &mut rng).is_err());
    assert_eq!(rng.state_dict(), before);
    let empty = random_split(&source, &[0, 11], &mut rng)?;
    assert!(empty[0].is_empty());
    Ok(())
}
#[derive(Debug)]
struct Stream {
    start: i64,
    end: i64,
}
impl IterableDataset for Stream {
    fn iter(&self) -> Box<dyn Iterator<Item = Result<Sample>> + '_> {
        Box::new((self.start..self.end).map(|i| {
            Ok(Sample {
                input: Tensor::from_i64(vec![i], vec![])?,
                target: Tensor::from_bool(vec![i % 2 == 0], vec![])?,
            })
        }))
    }
}
#[test]
fn iterable_chain_batches_and_subset_samplers_preserve_contracts() -> Result<()> {
    let a = Stream { start: 0, end: 2 };
    let empty = Stream { start: 7, end: 7 };
    let b = Stream { start: 2, end: 5 };
    let chain = ChainDataset::new(vec![&a, &empty, &b]);
    let batches = IterableDataLoader::new(&chain, 2, false)?.collect::<Result<Vec<_>>>()?;
    assert_eq!(
        batches
            .iter()
            .map(|b| b.inputs.data_i64())
            .collect::<Result<Vec<_>>>()?,
        vec![vec![0, 1], vec![2, 3], vec![4]]
    );
    for drop in [false, true] {
        let batches =
            BatchSampler::new(SequentialSampler, 3, drop)?.sample_batches(10, &mut Rng::new(0))?;
        assert_eq!(
            batches.iter().map(|b| b.len() as i64).collect::<Vec<_>>(),
            fixtures()[format!("batch.{}.lengths", u8::from(drop)).as_str()]
        );
    }
    let sampler = SubsetRandomSampler::new(vec![2, 0, 2, 4]);
    let mut order = sampler.sample(5, &mut Rng::new(3))?;
    order.sort();
    assert_eq!(order, [0, 2, 2, 4]);
    assert!(sampler.sample(4, &mut Rng::new(3)).is_err());
    Ok(())
}
#[test]
fn distributed_padding_truncation_and_epoch_shuffle_match_pytorch_contracts() -> Result<()> {
    let oracle = fixtures();
    for (length, replicas) in [(10, 3), (2, 5), (0, 3)] {
        for drop in [false, true] {
            for rank in 0..replicas {
                let sampler = DistributedSampler::new(replicas, rank, false, 1, drop)?;
                assert_eq!(
                    sampler
                        .sample(length, &mut Rng::new(99))?
                        .iter()
                        .map(|&i| i as i64)
                        .collect::<Vec<_>>(),
                    oracle[format!("distributed.{length}.{replicas}.{}.{rank}", u8::from(drop))
                        .as_str()]
                );
            }
        }
    }
    let mut a = DistributedSampler::new(3, 0, true, 42, false)?;
    let mut b = a.clone();
    assert_eq!(
        a.sample(30, &mut Rng::new(1))?,
        b.sample(30, &mut Rng::new(5))?
    );
    a.set_epoch(4);
    b.set_epoch(4);
    assert_eq!(a.epoch(), 4);
    assert_eq!(
        a.sample(30, &mut Rng::new(1))?,
        b.sample(30, &mut Rng::new(5))?
    );
    b.set_epoch(3);
    assert_ne!(
        a.sample(30, &mut Rng::new(1))?,
        b.sample(30, &mut Rng::new(5))?
    );
    assert!(DistributedSampler::new(0, 0, true, 0, false).is_err());
    Ok(())
}
#[test]
fn weighted_sampling_is_reproducible_stable_and_respects_zero_weights() -> Result<()> {
    let sampler = WeightedRandomSampler::new(vec![0., 1., 3., 0.], 20_000, true)?;
    let a = sampler.sample(4, &mut Rng::new(12))?;
    let b = sampler.sample(4, &mut Rng::new(12))?;
    assert_eq!(a, b);
    assert!(a.iter().all(|&i| i == 1 || i == 2));
    let fraction = a.iter().filter(|&&i| i == 1).count() as f64 / a.len() as f64;
    assert!((fraction - 0.25).abs() < 0.02);
    let unique = WeightedRandomSampler::new(vec![1e-300, 0., 1e300, 1.], 3, false)?
        .sample(4, &mut Rng::new(7))?;
    let mut sorted = unique.clone();
    sorted.sort();
    assert_eq!(sorted, [0, 2, 3]);
    assert_eq!(unique[0], 2);
    assert!(WeightedRandomSampler::new(vec![0., 1.], 2, false).is_err());
    assert!(WeightedRandomSampler::new(vec![f64::NAN], 1, true).is_err());
    assert!(WeightedRandomSampler::new(vec![1.], usize::MAX, true).is_err());
    let mut rng = Rng::new(3);
    let before = rng.state_dict();
    assert!(sampler.sample(3, &mut rng).is_err());
    assert_eq!(rng.state_dict(), before);
    Ok(())
}
fn plain(index: usize, value: f64) -> Result<OwnedSample> {
    Ok(OwnedSample {
        input: OwnedTensor::new(OwnedTensorData::F64(vec![value]), vec![1])?,
        target: OwnedTensor::new(
            OwnedTensorData::I64(vec![(1_i64 << 53) + index as i64]),
            vec![],
        )?,
    })
}
fn batch_config() -> BatchConfig {
    BatchConfig {
        batch_size: 2,
        shuffle: false,
        seed: 17,
        drop_last: false,
    }
}
fn workers(n: usize) -> ParallelLoaderConfig {
    ParallelLoaderConfig {
        workers: n,
        prefetch_factor: 2,
    }
}
#[derive(Debug)]
struct RandomData {
    length: usize,
}
impl ThreadDataset for RandomData {
    fn len(&self) -> usize {
        self.length
    }
    fn get_owned(&self, index: usize, rng: &mut Rng) -> Result<OwnedSample> {
        if index.is_multiple_of(3) {
            thread::yield_now();
        }
        plain(index, rng.normal() + rng.uniform())
    }
}
type CollectedBatch = (Vec<usize>, Vec<f64>, Vec<i64>);
fn collect(loader: &mut ParallelDataLoader<RandomData>) -> Result<Vec<CollectedBatch>> {
    loader
        .map(|b| {
            let b = b?;
            Ok((b.indices, b.inputs.data(), b.targets.data_i64()?))
        })
        .collect()
}
#[test]
fn parallel_loader_typed_snapshots_and_main_thread_collation_are_safe() -> Result<()> {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<OwnedTensor>();
    send_sync::<OwnedSample>();
    send_sync::<OwnedTensorDataset>();
    let source = dataset()?;
    let owned = Arc::new(OwnedTensorDataset::from_dataset(&source)?);
    let mut loader = ParallelDataLoader::new(owned.clone(), batch_config(), workers(3))?;
    let batches = loader.by_ref().collect::<Result<Vec<_>>>()?;
    assert_eq!(batches.len(), 3);
    assert_eq!(batches[0].inputs.dtype(), DType::I64);
    assert_eq!(
        batches[0].inputs.data_i64()?,
        vec![
            1_i64 << 53,
            (1_i64 << 53) + 1,
            (1_i64 << 53) + 2,
            (1_i64 << 53) + 3
        ]
    );
    assert_eq!(batches[0].targets.data_bool()?, [true, false]);
    assert_eq!(loader.len(), 0);
    assert!(loader.next().is_none());
    #[derive(Debug)]
    struct LocalCollate {
        marker: Rc<()>,
        thread: thread::ThreadId,
    }
    impl Collate for LocalCollate {
        fn collate(&self, samples: &[Sample]) -> Result<(Tensor, Tensor)> {
            assert_eq!(thread::current().id(), self.thread);
            assert_eq!(Rc::strong_count(&self.marker), 1);
            StackCollate.collate(samples)
        }
    }
    let collate = LocalCollate {
        marker: Rc::new(()),
        thread: thread::current().id(),
    };
    let mut local = ParallelDataLoader::with_sampler(
        owned,
        batch_config(),
        workers(2),
        &SequentialSampler,
        collate,
    )?;
    assert_eq!(local.next().unwrap()?.indices, [0, 1]);
    for dtype in [DType::F32, DType::F64] {
        let t = Tensor::new_with_dtype(vec![-0.0, 0.125, 1.75], vec![3], dtype)?;
        let recovered = OwnedTensor::from_tensor(&t)?.into_tensor()?;
        assert_eq!(recovered.dtype(), dtype);
        assert_eq!(recovered.data(), t.data());
        assert!(recovered.data()[0].is_sign_negative());
    }
    Ok(())
}
#[test]
fn prefetch_rng_and_resume_ignore_worker_count_scheduling_and_batch_size() -> Result<()> {
    let dataset = Arc::new(RandomData { length: 13 });
    let mut a = ParallelDataLoader::new(dataset.clone(), batch_config(), workers(1))?;
    let mut b = ParallelDataLoader::new(dataset.clone(), batch_config(), workers(4))?;
    assert_eq!(collect(&mut a)?, collect(&mut b)?);
    let mut reference = ParallelDataLoader::new(dataset.clone(), batch_config(), workers(3))?;
    reference.next().unwrap()?;
    reference.next().unwrap()?;
    let saved = reference.state_dict();
    assert_eq!(saved.loader.position, 4);
    let bytes = saved.to_bytes();
    assert_eq!(ParallelDataLoaderState::from_bytes(&bytes)?, saved);
    for i in 0..bytes.len() {
        assert!(ParallelDataLoaderState::from_bytes(&bytes[..i]).is_err());
    }
    let expected = collect(&mut reference)?;
    let mut resumed = ParallelDataLoader::new(
        dataset.clone(),
        BatchConfig {
            seed: 999,
            ..batch_config()
        },
        workers(1),
    )?;
    resumed.load_state_dict(&saved)?;
    assert_eq!(collect(&mut resumed)?, expected);
    let mut differently_batched = saved.clone();
    differently_batched.loader.batch_size = 3;
    resumed.load_state_dict(&differently_batched)?;
    let values = collect(&mut resumed)?
        .into_iter()
        .flat_map(|(_, v, _)| v)
        .collect::<Vec<_>>();
    assert_eq!(
        values,
        expected
            .into_iter()
            .flat_map(|(_, v, _)| v)
            .collect::<Vec<_>>()
    );
    let before = resumed.state_dict();
    let mut invalid = before.clone();
    invalid.loader.indices.push(99);
    assert!(resumed.load_state_dict(&invalid).is_err());
    assert_eq!(resumed.state_dict(), before);
    Ok(())
}
#[derive(Debug)]
struct SynchronizedData {
    length: usize,
    barrier: Barrier,
    active: AtomicUsize,
    peak: AtomicUsize,
}
impl ThreadDataset for SynchronizedData {
    fn len(&self) -> usize {
        self.length
    }
    fn get_owned(&self, index: usize, _rng: &mut Rng) -> Result<OwnedSample> {
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(active, Ordering::SeqCst);
        if index < 3 {
            self.barrier.wait();
        }
        let result = plain(index, index as f64);
        self.active.fetch_sub(1, Ordering::SeqCst);
        result
    }
}
#[test]
fn workers_execute_concurrently_and_order_results_deterministically() -> Result<()> {
    let dataset = Arc::new(SynchronizedData {
        length: 9,
        barrier: Barrier::new(3),
        active: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    });
    let mut loader = ParallelDataLoader::new(
        dataset.clone(),
        BatchConfig {
            batch_size: 1,
            ..batch_config()
        },
        workers(3),
    )?;
    let indices = loader
        .by_ref()
        .map(|b| Ok(b?.indices[0]))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(indices, (0..9).collect::<Vec<_>>());
    assert!(dataset.peak.load(Ordering::SeqCst) >= 3);
    Ok(())
}
#[derive(Debug)]
struct GatedData {
    calls: AtomicUsize,
    gate: (Mutex<bool>, Condvar),
    entered: mpsc::Sender<()>,
    completed: mpsc::Sender<usize>,
}
impl ThreadDataset for GatedData {
    fn len(&self) -> usize {
        30
    }
    fn get_owned(&self, index: usize, _rng: &mut Rng) -> Result<OwnedSample> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if index == 0 {
            self.entered.send(()).unwrap();
            let (lock, cv) = &self.gate;
            let mut open = lock.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
        } else {
            self.completed.send(index).unwrap();
        }
        plain(index, index as f64)
    }
}
// A failed timeout/assertion must release the fake blocked read before the
// loader joins its workers during unwinding.
struct ReleaseGate(Arc<GatedData>);
impl Drop for ReleaseGate {
    fn drop(&mut self) {
        *self.0.gate.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.0.gate.1.notify_all();
    }
}
#[test]
fn prefetch_is_bounded_even_when_first_batch_finishes_last() -> Result<()> {
    let (tx, rx) = mpsc::channel();
    let (entered_tx, entered_rx) = mpsc::channel();
    let dataset = Arc::new(GatedData {
        calls: AtomicUsize::new(0),
        gate: (Mutex::new(false), Condvar::new()),
        entered: entered_tx,
        completed: tx,
    });
    let mut loader = ParallelDataLoader::new(
        dataset.clone(),
        BatchConfig {
            batch_size: 1,
            ..batch_config()
        },
        workers(3),
    )?;
    let release = ReleaseGate(dataset.clone());
    let capacity = loader.prefetch_capacity();
    // Taking job 0 does not imply the worker has entered get_owned yet. Wait
    // for its explicit entry before asserting the number of prefetched reads.
    entered_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("first worker did not reach the test gate");
    for _ in 0..capacity - 1 {
        rx.recv_timeout(Duration::from_secs(60))
            .expect("prefetched worker did not reach the test barrier");
    }
    assert_eq!(dataset.calls.load(Ordering::SeqCst), capacity);
    drop(release);
    assert_eq!(loader.next().unwrap()?.indices, [0]);
    drop(loader);
    assert!(dataset.calls.load(Ordering::SeqCst) <= capacity + 1);
    Ok(())
}
#[derive(Debug)]
struct FaultData;
impl ThreadDataset for FaultData {
    fn len(&self) -> usize {
        7
    }
    fn get_owned(&self, index: usize, _rng: &mut Rng) -> Result<OwnedSample> {
        if index == 3 {
            return Err(Error::InvalidArgument("expected read error".into()));
        }
        assert_ne!(index, 4, "expected worker panic");
        plain(index, index as f64)
    }
}
#[test]
fn errors_and_panics_are_ordered_and_consumed_like_synchronous_batches() -> Result<()> {
    let mut loader = ParallelDataLoader::new(
        Arc::new(FaultData),
        BatchConfig {
            batch_size: 1,
            ..batch_config()
        },
        workers(3),
    )?;
    for index in 0..7 {
        let result = loader.next().unwrap();
        if index == 3 {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("expected read error")
            );
        } else if index == 4 {
            assert!(result.unwrap_err().to_string().contains("worker panicked"));
        } else {
            assert_eq!(result?.indices, [index]);
        }
        assert_eq!(loader.state_dict().loader.position, index + 1);
    }
    assert!(loader.next().is_none());
    Ok(())
}
#[test]
fn dropping_unconsumed_prefetch_never_waits_for_full_result_queues() -> Result<()> {
    let (done, rx) = mpsc::channel();
    let handle = thread::spawn(move || -> Result<()> {
        for count in [1, 2, 4] {
            for _ in 0..5 {
                let dataset = Arc::new(RandomData { length: 100 });
                let loader = ParallelDataLoader::new(
                    dataset,
                    BatchConfig {
                        batch_size: 1,
                        ..batch_config()
                    },
                    ParallelLoaderConfig {
                        workers: count,
                        prefetch_factor: 1,
                    },
                )?;
                drop(loader);
            }
        }
        done.send(()).unwrap();
        Ok(())
    });
    rx.recv_timeout(Duration::from_secs(15))
        .expect("loader Drop deadlocked");
    handle.join().unwrap()?;
    Ok(())
}
#[test]
fn parallel_empty_drop_last_shuffle_and_invalid_configurations_are_explicit() -> Result<()> {
    let dataset = Arc::new(RandomData { length: 5 });
    let mut loader = ParallelDataLoader::new(
        dataset.clone(),
        BatchConfig {
            drop_last: true,
            ..batch_config()
        },
        workers(2),
    )?;
    assert_eq!(loader.len(), 2);
    let rows = collect(&mut loader)?;
    assert_eq!(rows.len(), 2);
    assert_eq!(loader.state_dict().loader.position, 5);
    let config = BatchConfig {
        shuffle: true,
        ..batch_config()
    };
    let expected = RandomSampler::default().sample(5, &mut Rng::new(config.seed))?;
    let indices = collect(&mut ParallelDataLoader::new(
        dataset.clone(),
        config,
        workers(2),
    )?)?
    .into_iter()
    .flat_map(|(v, _, _)| v)
    .collect::<Vec<_>>();
    assert_eq!(indices, expected);
    assert!(ParallelDataLoader::new(dataset.clone(), batch_config(), workers(0)).is_err());
    assert!(
        ParallelDataLoader::new(
            dataset.clone(),
            BatchConfig {
                batch_size: 0,
                ..batch_config()
            },
            workers(2)
        )
        .is_err()
    );
    assert!(
        ParallelDataLoader::from_indices(
            dataset,
            vec![9],
            batch_config(),
            workers(2),
            StackCollate
        )
        .is_err()
    );
    let empty = Arc::new(RandomData { length: 0 });
    let mut loader = ParallelDataLoader::new(empty, batch_config(), workers(2))?;
    assert_eq!(loader.len(), 0);
    assert!(loader.next().is_none());
    assert!(OwnedTensor::new(OwnedTensorData::I64(vec![1]), vec![2]).is_err());
    assert!(
        SequentialSampler
            .sample(usize::MAX, &mut Rng::new(1))
            .is_err()
    );
    Ok(())
}

#[derive(Debug)]
struct DynamicData {
    length: AtomicUsize,
}
impl ThreadDataset for DynamicData {
    fn len(&self) -> usize {
        self.length.load(Ordering::Acquire)
    }
    fn get_owned(&self, index: usize, _rng: &mut Rng) -> Result<OwnedSample> {
        plain(index, index as f64)
    }
}
#[test]
fn changed_dataset_lengths_are_diagnosed_before_yield_and_state_restore() -> Result<()> {
    let source = Arc::new(DynamicData {
        length: AtomicUsize::new(6),
    });
    let mut loader = ParallelDataLoader::new(source.clone(), batch_config(), workers(3))?;
    let saved = loader.state_dict();
    assert_eq!(saved.dataset_len, 6);
    source.length.store(7, Ordering::Release);
    assert!(
        loader
            .next()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("dataset length changed")
    );
    let before = loader.state_dict();
    assert!(loader.load_state_dict(&saved).is_err());
    assert_eq!(loader.state_dict(), before);
    let different = Arc::new(DynamicData {
        length: AtomicUsize::new(7),
    });
    let mut other = ParallelDataLoader::new(different, batch_config(), workers(1))?;
    assert!(other.load_state_dict(&saved).is_err());
    let mut invalid = saved.clone();
    invalid.dataset_len = 2;
    assert!(ParallelDataLoaderState::from_bytes(&invalid.to_bytes()).is_err());
    source.length.store(6, Ordering::Release);
    loader.load_state_dict(&saved)?;
    assert_eq!(loader.next().unwrap()?.indices, [0, 1]);
    Ok(())
}
