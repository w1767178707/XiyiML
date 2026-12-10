use std::{cell::Cell, rc::Rc};
use xiyiml::{
    Error, Result, Tensor,
    data::*,
    random::{Rng, RngState},
};

#[derive(Debug)]
struct Squares(usize);
impl Dataset for Squares {
    fn len(&self) -> usize {
        self.0
    }
    fn get(&self, index: usize) -> Result<Sample> {
        if index >= self.0 {
            return Err(Error::InvalidArgument("out of bounds".into()));
        }
        Ok(Sample {
            input: Tensor::new(vec![index as f64, (index * index) as f64], vec![2])?,
            target: Tensor::from_i64(vec![index as i64], Vec::<usize>::new())?,
        })
    }
}

#[test]
fn map_dataset_sampling_drop_last_and_exact_resume() -> Result<()> {
    let source = Squares(7);
    let config = BatchConfig {
        batch_size: 3,
        shuffle: true,
        seed: 73,
        drop_last: false,
    };
    let mut original = DataLoader::new(&source, config)?;
    assert_eq!(original.len(), 3);
    let first = original.next().unwrap()?;
    assert_eq!(first.inputs.shape(), [3, 2]);
    assert_eq!(first.targets.shape(), [3]);
    let state = original.state_dict();
    assert_eq!(DataLoaderState::from_bytes(&state.to_bytes())?, state);
    let remaining = original
        .map(|batch| batch.map(|b| b.indices))
        .collect::<Result<Vec<_>>>()?;
    let mut restored = DataLoader::new(&source, BatchConfig { seed: 9, ..config })?;
    restored.load_state_dict(&state)?;
    assert_eq!(
        remaining,
        restored
            .map(|batch| batch.map(|b| b.indices))
            .collect::<Result<Vec<_>>>()?
    );
    let dropped = DataLoader::new(
        &source,
        BatchConfig {
            drop_last: true,
            ..config
        },
    )?
    .collect::<Result<Vec<_>>>()?;
    assert_eq!(dropped.len(), 2);
    assert!(dropped.iter().all(|b| b.indices.len() == 3));
    let replacement = RandomSampler {
        replacement: true,
        num_samples: Some(20),
    }
    .sample(3, &mut Rng::new(7))?;
    assert_eq!(replacement.len(), 20);
    assert!(replacement.iter().all(|&i| i < 3));
    assert!(
        RandomSampler {
            replacement: false,
            num_samples: Some(8)
        }
        .sample(7, &mut Rng::new(7))
        .is_err()
    );
    assert!(DataLoader::from_indices(&source, vec![7], config, StackCollate).is_err());
    let mut invalid = state.clone();
    invalid.indices.push(99);
    let before = restored_loader(&source, &state)?.state_dict();
    let mut loader = restored_loader(&source, &state)?;
    assert!(loader.load_state_dict(&invalid).is_err());
    assert_eq!(loader.state_dict(), before);
    Ok(())
}
fn restored_loader<'a>(
    source: &'a Squares,
    state: &DataLoaderState,
) -> Result<DataLoader<'a, Squares>> {
    let mut loader = DataLoader::new(source, BatchConfig::default())?;
    loader.load_state_dict(state)?;
    Ok(loader)
}

#[derive(Debug)]
struct Variable;
impl Dataset for Variable {
    fn len(&self) -> usize {
        3
    }
    fn get(&self, index: usize) -> Result<Sample> {
        Ok(Sample {
            input: Tensor::new(vec![1.0; index + 1], vec![index + 1])?,
            target: Tensor::scalar(index as f64),
        })
    }
}
#[derive(Debug)]
struct Pad;
impl Collate for Pad {
    fn collate(&self, samples: &[Sample]) -> Result<(Tensor, Tensor)> {
        let width = samples.iter().map(|s| s.input.numel()).max().unwrap();
        let mut data = vec![0.0; samples.len() * width];
        for (i, s) in samples.iter().enumerate() {
            let row = s.input.data();
            data[i * width..i * width + row.len()].copy_from_slice(&row);
        }
        Ok((
            Tensor::new(data, vec![samples.len(), width])?,
            Tensor::stack(
                &samples.iter().map(|s| s.target.clone()).collect::<Vec<_>>(),
                0,
            )?,
        ))
    }
}
#[test]
fn custom_collate_handles_variable_shapes() -> Result<()> {
    let config = BatchConfig {
        batch_size: 3,
        shuffle: false,
        ..BatchConfig::default()
    };
    assert!(DataLoader::new(&Variable, config)?.next().unwrap().is_err());
    let batch = DataLoader::with_sampler(&Variable, config, &SequentialSampler, Pad)?
        .next()
        .unwrap()?;
    assert_eq!(
        batch.inputs.data(),
        [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    );
    Ok(())
}

#[derive(Debug)]
struct Stream {
    seen: Rc<Cell<usize>>,
}
impl IterableDataset for Stream {
    fn iter(&self) -> Box<dyn Iterator<Item = Result<Sample>> + '_> {
        Box::new((0..5).map(|index| {
            self.seen.set(self.seen.get() + 1);
            Ok(Sample {
                input: Tensor::scalar(index as f64),
                target: Tensor::scalar((index * 2) as f64),
            })
        }))
    }
}
#[test]
fn iterable_loading_is_lazy_and_honors_final_batch() -> Result<()> {
    let seen = Rc::new(Cell::new(0));
    let source = Stream { seen: seen.clone() };
    let mut loader = IterableDataLoader::new(&source, 2, false)?;
    assert_eq!(seen.get(), 0);
    assert_eq!(loader.next().unwrap()?.indices, [0, 1]);
    assert_eq!(seen.get(), 2);
    let rest = loader.collect::<Result<Vec<_>>>()?;
    assert_eq!(rest.len(), 2);
    assert_eq!(rest[1].indices, [4]);
    assert_eq!(
        IterableDataLoader::new(&source, 2, true)?
            .collect::<Result<Vec<_>>>()?
            .len(),
        2
    );
    Ok(())
}

#[test]
fn rng_snapshot_preserves_cached_normal_and_rejects_invalid_state() -> Result<()> {
    let mut first = Rng::new(42);
    first.normal();
    let state = first.snapshot();
    assert!(state.spare.is_some());
    let mut second = Rng::new(0);
    second.restore(&state)?;
    for _ in 0..30 {
        assert_eq!(first.normal().to_bits(), second.normal().to_bits());
        assert_eq!(first.uniform().to_bits(), second.uniform().to_bits());
        assert_eq!(first.index(17)?, second.index(17)?);
    }
    let before = second.snapshot();
    assert!(
        second
            .restore(&RngState {
                state: 1,
                spare: Some(f64::NAN)
            })
            .is_err()
    );
    assert_eq!(before, second.snapshot());
    Ok(())
}

#[test]
fn tensor_dataset_owns_independent_detached_values() -> Result<()> {
    let input = Tensor::parameter(vec![1.0, 2.0], vec![2, 1])?;
    let target = Tensor::from_i64(vec![i64::MAX, i64::MIN], vec![2])?;
    let data = TensorDataset::new(input.clone(), target.clone())?;
    input.assign(&[9.0, 9.0])?;
    assert_eq!(data.inputs().data(), [1.0, 2.0]);
    assert!(!data.inputs().requires_grad());
    let batch = data.batches(2, false, 0)?.next().unwrap()?;
    assert_eq!(batch.targets.data_i64()?, [i64::MAX, i64::MIN]);
    Ok(())
}
