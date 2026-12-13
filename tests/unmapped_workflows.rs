use xiyiml::{
    DType, Result, Tensor,
    data::{
        BatchConfig, ChainDataset, Collate, Dataset, IterableDataset, OwnedTensorDataset, Sample,
        Sampler, SequentialSampler, StackCollate, TensorDataset, ThreadDataset,
    },
    optim::{Adafactor, Adam, Muon, OptimizerKind, ParameterGroup, Sgd},
    prelude::Optimizer,
    random::Rng,
    scheduler::{LrScheduler, Scheduler},
    sparse::{BscMatrix, BsrMatrix},
    train::{BatchSource, MapBatchSource},
};

fn parameter() -> Result<Tensor> {
    let p = Tensor::from_slice(&[1., 2., 3., 4.], &[2, 2])?;
    p.set_requires_grad(true)?;
    Ok(p)
}

fn group_contract(
    make: impl Fn(Vec<Tensor>, f64) -> Result<Box<dyn Optimizer>>,
    kind: OptimizerKind,
    momentum: Option<f64>,
) -> Result<()> {
    let (left, right) = (parameter()?, parameter()?);
    let mut optimizer = make(vec![left.clone()], 0.02)?;
    assert_eq!(optimizer.learning_rate(), 0.02);
    optimizer.add_param_group(ParameterGroup::new(vec![right.clone()], 0.03, 0.)?)?;
    assert_eq!(optimizer.parameters()[0].id(), left.id());
    assert_eq!(optimizer.parameters()[1].id(), right.id());
    assert_eq!(optimizer.parameter_groups()[1].parameter_indices, [1]);
    let added = optimizer.state_dict();
    assert!(
        optimizer
            .add_param_group(ParameterGroup::new(vec![left.clone()], 0.01, 0.)?)
            .is_err()
    );
    assert_eq!(optimizer.state_dict(), added);

    optimizer.set_learning_rate(0.5)?;
    assert!(
        optimizer
            .parameter_groups()
            .iter()
            .all(|g| g.learning_rate == 0.5)
    );
    optimizer.set_group_learning_rate(0, 0.125)?;
    assert_eq!(optimizer.learning_rate(), 0.125);
    assert_eq!(optimizer.parameter_groups()[1].learning_rate, 0.5);
    if let Some(momentum) = momentum {
        assert_eq!(optimizer.group_momentums(), Some(vec![momentum; 2]));
    }
    let moments = momentum.map(|_| [0.25, 0.75]);
    let rates = [0.125, 0.0625];
    optimizer.validate_group_hyperparameters(&rates, moments.as_ref().map(|v| v.as_slice()))?;
    let before = optimizer.state_dict();
    assert!(
        optimizer
            .validate_group_hyperparameters(&rates[..1], None)
            .is_err()
    );
    assert!(
        optimizer
            .apply_group_hyperparameters(&[0.8, f64::NAN], None)
            .is_err()
    );
    assert!(optimizer.set_group_learning_rate(2, 0.125).is_err());
    assert_eq!(optimizer.state_dict(), before);
    optimizer.apply_group_hyperparameters(&rates, moments.as_ref().map(|v| v.as_slice()))?;
    assert_eq!(optimizer.group_momentums(), moments.map(|v| v.to_vec()));
    assert_eq!(optimizer.parameter_groups()[1].learning_rate, rates[1]);

    left.set_grad(vec![0.5, 0.25, 0.125, 0.0625])?;
    optimizer.step()?;
    let saved = optimizer.state_dict();
    assert_eq!(saved.kind, kind);
    assert_eq!(saved.parameter_steps, [1, 0]);
    assert!(left.data()[0] < 1.);
    assert_eq!(right.data(), [1., 2., 3., 4.]);
    let mut invalid = saved.clone();
    invalid.parameter_shapes[1] = vec![3];
    assert!(optimizer.load_state_dict(&invalid).is_err());
    assert_eq!(optimizer.state_dict(), saved);
    // Resume with independently allocated weights and compare the next update.
    let (a, b) = (parameter()?, parameter()?);
    a.assign(&left.data())?;
    let mut resumed = make(vec![a.clone()], 0.5)?;
    resumed.add_param_group(ParameterGroup::new(vec![b.clone()], 0.5, 0.)?)?;
    resumed.load_state_dict(&saved)?;
    assert_eq!(resumed.state_dict(), saved);
    for p in [&a, &b, &left, &right] {
        p.set_grad(vec![0.2, -0.1, 0.8, 0.5])?;
    }
    optimizer.step()?;
    resumed.step()?;
    assert_eq!(a.data(), left.data());
    assert_eq!(b.data(), right.data());
    assert_eq!(resumed.state_dict(), optimizer.state_dict());
    Ok(())
}

macro_rules! optimizer_test {
    ($test:ident, $optimizer:ident, $momentum:expr) => {
        #[test]
        fn $test() -> Result<()> {
            group_contract(
                |ps, lr| Ok(Box::new($optimizer::new(ps, lr)?)),
                OptimizerKind::$optimizer,
                $momentum,
            )
        }
    };
}
optimizer_test!(sgd_group_roundtrip, Sgd, Some(0.));
optimizer_test!(adam_group_roundtrip, Adam, Some(0.9));
optimizer_test!(muon_group_roundtrip, Muon, None);
optimizer_test!(adafactor_group_roundtrip, Adafactor, None);

#[test]
fn scheduler_trait_replays_step_after_restoring_state() -> Result<()> {
    let opt = Sgd::new(vec![parameter()?], 0.25)?;
    let mut schedule = LrScheduler::step_lr(&opt, 2, 0.5)?;
    let scheduler: &mut dyn Scheduler = &mut schedule;
    assert_eq!(scheduler.step(None)?, [0.25]);
    let saved = scheduler.state_dict();
    assert_eq!(saved.steps, 1);
    assert_eq!(scheduler.step(None)?, [0.125]);
    scheduler.load_state_dict(&saved)?;
    assert_eq!(scheduler.state_dict(), saved);
    assert_eq!(scheduler.step(None)?, [0.125]);
    Ok(())
}

macro_rules! block_test {
    ($test:ident, $matrix:ident) => {
        #[test]
        fn $test() -> Result<()> {
            // Duplicate blocks in the first row/column; only the upper left block survives.
            let values = Tensor::from_slice(&[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 2, 2])?;
            values.set_requires_grad(true)?;
            let raw = $matrix::new(vec![0, 2, 2], vec![0, 0], values.clone(), [4, 4])?;
            assert_eq!(raw.shape(), [4, 4]);
            assert_eq!(raw.block_shape(), [2, 2]);
            assert_eq!(raw.dtype(), DType::F64);
            assert_eq!(raw.values().id(), values.id());
            assert_eq!(raw.nnzb(), 2);
            assert!(!raw.is_canonical());
            let canonical = raw.coalesce()?;
            assert!(canonical.is_canonical());
            assert_eq!(canonical.nnzb(), 1);
            assert_eq!(canonical.values().data(), [6., 8., 10., 12.]);
            let bits = vec![0x8000, 0x7c01, 0x3c00, 0x7e23];
            let exact = $matrix::new(
                vec![0, 1],
                vec![0],
                Tensor::from_f16_bits(bits.clone(), [1, 2, 2])?,
                [2, 2],
            )?;
            assert_eq!(exact.coalesce()?.values().data_f16_bits()?, bits);
            let dense = [
                6., 8., 0., 0., 10., 12., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
            ];
            let coo = raw.to_coo()?;
            assert_eq!(coo.to_dense()?.data(), dense);
            assert_eq!(raw.to_csr()?.to_dense()?.data(), dense);
            assert_eq!(raw.to_csc()?.to_dense()?.data(), dense);
            assert_eq!($matrix::from_coo(&coo, [2, 2])?.to_dense()?.data(), dense);
            assert_eq!(
                $matrix::from_dense(&Tensor::from_slice(&dense, &[4, 4])?, [2, 2])?
                    .values()
                    .data(),
                [6., 8., 10., 12.]
            );
            assert_eq!(raw.to_dense()?.data(), dense);
            let x = Tensor::from_slice(&[1., 2., 3., 4.], &[4, 1])?;
            x.set_requires_grad(true)?;
            let y = raw.matmul(&x)?;
            assert_eq!(y.data(), [22., 34., 0., 0.]);
            let inference = xiyiml::no_grad(|| raw.matmul(&x))?;
            assert_eq!(inference.data(), y.data());
            assert_eq!(inference.dtype(), y.dtype());
            assert!(!inference.requires_grad());
            y.sum()?.backward()?;
            assert_eq!(x.grad().unwrap(), [16., 20., 0., 0.]);
            assert_eq!(values.grad().unwrap(), [1., 2., 1., 2., 1., 2., 1., 2.]);
            assert!(raw.matmul(&Tensor::zeros(&[3, 1])?).is_err());
            Ok(())
        }
    };
}
block_test!(compressed_rows_preserve_values_and_gradient, BsrMatrix);
block_test!(compressed_columns_preserve_values_and_gradient, BscMatrix);

#[derive(Debug)]
struct Rows<'a>(&'a dyn Dataset);
impl IterableDataset for Rows<'_> {
    fn iter(&self) -> Box<dyn Iterator<Item = Result<Sample>> + '_> {
        Box::new((0..self.0.len()).map(|i| self.0.get(i)))
    }
}
#[test]
fn data_traits_preserve_order_and_replay_minibatches() -> Result<()> {
    let dense = TensorDataset::new(
        Tensor::from_slice(&[0., 1., 2., 3.], &[2, 2])?,
        Tensor::from_i64(vec![i64::MIN, i64::MAX], [2])?,
    )?;
    let data: &dyn Dataset = &dense;
    assert_eq!(data.len(), 2);
    assert!(data.get(2).is_err());
    let collate: &dyn Collate = &StackCollate;
    let (x, y) = collate.collate(&[data.get(1)?, data.get(0)?])?;
    assert_eq!(x.data(), [2., 3., 0., 1.]);
    assert_eq!(y.data_i64()?, [i64::MAX, i64::MIN]);
    let sampler: &dyn Sampler = &SequentialSampler;
    let mut rng = Rng::new(42);
    assert_eq!(sampler.sample(data.len(), &mut rng)?, [0, 1]);
    let thread_data: &dyn ThreadDataset = &OwnedTensorDataset::from_dataset(&dense)?;
    assert_eq!(thread_data.len(), 2);
    assert_eq!(
        thread_data
            .get_owned(1, &mut rng)?
            .into_sample()?
            .target
            .data_i64()?,
        [i64::MAX]
    );
    assert!(thread_data.get_owned(2, &mut rng).is_err());
    let rows = Rows(data);
    let chained = ChainDataset::new(vec![&rows, &rows]);
    let iter: &dyn IterableDataset = &chained;
    let labels = iter
        .iter()
        .map(|s| Ok(s?.target.data_i64()?[0]))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(labels, [i64::MIN, i64::MAX, i64::MIN, i64::MAX]);

    let source = MapBatchSource::new(data, "ordered");
    let source: &dyn BatchSource = &source;
    assert_eq!(
        source.schema()?,
        MapBatchSource::new(data, "ordered").schema()?
    );
    assert_ne!(
        source.schema()?,
        MapBatchSource::new(data, "other").schema()?
    );
    let order = [1, 1, 0];
    let config = BatchConfig {
        batch_size: 2,
        ..Default::default()
    };
    let mut stream = source.epoch(config, Some(&order))?;
    assert_eq!(stream.order.as_deref().unwrap().as_slice(), order);
    assert_eq!(stream.total_batches, Some(2));
    let first = stream.batches.next().unwrap()?;
    assert_eq!(first.targets.data_i64()?, [i64::MAX, i64::MAX]);
    let last = stream.batches.next().unwrap()?;
    assert_eq!(last.targets.data_i64()?, [i64::MIN]);
    assert!(stream.batches.next().is_none());
    assert!(source.epoch(config, Some(&[2])).is_err());
    Ok(())
}
