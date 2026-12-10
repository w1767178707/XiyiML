use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    nn::{
        BatchNorm1d, GroupNorm, Hardsigmoid, Hardswish, Hardtanh, MaxPool2d, Module, PaddingMode,
        PixelShuffle, PixelUnshuffle, Relu6, pad, scaled_dot_product_attention,
    },
};

#[derive(Debug)]
struct StateModel {
    weight: Tensor,
    counter: Tensor,
}
impl Module for StateModel {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.mul(&self.weight)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".into(), self.weight.clone())]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("counter".into(), self.counter.clone())]
    }
}

#[test]
fn model_state_restore_is_typed_and_transactional() -> Result<()> {
    let model = StateModel {
        weight: Tensor::parameter(vec![1., 2.], vec![2])?,
        counter: Tensor::from_i64(vec![0], vec![1])?,
    };
    let mut state = BTreeMap::from([
        ("weight".into(), Tensor::new(vec![3., 4.], vec![2])?),
        ("counter".into(), Tensor::from_i64(vec![i64::MAX], vec![1])?),
    ]);
    model.load_state_dict(&state)?;
    assert_eq!(model.weight.data(), vec![3., 4.]);
    assert_eq!(model.counter.data_i64()?, vec![i64::MAX]);
    state.insert(
        "weight".into(),
        Tensor::new_with_dtype(vec![9., 8.], vec![2], DType::F32)?,
    );
    state.insert("counter".into(), Tensor::from_i64(vec![5], vec![1])?);
    assert!(model.load_state_dict(&state).is_err());
    assert_eq!(model.weight.data(), vec![3., 4.]);
    assert_eq!(model.counter.data_i64()?, vec![i64::MAX]);
    model.to_dtype(DType::F32)?;
    assert_eq!(model.weight.dtype(), DType::F32);
    assert_eq!(model.counter.dtype(), DType::I64);
    assert_eq!(model.counter.data_i64()?, vec![i64::MAX]);
    Ok(())
}

#[derive(Debug)]
struct TiedModel(Tensor);
impl Module for TiedModel {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.mul(&self.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.0.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("a".into(), self.0.clone()), ("b".into(), self.0.clone())]
    }
}

#[test]
fn model_state_rejects_tied_conflicts_and_nonleaf_targets() -> Result<()> {
    let parameter = Tensor::parameter(vec![2.], vec![1])?;
    let model = TiedModel(parameter.clone());
    let state = BTreeMap::from([
        ("a".into(), Tensor::new(vec![3.], vec![1])?),
        ("b".into(), Tensor::new(vec![4.], vec![1])?),
    ]);
    assert!(model.load_state_dict(&state).is_err());
    assert_eq!(parameter.data(), vec![2.]);
    let nonleaf = TiedModel(parameter.square()?);
    let state = BTreeMap::from([
        ("a".into(), Tensor::new(vec![3.], vec![1])?),
        ("b".into(), Tensor::new(vec![3.], vec![1])?),
    ]);
    assert!(nonleaf.load_state_dict(&state).is_err());
    Ok(())
}

#[test]
fn batch_norm_eval_graph_uses_independent_running_statistics() -> Result<()> {
    let mut model = BatchNorm1d::new(2, 1e-5, 0.1)?;
    model.eval();
    let input = Tensor::parameter(vec![1., 2., 3., 4.], vec![2, 2])?;
    let evaluation = model.forward(&input)?;
    model.train();
    model.forward(&Tensor::new(vec![2., 5., 4., 7.], vec![2, 2])?)?;
    evaluation.sum()?.backward()?;
    for gradient in input.grad().unwrap() {
        assert!((gradient - 1.0 / (1.00001_f64).sqrt()).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn attention_accepts_empty_keys_without_panicking() -> Result<()> {
    let query = Tensor::parameter(vec![1., 2., 3., 4., 5., 6.], vec![1, 2, 3])?;
    let key = Tensor::parameter(Vec::new(), vec![1, 0, 3])?;
    let value = Tensor::parameter(Vec::new(), vec![1, 0, 4])?;
    let output = scaled_dot_product_attention(&query, &key, &value, true)?;
    assert_eq!(output.shape(), vec![1, 2, 4]);
    assert_eq!(output.data(), vec![0.; 8]);
    output.sum()?.backward()?;
    assert_eq!(query.grad().unwrap(), vec![0.; 6]);
    assert_eq!(key.grad().unwrap(), Vec::<f64>::new());
    assert_eq!(value.grad().unwrap(), Vec::<f64>::new());
    Ok(())
}

#[test]
fn group_norm_accepts_empty_batches_and_max_pool_propagates_nan() -> Result<()> {
    let group_norm = GroupNorm::new(2, 4, 1e-5)?;
    let x = Tensor::parameter(Vec::new(), vec![0, 4, 2, 3])?;
    let output = group_norm.forward(&x)?;
    assert_eq!(output.shape(), x.shape());
    output.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), Vec::<f64>::new());
    let x = Tensor::parameter(vec![1., f64::NAN, 3., 4.], vec![1, 1, 2, 2])?;
    let output = MaxPool2d::new([2, 2], [2, 2], [0, 0])?.forward(&x)?;
    assert!(output.item()?.is_nan());
    output.backward()?;
    assert_eq!(x.grad().unwrap(), vec![0., 1., 0., 0.]);
    Ok(())
}

#[test]
fn image_index_transforms_preserve_exact_integer_storage() -> Result<()> {
    let x = Tensor::from_i64(vec![i64::MAX, i64::MIN], vec![1, 1, 2])?;
    assert_eq!(
        pad(&x, &[1, 1], PaddingMode::Replicate)?.data_i64()?,
        vec![i64::MAX, i64::MAX, i64::MIN, i64::MIN]
    );
    let x = Tensor::from_i64(
        vec![i64::MAX, i64::MIN, 9_007_199_254_740_993, -7],
        vec![1, 4, 1, 1],
    )?;
    let shuffled = PixelShuffle::new(2)?.forward(&x)?;
    assert_eq!(
        PixelUnshuffle::new(2)?.forward(&shuffled)?.data_i64()?,
        x.data_i64()?
    );
    Ok(())
}

#[test]
fn hard_activation_boundary_gradients_follow_pytorch() -> Result<()> {
    let values = vec![-3., -1., 0., 1., 3., 6.];
    let cases: Vec<(Box<dyn Module>, Vec<f64>)> = vec![
        (Box::new(Hardtanh::default()), vec![0., 0., 1., 0., 0., 0.]),
        (Box::new(Relu6), vec![0., 0., 0., 1., 1., 0.]),
        (
            Box::new(Hardsigmoid),
            vec![0., 1. / 6., 1. / 6., 1. / 6., 0., 0.],
        ),
        (Box::new(Hardswish), vec![0., 1. / 6., 0.5, 5. / 6., 1., 1.]),
    ];
    for (module, expected) in cases {
        let x = Tensor::parameter(values.clone(), vec![6])?;
        module.forward(&x)?.sum()?.backward()?;
        for (&a, b) in x.grad().unwrap().iter().zip(expected) {
            assert!((a - b).abs() < 1e-8);
        }
    }
    Ok(())
}

#[test]
fn pooling_indices_are_local_to_each_batch_channel_plane() -> Result<()> {
    use xiyiml::nn::{PoolConfig, PoolNd};
    let x = Tensor::new(vec![5., 1., 2., 8., 9., 4., 6., 7.], vec![2, 2, 2])?;
    let pool = PoolNd::max(PoolConfig::new(vec![2]))?;
    let (values, indices) = pool.forward_with_indices(&x)?;
    assert_eq!(values.data(), vec![5., 8., 9., 7.]);
    assert_eq!(indices, vec![0, 1, 0, 1]);
    assert!(
        PoolNd::avg(PoolConfig::new(vec![2]))?
            .forward_with_indices(&x)
            .is_err()
    );
    Ok(())
}

#[test]
fn convolution_rejects_mixed_and_integral_dtypes() -> Result<()> {
    use xiyiml::{
        nn::{Conv1d, Conv2d, Conv2dConfig, ConvNdConfig},
        random::Rng,
    };
    let model = Conv2d::new(Conv2dConfig::default(), &mut Rng::new(1))?;
    let x = Tensor::full(&[1, 1, 4, 4], 1.0, DType::F32)?;
    assert!(model.forward(&x).is_err());
    model.to_dtype(DType::F32)?;
    assert_eq!(model.forward(&x)?.dtype(), DType::F32);
    assert!(
        model
            .forward(&Tensor::full(&[1, 1, 4, 4], 1.0, DType::I64)?)
            .is_err()
    );
    let model = Conv1d::new(ConvNdConfig::new(1, 1, vec![3]), &mut Rng::new(1))?;
    assert!(
        model
            .forward(&Tensor::full(&[1, 1, 4], 1.0, DType::F32)?)
            .is_err()
    );
    Ok(())
}
