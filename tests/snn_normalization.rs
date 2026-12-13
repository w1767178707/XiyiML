use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    no_grad, safetensors,
    snn::normalization::{BatchNormThroughTime, MpbnConfig, MpbnLif, TemporalEffectiveBatchNorm},
};
fn sample() -> Result<Tensor> {
    Tensor::parameter(
        vec![1., 0., 0., 1., 2., 4., 3., 0., 0., 2., 1., 0.5],
        [2, 3, 2],
    )
}
fn loss(x: &Tensor) -> Result<Tensor> {
    x.mul(&Tensor::new(
        (1..=12).map(|i| f64::from(i) / 10.).collect(),
        [2, 3, 2],
    )?)?
    .sum()
}
fn check(name: &str, values: &[Vec<f64>]) {
    let ref_row = include_str!("fixtures/snn_normalization.tsv")
        .lines()
        .find(|line| line.starts_with(name))
        .unwrap()
        .split('\t')
        .skip(1)
        .collect::<Vec<_>>();
    assert_eq!(ref_row.len(), values.len());
    for (expected, actual) in ref_row.iter().zip(values) {
        let numbers = expected
            .split_whitespace()
            .map(|x| x.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(numbers.len(), actual.len());
        for (a, b) in actual.iter().zip(numbers) {
            assert!((a - b).abs() < 1e-11, "{name}: {a} vs {b}");
        }
    }
}
#[test]
fn temporal_norms_match_torch_forward_gradients_and_statistics() -> Result<()> {
    let x = sample()?;
    let layer = TemporalEffectiveBatchNorm::new(2, 2)?;
    layer.scale.assign(&[1.2, 0.5])?;
    let y = layer.multi_step(&x)?;
    loss(&y)?.backward()?;
    let s = layer.state_dict();
    check(
        "tebn",
        &[
            y.data(),
            x.grad().unwrap(),
            layer.scale.grad().unwrap(),
            s["running_mean"].data(),
            s["running_var"].data(),
        ],
    );
    let x = sample()?;
    let mut layer = BatchNormThroughTime::new(2, 2)?;
    let y = layer.multi_step(&x)?;
    loss(&y)?.backward()?;
    let s = layer.state_dict();
    check(
        "bntt",
        &[
            y.data(),
            x.grad().unwrap(),
            layer.parameters()[1].grad().unwrap(),
            s["bn_list.0.running_mean"].data(),
            s["bn_list.1.running_var"].data(),
        ],
    );
    assert_eq!(layer.position(), 2);
    assert!(layer.single_step(&x.select(0, 0)?).is_err());
    layer.reset();
    layer.eval();
    let a = layer.single_step(&x.select(0, 0)?)?;
    let b = layer.single_step(&x.select(0, 1)?)?;
    assert_eq!(
        Tensor::stack(&[a, b], 0)?.data(),
        layer.multi_step_at(&x, 0)?.data()
    );
    Ok(())
}
#[test]
fn membrane_norm_trains_threshold_and_round_trips_weights() -> Result<()> {
    let cfg = MpbnConfig {
        learnable_threshold: true,
        ..Default::default()
    };
    let mut m = MpbnLif::new(2, cfg)?;
    let p = m
        .named_parameters()
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
    p["a"].assign(&[-0.1, 0.2])?;
    let x = sample()?;
    let (y, v) = m.multi_step_trace(&x, None)?;
    loss(&y)?.add(&loss(&v)?.scale(0.25)?)?.backward()?;
    let s = m.state_dict();
    check(
        "mpbn",
        &[
            y.data(),
            v.data(),
            x.grad().unwrap(),
            p["a"].grad().unwrap(),
            p["vbn.weight"].grad().unwrap(),
            p["vbn.bias"].grad().unwrap(),
            s["vbn.running_mean"].data(),
            s["vbn.running_var"].data(),
        ],
    );
    m.eval();
    let path = std::env::temp_dir().join(format!("xiyi-mpbn-{}.safetensors", std::process::id()));
    safetensors::save_model(&path, &m, Default::default())?;
    let mut copy = MpbnLif::new(2, cfg)?;
    safetensors::load_model(&path, &copy)?;
    std::fs::remove_file(path).unwrap();
    copy.eval();
    let z = x.transpose(0, 1)?;
    assert_eq!(
        no_grad(|| m.forward(&z))?.data(),
        no_grad(|| copy.forward(&z))?.data()
    );
    copy.fold_threshold(true, true)?;
    assert_eq!(
        no_grad(|| m.forward(&z))?.data(),
        no_grad(|| copy.forward(&z))?.data()
    );
    copy.train();
    copy.multi_step(&x)?;
    assert!((copy.state_dict()["bn_momentum"].item()? - 0.1 * 0.94 * 0.94).abs() < 1e-12);
    Ok(())
}
#[test]
fn time_and_membrane_state_reject_partial_updates() -> Result<()> {
    let layer = BatchNormThroughTime::new(2, 2)?;
    let p = layer.parameters();
    p[1].assign(&[f64::INFINITY, 0.])?;
    assert!(layer.multi_step(&sample()?).is_err());
    assert_eq!(layer.position(), 0);
    assert_eq!(
        layer.state_dict()["bn_list.0.num_batches_tracked"].data_i64()?,
        vec![0]
    );
    let mut m = MpbnLif::new(2, Default::default())?;
    m.to_dtype(DType::F32)?;
    let x = sample()?.to_dtype(DType::F32)?.reshape(&[2, 1, 2, 3, 1])?;
    let y = m.multi_step(&x)?;
    assert_eq!(y.dtype(), DType::F32);
    let v = m.voltage().unwrap().data();
    assert!(m.multi_step(&x.narrow(3, 0, 1)?).is_err());
    assert_eq!(v, m.voltage().unwrap().data());
    m.reset();
    assert!(m.voltage().is_none());
    m.eval();
    let y = m.multi_step(&x)?;
    m.reset();
    let a = m.single_step(&x.select(0, 0)?)?;
    let b = m.single_step(&x.select(0, 1)?)?;
    assert_eq!(y.data(), Tensor::stack(&[a, b], 0)?.data());
    Ok(())
}
