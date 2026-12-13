use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    no_grad,
    optim::{Optimizer, Sgd},
    snn::{
        SpikingLayer, Surrogate,
        coding::{
            DsrConfig, DsrNeuron, FewSpikeNode, FewSpikeTable, HgNode, OutlierAwareThresholdNode,
        },
    },
};

fn row(name: &str) -> Vec<Vec<f64>> {
    include_str!("fixtures/snn_coding.tsv")
        .lines()
        .map(|l| l.split('\t'))
        .find_map(|mut parts| {
            (parts.next() == Some(name)).then(|| {
                parts
                    .map(|s| {
                        s.split_ascii_whitespace()
                            .map(|v| v.parse().unwrap())
                            .collect()
                    })
                    .collect()
            })
        })
        .unwrap()
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        assert!((x - y).abs() < 2e-6, "{x} != {y}");
    }
}
fn input(data: &[f64], shape: &[usize]) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(data.to_vec(), shape, DType::F32)?;
    x.set_requires_grad(true)?;
    Ok(x)
}
#[test]
fn dsr_matches_spikingjelly_outputs_and_rate_coded_gradients() -> Result<()> {
    for leak in [false, true] {
        let c = DsrConfig {
            steps: 4,
            threshold: 1.,
            threshold_grad_scale: 0.75,
            ..if leak {
                DsrConfig::lif()
            } else {
                DsrConfig::default()
            }
        };
        let cell = if leak {
            DsrNeuron::lif(2., 0.5, c, DType::F32)?
        } else {
            DsrNeuron::integrate_and_fire(c, DType::F32)?
        };
        let expected = row(if leak { "dsr_lif" } else { "dsr_if" });
        let x = input(&expected[0], &[4, 5])?;
        let seed = Tensor::new_with_dtype(expected[1].clone(), [4, 5], DType::F32)?;
        let y = cell.multi_step(&x)?;
        assert_eq!(y.data(), expected[2]);
        assert_eq!(no_grad(|| cell.forward(&x))?.data(), expected[2]);
        y.mul(&seed)?.sum()?.backward()?;
        close(&x.grad().unwrap(), &expected[3]);
        close(&cell.threshold.grad().unwrap(), &expected[4]);
        assert_eq!(cell.rate(&x)?.shape(), [5]);
        let mut sgd = Sgd::new(cell.trainable_parameters()?, 0.01)?;
        sgd.step()?;
        assert!(cell.threshold.item()? < 1.);
        let expected = cell.forward(&x)?;
        let layer = SpikingLayer::sequence(cell);
        assert_eq!(
            layer.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?.data(),
            expected.data()
        );
    }
    Ok(())
}
#[test]
fn dsr_gradient_windows_distinguish_if_and_lif_endpoints() -> Result<()> {
    for leak in [false, true] {
        let c = DsrConfig {
            threshold: 1.,
            ..Default::default()
        };
        let neuron = if leak {
            DsrNeuron::lif(2., 0.5, c, DType::F64)?
        } else {
            DsrNeuron::integrate_and_fire(c, DType::F64)?
        };
        let bound = if leak { 4. } else { 1. };
        let x = Tensor::parameter([0., bound].repeat(20), [20, 2])?;
        neuron.multi_step(&x)?.sum()?.backward()?;
        close(&x.grad().unwrap(), &[if leak { 0. } else { 1. }; 40]);
        assert_eq!(neuron.threshold.grad().unwrap(), [0.]);
    }
    Ok(())
}

#[test]
fn coding_rejects_malformed_tables_and_respects_threshold_floor() -> Result<()> {
    assert!(FewSpikeTable::new([0.], [], [1.]).is_err());
    assert!(FewSpikeTable::new([f64::NAN], [1.], [1.]).is_err());
    let t = FewSpikeTable::new([1.], [1.], [1.])?;
    assert!(HgNode::new(&[t.clone(), t.clone(), t.clone()], &[1., 1.]).is_err());
    assert!(OutlierAwareThresholdNode::new(t.clone(), t.clone(), 1., Some(0.5)).is_err());
    assert!(
        FewSpikeNode::new(t)?
            .multi_step(&Tensor::ones(&[2, 1])?)
            .is_err()
    );
    let config = DsrConfig {
        steps: 2,
        lower_bound: 0.25,
        ..DsrConfig::default()
    };
    assert!(DsrNeuron::lif(0., 1., config, DType::F64).is_err());
    let d = DsrNeuron::integrate_and_fire(config, DType::F64)?;
    d.threshold.assign(&[-1.])?;
    let x = Tensor::parameter(vec![1.; 4], [2, 2])?;
    let y = d.multi_step(&x)?;
    assert_eq!(y.data(), [0.25; 4]);
    y.sum()?.backward()?;
    assert_eq!(d.threshold.grad().unwrap(), [0.]);
    assert!(d.multi_step(&Tensor::ones(&[3, 2])?).is_err());
    Ok(())
}

#[test]
fn few_spike_tables_match_spikingjelly_time_order_and_gradients() -> Result<()> {
    let a = FewSpikeTable::new([0.5, 0.25, 0.125], [0.5, 0.25, 0.125], [1., 0.5, 0.25])?;
    let b = FewSpikeTable::new([2., 1., 0.5], [2., 1., 0.5], [4., 2., 1.])?;
    macro_rules! check {
        ($key:expr,$node:expr) => {{
            let expected = row($key);
            let node = $node;
            assert_eq!(node.k(), 3);
            let x = input(&expected[0], &[11])?;
            let y = node.forward(&x)?;
            assert_eq!(y.data(), expected[1]);
            assert_eq!(no_grad(|| node.single_step(&x))?.data(), expected[1]);
            y.sum()?.backward()?;
            close(&x.grad().unwrap(), &expected[2]);
            let seq = input(&expected[3], &[3, 11])?;
            let seed = Tensor::new_with_dtype(expected[4].clone(), [3, 11], DType::F32)?;
            let s = node.multi_step(&seq)?;
            assert_eq!(s.data(), expected[5]);
            assert_eq!(no_grad(|| node.multi_step(&seq))?.data(), expected[5]);
            s.mul(&seed)?.sum()?.backward()?;
            close(&seq.grad().unwrap(), &expected[6]);
        }};
    }
    check!(
        "few",
        FewSpikeNode::new(a.clone())?.with_surrogate(Surrogate::Sigmoid { alpha: 4. })?
    );
    check!("hg", HgNode::new(&[a.clone(), b.clone()], &[1.])?);
    check!(
        "outlier",
        OutlierAwareThresholdNode::new(a, b, 1., Some(3.))?
    );
    Ok(())
}
