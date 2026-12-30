use xiyiml::{
    DType, Result, Tensor,
    func::functional_call,
    nn::{self, Module},
    random::Rng,
    snn::{
        Neuron, NeuronConfig, Reset, SpikingLayer,
        exchange::{NirGraph, NirNode, lava},
        layer::SeqToAnn,
    },
};

const FIXTURE: &str = include_str!("fixtures/snn_exchange.tsv");
fn fixture() -> Vec<u8> {
    FIXTURE
        .lines()
        .next()
        .unwrap()
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
        .collect()
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < 1e-10, "{i} {x} {y}");
    }
}
#[test]
fn official_hdf5_deflate_runtime_state_and_training() -> Result<()> {
    let bytes = fixture();
    let net = NirGraph::decode(&bytes, 1e-4)?;
    assert_eq!(net.input_shape(), [3]);
    assert_eq!(net.output_shape(), [2]);
    assert_eq!(net.trainable_parameters()?.len(), 2);
    let x = Tensor::parameter(vec![0.5, 0., 0., 0.5, 0.5, 0., 1., 0., 0.], [1, 3, 3])?;
    let y = net.forward(&x)?;
    assert_eq!(y.data(), [0., 0., 1., 1., 1., 0.]);
    let (a, state) = net.forward_chunk(&x.narrow(1, 0, 1)?, None)?;
    let (b, _) = net.forward_chunk(&x.narrow(1, 1, 2)?, Some(&state))?;
    assert_eq!(Tensor::concat(&[a, b], 1)?.data(), y.data());
    let saved = net.encode()?;
    assert_eq!(&saved[..8], b"\x89HDF\r\n\x1a\n");
    let reloaded = NirGraph::decode(&saved, 1e-4)?;
    assert_eq!(reloaded.forward(&x)?.data(), y.data());
    assert_eq!(
        functional_call(&net, &net.state_dict(), &x, true)?.data(),
        y.data()
    );
    y.sum()?.backward()?;
    for p in net.parameters().iter().chain([&x]) {
        assert!(p.grad().unwrap().iter().any(|g| g.abs() > 0.));
    }
    assert!(NirGraph::decode(&saved, 1e-3).is_err());
    Ok(())
}

#[test]
fn exports_convolutions_avgpool_flatten_plif_cuba_and_dt() -> Result<()> {
    let mut rng = Rng::new(3);
    let cfg = NeuronConfig {
        threshold: 0.125,
        ..Default::default()
    };
    let seq = nn::Sequential::new()
        .add(SeqToAnn::new(nn::Conv2d::new(
            nn::Conv2dConfig {
                out_channels: 2,
                padding: [1; 2],
                ..Default::default()
            },
            &mut rng,
        )?))
        .add(SeqToAnn::new(nn::AvgPool2d::new([2; 2], [2; 2], [0; 2])?))
        .add(nn::Flatten::new(2))
        .add(nn::Linear::new(8, 3, false, &mut rng)?)
        .add(SpikingLayer::sequence(Neuron::parametric_lif(
            2.,
            false,
            cfg,
            DType::F64,
        )?))
        .add(SpikingLayer::sequence(Neuron::cuba_lif(0.5, 0.75, cfg)?));
    let net = NirGraph::from_sequential(&seq, &[1, 4, 4], 0.001)?;
    let net = NirGraph::decode(&net.encode()?, 0.001)?;
    let x = Tensor::parameter((0..96).map(|n| (n % 7) as f64).collect(), [2, 3, 1, 4, 4])?;
    let y = net.forward(&x)?;
    assert_eq!(seq.forward(&x)?.data(), y.data());
    y.sum()?.backward()?;
    assert!(x.grad().is_some());
    let conv = nn::Conv1d::new(nn::ConvNdConfig::new(2, 3, [2]), &mut rng)?;
    let seq = nn::Sequential::new()
        .add(SeqToAnn::new(conv))
        .add(SpikingLayer::sequence(Neuron::lif(2., true, cfg)?));
    let net = NirGraph::from_sequential(&seq, &[2, 6], 0.01)?;
    let net = NirGraph::decode(&net.encode()?, 0.01)?;
    let x = Tensor::ones(&[1, 2, 2, 6])?;
    assert_eq!(net.forward(&x)?.data(), seq.forward(&x)?.data());
    Ok(())
}

#[test]
fn branching_graph_sums_inputs_and_rejects_incompatible_topologies() -> Result<()> {
    let nodes = || {
        vec![
            ("input".to_string(), NirNode::Input(vec![2])),
            ("a".to_string(), NirNode::If(Default::default())),
            ("b".to_string(), NirNode::If(Default::default())),
            ("out".to_string(), NirNode::Output(vec![2])),
        ]
    };
    let edges = vec![
        ("input".into(), "b".into()),
        ("input".into(), "a".into()),
        ("b".into(), "out".into()),
        ("a".into(), "out".into()),
    ];
    let graph = NirGraph::new(nodes(), edges.clone(), 1e-4)?;
    assert_eq!(graph.forward(&Tensor::ones(&[1, 1, 2])?)?.data(), [2., 2.]);
    for extra in [("a", "input"), ("a", "a"), ("missing", "b"), ("b", "out")] {
        let mut e = edges.clone();
        e.push((extra.0.into(), extra.1.into()));
        assert!(NirGraph::new(nodes(), e, 1e-4).is_err());
    }
    let cfg = NeuronConfig {
        reset: Reset::Soft,
        ..Default::default()
    };
    let seq = nn::Sequential::new().add(SpikingLayer::sequence(Neuron::integrate_and_fire(cfg)?));
    assert!(NirGraph::from_sequential(&seq, &[2], 1e-4).is_err());
    Ok(())
}

#[test]
fn rejects_truncated_global_heap_and_oversized_variable_strings() {
    let data = fixture();
    let heap = data.windows(5).position(|v| v == b"GCOL\x01").unwrap();
    for size in [16u64, 32, u64::MAX] {
        let mut bad = data.clone();
        bad[heap + 8..heap + 16].copy_from_slice(&size.to_le_bytes());
        assert!(NirGraph::decode(&bad, 1e-4).is_err());
    }
    let mut reference = Vec::from(5u32.to_le_bytes());
    reference.extend((heap as u64).to_le_bytes());
    reference.extend(1u32.to_le_bytes());
    let start = data.windows(16).position(|s| s == reference).unwrap();
    let mut bad = data;
    bad[start..start + 4].copy_from_slice(&1025u32.to_le_bytes());
    bad[heap + 24..heap + 32].copy_from_slice(&1025u64.to_le_bytes());
    assert!(NirGraph::decode(&bad, 1e-4).is_err());
}

#[test]
fn malformed_or_oversized_hdf5_is_rejected_before_running() {
    let data = fixture();
    for end in [0, 12, 72, 96, 1024, data.len() - 1] {
        assert!(NirGraph::decode(&data[..end], 1e-4).is_err());
    }
    let mut bad = data.clone();
    bad[64..72].fill(255);
    assert!(NirGraph::decode(&bad, 1e-4).is_err());
    let mut corrupt = data;
    let tree = corrupt.windows(5).position(|p| p == b"TREE\x01").unwrap();
    let z = u64::from_le_bytes(corrupt[tree + 48..tree + 56].try_into().unwrap()) as usize;
    assert_eq!(corrupt[z] & 15, 8);
    corrupt[z + 2] ^= 8;
    assert!(NirGraph::decode(&corrupt, 1e-4).is_err());
}

#[test]
fn lava_threshold_modes_preserve_one_tick_neighbors_and_chunked_reset() -> Result<()> {
    let cfg = NeuronConfig {
        reset: Reset::Hard(0.),
        threshold: 1.,
        ..Default::default()
    };
    let tick = 1. / 4096.;
    for dtype in [DType::F32, DType::F64] {
        let frame = |values: Vec<f64>| Tensor::new_with_dtype(values, vec![1, 3], dtype);
        let first = frame(vec![0.5, 0.5, 0.5])?;
        let next = frame(vec![0.5 - tick, 0.5, 0.5 + tick])?;
        for (mode, at_threshold) in [
            (lava::ThresholdMode::Slayer, 0.),
            (lava::ThresholdMode::Inclusive, 1.),
        ] {
            let cell = lava::CubaLif::new(1., 0., cfg, 64, false, dtype)?.with_threshold_mode(mode);
            let (_, state) = cell.multi_step_with_state(&first, None)?;
            let (spikes, [_, v]) = cell.multi_step_with_state(&next, Some(&state))?;
            assert_eq!(spikes.data(), [0., at_threshold, 1.]);
            assert_eq!(v.data(), [1. - tick, 1. - at_threshold, 0.]);
        }
    }
    Ok(())
}

#[test]
fn lava_fixed_point_and_surrogate_gradients_match_spikingjelly() -> Result<()> {
    let rows = FIXTURE
        .lines()
        .skip(1)
        .map(|line| {
            line.split('\t')
                .map(|v| v.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let x = Tensor::parameter(rows[0].clone(), [6, 2])?;
    let cfg = NeuronConfig {
        threshold: 0.875,
        ..Default::default()
    };
    let cell = lava::CubaLif::new(0.25, 0.125, cfg, 64, true, DType::F64)?;
    let (y, [current, voltage]) = cell.multi_step_with_state(&x, None)?;
    let weight = Tensor::new((1..=12).map(f64::from).collect(), [6, 2])?;
    y.mul(&weight)?
        .sum()?
        .add(&voltage.sum()?.scale(0.75)?)?
        .add(&current.sum()?.scale(0.5)?)?
        .backward()?;
    close(&y.data(), &rows[1]);
    close(&current.data(), &rows[2]);
    close(&voltage.data(), &rows[3]);
    close(&x.grad().unwrap(), &rows[4]);
    close(&cell.current_decay.grad().unwrap(), &rows[5]);
    close(&cell.voltage_decay.grad().unwrap(), &rows[6]);
    close(&cell.quantize_8bit(&x, false)?.data(), &rows[7]);
    let m = SpikingLayer::sequence(cell);
    assert_eq!(m.parameters().len(), 2);
    assert_eq!(
        m.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?.data(),
        rows[1]
    );
    Ok(())
}
#[test]
fn lava_shift_saturation_broadcast_and_normalization() -> Result<()> {
    let signed = Tensor::from_i64(vec![-13, 13, i64::MIN], [3])?;
    assert_eq!(
        lava::right_shift_to_zero(&signed, 2)?.data_i64()?,
        [-3, 3, i64::MIN / 4]
    );
    let x = Tensor::parameter(vec![-5., 0.5, 6.], [3])?;
    let q = lava::quantize_8bit(&x, 64., true)?;
    assert_eq!(q.data(), [-256., 32., 255.]);
    q.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0., 64., 0.]);
    let d = Tensor::parameter(vec![1024., 2048.], [2])?;
    let state = Tensor::parameter(vec![0.125, -0.375, 0.5, 0.5], [2, 2])?;
    let y = lava::leaky_integrator(&Tensor::zeros(&[2, 2])?, &d, &state, 8)?;
    assert_eq!(y.data(), [0., -0.125, 0.375, 0.25]);
    y.sum()?.backward()?;
    assert_eq!(d.grad().unwrap(), [-0.625 / 4096., -0.125 / 4096.]);
    let x = Tensor::new(vec![0., 1., 2., 3.], [1, 2, 1, 2])?;
    let mut bn = lava::BatchNorm2d::new(2, DType::F64)?;
    assert_eq!(bn.forward(&x)?.data(), [-0.25, 0.25, -0.25, 0.25]);
    close(&bn.running_mean.data(), &[0.05, 0.25]);
    close(&bn.running_var.data(), &[0.125 * 2. / 3.]);
    bn.eval();
    assert_eq!(lava::time_first(&lava::time_last(&x)?)?.data(), x.data());
    assert_eq!(bn.forward(&x)?.shape(), x.shape());
    Ok(())
}
