use xiyiml::snn::conversion::{SignedQcfsSequenceEncoder, Stbif, StbifState};
use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, Sequential},
    random::Rng,
    snn::{
        Neuron, NeuronConfig, Reset,
        conversion::{Calibration, ConversionGraph, Converted},
    },
};

#[test]
fn spikezip_preserves_bounded_counts_residual_and_explicit_state() -> Result<()> {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let input = Tensor::new_with_dtype(
            vec![0.5, -0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5],
            [4, 2],
            dtype,
        )?;
        let mut cell = Stbif::new(0.5, 4, true)?;
        let (y, s) = cell.multi_step_with_state(&input, None)?;
        assert_eq!(y.data(), [0.5, -0.5, 0., -0.5, 0., 0.5, -0.5, 0.5]);
        assert_eq!(s.q.data(), [0.5, 0.5]);
        assert_eq!(s.acc_q.data(), [0., 0.]);
        assert_eq!(
            s.q.dtype(),
            if dtype == DType::F64 {
                dtype
            } else {
                DType::F32
            }
        );
        assert!(cell.accumulated().is_err());
        cell.multi_step(&input.narrow(0, 0, 2)?)?;
        assert_eq!(cell.accumulated()?.data(), [0.5, -1.]);
        assert!(
            cell.single_step(&Tensor::parameter(vec![1., 2.], [2])?)
                .is_err()
        );
        assert_eq!(cell.accumulated()?.data(), [0.5, -1.]);
        for t in 2..4 {
            assert_eq!(
                cell.single_step(&input.select(0, t)?)?.data(),
                y.select(0, t)?.data()
            );
        }
        assert_eq!(cell.accumulated()?.data(), [0., 0.]);
        cell.reset();
        assert!(cell.state().is_none());
    }
    let cell = Stbif::with_bounds(1., -2, 2)?;
    let state = StbifState {
        q: Tensor::zeros(&[2])?,
        acc_q: Tensor::new(vec![0.5, 1.5], [2])?,
    };
    let (y, _) = cell.single_step_with_state(&Tensor::ones(&[2])?, Some(&state))?;
    assert_eq!(y.data(), [1., 0.]);
    assert!(Stbif::new(1., 1, true).is_err());
    Ok(())
}

#[test]
fn signed_qcfs_replays_ties_respects_statistics_mask_and_ste() -> Result<()> {
    let scales = Tensor::new(vec![1., 1.], [2])?;
    let encoder = SignedQcfsSequenceEncoder::new(&scales, 4, -1)?;
    let x = Tensor::parameter(vec![0.5, -1.5, 2.5, -9.], [2, 2])?;
    let seq = encoder.encode_with_mask(&x, Some(&Tensor::from_bool(vec![true, false], [2])?))?;
    let stats = encoder.statistics().unwrap();
    assert_eq!(
        (
            stats.positive_spike_count,
            stats.negative_spike_count,
            stats.spike_value_count
        ),
        (0, 2, 8)
    );
    assert_eq!(stats.boundary_correction_fraction, 0.25);
    assert_eq!(seq.sum_dim(0, false)?.data(), [0., -2., 2., -4.]);
    let aggregate = encoder.reconstruct(&x)?;
    assert_eq!(aggregate.data(), seq.sum_dim(0, false)?.data());
    aggregate.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [1., 1., 1., 0.]);
    x.zero_grad();
    seq.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0., 1., 0., 1.]);
    let sample = Tensor::new(vec![0.375, -0.875, 1.5, 0.75], [1, 2, 2])?;
    let scale = Tensor::new(vec![0.25, 0.5], [2])?;
    let e = SignedQcfsSequenceEncoder::new(&scale, 4, 1)?;
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let a = sample.to_dtype(dtype)?;
        let y = e.forward(&a.unsqueeze(0)?)?;
        assert_eq!(y.shape(), [4, 1, 2, 2]);
        assert_eq!(y.sum_dim(0, false)?.data(), [0.5, -1., 1.5, 1.]);
        assert_eq!(y.sum_dim(0, false)?.data(), e.reconstruct(&a)?.data());
    }
    assert!(
        e.encode_with_mask(
            &sample,
            Some(&Tensor::from_bool(vec![false, false], [1, 2])?)
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn calibrated_soft_reset_carries_only_successful_frames() -> Result<()> {
    let mut model = Sequential::new().add(nn::Relu);
    let x = Tensor::parameter(vec![0.5, 1.5, -0.5, 2.], [1, 4])?;
    assert!(Converted::new(&model, &x, Calibration::Max).is_err());
    model.eval();
    let mut net = Converted::new(&model, &x, Calibration::Max)?;
    assert_eq!(net.scales(), [("0".into(), 2.)]);
    let first = net.single_step(&x)?;
    assert_eq!(first.data(), [0., 0., 0., 2.]);
    assert!(!first.requires_grad());
    let before = net.voltages().unwrap()[0].data();
    assert_eq!(before, [0.25, 0.75, -0.25, 0.]);
    assert_eq!(net.rate(&x, 4)?.data(), [0.5, 1.5, 0., 2.]);
    assert_eq!(net.voltages().unwrap()[0].data(), before);
    let bad = Tensor::new(vec![0., 0., 0., 0., 0., 0., 0., f64::NAN], [2, 1, 4])?;
    assert!(net.multi_step(&bad).is_err());
    assert_eq!(net.voltages().unwrap()[0].data(), before);
    let stream = Tensor::stack(&[x.clone(), x.clone(), x.clone()], 0)?;
    let tail = net.multi_step(&stream)?;
    assert_eq!(
        tail.data(),
        [0., 2., 0., 2., 0., 2., 0., 2., 2., 2., 0., 2.]
    );
    net.reset();
    assert!(net.voltages().is_none());
    assert_eq!(net.single_step(&x)?.data(), first.data());
    Ok(())
}

#[test]
fn percentile_ratio_and_moving_average_calibration_are_distinct() -> Result<()> {
    let mut model = Sequential::new().add(nn::Relu);
    model.eval();
    let x = Tensor::new(vec![-2., 1., 2., 4.], [2, 2])?;
    let q = Converted::new(&model, &x, Calibration::Percentile(75.))?;
    assert_eq!(q.scales()[0].1, 2.5);
    let ratio = Converted::new(&model, &x, Calibration::MaxRatio(0.5))?;
    assert_eq!(ratio.rate(&x, 4)?.data(), [0., 1., 2., 2.]);
    let avg = Converted::from_batches(&model, &[x.clone(), x.scale(3.)?], Calibration::Max, 0.25)?;
    assert_eq!(avg.scales()[0].1, 6.);
    for strategy in [
        Calibration::Percentile(101.),
        Calibration::MaxRatio(0.),
        Calibration::Percentile(f64::NAN),
    ] {
        assert!(Converted::new(&model, &x, strategy).is_err());
    }
    assert!(Converted::new(&model, &Tensor::zeros(&[2, 2])?, Calibration::Max).is_err());
    assert!(q.rate(&x, 0).is_err());
    Ok(())
}

#[test]
fn nested_affine_relu_and_batch_norm_keep_source_and_check_stale_weights() -> Result<()> {
    let mut rng = Rng::new(9);
    let linear = nn::Linear::new(2, 2, false, &mut rng)?;
    linear.weight.assign(&[1., 0., 0., 1.])?;
    let w = linear.weight.clone();
    let bn = nn::BatchNorm1d::new(2, 1e-5, 0.1)?;
    bn.running_var.assign(&[1. - 1e-5; 2])?;
    let a = nn::LinearRelu::new(2, 1, false, &mut rng)?;
    a.linear.weight.assign(&[0.5, 0.5])?;
    let hidden = Sequential::new()
        .add(linear)
        .add(bn)
        .add_named("act", nn::Relu)?;
    let mut model = Sequential::new()
        .add_named("block", hidden)?
        .add_named("readout", a)?;
    model.eval();
    let x = Tensor::new(vec![1., 1., 0.5, 0.5], [2, 2])?;
    let net = Converted::new(&model, &x, Calibration::Max)?;
    assert_eq!(
        net.scales(),
        [("block.act".into(), 1.), ("readout".into(), 1.)]
    );
    assert_eq!(net.rate(&x, 8)?.data(), model.forward(&x)?.data());
    assert!(net.rate(&x.unsqueeze(0)?, 4).is_err());
    assert_eq!(w.data(), [1., 0., 0., 1.]);
    w.assign(&[1., 1., 0., 1.])?;
    assert!(net.rate(&x, 8).is_err());
    Ok(())
}

#[test]
fn conv_bn_folding_and_unsupported_operators() -> Result<()> {
    let mut rng = Rng::new(4);
    let conv = nn::Conv2d::new(
        nn::Conv2dConfig {
            kernel_size: [1, 1],
            bias: false,
            ..Default::default()
        },
        &mut rng,
    )?;
    conv.weight.assign(&[2.])?;
    let bn = nn::BatchNorm2d::new(1, 1e-5, 0.1)?;
    bn.running_mean.assign(&[1.])?;
    bn.running_var.assign(&[1. - 1e-5])?;
    let x = Tensor::new(vec![1., 0., 0.75, 0.125], [1, 1, 2, 2])?;
    let mut model = Sequential::new()
        .add(conv)
        .add(bn)
        .add(nn::Relu)
        .add(nn::Flatten::default());
    model.eval();
    let net = Converted::new(&model, &x, Calibration::Max)?;
    assert_eq!(net.rate(&x, 4)?.data(), model.forward(&x)?.data());
    let mut bad = Sequential::new()
        .add(nn::Relu)
        .add_named("unsupported", nn::Tanh)?;
    bad.eval();
    let err = Converted::new(&bad, &x, Calibration::Max).unwrap_err();
    assert!(format!("{err}").contains("unsupported"));
    Ok(())
}

#[test]
fn residual_dag_reuses_weights_but_calibrates_each_call_site() -> Result<()> {
    let shared = nn::LinearRelu::new(2, 2, false, &mut Rng::new(10))?;
    shared.linear.weight.assign(&[1., 0., 0., 1.])?;
    let mut g = ConversionGraph::new();
    let x = g.input();
    let first = g.apply("a", x, &shared)?;
    let _dead = g.apply("unused", x, &nn::Tanh)?;
    let skip = g.add(x, x)?;
    let second = g.apply("b", skip, &shared)?;
    let residual = g.add(second, first)?;
    let out = g.concat(&[first, residual, first, skip], 1)?;
    let batch = Tensor::parameter(vec![1., 0.25, 0.5, 0.], [2, 2])?;
    let y = g.forward(out, &batch)?;
    assert_eq!(
        y.data(),
        [
            1., 0.25, 3., 0.75, 1., 0.25, 2., 0.5, 0.5, 0., 1.5, 0., 0.5, 0., 1., 0.
        ]
    );
    y.sum()?.backward()?;
    assert_eq!(batch.grad().unwrap(), [7., 7., 7., 2.]);
    assert_eq!(shared.linear.weight.grad().unwrap(), [7.5, 1.25, 5., 1.25]);
    let mut net = g.convert(out, &batch, Calibration::Max)?;
    assert_eq!(net.scales(), [("a".into(), 1.), ("b".into(), 2.)]);
    assert_eq!(net.rate(&batch, 4)?.data(), y.data());
    let stream = Tensor::stack(&vec![batch.clone(); 4], 0)?;
    let frames = net.multi_step(&stream)?;
    assert_eq!(frames.mean_dim(0, false)?.data(), y.data());
    assert!(!frames.requires_grad());
    assert_eq!(net.voltages().unwrap().len(), 2);
    let moving = g.convert_batches(
        first,
        &[batch.clone(), batch.scale(3.)?],
        Calibration::Max,
        0.25,
    )?;
    assert_eq!(moving.scales(), [("a".into(), 1.5)]);
    shared.linear.weight.assign(&[2., 0., 0., 1.])?;
    assert!(net.rate(&batch, 4).is_err());
    assert_eq!(
        g.convert(first, &batch, Calibration::Max)?.scales(),
        [("a".into(), 2.)]
    );
    Ok(())
}

#[test]
fn residual_wrapper_and_graph_cache_both_preserve_input_skip() -> Result<()> {
    let branch = Sequential::new().add_named("gate", nn::Relu)?;
    let mut model = Sequential::new()
        .add_named("skip", nn::Residual { branch })?
        .add(nn::AdaptiveAvgPool1d::new([1])?);
    model.eval();
    let x = Tensor::new(vec![1., 0.5, -1., 0.25, 0.75, 0.5, 1., -0.5], [2, 1, 4])?;
    let expected = model.forward(&x)?;
    let net = Converted::new(&model, &x, Calibration::Max)?;
    assert_eq!(net.scales(), [("skip.branch.gate".into(), 1.)]);
    assert_eq!(net.rate(&x, 4)?.data(), expected.data());
    let mut g = ConversionGraph::new();
    let input = g.input();
    let out = g.apply("net", input, &model)?;
    let mix = g.add(out, input)?;
    assert_eq!(
        g.convert(mix, &x, Calibration::Max)?.rate(&x, 4)?.data(),
        expected.add(&x)?.data()
    );
    Ok(())
}

#[test]
fn conversion_rejects_invalid_edges_modes_and_corrupt_streams() -> Result<()> {
    let mut g = ConversionGraph::new();
    let input = g.input();
    let foreign = ConversionGraph::new().input();
    let x = Tensor::new(vec![1., 0.25], [1, 2])?;
    assert!(g.add(input, foreign).is_err());
    assert!(g.convert(foreign, &x, Calibration::Max).is_err());
    assert!(g.convert(input, &x, Calibration::Max).is_err());
    assert!(g.concat(&[], 1).is_err());
    assert!(g.relu("a.b", input).is_err());
    let training = Sequential::new().add(nn::Relu);
    let bad = g.apply("training", input, &training)?;
    assert!(g.forward(bad, &x).is_err());
    assert!(g.convert(bad, &x, Calibration::Max).is_err());
    let a = g.relu("a", input)?;
    assert!(g.relu("a", input).is_err());
    let invalid = g.concat(&[a, input], 7)?;
    assert!(g.convert(invalid, &x, Calibration::Max).is_err());
    let b = g.relu("b", a)?;
    let mut net = g.convert(b, &x, Calibration::Max)?;
    net.single_step(&x)?;
    let snapshot = net.voltages().unwrap();
    snapshot[0].assign(&[44., 44.])?;
    assert_eq!(net.voltages().unwrap()[0].data(), [0., 0.25]);
    assert!(net.single_step(&x.to_dtype(DType::F32)?).is_err());
    let broken = Tensor::new(vec![1., 0.5, 1., f64::INFINITY], [2, 1, 2])?;
    assert!(net.multi_step(&broken).is_err());
    assert_eq!(net.voltages().unwrap()[0].data(), [0., 0.25]);
    Ok(())
}

#[test]
fn relu6_caps_the_drive_and_no_standalone_batch_norm_mutates_buffers() -> Result<()> {
    let bn = nn::BatchNorm2d::new(1, 1e-5, 0.1)?;
    bn.running_var.assign(&[1. - 1e-5])?;
    let mean = bn.running_mean.clone();
    let mut m = Sequential::new()
        .add(bn)
        .add(nn::Relu6)
        .add(nn::AdaptiveAvgPool2d::new([1, 1])?);
    m.eval();
    let x = Tensor::new(vec![100., 3., 1.5, 0.], [1, 1, 2, 2])?;
    let mut net = Converted::new(&m, &x, Calibration::Max)?;
    assert_eq!(net.scales(), [("1".into(), 6.)]);
    assert_eq!(net.rate(&x, 4)?.data(), m.forward(&x)?.data());
    net.single_step(&x)?;
    assert_eq!(net.voltages().unwrap()[0].data(), [0., 0.5, 0.25, 0.]);
    assert_eq!(mean.data(), [0.]);
    mean.assign(&[0.5])?;
    assert!(net.single_step(&x).is_err());
    Ok(())
}

#[test]
fn in_place_scan_matches_scaled_soft_if_at_storage_precision() -> Result<()> {
    let mut model = Sequential::new().add(nn::Relu);
    model.eval();
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(vec![2.7, 0.1, -1.1, 0.75, 0.2, 1.1], [2, 3], dtype)?
            .transpose(0, 1)?;
        let mut net = Converted::new(&model, &x, Calibration::MaxRatio(0.95))?;
        let scale = net.scales()[0].1;
        let neuron = Neuron::integrate_and_fire(NeuronConfig {
            reset: Reset::Soft,
            ..Default::default()
        })?;
        let norm = x.scale(scale.recip())?;
        let mut total = Tensor::zeros(&x.shape())?;
        for _ in 0..17 {
            let frame = neuron.single_step(&norm)?.scale(scale)?;
            total = total.add(&frame.to_dtype(DType::F64)?)?;
            assert_eq!(net.single_step(&x)?.data(), frame.data());
            assert_eq!(
                net.voltages().unwrap()[0].data(),
                neuron.voltage().unwrap().data()
            );
        }
        assert_eq!(
            net.rate(&x, 17)?.data(),
            total.scale(1. / 17.)?.to_dtype(dtype)?.data()
        );
    }
    let tiny = Tensor::full(&[1, 1], 1., DType::F16)?;
    assert!(Converted::new(&model, &tiny, Calibration::MaxRatio(1e-30)).is_err());
    Ok(())
}
