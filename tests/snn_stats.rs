use xiyiml::{
    DType, Result, Tensor,
    nn::{ConfiguredConv, ConfiguredConvOptions, ConvPadding, ConvPaddingMode, Linear, Module},
    random::Rng,
    snn::{
        Neuron, Solver,
        stats::{EnergyModel, Execution, LayerStats, Profile, Signal},
    },
};

fn linear() -> Result<Linear> {
    let layer = Linear::new(3, 2, true, &mut Rng::new(17))?;
    layer.weight.assign(&[1., 0., -1., 0., 2., 3.])?;
    layer.bias.as_ref().unwrap().assign(&[0., 0.])?;
    Ok(layer)
}

#[test]
fn profile_measures_forward_preserves_backward_and_aggregates() -> Result<()> {
    let fc = linear()?;
    let lif = Neuron::lif(2., false, Default::default())?;
    let x = Tensor::parameter(
        vec![1., 2., -1., 0., -3., 2., 0., 1., 1., 0., 0., 0.],
        [2, 2, 3],
    )?;
    let mut profile = Profile::default();
    let drive = profile.measure(
        "fc",
        || fc.forward(&x),
        |_| LayerStats::linear(&x, &fc, Signal::Spikes),
    )?;
    let spikes = lif.multi_step(&drive)?;
    profile.neuron("lif", &spikes, 1, 1)?;
    let fc_stats = profile.layers()[0].stats;
    assert_eq!(profile.layers()[0].name, "fc");
    assert!(profile.layers()[0].elapsed.is_some());
    assert!(profile.layers()[1].elapsed.is_none());
    assert_eq!(fc_stats.dense_macs, 24);
    assert_eq!(fc_stats.valid_connections, 24);
    assert_eq!(fc_stats.nonzero_weights, 4);
    assert_eq!(fc_stats.nonzero_connections, 16);
    assert_eq!(fc_stats.active_inputs, 7);
    assert_eq!(fc_stats.active_connections, 10);
    assert_eq!(fc_stats.synaptic_acs, 15);
    assert_eq!(fc_stats.bias_adds, 8);
    assert_eq!(fc_stats.input_rate(), Some(11. / 12.));
    assert_eq!(fc_stats.firing_rate(), None);
    assert_eq!(fc_stats.parameter_bytes, 64);
    assert_eq!(fc_stats.input_bytes, 96);
    assert_eq!(fc_stats.output_bytes, 64);
    let totals = profile.total();
    assert_eq!(
        totals.firing_rate(),
        Some(spikes.data().iter().sum::<f64>() / 8.)
    );
    assert_eq!(totals.neuron_updates, 8);
    assert_eq!(totals.state_bytes, 32);
    assert_eq!(totals.state_traffic_bytes, 128);
    assert_eq!(totals.input_rate(), fc_stats.input_rate());
    let model = EnergyModel {
        mac_pj: 5.,
        ac_pj: 1.,
        update_pj: 2.,
        byte_pj: 0.5,
    };
    let estimate = totals.estimate(Execution::EventDriven, model)?;
    assert_eq!(
        estimate.memory_pj,
        (64. + 96. + 64. + 64. + 64. + 128.) / 2.
    );
    assert_eq!(estimate.total_pj(), 15. + 8. + 16. + estimate.memory_pj);
    assert_eq!(totals.estimate(Execution::Dense, model)?.synapse_pj, 120.);
    spikes.sum()?.backward()?;
    let grads = x.grad().unwrap();
    assert!(grads.iter().any(|&g| g != 0.));
    let fresh = Tensor::parameter(x.data(), x.shape())?;
    lif.reset();
    lif.multi_step(&fc.forward(&fresh)?)?.sum()?.backward()?;
    assert_eq!(grads, fresh.grad().unwrap());
    profile.clear();
    assert_eq!(profile.total(), LayerStats::default());
    assert!(profile.layers().is_empty());
    Ok(())
}

#[test]
fn mixed_signal_energy_keeps_bursts_and_analog_macs_distinct() -> Result<()> {
    let mut profile = Profile::default();
    let fc = linear()?;
    let x = Tensor::new(vec![0.5, -0.3, 1., 0., 0., 0.], [3, 2])?.transpose(0, 1)?;
    profile.linear("analog", &x, &fc, Signal::Analog)?;
    let burst = Tensor::from_i64(vec![0, -1, 3], [3])?;
    profile.linear("events", &burst, &fc, Signal::Spikes)?;
    profile.neuron("a", &Tensor::new(vec![0., 3.], [2, 1])?, 1, 3)?;
    profile.neuron("b", &Tensor::new(vec![0., 0., -1., 0.], [2, 2])?, 1, 1)?;
    let stats = profile.total();
    assert_eq!(stats.firing_rate(), Some(4. / 6.));
    assert_eq!(stats.input_rate(), Some(4. / 3.));
    assert_eq!(stats.synaptic_acs, 7);
    assert_eq!(stats.active_macs, 3);
    assert_eq!(stats.active_connections, 6);
    assert_eq!(stats.neuron_updates, 10);
    let model = EnergyModel::default();
    assert_eq!(
        stats.estimate(Execution::EventDriven, model)?.synapse_pj,
        3. * model.mac_pj + 7. * model.ac_pj
    );
    Ok(())
}

#[test]
fn neuron_counts_substeps_and_actual_state_dtypes() -> Result<()> {
    let hh = Neuron::hodgkin_huxley(Default::default())?.with_solver(Solver::Rk4, 4)?;
    let input = Tensor::ones(&[3, 2])?.to_dtype(DType::F32)?;
    let (spikes, state) = hh.multi_step_with_state(&input, None)?;
    let stats = LayerStats::neuron_with_state(&input, &spikes, &state, 4)?;
    assert_eq!(stats.neuron_updates, 24);
    assert_eq!(
        stats.state_bytes,
        state
            .iter()
            .map(|t| (t.numel() * t.dtype().element_size()) as u64)
            .sum::<u64>()
    );
    assert_eq!(stats.state_traffic_bytes, stats.state_bytes * 3 * 4 * 2);
    let input = Tensor::ones(&[3, 2, 3])?.to_dtype(DType::F32)?;
    let mixed = [
        Tensor::ones(&[2])?,
        Tensor::ones(&[2])?.to_dtype(DType::F32)?,
    ];
    let stats = LayerStats::neuron_with_state(&input, &spikes, &mixed, 2)?;
    assert_eq!(stats.input_bytes, 72);
    assert_eq!(stats.output_bytes, 24);
    assert_eq!(stats.state_bytes, 24);
    assert_eq!(stats.state_traffic_bytes, 288);
    Ok(())
}

fn check_convolution<const D: usize>(
    spatial: [usize; D],
    kernel: [usize; D],
    opts: ConfiguredConvOptions<D>,
) -> Result<()> {
    let mut shape = vec![4, 4];
    shape.extend(spatial);
    let mut ws = vec![6, 4 / opts.groups];
    ws.extend(kernel);
    let weight = Tensor::new(
        (0..ws.iter().product::<usize>())
            .map(|i| (i % 5) as f64 - 2.)
            .collect(),
        ws.clone(),
    )?;
    let input = Tensor::new(
        (0..shape.iter().product::<usize>())
            .map(|i| ((7 * i + i / 3) % 5) as f64 - 2.)
            .collect(),
        shape.clone(),
    )?;
    let binary = |x: &Tensor| {
        Tensor::new(
            x.data().iter().map(|&v| f64::from(v != 0.)).collect(),
            x.shape(),
        )
    };
    let reference = |x: &Tensor, w: Tensor| -> Result<(u64, u64)> {
        let y = ConfiguredConv::from_parameters(w, None, opts)?.forward(x)?;
        Ok((y.numel() as u64, y.data().iter().sum::<f64>() as u64))
    };
    let ones = Tensor::ones(&shape)?;
    let (outputs, valid) = reference(&ones, Tensor::ones(&ws)?)?;
    let (_, nonzero) = reference(&ones, binary(&weight)?)?;
    let (_, active) = reference(&binary(&input)?, binary(&weight)?)?;
    let (_, ac) = reference(&input.abs()?, binary(&weight)?)?;
    let conv = ConfiguredConv::from_parameters(weight, Some(Tensor::zeros(&[6])?), opts)?;
    let mut sequence = vec![2, 2];
    sequence.extend_from_slice(&shape[1..]);
    let mut profile = Profile::default();
    profile.conv("conv", &input.reshape(&sequence)?, &conv, Signal::Spikes)?;
    let stats = profile.total();
    assert_eq!(stats.bias_adds, outputs);
    assert_eq!(stats.output_bytes, outputs * 8);
    assert_eq!(
        stats.dense_macs,
        outputs * ws[1..].iter().product::<usize>() as u64
    );
    assert_eq!(stats.valid_connections, valid);
    assert_eq!(stats.nonzero_connections, nonzero);
    assert_eq!(stats.active_connections, active);
    assert_eq!(stats.synaptic_acs, ac);
    assert_eq!(stats.active_macs, 0);
    let analog = LayerStats::conv(&input, &conv, Signal::Analog)?;
    assert_eq!(analog.active_macs, active);
    assert_eq!(analog.synaptic_acs, 0);
    Ok(())
}

#[test]
fn all_padding_modes_match_dense_mask_convolutions_in_1d_2d_3d() -> Result<()> {
    for mode in [
        ConvPaddingMode::Zeros,
        ConvPaddingMode::Reflect,
        ConvPaddingMode::Replicate,
        ConvPaddingMode::Circular,
    ] {
        check_convolution(
            [5],
            [3],
            ConfiguredConvOptions {
                groups: 2,
                stride: [2],
                dilation: [2],
                padding: ConvPadding::Explicit([[2, 1]]),
                padding_mode: mode,
            },
        )?;
        check_convolution(
            [3, 5],
            [2, 3],
            ConfiguredConvOptions {
                groups: 2,
                stride: [1, 1],
                dilation: [1, 2],
                padding: ConvPadding::Same,
                padding_mode: mode,
            },
        )?;
        check_convolution(
            [3, 4, 5],
            [3, 2, 2],
            ConfiguredConvOptions {
                groups: 2,
                stride: [2, 1, 2],
                dilation: [1, 2, 1],
                padding: ConvPadding::Explicit([[1, 2], [2, 1], [2, 0]]),
                padding_mode: mode,
            },
        )?;
    }
    check_convolution(
        [1],
        [2],
        ConfiguredConvOptions {
            padding: ConvPadding::Symmetric([4]),
            padding_mode: ConvPaddingMode::Replicate,
            ..Default::default()
        },
    )?;
    check_convolution([5, 4], [2, 3], ConfiguredConvOptions::default())?;
    Ok(())
}

#[test]
fn unbatched_depthwise_silent_and_single_spike_boundary() -> Result<()> {
    let conv = ConfiguredConv::from_parameters(
        Tensor::ones(&[2, 1, 3, 3])?,
        None,
        ConfiguredConvOptions {
            groups: 2,
            padding: ConvPadding::Symmetric([1, 1]),
            ..Default::default()
        },
    )?;
    let x = Tensor::zeros(&[2, 3, 3])?;
    let empty = LayerStats::conv(&x, &conv, Signal::Spikes)?;
    assert_eq!(empty.dense_macs, 162);
    assert_eq!(empty.nonzero_connections, 98);
    assert_eq!(empty.active_connections, 0);
    let mut data = x.data();
    data[0] = 1.;
    data[13] = 2.;
    x.assign(&data)?;
    let stats = LayerStats::conv(&x, &conv, Signal::Spikes)?;
    assert_eq!(stats.active_connections, 4 + 9);
    assert_eq!(stats.synaptic_acs, 4 + 2 * 9);
    Ok(())
}

#[test]
fn standard_conv2d_uses_the_same_geometry_as_configured_conv() -> Result<()> {
    let config = xiyiml::nn::Conv2dConfig {
        in_channels: 4,
        out_channels: 6,
        kernel_size: [3, 2],
        groups: 2,
        stride: [2, 1],
        dilation: [1, 2],
        padding: [1, 2],
        bias: true,
    };
    let layer = xiyiml::nn::Conv2d::new(config, &mut Rng::new(7))?;
    let configured = ConfiguredConv::from_parameters(
        layer.weight.clone(),
        layer.bias.clone(),
        ConfiguredConvOptions {
            groups: config.groups,
            stride: config.stride,
            dilation: config.dilation,
            padding: ConvPadding::Symmetric(config.padding),
            ..Default::default()
        },
    )?;
    let x = Tensor::ones(&[3, 4, 7, 6])?;
    let mut profile = Profile::default();
    profile.conv2d("conv2d", &x, &layer, Signal::Spikes)?;
    assert_eq!(
        profile.total(),
        LayerStats::conv(&x, &configured, Signal::Spikes)?
    );
    assert_eq!(profile.total().bias_adds, layer.forward(&x)?.numel() as u64);
    Ok(())
}

#[test]
fn invalid_values_shapes_and_overflow_are_transactional() -> Result<()> {
    let mut p = Profile::default();
    let fc = linear()?;
    let bad = Tensor::new(vec![0.5, 0., 1.], [3])?;
    assert!(p.linear("bad", &bad, &fc, Signal::Spikes).is_err());
    assert!(
        p.measure(
            "bad",
            || fc.forward(&bad),
            |_| LayerStats::linear(&bad, &fc, Signal::Spikes)
        )
        .is_err()
    );
    assert!(
        p.measure(
            "bad",
            || fc.forward(&Tensor::ones(&[1])?),
            |_| Ok(LayerStats::default())
        )
        .is_err()
    );
    assert!(
        p.linear(
            "nan",
            &Tensor::new(vec![f64::NAN; 3], [3])?,
            &fc,
            Signal::Analog
        )
        .is_err()
    );
    assert!(
        p.linear(
            "overflow",
            &Tensor::from_i64(vec![0, 0, i64::MIN], [3])?,
            &fc,
            Signal::Spikes
        )
        .is_err()
    );
    assert!(p.neuron("bad", &Tensor::ones(&[2, 1])?, 0, 1).is_err());
    assert!(p.neuron("bad", &Tensor::ones(&[2, 1])?, 1, 0).is_err());
    assert!(p.layers().is_empty());
    let conv = ConfiguredConv::from_parameters(
        Tensor::ones(&[2, 1, 2])?,
        None,
        ConfiguredConvOptions {
            padding: ConvPadding::Symmetric([2]),
            padding_mode: ConvPaddingMode::Reflect,
            ..Default::default()
        },
    )?;
    assert!(
        p.conv("bad", &Tensor::ones(&[1, 2])?, &conv, Signal::Spikes)
            .is_err()
    );
    assert!(
        p.conv("bad", &Tensor::ones(&[3, 4])?, &conv, Signal::Spikes)
            .is_err()
    );
    let max = LayerStats {
        dense_macs: u64::MAX,
        ..Default::default()
    };
    p.record("max", max)?;
    assert!(p.record("overflow", max).is_err());
    assert_eq!(p.total(), max);
    assert_eq!(p.layers().len(), 1);
    for mac_pj in [-1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(
            max.estimate(
                Execution::Dense,
                EnergyModel {
                    mac_pj,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn automatic_profile_handles_nested_network_and_rate_gradients() -> Result<()> {
    use xiyiml::{nn::Sequential, snn::SpikingLayer};
    let hidden = Sequential::new()
        .add_named(
            "if",
            SpikingLayer::sequence(Neuron::integrate_and_fire(Default::default())?),
        )?
        .add_named("fc", Linear::new(2, 3, true, &mut Rng::new(3))?)?;
    let model = Sequential::new()
        .add_named("input", linear()?)?
        .add_named("hidden", hidden)?
        .add_named(
            "rate",
            SpikingLayer::rate(Neuron::parametric_lif(
                2.,
                false,
                Default::default(),
                DType::F64,
            )?),
        )?;
    let x = Tensor::parameter(
        (0..24).map(|i| (i % 7) as f64 / 2. - 1.).collect(),
        [2, 4, 3],
    )?;
    let mut inputs = model.parameters();
    inputs.push(x.clone());
    let reference = model.forward(&x)?;
    let grad = reference.sum()?.gradients(&inputs, None, false)?;
    let mut profile = Profile::default();
    let y = profile.forward_sequential(&model, &x, &["hidden.fc"])?;
    assert_eq!(reference.data(), y.data());
    for (a, b) in grad.iter().zip(y.sum()?.gradients(&inputs, None, false)?) {
        assert_eq!(a.data(), b.data());
    }
    let layers = profile.layers();
    assert_eq!(
        layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
        ["input", "hidden.if", "hidden.fc", "rate"]
    );
    assert!(layers.iter().all(|l| l.elapsed.is_some()));
    assert_eq!(
        layers[0].stats,
        LayerStats::linear(&x, model.get_as::<Linear>(0).unwrap(), Signal::Analog)?
    );
    assert_eq!(layers[1].stats.emitted_events, layers[2].stats.input_events);
    assert_eq!(layers[2].stats.spike_input_sites, 16);
    assert_eq!(layers[3].stats.emitted_events as f64, y.sum()?.item()? * 4.);
    assert_eq!(profile.total().neuron_updates, 40);
    assert_eq!(profile.total().state_bytes, 80);
    assert_eq!(profile.total().dense_macs, 96);
    assert_eq!(profile.total().input_events, layers[1].stats.emitted_events);
    let total = profile.total();
    assert!(profile.forward_sequential(&model, &x, &["input"]).is_err());
    assert!(
        profile
            .forward_sequential(&model, &x, &["hidden.fc", "hidden.fc"])
            .is_err()
    );
    assert_eq!(profile.layers().len(), 4);
    assert_eq!(profile.total(), total);
    Ok(())
}

#[test]
fn automatic_profile_validates_before_streaming_and_executes_once() -> Result<()> {
    use xiyiml::{
        nn::{Sequential, StepMode},
        snn::SpikingLayer,
    };
    let build = || -> Result<Sequential> {
        let mut layer = SpikingLayer::sequence(Neuron::integrate_and_fire(Default::default())?);
        layer.set_step_mode(StepMode::Single);
        Ok(Sequential::new().add(layer).add(xiyiml::nn::Relu))
    };
    let model = build()?;
    let baseline = build()?;
    let mut profile = Profile::default();
    let x = Tensor::new(vec![0.6; 3], [1, 3])?;
    assert!(
        profile
            .forward_sequential(&model, &x, &["unknown"])
            .is_err()
    );
    for value in [0., 1., 0., 1.] {
        let y = profile.forward_sequential(&model, &x, &[])?;
        assert_eq!(y.data(), [value; 3]);
        assert_eq!(y.data(), baseline.forward(&x)?.data());
    }
    assert_eq!(profile.layers().len(), 4);
    assert_eq!(profile.total().neuron_updates, 12);
    assert_eq!(profile.total().emitted_events, 6);
    Ok(())
}

#[test]
fn automatic_profile_covers_spatial_layers_and_discards_failed_run() -> Result<()> {
    use xiyiml::nn::{Conv1d, Conv2d, Conv2dConfig, ConvNdConfig, Sequential};
    let mut rng = Rng::new(2);
    let first = Conv1d::new(ConvNdConfig::new(2, 3, vec![2]), &mut rng)?;
    let x = Tensor::ones(&[2, 2, 6])?;
    let expected = LayerStats::conv_nd(&x, &first, Signal::Spikes)?;
    let one = Sequential::new().add(first);
    let mut p = Profile::default();
    let y = p.forward_sequential(&one, &x, &["0"])?;
    assert_eq!(y.data(), one.forward(&x)?.data());
    assert_eq!(p.total(), expected);
    assert_eq!(p.total().synaptic_acs, 120);
    let configured = ConfiguredConv::<2>::from_parameters(
        Tensor::ones(&[3, 1, 1, 1])?,
        None,
        Default::default(),
    )?;
    let two = Sequential::new()
        .add(Conv2d::new(Conv2dConfig::default(), &mut rng)?)
        .add(configured);
    let x = Tensor::ones(&[2, 1, 5, 5])?;
    let y = p.forward_sequential(&two, &x, &[])?;
    assert_eq!(y.data(), two.forward(&x)?.data());
    assert_eq!(p.layers().len(), 3);
    let total = p.total();
    assert!(p.forward_sequential(&two, &x, &["1"]).is_err());
    assert_eq!(p.total(), total);
    assert_eq!(p.layers().len(), 3);
    Ok(())
}
