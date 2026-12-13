use std::{cell::Cell, time::Duration};
use xiyiml::{
    DType, Error, Result, Tensor,
    nn::{self, Module, Sequential, StepMode},
    no_grad,
    random::Rng,
    snn::{
        Neuron, Solver, SpikingLayer,
        functional::{extract_memories, reset_net, try_set_step_mode},
        layer::{Delay, SeqToAnn, TLastSeqToAnn},
        monitor::{Capture, Monitor},
        stats::{Inspector, LayerStats, Operations, Profile, Signal, When},
    },
};

fn reference(key: &str) -> Vec<f64> {
    include_str!("fixtures/snn_monitor.tsv")
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{key}\t")))
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}

#[test]
fn spikingjelly_counts_binary_analog_products_and_normalization() -> Result<()> {
    let check = |key: &str, x: Operations| {
        assert_eq!(
            reference(key),
            [x.flops as f64, x.macs as f64, x.acs as f64]
        )
    };
    let x = Tensor::new((0..12).map(|i| (i % 2) as f64).collect(), [2, 2, 3])?;
    let y = Tensor::new((0..24).map(|i| f64::from(i % 3 == 0)).collect(), [2, 3, 4])?;
    let a = x.add_scalar(0.25)?;
    let b = y.add_scalar(0.25)?;
    for (i, (l, r)) in [(&x, &y), (&x, &b), (&a, &y), (&a, &b)]
        .into_iter()
        .enumerate()
    {
        check(&format!("bmm{i}"), Operations::matmul(l, r)?);
    }
    check(
        "addmm",
        Operations::addmm(
            &Tensor::ones(&[4])?,
            &x.select(0, 0)?,
            &y.select(0, 0)?,
            2.,
            0.5,
        )?,
    );
    let mut norm = nn::BatchNorm1d::new(2, 1e-5, 0.1)?;
    check("bn1", Operations::batch_norm(&x, &norm)?);
    norm.eval();
    check("bn0", Operations::batch_norm(&x, &norm)?);
    let q = Tensor::ones(&[2, 4, 3, 5])?;
    let k = Tensor::ones(&[2, 2, 7, 5])?;
    let v = Tensor::ones(&[2, 2, 7, 8])?;
    for (i, backward) in [false, true].into_iter().enumerate() {
        assert_eq!(
            Operations::attention(&q, &k, &v, backward)?.flops as f64,
            reference("attention")[i]
        );
    }
    assert!(Operations::attention(&x, &k, &v, false).is_err());
    assert!(Operations::matmul(&x, &x).is_err());
    assert!(Operations::addmm(&Tensor::ones(&[3])?, &x, &y, 1., 0.).is_err());
    Ok(())
}

#[test]
fn pooling_overlap_and_checked_totals() -> Result<()> {
    let x = Tensor::ones(&[2, 5, 7])?;
    let y = Tensor::ones(&[2, 3, 4])?;
    let avg = Operations::adaptive_pool(&x, &y, 2, true)?;
    let max = Operations::adaptive_pool(&x, &y, 2, false)?;
    assert_eq!((avg.flops, avg.acs, max.flops, max.acs), (140, 116, 116, 0));
    assert_eq!(Operations::pool(&y, &[2, 3], true)?.flops, 144);
    assert_eq!(Operations::pool(&y, &[2, 3], false)?.flops, 120);
    assert!(Operations::pool(&y, &[usize::MAX, usize::MAX], true).is_err());
    assert!(Operations::adaptive_pool(&x, &y, 1, true).is_err());
    assert!(
        avg.checked_add(Operations {
            macs: 0,
            acs: 0,
            flops: u64::MAX
        })
        .is_err()
    );
    assert_eq!(
        LayerStats {
            dense_macs: 6,
            bias_adds: 4,
            ..Default::default()
        }
        .dense_flops()?,
        16
    );
    Ok(())
}

#[test]
fn spikingjelly_input_output_voltage_and_gradient_monitors_match() -> Result<()> {
    let first = Neuron::integrate_and_fire(Default::default())?;
    let second = Neuron::lif(
        2.,
        true,
        xiyiml::snn::NeuronConfig {
            threshold: 0.6,
            ..Default::default()
        },
    )?;
    let mut model = Sequential::new()
        .add(SpikingLayer::sequence(first))
        .add(Sequential::new().add(SpikingLayer::sequence(second)))
        .add(nn::Identity);
    try_set_step_mode(&mut model, StepMode::TimeMajor)?;
    let x = Tensor::parameter(reference("0.x"), [5, 2, 2])?;
    let log = Monitor::new(5)?;
    let y = log.forward_type::<SpikingLayer>(&model, &x)?;
    y.backward_with_grad(&reference("seed"))?;
    assert_eq!(log.len(), 2);
    for path in ["0", "1.0"] {
        let r = log.named(path).pop().unwrap();
        for (key, value) in [
            ("x", r.input),
            ("y", r.output),
            ("voltage", r.voltage),
            ("dx", r.grad_input),
            ("dy", r.grad_output),
        ] {
            let values = value.unwrap().data();
            let expected = reference(&format!("{path}.{key}"));
            assert_eq!(values.len(), expected.len());
            for (a, b) in values.iter().zip(expected) {
                assert!((a - b).abs() < 1e-13, "{path}.{key}: {a} vs {b}");
            }
        }
    }
    let handle = log.clone();
    log.close();
    handle.enable();
    assert!(handle.is_closed() && !log.is_enabled());
    let _ = log.forward_type::<SpikingLayer>(&model, &x)?;
    assert_eq!(log.len(), 2);
    Ok(())
}

#[test]
fn signed_events_and_counter_overrides_keep_final_voltage() -> Result<()> {
    let net = Sequential::new().add(SpikingLayer::rate(Neuron::ternary_if(Default::default())?));
    let x = Tensor::new(vec![-1.5, 1.5, 0.25], [1, 3, 1])?;
    let monitor = Monitor::with_spike_statistics(1, Capture::default(), 1)?;
    let mut profile = Profile::default();
    let mut inspect = Inspector::new();
    inspect.watch_type::<SpikingLayer<xiyiml::snn::DiscreteNeuron<1>>>(&monitor);
    let y = inspect.forward_sequential(&net, &x, &[], &mut profile)?;
    assert_eq!(y.item()?, 0.);
    assert_eq!(profile.total().emitted_events, 2);
    assert_eq!(
        monitor.get(0).unwrap().statistics.unwrap().per_frame,
        [1., 1., 0.]
    );
    inspect.counter::<SpikingLayer<xiyiml::snn::DiscreteNeuron<1>>>(|_, _, _, _| {
        Ok(LayerStats {
            dense_macs: 3,
            ..Default::default()
        })
    });
    profile.clear();
    let _ = inspect.forward_sequential(&net, &x, &[], &mut profile)?;
    assert_eq!(monitor.get(0).unwrap().voltage.unwrap().item()?, 0.25);
    assert_eq!(profile.total().dense_macs, 3);
    assert_eq!(profile.total().emitted_events, 0);
    Ok(())
}

#[derive(Debug, Default)]
struct Stateful(Cell<u32>);
impl Module for Stateful {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.0.set(self.0.get() + 1);
        x.scale(3.)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}
#[test]
fn inspector_runs_nested_leaves_once_and_captures_attributes_and_grads() -> Result<()> {
    let hidden = Sequential::new().add_named("custom", Stateful::default())?;
    let model = Sequential::new()
        .add_named("block", hidden)?
        .add_named("relu", nn::Relu)?;
    let x = Tensor::parameter(vec![1., -2.], [2])?;
    let monitor = Monitor::new(2)?;
    let mut p = Profile::default();
    let mut inspect = Inspector::new();
    inspect.strict(true).watch(&monitor, &["block.custom"])?;
    let layer = model
        .get_as::<Sequential>(0)
        .unwrap()
        .get_as::<Stateful>(0)
        .unwrap();
    inspect.counter::<Stateful>(|m, a, b, s| {
        assert_eq!(m.0.get(), 1);
        assert_eq!(a.data(), [1., -2.]);
        assert_eq!(b.data(), [3., -6.]);
        assert_eq!(s, Signal::Spikes);
        Ok(LayerStats {
            synaptic_acs: 3,
            ..Default::default()
        })
    });
    assert!(
        inspect
            .forward_sequential(&model, &x, &["block.custom"], &mut p)
            .is_err()
    );
    assert_eq!(layer.0.get(), 0);
    assert!(monitor.forward_sequential(&model, &x, &["miss"]).is_err());
    assert_eq!(layer.0.get(), 0);
    assert!(inspect.watch(&monitor, &["relu", "relu"]).is_err());
    inspect.counter::<nn::Relu>(|_, _, _, _| Ok(LayerStats::default()));
    let current = |m: &Stateful| Ok(Some(Tensor::scalar(m.0.get() as f64)));
    inspect
        .attribute("pre", When::Before, current)?
        .attribute("post", When::After, current)?;
    assert!(inspect.attribute("post", When::Before, current).is_err());
    let y = inspect.forward_sequential(&model, &x, &["block.custom"], &mut p)?;
    assert_eq!(layer.0.get(), 1);
    assert_eq!(p.total().synaptic_acs, 3);
    assert_eq!(p.layers().len(), 2);
    assert_eq!(monitor.len(), 1);
    assert!(monitor.get(1).is_none());
    y.sum()?.backward()?;
    let r = monitor.get(0).unwrap();
    assert_eq!(r.name, "block.custom");
    assert_eq!(r.attributes["pre"].item()?, 0.);
    assert_eq!(r.attributes["post"].item()?, 1.);
    assert_eq!(r.grad_output.unwrap().data(), [1., 0.]);
    assert_eq!(r.grad_input.unwrap().data(), [3., 0.]);
    assert_eq!(x.grad().unwrap(), [3., 0.]);
    Ok(())
}

#[test]
fn staged_history_is_bounded_and_failure_keeps_previous_records_and_hooks() -> Result<()> {
    let model = Sequential::new()
        .add(nn::Relu)
        .add(nn::Identity)
        .add(nn::Relu);
    let m = Monitor::new(2)?;
    let x = Tensor::parameter(vec![1., 0.], [2])?;
    let y = m.forward_sequential(&model, &x, &[])?;
    assert_eq!(
        m.records()
            .iter()
            .map(|r| r.name.as_str())
            .collect::<Vec<_>>(),
        ["1", "2"]
    );
    let mut plan = Inspector::new();
    let mut p = Profile::default();
    plan.watch(&m, &[])?
        .counter::<nn::Identity>(|_, _, _, _| Err(Error::InvalidArgument("fail".into())));
    assert!(plan.forward_sequential(&model, &x, &[], &mut p).is_err());
    assert!(p.layers().is_empty());
    assert_eq!(m.len(), 2);
    y.sum()?.backward()?;
    assert_eq!(m.get(0).unwrap().grad_output.unwrap().data(), [1., 0.]);
    assert_eq!(m.get(1).unwrap().grad_input.unwrap().data(), [1., 0.]);
    m.disable();
    let _ = m.forward_sequential(&model, &x, &[])?;
    assert_eq!(m.len(), 2);
    Ok(())
}

#[test]
fn rate_monitor_counts_pre_pooling_spikes_in_each_layout() -> Result<()> {
    let m = Monitor::with_spike_statistics(1, Capture::default(), 1)?;
    let mut model = Sequential::new().add(SpikingLayer::rate(Neuron::integrate_and_fire(
        Default::default(),
    )?));
    for (mode, axis) in [
        (StepMode::BatchFirst, 1),
        (StepMode::TimeMajor, 0),
        (StepMode::TimeLast, 2),
    ] {
        try_set_step_mode(&mut model, mode)?;
        let base = Tensor::parameter(vec![1., 0., 0., 1., 1., 0.5], [2, 3, 1])?;
        let x = base.movedim(&[1], &[axis])?;
        let expected = model.forward(&x)?;
        let grad = expected
            .sum()?
            .gradients(std::slice::from_ref(&base), None, false)?;
        let actual = m.forward_sequential(&model, &x, &["0"])?;
        assert_eq!(actual.data(), expected.data());
        actual.sum()?.backward()?;
        assert_eq!(grad[0].data(), base.grad().unwrap());
        let r = m.get(0).unwrap();
        assert_eq!(r.voltage.unwrap().data(), [0., 0.5]);
        assert_eq!(r.statistics.unwrap().per_frame, [2., 1., 0.]);
        assert_eq!(r.output.unwrap().shape(), [2, 1]);
        assert_eq!(r.grad_output.unwrap().data(), [1., 1.]);
    }
    try_set_step_mode(&mut model, StepMode::Single)?;
    let x = Tensor::new(vec![0.6, 0.25], [2, 1])?;
    let first = m.forward_sequential(&model, &x, &[])?;
    assert_eq!(first.data(), [0., 0.]);
    let second = m.forward_sequential(&model, &x, &[])?;
    assert_eq!(second.data(), [1., 0.]);
    assert_eq!(m.get(0).unwrap().statistics.unwrap().frames, 1);
    assert_eq!(m.get(0).unwrap().voltage.unwrap().data(), [0., 0.5]);
    Ok(())
}

#[test]
fn continuous_and_discrete_workload_uses_actual_states_and_substeps() -> Result<()> {
    let hh = Neuron::hodgkin_huxley(Default::default())?.with_solver(Solver::Rk4, 3)?;
    let x = Tensor::parameter(vec![10.; 12], [2, 3, 2])?;
    let (y, state) = hh.multi_step_with_state(&x.transpose(0, 1)?, None)?;
    let expected = LayerStats::neuron_with_state(&x.transpose(0, 1)?, &y, &state, 3)?;
    let model = Sequential::new().add(SpikingLayer::sequence(hh));
    let monitor = Monitor::new(1)?;
    let mut p = Profile::default();
    let out = Inspector::new()
        .strict(true)
        .watch(&monitor, &[])?
        .forward_sequential(&model, &x, &[], &mut p)?;
    assert_eq!(out.data(), y.transpose(0, 1)?.data());
    assert_eq!(p.total(), expected);
    assert_eq!(p.total().neuron_updates, 36);
    assert_eq!(
        monitor.get(0).unwrap().voltage.unwrap().data(),
        state[0].data()
    );
    let net = Sequential::new()
        .add(SpikingLayer::sequence(Neuron::alif(
            2.,
            true,
            0.8,
            0.2,
            Default::default(),
        )?))
        .add(SpikingLayer::rate(Neuron::srm(
            Default::default(),
            DType::F64,
        )?));
    p.clear();
    let y = Inspector::new()
        .strict(true)
        .forward_sequential(&net, &x, &[], &mut p)?;
    assert_eq!(y.data(), net.forward(&x)?.data());
    assert_eq!(p.layers()[0].stats.state_bytes, 4 * 2 * 8);
    assert_eq!(p.layers()[1].stats.state_bytes, 4 * (4 + 3 + 1 + 1) * 8);
    y.sum()?.backward()?;
    assert!(x.grad().unwrap().iter().all(|g| g.is_finite()));
    Ok(())
}

#[test]
fn frame_wrappers_count_grouped_transposed_edges_across_dimensions() -> Result<()> {
    use nn::{ConvNd, ConvNdConfig, ConvTranspose1d};
    for d in 1..=3 {
        let mut cfg = ConvNdConfig::new(4, 6, vec![2; d]);
        cfg.transposed = true;
        cfg.groups = 2;
        cfg.stride = vec![2; d];
        cfg.padding = vec![1; d];
        cfg.dilation = vec![2; d];
        cfg.output_padding = vec![1; d];
        let mut shape = vec![6, 4];
        shape.extend(vec![3; d]);
        let x = Tensor::new(
            (0..shape.iter().product())
                .map(|j| (j % 5) as f64 - 2.)
                .collect(),
            shape.clone(),
        )?;
        let mut rng = Rng::new(3);
        let conv = ConvNd::new(cfg.clone(), &mut rng)?;
        let count = conv.weight.numel();
        let weight = (0..count)
            .map(|i| f64::from(i % 3 != 0))
            .collect::<Vec<_>>();
        conv.bias.as_ref().unwrap().assign(&[0.; 6])?;
        conv.weight.assign(&weight)?;
        let stats = LayerStats::conv_nd(&x, &conv, Signal::Spikes)?;
        let sum = |t: &Tensor| -> Result<u64> { Ok(conv.forward(t)?.sum()?.item()? as u64) };
        let ones = Tensor::ones(&shape)?;
        assert_eq!(stats.synaptic_acs, sum(&x.abs()?)?);
        assert_eq!(stats.nonzero_connections, sum(&ones)?);
        let mask = Tensor::new(
            x.data().into_iter().map(|v| f64::from(v != 0.)).collect(),
            shape.clone(),
        )?;
        assert_eq!(stats.active_connections, sum(&mask)?);
        conv.weight.assign(&vec![1.; count])?;
        assert_eq!(stats.valid_connections, sum(&ones)?);
        assert_eq!(stats.bias_adds, conv.forward(&x)?.numel() as u64);
        conv.weight.assign(&weight)?;
        let mut s = vec![2, 3];
        s.extend(&shape[1..]);
        let x = x.reshape(&s)?;
        let mut p = Profile::default();
        let wrapped = Sequential::new().add(TLastSeqToAnn::new(conv));
        let out = p.forward_sequential(&wrapped, &x.movedim(&[1], &[-1])?, &["0"])?;
        assert_eq!(p.total(), stats);
        assert_eq!(out.shape().last(), Some(&3));
        if d == 1 {
            let trans = ConvTranspose1d::new(cfg, &mut rng)?;
            let net = Sequential::new().add(SeqToAnn::new(trans));
            let _ = p.forward_sequential(&net, &x, &["0"])?;
            assert_eq!(
                p.layers()[1].stats.nonzero_connections,
                stats.valid_connections
            );
        }
    }
    Ok(())
}

#[derive(Debug)]
struct Custom {
    first: Delay,
    later: nn::ModuleDict,
}
impl Module for Custom {
    xiyiml::register_step_children!(first, later);
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.later
            .get("out")
            .unwrap()
            .forward(&self.first.forward(x)?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[test]
fn mutable_registration_reaches_custom_and_standard_containers() -> Result<()> {
    let mut later = nn::ModuleDict::new();
    later.insert("out", Delay::new(1))?;
    let model = Custom {
        first: Delay::new(1),
        later,
    };
    let mut list = nn::ModuleList::new();
    list.push(model);
    try_set_step_mode(&mut list, StepMode::Single)?;
    let net = list.get(0).unwrap();
    let x = Tensor::ones(&[2, 1])?;
    for expected in [0., 0., 1.] {
        assert_eq!(net.forward(&x)?.data(), [expected; 2]);
    }
    let memories = extract_memories(&list)?;
    assert_eq!(
        memories
            .values()
            .iter()
            .map(|v| v.name())
            .collect::<Vec<_>>(),
        ["0.first.queue", "0.later.out.queue"]
    );
    reset_net(&list);
    assert_eq!(net.forward(&x)?.data(), [0.; 2]);
    let group =
        nn::CpuProcessGroup::connect("127.0.0.1:0".parse().unwrap(), 0, 1, Duration::from_secs(5))?;
    let mut wrapped = nn::DistributedDataParallel::new(Delay::new(1), group)?;
    try_set_step_mode(&mut wrapped, StepMode::Single)?;
    assert_eq!(wrapped.forward(&x)?.data(), [0.; 2]);
    assert_eq!(wrapped.forward(&x)?.data(), [1.; 2]);
    reset_net(&wrapped);
    assert_eq!(wrapped.forward(&x)?.data(), [0.; 2]);
    Ok(())
}

#[test]
fn replica_layout_changes_rebuild_workers_and_reject_temporal_shards() -> Result<()> {
    let make = || -> Result<SpikingLayer> {
        Ok(SpikingLayer::sequence(Neuron::integrate_and_fire(
            Default::default(),
        )?))
    };
    let mut parallel = nn::DataParallel::new(make()?, 2, make)?;
    let x = Tensor::parameter(
        (0..24)
            .map(|i| if i % 3 == 1 { 1.2 } else { 0.6 })
            .collect(),
        [4, 2, 3],
    )?;
    for mode in [
        StepMode::BatchFirst,
        StepMode::TimeLast,
        StepMode::BatchFirst,
    ] {
        try_set_step_mode(&mut parallel, mode)?;
        let expected = parallel.module.forward(&x)?;
        let y = no_grad(|| parallel.forward(&x))?;
        assert_eq!(y.data(), expected.data());
        let y = parallel.forward(&x)?;
        assert_eq!(y.data(), expected.data());
        let grad = expected
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?;
        x.zero_grad();
        y.sum()?.backward()?;
        assert_eq!(grad[0].data(), x.grad().unwrap());
    }
    for bad in [StepMode::Single, StepMode::TimeMajor] {
        assert!(try_set_step_mode(&mut parallel, bad).is_err());
        assert_eq!(parallel.step_mode(), Some(StepMode::BatchFirst));
        parallel.module.set_step_mode(bad);
        assert!(parallel.forward(&x).is_err());
        parallel.module.set_step_mode(StepMode::BatchFirst);
    }
    Ok(())
}
