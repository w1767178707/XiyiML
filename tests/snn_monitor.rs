use xiyiml::{
    Result, Tensor, func,
    nn::{self, Module},
    no_grad,
    snn::{
        Neuron,
        monitor::{Capture, Monitor},
    },
};
#[test]
fn monitored_frame_layers_share_parameters_but_never_reuse_replicas() -> Result<()> {
    let linear = nn::Linear::new(2, 1, true, &mut xiyiml::random::Rng::new(7))?;
    let weight = linear.weight.id();
    let frames = xiyiml::snn::layer::SeqToAnn::new(linear);
    assert!(frames.reusable_inference_replica());
    let monitor = Monitor::new(2)?;
    let observed = monitor.wrap("linear", frames);
    assert!(!observed.reusable_inference_replica());
    assert_eq!(observed.named_parameters()[0].1.id(), weight);
    let x = Tensor::ones(&[1, 2, 2])?;
    no_grad(|| observed.forward(&x))?;
    assert_eq!(monitor.len(), 1);
    Ok(())
}

#[test]
fn statistics_only_capture_records_time_major_counts_without_taps() -> Result<()> {
    let m = Monitor::with_capture(2, Capture::STATISTICS_ONLY)?;
    let x = Tensor::parameter(vec![1., 2., 0., 1., 0., 0.], [3, 2])?;
    let y = m.capture("sequence", &x, |v| Ok((v.clone(), Some(v.clone()))))?;
    assert_eq!(y.id(), x.id());
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [1.; 6]);
    let record = &m.records()[0];
    assert!(record.grad_output.is_none() && record.output.is_none() && record.voltage.is_none());
    let stats = record.statistics.as_ref().unwrap();
    assert_eq!(stats.per_frame, [3., 1., 0.]);
    assert_eq!(stats.mean_voltage, Some(4. / 6.));
    assert!(
        m.capture("invalid", &x, |_| Ok((Tensor::new(vec![-1.], [1])?, None)))
            .is_err()
    );
    assert_eq!(m.len(), 1);
    Ok(())
}

#[test]
fn batch_first_wrappers_record_frame_statistics_and_gradients() -> Result<()> {
    let m = Monitor::with_spike_statistics(2, Capture::default(), 1)?;
    let module = m.wrap(
        "if",
        xiyiml::snn::SpikingLayer::sequence(Neuron::integrate_and_fire(Default::default())?),
    );
    let x = Tensor::parameter(vec![1., 0., 0., 1., 1., 0.], [2, 3, 1])?;
    let y = module.forward(&x)?;
    y.sum()?.backward()?;
    let record = &m.records()[0];
    let stats = record.statistics.as_ref().unwrap();
    assert_eq!(stats.per_frame, [2., 1., 0.]);
    assert_eq!(stats.active_fraction, 0.5);
    assert_eq!(record.grad_output.as_ref().unwrap().data(), [1.; 6]);
    assert_eq!(
        record.grad_input.as_ref().unwrap().data(),
        x.grad().unwrap()
    );
    m.record_spikes("manual", &y, Some(&Tensor::zeros(&[2, 1])?))?;
    assert_eq!(
        m.named("manual")[0].statistics.as_ref().unwrap().per_frame,
        [2., 1., 0.]
    );
    assert!(
        m.record_spikes("bad", &y, Some(&Tensor::zeros(&[3, 1])?))
            .is_err()
    );
    assert!(xiyiml::snn::monitor::SpikeStats::from_axis(&y, None, 3).is_err());
    Ok(())
}
#[test]
fn grad_taps_are_transactional_and_differentiable() -> Result<()> {
    let monitor = Monitor::new(2)?;
    let x = Tensor::parameter(vec![-2., 3.], [2])?;
    let y = monitor.capture("square", &x, |v| Ok((v.square()?, Some(v.clone()))))?;
    let loss = y.sum()?;
    let args = std::slice::from_ref(&x);
    let g = loss.gradients(args, None, true)?;
    assert_eq!(
        g[0].sum()?.gradients(args, None, false)?[0].data(),
        vec![2., 2.]
    );
    assert_eq!(loss.gradients(args, None, false)?[0].data(), vec![-4., 6.]);
    assert!(monitor.records()[0].grad_output.is_none());
    let bad = Tensor::operation(vec![0.], vec![], vec![x.clone()], |_| Ok(vec![vec![1.]]))?;
    assert!(bad.add(&loss)?.backward().is_err());
    assert!(monitor.records()[0].grad_output.is_none());
    loss.backward()?;
    let record = &monitor.named("square")[0];
    assert_eq!(record.grad_output.as_ref().unwrap().data(), [1., 1.]);
    assert_eq!(record.grad_input.as_ref().unwrap().data(), [-4., 6.]);
    assert!(!record.output.as_ref().unwrap().requires_grad());
    assert_eq!(x.grad().unwrap(), [-4., 6.]);
    x.assign(&[3., 2.])?;
    assert_eq!(record.input.as_ref().unwrap().data(), [-2., 3.]);
    assert_eq!(record.voltage.as_ref().unwrap().data(), [-2., 3.]);
    Ok(())
}
#[test]
fn evicted_or_disabled_records_cannot_be_repopulated() -> Result<()> {
    let monitor = Monitor::new(1)?;
    let layer = monitor.wrap("relu", nn::Relu);
    let x = Tensor::parameter(vec![-1., 2.], [2])?;
    let out = layer.forward(&x)?;
    let y = layer.forward(&x)?;
    out.sum()?.backward()?;
    assert_eq!(monitor.len(), 1);
    assert!(monitor.records()[0].grad_output.is_none());
    monitor.disable();
    y.sum()?.backward()?;
    assert!(monitor.records()[0].grad_output.is_none());
    monitor.clear();
    assert_eq!(layer.forward(&x)?.data(), [0., 2.]);
    assert!(monitor.is_empty());
    monitor.enable();
    assert_eq!(
        func::functional_call(&layer, &layer.state_dict(), &x, true)?.data(),
        [0., 2.]
    );
    assert!(monitor.is_empty());
    let result = monitor.capture("bad", &x, |v| Ok((v.reshape(&[5])?, None)));
    assert!(result.is_err() && monitor.is_empty());
    no_grad(|| layer.forward(&x))?;
    assert_eq!(monitor.len(), 1);
    Ok(())
}
#[test]
fn bounded_spike_statistics_handle_multiple_events_per_frame() -> Result<()> {
    assert!(Monitor::new(0).is_err());
    let m = Monitor::with_capture(2, Capture::STATISTICS_ONLY)?;
    let pif = Neuron::pif(Default::default())?;
    let (s, [v, _]) = pif.multi_step_trace(&Tensor::new(vec![1., 0., 0., 1.], [2, 2])?, None)?;
    m.record_spikes("pif", &s, Some(&v))?;
    m.record_spikes(
        "burst",
        &Tensor::new(vec![1., 0., 2., 1.], [2, 2])?,
        Some(&Tensor::new(vec![-1., 0.], [2])?),
    )?;
    let record = &m.records()[1];
    assert!(record.output.is_none() && record.voltage.is_none());
    let stats = record.statistics.as_ref().unwrap();
    assert_eq!(stats.per_frame, [1., 3.]);
    assert_eq!(stats.mean_rate, 1.);
    assert_eq!(stats.active_fraction, 0.75);
    assert_eq!(stats.mean_voltage, Some(-0.5));
    assert!(
        m.record_spikes("bad", &Tensor::new(vec![0.1], [1])?, None)
            .is_err()
    );
    assert!(
        m.record_spikes("bad", &s, Some(&Tensor::ones(&[3])?))
            .is_err()
    );
    assert_eq!(m.named("pif").len(), 1);
    Ok(())
}

#[test]
fn captured_gradients_follow_activation_precision_without_changing_backward() -> Result<()> {
    use xiyiml::DType;
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(vec![0.5, -0.75, 1.25], vec![3], dtype)?;
        x.set_requires_grad(true)?;
        let baseline = x.detach().copy();
        baseline.set_requires_grad(true)?;
        let m = Monitor::new(1)?;
        let y = m.capture("low_precision", &x, |t| Ok((t.square()?, None)))?;
        y.scale(0.5)?.sum()?.backward()?;
        baseline.square()?.scale(0.5)?.sum()?.backward()?;
        assert_eq!(x.grad(), baseline.grad());
        let rec = &m.records()[0];
        let dx = rec.grad_input.as_ref().unwrap();
        let dy = rec.grad_output.as_ref().unwrap();
        assert_eq!((dx.dtype(), dy.dtype()), (dtype, dtype));
        assert_eq!(dx.data(), x.grad().unwrap());
        assert_eq!(dy.data(), [0.5; 3]);
        assert!(!dx.requires_grad() && !dy.requires_grad());
    }
    Ok(())
}
