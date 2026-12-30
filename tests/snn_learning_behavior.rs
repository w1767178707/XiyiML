use xiyiml::{
    DType, Result, Tensor, amp,
    snn::plasticity::{
        Stdp, StdpConfig, StdpLearner, StepMode,
        functional::{
            TraceRule, mstdp_linear_step, mstdpet_linear_step, stdp_conv1d_step, stdp_linear_step,
        },
    },
};

#[test]
fn mixed_traces_match_spikingjelly_gradients_and_convolution_destination() -> Result<()> {
    let x = Tensor::from_f32_slice(&[1., 0.5], &[1, 2])?;
    let y = Tensor::from_f32_slice(&[0.25], &[1, 1])?;
    let w = Tensor::from_f32_slice(&[2., -1.], &[1, 2])?;
    for t in [&x, &y, &w] {
        t.set_requires_grad(true)?;
    }
    let p = Tensor::parameter(vec![0.25, 0.125], [1, 2])?;
    let q = Tensor::parameter(vec![1.], [1, 1])?;
    let rule = TraceRule {
        tau_post: 4.,
        ..Default::default()
    };
    // SpikingJelly 2.1.0 CPU, F32 spikes and weight with F64 traces.
    let (dw, (next_p, next_q)) = stdp_linear_step(&x, &y, (&p, &q), &w, rule)?;
    assert_eq!(dw.dtype(), DType::F64);
    assert_eq!(dw.data(), [-1.4375, 0.359375]);
    assert_eq!(next_p.data(), [1.125, 0.5625]);
    assert_eq!(next_q.data(), [1.]);
    dw.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [-1.5, 0.75]);
    assert_eq!(y.grad().unwrap(), [0.1875]);
    assert_eq!(p.grad().unwrap(), [0.25, -0.125]);
    assert_eq!(q.grad().unwrap(), [-1.125]);
    assert_eq!(w.grad().unwrap(), [-0.71875, -0.359375]);

    let (conv, (a, b)) = stdp_conv1d_step(
        &x.unsqueeze(-1)?,
        &y.unsqueeze(-1)?,
        (&p.unsqueeze(-1)?, &q.unsqueeze(-1)?),
        &w.unsqueeze(-1)?,
        [1],
        rule,
    )?;
    assert_eq!(conv.dtype(), DType::F32);
    assert_eq!(conv.data(), dw.data());
    assert_eq!((a.dtype(), b.dtype()), (DType::F64, DType::F64));
    let (batched, _) = mstdp_linear_step(&x, &y, (&p, &q), &w, rule)?;
    let (single, _) = mstdpet_linear_step(
        &x.squeeze(Some(0))?,
        &y.squeeze(Some(0))?,
        (&p.squeeze(Some(0))?, &q.squeeze(Some(0))?),
        &w,
        rule,
    )?;
    assert_eq!(batched.shape(), [1, 1, 2]);
    assert_eq!(single.shape(), [1, 2]);
    for delta in [&batched, &single] {
        assert_eq!(delta.dtype(), DType::F64);
        for (v, w) in delta
            .data()
            .iter()
            .zip([-1.481785233678731, 0.37044630841968273])
        {
            assert!((v - w).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn pair_reductions_keep_elementwise_precision_under_cpu_autocast() -> Result<()> {
    let zero = Tensor::full(&[1, 1], 0., DType::F32)?;
    let one = Tensor::full(&[1, 1], 1., DType::F32)?;
    let trace = Tensor::full(&[1, 1], 2.00390625, DType::F32)?;
    let (delta, _) = amp::autocast(Default::default(), || {
        stdp_linear_step(&zero, &one, (&trace, &zero), &one, TraceRule::default())
    })?;
    assert_eq!(delta.dtype(), DType::F32);
    assert_eq!(delta.item()?, 1.001953125);
    let empty = Tensor::full(&[0, 1], 0., DType::F32)?;
    let (delta, _) =
        stdp_linear_step(&empty, &empty, (&empty, &empty), &one, TraceRule::default())?;
    assert_eq!(delta.item()?, 0.);
    Ok(())
}

#[test]
fn empty_records_produce_zero_without_advancing_traces() -> Result<()> {
    let w = Tensor::parameter(vec![1., 1.], [1, 2])?;
    for mode in [StepMode::TimeMajor, StepMode::BatchFirst] {
        let mut learner = StdpLearner::new(Stdp::linear(&w, StdpConfig::default())?, mode)?;
        let empty = |n| {
            Tensor::zeros(&if mode == StepMode::TimeMajor {
                [0, 1, n]
            } else {
                [1, 0, n]
            })
        };
        learner.observe(&empty(2)?, &empty(1)?)?;
        assert_eq!(learner.step(None, false, 1.)?.unwrap().data(), [0., 0.]);
        assert!(learner.state().is_none());
        assert!(learner.step(None, false, 1.)?.is_none());
        let x = Tensor::ones(&[1, 1, 2])?;
        let y = Tensor::zeros(&[1, 1, 1])?;
        learner.observe(&x, &y)?;
        learner.observe(&empty(2)?, &empty(1)?)?;
        learner.observe(&x, &y)?;
        learner.step(None, true, 1.)?;
        assert_eq!(learner.state().unwrap().trace_pre.data(), [1.5, 1.5]);
        assert_eq!(learner.pending(), (0, 0));
        learner.observe(&empty(3)?, &empty(1)?)?;
        assert!(learner.step(None, true, 1.).is_err());
        assert_eq!(learner.pending(), (1, 1));
        assert_eq!(learner.state().unwrap().trace_pre.data(), [1.5, 1.5]);
    }
    Ok(())
}
