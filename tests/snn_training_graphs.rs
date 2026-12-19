use xiyiml::{
    Result, Tensor,
    nn::{self, Module},
    random::Rng,
    snn::{
        NeuronConfig, Reset,
        layer::{Dropout, FrameBatchNorm2d},
        models::{SnasCellConfig, SpikeDhsConfig},
        online::{OnlineLif, OtttSequential},
    },
};

fn frame(dims: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::new(
        (0..dims.iter().product())
            .map(|i| ((i * 13 + offset) % 43) as f64 / 17. - 1.)
            .collect(),
        dims,
    )
}

fn close(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    for (a, b) in x.data().into_iter().zip(y.data()) {
        assert!((a - b).abs() < 1e-9 * (1. + a.abs()), "{a} != {b}");
    }
}

#[test]
fn feedback_graph_keeps_voltage_and_delayed_edges_connected() -> Result<()> {
    let mut config = SnasCellConfig::new(
        [[0, 2, 1, 0], [3, 0, 4, 2], [1, 0, 0, 1], [0, 1, 2, 0]],
        true,
    );
    config.threshold = 0.31;
    config.tau = 2.3;
    let eager = config.build(2, &mut Rng::new(77))?;
    let cell = config.build_unrolled(2, 3, &mut Rng::new(77))?;
    let graph = cell.get(0).unwrap().forward_graph()?.unwrap();
    let x = frame(&[2, 3, 2, 4, 5], 18)?;
    x.set_requires_grad(true)?;
    let expected = eager.forward(&x)?;
    let actual = graph.forward(&x)?;
    close(&expected, &actual);
    let gradients = |y: &Tensor, net: &nn::Sequential| {
        let mut wrt = vec![x.clone()];
        wrt.extend(net.parameters());
        let seed = frame(&x.shape(), 10)?;
        y.gradients(&wrt, Some(&seed), false)
    };
    for (a, b) in gradients(&expected, &eager)?
        .iter()
        .zip(gradients(&actual, &cell)?)
    {
        close(a, &b);
    }
    for ((key, a), (other, b)) in eager.named_buffers().iter().zip(cell.named_buffers()) {
        assert_eq!(key, &other);
        close(a, &b);
    }
    let wrong = frame(&[2, 4, 2, 4, 5], 18)?;
    assert!(graph.forward(&wrong).is_err());
    assert!(cell.forward(&wrong).is_err());
    assert!(FrameBatchNorm2d::new(nn::BatchNorm2d::new(2, 1e-5, 0.1)?, 0).is_err());
    Ok(())
}

#[test]
fn ottt_graph_reuses_trace_without_backpropagating_through_history() -> Result<()> {
    let build = || -> Result<OtttSequential> {
        let rng = &mut Rng::new(45);
        let lif = OnlineLif::ottt(
            2.5,
            true,
            NeuronConfig {
                threshold: 0.26,
                reset: Reset::Hard(0.04),
                ..Default::default()
            },
        )?;
        Ok(OtttSequential::new()
            .add(nn::Linear::new(4, 6, true, rng)?)
            .add(lif)
            .add(Dropout::new(0.17, 52)?)
            .add(nn::Linear::new(6, 3, true, rng)?))
    };
    let eager = build()?;
    let model = build()?;
    let first = model.online_graph(false)?;
    let next = model.online_graph(true)?;
    let mut state = None;
    let mut slots = Vec::<Tensor>::new();
    for t in 0..4 {
        let x = frame(&[2, 4], 10 + t)?;
        x.set_requires_grad(true)?;
        let (reference, after) = eager.single_step_with_state(&x, state.as_ref())?;
        let graph = if t == 0 { &first } else { &next };
        let args = std::iter::once(&x).chain(slots.iter()).collect::<Vec<_>>();
        let mut out = graph.forward_multi(&args)?;
        close(&reference.output, &out[0]);
        close(&after.cells[0].voltage, &out[1]);
        close(after.cells[0].trace.as_ref().unwrap(), &out[2]);
        close(&after.dropout_masks[0], &out[3]);
        let grad = |y: &Tensor, net: &OtttSequential| {
            let mut wrt = vec![x.clone()];
            wrt.extend(net.parameters());
            y.sum()?.gradients(&wrt, None, false)
        };
        for (a, b) in grad(&reference.output, &eager)?
            .iter()
            .zip(grad(&out[0], &model)?)
        {
            close(a, &b);
        }
        slots = out.split_off(1);
        assert!(slots.iter().all(|s| !s.requires_grad()));
        state = Some(after);
    }
    Ok(())
}

#[test]
fn dgs_classifier_graph_preserves_head_order_and_stage_guards() -> Result<()> {
    let mut net = SpikeDhsConfig {
        in_channels: 2,
        steps: 1,
        classes: 3,
        width: 1,
        auxiliary: [2, 3],
    }
    .build(&mut Rng::new(5))?;
    assert!(net.search_classifier().is_err());
    net.dgs_init_stage()?;
    assert!(net.fixed_classifier().is_err());
    let x = frame(&[2, 2, 32, 32], 3)?;
    let (main, aux) = net.forward_with_aux(&x)?;
    let stage = net.search_classifier()?;
    let graph = stage.graph_with_aux()?;
    let results = graph.forward_multi(&[&x])?;
    close(&main, &results[0]);
    close(aux.as_ref().unwrap(), &results[1]);
    assert_eq!(graph.parameters().len(), net.parameters().len());
    net.eval();
    assert!(net.search_classifier()?.graph_with_aux().is_err());
    Ok(())
}
