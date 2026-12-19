use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Module},
    random::Rng,
    snn::{
        layer::{SpikingCrossAttention, SpikingCrossAttentionConfig},
        models::{Cell, CellKind},
    },
};

fn values(shape: &[usize], offset: usize) -> Result<Tensor> {
    let x = Tensor::new(
        (0..shape.iter().product())
            .map(|i| ((i * 43 + offset) % 89) as f64 / 21. - 2.)
            .collect(),
        shape,
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in a.data().into_iter().zip(b.data()) {
        assert!((x - y).abs() < 1e-10 * (1. + y.abs()), "{x} != {y}");
    }
}

// Independent contraction order with an explicit token-by-token score matrix.
fn reference(
    layer: &SpikingCrossAttention,
    config: SpikingCrossAttentionConfig,
    q: &Tensor,
    memory: &Tensor,
) -> Result<Tensor> {
    let project = |x: Tensor| {
        let mut shape = x.shape();
        shape[3] /= config.heads;
        shape.insert(3, config.heads);
        config
            .cell
            .layer()?
            .forward(&x)?
            .reshape(&shape)?
            .transpose(2, 3)
    };
    let query = project(layer.q_proj.forward(q)?)?;
    let key = project(layer.k_proj.forward(memory)?)?;
    let value = project(layer.v_proj.forward(memory)?)?;
    let scores = query.matmul(&key.transpose(3, 4)?)?;
    let merged = scores
        .matmul(&value)?
        .transpose(2, 3)?
        .reshape(&q.shape())?;
    let spikes = config
        .attention_cell
        .layer()?
        .forward(&merged.scale(config.scale)?)?;
    layer.out_proj.forward(&spikes)
}

#[test]
fn unequal_lengths_match_dense_scores_and_all_input_and_parameter_gradients() -> Result<()> {
    let mut config = SpikingCrossAttentionConfig::new(6, 2);
    config.memory_dim = 4;
    config.cell.config.threshold = 0.19;
    config.cell.config.detach_reset = false;
    config.attention_cell.kind = CellKind::If;
    config.scale = 0.25;
    let layer = SpikingCrossAttention::with_config(config, &mut Rng::new(861))?;
    let graph = layer.graph()?;
    assert_eq!(
        layer.state_dict().keys().collect::<Vec<_>>(),
        graph.state_dict().keys().collect::<Vec<_>>()
    );
    for (lq, lkv, b, t) in [(3, 7, 2, 3), (6, 2, 2, 3), (4, 5, 1, 1)] {
        let q = values(&[2, 3, lq, 6], 3)?;
        let memory = values(&[b, t, lkv, 4], 19)?;
        let expected = reference(&layer, config, &q, &memory)?;
        let out = graph.forward_multi(&[&q, &memory])?;
        close(&out[0], &expected);
        close(&layer.forward_multi(&[&q, &memory])?[0], &expected);
        close(&layer.forward_cross(&q, &memory)?, &expected);
        let seed = values(&q.shape(), 67)?;
        let mut inputs = vec![q, memory];
        inputs.extend(layer.parameters());
        let grads = out[0].gradients(&inputs, Some(&seed), false)?;
        let reference_grads = expected.gradients(&inputs, Some(&seed), false)?;
        assert_eq!(grads.len(), 10);
        for (grad, expected) in grads.iter().zip(reference_grads) {
            close(grad, &expected);
            assert!(grad.data().iter().any(|&value| value != 0.));
        }
    }
    Ok(())
}

#[test]
fn plif_parameters_are_independent_and_shared_by_repeated_graph_calls() -> Result<()> {
    let cell = Cell {
        kind: CellKind::Plif {
            init_tau: 2.,
            decay_input: true,
        },
        ..Default::default()
    };
    let mut config = SpikingCrossAttentionConfig::new(6, 3);
    config.cell = cell;
    config.attention_cell = cell;
    config.bias = false;
    let layer = SpikingCrossAttention::with_config(config, &mut Rng::new(64))?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let a = layer.append(g, x[0], x[1], "a_")?;
        let b = layer.append(g, x[0], x[1], "b_")?;
        Ok(vec![g.add(a, b)?])
    })?;
    assert_eq!(layer.trainable_parameters()?.len(), 8);
    assert_eq!(graph.trainable_parameters()?.len(), 8);
    let x = values(&[2, 4, 5, 6], 39)?;
    close(&layer.forward(&x)?, &layer.forward_cross(&x, &x)?);
    let result = graph.forward_multi(&[&x, &x])?;
    close(&result[0], &layer.forward(&x)?.scale(2.)?);
    Ok(())
}

#[test]
fn invalid_dimensions_and_incompatible_streams_are_rejected() -> Result<()> {
    let mut rng = Rng::new(72);
    for (d, h) in [(0, 1), (4, 0), (7, 2)] {
        assert!(SpikingCrossAttention::new(d, h, &mut rng).is_err());
    }
    let mut config = SpikingCrossAttentionConfig::new(4, 2);
    config.scale = f64::NAN;
    assert!(SpikingCrossAttention::with_config(config, &mut rng).is_err());
    let layer = SpikingCrossAttention::new(4, 2, &mut rng)?;
    let q = values(&[2, 3, 5, 4], 1)?;
    for dims in [vec![2, 3, 4], vec![2, 3, 5, 7], vec![2, 4, 5, 4]] {
        let bad = Tensor::full(&dims, 1., DType::F64)?;
        assert!(layer.forward_cross(&q, &bad).is_err());
    }
    Ok(())
}
