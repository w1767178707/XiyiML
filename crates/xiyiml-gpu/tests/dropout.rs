use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, ForwardGraph, Linear, Module, StepMode},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::layer::Dropout as TemporalDropout,
};
use xiyiml_gpu::{Gpu, Target};

fn input(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 19 + 8) % 113) as f32 / 29. - 1.)
            .collect(),
        shape.to_vec(),
    )
}
fn close(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    for (a, b) in x.data().into_iter().zip(y.data()) {
        assert!((a - b).abs() < 1e-5 * (1. + b.abs()), "{a} vs {b}");
    }
}

fn check<M: Module + 'static>(gpu: &Gpu, mut layer: M, shape: &[usize]) -> Result<()> {
    let x = input(shape)?;
    let gx = gpu.upload(&x)?;
    {
        let net = gpu.accelerate(&layer)?;
        let mut bound = net.bind_inference(&gx)?;
        for _ in 0..4 {
            let before = gpu.transfer_stats();
            bound.replay()?;
            let counters = gpu.transfer_stats().since(before);
            assert_eq!(
                (
                    counters.uploaded_bytes,
                    counters.downloaded_bytes,
                    counters.waits
                ),
                (0, 0, 0)
            );
            close(&bound.snapshot()?.to_cpu()?, &layer.forward(&x)?);
        }
        let states = layer.rng_states();
        net.sync_to_cpu()?;
        assert_eq!(layer.rng_states(), states);
    }
    layer.eval();
    let net = gpu.accelerate(&layer)?;
    close(&net.predict(&x)?, &x);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn host_and_resident_replays_share_the_random_stream_with_gradients() -> Result<()> {
    fn check_draws<M: Module + 'static>(gpu: &Gpu, layer: M) -> Result<()> {
        let net = gpu.accelerate(&layer)?;
        let x = input(&[7, 11])?;
        let view = input(&[11, 7])?.transpose(0, 1)?;
        let gx = gpu.upload(&x)?;
        let held = net.forward(&gx)?;
        let first = layer.forward(&x)?;
        for batch in [&x, &view, &input(&[3, 5])?, &view, &x] {
            let before = gpu.transfer_stats();
            close(&net.predict(batch)?, &layer.forward(batch)?);
            let cost = gpu.transfer_stats().since(before);
            assert_eq!((cost.submissions, cost.waits), (1, 1));
            close(
                &net.forward_multi(&[&gx])?[0].to_cpu()?,
                &layer.forward(&x)?,
            );
        }
        // With the input itself as seed, both piecewise linear operators
        // must reproduce their exact forward draw in the input gradient.
        let grad = net.vjp(&[&gx], &[&gx])?;
        let expected = layer.forward(&x)?;
        close(&grad.outputs[0].to_cpu()?, &expected);
        close(&grad.inputs[0].as_ref().unwrap().to_cpu()?, &expected);
        close(&held.to_cpu()?, &first);
        let states = layer.rng_states();
        net.sync_to_cpu()?;
        assert_eq!(states, layer.rng_states());
        Ok(())
    }
    let gpu = Gpu::new()?;
    check_draws(&gpu, nn::Dropout::new(0.4, 443)?)?;
    check_draws(&gpu, nn::RRelu::new(0.1, 0.3, 665)?)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn splitmix_matches_cpu_across_shapes_and_stream_replays() -> Result<()> {
    let gpu = Gpu::new()?;
    let shape = &[3, 7, 5, 11];
    for prob in [0., f64::EPSILON / 8., 0.42, 1.] {
        check(&gpu, nn::Dropout::new(prob, u64::MAX - 13)?, shape)?;
        check(&gpu, nn::ChannelDropout::new(prob, 321)?, shape)?;
        check(&gpu, nn::AlphaDropout::new(prob, 875)?, shape)?;
        check(&gpu, nn::FeatureAlphaDropout::new(prob, 1032)?, shape)?;
    }
    check(&gpu, nn::Dropout1d::new(0.42, 321)?, &[7, 11])?;
    check(&gpu, nn::Dropout2d::new(0.42, 321)?, &[3, 7, 11])?;
    check(&gpu, nn::Dropout3d::new(0.42, 321)?, &[3, 7, 5, 11])?;
    for mode in [
        StepMode::TimeMajor,
        StepMode::BatchFirst,
        StepMode::TimeLast,
    ] {
        for mut layer in [
            TemporalDropout::new(0.27, 221)?,
            TemporalDropout::channel(0.48, 223)?,
        ] {
            layer.set_step_mode(mode);
            check(&gpu, layer, shape)?;
        }
    }
    Ok(())
}

fn gradients<M: Module + 'static>(gpu: &Gpu, dropout: M) -> Result<()> {
    let mut rng = Rng::new(433);
    let h = Linear::new(4, 6, true, &mut rng)?;
    let mut graph = ForwardGraph::new();
    let x = graph.apply(graph.input(), &h)?;
    let y = graph.apply(x, &dropout)?;
    let z = graph.apply(y, &dropout)?;
    let t = graph.add(y, z)?;
    graph.mean_dim(t, 1, false)?;
    graph.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate_graph(&graph)?;
    let mut opt = Sgd::new(graph.trainable_parameters()?, 0.02)?;
    for rows in [5, 3, 5, 5] {
        let x = input(&[rows, 7, 4])?;
        let gx = gpu.upload(&x)?;
        let target = input(&[rows, 6])?;
        let gt = gpu.upload(&target)?;
        let before = gpu.transfer_stats();
        assert!(net.step(&gx, Target::Mse(&gx), 0.02).is_err());
        let actual = net.step(&gx, Target::Mse(&gt), 0.02)?;
        let cost = gpu.transfer_stats().since(before);
        assert_eq!(
            (cost.submissions, cost.downloaded_bytes, cost.waits),
            (1, 0, 0)
        );
        opt.zero_grad();
        let objective = loss::mse(&graph.forward(&x)?, &target)?;
        close(&actual.to_cpu()?, &objective);
        objective.backward()?;
        opt.step()?;
        // A previously encoded prediction must see updated parameters and
        // advance the same stream used by the next training pass.
        close(&net.predict(&x)?, &graph.forward(&x)?);
    }
    let expected = graph
        .parameters()
        .iter()
        .map(Tensor::copy)
        .collect::<Vec<_>>();
    let states = dropout.rng_states();
    net.sync_to_cpu()?;
    assert_eq!(states, dropout.rng_states());
    for (v, w) in graph.parameters().iter().zip(expected) {
        close(v, &w);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tied_dropout_shares_stream_and_replays_separate_masks_for_backward() -> Result<()> {
    let gpu = Gpu::new()?;
    gradients(&gpu, nn::Dropout::new(0.4, 31)?)?;
    gradients(&gpu, nn::ChannelDropout::new(0.2, 33)?)?;
    gradients(&gpu, nn::AlphaDropout::new(0.2, 34)?)?;
    gradients(&gpu, nn::FeatureAlphaDropout::new(0.4, 36)?)?;
    gradients(&gpu, TemporalDropout::new(0.4, 38)?)?;
    gradients(&gpu, TemporalDropout::channel(0.2, 39)?)
}
