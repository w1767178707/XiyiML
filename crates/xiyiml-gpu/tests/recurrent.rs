use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{
        self, ForwardGraph, Gru, Linear, Lstm, Module, RecurrentConfig, Rnn, RnnNonlinearity,
        RnnOptions, Sequential,
    },
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, GpuRecurrent, RecurrentState, TransferStats};

fn tensor(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 7 + seed * 13) % 41) as f32 / 37. - 0.46)
            .collect(),
        shape.to_vec(),
    )
}

fn close(y: &Tensor, target: &[f64]) {
    assert_eq!(y.numel(), target.len());
    for (i, (&a, &b)) in y.data().iter().zip(target).enumerate() {
        assert!((a - b).abs() <= 3e-5 * (1. + b.abs()), "{i}: {a} vs {b}");
    }
}

fn compare<M: Module + 'static>(gpu: &Gpu, layer: M, shape: &[usize]) -> Result<()> {
    layer.to_dtype(DType::F32)?;
    let x = tensor(shape, 5)?;
    x.set_requires_grad(true)?;
    let op = GpuRecurrent::from_cpu(gpu, &layer)?;
    let y = layer.forward(&x)?;
    let seed = tensor(&y.shape(), 13)?;
    y.backward_with_grad(&seed.data())?;
    let next = layer.forward(&x)?;
    let (gx, dy) = (gpu.upload(&x)?, gpu.upload(&seed)?);
    let start = gpu.transfer_stats();
    let grad = op.vjp(&gx, &dy)?;
    let out = op.forward(&gx)?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            submissions: 2,
            ..Default::default()
        }
    );
    assert_eq!(out.shape(), y.shape());
    close(&out.to_cpu()?, &next.data());
    let expected = layer.rng_states();
    op.sync_rng(&layer)?;
    assert_eq!(layer.rng_states(), expected);
    close(&grad.output.to_cpu()?, &y.data());
    close(&grad.grad_input.to_cpu()?, &x.grad().unwrap());
    assert_eq!(grad.grad_parameters.len(), layer.parameters().len());
    for (a, b) in grad.grad_parameters.iter().zip(layer.parameters()) {
        assert_eq!(a.shape(), b.shape());
        close(&a.to_cpu()?, &b.grad().unwrap());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn stacked_interlayer_dropout_replays_each_mask_for_bptt() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(72);
    let mut cfg = RecurrentConfig::new(4, 5);
    cfg.num_layers = 3;
    cfg.dropout = 0.35;
    cfg.bidirectional = true;
    compare(&gpu, Rnn::new(cfg.clone(), &mut rng)?, &[3, 5, 4])?;
    cfg.batch_first = false;
    compare(&gpu, Gru::new(cfg.clone(), &mut rng)?, &[5, 3, 4])?;
    cfg.proj_size = 3;
    compare(&gpu, Lstm::new(cfg.clone(), &mut rng)?, &[5, 3, 4])?;
    cfg.dropout = 1.;
    compare(&gpu, Lstm::new(cfg, &mut rng)?, &[5, 4])
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn recurrent_forward_and_parameter_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(76);
    let cfg = RecurrentConfig {
        input_size: 4,
        hidden_size: 7,
        num_layers: 2,
        bidirectional: true,
        dropout: 0.,
        batch_first: false,
        proj_size: 0,
    };
    compare(&gpu, Rnn::new(cfg.clone(), &mut rng)?, &[5, 3, 4])?;
    let opts = RnnOptions {
        nonlinearity: RnnNonlinearity::Relu,
        bias: false,
    };
    compare(
        &gpu,
        Rnn::with_options(cfg.clone(), opts, &mut rng)?,
        &[5, 4],
    )?;
    compare(&gpu, Gru::new(cfg.clone(), &mut rng)?, &[5, 3, 4])?;
    compare(&gpu, Gru::with_bias(cfg.clone(), false, &mut rng)?, &[5, 4])?;
    compare(&gpu, Lstm::new(cfg.clone(), &mut rng)?, &[5, 3, 4])?;
    compare(
        &gpu,
        Lstm::with_bias(
            RecurrentConfig {
                batch_first: true,
                proj_size: 3,
                ..cfg
            },
            false,
            &mut rng,
        )?,
        &[3, 5, 4],
    )?;
    compare(
        &gpu,
        nn::RnnCell::with_options(4, 5, opts, &mut rng)?,
        &[2, 3, 4],
    )?;
    compare(&gpu, nn::GruCell::new(4, 5, &mut rng)?, &[4])?;
    compare(
        &gpu,
        nn::LstmCell::with_projection(4, 7, 3, &mut rng)?,
        &[3, 4],
    )?;
    compare(&gpu, nn::RnnCell::new(4, 131, &mut rng)?, &[2, 3, 4])?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn final_state_seeds_and_projected_memory() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cfg = RecurrentConfig::new(4, 5);
    cfg.num_layers = 2;
    cfg.bidirectional = true;
    cfg.proj_size = 3;
    let layer = Lstm::new(cfg, &mut Rng::new(8))?;
    layer.to_dtype(DType::F32)?;
    let op = GpuRecurrent::from_cpu(&gpu, &layer)?;
    let x = tensor(&[3, 5, 4], 2)?;
    let h0 = tensor(&[4, 3, 3], 4)?;
    let c0 = tensor(&[4, 3, 5], 5)?;
    for t in [&x, &h0, &c0] {
        t.set_requires_grad(true)?;
    }
    let (out, (h, c)) = layer.forward_with_state(&x, Some((&h0, &c0)))?;
    let dh = tensor(&h.shape(), 14)?;
    let dc = tensor(&c.shape(), 15)?;
    let dy = tensor(&out.shape(), 16)?;
    let dot = |a: &Tensor, b: &Tensor| a.mul(b)?.sum();
    dot(&out, &dy)?
        .add(&dot(&h, &dh)?)?
        .add(&dot(&c, &dc)?)?
        .backward()?;
    let initial = RecurrentState {
        hidden: gpu.upload(&h0)?,
        cell: Some(gpu.upload(&c0)?),
    };
    let seed = RecurrentState {
        hidden: gpu.upload(&dh)?,
        cell: Some(gpu.upload(&dc)?),
    };
    let gx = gpu.upload(&x)?;
    let (raw, last) = op.forward_with_state(&gx, Some(&initial))?;
    let result = op.vjp_with_state(&gx, Some(&initial), &gpu.upload(&dy)?, Some(&seed))?;
    close(&raw.to_cpu()?, &out.data());
    close(&result.output.to_cpu()?, &out.data());
    for state in [last, result.state] {
        close(&state.hidden.to_cpu()?, &h.data());
        close(&state.cell.unwrap().to_cpu()?, &c.data());
    }
    close(&result.grad_input.to_cpu()?, &x.grad().unwrap());
    close(&result.grad_initial.hidden.to_cpu()?, &h0.grad().unwrap());
    close(
        &result.grad_initial.cell.unwrap().to_cpu()?,
        &c0.grad().unwrap(),
    );
    for (grad, p) in result.grad_parameters.iter().zip(layer.parameters()) {
        close(&grad.to_cpu()?, &p.grad().unwrap());
    }
    close(&initial.hidden.to_cpu()?, &h0.data());
    close(&initial.cell.unwrap().to_cpu()?, &c0.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn named_recurrent_graph_and_cached_updates() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(44);
    let mut cfg = RecurrentConfig::new(4, 2);
    cfg.bidirectional = true;
    let gru = Gru::new(cfg, &mut rng)?;
    let head = Linear::new(4, 3, true, &mut rng)?;
    let mut graph = ForwardGraph::new();
    let h = graph.apply_named(graph.input(), "gru", &gru)?;
    let h = graph.apply(h, &gru)?;
    let y = graph.mean_dim(h, 1, false)?;
    graph.apply_named(y, "head", &head)?;
    graph.to_dtype(DType::F32)?;
    let mut fast = gpu.accelerate_graph(&graph)?;
    assert!(fast.supports_training());
    let mut opt = Sgd::new(graph.parameters(), 0.01)?;
    for i in 1..=4 {
        let x = tensor(&[3, 6, 4], i)?;
        let labels = [1, 0, 2];
        opt.zero_grad();
        let y = graph.forward(&x)?;
        let loss = loss::cross_entropy(&y, &labels)?;
        loss.backward()?;
        opt.step()?;
        close(&fast.predict(&x)?, &y.data());
        let got = fast.train_batch(&x, &labels, 0.01)?;
        assert!((got - loss.item()?).abs() < 3e-5);
    }
    let expected = graph
        .parameters()
        .iter()
        .map(Tensor::copy)
        .collect::<Vec<_>>();
    fast.sync_to_cpu()?;
    for (a, b) in graph.parameters().iter().zip(&expected) {
        close(a, &b.data());
    }
    let seq = Sequential::new()
        .add(Lstm::new(RecurrentConfig::new(4, 5), &mut rng)?)
        .add(nn::Flatten::new(1))
        .add(Linear::new(30, 3, true, &mut rng)?);
    seq.to_dtype(DType::F32)?;
    let x = tensor(&[3, 6, 4], 5)?;
    let mut model = seq.accelerate(&gpu)?;
    close(&model.predict(&x)?, &seq.forward(&x)?.data());
    model.train_batch(&x, &[1, 0, 2], 0.02)?;
    model.sync_to_cpu()?;
    close(&model.predict(&x)?, &seq.forward(&x)?.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn validate_recurrent_modes() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut config = RecurrentConfig::new(3, 4);
    config.dropout = 0.3;
    config.num_layers = 2;
    let mut net = Gru::new(config, &mut Rng::new(77))?;
    net.to_dtype(DType::F32)?;
    assert!(gpu.accelerate(&net)?.supports_training());
    assert!(gpu.hybrid(&net)?.cpu_layers().is_empty());
    net.eval();
    let op = GpuRecurrent::from_cpu(&gpu, &net)?;
    let x = gpu.upload(&tensor(&[2, 3, 3], 1)?)?;
    assert!(op.vjp(&x, &x).is_err());
    assert!(op.forward(&gpu.upload(&tensor(&[3, 2], 1)?)?).is_err());
    let bad = RecurrentState {
        hidden: x.clone(),
        cell: None,
    };
    assert!(op.forward_with_state(&x, Some(&bad)).is_err());
    let (y, state) = op.forward_with_state(&x, None)?;
    assert_eq!(state.hidden.shape(), [2, 2, 4]);
    close(&y.to_cpu()?, &net.forward(&x.to_cpu()?)?.data());
    Ok(())
}
