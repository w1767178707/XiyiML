use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, pack_padded_sequence},
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu, GpuRecurrent64, GpuTensor64, RecurrentState64, TransferStats};

fn signal(shape: &[usize], offset: f64) -> Result<Tensor> {
    Tensor::new(
        (0..shape.iter().product())
            .map(|i: usize| ((i as f64 + offset) * 0.37).sin() * 0.61)
            .collect(),
        shape,
    )
}

fn check(x: &GpuTensor64, y: &Tensor, grad: bool) -> Result<()> {
    let host = x.to_cpu()?;
    assert_eq!(host.dtype(), DType::F64);
    assert_eq!(host.shape(), y.shape());
    let expected = if grad { y.grad().unwrap() } else { y.data() };
    for (a, b) in host.data().into_iter().zip(expected) {
        assert!((a - b).abs() < 2e-11 * (1. + b.abs()), "{a} vs {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shader_float64"]
fn projected_bidirectional_dropout_unsorted_packed_and_all_seeds() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cfg = nn::RecurrentConfig::new(3, 5);
    cfg.proj_size = 2;
    cfg.num_layers = 2;
    cfg.bidirectional = true;
    cfg.dropout = 0.35;
    let layer = nn::Lstm::new(cfg, &mut Rng::new(13))?;
    layer.to_dtype(DType::F64)?;
    let run = GpuRecurrent64::from_cpu(&gpu, &layer)?;
    let train = GpuRecurrent64::from_cpu(&gpu, &layer)?;
    let x = pack_padded_sequence(&signal(&[3, 6, 3], 0.1)?, &[2, 6, 4], true, false)?;
    let h = signal(&[4, 3, 2], 0.21)?;
    let c = signal(&[4, 3, 5], 1.31)?;
    for v in [&x.data, &h, &c] {
        v.set_requires_grad(true)?;
    }
    let (y, (hn, cn)) = layer.forward_packed(&x, Some((&h, &c)))?;
    let dy = signal(&y.data.shape(), 1.9)?;
    let dh = signal(&h.shape(), 0.35)?;
    let dc = signal(&c.shape(), 0.65)?;
    y.data
        .mul(&dy)?
        .sum()?
        .add(&hn.mul(&dh)?.sum()?)?
        .add(&cn.mul(&dc)?.sum()?)?
        .backward()?;
    let gx = gpu.upload_packed_f64(&x)?;
    let state = |h: &Tensor, c: &Tensor| -> Result<_> {
        Ok(RecurrentState64 {
            hidden: gpu.upload_f64(h)?,
            cell: Some(gpu.upload_f64(c)?),
        })
    };
    let initial = state(&h, &c)?;
    let final_seed = state(&dh, &dc)?;
    let gy = gpu.upload_f64(&dy)?;
    let start = gpu.transfer_stats();
    let (out, last) = run.forward_packed(&gx, Some(&initial))?;
    let vjp = train.vjp_packed(&gx, Some(&initial), &gy, Some(&final_seed))?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            submissions: 2,
            ..Default::default()
        }
    );
    assert_eq!(out.batch_sizes(), [3, 3, 2, 2, 1, 1]);
    assert_eq!(out.to_cpu()?.lengths()?, [2, 6, 4]);
    let expected_rng = layer.rng_states();
    train.sync_rng(&layer)?;
    assert_eq!(layer.rng_states(), expected_rng);
    check(out.data(), &y.data, false)?;
    check(&vjp.output, &y.data, false)?;
    for s in [&last, &vjp.state] {
        check(&s.hidden, &hn, false)?;
        check(s.cell.as_ref().unwrap(), &cn, false)?;
    }
    check(&vjp.grad_initial.hidden, &h, true)?;
    check(vjp.grad_initial.cell.as_ref().unwrap(), &c, true)?;
    check(&vjp.grad_input, &x.data, true)?;
    assert_eq!(vjp.grad_parameters.len(), layer.parameters().len());
    for (a, b) in vjp.grad_parameters.iter().zip(layer.parameters()) {
        check(a, &b, true)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shader_float64"]
fn variable_dense_and_packed_gru_reuses_snapshot() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cfg = nn::RecurrentConfig::new(4, 7);
    cfg.batch_first = true;
    let layer = nn::Gru::new(cfg, &mut Rng::new(17))?;
    layer.to_dtype(DType::F64)?;
    let op = GpuRecurrent64::from_cpu(&gpu, &layer)?;
    let runner = Device::Gpu(&gpu).bind_f64(&layer)?;
    for lengths in [vec![4, 2, 6], vec![1, 2], vec![7]] {
        let batch = lengths.len();
        let steps = *lengths.iter().max().unwrap();
        let dense = signal(&[batch, steps, 4], 1.35)?;
        let y = layer.forward(&dense)?;
        let input = gpu.upload_f64(&dense)?;
        check(&op.forward(&input)?, &y, false)?;
        let host = runner.predict(&dense)?;
        for (a, b) in host.data().into_iter().zip(y.data()) {
            assert!((a - b).abs() < 2e-11);
        }
        let x = pack_padded_sequence(&dense, &lengths, true, false)?;
        x.data.set_requires_grad(true)?;
        let h = signal(&[1, batch, 7], 1.3)?;
        h.set_requires_grad(true)?;
        let (y, hn) = layer.forward_packed(&x, Some(&h))?;
        let gy = signal(&y.data.shape(), 0.3)?;
        y.data.backward_with_grad(&gy.data())?;
        let gx = gpu.upload_packed_f64(&x)?;
        let state = RecurrentState64 {
            hidden: gpu.upload_f64(&h)?,
            cell: None,
        };
        let vjp = op.vjp_packed(&gx, Some(&state), &gpu.upload_f64(&gy)?, None)?;
        check(&vjp.output, &y.data, false)?;
        check(&vjp.state.hidden, &hn, false)?;
        check(&vjp.grad_initial.hidden, &h, true)?;
        check(&vjp.grad_input, &x.data, true)?;
        assert!(op.vjp_packed(&gx, Some(&state), gx.data(), None).is_err());
        assert!(gx.with_data(input).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shader_float64"]
fn dense_graph_reuses_updated_weights_and_stream_across_shapes() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cfg = nn::RecurrentConfig::new(4, 9);
    cfg.num_layers = 2;
    cfg.batch_first = false;
    cfg.dropout = 0.2;
    let build = || -> Result<_> {
        let layer = nn::Gru::new(cfg.clone(), &mut Rng::new(111))?;
        layer.to_dtype(DType::F64)?;
        Ok(layer)
    };
    let a = build()?;
    let b = build()?;
    let mut host = Device::Cpu.bind(&a)?;
    let mut dev = Device::Gpu(&gpu).bind_f64(&b)?;
    for (t, n) in [(5, 2), (2, 4), (6, 1)] {
        let x = signal(&[t, n, 4], 1.2)?;
        let y = signal(&[t, n, 9], 0.4)?;
        let expected = host.train_mse_batch(&x, &y, 0.015625)?;
        let actual = dev.train_mse_batch(&x, &y, 0.015625)?;
        assert!((actual - expected).abs() < 2e-11);
    }
    dev.sync_to_cpu()?;
    assert_eq!(a.rng_states(), b.rng_states());
    for (pa, pb) in a.parameters().into_iter().zip(b.parameters()) {
        for (u, v) in pa.data().into_iter().zip(pb.data()) {
            assert!((u - v).abs() < 2e-11);
        }
    }
    Ok(())
}
