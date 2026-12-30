use xiyiml::{
    DType, Result, Tensor, autograd,
    nn::{self, Module},
    random::Rng,
};
use xiyiml_gpu::Gpu;

fn signal(shape: &[usize], phase: f64) -> Result<Tensor> {
    let value = Tensor::new(
        (0..shape.iter().product())
            .map(|i| (phase + 0.7 * i as f64).sin())
            .collect(),
        shape.to_vec(),
    )?;
    value.set_requires_grad(true)?;
    Ok(value)
}
#[track_caller]
fn close(value: &Tensor, reference: &Tensor) {
    assert_eq!(value.shape(), reference.shape());
    assert_eq!(value.dtype(), DType::F64);
    for (a, b) in value.data().iter().zip(reference.data()) {
        assert!((a - b).abs() < 1e-11 * (1. + b.abs()), "{a} vs {b}");
    }
}

fn compare<M: Module + 'static>(
    gpu: &Gpu,
    model: &M,
    ports: &[&Tensor],
    outputs: &[Tensor],
) -> Result<()> {
    let bound = gpu.bind_recurrent_f64(model, &ports[0].shape())?;
    let actual = bound.forward_multi(ports)?;
    assert_eq!(actual.len(), outputs.len());
    for (a, b) in actual.iter().zip(outputs) {
        close(a, b);
    }
    let seeds = outputs
        .iter()
        .enumerate()
        .map(|(i, y)| signal(&y.shape(), 0.13 + i as f64))
        .collect::<Result<Vec<_>>>()?;
    let seeds = seeds.iter().collect::<Vec<_>>();
    let g = bound.vjp(ports, &seeds)?;
    let mut inputs = ports.iter().copied().cloned().collect::<Vec<_>>();
    inputs.extend(model.parameters());
    let expected = autograd::gradients(
        outputs,
        &inputs,
        &seeds.iter().copied().map(Some).collect::<Vec<_>>(),
        false,
    )?;
    assert_eq!(g.inputs.len(), ports.len());
    for (i, val) in g.inputs.iter().enumerate() {
        close(val.as_ref().unwrap(), &expected[i]);
    }
    for (w, grad) in model.parameters().iter().zip(&expected[ports.len()..]) {
        close(g.parameters[&w.id()].as_ref().unwrap(), grad);
    }
    assert!(bound.forward_multi(&ports[..1]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn nonzero_sequence_states_and_all_output_seeds() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(42);
    let mut cfg = nn::RecurrentConfig::new(2, 4);
    cfg.num_layers = 2;
    cfg.bidirectional = true;
    let rnn = nn::Rnn::new(cfg.clone(), &mut rng)?;
    rnn.to_dtype(DType::F64)?;
    let x = signal(&[2, 3, 2], 1.)?;
    let h = signal(&[4, 2, 4], 2.)?;
    let (y, hn) = rnn.forward_with_state(&x, Some(&h))?;
    compare(&gpu, &rnn, &[&x, &h], &[y, hn])?;
    let bound = gpu.bind_recurrent_f64(&rnn, &x.shape())?;
    let wrong = signal(&[2, 4, 4], 2.)?;
    assert!(bound.forward_multi(&[&x, &wrong]).is_err());
    let gru = nn::Gru::with_bias(cfg.clone(), false, &mut rng)?;
    gru.to_dtype(DType::F64)?;
    let x = signal(&[3, 2], 1.4)?;
    let h = signal(&[4, 4], 2.7)?;
    let (y, hn) = gru.forward_with_state(&x, Some(&h))?;
    compare(&gpu, &gru, &[&x, &h], &[y, hn])?;
    cfg.batch_first = false;
    cfg.proj_size = 3;
    let lstm = nn::Lstm::new(cfg, &mut rng)?;
    lstm.to_dtype(DType::F64)?;
    let x = signal(&[3, 2, 2], 0.3)?;
    let h = signal(&[4, 2, 3], 1.6)?;
    let c = signal(&[4, 2, 4], 2.5)?;
    let (y, (hn, cn)) = lstm.forward_with_state(&x, Some((&h, &c)))?;
    compare(&gpu, &lstm, &[&x, &h, &c], &[y, hn, cn])?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn nonzero_cell_states() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(103);
    let x = signal(&[2, 2], 0.2)?;
    let h = signal(&[2, 3], 0.4)?;
    let c = signal(&[2, 4], 1.1)?;
    let m = nn::RnnCell::new(2, 3, &mut rng)?;
    m.to_dtype(DType::F64)?;
    compare(&gpu, &m, &[&x, &h], &[m.step(&x, &h)?])?;
    let m = nn::LstmCell::with_projection(2, 4, 3, &mut rng)?;
    m.to_dtype(DType::F64)?;
    let (hn, cn) = m.step(&x, &h, &c)?;
    compare(&gpu, &m, &[&x, &h, &c], &[hn, cn])?;
    let x = signal(&[2], 0.2)?;
    let h = signal(&[3], 0.4)?;
    let m = nn::GruCell::new(2, 3, &mut rng)?;
    m.to_dtype(DType::F64)?;
    compare(&gpu, &m, &[&x, &h], &[m.step(&x, &h)?])?;
    Ok(())
}
