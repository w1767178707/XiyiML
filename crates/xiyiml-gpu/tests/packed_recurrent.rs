use xiyiml::{
    DType, Result, Tensor,
    nn::{Gru, Lstm, Module, PackedSequence, RecurrentConfig, pack_padded_sequence},
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuRecurrent, GpuTensor, RecurrentState, RecurrentVjp, TransferStats};

fn tensor(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 7 + seed * 13) % 41) as f32 / 37. - 0.46)
            .collect(),
        shape.to_vec(),
    )
}

fn packed() -> Result<PackedSequence> {
    let x = pack_padded_sequence(&tensor(&[3, 5, 4], 2)?, &[2, 5, 3], true, false)?;
    x.data.set_requires_grad(true)?;
    Ok(x)
}

fn close(actual: &GpuTensor, reference: &Tensor, grad: bool) -> Result<()> {
    assert_eq!(actual.shape(), reference.shape());
    let expected = if grad {
        reference.grad().unwrap()
    } else {
        reference.data()
    };
    for (i, (&a, &b)) in actual.to_cpu()?.data().iter().zip(&expected).enumerate() {
        assert!((a - b).abs() <= 3e-5 * (1. + b.abs()), "{i}: {a} vs {b}");
    }
    Ok(())
}

fn check_gradients(
    result: &RecurrentVjp,
    x: &PackedSequence,
    h0: &Tensor,
    layer: &impl Module,
) -> Result<()> {
    close(&result.grad_input, &x.data, true)?;
    close(&result.grad_initial.hidden, h0, true)?;
    let parameters = layer.parameters();
    assert_eq!(result.grad_parameters.len(), parameters.len());
    for (grad, p) in result.grad_parameters.iter().zip(&parameters) {
        close(grad, p, true)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_bidirectional_projected_lstm_with_final_state_seeds() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cfg = RecurrentConfig::new(4, 5);
    cfg.num_layers = 2;
    cfg.bidirectional = true;
    cfg.proj_size = 3;
    cfg.dropout = 0.25;
    cfg.batch_first = true;
    let layer = Lstm::new(cfg, &mut Rng::new(8))?;
    layer.to_dtype(DType::F32)?;
    let op = GpuRecurrent::from_cpu(&gpu, &layer)?;
    let vjp_op = GpuRecurrent::from_cpu(&gpu, &layer)?;
    let x = packed()?;
    let h0 = tensor(&[4, 3, 3], 4)?;
    let c0 = tensor(&[4, 3, 5], 5)?;
    for t in [&h0, &c0] {
        t.set_requires_grad(true)?;
    }
    let (y, (h, c)) = layer.forward_packed(&x, Some((&h0, &c0)))?;
    assert_eq!(y.data.shape(), [10, 6]);
    let dy = tensor(&y.data.shape(), 16)?;
    let dh = tensor(&h.shape(), 14)?;
    let dc = tensor(&c.shape(), 15)?;
    let dot = |a: &Tensor, b: &Tensor| a.mul(b)?.sum();
    dot(&y.data, &dy)?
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
    let gx = gpu.upload_packed(&x)?;
    let gy = gpu.upload(&dy)?;
    let start = gpu.transfer_stats();
    let (out, last) = op.forward_packed(&gx, Some(&initial))?;
    let result = vjp_op.vjp_packed(&gx, Some(&initial), &gy, Some(&seed))?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            submissions: 2,
            ..Default::default()
        }
    );
    assert_eq!(out.batch_sizes(), [3, 3, 2, 1, 1]);
    assert_eq!(out.sorted_indices(), Some([1, 2, 0].as_slice()));
    assert_eq!(out.unsorted_indices(), Some([2, 0, 1].as_slice()));
    assert_eq!(out.to_cpu()?.lengths()?, [2, 5, 3]);
    close(out.data(), &y.data, false)?;
    close(&result.output, &y.data, false)?;
    for state in [&last, &result.state] {
        close(&state.hidden, &h, false)?;
        close(state.cell.as_ref().unwrap(), &c, false)?;
    }
    check_gradients(&result, &x, &h0, &layer)?;
    close(result.grad_initial.cell.as_ref().unwrap(), &c0, true)?;
    close(&initial.hidden, &h0, false)?;
    close(initial.cell.as_ref().unwrap(), &c0, false)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_gru_output_seed_only() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Gru::new(RecurrentConfig::new(4, 7), &mut Rng::new(20))?;
    layer.to_dtype(DType::F32)?;
    let op = GpuRecurrent::from_cpu(&gpu, &layer)?;
    let x = packed()?;
    let h0 = tensor(&[1, 3, 7], 17)?;
    h0.set_requires_grad(true)?;
    let (y, h) = layer.forward_packed(&x, Some(&h0))?;
    let dy = tensor(&y.data.shape(), 18)?;
    y.data.backward_with_grad(&dy.data())?;

    let initial = RecurrentState {
        hidden: gpu.upload(&h0)?,
        cell: None,
    };
    let gx = gpu.upload_packed(&x)?;
    let (out, last) = op.forward_packed(&gx, Some(&initial))?;
    let result = op.vjp_packed(&gx, Some(&initial), &gpu.upload(&dy)?, None)?;
    close(out.data(), &y.data, false)?;
    close(&result.output, &y.data, false)?;
    for state in [&last, &result.state] {
        close(&state.hidden, &h, false)?;
        assert!(state.cell.is_none());
    }
    assert!(result.grad_initial.cell.is_none());
    check_gradients(&result, &x, &h0, &layer)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_rejects_invalid_schedule_rows_features_states_and_seeds() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Gru::new(RecurrentConfig::new(4, 7), &mut Rng::new(20))?;
    layer.to_dtype(DType::F32)?;
    let op = GpuRecurrent::from_cpu(&gpu, &layer)?;
    let mut x = packed()?;
    let gx = gpu.upload_packed(&x)?;
    x.batch_sizes.swap(1, 2);
    assert!(gpu.upload_packed(&x).is_err());
    x.batch_sizes.swap(1, 2);
    x.unsorted_indices = Some(vec![0, 1, 2]);
    assert!(gpu.upload_packed(&x).is_err());

    assert!(gx.with_data(gpu.upload(&tensor(&[9, 4], 5)?)?).is_err());
    let wrong_width = gx.with_data(gpu.upload(&tensor(&[10, 5], 6)?)?)?;
    assert!(op.forward_packed(&wrong_width, None).is_err());
    let wrong_batch = RecurrentState {
        hidden: gpu.upload(&tensor(&[1, 2, 7], 7)?)?,
        cell: None,
    };
    assert!(op.forward_packed(&gx, Some(&wrong_batch)).is_err());
    assert!(op.vjp_packed(&gx, None, gx.data(), None).is_err());
    let dy = gpu.upload(&tensor(&[10, 7], 8)?)?;
    assert!(op.vjp_packed(&gx, None, &dy, Some(&wrong_batch)).is_err());
    let (out, _) = op.forward_packed(&gx, None)?;
    assert_eq!(out.data().shape(), [10, 7]);
    Ok(())
}
