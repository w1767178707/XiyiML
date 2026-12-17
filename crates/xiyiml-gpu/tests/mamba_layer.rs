use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Mamba3, Mamba3Config, Mamba3State, Module, pack_sequence},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, GpuMamba3, GpuMamba3State, GpuTensor, Target, TransferStats};

fn data(shape: &[usize], seed: usize) -> Result<Tensor> {
    let x = Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 13 + seed) % 43) as f32 / 64. - 0.32)
            .collect(),
        shape.to_vec(),
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn close(g: &GpuTensor, x: &Tensor, gradient: bool) -> Result<()> {
    assert_eq!(g.shape(), x.shape());
    let values = if gradient {
        x.grad().unwrap()
    } else {
        x.data()
    };
    for (i, (a, b)) in g.to_cpu()?.data().iter().zip(values).enumerate() {
        assert!(
            (a - b).abs() < 1e-4 * (1. + b.abs()),
            "element {i}: {a} vs {b}"
        );
    }
    Ok(())
}
fn model(mimo: Option<usize>, norm: bool) -> Result<Mamba3> {
    let mut cfg = Mamba3Config::new(8);
    cfg.d_state = 6;
    cfg.headdim = 4;
    cfg.ngroups = 2;
    cfg.mimo_rank = mimo;
    cfg.outproj_norm = norm;
    if norm {
        cfg.rope_fraction = 1.;
        cfg.a_floor = 1.1;
    }
    let m = Mamba3::new(cfg, &mut Rng::new(81))?;
    m.to_dtype(DType::F32)?;
    Ok(m)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn sequence_state_and_full_vjp() -> Result<()> {
    let gpu = Gpu::new()?;
    for (rank, norm, t) in [
        (None, false, 4),
        (Some(1), true, 6),
        (Some(2), false, 35),
        (Some(3), true, 5),
    ] {
        let m = model(rank, norm)?;
        let op = GpuMamba3::from_cpu(&gpu, &m)?;
        let x = data(&[2, t, 8], 12)?;
        let dy = data(&x.shape(), 8)?;
        let state = |seed| -> Result<Mamba3State> {
            Ok(Mamba3State {
                angle: data(&[2, 4, if norm { 3 } else { 1 }], seed)?,
                ssm: data(&[2, 4, 4, 6], seed + 1)?,
                key: data(&[2, 4, rank.unwrap_or(1), 6], seed + 2)?,
                value: data(&[2, 4, 4], seed + 3)?,
            })
        };
        let s = state(13)?;
        let g = state(4)?;
        let (y, last) = m.forward_sequence(&x, Some(&s))?;
        let mut objective = y.mul(&dy)?.sum()?;
        for (v, u) in [
            (&last.angle, &g.angle),
            (&last.ssm, &g.ssm),
            (&last.key, &g.key),
            (&last.value, &g.value),
        ] {
            objective = objective.add(&v.mul(u)?.sum()?)?;
        }
        objective.backward()?;
        let sx = GpuMamba3State::from_cpu(&gpu, &s)?;
        let st = GpuMamba3State::from_cpu(&gpu, &g)?;
        let gx = gpu.upload(&x)?;
        let gy = gpu.upload(&dy)?;
        let start = gpu.transfer_stats();
        let result = op.vjp(&gx, Some(&sx), &gy, Some(&st))?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(&result.output, &y, false)?;
        close(&result.state.ssm, &last.ssm, false)?;
        close(&result.state.angle, &last.angle, false)?;
        close(&result.state.key, &last.key, false)?;
        close(&result.state.value, &last.value, false)?;
        close(&result.grad_input, &x, true)?;
        close(&result.grad_initial.ssm, &s.ssm, true)?;
        close(&result.grad_initial.key, &s.key, true)?;
        close(&result.grad_initial.value, &s.value, true)?;
        close(&result.grad_initial.angle, &s.angle, true)?;
        assert_eq!(result.grad_parameters.len(), m.parameters().len());
        for (a, b) in result.grad_parameters.iter().zip(m.parameters()) {
            close(a, &b, true)?;
        }
        let (_, prev) = op.forward_sequence(&gx.narrow(1, 0, t - 1)?, Some(&sx))?;
        let (step, _) = op.step(&gx.narrow(1, t - 1, 1)?.reshape(&[2, 8])?, Some(&prev))?;
        close(&step, &y.select(1, (t - 1) as isize)?, false)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_mamba_and_training_replay() -> Result<()> {
    let gpu = Gpu::new()?;
    let m = model(Some(2), true)?;
    let op = GpuMamba3::from_cpu(&gpu, &m)?;
    let tokens = data(&[11, 8], 1)?;
    let offsets = [0, 2, 6, 10, 11];
    let (ref_y, ref_states) = no_grad(|| m.forward_packed(&tokens, &offsets))?;
    let (y, states) = op.forward_packed(&gpu.upload(&tokens)?, &offsets)?;
    close(&y, &ref_y, false)?;
    assert!(
        op.forward_packed(&gpu.upload(&tokens)?, &[0, 0, 11])
            .is_err()
    );
    let pack = |x: &Tensor| {
        let sequences = offsets
            .windows(2)
            .map(|w| x.narrow(0, w[0], w[1] - w[0]))
            .collect::<Result<Vec<_>>>()?;
        pack_sequence(&sequences, false)
    };
    let packed = gpu.upload_packed(&pack(&tokens)?)?;
    let (out, packed_states) = op.forward_packed_sequence(&packed)?;
    close(out.data(), &pack(&ref_y)?.data, false)?;
    for i in 0..ref_states.len() {
        close(&states[i].ssm, &ref_states[i].ssm, false)?;
        close(&packed_states[i].ssm, &ref_states[i].ssm, false)?;
    }
    let x = data(&[3, 5, 8], 7)?;
    close(
        &m.accelerate(&gpu)?.forward(&gpu.upload(&x)?)?,
        &no_grad(|| m.forward(&x))?,
        false,
    )?;
    let head = Linear::new(8, 3, false, &mut Rng::new(49))?;
    let mut graph = ForwardGraph::new();
    let v = graph.apply(graph.input(), &m)?;
    let v = graph.mean_dim(v, 1, false)?;
    graph.apply(v, &head)?;
    graph.to_dtype(DType::F32)?;
    let mut device = gpu.accelerate_graph(&graph)?;
    let labels = [1, 0, 2];
    let mut opt = Sgd::new(graph.parameters(), 0.02)?;
    let mut expected = vec![];
    for _ in 0..3 {
        opt.zero_grad();
        let l = loss::cross_entropy(&graph.forward(&x)?, &labels)?;
        expected.push(l.item()?);
        l.backward()?;
        opt.step()?;
    }
    let p = graph
        .parameters()
        .iter()
        .map(Tensor::copy)
        .collect::<Vec<_>>();
    let batch = gpu.upload(&x)?;
    let ids = gpu.class_labels(&labels)?;
    let history = device.step_many(&batch, Target::Resident(&ids), 0.02, 3)?;
    for (a, b) in history.to_cpu()?.data().iter().zip(expected) {
        assert!((a - b).abs() < 1e-4);
    }
    device.sync_to_cpu()?;
    for (a, b) in p.iter().zip(graph.parameters()) {
        close(&gpu.upload(&b)?, a, false)?;
    }
    Ok(())
}
