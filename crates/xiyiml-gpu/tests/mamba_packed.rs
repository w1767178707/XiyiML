use xiyiml::{
    DType, Result, Tensor,
    nn::{Mamba3, Mamba3Config, Mamba3State, Module, PackedSequence},
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuMamba3, GpuMamba3State, GpuTensor, TransferStats};

fn data(shape: &[usize], seed: usize) -> Result<Tensor> {
    let t = Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 31 + seed) % 53) as f32 / 80. - 0.35)
            .collect(),
        shape.to_vec(),
    )?;
    t.set_requires_grad(true)?;
    Ok(t)
}

fn close(g: &GpuTensor, x: &Tensor, grad: bool) -> Result<()> {
    assert_eq!(g.shape(), x.shape());
    let values = if grad {
        x.grad().expect("gradient")
    } else {
        x.data()
    };
    for (a, b) in g.to_cpu()?.data().into_iter().zip(values) {
        assert!((a - b).abs() < 1e-4 * (1. + b.abs()), "{a} vs {b}");
    }
    Ok(())
}
fn leaves(s: &Mamba3State) -> [&Tensor; 4] {
    [&s.angle, &s.ssm, &s.key, &s.value]
}
fn compare(s: &GpuMamba3State, x: &Mamba3State, grad: bool) -> Result<()> {
    for (a, b) in [&s.angle, &s.ssm, &s.key, &s.value]
        .into_iter()
        .zip(leaves(x))
    {
        close(a, b, grad)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn variable_length_training_keeps_original_streams() -> Result<()> {
    let gpu = Gpu::new()?;
    for (rank, major) in [
        (None, false),
        (Some(2), true),
        (None, true),
        (Some(2), false),
    ] {
        let mut cfg = Mamba3Config::new(8);
        cfg.headdim = 4;
        cfg.d_state = 6;
        cfg.ngroups = 2;
        cfg.mimo_rank = rank;
        cfg.outproj_norm = rank.is_some();
        let m = Mamba3::new(cfg, &mut Rng::new(29))?;
        m.to_dtype(DType::F32)?;
        let op = GpuMamba3::from_cpu(&gpu, &m)?;
        let x = data(&[9, 8], 3)?;
        let dy = data(&[9, 8], 17)?;
        let offsets = [0, 2, 6, 8, 9];
        let packed = PackedSequence::new(
            x.clone(),
            vec![4, 3, 1, 1],
            Some(vec![1, 0, 2, 3]),
            Some(vec![1, 0, 2, 3]),
        )?;
        let states = |k: usize| {
            (0..4)
                .map(|i| {
                    let j = k + i * 7;
                    Ok(Mamba3State {
                        angle: data(&[1, 4, 1], j)?,
                        ssm: data(&[1, 4, 4, 6], j + 1)?,
                        key: data(&[1, 4, rank.unwrap_or(1), 6], j + 2)?,
                        value: data(&[1, 4, 4], j + 3)?,
                    })
                })
                .collect::<Result<Vec<_>>>()
        };
        let initial = states(13)?;
        let terminal = states(4)?;
        let (y, last) = if major {
            let (out, last) = m.forward_packed_sequence_with_state(&packed, Some(&initial))?;
            (out.data, last)
        } else {
            m.forward_packed_with_state(&x, &offsets, Some(&initial))?
        };
        let mut loss = y.mul(&dy)?.sum()?;
        for (s, g) in last.iter().zip(&terminal) {
            for (a, b) in leaves(s).into_iter().zip(leaves(g)) {
                loss = loss.add(&a.mul(b)?.sum()?)?;
            }
        }
        loss.backward()?;
        let upload = |s: &[Mamba3State]| {
            s.iter()
                .map(|v| GpuMamba3State::from_cpu(&gpu, v))
                .collect::<Result<Vec<_>>>()
        };
        let prior = upload(&initial)?;
        let end = upload(&terminal)?;
        let batch = gpu.upload_packed(&packed)?;
        let gx = batch.data();
        let gy = gpu.upload(&dy)?;
        assert!(
            op.vjp_packed(gx, &offsets, Some(&prior[..2]), &gy, None)
                .is_err()
        );
        assert!(
            op.vjp_packed_sequence(&batch, None, &gy, Some(&end[..2]))
                .is_err()
        );
        let before = gpu.transfer_stats();
        let res = if major {
            op.vjp_packed_sequence(&batch, Some(&prior), &gy, Some(&end))?
        } else {
            op.vjp_packed(gx, &offsets, Some(&prior), &gy, Some(&end))?
        };
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(&res.output, &y, false)?;
        close(&res.grad_input, &x, true)?;
        for i in 0..4 {
            compare(&res.state[i], &last[i], false)?;
            compare(&res.grad_initial[i], &initial[i], true)?;
        }
        assert_eq!(res.grad_parameters.len(), m.parameters().len());
        for (a, b) in res.grad_parameters.iter().zip(m.parameters()) {
            close(a, &b, true)?;
        }
    }
    Ok(())
}
