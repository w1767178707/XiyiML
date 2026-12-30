use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module},
    random::Rng,
    snn::encoding::{PopulationEncoder, PopulationMode as M},
};
use xiyiml_gpu::{Device, Gpu};

fn make(mode: M) -> Result<(Linear, PopulationEncoder)> {
    let l = Linear::new(3, 2, true, &mut Rng::new(15))?;
    let p = PopulationEncoder::new(2, 4, 7, (-1., 1.), 0.65, mode, 4)?;
    l.to_dtype(DType::F32)?;
    p.to_dtype(DType::F32)?;
    Ok((l, p))
}
fn graph((l, p): &(Linear, PopulationEncoder)) -> Result<ForwardGraph<'_>> {
    let mut g = ForwardGraph::new();
    let h = g.apply(g.input(), l)?;
    let encoded = g.apply(h, p)?;
    g.mean_dim(encoded, 1, false)?;
    Ok(g)
}

fn close(a: &Tensor, b: &Tensor, tol: f64) {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in a.data().into_iter().zip(b.data()) {
        assert!((x - y).abs() <= tol, "{x} vs {y}")
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn population_update_matches_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(
        vec![0.4, -0.8, -0.2, 0., 0., 0., 0.7, -0.2, 0.1],
        vec![3, 3],
    )?;
    for mode in [M::Analog, M::Deterministic, M::Poisson] {
        let (left, right) = (make(mode)?, make(mode)?);
        let p = gpu.accelerate(&right.1)?;
        let h = left.0.forward(&x)?;
        close(
            &p.predict(&h)?,
            &left.1.forward(&h)?,
            if mode == M::Analog { 2e-6 } else { 0. },
        );
        p.sync_to_cpu()?;
        assert_eq!(left.1.rng_states(), right.1.rng_states());
        let (a, b) = (graph(&left)?, graph(&right)?);
        let mut cpu = Device::Cpu.bind_graph(&a)?;
        let mut dev = Device::Gpu(&gpu).bind_graph(&b)?;
        let t = [0, 4, 7];
        let ca = cpu.prepare_classes(&x, &t)?;
        let cb = dev.prepare_classes(&x, &t)?;
        let start = gpu.transfer_stats();
        let yy = dev.train_prepared(&cb, 0.0125, 3)?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (
                stats.uploaded_bytes,
                stats.downloaded_bytes,
                stats.submissions
            ),
            (0, 12, 1)
        );
        let zz = cpu.train_prepared(&ca, 0.0125, 3)?;
        for (x, y) in yy.iter().zip(zz) {
            assert!((x - y).abs() < 2e-5, "{mode:?} {x} {y}")
        }
        dev.sync_to_cpu()?;
        assert_eq!(left.1.rng_states(), right.1.rng_states());
        for (p, q) in a.parameters().iter().zip(b.parameters()) {
            close(p, &q, 2e-5);
        }
    }

    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn poisson_replay_and_checkpoint_preserve_stream() -> Result<()> {
    use xiyiml_gpu::GpuTrainingState;
    let gpu = Gpu::new()?;
    let (_, left) = make(M::Poisson)?;
    let (_, right) = make(M::Poisson)?;
    let mut dev = gpu.accelerate(&right)?;
    let x = Tensor::from_f32_values(vec![0.32, 0.41, -0.35, 0.77], vec![2, 2])?;
    let batches = [x.clone(), x.clone(), x.clone()];
    let expected: Vec<_> = batches
        .iter()
        .map(|batch| left.forward(batch))
        .collect::<Result<_>>()?;
    close(
        &dev.predict_many(&batches)?,
        &Tensor::stack(&expected, 0)?,
        0.,
    );
    let path = std::env::temp_dir().join(format!("xiyi-poisson-{}.ckpt", std::process::id()));
    dev.save_checkpoint(&path, &GpuTrainingState::default())?;
    let next = dev.predict(&x)?;
    close(&next, &left.forward(&x)?, 0.);
    let restored = dev.load_checkpoint(&path);
    let _ = std::fs::remove_file(&path);
    let _state = restored?;
    close(&next, &dev.predict(&x)?, 0.);
    dev.sync_to_cpu()?;
    assert_eq!(left.rng_states(), right.rng_states());
    Ok(())
}
