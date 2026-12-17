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
    for mode in [M::Analog, M::Deterministic] {
        let (left, right) = (make(mode)?, make(mode)?);
        let p = gpu.accelerate(&right.1)?;
        let h = left.0.forward(&x)?;
        close(
            &p.predict(&h)?,
            &left.1.forward(&h)?,
            if mode == M::Analog { 2e-6 } else { 0. },
        );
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
        for (p, q) in a.parameters().iter().zip(b.parameters()) {
            close(p, &q, 2e-5);
        }
    }
    assert!(gpu.accelerate(&make(M::Poisson)?.1).is_err());
    Ok(())
}
