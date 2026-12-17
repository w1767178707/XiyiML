use xiyiml::{
    DType, Result, Tensor,
    nn::{FlowMethod as M, ForwardGraph, Linear, Module, ScalarFlow},
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu};

fn close(x: &[f64], y: &[f64]) {
    assert_eq!(x.len(), y.len());
    for (&a, &b) in x.iter().zip(y) {
        assert!((a - b).abs() < 2e-5 * (1. + a.abs()), "{a} vs {b}")
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn flows_and_branches() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(vec![-0.3, 0.2, 0.8, -1., 0.4, 1.], vec![2, 3])?;
    let u = Tensor::from_f32_values(vec![0.2, 0.35, 0.5], vec![3])?;
    let grad = Tensor::from_f32_values(vec![1., -0.25, 1.5, 1., 0.4, -0.5], vec![2, 3])?;
    let (a, b, g) = (gpu.upload(&x)?, gpu.upload(&u)?, gpu.upload(&grad)?);
    x.set_requires_grad(true)?;
    u.set_requires_grad(true)?;
    for method in [M::Rk4, M::Euler, M::Midpoint, M::Heun, M::Update] {
        let flow = ScalarFlow::new(method, 0.125, 6, |v, c, t| {
            let z = (c.clone() - v.clone()) / (c.exp() + 1.) + t.cos() * 0.15;
            v.if_positive(z.clone().tanh(), z.sin())
        })?
        .while_positive(|v, _, _| -v + 0.9)?;
        let y = flow.forward(&x, &u)?;
        let grads = y.gradients(&[x.clone(), u.clone()], Some(&grad), false)?;
        let start = gpu.transfer_stats();
        let out = a.flow(&b, &flow)?;
        let (dx, du) = a.flow_vjp(&b, &flow, &g)?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (
                stats.uploaded_bytes,
                stats.downloaded_bytes,
                stats.submissions
            ),
            (0, 0, 2)
        );
        close(&out.to_cpu()?.data(), &y.data());
        close(&dx.to_cpu()?.data(), &grads[0].data());
        close(&du.to_cpu()?.data(), &grads[1].data());
    }
    let mask = gpu.upload(&Tensor::from_f32_values(vec![0., 1.], vec![2, 1])?)?;
    close(
        &mask.where_positive(&a, &b)?.to_cpu()?.data(),
        &[0.2, 0.35, 0.5, -1., 0.4, 1.],
    );
    let (dx, du) = mask.where_positive_vjp(&a, &b, &g)?;
    close(&dx.to_cpu()?.data(), &[0., 0., 0., 1., 0.4, -0.5]);
    close(&du.to_cpu()?.data(), &[1., -0.25, 1.5]);
    assert!(
        a.flow_vjp(&b, &ScalarFlow::new(M::Update, 1., 3, |x, _, _| x)?, &b)
            .is_err()
    );
    Ok(())
}

fn graph(l: &Linear) -> Result<ForwardGraph<'_>> {
    let mut g = ForwardGraph::new();
    let v = g.apply(g.input(), l)?;
    let u = g.silu(v)?;
    let flow = ScalarFlow::new(M::Rk4, 0.05, 5, |y, u, t| u - y + t.sin())?;
    let z = g.flow(v, u, &flow)?;
    let m = g.mean_dim(v, 1, true)?;
    g.where_positive(m, z, u)?;
    Ok(g)
}
#[test]
#[ignore = "requires hardware Vulkan compute"]
fn train_custom_flow() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(vec![0.2, 0.3, -0.4, -0.2, -0.3, 0.4], vec![2, 3])?;
    let layer = || -> Result<Linear> {
        let l = Linear::new(3, 3, true, &mut Rng::new(4))?;
        l.to_dtype(DType::F32)?;
        Ok(l)
    };
    let (l, r) = (layer()?, layer()?);
    let (a, b) = (graph(&l)?, graph(&r)?);
    let mut cpu = Device::Cpu.bind_graph(&a)?;
    let mut dev = Device::Gpu(&gpu).bind_graph(&b)?;
    let ca = cpu.prepare_classes(&x, &[1, 2])?;
    let cb = dev.prepare_classes(&x, &[1, 2])?;
    let before = gpu.transfer_stats();
    let y = dev.train_prepared(&cb, 0.1, 6)?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (
            stats.uploaded_bytes,
            stats.downloaded_bytes,
            stats.submissions
        ),
        (0, 24, 1)
    );
    close(&y, &cpu.train_prepared(&ca, 0.1, 6)?);
    dev.sync_to_cpu()?;
    close(&l.weight.data(), &r.weight.data());
    Ok(())
}
