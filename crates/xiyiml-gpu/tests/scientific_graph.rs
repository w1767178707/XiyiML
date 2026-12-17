use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ForwardGraph, Linear, Module, PaddingMode},
    optim::AdamConfig,
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Device, Gpu};

fn tensor(x: &[f32], shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(x.to_vec(), shape.to_vec())
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 4e-5 * (1. + y.abs()), "{x} vs {y}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn stable_binary_values_and_broadcast_gradients() -> Result<()> {
    let g = Gpu::new()?;
    for mode in 0..3 {
        let a = tensor(&[-1000., -2., 0., 1., 1000.], &[5, 1])?;
        let b = tensor(&[-1., 0.1, 1., 1000.], &[1, 4])?;
        let dy = tensor(
            &(0..20).map(|i| i as f32 * 0.15 - 1.).collect::<Vec<_>>(),
            &[5, 4],
        )?;
        a.set_requires_grad(true)?;
        b.set_requires_grad(true)?;
        let out = match mode {
            0 => a.hypot(&b)?,
            1 => a.logaddexp(&b)?,
            _ => a.logaddexp2(&b)?,
        };
        out.backward_with_grad(&dy.data())?;
        let (x, y, grad) = (g.upload(&a)?, g.upload(&b)?, g.upload(&dy)?);
        let start = g.transfer_stats();
        let (z, (da, db)) = match mode {
            0 => (x.hypot(&y)?, x.hypot_vjp(&y, &grad)?),
            1 => (x.logaddexp(&y)?, x.logaddexp_vjp(&y, &grad)?),
            _ => (x.logaddexp2(&y)?, x.logaddexp2_vjp(&y, &grad)?),
        };
        let stats = g.transfer_stats().since(start);
        assert_eq!(
            (
                stats.uploaded_bytes,
                stats.downloaded_bytes,
                stats.submissions
            ),
            (0, 0, 2)
        );
        assert_eq!(da.shape(), a.shape());
        assert_eq!(db.shape(), b.shape());
        close(&z.to_cpu()?.data(), &out.data());
        close(&da.to_cpu()?.data(), &a.grad().unwrap());
        close(&db.to_cpu()?.data(), &b.grad().unwrap());
        assert!(x.hypot_vjp(&y, &x).is_err());
    }
    let x = tensor(&[-2., -0.1, 0., 0.5, 3.], &[5])?;
    let a = g.upload(&x)?;
    for p in [0., 1., 2., 3., 4.] {
        let cpu = x.copy();
        cpu.set_requires_grad(true)?;
        let y = cpu.powf(p)?;
        y.backward_with_grad(&x.data())?;
        close(&a.powf(p as f32)?.to_cpu()?.data(), &y.data());
        close(
            &a.powf_vjp(p as f32, &a)?.to_cpu()?.data(),
            &cpu.grad().unwrap(),
        );
    }
    let b = tensor(&[1e-30, 1e30, 0.25, 9.], &[4])?;
    let x = g.upload(&b)?;
    close(&x.hypot(&x)?.to_cpu()?.data(), &b.hypot(&b)?.data());
    close(&x.powf(0.5)?.to_cpu()?.data(), &b.powf(0.5)?.data());
    assert!(x.powf(f32::INFINITY).is_err());
    Ok(())
}

fn linear() -> Result<Linear> {
    let l = Linear::new(3, 3, true, &mut Rng::new(45))?;
    l.to_dtype(DType::F32)?;
    Ok(l)
}

fn graph(l: &Linear) -> Result<ForwardGraph<'_>> {
    let mut g = ForwardGraph::new();
    let x = g.apply(g.input(), l)?;
    let p = g.powf(x, 3.)?;
    let a = g.silu(p)?;
    let b = g.mean_dim(x, 1, true)?;
    let c = g.logaddexp(a, b)?;
    let d = g.logaddexp2(c, x)?;
    let h = g.hypot(c, d)?;
    g.apply(h, l)?;
    Ok(g)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_graph_portable_adam_variants() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = tensor(&[0.5, -0.7, 0., 1., -0.2, 0.25], &[2, 3])?;
    let t = tensor(&[0.1, 0., -0.25, -0.5, 0.75, 1.], &[2, 3])?;
    for (decoupled_weight_decay, amsgrad) in [(false, false), (true, false), (true, true)] {
        let (l, r) = (linear()?, linear()?);
        let a = graph(&l)?;
        let b = graph(&r)?;
        let mut cpu = Device::Cpu.bind_graph(&a)?;
        let mut dev = Device::Gpu(&gpu).bind_graph(&b)?;
        assert!(
            dev.accelerated()
                .unwrap()
                .fusion_report()
                .pointwise_eliminated
                > 0
        );
        let ca = cpu.prepare_mse(&x, &t)?;
        let da = dev.prepare_mse(&x, &t)?;
        let dc = dev.prepare_classes(&x, &[1, 0])?;
        let cc = cpu.prepare_classes(&x, &[1, 0])?;
        let config = AdamConfig {
            learning_rate: 0.003,
            weight_decay: 0.01,
            decoupled_weight_decay,
            amsgrad,
            ..Default::default()
        };
        let mut left = cpu.adam(config.clone())?;
        let mut right = dev.adam(config)?;
        assert!(right.train_prepared(&ca, 1).is_err());
        assert!(left.train_prepared(&ca, 0).is_err());
        assert_eq!(right.steps(), 0);
        let reference = left.train_prepared(&ca, 17)?;
        let start = gpu.transfer_stats();
        let values = right.train_prepared(&da, 17)?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (
                stats.uploaded_bytes,
                stats.downloaded_bytes,
                stats.submissions
            ),
            (17 * 48, 68, 2)
        );
        close(&values, &reference);
        left.set_learning_rate(0.001)?;
        right.set_learning_rate(0.001)?;
        close(
            &right.train_prepared(&dc, 3)?,
            &left.train_prepared(&cc, 3)?,
        );
        close(
            &[left.train_batch(&x, &[0, 2])?],
            &[right.train_batch(&x, &[0, 2])?],
        );
        close(
            &[left.train_mse_batch(&t, &x)?],
            &[right.train_mse_batch(&t, &x)?],
        );
        assert_eq!((left.steps(), right.steps()), (22, 22));
        close(&left.predict(&x)?.data(), &right.predict(&x)?.data());
        drop(right);
        dev.sync_to_cpu()?;
        for (a, b) in l.parameters().iter().zip(r.parameters()) {
            close(&a.data(), &b.data());
        }
    }
    Ok(())
}

#[test]
fn adam_rejects_freeze_change_and_preserves_state() -> Result<()> {
    let l = linear()?;
    let mut model = l.on(Device::Cpu)?;
    let x = tensor(&[0.25, -0.3, 1.], &[1, 3])?;
    let mut opt = model.adam(AdamConfig::default())?;
    opt.train_batch(&x, &[0])?;
    l.weight.set_requires_grad(false)?;
    assert!(opt.train_batch(&x, &[1]).is_err());
    assert_eq!(opt.steps(), 1);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn padding_plane_inverse_including_degenerate_borders() -> Result<()> {
    let gpu = Gpu::new()?;
    for (shape, pad, mode) in [
        ([2, 3, 3, 4], [2, 1, -1, 1], PaddingMode::Reflect),
        ([2, 3, 3, 4], [-1, 0, 1, 2], PaddingMode::Circular),
        ([1, 2, 1, 1], [7, 2, 4, 3], PaddingMode::Replicate),
        ([1, 2, 2, 1], [40, 3, 1, 5], PaddingMode::Replicate),
        ([1, 2, 3, 5], [-5, 4, -3, 2], PaddingMode::Constant(-0.4)),
    ] {
        let x = Tensor::full(&shape, 1., DType::F32)?;
        x.set_requires_grad(true)?;
        let y = nn::pad(&x, &pad, mode)?;
        let grad = tensor(
            &(0..y.numel())
                .map(|i| (i % 19) as f32 * 0.2 - 1.)
                .collect::<Vec<_>>(),
            &y.shape(),
        )?;
        y.backward_with_grad(&grad.data())?;
        let dx = gpu.upload(&x)?.pad_vjp(&pad, mode, &gpu.upload(&grad)?)?;
        close(&dx.to_cpu()?.data(), &x.grad().unwrap());
    }
    Ok(())
}
