use xiyiml::{Result, Tensor, nn::functional as f};
use xiyiml_gpu::{Gpu, GpuTensor, TransferStats};

fn data(shape: &[usize], seed: usize) -> Result<Tensor> {
    let t = Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 37 + seed) % 97) as f32 / 64. - 0.75)
            .collect(),
        shape.to_vec(),
    )?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn close(x: &GpuTensor, y: &Tensor, grad: bool) -> Result<()> {
    assert_eq!(x.shape(), y.shape());
    let expected = if grad { y.grad().unwrap() } else { y.data() };
    for (i, (u, v)) in x.to_cpu()?.data().iter().zip(expected).enumerate() {
        assert!((*u - v).abs() < 4e-5 * (1. + v.abs()), "at {i}: {u} vs {v}");
    }
    Ok(())
}
#[test]
#[ignore = "requires hardware Vulkan compute"]
fn decay_and_trapezoid_derivatives() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = data(&[3, 5, 13], 48)?;
    let gx = gpu.upload(&x)?;
    let y = f::heavy_tail_activation(&x)?;
    let d = data(&y.shape(), 2)?;
    y.backward_with_grad(&d.data())?;
    close(&gx.heavy_tail_activation()?, &y, false)?;
    close(&gx.heavy_tail_activation_vjp(&gpu.upload(&d)?)?, &x, true)?;
    x.zero_grad();
    let dt = data(&x.shape(), 3)?;
    let trap = data(&x.shape(), 12)?;
    let gt = gpu.upload(&dt)?;
    let gz = gpu.upload(&trap)?;
    let y = f::mamba3_coefficients(&x, &dt, &trap)?;
    let d = data(&y.shape(), 5)?;
    y.backward_with_grad(&d.data())?;
    close(&gx.mamba3_coefficients(&gt, &gz)?, &y, false)?;
    let (a, b, c) = gx.mamba3_coefficients_vjp(&gt, &gz, &gpu.upload(&d)?)?;
    close(&a, &x, true)?;
    close(&b, &dt, true)?;
    close(&c, &trap, true)?;
    assert!(gx.mamba3_coefficients(&gt, &gpu.upload(&d)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn angles_grouped_prior_and_reverse_scan() -> Result<()> {
    let gpu = Gpu::new()?;
    for (groups, with_prior) in [(1, false), (2, true), (4, true)] {
        let x = data(&[2, 9, groups, 7], 3)?;
        let dt = data(&[2, 9, 4], 13)?;
        let prior = data(&[2, 4, 7], 37)?;
        let p = with_prior.then_some(&prior);
        let y = f::mamba3_angles(&x, &dt, p)?;
        let d = data(&y.shape(), 2)?;
        y.backward_with_grad(&d.data())?;
        let gx = gpu.upload(&x)?;
        let gt = gpu.upload(&dt)?;
        let gp = p.map(|a| gpu.upload(a)).transpose()?;
        let gd = gpu.upload(&d)?;
        let start = gpu.transfer_stats();
        let out = gx.mamba3_angles(&gt, gp.as_ref())?;
        let (a, b, c) = gx.mamba3_angles_vjp(&gt, gp.as_ref(), &gd)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        close(&out, &y, false)?;
        close(&a, &x, true)?;
        close(&b, &dt, true)?;
        assert_eq!(c.is_some(), with_prior);
        if let Some(c) = c {
            close(&c, &prior, true)?;
        }
        assert!(gx.mamba3_angles(&gt, Some(&gd)).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn rotary_interleaved_and_mimo_both_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    for (mimo, r, freq) in [
        (false, 1, 3),
        (true, 3, 3),
        (true, 2, 6),
        (false, 2, 6),
        (false, 3, 5),
        (true, 1, 5),
    ] {
        let x = data(&[2, 5, 3, r, 12], 1)?;
        let a = data(&[2, 5, 3, freq], 14)?;
        let y = f::mamba3_rotary(&x, &a, mimo)?;
        let d = data(&x.shape(), 77)?;
        y.backward_with_grad(&d.data())?;
        let gx = gpu.upload(&x)?;
        let ga = gpu.upload(&a)?;
        close(&gx.mamba3_rotary(&ga, mimo)?, &y, false)?;
        let (dx, da) = gx.mamba3_rotary_vjp(&ga, mimo, &gpu.upload(&d)?)?;
        close(&dx, &x, true)?;
        close(&da, &a, true)?;
        assert!(gx.mamba3_rotary_vjp(&ga, mimo, &ga).is_err());
        assert!(gx.mamba3_rotary(&gx, mimo).is_err());
    }
    Ok(())
}
