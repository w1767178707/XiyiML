use xiyiml::{
    DType, Result, Tensor,
    snn::{HhCable, HhConfig},
};
use xiyiml_gpu::{Gpu, GpuHhCable, GpuHhCable64};

fn passive() -> HhConfig {
    HhConfig {
        dt: 1.,
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        ..HhConfig::default()
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn finite_states_are_checked_without_summing_them() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = HhCable::population(1, passive(), DType::F32)?;
    let model = GpuHhCable::from_cpu(&gpu, &cell)?;
    // Each output fits F32, but even the positive voltages alone sum to
    // more than F32::MAX. Leave a partial workgroup at the end.
    let shape = [1, 131, 1];
    let x = Tensor::full(&shape, 1e37, DType::F32)?;
    let pass = model.training(&gpu.upload(&x)?, None)?;
    assert!(
        pass.output()
            .to_cpu()?
            .data()
            .iter()
            .all(|&v| v.is_finite() && v > 1e36)
    );
    let before = gpu.transfer_stats();
    pass.check_convergence()?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 4);
    let bad = Tensor::full(&shape, 1., DType::F32)?;
    let mut values = bad.data();
    values[130] = f64::NAN;
    bad.assign(&values)?;
    let seed = gpu.upload(&bad)?;
    assert!(model.training(&seed, None)?.check_convergence().is_err());
    assert!(pass.backward(&seed, None)?.check_convergence().is_err());
    // A failed scan must not contaminate the next check.
    pass.check_convergence()?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn f64_large_states_and_saturated_exponentials() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    // Ratios remain well-defined in F64. Large negative arguments to exp
    // must underflow to zero even when the range-reduced polynomial overflows.
    let config = HhConfig {
        capacitance: 1e40,
        rate_scale: 1e35,
        ..passive()
    };
    let cell = HhCable::population(1, config, DType::F64)?;
    let model = GpuHhCable64::from_cpu_f64(&gpu, &cell)?;
    let x = Tensor::new(vec![1e82, -1e82], [1, 2, 1])?;
    let (_, expected) = cell.multi_step_with_state(&x, None)?;
    let pass = model.training(&gpu.upload_cable_f64(&x)?, None)?;
    let before = gpu.transfer_stats();
    pass.check_convergence()?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 4);
    for (a, b) in pass
        .state()
        .to_cpu()?
        .data()
        .into_iter()
        .zip(expected.data())
    {
        assert!((a - b).abs() <= 1e-12 * (1. + b.abs()), "{a} vs {b}");
    }
    let bad = Tensor::new(vec![1., f64::INFINITY], [1, 2, 1])?;
    let invalid = model.training(&gpu.upload_cable_f64(&bad)?, None)?;
    let before = gpu.transfer_stats();
    assert!(invalid.check_convergence().is_err());
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 4);
    Ok(())
}
