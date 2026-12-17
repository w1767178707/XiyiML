//! Compare F32 attention on CPU with synchronous Vulkan inference.
use std::{hint::black_box, time::Instant};
use xiyiml::{Result, Tensor, cpu, nn, no_grad, random::Rng};
use xiyiml_gpu::Gpu;

fn median<T>(mut run: impl FnMut() -> Result<T>) -> Result<f64> {
    let mut ms = Vec::new();
    for i in 0..9 {
        let start = Instant::now();
        black_box(run()?);
        if i >= 2 {
            ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    ms.sort_by(f64::total_cmp);
    Ok(ms[3])
}

fn measure(gpu: &Gpu, steps: usize, causal: bool) -> Result<()> {
    let shape = vec![1, 4, steps, 64];
    let mut rng = Rng::new(841);
    let mut random = || {
        Tensor::from_f32_values(
            (0..shape.iter().product::<usize>())
                .map(|_| (2. * rng.uniform() - 1.) as f32)
                .collect(),
            shape.clone(),
        )
    };
    let (q, k, v) = (random()?, random()?, random()?);
    let (gq, gk, gv) = (gpu.upload(&q)?, gpu.upload(&k)?, gpu.upload(&v)?);
    let host = || no_grad(|| nn::scaled_dot_product_attention(&q, &k, &v, causal));
    let full = || {
        gpu.scaled_dot_product_attention(
            &gpu.upload(&q)?,
            &gpu.upload(&k)?,
            &gpu.upload(&v)?,
            causal,
        )?
        .to_cpu()
    };
    let error = host()?
        .data()
        .into_iter()
        .zip(full()?.data())
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f64::max);
    assert!(error < 2e-5);
    let cpu = median(host)?;
    let resident = median(|| {
        let y = gpu.scaled_dot_product_attention(&gq, &gk, &gv, causal)?;
        gpu.synchronize()?;
        Ok(y)
    })?;
    let roundtrip = median(full)?;
    println!(
        "F32 {shape:?} causal={causal} max_abs={error:.3e} cpu_ms={cpu:.4} resident_gpu_ms={resident:.4} roundtrip_gpu_ms={roundtrip:.4} roundtrip_speedup={:.2}x",
        cpu / roundtrip
    );
    Ok(())
}

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    println!(
        "{} | CPU threads={} | 7 samples after 2 warmups",
        gpu.name(),
        cpu::num_threads()
    );
    for (steps, causal) in [(128, false), (512, false), (512, true), (1024, true)] {
        measure(&gpu, steps, causal)?;
    }
    Ok(())
}
