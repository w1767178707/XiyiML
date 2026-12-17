//! cargo run --release --example snn_kernel_bench -- 1
use std::{hint::black_box, time::Instant};
use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::Module,
    no_grad,
    snn::{Neuron, NeuronConfig, SpikingLayer, Surrogate, spike_ops::PackedSpikes},
};

fn median(name: &str, iterations: usize, mut run: impl FnMut() -> Result<Tensor>) -> Result<()> {
    for _ in 0..3 {
        black_box(run()?);
    }
    let mut us = Vec::new();
    for _ in 0..9 {
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(run()?);
        }
        us.push(start.elapsed().as_secs_f64() * 1e6 / iterations as f64);
    }
    us.sort_by(f64::total_cmp);
    println!("{name:30} {:>10.2} us", us[4]);
    Ok(())
}

fn main() -> Result<()> {
    if let Some(n) = std::env::args().nth(1) {
        cpu::set_num_threads(n.parse().expect("integer thread count"))?;
    }
    println!(
        "F32, {} CPU threads, median of 9 groups",
        cpu::num_threads()
    );
    let shape = vec![64, 32, 256];
    let x = Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 79 + 1) % 127) as f32 / 64. - 0.25)
            .collect(),
        shape,
    )?;
    x.set_requires_grad(true)?;
    let cfg = NeuronConfig::default();
    let atan = NeuronConfig {
        surrogate: Surrogate::ATan { alpha: 2. },
        ..cfg
    };
    for (label, neuron) in [
        ("IF", Neuron::integrate_and_fire(cfg)?),
        ("LIF", Neuron::lif(2.5, true, atan)?),
        ("PLIF", Neuron::parametric_lif(2.5, false, cfg, DType::F32)?),
    ] {
        let layer = SpikingLayer::rate(neuron);
        median(&format!("{label} batch-first [64,32,256]"), 20, || {
            no_grad(|| layer.forward(&x))
        })?;
        median(&format!("{label} + mean loss + backward"), 2, || {
            x.zero_grad();
            for t in layer.parameters() {
                t.zero_grad();
            }
            let y = layer.forward(&x)?;
            y.mean()?.backward()?;
            Ok(y)
        })?;
    }
    let weights = Tensor::from_f32_values(
        (0..512 * 1024)
            .map(|i| (i % 59) as f32 / 80. - 0.3)
            .collect(),
        vec![512, 1024],
    )?;
    for (rows, period) in [(32, 100), (256, 32)] {
        let packed = PackedSpikes::pack(&Tensor::from_f32_values(
            (0..rows * 1024)
                .map(|i| f32::from((i * 953 + 5) % period == 0))
                .collect(),
            vec![rows, 1024],
        )?)?;
        median(&format!("Packed [{rows},1024] x [512,1024]"), 4, || {
            no_grad(|| packed.linear(&weights, None))
        })?;
    }
    Ok(())
}
