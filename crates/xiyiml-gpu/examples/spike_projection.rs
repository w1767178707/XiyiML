//! Compare resident F32 and packed inference as the firing rate changes.
use std::{hint::black_box, time::Instant};
use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
    snn::spike_ops::SpikeLinear,
};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuTensor, TransferStats};

fn measure(gpu: &Gpu, mut run: impl FnMut() -> Result<GpuTensor>) -> Result<f64> {
    gpu.synchronize()?;
    let mut times = Vec::new();
    for i in 0..26 {
        let start = Instant::now();
        let y = run()?;
        gpu.synchronize()?;
        if i >= 5 {
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
        black_box(y);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[10])
}

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(263);
    let layer = SpikeLinear(Linear::new(1024, 256, true, &mut rng)?);
    layer.to_dtype(DType::F32)?;
    let op = gpu.spike_linear(&layer)?;
    let neuron = GpuNeuron::integrate_and_fire(&gpu, Default::default())?;
    let w = gpu.upload(&layer.0.weight)?;
    let b = gpu.upload(layer.0.bias.as_ref().unwrap())?;
    for rate in [0.01, 0.1, 0.5] {
        let shape = vec![32, 32, 1024];
        let x = Tensor::from_f32_values(
            (0..shape.iter().product::<usize>())
                .map(|_| if rng.uniform() < rate { 1. } else { 0. })
                .collect(),
            shape,
        )?;
        let input = gpu.upload(&x)?;
        let dense = || {
            neuron
                .multi_step_with_state(&input, None)?
                .0
                .linear(&w, Some(&b))
        };
        let packed = || Ok(op.forward_neuron(&neuron, &input, None)?.0);
        let before = gpu.transfer_stats();
        let prediction = packed()?;
        let traffic = gpu.transfer_stats().since(before);
        assert_eq!(
            traffic,
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        let reference = dense()?.to_cpu()?;
        for (a, b) in prediction
            .to_cpu()?
            .data()
            .into_iter()
            .zip(reference.data())
        {
            assert!((a - b).abs() < 2e-5 * (1. + b.abs()));
        }
        let (bits, _) = neuron.packed_forward(&input, None)?;
        let mut times = [vec![], vec![]];
        for pass in 0..6 {
            for j in [pass % 2, 1 - pass % 2] {
                times[j].push(if j == 0 {
                    measure(&gpu, dense)?
                } else {
                    measure(&gpu, packed)?
                });
            }
        }
        let [dense_ms, packed_ms] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[2] + v[3]) * 0.5
        });
        println!(
            "rate {rate:.2} | dense {dense_ms:.4} ms | packed {packed_ms:.4} ms | spike bytes {} -> {} | {traffic:?}",
            input.numel() * 4,
            bits.storage_bytes()
        );
    }
    Ok(())
}
