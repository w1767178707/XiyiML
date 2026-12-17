//! Paired warm median timings. Both devices run the same F32 network and batches.
use std::{hint::black_box, time::Instant};
use xiyiml::{
    DType, Result, Tensor, cpu, loss,
    nn::{Linear, Module},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{Neuron, SpikingLayer, spike_ops::PackedSpikes},
};
use xiyiml_gpu::{Dynamics, Gpu, GpuMlp, Target};

const WARMUP: usize = 3;
const SAMPLES: usize = 11;

fn median<T>(mut f: impl FnMut() -> Result<T>) -> Result<f64> {
    let mut ms = Vec::new();
    for i in 0..WARMUP + SAMPLES {
        let start = Instant::now();
        black_box(f()?);
        if i >= WARMUP {
            ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    ms.sort_by(f64::total_cmp);
    Ok(ms[SAMPLES / 2])
}

fn max_error(a: &Tensor, b: &Tensor) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.data()
        .into_iter()
        .zip(b.data())
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f64::max)
}

fn report(task: &str, cpu: f64, resident: f64, roundtrip: f64) {
    println!(
        "{task} cpu_ms={cpu:.4} resident_gpu_ms={resident:.4} roundtrip_gpu_ms={roundtrip:.4} roundtrip_speedup={:.2}x",
        cpu / roundtrip
    );
}

fn mlp(gpu: &Gpu, [batch, input, hidden, out]: [usize; 4]) -> Result<()> {
    let mut rng = Rng::new(18);
    let layers = [
        Linear::new(input, hidden, true, &mut rng)?,
        Linear::new(hidden, out, true, &mut rng)?,
    ];
    for layer in &layers {
        layer.to_dtype(DType::F32)?;
    }
    let x = Tensor::from_f32_values(
        (0..batch * input)
            .map(|_| (2. * rng.uniform() - 1.) as f32)
            .collect(),
        vec![batch, input],
    )?;
    let labels = (0..batch).map(|i| i % out).collect::<Vec<_>>();
    let gx = gpu.upload(&x)?;
    let mut net = GpuMlp::from_cpu(gpu, &layers.each_ref())?;
    let mut roundtrip_model = GpuMlp::from_cpu(gpu, &layers.each_ref())?;
    let forward = || layers[1].forward(&layers[0].forward_relu(&x)?);
    let error = max_error(&no_grad(forward)?, &net.forward(&gx)?.to_cpu()?);
    println!("MLP batch={batch} widths={input}/{hidden}/{out} max_abs={error:.3e}");
    assert!(error < 2e-5);

    let host = median(|| no_grad(forward))?;
    let resident = median(|| {
        let output = net.forward(&gx)?;
        gpu.synchronize()?;
        Ok(output)
    })?;
    let roundtrip = median(|| net.predict(&x))?;
    report("infer", host, resident, roundtrip);

    let mut sgd = Sgd::new(layers.iter().flat_map(Module::parameters).collect(), 0.01)?;
    let host = median(|| {
        sgd.zero_grad();
        let cost = loss::cross_entropy(&forward()?, &labels)?;
        cost.backward()?;
        sgd.step()?;
        cost.item()
    })?;
    let resident = median(|| {
        let value = net.step(&gx, Target::Classes(&labels), 0.01)?;
        gpu.synchronize()?;
        Ok(value)
    })?;
    let roundtrip = median(|| roundtrip_model.train_batch(&x, &labels, 0.01))?;
    report("train", host, resident, roundtrip);
    let reference = no_grad(forward)?;
    let error = max_error(&reference, &net.forward(&gx)?.to_cpu()?).max(max_error(
        &reference,
        &roundtrip_model.forward(&gx)?.to_cpu()?,
    ));
    println!("after {} SGD steps max_abs={error:.3e}", WARMUP + SAMPLES);
    assert!(error < 1e-3);
    Ok(())
}

fn spikes(gpu: &Gpu) -> Result<()> {
    let x = Tensor::from_f32_values(
        (0..32 * 16384)
            .map(|i| ((i * 13) % 31) as f32 / 32.)
            .collect(),
        vec![32, 16384],
    )?;
    let gx = gpu.upload(&x)?;
    let neuron = Neuron::lif(2., false, Default::default())?;
    let d = Dynamics::Lif {
        tau: 2.,
        decay_input: false,
    };
    let host = || no_grad(|| neuron.multi_step_with_state(&x, None));
    let full = || {
        let (f, v) = gpu.spikes(&gpu.upload(&x)?, None, d, Default::default())?;
        let mut pair = gpu.download(&[&f, &v])?.into_iter();
        Ok((pair.next().unwrap(), pair.next().unwrap()))
    };
    let (a, b) = host()?;
    let (c, e) = full()?;
    assert_eq!(max_error(&a, &c), 0.);
    assert!(max_error(&b, &e) < 1e-6);
    let cpu = median(host)?;
    let resident = median(|| {
        let pair = gpu.spikes(&gx, None, d, Default::default())?;
        gpu.synchronize()?;
        Ok(pair)
    })?;
    report("LIF[32,16384]", cpu, resident, median(full)?);
    let packed_host = || {
        let (raster, state) = host()?;
        Ok((PackedSpikes::pack(&raster)?, state))
    };
    let packed_full = || gpu.packed_spikes(&gpu.upload(&x)?, None, d, Default::default());
    let (bits, voltage) = packed_full()?;
    assert_eq!(bits, PackedSpikes::pack(&a)?);
    assert!(max_error(&voltage, &b) < 1e-6);
    let packed_cpu = median(packed_host)?;
    let packed_read = median(|| gpu.packed_spikes(&gx, None, d, Default::default()))?;
    let packed_roundtrip = median(packed_full)?;
    println!(
        "packed bytes={} cpu_ms={packed_cpu:.4} gpu_read_ms={packed_read:.4} roundtrip_gpu_ms={packed_roundtrip:.4}",
        bits.bytes().len()
    );
    Ok(())
}

fn projected_rate(gpu: &Gpu) -> Result<()> {
    let mut rng = Rng::new(29);
    let (steps, batch, input, hidden) = (16, 64, 256, 512);
    let encoder = Linear::new(input, hidden, true, &mut rng)?;
    let readout = Linear::new(hidden, 10, true, &mut rng)?;
    encoder.to_dtype(DType::F32)?;
    readout.to_dtype(DType::F32)?;
    let project = GpuMlp::from_cpu(gpu, &[&encoder])?;
    let decode = GpuMlp::from_cpu(gpu, &[&readout])?;
    let neuron = SpikingLayer::rate(Neuron::lif(2., false, Default::default())?);
    let samples = (0..steps * batch * input)
        .map(|_| if rng.uniform() > 0.5 { 1. } else { -1. })
        .collect();
    let x = Tensor::from_f32_values(samples, vec![steps, batch, input])?;
    let gx = gpu.upload(&x)?;
    let host = || {
        no_grad(|| {
            let projected = encoder.forward(&x)?.transpose(0, 1)?;
            readout.forward(&neuron.forward(&projected)?)
        })
    };
    let device = |frames: &xiyiml_gpu::GpuTensor| {
        let current = project
            .forward(&frames.reshape(&[steps * batch, input])?)?
            .reshape(&[steps, batch, hidden])?;
        let (rate, _) = gpu.spike_rate(
            &current,
            None,
            Dynamics::Lif {
                tau: 2.,
                decay_input: false,
            },
            Default::default(),
        )?;
        decode.forward(&rate)
    };
    let full = || device(&gpu.upload(&x)?)?.to_cpu();
    let error = max_error(&host()?, &full()?);
    assert!(error < 1e-5, "rate readout error {error}");
    let cpu = median(host)?;
    let resident = median(|| {
        let y = device(&gx)?;
        gpu.synchronize()?;
        Ok(y)
    })?;
    report(
        "Linear-LIF-rate-Linear[16,64,256,512,10]",
        cpu,
        resident,
        median(full)?,
    );
    Ok(())
}

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    if let Some(n) = std::env::args().nth(1) {
        cpu::set_num_threads(n.parse().expect("CPU thread count"))?;
    }
    println!(
        "{} | CPU threads={} | F32 | {SAMPLES} samples after {WARMUP} warmups",
        gpu.name(),
        cpu::num_threads()
    );
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        for shape in [
            [32, 256, 128, 10],
            [256, 512, 512, 128],
            [512, 1024, 1024, 256],
        ] {
            mlp(&gpu, shape)?;
        }
        spikes(&gpu)?;
        projected_rate(&gpu)
    })
}
