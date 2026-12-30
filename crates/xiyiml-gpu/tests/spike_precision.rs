use xiyiml::{
    DType, Result, Tensor,
    snn::{Neuron, NeuronConfig, Reset, Surrogate},
};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuTensor, SpikePrecision};

fn close(device: &GpuTensor, expected: &[f64]) -> Result<()> {
    let actual = device.to_cpu()?.data();
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 3e-5 * (1. + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn trace_vjp_matches_cpu_unroll() -> Result<()> {
    let gpu = Gpu::new()?;
    let values = |shift: usize| {
        Tensor::from_f32_values(
            (0..24)
                .map(|i| ((i * 17 + shift) % 39) as f32 / 16. - 0.625)
                .collect(),
            vec![4, 2, 3],
        )
    };
    let x = values(2)?;
    let initial = Tensor::from_f32_slice(&[0., 0.125, 0.5, -0.25, -0.5, 0.75], &[2, 3])?;
    let dy = values(6)?;
    let dv = values(11)?;
    x.set_requires_grad(true)?;
    initial.set_requires_grad(true)?;
    let (gx, gv) = (gpu.upload(&x)?, gpu.upload(&initial)?);
    let (gy, gd) = (gpu.upload(&dy)?, gpu.upload(&dv)?);
    for (reset, detach_reset) in [(Reset::Hard(-0.25), false), (Reset::Soft, true)] {
        let cfg = NeuronConfig {
            reset,
            detach_reset,
            ..Default::default()
        };
        for cpu in [
            Neuron::integrate_and_fire(cfg)?,
            Neuron::lif(2., false, cfg)?,
            Neuron::parametric_lif(2., true, cfg, DType::F32)?,
        ] {
            x.zero_grad();
            initial.zero_grad();
            let neuron = GpuNeuron::from_cpu(&gpu, &cpu)?;
            let mut v = initial.clone();
            let mut spikes = Vec::new();
            let mut states = Vec::new();
            for t in 0..4 {
                let (s, next) = cpu.multi_step_with_state(&x.narrow(0, t, 1)?, Some(&v))?;
                spikes.push(s.squeeze(Some(0))?);
                states.push(next.clone());
                v = next;
            }
            let s = Tensor::stack(&spikes, 0)?;
            let trace = Tensor::stack(&states, 0)?;
            s.mul(&dy)?
                .sum()?
                .add(&trace.mul(&dv)?.sum()?)?
                .backward()?;
            let (fired, volts) = neuron.multi_step_trace(&gx, Some(&gv))?;
            assert_eq!(fired.to_cpu()?.data(), s.data());
            close(&volts, &trace.data())?;
            assert!(neuron.trajectory_vjp(&gx, Some(&gv), &gy, &gv).is_err());
            let out = neuron.trajectory_vjp(&gx, Some(&gv), &gy, &gd)?;
            assert_eq!(out.spikes.to_cpu()?.data(), s.data());
            close(&out.voltage, &trace.data())?;
            close(&out.grad_input, &x.grad().unwrap())?;
            close(&out.grad_initial, &initial.grad().unwrap())?;
            if let Some(w) = cpu.w() {
                close(out.grad_w.as_ref().unwrap(), &w.grad().unwrap())?;
            }
        }
    }
    Ok(())
}

fn rounded(x: f32, dtype: DType) -> Result<f32> {
    Ok(Tensor::from_f32_slice(&[x], &[1])?
        .to_dtype(dtype)?
        .item()? as f32)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn precision_is_independent_and_compact_traces_stay_resident() -> Result<()> {
    let gpu = Gpu::new()?;
    let cpu = Neuron::integrate_and_fire(NeuronConfig {
        detach_reset: true,
        surrogate: Surrogate::DeterministicPass,
        ..Default::default()
    })?;
    let default = GpuNeuron::from_cpu(&gpu, &cpu)?;
    let near = gpu.upload(&Tensor::from_f32_slice(&[0.9999], &[1, 1])?)?;
    assert!(default.multi_step_trace16(&near, None).is_err());
    assert_eq!(
        default.multi_step_trace(&near, None)?.0.to_cpu()?.data(),
        vec![0.]
    );
    let forward = SpikePrecision {
        forward: DType::F16,
        ..Default::default()
    };
    let low = GpuNeuron::from_cpu(&gpu, &cpu)?.with_precision(forward)?;
    assert_eq!(
        low.multi_step_trace(&near, None)?.0.to_cpu()?.data(),
        vec![1.]
    );
    assert!(
        default
            .with_precision(SpikePrecision {
                backward: DType::F64,
                ..forward
            })
            .is_err()
    );

    for storage in [DType::F16, DType::BF16] {
        for width in [3usize, 4] {
            let opts = SpikePrecision {
                storage,
                forward: DType::F32,
                backward: DType::BF16,
            };
            let neuron = GpuNeuron::from_cpu(&gpu, &cpu)?.with_precision(opts)?;
            assert_eq!(neuron.precision(), opts);
            let x = gpu.upload(&Tensor::from_f32_slice(&vec![0.1; 3 * width], &[3, width])?)?;
            let seed = gpu.upload(&Tensor::from_f32_slice(&vec![0.3; 3 * width], &[3, width])?)?;
            let start = gpu.transfer_stats();
            let (s, trace) = neuron.multi_step_trace(&x, None)?;
            let (fired, packed) = neuron.multi_step_trace16(&x, None)?;
            let out = neuron.spikes_vjp(&x, None, &seed, None)?;
            let (_, first) = neuron.multi_step_with_state16(&x.narrow(0, 0, 1)?, None)?;
            let (_, last) = neuron.multi_step_with_state16(&x.narrow(0, 1, 2)?, Some(&first))?;
            assert!(neuron.multi_step_with_state16(&x, Some(&packed)).is_err());
            let diff = gpu.transfer_stats().since(start);
            assert_eq!(
                (diff.uploaded_bytes, diff.downloaded_bytes, diff.waits),
                (0, 0, 0)
            );
            assert_eq!(packed.storage_bytes(), (3 * width).div_ceil(2) as u64 * 4);
            assert_eq!(fired.to_cpu()?.data(), s.to_cpu()?.data());
            let mut v = 0.;
            let mut carry = 0.;
            let mut states = Vec::new();
            let mut gradients = Vec::new();
            for _ in 0..3 {
                v = rounded(v + 0.1, storage)?;
                states.extend(vec![v as f64; width]);
                carry = rounded(carry + rounded(0.3, opts.backward)?, opts.backward)?;
                gradients.extend(vec![carry as f64; width]);
            }
            gradients.reverse();
            assert_eq!(last.storage_bytes(), width.div_ceil(2) as u64 * 4);
            assert_eq!(last.to_f32()?.to_cpu()?.data(), vec![v as f64; width]);
            assert_eq!(trace.to_cpu()?.data(), states);
            assert_eq!(packed.to_f32()?.to_cpu()?.data(), states);
            assert_eq!(out.voltage.to_cpu()?.data(), vec![v as f64; width]);
            assert_eq!(out.grad_input.to_cpu()?.data(), gradients);
            assert_eq!(out.grad_initial.to_cpu()?.data(), vec![carry as f64; width]);
        }
    }
    Ok(())
}
