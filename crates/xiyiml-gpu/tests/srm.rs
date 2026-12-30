use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{Linear, Module, Sequential},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{Neuron, SpikingLayer, SrmConfig, SrmState, Surrogate},
};
use xiyiml_gpu::{Accelerate, Gpu, GpuSrm};

fn values(shape: &[usize], shift: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((13 * i + shift) % 27) as f32 / 16. - 0.25)
            .collect(),
        shape.to_vec(),
    )
}

fn close(x: &Tensor, y: &[f64]) {
    assert_eq!(x.numel(), y.len());
    for (i, (a, b)) in x.data().iter().zip(y).enumerate() {
        assert!((a - b).abs() < 5e-5 * (1. + b.abs()), "{i}: {a} != {b}");
    }
}

fn compare(a: &SrmState, b: &SrmState) -> Result<()> {
    assert_eq!(a.age.data_i64()?, b.age.data_i64()?);
    assert_eq!(a.inputs.data(), b.inputs.data());
    assert_eq!(a.spikes.data(), b.spikes.data());
    close(&a.voltage, &b.voltage.data());
    Ok(())
}

fn config() -> SrmConfig {
    SrmConfig {
        epsilon: vec![
            vec![0.5, 0.25, 0., 0.125],
            vec![0.75, 0.5, 0.125, -0.25],
            vec![1., 0.375, -0.125, 0.5],
        ],
        eta: vec![-0.25, -0.125],
        threshold_kernel: vec![0.5, -0.125, 0.125],
        threshold: 0.75,
        absolute_refractory: 1,
        resting: -0.125,
        surrogate: Surrogate::ATan { alpha: 2. },
        ..Default::default()
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn srm_histories_and_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    for c in [
        config(),
        SrmConfig {
            detach_reset: true,
            absolute_refractory: 4,
            ..config()
        },
        SrmConfig {
            epsilon: vec![vec![1.]],
            eta: vec![-0.25, -0.5],
            threshold_kernel: vec![0.25],
            absolute_refractory: 0,
            ..Default::default()
        },
    ] {
        let cell = Neuron::srm(c, DType::F32)?;
        let g = GpuSrm::from_cpu(&gpu, &cell)?;
        let (_, initial) = cell.multi_step_with_state(&values(&[9, 3, 45], 1)?, None)?;
        let initial = initial.detach();
        initial.inputs.set_requires_grad(true)?;
        initial.spikes.set_requires_grad(true)?;
        let start = g.upload_state(&initial)?;
        compare(&start.to_cpu()?, &initial)?;
        for t in [2, 11] {
            let x = values(&[t, 3, 45], 2)?;
            let seed = values(&x.shape(), 6)?;
            x.set_requires_grad(true)?;
            let (y, end) = cell.multi_step_with_state(&x, Some(&initial))?;
            let gx = gpu.upload(&x)?;
            let gy = gpu.upload(&seed)?;
            let (s, state) = g.multi_step_with_state(&gx, Some(&start))?;
            assert_eq!(s.to_cpu()?.data(), y.data());
            compare(&state.to_cpu()?, &end)?;
            let (mean, state) = g.spike_rate(&gx, Some(&start))?;
            close(&mean.to_cpu()?, &y.mean_dim(0, false)?.data());
            compare(&state.to_cpu()?, &end)?;
            let dv = values(&end.voltage.shape(), 3)?;
            let ds = values(&end.spikes.shape(), 7)?;
            let di = values(&end.inputs.shape(), 10)?;
            let gi = (di.numel() > 0).then(|| gpu.upload(&di)).transpose()?;
            let grad = g.state_seed(
                &state,
                gi.as_ref(),
                Some(&gpu.upload(&ds)?),
                Some(&gpu.upload(&dv)?),
            )?;
            let mut obj = y
                .mul(&seed)?
                .sum()?
                .add(&end.voltage.mul(&dv)?.sum()?)?
                .add(&end.spikes.mul(&ds)?.sum()?)?;
            if di.numel() > 0 {
                obj = obj.add(&end.inputs.mul(&di)?.sum()?)?;
            }
            initial.spikes.zero_grad();
            initial.inputs.zero_grad();
            for p in cell.parameters() {
                p.zero_grad();
            }
            obj.backward()?;
            let before = gpu.transfer_stats();
            let r = g.spikes_vjp(&gx, Some(&start), &gy, Some(&grad))?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.downloaded_bytes, stats.waits, stats.submissions),
                (0, 0, 1)
            );
            close(&r.grad_input.to_cpu()?, &x.grad().unwrap());
            for (d, p) in r.grad_kernels.iter().zip(cell.parameters()) {
                close(&d.to_cpu()?, &p.grad().unwrap());
            }
            let (xi, si) = r.grad_initial.to_cpu()?;
            if di.numel() > 0 {
                close(&xi, &initial.inputs.grad().unwrap());
            }
            close(
                &si,
                &initial
                    .spikes
                    .grad()
                    .unwrap_or_else(|| vec![0.; si.numel()]),
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn srm_chunks_and_validation() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = Neuron::srm(config(), DType::F32)?;
    let g = GpuSrm::from_cpu(&gpu, &cell)?;
    let x = gpu.upload(&values(&[9, 5], 5)?)?;
    let a = x.narrow(0, 0, 7)?;
    let b = x.narrow(0, 7, 2)?;
    let (s, state) = g.multi_step_with_state(&a, None)?;
    let tail = g.spikes_vjp(&b, Some(&state), &b, None)?;
    let head = g.spikes_vjp(&a, None, &a, Some(&tail.grad_initial))?;
    let full = g.spikes_vjp(&x, None, &x, None)?;
    assert_eq!(
        s.concat(&tail.spikes, 0)?.to_cpu()?.data(),
        full.spikes.to_cpu()?.data()
    );
    close(
        &head.grad_input.concat(&tail.grad_input, 0)?.to_cpu()?,
        &full.grad_input.to_cpu()?.data(),
    );
    for i in 0..3 {
        close(
            &head.grad_kernels[i].add(&tail.grad_kernels[i])?.to_cpu()?,
            &full.grad_kernels[i].to_cpu()?.data(),
        );
    }
    assert!(g.spikes_vjp(&a, None, &b, None).is_err());
    assert!(g.spike_rate_vjp(&a, None, &a, None).is_err());
    assert!(
        g.multi_step_with_state(&x.narrow(1, 0, 2)?, Some(&state))
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn srm_classifier_sgd() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(32);
    let net = Sequential::new()
        .add(Linear::new(3, 5, true, &mut rng)?)
        .add(SpikingLayer::rate(Neuron::srm(config(), DType::F32)?))
        .add(Linear::new(5, 3, true, &mut rng)?);
    net.to_dtype(DType::F32)?;
    let mut model = net.accelerate(&gpu)?;
    let x = values(&[4, 11, 3], 5)?;
    let labels = [1, 2, 1, 0];
    let mut opt = Sgd::new(net.parameters(), 0.01)?;
    let loss = loss::cross_entropy(&net.forward(&x)?, &labels)?;
    loss.backward()?;
    opt.step()?;
    let expected: Vec<_> = net.parameters().iter().map(Tensor::data).collect();
    let l = model.train_batch(&x, &labels, 0.01)?;
    assert!((loss.item()? - l).abs() < 1e-5);
    model.sync_to_cpu()?;
    for (p, y) in net.parameters().iter().zip(expected) {
        close(p, &y);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn single_step_snapshot_preserves_batch_and_kernel_gradients() -> Result<()> {
    use xiyiml::nn::{Module, StepMode};
    let gpu = Gpu::new()?;
    for rate in [false, true] {
        let cell = Neuron::srm(config(), DType::F32)?;
        let mut layer = if rate {
            SpikingLayer::rate(cell)
        } else {
            SpikingLayer::sequence(cell)
        };
        layer.set_step_mode(StepMode::Single);
        let x = values(&[2, 3], 1)?;
        let seed = values(&[2, 3], 5)?;
        x.set_requires_grad(true)?;
        let y = layer.forward(&x)?;
        y.backward_with_grad(&seed.data())?;
        let model = layer.accelerate(&gpu)?;
        let g = model.vjp(&[&gpu.upload(&x)?], &[&gpu.upload(&seed)?])?;
        assert_eq!(g.outputs[0].shape(), [2, 3]);
        close(&g.outputs[0].to_cpu()?, &y.data());
        close(&g.inputs[0].as_ref().unwrap().to_cpu()?, &x.grad().unwrap());
        for (w, dw) in layer.parameters().iter().zip(&g.parameters) {
            close(&dw.as_ref().unwrap().to_cpu()?, &w.grad().unwrap());
        }
    }
    Ok(())
}
