use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    random::Rng,
    snn::{
        Surrogate,
        layer::{Delay, NeuNorm, SynapseFilter},
        temporal::Psn,
    },
};
use xiyiml_gpu::{Gpu, GpuTensor};

fn data(shape: &[usize], n: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 13 + n) % 43) as f32 / 64. - 0.125)
            .collect(),
        shape.to_vec(),
    )
}
fn close(actual: &GpuTensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape());
    for (i, (a, b)) in actual
        .to_cpu()?
        .data()
        .into_iter()
        .zip(expected.data())
        .enumerate()
    {
        assert!((a - b).abs() < 6e-5 * (1. + b.abs()), "{i}: {a} vs {b}");
    }
    Ok(())
}
fn chunks<M: Module + 'static>(gpu: &Gpu, mut layer: M, mode: StepMode) -> Result<()> {
    let shape = [6, 2, 3, 2, 2];
    let x = data(&shape, 4)?;
    let seed = data(&shape, 11)?;
    layer.to_dtype(DType::F32)?;
    layer.set_step_mode(StepMode::TimeMajor);
    x.set_requires_grad(true)?;
    let y = layer.forward(&x)?;
    y.mul(&seed)?.sum()?.backward()?;
    let dx = Tensor::new(x.grad().unwrap(), shape)?;
    layer.set_step_mode(mode);
    let model = gpu.accelerate(&layer)?;
    let mut tape = model.spike_tape()?;
    let mut grads = vec![];
    let mut history = vec![];
    let chunks = if mode == StepMode::Single {
        (0..6).map(|i| (i, 1)).collect::<Vec<_>>()
    } else {
        vec![(0, 1), (1, 3), (4, 2)]
    };
    let part = |a: &Tensor, i, n| {
        let v = a.narrow(0, i, n)?;
        match mode {
            StepMode::Single => v.select(0, 0),
            StepMode::TimeMajor => Ok(v),
            StepMode::TimeLast => v.movedim(&[0], &[-1]),
            StepMode::BatchFirst => v.transpose(0, 1),
        }
    };
    for &(i, n) in &chunks {
        let p = gpu.upload(&part(&x, i, n)?)?;
        let gs = gpu.upload(&part(&seed, i, n)?)?;
        let before = gpu.transfer_stats();
        let (out, v) = tape.forward_traced(&p)?;
        assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].shape()[0], n);
        close(&out, &part(&y, i, n)?)?;
        close(
            &tape.voltages()[0],
            &v[0].to_cpu()?.select(0, (n - 1) as isize)?,
        )?;
        grads.push(gs);
        history.push([Some(v[0].scale(0.)?)]);
    }
    let g = tape.backward_traced(
        &grads.iter().collect::<Vec<_>>(),
        &history.iter().map(|s| s.as_slice()).collect::<Vec<_>>(),
        &[],
    )?;
    for (g, (i, n)) in g.inputs.iter().zip(chunks) {
        close(g.as_ref().unwrap(), &part(&dx, i, n)?)?;
    }
    for (g, w) in g.parameters.iter().zip(layer.parameters()) {
        close(
            g.as_ref().unwrap(),
            &Tensor::new(w.grad().unwrap(), w.shape())?,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn chunked_causal_layers_match_unbroken_cpu_bptt() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(24);
    for mode in [
        StepMode::BatchFirst,
        StepMode::TimeMajor,
        StepMode::TimeLast,
        StepMode::Single,
    ] {
        chunks(&gpu, Delay::new(3), mode)?;
        chunks(&gpu, SynapseFilter::learnable(2.5, DType::F32)?, mode)?;
        chunks(&gpu, NeuNorm::new(3, 2, 2, 0.7, true, &mut rng)?, mode)?;
        chunks(
            &gpu,
            Psn::sliding(4, Surrogate::Sigmoid { alpha: 4. })?,
            mode,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn overlapping_delay_seeds_and_initial_queue() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut delay = Delay::new(3);
    delay.set_step_mode(StepMode::TimeMajor);
    let model = gpu.accelerate(&delay)?;
    let upload = |values: Vec<f32>| {
        let n = values.len();
        gpu.upload(&Tensor::from_f32_values(values, vec![n, 1])?)
    };
    let mut tape = model.spike_tape()?;
    tape.set_voltages(&[upload(vec![1., 2., 3.])?])?;
    let x = upload(vec![4., 5.])?;
    let (y, states) = tape.forward_traced(&x)?;
    assert_eq!(y.to_cpu()?.data(), vec![1., 2.]);
    assert_eq!(states[0].to_cpu()?.data(), vec![2., 3., 4., 3., 4., 5.]);
    let dv = gpu.upload(&Tensor::full(&[2, 3, 1], 1., DType::F32)?)?;
    let terminal = upload(vec![0.5, 1., 2.])?;
    let g = tape.backward_traced(&[&y], &[&[Some(dv)]], &[Some(terminal)])?;
    assert_eq!(
        g.initial[0].as_ref().unwrap().to_cpu()?.data(),
        vec![1., 3., 2.5]
    );
    assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.data(), vec![3., 3.]);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn synapse_gradient_from_state_loss_only_and_retry() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cell = SynapseFilter::new(2.)?;
    cell.set_step_mode(StepMode::TimeMajor);
    let model = gpu.accelerate(&cell)?;
    let mut tape = model.spike_tape()?;
    let x = gpu.upload(&Tensor::full(&[2, 1], 0., DType::F32)?)?;
    let initial = gpu.upload(&Tensor::full(&[1], 2., DType::F32)?)?;
    tape.set_voltages(std::slice::from_ref(&initial))?;
    let y = tape.forward(&x)?;
    assert_eq!(y.to_cpu()?.data(), vec![1., 0.5]);
    assert!(
        tape.backward_traced(&[&x], &[&[Some(initial.clone())]], &[])
            .is_err()
    );
    let g = tape.backward_traced(&[&x], &[&[Some(y)]], &[Some(initial)])?;
    close(
        g.initial[0].as_ref().unwrap(),
        &Tensor::new(vec![1.125], [1])?,
    )?;
    close(
        g.inputs[0].as_ref().unwrap(),
        &Tensor::new(vec![4.5, 3.75], [2, 1])?,
    )?;
    Ok(())
}
