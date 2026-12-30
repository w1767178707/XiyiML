use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    snn::{
        Surrogate,
        flex::{FlexSn, flex_callback},
    },
};
use xiyiml_gpu::{Accelerate, Gpu, GpuTensor};

flex_callback! {
    fn step(
        x: &Tensor,
        [v, a]: [&Tensor; 2],
        [gain, threshold]: [&Tensor; 2],
    ) -> Result<(Tensor, [Tensor; 2])> {
        let h = x.add(&v.mul(gain)?)?;
        let z = h.sub(&a.add(threshold)?)?;
        let y = Surrogate::ATan { alpha: 2. }.spike(&z)?;
        let next = h.sub(&y)?;
        Ok((y.clone(), [next, a.scale(0.5)?.add(&y.scale(0.125)?)?]))
    }
}

fn close(t: &GpuTensor, values: &[f64]) -> Result<()> {
    let actual = t.to_cpu()?.data();
    assert_eq!(actual.len(), values.len());
    for (i, (a, b)) in actual.iter().zip(values).enumerate() {
        assert!(
            (a - b).abs() < 4e-5 * (1. + b.abs()),
            "element {i} {a} vs {b}"
        );
    }
    Ok(())
}
fn input(shape: &[usize]) -> Result<Tensor> {
    let values = (0..shape.iter().product::<usize>())
        .map(|i| ((i * 23 + 17) % 31) as f32 / 16. - 0.5)
        .collect();
    let x = Tensor::from_f32_values(values, shape.to_vec())?;
    x.set_requires_grad(true)?;
    Ok(x)
}

#[test]
#[ignore = "requires Vulkan"]
fn named_callback_trains_and_carries_state_across_device_calls() -> Result<()> {
    let gpu = Gpu::new()?;
    let gain = Tensor::from_f32_values(vec![0.25, 0.5, 0.75], vec![3])?;
    gain.set_requires_grad(true)?;
    let slots = [
        ("gain", gain.clone()),
        ("threshold", Tensor::full(&[], 0.75, DType::F32)?),
    ];
    let reference = FlexSn::new([0., 0.], slots.clone(), step)?;
    let recorded = FlexSn::callback([0., 0.], slots, step)?;
    let mut model = recorded.accelerate(&gpu)?;
    assert!(model.cpu_layers().is_empty() && model.supports_training());
    let x = input(&[2, 7, 3])?;
    let y = reference.forward(&x)?;
    let seed = x.scale(0.25)?;
    y.backward_with_grad(&seed.data())?;
    let dx = Tensor::new(x.grad().unwrap(), x.shape())?;
    let dw = gain.grad().unwrap();
    let (gx, dy) = (gpu.upload(&x)?, gpu.upload(&seed)?);
    let start = gpu.transfer_stats();
    let mut tape = model.spike_tape()?;
    let first = tape.forward(&gx.narrow(1, 0, 3)?)?;
    let rest = tape.forward(&gx.narrow(1, 3, 4)?)?;
    let grads = tape.backward(&[&dy.narrow(1, 0, 3)?, &dy.narrow(1, 3, 4)?], &[])?;
    let diff = gpu.transfer_stats().since(start);
    assert_eq!(
        (diff.uploaded_bytes, diff.downloaded_bytes, diff.waits),
        (0, 0, 0)
    );
    close(&first, &y.narrow(1, 0, 3)?.data())?;
    close(&rest, &y.narrow(1, 3, 4)?.data())?;
    close(
        grads.inputs[0].as_ref().unwrap(),
        &dx.narrow(1, 0, 3)?.data(),
    )?;
    close(
        grads.inputs[1].as_ref().unwrap(),
        &dx.narrow(1, 3, 4)?.data(),
    )?;
    close(grads.parameters[0].as_ref().unwrap(), &dw)?;
    drop(tape);
    let old = gain.data();
    model.step_gradients(&[&gx], &[&dy], 1. / 128.)?;
    model.sync_to_cpu()?;
    for ((before, after), grad) in old.iter().zip(gain.data()).zip(dw) {
        assert!((after - before + grad / 128.).abs() < 2e-6);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn inline_multi_io_callback_has_device_custom_gradient() -> Result<()> {
    let gpu = Gpu::new()?;
    let slope = Tensor::full(&[], 1.25, DType::F32)?;
    slope.set_requires_grad(true)?;
    let mut cell =
        FlexSn::callback_core([0.125], [("slope", slope.clone())], |[x, y], [v], [a]| {
            let h = x.add(&v.scale(0.375)?)?.sub(y)?;
            let z = h.where_positive(&h.sin()?, &h.tanh()?)?;
            let spike = z.spike_with(|p| p.mul(a)?.sigmoid())?;
            let count = h.multi_level(3, Some((-0.5, 1.75)))?;
            let next = z.sub(&spike.detach())?;
            Ok(([spike, count], [next]))
        })?;
    cell.set_step_mode(StepMode::TimeLast);
    let x = input(&[2, 3, 2, 5])?;
    let y = cell.forward(&x)?;
    let dy = x.scale(-0.125)?;
    y.backward_with_grad(&dy.data())?;
    let model = cell.accelerate(&gpu)?;
    assert!(model.cpu_layers().is_empty());
    let grads = model.vjp(&[&gpu.upload(&x)?], &[&gpu.upload(&dy)?])?;
    close(&grads.outputs[0], &y.data())?;
    close(grads.inputs[0].as_ref().unwrap(), &x.grad().unwrap())?;
    close(
        grads.parameters[0].as_ref().unwrap(),
        &slope.grad().unwrap(),
    )?;
    Ok(())
}
