use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    snn::flex::{FlexSn, flex_if, flex_read, flex_repeat, flex_while, flex_write},
};
use xiyiml_gpu::{Gpu, GpuTensor, GraphDirection};

fn close(actual: &GpuTensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape());
    for (index, (a, b)) in actual
        .to_cpu()?
        .data()
        .into_iter()
        .zip(expected.data())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 7e-5 * (1. + b.abs()),
            "index {index}: {a} vs {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn device_branches_and_runtime_trip_counts_preserve_bptt_and_hvp() -> Result<()> {
    let gpu = Gpu::new()?;
    let gain = Tensor::full(&[], 0.5, DType::F32)?;
    gain.set_requires_grad(true)?;
    let cell = FlexSn::callback_core(
        [0.125, -0.125],
        [("gain", gain.clone())],
        |[x, n], [v, a], [g]| {
            let branch = flex_if(
                &x.gt(a)?,
                [v.add(x)?, a.scale(0.5)?],
                [v.sub(x)?, a.scale(0.25)?],
            )?;
            let next = flex_repeat(branch, n, 3, |_, [h, a]| {
                Ok([h.mul(g)?.add(a)?, a.scale(0.5)?.add(x)?])
            })?;
            let [u, b] = flex_while(
                next,
                2,
                |i, [h, b]| h.gt(&b.add_scalar(if i == 0 { 0.5 } else { -0.5 })?),
                |_, [h, b]| Ok([h.scale(0.5)?, b.add_scalar(0.25)?]),
            )?;
            Ok(([u.add(&b)?], [u, b]))
        },
    )?;
    let model = gpu.accelerate(&cell)?;
    assert!(model.cpu_layers().is_empty() && model.supports_training());
    for (length, width) in [(3, 2), (7, 3)] {
        let values = (0..2 * length * width)
            .flat_map(|i| [((i * 5 + 3) % 11) as f32 / 8. - 0.625, (i % 6) as f32 - 1.])
            .collect();
        let x = Tensor::from_f32_values(values, vec![2, length, width, 2])?;
        x.set_requires_grad(true)?;
        let vars = [x.clone(), gain.clone()];
        let y = cell.forward(&x)?;
        let dy = Tensor::full(&y.shape(), 0.125, DType::F32)?;
        let first = y.mul(&dy)?.sum()?.gradients(&vars, None, true)?;
        let dw = Tensor::full(&[], 0.25, DType::F32)?;
        let hv = first[1].mul(&dw)?.gradients(&vars, None, false)?;
        let mut tape = model.spike_tape()?;
        let x = gpu.upload(&x)?;
        let dy = gpu.upload(&dy)?;
        let dw = gpu.upload(&dw)?;
        let chunks = [(0, 1), (1, length - 1)];
        let mut predictions = vec![];
        let mut seeds = vec![];
        let start = gpu.transfer_stats();
        for (i, n) in chunks {
            predictions.push(tape.forward(&x.narrow(1, i, n)?)?);
            seeds.push(dy.narrow(1, i, n)?);
        }
        let refs = [&seeds[0], &seeds[1]];
        let direction = GraphDirection {
            inputs: &[],
            parameters: &[Some(&dw)],
        };
        let products = tape.hessian_vector_product(&refs, &[], &[], &direction, &[])?;
        let grads = tape.backward(&refs, &[])?;
        let transfers = gpu.transfer_stats().since(start);
        assert_eq!(
            (
                transfers.uploaded_bytes,
                transfers.downloaded_bytes,
                transfers.waits
            ),
            (0, 0, 0)
        );
        for (j, (i, n)) in chunks.into_iter().enumerate() {
            close(&predictions[j], &y.narrow(1, i, n)?)?;
            close(
                grads.inputs[j].as_ref().unwrap(),
                &first[0].narrow(1, i, n)?,
            )?;
            close(
                products.inputs[j].as_ref().unwrap(),
                &hv[0].narrow(1, i, n)?,
            )?;
        }
        close(grads.parameters[0].as_ref().unwrap(), &first[1])?;
        close(products.parameters[0].as_ref().unwrap(), &hv[1])?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn indexed_feedback_uses_independent_device_lanes() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = FlexSn::callback_core([-2., 2.], [], |[x, r, w], slots, []| {
        Ok(([flex_read(slots, r, &x.neg()?)?], flex_write(slots, w, x)?))
    })?;
    let model = gpu.accelerate(&cell)?;
    let x = Tensor::from_f32_values(
        (0..30)
            .flat_map(|i| {
                [
                    0.25 * (i + 1) as f32,
                    (i % 4) as f32 - 1.,
                    (i % 7) as f32 * 0.5 - 1.,
                ]
            })
            .collect(),
        vec![2, 5, 3, 3],
    )?;
    x.set_requires_grad(true)?;
    let y = cell.forward(&x)?;
    let seed = Tensor::full(&y.shape(), 0.25, DType::F32)?;
    let grad = y
        .mul(&seed)?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?;
    let result = model.vjp(&[&gpu.upload(&x)?], &[&gpu.upload(&seed)?])?;
    close(&result.outputs[0], &y)?;
    close(result.inputs[0].as_ref().unwrap(), &grad[0])
}
