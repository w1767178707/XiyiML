//! Recreate with python -B tools/generate_gpu_bilinear.py on a CUDA device.
use xiyiml::{
    DType, Result, Tensor,
    nn::{Bilinear, Module},
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu, ModelDirection};

fn fixture(case: &str, tag: &str, i: usize) -> Result<Tensor> {
    let key = format!("{case}.{tag}.{i}\t");
    let line = include_str!("fixtures/bilinear64.tsv")
        .lines()
        .find_map(|s| s.strip_prefix(&key))
        .unwrap();
    let (shape, values) = line.split_once('\t').unwrap();
    Tensor::new(
        values.split(',').map(|s| s.parse().unwrap()).collect(),
        shape
            .split(',')
            .map(|s| s.parse().unwrap())
            .collect::<Vec<_>>(),
    )
}

#[track_caller]
fn close(got: &Tensor, expected: &Tensor) {
    assert_eq!(got.dtype(), DType::F64);
    assert_eq!(got.shape(), expected.shape());
    for (a, b) in got.data().iter().zip(expected.data()) {
        assert!((a - b).abs() < 1e-11 * (1. + b.abs()), "{a} != {b}");
    }
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn unequal_width_bilinear_matches_cuda_through_mixed_hessian() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    for (name, bias) in [("outer", true), ("projected", true), ("vector", false)] {
        let count = 3 + usize::from(bias);
        let args = (0..count)
            .map(|i| fixture(name, "args", i))
            .collect::<Result<Vec<_>>>()?;
        let expected = fixture(name, "out", 0)?;
        let seed = fixture(name, "out", 1)?;
        let [out, a, b] = args[2].shape()[..] else {
            unreachable!()
        };
        let layer = Bilinear::new(a, b, out, bias, &mut Rng::new(12))?;
        layer.to_dtype(DType::F64)?;
        for (p, data) in layer.parameters().iter().zip(&args[2..]) {
            p.assign(&data.data())?;
        }
        let device = args
            .iter()
            .map(|x| gpu.upload_f64(x))
            .collect::<Result<Vec<_>>>()?;
        let dy = gpu.upload_f64(&seed)?;
        let left = &device[0];
        let right = &device[1];
        let w = &device[2];
        let offset = device.get(3);
        let before = gpu.transfer_stats();
        let y = left.bilinear(right, w, offset)?;
        let g = left.bilinear_vjp(right, w, offset, &dy)?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                stats.submissions,
                stats.uploaded_bytes,
                stats.downloaded_bytes,
                stats.waits
            ),
            (2, 0, 0, 0)
        );
        close(&y.to_cpu()?, &expected);
        assert_eq!(g.grad_bias.is_some(), bias);
        for (i, d) in [g.grad_left, g.grad_right, g.grad_weight]
            .into_iter()
            .chain(g.grad_bias)
            .enumerate()
        {
            close(&d.to_cpu()?, &fixture(name, "vjp", i)?);
        }
        assert!(left.bilinear(left, w, offset).is_err());
        assert!(left.bilinear_vjp(right, w, offset, w).is_err());
        assert!(Device::Gpu(&gpu).bind_f64(&layer).is_err());
        let mut runner = gpu.bind_bilinear_f64(&layer)?;
        let inputs = [&args[0], &args[1]];
        close(&runner.forward_multi(&inputs)?[0], &expected);
        assert!(runner.forward_multi(&[&args[0]]).is_err());
        let v = runner.vjp(&inputs, &[&seed])?;
        let direction = (0..count)
            .map(|i| fixture(name, "dir", i))
            .collect::<Result<Vec<_>>>()?;
        let directions = direction.iter().map(Some).collect::<Vec<_>>();
        let h = runner.mse_hessian_vector_product(
            &inputs,
            &ModelDirection {
                inputs: &directions[..2],
                parameters: &directions[2..],
            },
            &seed,
        )?;
        for (tag, d) in [("vjp", v), ("hvp", h)] {
            for (i, input) in d.inputs.iter().enumerate() {
                close(input.as_ref().unwrap(), &fixture(name, tag, i)?);
            }
            for (i, p) in layer.parameters().iter().enumerate() {
                close(
                    d.parameters[&p.id()].as_ref().unwrap(),
                    &fixture(name, tag, i + 2)?,
                );
            }
        }
        runner.step_gradients(&inputs, &[&seed], 0.125)?;
        runner.sync_to_cpu()?;
        for (i, p) in layer.parameters().iter().enumerate() {
            let grad = fixture(name, "vjp", i + 2)?;
            for ((a, b), g) in p.data().iter().zip(args[i + 2].data()).zip(grad.data()) {
                assert!((a - (b - 0.125 * g)).abs() < 1e-11);
            }
        }
    }
    Ok(())
}
