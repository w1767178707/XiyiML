use xiyiml::{DType, Result, Tensor, no_grad};

#[test]
fn f32_gates_preserve_rounding_on_strided_inputs_and_unrounded_slopes() -> Result<()> {
    let samples: Vec<_> = (-32768..=32768)
        .map(|i| i as f32 / 8192.)
        .cycle()
        .take(3 * 65537)
        .chain([
            -0.,
            f32::from_bits(1),
            -f32::MIN_POSITIVE,
            -4.,
            4.,
            2.,
            -2.,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ])
        .collect();
    let n = samples.len();
    let x = Tensor::from_f32_values(samples, vec![3, n / 3])?
        .transpose(0, 1)?
        .detach();
    x.set_requires_grad(true)?;
    let reference = x.to_dtype(DType::F64)?.detach();
    reference.set_requires_grad(true)?;
    for activate in [Tensor::sigmoid, Tensor::tanh] {
        x.zero_grad();
        reference.zero_grad();
        let y = activate(&x)?;
        let expected = activate(&reference)?;
        let plain = no_grad(|| activate(&x))?;
        for ((a, b), c) in y.data().into_iter().zip(plain.data()).zip(expected.data()) {
            assert_eq!(a.to_bits(), b.to_bits());
            assert!(a.is_nan() && c.is_nan() || (a as f32).to_bits() == (c as f32).to_bits());
        }
        let seed = vec![0.375; n];
        y.backward_with_grad(&seed)?;
        expected.backward_with_grad(&seed)?;
        for (a, b) in x.grad().unwrap().into_iter().zip(reference.grad().unwrap()) {
            assert!(a.is_nan() && b.is_nan() || (a - b).abs() < 2e-15);
        }
    }
    Ok(())
}

#[test]
fn softplus_handles_extreme_thresholds_and_subnormal_gradients() -> Result<()> {
    let x = Tensor::parameter(vec![800., -710.], vec![2])?;
    let y = x.softplus(1., 1000.)?;
    assert_eq!(y.data()[0], 800.);
    assert!(y.data()[1] > 0.);
    y.backward_with_grad(&[1., 1.])?;
    assert_eq!(x.grad().unwrap(), vec![1., y.data()[1]]);
    Ok(())
}

#[test]
fn softplus_graph_and_numeric_vjp_use_the_same_threshold_test() -> Result<()> {
    let x = Tensor::full(&[], 1., DType::F32)?;
    x.set_requires_grad(true)?;
    // beta*x is greater than the threshold, but both round to 1 in F32.
    let y = x.softplus(1. + 1e-8, 1.)?;
    assert_eq!(y.data(), vec![1.]);
    let grad = y.gradients(std::slice::from_ref(&x), None, true)?;
    y.backward()?;
    assert_eq!(grad[0].data(), vec![1.]);
    assert_eq!(grad[0].data(), x.grad().unwrap());
    Ok(())
}
