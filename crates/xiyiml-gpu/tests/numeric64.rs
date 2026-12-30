use xiyiml::{Result, Tensor};
use xiyiml_gpu::{Activation64, Gpu, GpuTensor64};

fn tensor(gpu: &Gpu, data: &[f64]) -> Result<GpuTensor64> {
    gpu.upload_f64(&Tensor::new(data.to_vec(), vec![data.len()])?)
}

#[track_caller]
fn check(actual: &GpuTensor64, expected: &[f64]) -> Result<()> {
    let values = actual.to_cpu()?.data();
    assert_eq!(values.len(), expected.len());
    for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
        assert!(
            a == b
                || a.is_nan() && b.is_nan()
                || b.is_finite() && (a - b).abs() <= 1e-15 + 1e-12 * b.abs(),
            "item {i}, GPU {a} expected {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn dense_activation_tails_and_relu_seed() -> Result<()> {
    let gpu = Gpu::new()?;
    let slopes = [-1., -0., 0., 1., f64::NAN];
    for n in [127, 128, 129, 16_384, 16_385] {
        let data = (0..n).map(|i| slopes[i % slopes.len()]).collect::<Vec<_>>();
        let x = tensor(&gpu, &data)?;
        let seed = tensor(&gpu, &vec![2.; n])?;
        let y = x.activate(Activation64::Relu)?;
        let g = x.activation_vjp(Activation64::Relu, &seed)?;
        let expected = data
            .iter()
            .map(|&v| if v < 0. { 0. } else { v })
            .collect::<Vec<_>>();
        let grad = data
            .iter()
            .map(|&v| if v <= 0. { 0. } else { 2. })
            .collect::<Vec<_>>();
        check(&y, &expected)?;
        check(&g, &grad)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn finite_hyperbolic_extremes() -> Result<()> {
    let gpu = Gpu::new()?;
    let large = [-1.0e300_f64, -1.0e200, 1.0e158, 1.0e300];
    check(&tensor(&gpu, &large)?.asinh()?, &large.map(f64::asinh))?;
    let positive = [f64::MAX, 1.0e300, 1. + f64::EPSILON];
    check(
        &tensor(&gpu, &positive)?.acosh()?,
        &positive.map(f64::acosh),
    )?;
    let t = [710_f64, -710.2];
    let x = tensor(&gpu, &t)?;
    check(&x.sinh()?, &t.map(f64::sinh))?;
    check(&x.cosh()?, &t.map(f64::cosh))?;
    let u = [f64::MIN_POSITIVE, f64::from_bits(1), f64::MAX];
    check(&tensor(&gpu, &u)?.log()?, &u.map(f64::ln))?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn special_values_match_cuda() -> Result<()> {
    let (p, n, q) = (f64::INFINITY, f64::NEG_INFINITY, f64::NAN);
    let gpu = Gpu::new()?;
    let nan = tensor(&gpu, &[q])?;
    let one = tensor(&gpu, &[1.])?;
    for (op, slope) in [
        (Activation64::Relu6, 1.),
        (Activation64::Hardtanh { min: -1., max: 1. }, 1.),
        (Activation64::Hardsigmoid, 0.),
        (Activation64::Hardswish, 1.),
    ] {
        check(&nan.activate(op)?, &[q])?;
        check(&nan.activation_vjp(op, &one)?, &[slope])?;
    }
    let a = tensor(&gpu, &[n, p, p, n, q, 1., n])?;
    let b = tensor(&gpu, &[n, p, n, p, 1., q, q])?;
    check(&a.logaddexp(&b)?, &[n, p, p, p, q, q, q])?;
    check(&a.logaddexp2(&b)?, &[n, p, p, p, q, q, q])?;
    check(&a.hypot(&b)?, &[p, p, p, p, q, q, p])?;
    check(&a.minimum(&b)?, &[n, p, n, n, q, q, q])?;
    check(&a.maximum(&b)?, &[n, p, p, p, q, q, q])?;
    let pi = std::f64::consts::FRAC_PI_4;
    check(&a.atan2(&b)?, &[-3. * pi, pi, 3. * pi, -pi, q, q, q])?;
    let v = tensor(&gpu, &[n, n, 1., 2., p, p, n, 0., 1., q, 1., 2.])?.reshape(&[3, 4])?;
    check(
        &v.logcumsumexp(1)?,
        &[n, n, 1., 2.3132616875182226, p, p, p, p, 1., q, q, q],
    )?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn permuted_and_broadcast_indices_remain_usable() -> Result<()> {
    let gpu = Gpu::new()?;
    let ids = gpu.tokens_f64(&Tensor::from_i64(vec![1, 0, 1, 1], vec![2, 2])?)?;
    let permuted = ids.permute(&[1, 0])?;
    let repeated = permuted.broadcast_to(&[2, 2, 2])?;
    let out = repeated.one_hot(None)?;
    assert_eq!(out.shape(), &[2, 2, 2, 2]);
    check(&out, &[0., 1., 0., 1., 1., 0., 0., 1.].repeat(2))?;
    assert!(repeated.one_hot(Some(1)).is_err());
    Ok(())
}
