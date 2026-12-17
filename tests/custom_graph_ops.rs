use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, mamba3},
};

#[test]
fn graph_attention_snapshots_constant_masks_and_rejects_gradients() -> Result<()> {
    let mut g = ForwardGraph::new();
    let q = g.input();
    let x = Tensor::new(vec![1., 2., 4., 5.], [2, 2])?;
    let bias = Tensor::new(vec![0., f64::NEG_INFINITY], [1, 2])?;
    bias.set_requires_grad(true)?;
    assert!(
        g.scaled_dot_product_attention_masked(q, q, q, &bias, Default::default())
            .is_err()
    );
    assert!(g.operations().is_empty());
    bias.set_requires_grad(false)?;
    g.scaled_dot_product_attention_masked(q, q, q, &bias, Default::default())?;
    bias.assign(&[0., 0.])?;
    x.set_requires_grad(true)?;
    let y = g.forward(&x)?;
    assert_eq!(y.data(), [1., 2., 1., 2.]);
    y.backward_with_grad(&[1.; 4])?;
    assert_eq!(x.grad().unwrap(), [2., 2., 0., 0.]);
    Ok(())
}

#[test]
fn graph_reductions_compose_and_differentiate() -> Result<()> {
    let mut g = ForwardGraph::new();
    let a = g.cumsum(g.input(), 1)?;
    let b = g.std_dim(a, 1, 0, true)?;
    let c = g.var_dim(a, 1, 1, true)?;
    let d = g.add(b, c)?;
    let e = g.logsumexp(a, 1, true)?;
    let f = g.maximum(d, e)?;
    let h = g.log1p(f)?;
    g.expm1(h)?;
    let x = Tensor::new(vec![-1., 0., 2., 3., 1., -2., 2., -1.], vec![2, 2, 2])?;
    x.set_requires_grad(true)?;
    let y = g.forward(&x)?;
    let v = x.cumsum(1)?;
    let expected = v
        .std_dim(1, 0, true)?
        .add(&v.var_dim(1, 1, true)?)?
        .maximum(&v.logsumexp(1, true)?)?;
    for (a, b) in y.data().iter().zip(expected.data()) {
        assert!((a - b).abs() < 1e-12);
    }
    y.sum()?.backward()?;
    assert!(x.grad().unwrap().iter().all(|a| a.is_finite()));
    assert!(g.forward(&Tensor::new(vec![1., 2.], vec![2])?).is_err());
    Ok(())
}

#[test]
fn sign_preserves_dtype_and_zero_derivative() -> Result<()> {
    let x = Tensor::new(vec![-0., 0., -3., 2.], vec![4])?;
    x.set_requires_grad(true)?;
    let y = x.sign()?;
    assert_eq!(y.data(), [0., 0., -1., 1.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0.; 4]);
    let z = Tensor::from_i64(vec![i64::MIN, 0, i64::MAX], vec![3])?.sign()?;
    assert_eq!(z.dtype(), DType::I64);
    assert_eq!(z.data_i64()?, [-1, 0, 1]);
    Ok(())
}

#[test]
fn graph_mamba_operands_belong_to_one_graph() -> Result<()> {
    let mut g = ForwardGraph::new();
    let x = g.input();
    let other = ForwardGraph::new().input();
    assert!(g.mamba3_coefficients(x, x, other).is_err());
    assert!(g.mamba3_angles(x, x, Some(other)).is_err());
    assert!(g.mamba3_rotary(x, other, false).is_err());
    assert!(g.operations().is_empty());
    let dt = g.heavy_tail_activation(x)?;
    let a = g.neg(dt)?;
    g.mamba3_coefficients(a, dt, x)?;
    let input = Tensor::new(vec![0., -0.5, 0.5, 1.], vec![2, 2])?;
    let expected = mamba3::heavy_tail_activation(&input)?;
    assert_eq!(
        g.forward(&input)?.data(),
        mamba3::mamba3_coefficients(&expected.neg()?, &expected, &input)?.data()
    );
    Ok(())
}

#[test]
fn grouped_angular_velocity_matches_explicit_heads() -> Result<()> {
    let dt = Tensor::new((1..=12).map(|v| v as f64 / 13.).collect(), vec![1, 3, 4])?;
    let x = Tensor::new(vec![0.1, 0.2, 0.3, -0.4, 0.5, 0.6], vec![1, 3, 2, 1])?;
    x.set_requires_grad(true)?;
    let a = mamba3::mamba3_angles(&x, &dt, None)?;
    a.sum()?.backward()?;
    let dx = x.grad().unwrap();
    x.zero_grad();
    let v = x
        .unsqueeze(3)?
        .expand(&[1, 3, 2, 2, 1])?
        .reshape(&[1, 3, 4, 1])?;
    let b = mamba3::mamba3_angles(&v, &dt, None)?;
    b.sum()?.backward()?;
    assert_eq!(a.data(), b.data());
    for (u, v) in x.grad().unwrap().iter().zip(dx) {
        assert!((u - v).abs() < 1e-12);
    }
    assert!(mamba3::mamba3_angles(&x, &dt.narrow(2, 0, 3)?, None).is_err());
    Ok(())
}

#[test]
fn gated_graph_matches_functional_values_and_gradients() -> Result<()> {
    use xiyiml::nn::functional::{glu, softmin, tanhshrink};
    let mut g = ForwardGraph::new();
    let gates = g.glu(g.input(), -2)?;
    let y = g.tanhshrink(gates)?;
    g.softmin(y, -1)?;
    let data: Vec<_> = (0..48).map(|i| i as f64 * 0.1 - 2.).collect();
    let x = Tensor::parameter(data.clone(), [2, 6, 4])?;
    let reference = Tensor::parameter(data, [2, 6, 4])?;
    let out = g.forward(&x)?;
    let expected = softmin(&tanhshrink(&glu(&reference, -2)?)?, -1)?;
    assert_eq!(out.shape(), [2, 3, 4]);
    assert_eq!(out.data(), expected.data());
    let seed: Vec<_> = (0..24).map(|i| i as f64 - 4.).collect();
    out.backward_with_grad(&seed)?;
    expected.backward_with_grad(&seed)?;
    assert_eq!(x.grad().unwrap(), reference.grad().unwrap());
    assert!(g.forward(&Tensor::new(vec![1.; 12], [3, 4])?).is_err());
    Ok(())
}

#[test]
fn resampling_graph_reuses_axis_filters_and_preserves_gradient_order() -> Result<()> {
    use xiyiml::nn::InterpolationMode::{Area, Bicubic, Bilinear, NearestExact};
    let taps = Area.axis_weights(5, 2, false, false)?;
    assert_eq!(taps[0], vec![(0, 1. / 3.), (1, 1. / 3.), (2, 1. / 3.)]);
    assert_eq!(taps[1][0].0, 2);
    assert!(Bilinear.axis_weights(0, 2, true, false).is_err());
    assert!(NearestExact.axis_weights(5, 2, true, true).is_err());
    let x = Tensor::parameter((0..24).map(f64::from).collect(), [2, 3, 2, 2])?;
    let mut g = ForwardGraph::new();
    let h = g.interpolate(g.input(), &[3, 3], Bilinear, true)?;
    let y = g.forward(&x)?;
    for (n, plane) in y.data().as_chunks::<9>().0.iter().copied().enumerate() {
        let base = (n * 4) as f64;
        assert_eq!(
            plane,
            [
                base,
                base + 0.5,
                base + 1.,
                base + 1.,
                base + 1.5,
                base + 2.,
                base + 2.,
                base + 2.5,
                base + 3.
            ]
        );
    }
    let grad: Vec<_> = (0..6)
        .flat_map(|n| std::iter::repeat_n(n as f64, 9))
        .collect();
    y.backward_with_grad(&grad)?;
    for (n, plane) in x
        .grad()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .enumerate()
    {
        assert_eq!(plane, [n as f64 * 2.25; 4]);
    }
    g.interpolate_antialias(h, [2, 2], Bicubic, false)?;
    let y = g.forward(&x)?;
    assert_eq!(y.shape(), [2, 3, 2, 2]);
    assert_eq!(xiyiml::no_grad(|| g.forward(&x))?.data(), y.data());
    Ok(())
}
