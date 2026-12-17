use xiyiml::{
    Result, Tensor,
    nn::{FlowMethod as M, ForwardGraph, ScalarFlow},
};

#[test]
fn rk4_keeps_each_f32_rounding_and_the_discrete_vjp() -> Result<()> {
    let flow = ScalarFlow::new(M::Rk4, 0.13, 3, |y, u, t| u - y.sin() * 0.51 + t * 0.125)?;
    let input = |factor: f32| {
        Tensor::from_f32_values(
            (0..66).map(|i| (i as f32 - 31.) * factor).collect(),
            vec![2, 33],
        )
    };
    let x = input(0.049)?;
    let u = input(-0.029)?;
    let seed = input(0.033)?;
    x.set_requires_grad(true)?;
    u.set_requires_grad(true)?;
    let h = f64::from(flow.dt());
    let eval = |v: &Tensor, t: f64| -> Result<Tensor> {
        u.sub(&v.sin()?.scale(f64::from(0.51f32))?)?
            .add(&Tensor::full(&[], t, v.dtype())?.scale(0.125)?)
    };
    let mut reference = x.clone();
    for i in 0..flow.steps() {
        let t = f64::from(i) * h;
        let step = |k: &Tensor, dt: f64| reference.add(&k.scale(dt)?);
        let a = eval(&reference, t)?;
        let b = eval(&step(&a, h * 0.5)?, t + h * 0.5)?;
        let c = eval(&step(&b, h * 0.5)?, t + h * 0.5)?;
        let d = eval(&step(&c, h)?, t + h)?;
        reference = step(&a.add(&b.scale(2.)?)?.add(&c.scale(2.)?)?.add(&d)?, h / 6.)?;
    }
    let out = flow.forward(&x, &u)?;
    let infer = xiyiml::no_grad(|| flow.forward(&x, &u))?;
    assert_eq!(infer.data_f32_bits()?, reference.data_f32_bits()?);
    assert_eq!(out.data_f32_bits()?, reference.data_f32_bits()?);
    let parents = [x, u];
    for graph in [false, true] {
        let actual = out.gradients(&parents, Some(&seed), graph)?;
        let expected = reference.gradients(&parents, Some(&seed), graph)?;
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.data_f32_bits()?, b.data_f32_bits()?);
        }
    }
    Ok(())
}
#[test]
fn accuracy_and_discrete_gradients() -> Result<()> {
    for method in [M::Euler, M::Heun, M::Midpoint, M::Rk4, M::Update] {
        let f = ScalarFlow::new(method, 0.05, 8, |x, u, t| (u - x) * 0.7 + t.sin())?;
        let y = Tensor::new(vec![0.4, -0.3], vec![2])?;
        let drive = Tensor::new(vec![0.6], vec![1])?;
        y.set_requires_grad(true)?;
        drive.set_requires_grad(true)?;
        let z = f.forward(&y, &drive)?;
        z.backward_with_grad(&[1., 2.])?;
        let g = drive.grad().unwrap()[0];
        let eval = |d: f64| -> Result<f64> {
            let out = f.forward(&y, &Tensor::new(vec![d], vec![1])?)?.data();
            Ok(out[0] + 2. * out[1])
        };
        assert!((g - (eval(0.600001)? - eval(0.599999)?) / 2e-6).abs() < 1e-7);
    }
    let f = ScalarFlow::new(M::Rk4, 0.01, 100, |x, _, _| -x)?;
    assert!(
        (f.forward(&Tensor::scalar(1.), &Tensor::scalar(0.))?
            .item()?
            - (-1f64).exp())
        .abs()
            < 2e-8
    );
    Ok(())
}

#[test]
fn dynamic_stop_broadcast_and_errors() -> Result<()> {
    let f = ScalarFlow::new(M::Update, 1., 8, |x, u, _| x + u)?
        .while_positive(|x, _, t| (t - 4.).if_positive(1., -x))?;
    let initial = Tensor::new(vec![-2., -1., 1., -8.], vec![2, 2])?;
    let out = f.forward(&initial, &Tensor::new(vec![1., 2.], vec![2])?)?;
    assert_eq!(out.data(), [0., 1., 1., 0.]);
    let mut g = ForwardGraph::new();
    let x = g.input();
    let y = g.square(x)?;
    let b = g.neg(x)?;
    let mask = g.narrow(x, 1, 0, 1)?;
    g.where_positive(mask, y, b)?;
    assert_eq!(g.forward(&initial)?.data(), [2., 1., 1., 64.]);
    assert!(
        g.where_positive(mask, y, ForwardGraph::new().input())
            .is_err()
    );
    assert!(ScalarFlow::new(M::Rk4, 0., 3, |x, _, _| x).is_err());
    assert!(ScalarFlow::new(M::Euler, 1., 0, |x, _, _| x).is_err());
    assert!(ScalarFlow::new(M::Euler, 1., 1, |x, _, _| x + f32::NAN).is_err());
    Ok(())
}

#[test]
fn selected_branches_preserve_gradients() -> Result<()> {
    use xiyiml::DType;
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new(vec![-1., 0., 0.25, 1.25], vec![2, 2])?.to_dtype(dtype)?;
        let u = Tensor::new(vec![0.25, 0.5], vec![2])?.to_dtype(dtype)?;
        x.set_requires_grad(true)?;
        u.set_requires_grad(true)?;
        let f = ScalarFlow::new(M::Update, 1., 4, |y, u, _| {
            y.clone().if_positive(y.clone() + u.clone(), y - u)
        })?
        .while_positive(|y, _, _| -y + 0.75)?;
        let z = f.forward(&x, &u)?;
        assert_eq!(z.data(), [-2., -2., 0.75, 1.25]);
        let d = z.gradients(
            &[x.clone(), u.clone()],
            Some(&Tensor::full(&[2, 2], 1., dtype)?),
            false,
        )?;
        assert_eq!(d[0].data(), [1.; 4]);
        assert_eq!(d[1].data(), [-2., -4.]);
        let f = ScalarFlow::new(M::Update, 1., 4, |y, u, _| y + u)?
            .while_positive(|_, _, t| -t + 2.)?;
        let z = f.forward(&x, &u)?;
        assert_eq!(z.data(), [-0.5, 1., 0.75, 2.25]);
    }
    Ok(())
}
