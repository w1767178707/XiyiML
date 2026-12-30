use xiyiml::{
    Error, Result, Tensor,
    nn::Module,
    snn::flex::{FlexSn, flex_callback, flex_if, flex_read, flex_repeat, flex_while, flex_write},
};

flex_callback! {
    fn step(
        [x, counts]: [&Tensor; 2],
        [v, trace]: [&Tensor; 2],
        []: [&Tensor; 0],
    ) -> Result<([Tensor; 1], [Tensor; 2])> {
        let [a, b] = flex_if(&x.gt(v)?,
            [x.add(v)?, trace.add(x)?], [x.sub(v)?, trace.sub(x)?])?;
        let [a, b] = flex_repeat([a, b], counts, 3, |_, [a, b]| {
            Ok([a.scale(0.5)?.add(b)?, b.scale(0.25)?])
        })?;
        Ok(([a.add(&b)?], [a, b]))
    }
}

#[test]
fn per_lane_counts_and_branches_match_scalar_reference() -> Result<()> {
    let direct = FlexSn::from_core([0., 0.], [], step)?;
    let recorded = FlexSn::callback_core([0., 0.], [], step)?;
    let mut state = [[0.; 2]; 3];
    let mut rows = vec![];
    let mut expected = vec![];
    for frame in [
        [(-1., -1), (0., 0), (1., 1)],
        [(1., 3), (0.5, 2), (-1., 8)],
        [(0., 2), (0., 1), (2., 0)],
    ] {
        for (slot, (x, n)) in state.iter_mut().zip(frame) {
            rows.extend([x, n as f64]);
            let [v, trace] = *slot;
            let (mut a, mut b) = if x > v {
                (x + v, trace + x)
            } else {
                (x - v, trace - x)
            };
            for _ in 0..n.min(3) {
                (a, b) = (0.5 * a + b, 0.25 * b);
            }
            *slot = [a, b];
            expected.push(a + b);
        }
    }
    let x = Tensor::parameter(rows, [1, 3, 3, 2])?;
    let y = direct.forward(&x)?;
    let z = recorded.forward(&x)?;
    assert_eq!(y.data(), expected);
    assert_eq!(z.data(), expected);
    let grad = |a: &Tensor| a.sum()?.gradients(std::slice::from_ref(&x), None, false);
    let dx = grad(&z)?[0].data();
    assert_eq!(dx, grad(&y)?[0].data());
    assert!(dx.iter().skip(1).step_by(2).all(|&d| d == 0.));
    Ok(())
}

flex_callback! {
    fn until(x:&Tensor, []:[&Tensor;0], [cutoff]:[&Tensor;1]) -> Result<(Tensor,[Tensor;0])> {
        let [y] = flex_while(
            [x.clone()], 3,
            |i, [y]| y.gt(&cutoff.add_scalar([0.,1.,-1.][i])?),
            |_, [y]| Ok([y.scale(0.5)?]),
        )?;
        Ok((y,[]))
    }
}

#[test]
fn stopped_lanes_do_not_restart_when_predicate_becomes_true() -> Result<()> {
    let slots = [("cutoff", Tensor::scalar(1.))];
    let direct = FlexSn::new([], slots.clone(), until)?;
    let recorded = FlexSn::callback([], slots, until)?;
    let x = Tensor::parameter(vec![0.5, 1., 2., 4., 6.], [1, 1, 5])?;
    for y in [direct.forward(&x)?, recorded.forward(&x)?] {
        assert_eq!(y.data(), [0.5, 1., 1., 2., 0.75]);
        let dx = y.sum()?.gradients(std::slice::from_ref(&x), None, false)?;
        assert_eq!(dx[0].data(), [1., 1., 0.5, 0.5, 0.125]);
    }
    Ok(())
}

#[test]
fn recording_bounds_and_errors_are_explicit() -> Result<()> {
    let x = Tensor::scalar(3.);
    let [a] = flex_repeat([x.clone()], &x, 0, |_, _| unreachable!())?;
    let [b] = flex_while([x.clone()], 0, |_, _| unreachable!(), |_, _| unreachable!())?;
    assert_eq!((a.id(), b.id()), (x.id(), x.id()));
    assert!(flex_repeat([], &x, 3, |_, []| Ok([])).is_err());
    assert!(flex_repeat([x.clone()], &x, usize::MAX, |_, _| unreachable!()).is_err());
    let mut updates = 0;
    let cell = FlexSn::callback([], [], |x, [], []| {
        let [y] = flex_repeat([x.clone()], x, 3, |_, [v]| {
            updates += 1;
            Ok([v.add_scalar(1.)?])
        })?;
        Ok((y, []))
    })?;
    for length in [2, 7] {
        let y = cell.forward(&Tensor::new(vec![2.; length], [1, length])?)?;
        assert_eq!(y.data(), vec![4.; length]);
    }
    assert_eq!(updates, 3);
    let error = flex_while(
        [x.clone()],
        3,
        |_, [v]| v.gt(&x),
        |_, _| Err(Error::InvalidArgument("invalid update".into())),
    );
    assert!(matches!(error,Err(Error::InvalidArgument(msg)) if msg=="invalid update"));
    Ok(())
}

#[test]
fn local_buffer_routes_gradients_and_ignores_invalid_indices() -> Result<()> {
    let cell = FlexSn::callback_core([-2., 2.], [], |[x, r, w], slots, []| {
        Ok(([flex_read(slots, r, &x.neg()?)?], flex_write(slots, w, x)?))
    })?;
    let x = Tensor::parameter(
        vec![
            1., 0., 0., 3., 1., 1., 5., 0., 2., 7., 1., -1., 9., 1.5, 0.5, 11., 0., 1.,
        ],
        [1, 6, 3],
    )?;
    let y = cell.forward(&x)?;
    assert_eq!(y.data(), [-2., 2., 1., 3., -9., 1.]);
    y.sum()?.backward()?;
    assert_eq!(
        x.grad().unwrap(),
        [
            2., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 0.
        ]
    );
    let index = Tensor::new(vec![f64::NAN, f64::NEG_INFINITY, f64::INFINITY], [3])?;
    let old = Tensor::scalar(1.);
    let value = Tensor::scalar(2.);
    assert_eq!(flex_read([&old], &index, &value)?.data(), [2.; 3]);
    assert_eq!(flex_write([&old], &index, &value)?[0].data(), [1.; 3]);
    Ok(())
}
