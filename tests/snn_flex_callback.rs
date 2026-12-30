use xiyiml::{
    DType, Error, Result, Tensor,
    nn::Module,
    snn::{
        Surrogate,
        flex::{FlexSn, FlexTensor, flex_callback},
    },
};

flex_callback! {
    fn adaptive(
        x: &Tensor,
        [voltage, trace]: [&Tensor; 2],
        [gain, threshold]: [&Tensor; 2],
    ) -> Result<(Tensor, [Tensor; 2])> {
        let h = x.add(&voltage.mul(gain)?)?;
        let margin = h.sub(&threshold.add(trace)?)?;
        let y = Surrogate::Sigmoid { alpha: 4. }.spike(&margin)?;
        let v = h.sub(&y)?;
        let a = trace.scale(0.5)?.add(&y.scale(0.25)?)?;
        Ok((y, [v, a]))
    }
}

#[test]
fn one_named_callback_matches_tensor_execution_and_gradients() -> Result<()> {
    let direct: fn(&Surrogate, &Tensor) -> Result<Tensor> = Surrogate::spike;
    assert_eq!(
        direct(&Surrogate::DeterministicPass, &Tensor::scalar(0.))?.item()?,
        1.
    );
    let gain = Tensor::parameter(vec![0.5], [])?;
    let threshold = Tensor::scalar(1.);
    let slots = [("gain", gain.clone()), ("threshold", threshold.clone())];
    let plain = FlexSn::new([0., 0.], slots.clone(), adaptive)?;
    let recorded = FlexSn::callback([0., 0.], slots, adaptive)?;
    assert_eq!(recorded.parameters()[0].id(), gain.id());
    assert_eq!(recorded.named_buffers()[0].1.id(), threshold.id());
    assert_eq!(recorded.program().trainable, [true, false]);
    for width in [1, 3] {
        let x = Tensor::parameter(
            (0..width * 7)
                .map(|v| ((v * 5 + 11) % 21) as f64 / 16.)
                .collect(),
            [7, width],
        )?;
        let initial = [
            Tensor::full(&[width], 0.125, DType::F64)?,
            Tensor::zeros(&[width])?,
        ];
        initial[0].set_requires_grad(true)?;
        let (y, h) = plain.multi_step_trace(&x, Some(&initial))?;
        let (output, states) = recorded.multi_step_trace(&x, Some(&initial))?;
        assert_eq!(output.data(), y.data());
        for (a, b) in h.iter().zip(&states) {
            assert_eq!(a.data(), b.data());
        }
        let grad = |y: &Tensor, h: &[Tensor]| -> Result<Vec<Tensor>> {
            y.sum()?.add(&h[0].sum()?.scale(0.125)?)?.gradients(
                &[x.clone(), initial[0].clone(), gain.clone()],
                None,
                true,
            )
        };
        let a = grad(&y, &h)?;
        let b = grad(&output, &states)?;
        for (da, db) in a.iter().zip(&b) {
            assert_eq!(da.data(), db.data());
        }
        threshold.assign(&[0.75])?;
    }
    Ok(())
}

fn gain<T: FlexTensor>(v: &T) -> Result<T> {
    v.abs()?.add_scalar(1.)?.log()?.sqrt()?.atan()
}

flex_callback! {
    fn channels(
        [x, y]: [&Tensor; 2],
        [v]: [&Tensor; 1],
        []: [&Tensor; 0],
    ) -> Result<([Tensor; 2], [Tensor; 1])> {
        let drive = x.add(&v.scale(0.25)?)?.sub(y)?;
        let z = Tensor::where_cond(&x.gt(y)?, &gain(&drive)?, &drive.sin()?)?;
        let spike = z.spike_with(|p| p.tanh()?.scale(0.5))?;
        let rate = z.multi_level(3, Some((-1., 1.)))?;
        let next = z.sub(&spike.detach())?;
        Ok(([spike, rate], [next]))
    }
}

#[test]
fn named_multi_input_custom_primitive_and_detach_match_direct_core() -> Result<()> {
    let plain = FlexSn::from_core([0.125], [], channels)?;
    let cell = FlexSn::callback_core([0.125], [], channels)?;
    let x = Tensor::parameter(vec![1., 0., 0., 0.25, 0.75, 0.25, -0.5, 0.5], [1, 4, 2])?;
    let a = plain.forward(&x)?;
    let b = cell.forward(&x)?;
    assert_eq!(a.data(), b.data());
    let dx = |y: &Tensor| y.sum()?.gradients(std::slice::from_ref(&x), None, false);
    assert_eq!(dx(&a)?[0].data(), dx(&b)?[0].data());
    Ok(())
}

#[test]
fn strict_comparisons_do_not_specialize_on_one_branch() -> Result<()> {
    use xiyiml::snn::flex::TensorSymbol;
    let model = FlexSn::callback_core([], [], |[x, y], [], []| {
        let selected = TensorSymbol::where_cond(&x.lt(y)?, &x.neg()?, y)?;
        Ok(([selected], []))
    })?;
    let x = Tensor::parameter(vec![1., 2., 1., 1., 2., 1.], [1, 3, 2])?;
    let output = model.forward(&x)?;
    assert_eq!(output.data(), [-1., 1., 1.]);
    output.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [-1., 0., 0., 1., 0., 1.]);
    Ok(())
}

#[test]
fn recording_runs_once_and_rejects_invalid_steps() -> Result<()> {
    let mut calls = 0;
    let mut saved = None;
    let cell = FlexSn::callback([], [], |x, [], []| {
        calls += 1;
        saved = Some(x.clone());
        let h = x.tanh()?.scale(0.5)?.add_scalar(1.)?;
        Ok((h.softplus(1., 20.)?, []))
    })?;
    for n in [1, 5] {
        cell.forward(&Tensor::zeros(&[2, n, 3])?)?;
    }
    assert_eq!(calls, 1);
    let other = saved.unwrap();
    assert!(FlexSn::callback([], [], |x, [], []| Ok((x.add(&other)?, []))).is_err());
    assert!(FlexSn::callback([], [], |_, [], []| Ok((other, []))).is_err());
    assert!(FlexSn::callback([], [], |x, [], []| Ok((x.scale(f64::NAN)?, []))).is_err());
    assert!(FlexSn::callback([], [], |x, [], []| Ok((x.softplus(2., 20.)?, []))).is_err());
    let err = FlexSn::callback([], [], |_, [], []| {
        Err(Error::InvalidArgument("bad configuration".into()))
    });
    assert!(matches!(err,Err(Error::InvalidArgument(msg)) if msg=="bad configuration"));
    Ok(())
}
