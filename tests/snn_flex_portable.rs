use xiyiml::{
    Result, Tensor,
    nn::Module,
    snn::{SpikingLayer, Surrogate, flex::FlexSn},
};

#[test]
fn generic_rust_step_matches_scalar_execution_and_finite_differences() -> Result<()> {
    use xiyiml::snn::flex::FlexValue;
    fn adaptive<V: FlexValue>(x: V, v: V) -> (V, [V; 1]) {
        let drive = x + v * 0.375;
        let gain = (drive.abs() + 1.).ln().sqrt().atan();
        let next = drive.where_positive(gain + drive.sin() / 4., drive.cos() - 1.);
        let y = next.maximum(drive).minimum(x.softplus()).clamp(-0.9, 0.7);
        (y, [next])
    }
    let cell = FlexSn::portable([0.125], [], |x, [v], []| adaptive(x, v))?;
    let sample = [0.1, -0.3, 0.2, 0.5, -0.75];
    let scalar = |xs: [f64; 5]| {
        let mut state = 0.125;
        xs.map(|x| {
            let (y, [h]) = adaptive(x, state);
            state = h;
            y
        })
    };
    let x = Tensor::parameter(sample.to_vec(), [1, 5])?;
    let y = cell.forward(&x)?;
    for (a, b) in y.data().into_iter().zip(scalar(sample)) {
        assert!((a - b).abs() < 1e-10);
    }
    y.sum()?.backward()?;
    for (i, gradient) in x.grad().unwrap().into_iter().enumerate() {
        let mut hi = sample;
        let mut lo = sample;
        hi[i] += 1e-6;
        lo[i] -= 1e-6;
        let numerical = (scalar(hi).iter().sum::<f64>() - scalar(lo).iter().sum::<f64>()) / 2e-6;
        assert!((gradient - numerical).abs() < 1e-6);
    }
    assert!(FlexSn::portable([], [], |x, [], []| (x.clamp(1., -1.), [])).is_err());
    assert!(FlexSn::portable([], [], |x, [], []| (x / 0., [])).is_err());
    Ok(())
}

#[test]
fn typed_step_matches_explicit_trace_and_chunked_gradients() -> Result<()> {
    let decay = Tensor::parameter(vec![0.5], [])?;
    let cell = FlexSn::portable(
        [0., 0.],
        [
            ("decay", decay.clone()),
            ("threshold", Tensor::new(vec![1.], vec![])?),
        ],
        |x, [v, a], [decay, threshold]| {
            let drive = x + v * decay;
            let spike = (drive - (threshold + a)).spike(Surrogate::Sigmoid { alpha: 4. });
            (spike, [drive - spike, a * 0.5 + spike * 0.25])
        },
    )?;
    assert_eq!(cell.named_parameters()[0].0, "decay");
    assert_eq!(cell.named_buffers()[0].0, "threshold");
    let x = Tensor::parameter(vec![1., 1., 0.5, 1., 0.75], [5, 1])?;
    let (y, h) = cell.multi_step_trace(&x, None)?;
    assert_eq!(y.data(), [1., 0., 0., 1., 0.]);
    assert_eq!(h[0].data(), [0., 1., 1., 0.5, 1.]);
    assert_eq!(h[1].data(), [0.25, 0.125, 0.0625, 0.28125, 0.140625]);
    let (first, states) = cell.multi_step_with_state(&x.narrow(0, 0, 2)?, None)?;
    let (last, _) = cell.multi_step_with_state(&x.narrow(0, 2, 3)?, Some(&states))?;
    let joined = Tensor::concat(&[first, last], 0)?;
    assert_eq!(joined.data(), y.data());
    joined.sum()?.backward()?;
    assert!(x.grad().unwrap()[0].abs() > 1e-4);
    assert!(decay.grad().unwrap()[0].abs() > 1e-4);
    assert!(cell.multi_step_with_state(&x, Some(&states[..1])).is_err());
    let layer = SpikingLayer::sequence(cell).streaming()?;
    let x = x.transpose(0, 1)?;
    let first = layer.forward(&x.narrow(1, 0, 2)?)?;
    let rest = layer.forward(&x.narrow(1, 2, 3)?)?;
    assert_eq!(Tensor::concat(&[first, rest], 1)?.data(), y.data());
    Ok(())
}

#[test]
fn typed_core_channels_and_validation() -> Result<()> {
    let cell = FlexSn::portable_core([1.], [], |[x, y], [h], []| {
        let v = x + h * y;
        ([v, x - y], [v])
    })?;
    let x = Tensor::parameter(vec![1., 2., 3., 4.], [1, 2, 2])?;
    let y = cell.forward(&x)?;
    assert_eq!(y.data(), [3., -1., 15., -1.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [6., 4., 2., 2.]);
    assert!(FlexSn::portable([], [], |x, [], []| (x * f64::NAN, [])).is_err());
    assert!(
        FlexSn::portable([], [], |x, [], []| (
            x.spike(Surrogate::Sigmoid { alpha: -1. }),
            []
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn portable_primitive_uses_the_exact_hard_value_and_custom_derivative() -> Result<()> {
    let layer = FlexSn::portable([], [], |x, [], []| (x.spike_with(|v| v * 0.125), []))?;
    let x = Tensor::parameter(vec![-1., 0., 2.], [1, 3, 1])?;
    let y = layer.forward(&x)?;
    assert_eq!(y.data(), [0., 1., 1.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0.125; 3]);
    Ok(())
}

#[test]
fn multi_level_portable_uses_even_ties_and_closed_surrogate_window() -> Result<()> {
    let cell = FlexSn::portable([], [], |x, [], []| {
        ((x / 2.).multi_level(4, Some((-0.5, 2.5))), [])
    })?;
    let x = Tensor::parameter(vec![-2., -1., 1., 3., 5., 7., 11.], [1, 7])?;
    let counts = cell.forward(&x)?;
    assert_eq!(counts.data(), [0., 0., 0., 2., 2., 4., 4.]);
    counts.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0., 0.5, 0.5, 0.5, 0.5, 0., 0.]);
    for (maximum, window) in [(0, None), (3, Some((1., 0.))), (3, Some((0., f64::NAN)))] {
        assert!(
            FlexSn::portable([], [], |x, [], []| (x.multi_level(maximum, window), [])).is_err()
        );
    }
    Ok(())
}
