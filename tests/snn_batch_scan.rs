use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    no_grad,
    snn::{Neuron, NeuronConfig, Reset, SpikingLayer, Surrogate},
};

fn layer(kind: usize, rate: bool, reset: Reset, dtype: DType) -> Result<SpikingLayer> {
    let cfg = NeuronConfig {
        threshold: 0.7,
        reset,
        detach_reset: kind.is_multiple_of(2),
        surrogate: Surrogate::ATan { alpha: 2. },
    };
    let neuron = match kind {
        0 => Neuron::integrate_and_fire(cfg)?,
        1 => Neuron::lif(2.8, false, cfg)?,
        2 => Neuron::lif(2.8, true, cfg)?,
        3 => Neuron::parametric_lif(2.8, false, cfg, dtype)?,
        4 => Neuron::parametric_lif(2.8, true, cfg, dtype)?,
        _ => Neuron::parametric_if(1.2, cfg, dtype)?,
    };
    Ok(if rate {
        SpikingLayer::rate(neuron)
    } else {
        SpikingLayer::sequence(neuron)
    })
}

#[test]
fn direct_batch_first_matches_time_major_values_input_and_parameter_gradients() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let data = (0..168)
            .map(|x| ((x * 13) % 17) as f64 / 11. - 0.3)
            .collect();
        let input = Tensor::new_with_dtype(data, [3, 7, 8], dtype)?.narrow(2, 2, 4)?;
        input.set_requires_grad(true)?;
        for kind in 0..6 {
            for reset in [Reset::Soft, Reset::Hard(0.), Reset::Hard(-0.125)] {
                for rate in [false, true] {
                    let mut net = layer(kind, rate, reset, dtype)?;
                    let y = net.forward(&input)?;
                    assert_eq!(y.data(), no_grad(|| net.forward(&input))?.data());
                    net.set_step_mode(StepMode::TimeMajor);
                    let time = net.forward(&input.transpose(0, 1)?)?;
                    let expected = if rate { time } else { time.transpose(0, 1)? };
                    assert_eq!(y.data(), expected.data());
                    let mut args = net.parameters();
                    args.push(input.clone());
                    let grad = |a: &Tensor| a.square()?.sum()?.gradients(&args, None, false);
                    for (a, b) in grad(&y)?.iter().zip(grad(&expected)?) {
                        assert_eq!(a.data(), b.data(), "{kind} {reset:?} {dtype:?} rate={rate}")
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn batch_first_replay_preserves_higher_derivatives() -> Result<()> {
    let x = Tensor::parameter((0..24).map(|i| i as f64 / 31.).collect(), [2, 4, 3])?;
    let mut m = layer(3, false, Reset::Soft, DType::F64)?;
    let h = |y: &Tensor| -> Result<Vec<f64>> {
        let args = std::slice::from_ref(&x);
        let grad = y.sum()?.gradients(args, None, true)?;
        Ok(grad[0].sum()?.gradients(args, None, false)?[0].data())
    };
    let direct = h(&m.forward(&x)?)?;
    m.set_step_mode(StepMode::TimeMajor);
    let other = h(&m.forward(&x.transpose(0, 1)?)?)?;
    assert_eq!(direct, other);
    Ok(())
}

#[test]
fn recycled_destinations_respect_live_views_and_saved_tensors() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::full(&[4, 128, 128], 1., dtype)?;
        let layer = layer(0, false, Reset::Hard(0.), dtype)?;
        let spikes = no_grad(|| layer.forward(&x))?.narrow(1, 1, 2)?;
        x.set_requires_grad(true)?;
        let product = x.mul(&x)?;
        let loss = product.square()?.sum()?;
        drop(product);
        let view = no_grad(|| x.add(&x))?.narrow(0, 2, 1)?;
        no_grad(|| -> Result<()> {
            let zeros = Tensor::full(&x.shape(), 0., dtype)?;
            for _ in 0..3 {
                assert_eq!(layer.forward(&zeros)?.sum()?.item()?, 0.);
                assert_eq!(x.sub(&x)?.sum()?.item()?, 0.);
                let joined = Tensor::concat(&[zeros.narrow(0, 0, 2)?, x.narrow(0, 0, 2)?], 0)?;
                assert_eq!(joined.sum()?.item()?, 32768.);
            }
            Ok(())
        })?;
        assert!(spikes.data().iter().all(|&v| v == 1.));
        assert!(view.data().iter().all(|&v| v == 2.));
        loss.backward()?;
        assert!(x.grad().unwrap().iter().all(|&v| v == 4.));
    }
    Ok(())
}
