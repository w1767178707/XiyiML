use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    no_grad,
    snn::{Neuron, NeuronConfig, Reset, SpikingLayer},
};

#[test]
fn rate_reduction_matches_full_spikes_and_every_leaf_gradient() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for batch in [1, 3] {
            let x = Tensor::new_with_dtype(
                (0..batch * 7 * 11)
                    .map(|i| (i * 31 % 73) as f64 / 43. - 0.18)
                    .collect(),
                [batch, 7, 11],
                dtype,
            )?
            .narrow(2, 3, 5)?;
            x.set_requires_grad(true)?;
            let cfg = NeuronConfig {
                threshold: 0.77,
                reset: Reset::Hard(-0.11),
                ..Default::default()
            };
            let time = x.transpose(0, 1)?;
            let seed: Vec<_> = (0..batch * 5)
                .map(|i| (i * 47 % 19) as f64 / 17. - 0.5)
                .collect();
            for cell in [
                Neuron::integrate_and_fire(cfg)?,
                Neuron::lif(2.5, true, cfg)?,
                Neuron::parametric_lif(2.9, false, cfg, dtype)?,
                Neuron::parametric_lif(2.9, true, cfg, dtype)?,
                Neuron::parametric_if(1.25, cfg, dtype)?,
            ] {
                let mut leaves = cell.parameters();
                leaves.push(x.clone());
                let evaluate = |y: Tensor| -> Result<Vec<Vec<f64>>> {
                    for p in &leaves {
                        p.zero_grad();
                    }
                    y.backward_with_grad(&seed)?;
                    let mut result = vec![y.data()];
                    result.extend(leaves.iter().map(|p| p.grad().unwrap()));
                    Ok(result)
                };
                let reference = evaluate(
                    cell.multi_step_with_state(&time, None)?
                        .0
                        .mean_dim(0, false)?,
                )?;
                let mut rate = SpikingLayer::rate(cell);
                for (mode, input) in [
                    (StepMode::BatchFirst, x.clone()),
                    (StepMode::TimeMajor, time.clone()),
                    (StepMode::TimeLast, x.transpose(1, 2)?),
                ] {
                    rate.set_step_mode(mode);
                    assert_eq!(no_grad(|| rate.forward(&input))?.data(), reference[0]);
                    let y = rate.forward(&input)?;
                    assert_eq!(y.shape(), [batch, 5]);
                    assert_eq!(
                        evaluate(y)?,
                        reference,
                        "{mode:?}, {dtype:?}, batch {batch}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn one_batch_replay_keeps_parameter_mixed_partials() -> Result<()> {
    let x = Tensor::parameter(
        (0..42).map(|i| ((i * 7 % 31) as f64 - 3.) / 17.).collect(),
        [1, 7, 6],
    )?;
    let cell = Neuron::parametric_lif(2.33, true, NeuronConfig::default(), DType::F64)?;
    let mut leaves = cell.parameters();
    leaves.push(x.clone());
    let derivatives = |y: Tensor| -> Result<Vec<Vec<f64>>> {
        let first = y.square()?.sum()?.gradients(&leaves, None, true)?;
        let mut result: Vec<_> = first.iter().map(Tensor::data).collect();
        for g in first {
            result.extend(
                g.sum()?
                    .gradients(&leaves, None, false)?
                    .iter()
                    .map(Tensor::data),
            );
        }
        Ok(result)
    };
    let sequence = cell.multi_step_with_state(&x.transpose(0, 1)?, None)?.0;
    let expected = derivatives(sequence.mean_dim(0, false)?)?;
    let actual = derivatives(SpikingLayer::rate(cell).forward(&x)?)?;
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(&expected) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 1e-13 * (1. + b.abs()), "{a} vs {b}");
        }
    }
    Ok(())
}
