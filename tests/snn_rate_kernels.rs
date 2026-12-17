use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Module, StepMode},
    no_grad,
    snn::{Neuron, NeuronConfig, Reset, SpikingLayer, spike_ops::PackedSpikes},
};

#[test]
fn rate_kernel_preserves_higher_order_derivatives_and_state_validation() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..66).map(|i| (i * 11 % 31) as f64 / 17. - 0.21).collect(),
            [3, 11, 2],
            dtype,
        )?
        .transpose(0, 2)?;
        x.set_requires_grad(true)?;
        let mut net = SpikingLayer::rate(Neuron::parametric_lif(
            2.5,
            true,
            NeuronConfig {
                threshold: 0.63,
                reset: Reset::Hard(-0.2),
                ..Default::default()
            },
            dtype,
        )?);
        let mut params = net.parameters();
        params.push(x.clone());
        let derivatives = |y: Tensor| -> Result<(Vec<f64>, Vec<f64>)> {
            let mut first = y.data();
            let mut second = Vec::new();
            let loss = y.square()?.sum()?;
            let g = loss.gradients(&params, None, true)?;
            for v in &g {
                first.extend(v.data());
                second.extend(
                    v.sum()?
                        .gradients(&params, None, false)?
                        .iter()
                        .flat_map(Tensor::data),
                );
            }
            Ok((first, second))
        };
        let (direct, hvp) = derivatives(net.forward(&x)?)?;
        net.set_step_mode(StepMode::TimeMajor);
        let (reference, reference_hvp) = derivatives(net.forward(&x.transpose(0, 1)?)?)?;
        assert_eq!(direct, reference);
        assert_eq!(hvp.len(), reference_hvp.len());
        // Scaling before expanding the seed changes the final rounding of the HVP.
        let tol = if dtype == DType::F32 { 2e-7 } else { 2e-14 };
        for (x, y) in hvp.iter().zip(&reference_hvp) {
            assert!((x - y).abs() <= tol * (1. + y.abs()), "{x} vs {y}");
        }
        let invalid = Tensor::new_with_dtype(vec![1., f64::NAN, 0., 0.], [2, 2, 1], dtype)?;
        net.set_step_mode(StepMode::BatchFirst);
        assert!(net.forward(&invalid).is_err());
        assert!(no_grad(|| net.forward(&invalid)).is_err());
    }
    Ok(())
}

#[test]
fn large_rate_gradients_match_the_same_reduction_order_at_different_thread_counts() -> Result<()> {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            cpu::set_num_threads(self.0).unwrap();
        }
    }
    let _restore = Restore(cpu::num_threads());
    let x = Tensor::from_f32_values(
        (0..33 * 31 * 257)
            .map(|i| (i * 11 % 31) as f32 / 17. - 0.21)
            .collect(),
        vec![33, 31, 257],
    )?;
    x.set_requires_grad(true)?;
    for decay_input in [false, true] {
        let net = SpikingLayer::rate(Neuron::parametric_lif(
            2.5,
            decay_input,
            NeuronConfig::default(),
            DType::F32,
        )?);
        let run = |threads| -> Result<Vec<Vec<f64>>> {
            cpu::set_num_threads(threads)?;
            x.zero_grad();
            let weight = net.parameters().remove(0);
            weight.zero_grad();
            let y = net.forward(&x)?;
            assert_eq!(y.data(), no_grad(|| net.forward(&x))?.data());
            y.square()?.sum()?.backward()?;
            Ok(vec![y.data(), x.grad().unwrap(), weight.grad().unwrap()])
        };
        assert_eq!(run(1)?, run(4)?);
    }
    let mut invalid = vec![0f32; x.numel()];
    *invalid.last_mut().unwrap() = f32::NAN;
    let bad = Tensor::from_f32_values(invalid, x.shape())?;
    let net = SpikingLayer::rate(Neuron::integrate_and_fire(NeuronConfig::default())?);
    assert!(no_grad(|| net.forward(&bad)).is_err());
    Ok(())
}

#[test]
fn borrowed_kernels_validate_dtype_shape_and_sparse_nonfinite_fallback() -> Result<()> {
    let x = Tensor::from_f32_values(vec![1., 0., 0., 1.], vec![2, 2])?;
    let y = Tensor::from_bool(vec![true], [1])?;
    assert!(y.cpu_read(|_| (), |_| ()).is_err());
    assert!(
        Tensor::operation_f32_with_graph(vec![0.], vec![2], vec![], |_| Ok(vec![]), |_| Ok(vec![]))
            .is_err()
    );
    let w = Tensor::from_f32_values(vec![1., f32::INFINITY, 2., 4.], vec![2, 2])?;
    let result = PackedSpikes::pack(&x)?.linear(&w, None)?.data();
    assert!(result[0].is_nan());
    assert_eq!(result[1..], [2., f64::INFINITY, 4.]);
    Ok(())
}

#[test]
fn packed_narrow_projection_handles_byte_boundaries_and_bias() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..95).map(|i| f64::from(i % 3 == 2)).collect(),
            [5, 19],
            dtype,
        )?;
        let packed = PackedSpikes::pack(&x)?;
        let w = Tensor::new_with_dtype(
            (0..133).map(|i| (i as f64 - 40.) / 64.).collect(),
            [19, 7],
            dtype,
        )?
        .transpose(0, 1)?;
        let b = Tensor::full(&[7], -0.25, dtype)?;
        let actual = no_grad(|| packed.linear(&w, Some(&b)))?;
        let expected = xiyiml::func::linear(&x, &w, Some(&b))?;
        assert_eq!(actual.data(), expected.data());
    }
    Ok(())
}
