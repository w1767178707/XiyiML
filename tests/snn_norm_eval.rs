use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    no_grad,
    snn::normalization::{BatchNormThroughTime, TemporalEffectiveBatchNorm, TemporalNormConfig},
};

#[test]
fn direct_temporal_eval_preserves_graph_values_and_position() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new(
            (0..280).map(|i| (i as f64 * 0.31).sin()).collect(),
            [5, 4, 2, 7],
        )?
        .to_dtype(dtype)?;
        for affine in [true, false] {
            let cfg = TemporalNormConfig {
                affine,
                ..Default::default()
            };
            let mut te = TemporalEffectiveBatchNorm::with_config(4, 2, cfg)?;
            let mut bt = BatchNormThroughTime::with_config(4, 2, cfg)?;
            te.scale.assign(&[0.4, -0.3, 0., 1.3])?;
            for layer in [&mut te as &mut dyn Module, &mut bt] {
                layer.to_dtype(dtype)?;
                no_grad(|| layer.forward(&x))?;
                layer.eval();
                for input in [&x, &x.narrow(3, 1, 5)?] {
                    let reference = layer.forward(input)?;
                    let y = no_grad(|| layer.forward(input))?;
                    assert_eq!(y.dtype(), dtype);
                    assert!(!y.requires_grad());
                    assert_eq!(y.data(), reference.data());
                }
            }
            let tail = x.transpose(0, 1)?.narrow(0, 1, 3)?;
            let expected = bt.multi_step_at(&tail, 1)?;
            assert_eq!(
                no_grad(|| bt.multi_step_at(&tail, 1))?.data(),
                expected.data()
            );
            let bad = Tensor::full(&[1, 5, 2, 7], f64::INFINITY, dtype)?;
            assert!(no_grad(|| bt.multi_step(&bad)).is_err());
            assert_eq!(bt.position(), 0);
        }
    }
    Ok(())
}
