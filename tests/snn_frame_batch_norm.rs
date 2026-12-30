use xiyiml::{
    Result, Tensor,
    nn::{BatchNorm2d, Module},
    snn::layer::{FrameBatchNorm2d, SequenceSteps},
};

#[test]
fn explicit_dynamic_handle_keeps_fixed_layers_independent() -> Result<()> {
    let steps = SequenceSteps::new(2)?;
    let dynamic = FrameBatchNorm2d::dynamic(BatchNorm2d::new(3, 1e-5, 0.1)?, &steps);
    let fixed = FrameBatchNorm2d::new(BatchNorm2d::new(3, 1e-5, 0.1)?, 2)?;
    assert!(dynamic.is_dynamic());
    assert!(!fixed.is_dynamic());
    let x = Tensor::ones(&[2, 3, 3, 1, 1])?;
    assert!(dynamic.forward(&x).is_err());
    steps.set(3)?;
    dynamic.forward(&x)?;
    assert_eq!(dynamic.module.num_batches_tracked.data_i64()?, [3]);
    assert!(fixed.forward(&x).is_err());
    assert_eq!(fixed.module.num_batches_tracked.data_i64()?, [0]);
    Ok(())
}
