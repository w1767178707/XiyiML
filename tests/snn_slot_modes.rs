use xiyiml::{
    Result, Tensor,
    nn::Module,
    snn::{
        functional::SpikeCoding,
        layer::{SpikeCountToBinary, TemporalBinSum},
    },
};

#[test]
fn slot_layers_default_to_identity_and_keep_explicit_operators() -> Result<()> {
    let mut expand = SpikeCountToBinary::new(3)?;
    let mut reduce = TemporalBinSum::new(3)?;
    assert!(SpikeCountToBinary::new(0).is_err());
    let counts = Tensor::parameter(vec![1., 2.], [2, 1, 1])?;
    let events = Tensor::parameter(vec![1., 0., 0., 1., 1., 0.], [6, 1, 1])?;
    assert!(expand.is_training() && reduce.is_training());
    assert_eq!(expand.forward(&counts)?.data(), counts.data());
    assert_eq!(reduce.forward(&events)?.data(), events.data());
    expand.forward(&counts)?.backward_with_grad(&[1., 2.])?;
    assert_eq!(counts.grad().unwrap(), vec![1., 2.]);
    counts.zero_grad();
    expand.eval();
    reduce.eval();
    assert!(expand.forward(&Tensor::zeros(&[2])?).is_err());
    assert_eq!(expand.forward(&counts)?.data(), events.data());
    assert_eq!(reduce.forward(&events)?.data(), counts.data());
    expand
        .forward(&counts)?
        .backward_with_grad(&[1., 2., 3., 4., 5., 6.])?;
    assert_eq!(counts.grad().unwrap(), vec![2., 5.]);
    expand.train();
    reduce.train();
    assert_eq!(
        expand.always_convert(true).forward(&counts)?.data(),
        events.data()
    );
    assert_eq!(
        reduce.always_convert(true).forward(&events)?.data(),
        counts.data()
    );
    assert_eq!(
        SpikeCoding::ToBinary { slots: 3 }.forward(&counts)?.data(),
        events.data()
    );
    assert_eq!(
        SpikeCoding::BinSum { slots: 3 }.forward(&events)?.data(),
        counts.data()
    );
    Ok(())
}
