use xiyiml::{
    Result, Tensor,
    nn::{AdaptivePoolNd, Flatten, InterpolationMode, Module, PoolConfig, PoolNd, interpolate},
};

#[test]
fn empty_spatial_axes_match_adaptive_pooling_semantics() -> Result<()> {
    let x = Tensor::zeros(&[1, 1, 0, 3])?;
    x.set_requires_grad(true)?;
    assert!(AdaptivePoolNd::new([1, 1], true)?.forward(&x).is_err());
    assert!(AdaptivePoolNd::new([1, 2], false)?.forward(&x).is_err());
    let average = AdaptivePoolNd::new([1, 1], false)?.forward(&x)?;
    assert!(average.item()?.is_nan());
    average.backward()?;
    assert!(x.grad().unwrap().is_empty());
    Ok(())
}

#[test]
fn empty_batches_avoid_unrepresentable_spatial_products() -> Result<()> {
    let x = Tensor::zeros(&[0, 1, usize::MAX, 2])?;
    x.set_requires_grad(true)?;
    let (y, indices) = PoolNd::max(PoolConfig::new([1, 1]))?.forward_with_indices(&x)?;
    assert_eq!(y.shape(), x.shape());
    assert!(indices.is_empty());
    y.backward_with_grad(&[])?;
    assert!(x.grad().unwrap().is_empty());
    assert_eq!(
        AdaptivePoolNd::new([1, 1], true)?.forward(&x)?.shape(),
        [0, 1, 1, 1]
    );
    assert_eq!(
        interpolate(&x, &[1, 1], InterpolationMode::Nearest, false)?.shape(),
        [0, 1, 1, 1]
    );
    assert!(Flatten::default().forward(&x).is_err());
    assert_eq!(
        Flatten::new(0)
            .forward(&Tensor::zeros(&[usize::MAX, 2, 0])?)?
            .shape(),
        [0]
    );
    Ok(())
}
