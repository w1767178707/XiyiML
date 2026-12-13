use xiyiml::{
    DType, Result, Tensor,
    func::functional_call,
    nn::{self, Module},
};

#[test]
fn global_means_preserve_order_strides_and_dtype() -> Result<()> {
    let pool = nn::AdaptiveAvgPool2d::new([1, 1])?;
    for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
        let x = Tensor::new_with_dtype(
            (0..90).map(|i| ((i * 23) % 43) as f64 / 9. - 2.1).collect(),
            [2, 3, 3, 5],
            dtype,
        )?;
        for x in [x.clone(), x.transpose(2, 3)?] {
            let values = x.data();
            let expected = Tensor::new_with_dtype(
                values
                    .as_chunks::<15>()
                    .0
                    .iter()
                    .map(|p| p.iter().sum::<f64>() / 15.)
                    .collect(),
                [2, 3, 1, 1],
                dtype,
            )?;
            let y = pool.forward(&x)?;
            assert_eq!(y.dtype(), dtype);
            assert_eq!(y.data(), expected.data());
            assert_eq!(
                functional_call(&pool, &Default::default(), &x, true)?.data(),
                expected.data()
            );
        }
    }
    Ok(())
}
#[test]
fn global_pool_has_correct_first_and_second_derivatives() -> Result<()> {
    for shape in [vec![2, 3, 8], vec![2, 3, 2, 4], vec![2, 3, 2, 2, 2]] {
        let pool = nn::AdaptivePoolNd::new(vec![1; shape.len() - 2], false)?;
        let x = Tensor::parameter((0..48).map(|n| n as f64).collect(), shape)?;
        let y = pool.forward(&x)?;
        let loss = y.square()?.sum()?;
        let dx = loss.gradients(std::slice::from_ref(&x), None, true)?;
        let d2 = dx[0]
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?;
        assert_eq!(d2[0].data(), vec![0.25; 48]);
        y.sum()?.backward()?;
        assert_eq!(x.grad().unwrap(), vec![0.125; 48]);
    }
    Ok(())
}
#[test]
fn fixed_pool_and_adaptive_pool_support_functional_execution() -> Result<()> {
    fn check(layer: impl Module, d: usize) -> Result<()> {
        let mut shape = vec![2, 1];
        shape.extend(vec![3; d]);
        let x = Tensor::new(
            (0..shape.iter().product::<usize>())
                .map(|i| i as f64)
                .collect(),
            shape,
        )?;
        assert_eq!(
            functional_call(&layer, &Default::default(), &x, true)?.data(),
            layer.forward(&x)?.data()
        );
        Ok(())
    }
    check(nn::MaxPool1d::new(nn::PoolConfig::new([2]))?, 1)?;
    check(nn::MaxPool3d::new(nn::PoolConfig::new([2; 3]))?, 3)?;
    check(nn::AvgPool1d::new(nn::PoolConfig::new([2]))?, 1)?;
    check(nn::AvgPool3d::new(nn::PoolConfig::new([2; 3]))?, 3)?;
    check(nn::AdaptiveMaxPool1d::new([2])?, 1)?;
    check(nn::AdaptiveMaxPool2d::new([2; 2])?, 2)?;
    check(nn::AdaptiveMaxPool3d::new([2; 3])?, 3)?;
    check(nn::AdaptiveAvgPool1d::new([2])?, 1)?;
    check(nn::AdaptiveAvgPool3d::new([2; 3])?, 3)?;
    Ok(())
}
