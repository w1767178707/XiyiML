use super::*;
use std::ops::Deref;
use xiyiml::nn::functional as f;

macro_rules! pools {
    ($test:ident,$rank:literal,$avg:ident,$max:ident,$lp:ident,$unpool:ident,
     $adaptive_avg:ident,$adaptive_max:ident,$lp_layer:ident,$unpool_layer:ident,
     $adaptive_avg_layer:ident,$adaptive_max_layer:ident) => {
        #[test]
        fn $test() -> Result<()> {
            let shape = spatial_shape($rank, 2);
            let x = Tensor::from_slice(&[3., 4.], &shape)?;
            x.set_requires_grad(true)?;
            let mut kernel = [1; $rank];
            kernel[$rank - 1] = 2;
            let config = PoolConfig::new(kernel);
            let y = f::$avg(&x, config.clone())?;
            assert_eq!(y.item()?, 3.5);
            y.backward()?;
            assert_eq!(x.grad().unwrap(), [0.5, 0.5]);
            assert_eq!(f::$max(&x, config.clone())?.item()?, 4.);
            assert_eq!(f::$lp(&x, 2., config.clone())?.item()?, 5.);
            let lp = $lp_layer::new(2., config.clone())?;
            assert!(lp.parameters().is_empty());
            assert_eq!(lp.forward(&x)?.item()?, 5.);
            let average = $adaptive_avg_layer::new([1; $rank])?;
            let maximum = $adaptive_max_layer::new([1; $rank])?;
            assert!(average.parameters().is_empty() && maximum.parameters().is_empty());
            assert_eq!(average.forward(&x)?.item()?, 3.5);
            assert_eq!(maximum.forward(&x)?.item()?, 4.);
            let unbatched = x.squeeze(Some(0))?;
            assert_eq!(f::$adaptive_avg(&unbatched, [1; $rank])?.item()?, 3.5);
            assert_eq!(f::$adaptive_max(&unbatched, [1; $rank])?.item()?, 4.);
            for (layer, value) in [(&average as &dyn Module, 3.5), (&maximum, 4.), (&lp, 5.)] {
                let y = layer.forward(&unbatched)?;
                assert_eq!(y.shape(), [1; $rank + 1]);
                assert_eq!(y.item()?, value);
            }
            let indices = Tensor::from_i64(vec![1], y.shape())?;
            let layer = $unpool_layer::new(config.clone())?;
            assert_eq!(layer.forward(&y, &[1], None)?.data(), [0., 3.5]);
            assert_eq!(
                layer.forward_with_index_tensor(&y, &indices, None)?.data(),
                [0., 3.5]
            );
            assert_eq!(f::$unpool(&y, &indices, config, None)?.data(), [0., 3.5]);
            assert!(layer.forward(&y, &[2], None).is_err());
            Ok(())
        }
    };
}
pools!(
    pool1d,
    1,
    avg_pool1d,
    max_pool1d,
    lp_pool1d,
    max_unpool1d,
    adaptive_avg_pool1d,
    adaptive_max_pool1d,
    LpPool1d,
    MaxUnpool1d,
    AdaptiveAvgPool1d,
    AdaptiveMaxPool1d
);
pools!(
    pool2d,
    2,
    avg_pool2d,
    max_pool2d,
    lp_pool2d,
    max_unpool2d,
    adaptive_avg_pool2d,
    adaptive_max_pool2d,
    LpPool2d,
    MaxUnpool2d,
    AdaptiveAvgPool2d,
    AdaptiveMaxPool2d
);
pools!(
    pool3d,
    3,
    avg_pool3d,
    max_pool3d,
    lp_pool3d,
    max_unpool3d,
    adaptive_avg_pool3d,
    adaptive_max_pool3d,
    LpPool3d,
    MaxUnpool3d,
    AdaptiveAvgPool3d,
    AdaptiveMaxPool3d
);

macro_rules! fixed_pool {
    ($test:ident,$avg:ident,$max:ident,$dim:literal) => {
        #[test]
        fn $test() -> Result<()> {
            let mut kernel = [1; $dim];
            kernel[$dim - 1] = 2;
            let config = PoolConfig::new(kernel);
            let x = Tensor::from_slice(&[4., 1., 1., 4.], &spatial_shape($dim, 4))?;
            let avg = $avg::new(config.clone())?;
            let max = $max::new(config)?;
            assert!(avg.parameters().is_empty() && max.parameters().is_empty());
            assert_eq!(avg.forward(&x)?.data(), [2.5, 2.5]);
            assert!(avg.forward_with_indices(&x).is_err());
            assert_eq!(max.forward(&x)?.data(), [4., 4.]);
            let (out, idx) = max.forward_with_indices(&x)?;
            assert_eq!(out.data(), [4., 4.]);
            assert_eq!(idx, [0, 3]);
            let mut shape = vec![1; $dim + 1];
            shape[0] = 2;
            shape[$dim] = 4;
            let channels = Tensor::parameter(vec![4., 1., 1., 4., 0., 8., 5., 2.], shape)?;
            let (out, idx) = max.forward_with_indices(&channels)?;
            assert_eq!(idx, [0, 3, 1, 2]);
            assert_eq!(out.data(), [4., 4., 8., 5.]);
            out.sum()?.backward()?;
            assert_eq!(channels.grad().unwrap(), [1., 0., 0., 1., 0., 1., 1., 0.]);
            assert_eq!(avg.forward(&channels)?.data(), [2.5, 2.5, 4., 3.5]);
            Ok(())
        }
    };
}
fixed_pool!(fixed1d, AvgPool1d, MaxPool1d, 1);
fixed_pool!(fixed3d, AvgPool3d, MaxPool3d, 3);

macro_rules! conv {
    ($test:ident,$dim:literal,$conv:ident,$trans:ident,$configured:ident,$layer:ident) => {
        #[test]
        fn $test() -> Result<()> {
            let shape = spatial_shape($dim, 2);
            let x = Tensor::parameter(vec![1., 3.], shape.clone())?;
            let w = Tensor::parameter(vec![2., -1.], shape.clone())?;
            let y = f::$conv(&x, &w, None, Default::default())?;
            assert_eq!(y.item()?, -1.);
            y.backward()?;
            assert_eq!(x.grad().unwrap(), [2., -1.]);
            assert_eq!(w.grad().unwrap(), [1., 3.]);
            assert_eq!(
                f::$configured(&x, &w, None, Default::default())?.item()?,
                -1.
            );
            let mut stride = [1; $dim];
            stride[$dim - 1] = 2;
            let options = f::ConvTransposeOptions {
                stride,
                ..Default::default()
            };
            let actual = f::$trans(&x, &w, None, options)?;
            assert_eq!(actual.data(), [2., -1., 6., -3.]);
            let mut config = ConvNdConfig::new(1, 1, &shape[2..]);
            config.bias = false;
            config.stride = stride.to_vec();
            let model = $layer::new(config, &mut Rng::new(1))?;
            assert!(model.deref().config().transposed);
            assert_eq!(model.named_parameters()[0].0, "weight");
            let p = model.parameters().pop().unwrap();
            p.assign(&[2., -1.])?;
            let result = model.forward(&x)?;
            assert_eq!(result.data(), actual.data());
            result.sum()?.backward()?;
            assert_eq!(p.grad().unwrap(), [4., 4.]);
            let replacement = std::collections::BTreeMap::from([("weight".into(), w.scale(-1.)?)]);
            let unbatched = x.squeeze(Some(0))?;
            let y = func::functional_call(&model, &replacement, &unbatched, true)?;
            assert_eq!(y.shape(), actual.shape()[1..]);
            assert_eq!(y.data(), [-2., 1., -6., 3.]);
            Ok(())
        }
    };
}
conv!(
    conv1d,
    1,
    conv1d,
    conv_transpose1d,
    conv1d_configured,
    ConvTranspose1d
);
conv!(
    conv2d,
    2,
    conv2d,
    conv_transpose2d,
    conv2d_configured,
    ConvTranspose2d
);
conv!(
    conv3d,
    3,
    conv3d,
    conv_transpose3d,
    conv3d_configured,
    ConvTranspose3d
);

macro_rules! fractional {
    ($test:ident,$layer:ident,$dim:literal) => {
        #[test]
        fn $test() -> Result<()> {
            let kernel = [2; $dim];
            let shape = [1, 1].into_iter().chain([5; $dim]).collect::<Vec<_>>();
            let x = Tensor::parameter((0..5_usize.pow($dim)).map(|k| k as f64).collect(), shape)?;
            let mut layer = $layer::new(kernel, FractionalPoolOutput::Size([3; $dim]), 81)?;
            assert!(layer.parameters().is_empty());
            layer.eval();
            assert!(!layer.is_training());
            let initial = layer.rng_states();
            let (expected, indices) = layer.forward_with_indices(&x)?;
            assert_ne!(initial, layer.rng_states());
            assert_eq!(
                expected.data(),
                indices
                    .data_i64()?
                    .into_iter()
                    .map(|i| i as f64)
                    .collect::<Vec<_>>()
            );
            layer.load_rng_states(&initial)?;
            layer.train();
            assert!(layer.is_training());
            assert_eq!(layer.forward(&x)?.data(), expected.data());
            let state = layer.rng_states();
            let samples = Tensor::from_slice(&[0.25; $dim], &[1, 1, $dim])?;
            let (fixed, indices) = layer.forward_with_samples(&x, &samples)?;
            let mut grad = vec![0.; x.numel()];
            for i in indices.data_i64()? {
                grad[i as usize] += 1.;
            }
            fixed.sum()?.backward()?;
            assert_eq!(grad, x.grad().unwrap());
            assert_eq!(state, layer.rng_states());
            assert!(layer.load_rng_states(&[]).is_err());
            Ok(())
        }
    };
}
fractional!(fractional2d, FractionalMaxPool2d, 2);
fractional!(fractional3d, FractionalMaxPool3d, 3);
