use super::*;
use std::collections::BTreeMap;

fn before_materialization<M: Module>(layer: &mut M, random: bool) -> Result<()> {
    assert!(layer.validate_initialized().is_err());
    assert!(layer.validate_state_dict(&BTreeMap::new()).is_err());
    assert!(layer.parameters().is_empty());
    assert!(layer.named_parameters().is_empty());
    assert!(layer.named_buffers().is_empty());
    assert!(layer.is_training());
    layer.eval();
    assert!(!layer.is_training());
    layer.train();
    assert!(layer.is_training());
    let state = layer.rng_states();
    assert_eq!(state.len(), usize::from(random));
    let bad = vec![("unregistered".to_string(), Rng::new(9).state_dict())];
    assert!(layer.validate_rng_states(&bad).is_err());
    assert!(layer.load_rng_states(&bad).is_err());
    layer.validate_rng_states(&state)?;
    layer.load_rng_states(&state)?;
    assert_eq!(layer.rng_states(), state);
    assert!(layer.to_dtype(DType::Bool).is_err());
    layer.apply_dtype_preference(DType::F32)?;
    Ok(())
}

fn registered_affine(layer: &dyn Module, input: &Tensor, buffers: bool) -> Result<()> {
    layer.validate_initialized()?;
    let params = layer.named_parameters();
    assert_eq!(
        params.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        ["weight", "bias"]
    );
    assert_eq!(
        params.iter().map(|(_, v)| v.id()).collect::<Vec<_>>(),
        layer
            .parameters()
            .iter()
            .map(Tensor::id)
            .collect::<Vec<_>>()
    );
    assert_eq!(layer.named_buffers().len(), if buffers { 3 } else { 0 });
    let mut snapshot = layer.state_dict();
    layer.validate_state_dict(&snapshot)?;
    snapshot.remove("weight");
    assert!(layer.load_state_dict(&snapshot).is_err());
    let original: Vec<_> = params.iter().map(|(_, value)| value.data()).collect();
    let rng = layer.rng_states();
    for (replacement, strict, reason) in [
        (BTreeMap::new(), true, "missing functional tensor"),
        (
            BTreeMap::from([("weight".into(), Tensor::zeros(&[1; 6])?)]),
            false,
            "shape or dtype",
        ),
        (
            BTreeMap::from([("bias".into(), params[1].1.to_dtype(DType::F32)?)]),
            false,
            "shape or dtype",
        ),
        (
            BTreeMap::from([("other".into(), params[1].1.clone())]),
            false,
            "unknown functional tensor",
        ),
    ] {
        let err =
            func::functional_call_with_buffers(layer, &replacement, input, strict).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    }
    assert_eq!(layer.rng_states(), rng);
    assert_eq!(
        layer
            .parameters()
            .iter()
            .map(Tensor::data)
            .collect::<Vec<_>>(),
        original
    );
    assert!(layer.parameters().iter().all(|p| p.grad().is_none()));
    Ok(())
}

macro_rules! initialize {
    ($layer:ident, $x:ident, $width:ident, $random:expr) => {{
        before_materialization(&mut $layer, $random)?;
        assert!(!$layer.is_initialized());
        assert_eq!($layer.$width(), None);
        assert_eq!($layer.dtype(), DType::F32);
        let rng = $layer.rng_states();
        for strict in [false, true] {
            let err = func::functional_call(&$layer, &BTreeMap::new(), &$x, strict).unwrap_err();
            assert!(err.to_string().contains("uninitialized"), "{err}");
            assert!(!$layer.is_initialized());
            assert!($layer.named_parameters().is_empty() && $layer.named_buffers().is_empty());
            assert_eq!(rng, $layer.rng_states());
        }
        assert!(
            $layer
                .materialize(&Tensor::from_i64(vec![1], [1])?)
                .is_err()
        );
        assert!(!$layer.is_initialized());
        assert_eq!(rng, $layer.rng_states());
        $layer.materialize(&$x)?;
        assert!($layer.is_initialized());
        assert_eq!($layer.$width(), Some(1));
        let first = $layer.parameters()[0].id();
        $layer.materialize(&$x)?;
        assert_eq!(first, $layer.parameters()[0].id());
        $layer.to_dtype(DType::F64)?;
        assert_eq!($layer.dtype(), DType::F64);
        assert!($layer.parameters().iter().all(|p| p.dtype() == DType::F64));
    }};
}

fn affine_forward(layer: &dyn Module, x: &Tensor) -> Result<()> {
    registered_affine(layer, x, false)?;
    let params = layer.parameters();
    params[0].assign(&[2.])?;
    params[1].assign(&[1.])?;
    x.set_requires_grad(true)?;
    let y = layer.forward(x)?;
    assert_eq!(y.shape(), x.shape());
    assert_eq!(y.data(), [3., 7.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [2., 2.]);
    assert_eq!(params[0].grad().unwrap(), [4.]);
    assert_eq!(params[1].grad().unwrap(), [2.]);
    let replacement = Tensor::parameter(vec![3.], params[0].shape())?;
    let state = BTreeMap::from([("weight".to_string(), replacement.clone())]);
    let y = func::functional_call(layer, &state, x, false)?;
    assert_eq!(y.data(), [4., 10.]);
    y.sum()?.backward()?;
    assert_eq!(replacement.grad().unwrap(), [4.]);
    assert_eq!(params[0].grad().unwrap(), [4.]);
    assert_eq!(params[1].grad().unwrap(), [4.]);
    assert_eq!(params[0].data(), [2.]);
    Ok(())
}

#[test]
fn lazy_linear() -> Result<()> {
    let mut layer = LazyLinear::new(1, true, 71)?;
    let x = Tensor::from_slice(&[1., 3.], &[2, 1])?;
    let f32 = x.to_dtype(DType::F32)?;
    initialize!(layer, f32, in_features, true);
    affine_forward(&layer, &x)
}

macro_rules! conv {
    ($test:ident, $layer:ident, $rank:literal, $transposed:literal) => {
        #[test]
        fn $test() -> Result<()> {
            let mut layer = $layer::new(LazyConvConfig::new(1, [1; $rank]), 71)?;
            let x = Tensor::from_slice(&[1., 3.], &spatial_shape($rank, 2))?;
            let f32 = x.to_dtype(DType::F32)?;
            initialize!(layer, f32, in_channels, true);
            affine_forward(&layer, &x)?;
            let unbatched = x.squeeze(Some(0))?;
            let y = func::functional_call(&layer, &BTreeMap::new(), &unbatched, false)?;
            assert_eq!(y.shape(), unbatched.shape());
            assert_eq!(y.data(), [3., 7.]);
            let two_channels = $layer::new(LazyConvConfig::new(1, [1; $rank]), 31)?;
            let mut config = ConvNdConfig::new(2, 1, [1; $rank]);
            config.transposed = $transposed;
            let ordinary = ConvNd::new(config, &mut Rng::new(31))?;
            let mut shape = vec![1; $rank + 1];
            shape[0] = 2;
            shape[$rank] = 3;
            let unbatched = Tensor::parameter(vec![1., 2., 3., 10., 20., 30.], shape)?;
            two_channels.materialize(&unbatched)?;
            assert_eq!(two_channels.in_channels(), Some(2));
            for model in [&ordinary as &dyn Module, &two_channels] {
                let params = model.parameters();
                params[1].assign(&[1.])?;
                let original_weight = params[0].data();
                let w = Tensor::parameter(vec![2., -1.], params[0].shape())?;
                let partial = BTreeMap::from([("weight".into(), w.clone())]);
                unbatched.zero_grad();
                let y = func::functional_call(model, &partial, &unbatched, false)?;
                assert_eq!(y.shape().len(), $rank + 1);
                assert_eq!(y.data(), [-7., -15., -23.]);
                y.sum()?.backward()?;
                assert_eq!(unbatched.grad().unwrap(), [2., 2., 2., -1., -1., -1.]);
                assert_eq!(w.grad().unwrap(), [6., 60.]);
                assert!(params[0].grad().is_none());
                assert_eq!(params[1].grad().unwrap(), [3.]);
                let batched = Tensor::stack(&[unbatched.clone(), unbatched.scale(2.)?], 0)?;
                let y = func::functional_call(model, &partial, &batched, false)?;
                assert_eq!(y.shape()[..2], [2, 1]);
                assert_eq!(y.data(), [-7., -15., -23., -15., -31., -47.]);
                let wrong = unbatched.transpose(0, $rank)?;
                assert!(func::functional_call(model, &partial, &wrong, false).is_err());
                assert_eq!(params[0].data(), original_weight);
                assert_eq!(params[1].data(), [1.]);
            }
            Ok(())
        }
    };
}
conv!(conv1d, LazyConv1d, 1, false);
conv!(conv2d, LazyConv2d, 2, false);
conv!(conv3d, LazyConv3d, 3, false);
conv!(transpose1d, LazyConvTranspose1d, 1, true);
conv!(transpose2d, LazyConvTranspose2d, 2, true);
conv!(transpose3d, LazyConvTranspose3d, 3, true);

macro_rules! norm {
    ($test:ident,$layer:ident,$config:ident,$rank:literal) => {
        #[test]
        fn $test() -> Result<()> {
            assert!($layer::new(-1.).is_err());
            let mut layer = $layer::with_config($config {
                affine: true,
                track_running_stats: true,
                ..Default::default()
            })?;
            let x = Tensor::from_slice(&[1., 3.], &spatial_shape($rank, 2))?;
            let f32 = x.to_dtype(DType::F32)?;
            initialize!(layer, f32, num_features, false);
            registered_affine(&layer, &x, true)?;
            assert_eq!(layer.state_dict()["running_mean"].data(), [0.]);
            let state = BTreeMap::from([("bias".into(), Tensor::from_slice(&[4.], &[1])?)]);
            let (candidate, buffers) =
                func::functional_call_with_buffers(&layer, &state, &x, false)?;
            close(&buffers["running_mean"].data(), &[0.2], 1e-12);
            assert_eq!(layer.state_dict()["running_mean"].data(), [0.]);
            let y = layer.forward(&x)?;
            let inv = 1.0 / 1.00001_f64.sqrt();
            close(&y.data(), &[-inv, inv], 1e-12);
            close(&candidate.data(), &[4. - inv, 4. + inv], 1e-12);
            y.sum()?.backward()?;
            assert_eq!(layer.parameters()[1].grad().unwrap(), [2.]);
            layer.eval();
            assert!(!layer.is_training());
            let registered = layer.parameters()[1].clone();
            registered.zero_grad();
            let external = Tensor::parameter(vec![1.], [1])?;
            let state = BTreeMap::from([("bias".into(), external.clone())]);
            let live_mean = layer.state_dict()["running_mean"].data();
            let ordinary = layer.forward(&x)?;
            let replaced = func::functional_call(&layer, &state, &x, false)?;
            close(
                &replaced.data(),
                &ordinary.data().iter().map(|v| v + 1.).collect::<Vec<_>>(),
                1e-12,
            );
            replaced.sum()?.backward()?;
            assert_eq!(external.grad().unwrap(), [2.]);
            assert!(registered.grad().is_none());
            assert_eq!(registered.data(), [0.]);
            assert_eq!(layer.state_dict()["running_mean"].data(), live_mean);
            layer.train();
            assert!(layer.is_training());
            Ok(())
        }
    };
}
norm!(batch1d, LazyBatchNorm1d, LazyBatchNormConfig, 1);
norm!(batch2d, LazyBatchNorm2d, LazyBatchNormConfig, 2);
norm!(batch3d, LazyBatchNorm3d, LazyBatchNormConfig, 3);
norm!(instance1d, LazyInstanceNorm1d, LazyInstanceNormConfig, 1);
norm!(instance2d, LazyInstanceNorm2d, LazyInstanceNormConfig, 2);
norm!(instance3d, LazyInstanceNorm3d, LazyInstanceNormConfig, 3);
