use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Identity, Linear, Module, ModuleDict, ModuleExt, ModuleList, Sequential},
    optim::{Optimizer, Sgd, SgdConfig},
    quantization::{
        MinMaxObserver, QuantizationParams, QuantizationScheme, QuantizedDType, QuantizedTensor,
    },
    random::Rng,
};

#[test]
fn inspect_nested_registrations_without_running_forward() -> Result<()> {
    let mut layers = ModuleList::new();
    layers
        .push(Identity)
        .push(Linear::new(2, 3, true, &mut Rng::new(8))?);
    let mut branches = ModuleDict::new();
    branches.insert("encoder", layers)?;
    let model = Sequential::new().add_named("branches", branches)?;
    let rows = model.module_summary()?;
    assert_eq!(
        rows.iter().map(|r| r.path.as_str()).collect::<Vec<_>>(),
        [
            "",
            "branches",
            "branches.encoder",
            "branches.encoder.0",
            "branches.encoder.1"
        ]
    );
    assert_eq!(rows[0].parameters.elements, 9);
    assert_eq!(rows[3].parameters.elements, 0);
    let erased: &dyn Module = &model;
    assert_eq!(
        nn::get_submodule(erased, "branches.encoder.1")?.parameters()[0].id(),
        model.get_parameter("branches.encoder.1.weight")?.id()
    );
    assert_eq!(
        model.get_submodule("")?.module_type_name(),
        model.module_type_name()
    );
    for path in ["no", "branches.", ".branches", "branches..encoder"] {
        assert!(model.get_submodule(path).is_err());
    }
    Ok(())
}

#[derive(Debug)]
struct Custom(&'static str, Identity);
impl Module for Custom {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        match self.0 {
            "cycle" => vec![("again".into(), self)],
            "alias" => vec![("left".into(), &self.1), ("right".into(), &self.1)],
            name => vec![(name.into(), &self.1), (name.into(), &self.1)],
        }
    }
}

#[test]
fn preserve_shared_paths_and_reject_invalid_custom_registrations() -> Result<()> {
    let shared = Custom("alias", Identity);
    assert_eq!(shared.named_modules()?.len(), 3);
    for name in ["cycle", "duplicate", "a.b", ""] {
        assert!(Custom(name, Identity).named_modules().is_err());
    }
    Ok(())
}

#[test]
fn dynamic_quantization_matches_observer_through_rounding_and_views() -> Result<()> {
    for float in [DType::F32, DType::F64] {
        let base = Tensor::new_with_dtype(vec![-1.5, -0., 2.5, 0.5, -2.5, 127.75], [2, 3], float)?;
        for x in [
            base.transpose(0, 1)?,
            base.narrow(1, 1, 2)?,
            base.narrow(0, 2, 0)?,
            Tensor::full(&[2], 1e-30, float)?,
        ] {
            for dtype in [QuantizedDType::I8, QuantizedDType::U8] {
                for scheme in [QuantizationScheme::Affine, QuantizationScheme::Symmetric] {
                    let observer = MinMaxObserver::new(dtype, scheme)?;
                    observer.observe(&x)?;
                    let params = observer.calculate_qparams()?;
                    assert_eq!(QuantizationParams::dynamic(&x, dtype, scheme)?, params);
                    let encoded = QuantizedTensor::quantize_dynamic(&x, dtype, scheme)?;
                    assert_eq!(
                        encoded.int_repr(),
                        QuantizedTensor::quantize(&x, params)?.int_repr()
                    );
                }
            }
        }
        let ties = Tensor::new_with_dtype(vec![-300., -1.5, -0.5, 0.5, 1.5, 300.], [6], float)?;
        let narrow =
            QuantizationParams::per_tensor(1., 17, QuantizedDType::U8)?.with_range(3, 30)?;
        assert_eq!(
            QuantizedTensor::quantize(&ties, narrow)?.int_repr(),
            [3, 15, 17, 17, 19, 30]
        );
    }
    for value in [f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(
            QuantizationParams::dynamic(
                &Tensor::scalar(value),
                QuantizedDType::I8,
                QuantizationScheme::Affine
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn contiguous_momentum_matches_strided_reference_and_failed_step_is_atomic() -> Result<()> {
    for float in [DType::F32, DType::F64] {
        for nesterov in [false, true] {
            let dense = Tensor::new_with_dtype(vec![1., 3., 2., 4.], [2, 2], float)?;
            let view = Tensor::new_with_dtype(vec![1., 2., 3., 4.], [2, 2], float)?
                .transpose(0, 1)?
                .detach();
            let config = SgdConfig {
                learning_rate: 0.03,
                momentum: 0.8,
                dampening: if nesterov { 0. } else { 0.1 },
                weight_decay: 0.01,
                nesterov,
            };
            for x in [&dense, &view] {
                x.set_requires_grad(true)?;
            }
            let extra = Tensor::scalar(0.5);
            extra.set_requires_grad(true)?;
            let spare = Tensor::scalar(0.5);
            spare.set_requires_grad(true)?;
            let mut fast = Sgd::with_config(vec![dense.clone(), extra.clone()], config.clone())?;
            let mut reference = Sgd::with_config(vec![view.clone(), spare.clone()], config)?;
            for i in 0..8 {
                if i == 3 {
                    dense.zero_grad();
                    view.zero_grad();
                } else {
                    let grad = vec![0.23, -0.37, 0.17 * f64::from(i), -1.00000000000003];
                    dense.set_grad(grad.clone())?;
                    view.set_grad(grad)?;
                }
                for x in [&extra, &spare] {
                    x.set_grad(vec![0.11])?;
                }
                fast.step()?;
                reference.step()?;
                assert_eq!(dense.data(), view.data());
                assert_eq!(fast.state_dict(), reference.state_dict());
            }
            let before = (dense.version(), extra.version(), fast.state_dict());
            extra.set_grad(vec![f64::NAN])?;
            assert!(fast.step().is_err());
            assert_eq!(
                before,
                (dense.version(), extra.version(), fast.state_dict())
            );
        }
    }
    Ok(())
}
