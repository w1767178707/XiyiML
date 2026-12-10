use xiyiml::{
    DType, Result, Tensor,
    nn::{Dropout, Linear, Module, ModuleExt, Relu, Sequential},
    no_grad,
    quantization::{
        ActivationQuantization, DynamicLinearConfig, QuantizationParams, QuantizedDType,
        QuantizedLinear, QuantizedTensor, quantize_dynamic,
    },
    random::Rng,
};

fn fixture_linear() -> Result<Linear> {
    let layer = Linear::new(3, 2, true, &mut Rng::new(7))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[3., -7., 127.5, -63.75, 9., 15.5])?;
    layer.bias.as_ref().unwrap().assign(&[0.75, -1.25])?;
    Ok(layer)
}

#[test]
fn selected_subtree_matches_torch_cpu_dynamic_linear() -> Result<()> {
    // PyTorch 2.14 CPU, oneDNN. Symmetric QInt8 (per-channel axis zero
    // or per-tensor), linear_prepack(qweight, bias), then
    // torch.ops.quantized.linear_dynamic(input, packed, reduce_range=False).
    let input = Tensor::new_with_dtype(vec![0., 31., 1., 82., 255., 14.], [3, 2], DType::F32)?
        .transpose(0, 1)?;
    for (per_channel_weights, expected) in [
        (true, [32378.75, 3960.25, 1297.75, -1030.25]),
        (false, [32378.75, 4087.75, 1297.75, -1023.25]),
    ] {
        let mut model = Sequential::new()
            .add_named(
                "enc",
                Sequential::new().add_named("proj", fixture_linear()?)?,
            )?
            .add_named("drop", Dropout::new(0.4, 79)?)?;
        model.eval();
        let rng = model.rng_states();
        let config = DynamicLinearConfig {
            per_channel_weights,
            ..Default::default()
        }
        .only(["enc"]);
        let report = quantize_dynamic(&mut model, &config)?;
        assert_eq!(report.converted.len(), 1);
        let converted = &report.converted[0];
        assert_eq!(converted.path, "enc.proj");
        assert_eq!(
            (
                converted.floating_weight_bytes,
                converted.packed_weight_bytes
            ),
            (24, 8)
        );
        assert_eq!(report.preserved, ["drop"]);
        assert!(model.parameters().is_empty());
        assert!(!model.get_named("drop").unwrap().is_training());
        assert_eq!(model.rng_states(), rng);
        assert_eq!(no_grad(|| model.forward(&input))?.data(), expected);
        let again = quantize_dynamic(&mut model, &DynamicLinearConfig::default())?;
        assert!(again.converted.is_empty());
        assert_eq!(again.already_quantized, ["enc.proj"]);
        assert_eq!(model.rng_states(), rng);
    }
    Ok(())
}

#[test]
fn partial_conversion_snapshots_tied_parameters_and_preserves_retained_identity() -> Result<()> {
    let mut rng = Rng::new(12);
    let first = Linear::new(2, 2, true, &mut rng)?;
    let mut other = Linear::new(2, 2, true, &mut rng)?;
    other.weight = first.weight.clone();
    other.bias = first.bias.clone();
    let shared = first.weight.clone();
    let bias = first.bias.clone().unwrap();
    let mut model = Sequential::new()
        .add_named("first", first)?
        .add_named("other", other)?;
    let paths = DynamicLinearConfig::default().only(["first"]);
    assert_eq!(quantize_dynamic(&mut model, &paths)?.preserved, ["other"]);
    assert_eq!(model.get_parameter("other.weight")?.id(), shared.id());
    assert_eq!(model.get_parameter("other.bias")?.id(), bias.id());
    let x = Tensor::new(vec![1., 3.], [2])?;
    let first = model.get_named("first").unwrap();
    let snapshot = first.forward(&x)?.data();
    shared.assign(&[0., 0., 0., 0.])?;
    bias.assign(&[10., 11.])?;
    assert_eq!(first.forward(&x)?.data(), snapshot);
    assert_eq!(no_grad(|| model.forward(&x))?.data(), [10., 11.]);
    Ok(())
}

#[test]
fn invalid_weights_or_selectors_leave_all_modules_untouched() -> Result<()> {
    let mut rng = Rng::new(5);
    let bad = Linear::new(2, 2, false, &mut rng)?;
    bad.weight.assign(&[1., 2., f64::NAN, 3.])?;
    let mut model = Sequential::new()
        .add_named("good", Linear::new(2, 2, false, &mut rng)?)?
        .add_named("relu", Relu)?
        .add_named("bad", bad)?;
    let original = model
        .parameters()
        .iter()
        .map(Tensor::id)
        .collect::<Vec<_>>();
    for config in [
        DynamicLinearConfig::default(),
        DynamicLinearConfig::default().only(["good", "missing"]),
        DynamicLinearConfig::default().only(["good", "relu"]),
        DynamicLinearConfig::default().only(["good", "good"]),
        DynamicLinearConfig::default().only(["good."]),
    ] {
        assert!(quantize_dynamic(&mut model, &config).is_err());
        assert_eq!(
            model
                .parameters()
                .iter()
                .map(Tensor::id)
                .collect::<Vec<_>>(),
            original
        );
        assert!(model.named_buffers().is_empty());
    }
    assert!(
        quantize_dynamic(
            &mut model,
            &DynamicLinearConfig::default().only(Vec::<String>::new())
        )?
        .converted
        .is_empty()
    );
    Ok(())
}

#[test]
fn warm_cache_tracks_bias_weight_metadata_and_checkpoint_versions() -> Result<()> {
    let mut model = Sequential::new().add_named("proj", fixture_linear()?)?;
    quantize_dynamic(&mut model, &DynamicLinearConfig::default())?;
    let x = Tensor::new_with_dtype(vec![0., 1., 255.], [3], DType::F32)?;
    let initial = model.forward(&x)?.data();
    let saved = model.snapshot_state_dict()?;
    model.get_buffer("proj.bias")?.assign(&[1.75, -3.25])?;
    let updated = model.forward(&x)?.data();
    assert_eq!(updated, [initial[0] + 1., initial[1] - 2.]);
    let packed = model.get_buffer("proj.packed_weight")?;
    packed.assign_tensor(&Tensor::from_i64(vec![0], [1])?)?;
    assert_eq!(model.forward(&x)?.data(), [1.75, -3.25]);
    let metadata = model.get_buffer("proj.quantization_metadata")?;
    let mut values = metadata.data_i64()?;
    values[0] = -1;
    metadata.assign_tensor(&Tensor::from_i64(values, [13])?)?;
    assert!(model.forward(&x).is_err());
    model.load_state_dict(&saved)?;
    assert_eq!(model.forward(&x)?.data(), initial);
    Ok(())
}

#[test]
fn integer_dot_widens_across_i32_chunk_boundary() -> Result<()> {
    let n = 40_000;
    let w = QuantizedTensor::from_int_repr(
        vec![127; n],
        vec![1, n],
        QuantizationParams::per_tensor(1., -128, QuantizedDType::I8)?,
        DType::F64,
    )?;
    let layer = QuantizedLinear::from_quantized(
        w,
        None,
        ActivationQuantization::Static(QuantizationParams::per_tensor(1., 0, QuantizedDType::U8)?),
    )?;
    let x = Tensor::new(vec![255.; n], [n])?;
    assert_eq!(layer.forward(&x)?.data(), [2_601_000_000.]);
    Ok(())
}

#[test]
fn converted_tree_migrates_output_dtype_without_casting_packed_state() -> Result<()> {
    let keep = Linear::new(2, 3, false, &mut Rng::new(3))?;
    let mut model = Sequential::new().add_named("keep", keep)?.add_named(
        "nested",
        Sequential::new().add_named("proj", fixture_linear()?)?,
    )?;
    model.to_dtype(DType::F32)?;
    quantize_dynamic(&mut model, &DynamicLinearConfig::default().only(["nested"]))?;
    let x = Tensor::new_with_dtype(vec![17., -4.], [2], DType::F32)?;
    let f32 = no_grad(|| model.forward(&x))?;
    let scales = model.get_buffer("nested.proj.weight_scales")?;
    let packed = model.get_buffer("nested.proj.packed_weight")?;
    let scales_version = scales.version();
    let packed_version = packed.version();
    model.to_dtype(DType::F64)?;
    let f64 = no_grad(|| model.forward(&x.to_dtype(DType::F64)?))?;
    assert_eq!(f64.dtype(), DType::F64);
    for (a, b) in f32.data().iter().zip(f64.data()) {
        assert!((a - b).abs() <= 1e-5 * (1. + b.abs()));
    }
    assert_eq!(
        (scales.dtype(), scales.version()),
        (DType::F64, scales_version)
    );
    assert_eq!(
        (packed.dtype(), packed.version()),
        (DType::I64, packed_version)
    );

    let bias = model.get_buffer("nested.proj.bias")?;
    bias.assign(&[f64::MAX, 0.])?;
    let float_weight = model.get_parameter("keep.weight")?;
    let before = float_weight.version();
    assert!(model.to_dtype(DType::F32).is_err());
    assert!(model.to_dtype(DType::F16).is_err());
    assert_eq!(
        (float_weight.dtype(), float_weight.version()),
        (DType::F64, before)
    );
    Ok(())
}

fn versions(model: &Sequential) -> Vec<(String, DType, u64)> {
    model
        .named_parameters()
        .into_iter()
        .chain(model.named_buffers())
        .map(|(name, t)| (name, t.dtype(), t.version()))
        .collect()
}

#[test]
fn unrepresentable_weight_scale_in_checkpoint_rejects_before_any_write() -> Result<()> {
    let mut model = Sequential::new()
        .add_named("keep", fixture_linear()?)?
        .add_named("proj", fixture_linear()?)?;
    quantize_dynamic(&mut model, &DynamicLinearConfig::default().only(["proj"]))?;
    let before = versions(&model);
    let x = Tensor::new_with_dtype(vec![0., 1., 255.], [3], DType::F32)?;
    let proj = model.get_named("proj").unwrap();
    let initial = proj.forward(&x)?.data();
    for bad in [1e300, 1e-300, 1e-40] {
        let state = model.snapshot_state_dict()?;
        state["keep.weight"].assign(&[9.; 6])?;
        state["proj.weight_scales"].assign(&[1., bad])?;
        assert!(model.load_state_dict(&state).is_err());
        assert_eq!(versions(&model), before);
        assert_eq!(proj.forward(&x)?.data(), initial);
    }
    Ok(())
}

#[test]
fn unrepresentable_weight_scale_rejects_float_narrowing_before_any_write() -> Result<()> {
    for scale in [1e300, 1e-300, 1e-40] {
        let weights = |dtype| {
            QuantizedTensor::from_int_repr(
                vec![1],
                vec![1, 1],
                QuantizationParams::per_tensor(scale, 0, QuantizedDType::I8)?,
                dtype,
            )
        };
        assert!(
            QuantizedLinear::from_quantized(
                weights(DType::F32)?,
                None,
                ActivationQuantization::default()
            )
            .is_err()
        );
        let q = QuantizedLinear::from_quantized(
            weights(DType::F64)?,
            None,
            ActivationQuantization::default(),
        )?;
        let model = Sequential::new()
            .add(Linear::new(1, 1, false, &mut Rng::new(49))?)
            .add(Sequential::new().add(q));
        let before = versions(&model);
        assert!(model.to_dtype(DType::F32).is_err());
        assert_eq!(versions(&model), before);
        assert_eq!(
            model
                .get(1)
                .unwrap()
                .forward(&Tensor::new(vec![1.], [1])?)?
                .dtype(),
            DType::F64
        );
    }
    Ok(())
}
