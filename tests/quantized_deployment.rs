use xiyiml::{
    DType, Result, Tensor,
    nn::{LinearRelu, Module, ModuleExt, Sequential},
    no_grad,
    quantization::{
        ActivationQuantization, DynamicLinearConfig, QuantizationParams, QuantizedDType,
        QuantizedLinear, QuantizedLinearRelu, QuantizedTensor, preview_dynamic_quantization,
        quantize_dynamic,
    },
    random::Rng,
};

#[test]
fn centered_extremes_and_cache_refresh_match_individual_integer_dots() -> Result<()> {
    let k = 128;
    let n = 256;
    let qu = QuantizedDType::U8;
    for dtype in [DType::F32, DType::F64] {
        // Opposite zero points cover both extrema and heavy cancellation.
        let zero: Vec<i32> = (0..n).map(|j| if j % 2 == 0 { 0 } else { 255 }).collect();
        let ints: Vec<i32> = (0..n * k)
            .map(|i| if i / k % 3 == 0 || i % 7 < 3 { 255 } else { 0 })
            .collect();
        let w = QuantizedTensor::from_int_repr(
            ints.clone(),
            vec![n, k],
            QuantizationParams::per_channel(vec![0.125; n], zero.clone(), 0, qu)?,
            dtype,
        )?;
        let q = QuantizedLinear::from_quantized(
            w,
            None,
            ActivationQuantization::Static(QuantizationParams::per_tensor(0.5, 0, qu)?),
        )?;
        let a: Vec<_> = (0..32 * k)
            .map(|i| if i / k == 0 || i % 5 < 2 { 255 } else { 0 })
            .collect();
        let x = Tensor::new_with_dtype(
            a.iter().map(|&v| f64::from(v) * 0.5).collect(),
            [2, 16, k],
            dtype,
        )?;
        let mut expected = Vec::new();
        for row in a.chunks_exact(k) {
            for (j, w) in ints.chunks_exact(k).enumerate() {
                let acc: i64 = w
                    .iter()
                    .zip(row)
                    .map(|(&a, &b)| i64::from(a - zero[j]) * i64::from(b))
                    .sum();
                expected.push(acc as f64 * 0.5 * 0.125);
            }
        }
        assert_eq!(q.cached_weight_bytes(), 0);
        assert_eq!(q.forward(&x)?.data(), expected);
        let bytes = if cfg!(target_feature = "fma") && dtype == DType::F32 {
            6
        } else {
            2
        };
        assert_eq!(q.cached_weight_bytes(), n * k * bytes);
        assert_eq!(q.weight_storage_bytes(), n * k);
        q.clear_inference_cache();
        assert_eq!(q.cached_weight_bytes(), 0);
        assert_eq!(q.forward(&x)?.data(), expected);
        let scales = q
            .named_buffers()
            .into_iter()
            .find(|p| p.0 == "weight_scales")
            .unwrap()
            .1;
        scales.assign(&vec![0.25; n])?;
        let changed = expected.iter().map(|x| x * 2.).collect::<Vec<_>>();
        assert_eq!(q.forward(&x)?.data(), changed);
        // A different workload still accepts the prepared weights.
        assert_eq!(q.forward(&x.narrow(0, 1, 1)?)?.data(), changed[16 * n..]);
    }
    Ok(())
}

#[test]
fn preview_linear_relu_conversion_migration_and_reload() -> Result<()> {
    let mut rng = Rng::new(42);
    let layer = LinearRelu::new(3, 4, true, &mut rng)?;
    let direct = QuantizedLinearRelu::from_linear(&layer.linear)?;
    let mut model =
        Sequential::new().add_named("stem", Sequential::new().add_named("proj", layer)?)?;
    let options = DynamicLinearConfig::default().only(["stem.proj"]);
    let original = model.get_parameter("stem.proj.weight")?;
    let report = preview_dynamic_quantization(&model, &options)?;
    assert_eq!(original.id(), model.get_parameter("stem.proj.weight")?.id());
    assert_eq!(report, quantize_dynamic(&mut model, &options)?);
    assert_eq!(report.converted[0].path, "stem.proj");
    assert_eq!(
        preview_dynamic_quantization(&model, &options)?.already_quantized,
        ["stem.proj"]
    );
    let x = Tensor::parameter(vec![-1., 2., 3., 4., -5., 0.], [2, 3])?;
    assert!(model.forward(&x).is_err());
    let expected = no_grad(|| direct.linear.forward(&x)?.relu())?.data();
    assert_eq!(no_grad(|| model.forward(&x))?.data(), expected);
    let mut state = model.snapshot_state_dict()?;
    model.to_dtype(DType::F32)?;
    direct.to_dtype(DType::F32)?;
    let input = x.detach().to_dtype(DType::F32)?;
    assert_eq!(
        model.forward(&input)?.data(),
        direct.forward(&input)?.data()
    );
    model.to_dtype(DType::F64)?;
    model.load_state_dict(&state)?;
    assert_eq!(no_grad(|| model.forward(&x))?.data(), expected);
    state.remove("stem.proj.weight_scales");
    assert!(model.load_state_dict(&state).is_err());
    Ok(())
}

#[test]
fn fused_dynamic_relu_matches_pytorch_onednn() -> Result<()> {
    // PyTorch 2.14 CPU quantized.linear_relu_dynamic, reduce_range=False,
    // ch_axis=0, symmetric I8 weights and dynamic affine U8 input.
    let layer = LinearRelu::new(3, 2, true, &mut Rng::new(7))?;
    layer.to_dtype(DType::F32)?;
    layer
        .linear
        .weight
        .assign(&[3., -7., 127.5, -63.75, 9., 15.5])?;
    layer.linear.bias.as_ref().unwrap().assign(&[0.75, -1.25])?;
    let input = Tensor::new_with_dtype(vec![0., 31., 1., 82., 255., 14.], [3, 2], DType::F32)?
        .transpose(0, 1)?;
    let q = QuantizedLinearRelu::from_linear(&layer.linear)?;
    assert_eq!(q.forward(&input)?.data(), [32378.75, 3960.25, 1297.75, 0.]);
    Ok(())
}
