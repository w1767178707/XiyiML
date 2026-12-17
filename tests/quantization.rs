use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Result, Tensor, checkpoint, loss,
    nn::Module,
    no_grad,
    optim::{Adam, Optimizer},
    quantization::*,
    random::Rng,
};
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{i}: {a} != {b}");
    }
}
fn f() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/quantization_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (n, v) = l.split_once('=').unwrap();
            (
                n,
                v.split(',')
                    .filter(|v| !v.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn values() -> Vec<f64> {
    vec![
        -100., -13., -1.25, -0.35, -0.25, -0.15, -0.05, 0., 0.05, 0.15, 0.25, 0.35, 1.25, 13., 100.,
    ]
}
fn observer_values() -> Result<[Tensor; 2]> {
    Ok([
        Tensor::new_with_dtype(vec![-2., 1., 4., 0.5, -0.7, 2.], vec![2, 3], DType::F32)?,
        Tensor::new_with_dtype(vec![-1., 3., 1., 2., -0.2, -4.], vec![2, 3], DType::F32)?,
    ])
}

#[test]
fn affine_integer_storage_rounding_channel_quantization_and_packing_match_torch() -> Result<()> {
    let oracle = f();
    let input = Tensor::new_with_dtype(values(), vec![15], DType::F32)?;
    for (name, scale, zp, kind) in [
        ("i8", 0.1, -3, QuantizedDType::I8),
        ("u8", 0.2, 117, QuantizedDType::U8),
    ] {
        let q =
            QuantizedTensor::quantize(&input, QuantizationParams::per_tensor(scale, zp, kind)?)?;
        assert_eq!(
            q.int_repr(),
            oracle[format!("{name}.int").as_str()]
                .iter()
                .map(|v| *v as i32)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            q.dequantize()?.data(),
            oracle[format!("{name}.dequant").as_str()]
        );
        assert_eq!(q.storage_bytes(), 15);
        let restored = QuantizedTensor::from_packed_words(
            &q.packed_words(),
            q.shape().to_vec(),
            q.params().clone(),
            q.source_dtype(),
        )?;
        assert_eq!(restored.int_repr(), q.int_repr());
    }
    let x = Tensor::new_with_dtype(values().repeat(3), vec![3, 15], DType::F32)?;
    let params = QuantizationParams::per_channel(
        vec![0.1, 0.2, 0.3],
        vec![-3, 1, 5],
        0,
        QuantizedDType::I8,
    )?;
    let q = QuantizedTensor::quantize(&x, params)?;
    assert_eq!(
        q.int_repr(),
        oracle["channel.int"]
            .iter()
            .map(|v| *v as i32)
            .collect::<Vec<_>>()
    );
    assert_eq!(q.dequantize()?.data(), oracle["channel.dequant"]);
    let single = QuantizedTensor::from_int_repr(
        vec![13],
        vec![1],
        QuantizationParams::per_tensor(0.1, 0, QuantizedDType::I8)?,
        DType::F32,
    )?;
    assert_eq!(single.dequantize()?.data(), [1.3000000715255737]);
    let channel = QuantizedTensor::from_int_repr(
        vec![13, 13, 13],
        vec![3, 1],
        QuantizationParams::per_channel(vec![0.1, 0.2, 0.3], vec![0, 0, 0], 0, QuantizedDType::I8)?,
        DType::F32,
    )?;
    assert_eq!(
        channel.dequantize()?.data(),
        [1.2999999523162842, 2.5999999046325684, 3.9000000953674316]
    );
    // F64 is an explicit precision extension; native Torch quantized storage is F32.
    let x = Tensor::new(vec![-1., -0.75, -0.25, 0.25, 0.75, 1.], vec![6])?;
    let p = QuantizationParams::per_tensor(0.5, 0, QuantizedDType::I8)?;
    assert_eq!(
        QuantizedTensor::quantize(&x, p)?.int_repr(),
        [-2, -2, 0, 0, 2, 2]
    );
    Ok(())
}
#[test]
fn fake_quantize_custom_ranges_ste_and_mixed_higher_gradients_match_torch() -> Result<()> {
    let oracle = f();
    for (channel, name) in [(false, "fake.tensor"), (true, "fake.channel")] {
        let data = vec![-2.5, -1.625, -1.5, -1.375, 0.125, 0.375, 0.625, 3.];
        let shape = if channel { vec![2, 8] } else { vec![1, 8] };
        let x = Tensor::new_with_dtype(
            if channel { data.repeat(2) } else { data },
            shape,
            DType::F32,
        )?;
        x.set_requires_grad(true)?;
        let p = if channel {
            QuantizationParams::per_channel(vec![0.25, 0.5], vec![-2, 3], 0, QuantizedDType::I8)?
        } else {
            QuantizationParams::per_tensor(0.25, -2, QuantizedDType::I8)?
        }
        .with_range(-8, 7)?;
        let y = fake_quantize(&x, &p)?;
        close(&y.data(), &oracle[format!("{name}.output").as_str()], 0.);
        let gradient = y
            .square()?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, true)?
            .remove(0);
        close(
            &gradient.data(),
            &oracle[format!("{name}.grad").as_str()],
            1e-6,
        );
        let hvp = gradient
            .sum()?
            .scale(0.3)?
            .gradients(std::slice::from_ref(&x), None, false)?
            .remove(0);
        close(&hvp.data(), &oracle[format!("{name}.hvp").as_str()], 1e-6);
        assert!(x.grad().is_none());
    }
    Ok(())
}
#[test]
fn observers_minmax_moving_average_and_state_resume_match_torch() -> Result<()> {
    let oracle = f();
    for name in [
        "affine",
        "symmetric",
        "channel_affine",
        "moving",
        "channel_moving",
    ] {
        let channel = name.starts_with("channel");
        let moving = name.contains("moving");
        let symmetric = name == "symmetric" || name == "channel_moving";
        let kind = if name == "affine" || name == "moving" {
            QuantizedDType::U8
        } else {
            QuantizedDType::I8
        };
        let scheme = if symmetric {
            QuantizationScheme::Symmetric
        } else {
            QuantizationScheme::Affine
        };
        let make = || -> Result<MinMaxObserver> {
            let o = if channel {
                MinMaxObserver::per_channel(kind, scheme, 1, 3)?
            } else {
                MinMaxObserver::new(kind, scheme)?
            };
            if moving { o.moving_average(0.2) } else { Ok(o) }
        };
        let observer = make()?;
        let [x, y] = observer_values()?;
        observer.observe(&x)?;
        let state = observer
            .state_dict()
            .into_iter()
            .map(|(n, t)| (n, t.copy()))
            .collect();
        let resumed = make()?;
        resumed.load_state_dict(&state)?;
        observer.observe(&y)?;
        resumed.observe(&y)?;
        let p = observer.calculate_qparams()?;
        close(
            &p.scales,
            &oracle[format!("observer.{name}.scale").as_str()],
            2e-7,
        );
        assert_eq!(
            p.zero_points,
            oracle[format!("observer.{name}.zp").as_str()]
                .iter()
                .map(|v| *v as i32)
                .collect::<Vec<_>>(),
            "observer {name}"
        );
        assert_eq!(p, resumed.calculate_qparams()?);
        let buffers = observer.state_dict();
        close(
            &buffers["min_val"].data(),
            &oracle[format!("observer.{name}.min").as_str()],
            2e-7,
        );
        close(
            &buffers["max_val"].data(),
            &oracle[format!("observer.{name}.max").as_str()],
            2e-7,
        );
        let before = p;
        assert!(
            observer
                .observe(&Tensor::new(vec![f64::NAN; 6], vec![2, 3])?)
                .is_err()
        );
        assert_eq!(observer.calculate_qparams()?, before);
        let empty = if channel {
            Tensor::new(vec![], vec![0, 3])?
        } else {
            Tensor::zeros(&[0])?
        };
        observer.observe(&empty)?;
        assert_eq!(observer.calculate_qparams()?, before);
        observer.reset()?;
        assert!(!observer.is_initialized()?);
        assert_eq!(
            observer.calculate_qparams()?.scales,
            vec![1.; if channel { 3 } else { 1 }]
        );
    }
    Ok(())
}
fn static_linear() -> Result<QuantizedLinear> {
    let weight = QuantizedTensor::from_int_repr(
        vec![127, -128, 17, 9, -3, 19, 62, -79],
        vec![2, 4],
        QuantizationParams::per_channel(vec![0.2, 0.3], vec![-3, 4], 0, QuantizedDType::I8)?,
        DType::F32,
    )?;
    let bias = Tensor::new_with_dtype(vec![0.1, -0.2], vec![2], DType::F32)?;
    QuantizedLinear::from_quantized(
        weight,
        Some(&bias),
        ActivationQuantization::Static(QuantizationParams::per_tensor(0.1, 9, QuantizedDType::U8)?),
    )
}
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-quantization-{}-{}.nfg",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
#[test]
fn integer_linear_matches_centered_int64_dot_and_generic_checkpoint_preserves_bits() -> Result<()> {
    let oracle = f();
    let q = static_linear()?;
    let x = Tensor::new_with_dtype(
        oracle["linear.static.input"].clone(),
        vec![2, 3, 4],
        DType::F32,
    )?;
    let y = q.forward(&x)?;
    close(&y.data(), &oracle["linear.static.output"], 2e-6);
    assert!(!y.requires_grad());
    assert_eq!(q.weight_storage_bytes(), 8);
    assert!(q.parameters().is_empty());
    let words = q.state_dict()["packed_weight"].data_i64()?;
    assert!(words[0].unsigned_abs() > (1u64 << 53));
    let path = Temp::new();
    checkpoint::save_model(&path.0, &q)?;
    let restored = static_linear()?;
    restored.state_dict()["packed_weight"].assign_tensor(&Tensor::from_i64(vec![0], vec![1])?)?;
    checkpoint::load_model(&path.0, &restored)?;
    assert_eq!(restored.state_dict()["packed_weight"].data_i64()?, words);
    assert_eq!(q.forward(&x)?.data(), restored.forward(&x)?.data());
    let mut bad = q
        .state_dict()
        .into_iter()
        .map(|(n, t)| (n, t.copy()))
        .collect::<std::collections::BTreeMap<_, _>>();
    bad.insert(
        "weight_scales".into(),
        Tensor::new(vec![-1., 0.3], vec![2])?,
    );
    let previous = q.forward(&x)?.data();
    assert!(q.load_state_dict(&bad).is_err());
    assert_eq!(q.forward(&x)?.data(), previous);
    let trainable = x.copy();
    trainable.set_requires_grad(true)?;
    assert!(q.forward(&trainable).is_err());
    assert!(!no_grad(|| q.forward(&trainable))?.requires_grad());
    Ok(())
}
#[test]
fn fake_quantize_flags_empty_inputs_and_invalid_storage_contracts() -> Result<()> {
    let fake = FakeQuantize::new(MinMaxObserver::new(
        QuantizedDType::U8,
        QuantizationScheme::Affine,
    )?)?;
    let x = Tensor::parameter(vec![-1., 0., 1., 2.], vec![4])?;
    fake.enable_fake_quant(false)?;
    assert_eq!(fake.forward(&x)?.id(), x.id());
    let p = fake.calculate_qparams()?;
    fake.enable_observer(false)?;
    fake.enable_fake_quant(true)?;
    fake.forward(&Tensor::new(vec![-10., 10.], vec![2])?)?;
    assert_eq!(fake.calculate_qparams()?, p);
    let mut fake = fake;
    fake.eval();
    fake.enable_observer(true)?;
    fake.forward(&Tensor::new(vec![-10., 10.], vec![2])?)?;
    assert_ne!(fake.calculate_qparams()?, p);
    let p = QuantizationParams::per_channel(vec![], vec![], 1, QuantizedDType::I8)?;
    let empty = Tensor::new(vec![], vec![2, 0])?;
    assert_eq!(QuantizedTensor::quantize(&empty, p)?.storage_bytes(), 0);
    assert!(QuantizationParams::per_tensor(0., 0, QuantizedDType::I8).is_err());
    assert!(QuantizationParams::per_tensor(1., 200, QuantizedDType::I8).is_err());
    assert!(
        QuantizedTensor::quantize(
            &Tensor::from_i64(vec![1], vec![1])?,
            QuantizationParams::per_tensor(1., 0, QuantizedDType::I8)?
        )
        .is_err()
    );
    assert!(
        QuantizedTensor::from_int_repr(
            vec![256],
            vec![1],
            QuantizationParams::per_tensor(1., 0, QuantizedDType::U8)?,
            DType::F64
        )
        .is_err()
    );
    assert!(
        QuantizedTensor::from_packed_words(
            &[1_i64 << 8],
            vec![1],
            QuantizationParams::per_tensor(1., 0, QuantizedDType::U8)?,
            DType::F64
        )
        .is_err()
    );
    Ok(())
}
#[test]
fn qat_restores_mixed_modes_by_name_and_rejects_partial_updates() -> Result<()> {
    let mut rng = Rng::new(42);
    let mut linear = QatLinear::new(2, 1, true, &mut rng)?;
    let mut conv = QatConvNd::new(xiyiml::nn::ConvNdConfig::new(2, 1, vec![1]), &mut rng)?;
    let mixed = [
        (String::new(), false),
        ("activation_fake_quant".to_owned(), true),
        ("weight_fake_quant".to_owned(), false),
    ];
    for model in [&mut linear as &mut dyn Module, &mut conv] {
        model.eval();
        assert!(model.named_mode_states().iter().all(|(_, mode)| !mode));
        let mut reordered = mixed.clone();
        reordered.reverse();
        model.load_mode_states(&reordered)?;
        assert_eq!(model.named_mode_states(), mixed);
        let saved = model.named_mode_states();
        model.train();
        assert!(model.named_mode_states().iter().all(|(_, mode)| *mode));
        model.load_mode_states(&saved)?;

        let root = (String::new(), true);
        let act = ("activation_fake_quant".to_owned(), false);
        for invalid in [
            vec![root.clone(), act.clone()],
            vec![root.clone(), act.clone(), act.clone()],
            vec![root, act, ("unknown".to_owned(), true)],
        ] {
            assert!(model.load_mode_states(&invalid).is_err());
            assert_eq!(model.named_mode_states(), mixed);
        }

        let mut state = model.state_dict();
        let flag = "activation_fake_quant.observer_enabled";
        state.insert(flag.into(), Tensor::from_bool(vec![false], [])?);
        state.insert(
            "weight_fake_quant.fake_quant_enabled".into(),
            Tensor::ones(&[])?,
        );
        assert!(model.load_state_dict(&state).is_err());
        assert_eq!(model.state_dict()[flag].data_bool()?, [true]);
        assert_eq!(model.named_mode_states(), mixed);
    }
    Ok(())
}

#[test]
fn qat_linear_trains_converts_and_restores_full_training_state() -> Result<()> {
    let model = QatLinear::new(2, 1, true, &mut Rng::new(42))?;
    assert!(model.convert().is_err());
    let x = Tensor::new(vec![-1., 0., 0., 1., 1., 0., 0., -1.], vec![4, 2])?;
    let target = Tensor::new(vec![-0.7, -0.5, 0.7, 0.5], vec![4, 1])?;
    let mut optimizer = Adam::new(model.parameters(), 0.03)?;
    let mut initial = 0.;
    for step in 0..80 {
        optimizer.zero_grad();
        let loss = loss::mse(&model.forward(&x)?, &target)?;
        if step == 0 {
            initial = loss.item()?;
        }
        loss.backward()?;
        optimizer.step()?;
    }
    model.freeze_observers()?;
    let y = model.forward(&x)?;
    assert!(loss::mse(&y, &target)?.item()? < initial * 0.1);
    let q = model.convert()?;
    close(&q.forward(&x)?.data(), &y.data(), 0.015);
    let path = Temp::new();
    checkpoint::save_training_checkpoint(&path.0, &model, &optimizer)?;
    let restored = QatLinear::new(2, 1, true, &mut Rng::new(999))?;
    let mut other = Adam::new(restored.parameters(), 0.7)?;
    checkpoint::load_training_checkpoint(&path.0, &restored, &mut other)?;
    assert_eq!(model.forward(&x)?.data(), restored.forward(&x)?.data());
    assert_eq!(optimizer.state_dict(), other.state_dict());
    assert_eq!(
        model.convert()?.quantized_weight()?.int_repr(),
        restored.convert()?.quantized_weight()?.int_repr()
    );
    for (m, o) in [(&model, &mut optimizer), (&restored, &mut other)] {
        o.zero_grad();
        loss::mse(&m.forward(&x)?, &target)?.backward()?;
        o.step()?;
    }
    assert_eq!(
        model.float_layer().weight.data(),
        restored.float_layer().weight.data()
    );
    model.enable_fake_quant(false)?;
    assert_eq!(
        model.forward(&x)?.data(),
        model.float_layer().forward(&x)?.data()
    );
    Ok(())
}

#[test]
fn quantized_linear_dtype_preflight_dynamic_inference_and_empty_shapes_are_safe() -> Result<()> {
    let make = |bias: f64, scale: f64| -> Result<QuantizedLinear> {
        let weight = QuantizedTensor::from_int_repr(
            vec![1],
            vec![1, 1],
            QuantizationParams::per_tensor(1.0, 0, QuantizedDType::I8)?,
            DType::F64,
        )?;
        QuantizedLinear::from_quantized(
            weight,
            Some(&Tensor::new(vec![bias], vec![1])?),
            ActivationQuantization::Static(QuantizationParams::per_tensor(
                scale,
                0,
                QuantizedDType::I8,
            )?),
        )
    };
    for model in [make(f64::MAX, 1.)?, make(1., 1e-300)?] {
        let before = model
            .state_dict()
            .into_iter()
            .map(|(n, t)| (n, (t.dtype(), t.data())))
            .collect::<std::collections::BTreeMap<_, _>>();
        assert!(model.to_dtype(DType::F32).is_err());
        let after = model
            .state_dict()
            .into_iter()
            .map(|(n, t)| (n, (t.dtype(), t.data())))
            .collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(before, after);
    }
    let linear = xiyiml::nn::Linear::new(4, 2, true, &mut Rng::new(17))?;
    let quant = QuantizedLinear::from_linear(&linear)?;
    let input = Tensor::new(vec![-1., 0.2, 0.3, 0.7, 0.9, -0.4, 0.1, 0.5], vec![2, 4])?;
    close(
        &quant.forward(&input)?.data(),
        &linear.forward(&input)?.data(),
        0.025,
    );
    assert_eq!(quant.forward(&Tensor::zeros(&[0, 4])?)?.shape(), [0, 2]);
    let params = QuantizationParams::per_channel(vec![0.1], vec![0], 1, QuantizedDType::I8)?;
    let empty = Tensor::new(vec![], vec![0, 1, usize::MAX, 2])?;
    let storage = QuantizedTensor::quantize(&empty, params.clone())?;
    assert_eq!(storage.dequantize()?.shape(), empty.shape());
    assert_eq!(fake_quantize(&empty, &params)?.shape(), empty.shape());
    Ok(())
}

// Typed bytes and versions detect both partial commits and write-then-rollback:
// restoring the same values would still invalidate a previously constructed graph.
#[derive(Debug, PartialEq, Eq)]
struct ModelValueSignature {
    name: String,
    bytes: Vec<u8>,
    version: u64,
    identity: usize,
}
fn exact_model_state(model: &dyn Module) -> Result<Vec<ModelValueSignature>> {
    model
        .named_parameters()
        .into_iter()
        .chain(model.named_buffers())
        .map(|(name, tensor)| {
            let bytes = checkpoint::encode_named_tensors(&[(name.clone(), tensor.clone())])?;
            Ok(ModelValueSignature {
                name,
                bytes,
                version: tensor.version(),
                identity: tensor.id(),
            })
        })
        .collect()
}

#[test]
fn generic_nested_quantized_checkpoints_reject_semantic_corruption_without_any_writes() -> Result<()>
{
    use xiyiml::{
        autograd::CheckpointModule,
        nn::{Linear, Sequential},
    };
    let make = |seed: u64| -> Result<Sequential> {
        let float = Linear::new(4, 4, true, &mut Rng::new(seed))?;
        float.to_dtype(DType::F32)?;
        let quantized = Sequential::new().add(static_linear()?);
        Ok(Sequential::new()
            .add(float)
            .add(CheckpointModule::new(quantized)))
    };
    let source = make(7)?;
    let target = make(91)?;
    assert_eq!(
        no_grad(|| source.forward(&Tensor::full(&[1, 4], 1.0, DType::F32)?))?.shape(),
        [1, 2]
    );
    let path = Temp::new();
    // The float layer precedes invalid quantized buffers, so an eager loader
    // would visibly modify its parameters before discovering the later error.
    assert_ne!(source.parameters()[0].data(), target.parameters()[0].data());
    for corruption in ["scale", "version"] {
        checkpoint::save_model(&path.0, &source)?;
        let records = checkpoint::load_named_tensors(&path.0)?;
        if corruption == "scale" {
            let scale = &records
                .iter()
                .find(|(name, _)| name == "buffer/1.0.weight_scales")
                .unwrap()
                .1;
            scale.assign(&[-1.0, 0.3])?;
        } else {
            let metadata = &records
                .iter()
                .find(|(name, _)| name == "buffer/1.0.quantization_metadata")
                .unwrap()
                .1;
            let mut values = metadata.data_i64()?;
            values[0] = 99;
            metadata.assign_tensor(&Tensor::from_i64(values, vec![13])?)?;
        }
        checkpoint::save_named_tensors(&path.0, &records)?; // Valid checksum, invalid semantics.
        assert_eq!(
            checkpoint::load_named_tensors(&path.0)?.len(),
            records.len()
        );
        let before = exact_model_state(&target)?;
        assert!(checkpoint::load_model(&path.0, &target).is_err());
        assert_eq!(
            exact_model_state(&target)?,
            before,
            "{corruption} must be rejected before every write"
        );
    }
    // A per-tensor, bias-free table can be reshaped from 2x4 to 4x2 without
    // changing any checkpoint tensor shape or packed word count. Fixed layer
    // dimensions must still prevent this semantic reinterpretation.
    let make = || {
        QuantizedLinear::from_tensors(
            &Tensor::new(vec![0.1, 0.2, 0.3, 0.4, -0.2, -0.4, -0.6, -0.8], vec![2, 4])?,
            None,
            ActivationQuantization::default(),
            false,
        )
    };
    let source = make()?;
    let target = make()?;
    checkpoint::save_model(&path.0, &source)?;
    let records = checkpoint::load_named_tensors(&path.0)?;
    let metadata = &records
        .iter()
        .find(|(name, _)| name == "buffer/quantization_metadata")
        .unwrap()
        .1;
    let mut values = metadata.data_i64()?;
    values[1] = 4;
    values[2] = 2;
    metadata.assign_tensor(&Tensor::from_i64(values, vec![13])?)?;
    checkpoint::save_named_tensors(&path.0, &records)?;
    let before = exact_model_state(&target)?;
    assert!(checkpoint::load_model(&path.0, &target).is_err());
    assert_eq!(exact_model_state(&target)?, before);
    Ok(())
}

#[test]
fn generic_qat_checkpoint_rejects_nested_observer_minmax_before_float_parameters_change()
-> Result<()> {
    use xiyiml::{
        autograd::CheckpointModule,
        nn::{Linear, Sequential},
    };
    let make = |seed: u64| -> Result<Sequential> {
        Ok(Sequential::new()
            .add(Linear::new(2, 2, true, &mut Rng::new(seed))?)
            .add(CheckpointModule::new(QatLinear::new(
                2,
                1,
                true,
                &mut Rng::new(seed + 1),
            )?)))
    };
    let source = make(7)?;
    let target = make(37)?;
    let input = Tensor::new(vec![-1., 0., 0., 1., 1., 0., 0., -1.], vec![4, 2])?;
    no_grad(|| source.forward(&input))?;
    no_grad(|| target.forward(&input))?;
    let path = Temp::new();
    for observer in ["activation_fake_quant", "weight_fake_quant"] {
        checkpoint::save_model(&path.0, &source)?;
        let records = checkpoint::load_named_tensors(&path.0)?;
        let low = &records
            .iter()
            .find(|(n, _)| n == &format!("buffer/1.{observer}.observer.min_val"))
            .unwrap()
            .1;
        let high = &records
            .iter()
            .find(|(n, _)| n == &format!("buffer/1.{observer}.observer.max_val"))
            .unwrap()
            .1;
        low.assign(&high.data().iter().map(|x| x + 1.0).collect::<Vec<_>>())?;
        checkpoint::save_named_tensors(&path.0, &records)?;
        let before = exact_model_state(&target)?;
        let error = checkpoint::load_model(&path.0, &target).unwrap_err();
        assert!(error.to_string().contains("observer min/max"), "{error}");
        assert_eq!(
            exact_model_state(&target)?,
            before,
            "{observer} validation must precede all assignments"
        );
    }
    // The same observer validation must apply to direct state dictionaries.
    let bad = source
        .state_dict()
        .into_iter()
        .map(|(n, t)| (n, t.copy()))
        .collect::<std::collections::BTreeMap<_, _>>();
    let low = &bad["1.activation_fake_quant.observer.min_val"];
    low.assign(&[1000.])?;
    let before = exact_model_state(&target)?;
    assert!(target.load_state_dict(&bad).is_err());
    assert_eq!(exact_model_state(&target)?, before);
    Ok(())
}
