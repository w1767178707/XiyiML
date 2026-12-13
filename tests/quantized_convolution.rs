use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Result, Tensor, checkpoint, loss,
    nn::{Conv2d, Conv2dConfig, ConvNd, ConvNdConfig, Module},
    no_grad,
    optim::{Adam, Optimizer},
    quantization::*,
    random::Rng,
};

fn oracle() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/quantized_convolution_cpu.txt")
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
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{i}: {a} != {b}");
    }
}
fn values(s: &[usize], modulus: usize, scale: f64) -> Vec<f64> {
    (0..s.iter().product())
        .map(|i| ((i % modulus) as f64 - (modulus / 2) as f64) * scale)
        .collect()
}
fn config(i: usize) -> (ConvNdConfig, Vec<usize>) {
    let (s, co, k, stride, pad, dilation, g) = match i {
        0 => (vec![2, 4, 9], 4, vec![3], vec![2], vec![2], vec![2], 2),
        1 => (
            vec![1, 4, 5, 6],
            6,
            vec![2, 3],
            vec![2, 1],
            vec![1, 2],
            vec![2, 1],
            2,
        ),
        _ => (
            vec![1, 2, 3, 4, 5],
            2,
            vec![2, 2, 2],
            vec![1, 2, 1],
            vec![1, 0, 1],
            vec![1, 1, 2],
            2,
        ),
    };
    let mut c = ConvNdConfig::new(s[1], co, k);
    c.stride = stride;
    c.padding = pad;
    c.dilation = dilation;
    c.groups = g;
    (c, s)
}
fn explicit(i: usize) -> Result<(QuantizedConvNd, Tensor)> {
    let f = oracle();
    let (c, s) = config(i);
    let mut ws = vec![c.out_channels, c.in_channels / c.groups];
    ws.extend_from_slice(&c.kernel_size);
    let params = QuantizationParams::per_channel(
        (0..c.out_channels)
            .map(|j| 0.03125 * (1 + j % 3) as f64)
            .collect(),
        vec![0; c.out_channels],
        0,
        QuantizedDType::I8,
    )?;
    let weight = QuantizedTensor::from_int_repr(
        f[&format!("conv{i}.weight_int")[..]]
            .iter()
            .map(|v| *v as i32)
            .collect(),
        ws,
        params,
        DType::F32,
    )?;
    let b = Tensor::new_with_dtype(
        f[&format!("conv{i}.bias")[..]].clone(),
        vec![c.out_channels],
        DType::F32,
    )?;
    let layer = QuantizedConvNd::from_quantized(
        weight,
        Some(&b),
        c,
        ActivationQuantization::Static(QuantizationParams::per_tensor(
            0.03125,
            100,
            QuantizedDType::U8,
        )?),
    )?;
    Ok((
        layer,
        Tensor::new_with_dtype(f[&format!("conv{i}.input")[..]].clone(), s, DType::F32)?,
    ))
}
fn temp() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "xiyiml-qconv-{}-{}.nfg",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

#[test]
fn integer_1d_2d_3d_groups_dilation_and_requantization_match_native_cpu() -> Result<()> {
    let f = oracle();
    for i in 0..3 {
        let (layer, x) = explicit(i)?;
        let y = layer.forward(&x)?;
        close(&y.data(), &f[&format!("conv{i}.out")[..]], 2e-7);
        assert!(!y.requires_grad());
        assert!(layer.parameters().is_empty());
        let q = layer.forward_requantized(
            &x,
            QuantizationParams::per_tensor(0.125, 91, QuantizedDType::U8)?,
        )?;
        let ints = q.int_repr();
        assert_eq!(
            ints,
            f[&format!("conv{i}.reference_int")[..]]
                .iter()
                .map(|v| *v as i32)
                .collect::<Vec<_>>()
        );
        for (a, b) in ints.iter().zip(&f[&format!("conv{i}.native_int")[..]]) {
            assert!((*a as f64 - b).abs() <= 1., "oneDNN requantization bound");
        }
        let input = QuantizedTensor::quantize(
            &x,
            QuantizationParams::per_tensor(0.03125, 100, QuantizedDType::U8)?,
        )?;
        assert_eq!(layer.forward_quantized(&input)?.data(), y.data());
        let w = layer.quantized_weight()?;
        assert_eq!(w.shape().len(), i + 3);
        assert_eq!(
            layer.weight_storage_bytes(),
            w.int_repr().len().div_ceil(8) * 8
        );
    }
    Ok(())
}

#[test]
fn per_tensor_i8_and_f64_extension_dynamic_calibration_and_dtype_migration() -> Result<()> {
    let mut c = ConvNdConfig::new(2, 3, vec![2]);
    c.padding = vec![1];
    let x = Tensor::new(values(&[1, 2, 5], 17, 0.125), vec![1, 2, 5])?;
    let w = Tensor::new(values(&[3, 2, 2], 11, 0.0625), vec![3, 2, 2])?;
    let b = Tensor::new(vec![0.125, -0.25, 0.], vec![3])?;
    let weight = QuantizedTensor::quantize(
        &w,
        QuantizationParams::per_tensor(0.03125, 3, QuantizedDType::I8)?,
    )?;
    let layer = QuantizedConvNd::from_quantized(
        weight,
        Some(&b),
        c.clone(),
        ActivationQuantization::Static(QuantizationParams::per_tensor(
            0.0625,
            -5,
            QuantizedDType::I8,
        )?),
    )?;
    close(&layer.forward(&x)?.data(), &oracle()["tensor.out"], 1e-14);
    layer.to_dtype(DType::F32)?;
    assert_eq!(layer.forward(&x.to_dtype(DType::F32)?)?.dtype(), DType::F32);
    assert!(layer.to_dtype(DType::I64).is_err());
    let dynamic = QuantizedConvNd::from_tensors(
        &w,
        Some(&b),
        c.clone(),
        ActivationQuantization::default(),
        true,
    )?;
    let a = MinMaxObserver::new(QuantizedDType::U8, QuantizationScheme::Affine)?;
    a.observe(&x)?;
    let static_layer = QuantizedConvNd::from_tensors(
        &w,
        Some(&b),
        c,
        ActivationQuantization::Static(a.calculate_qparams()?),
        true,
    )?;
    assert_eq!(
        dynamic.forward(&x)?.data(),
        static_layer.forward(&x)?.data()
    );
    Ok(())
}

#[test]
fn qat_all_spatial_ranks_match_native_ste_and_mixed_hvps() -> Result<()> {
    let f = oracle();
    for d in 1..=3 {
        let mut c = ConvNdConfig::new(2, 2, vec![2; d]);
        c.padding = vec![1; d];
        c.groups = 2;
        let qat = QatConvNd::new(c, &mut Rng::new(12))?;
        qat.to_dtype(DType::F32)?;
        let mut s = vec![1, 2];
        s.extend(vec![4; d]);
        let mut ws = vec![2, 1];
        ws.extend(vec![2; d]);
        qat.float_layer().weight.assign(&values(&ws, 13, 0.09))?;
        qat.float_layer()
            .bias
            .as_ref()
            .unwrap()
            .assign(&[0.1, -0.2])?;
        let x = Tensor::new_with_dtype(values(&s, 19, 0.07), s, DType::F32)?;
        x.set_requires_grad(true)?;
        let out = qat.forward(&x)?;
        close(&out.data(), &f[&format!("qat{d}.out")[..]], 3e-6);
        close(
            &qat.activation_fake_quant().calculate_qparams()?.scales,
            &f[&format!("qat{d}.xscale")[..]],
            1e-10,
        );
        close(
            &qat.weight_fake_quant().calculate_qparams()?.scales,
            &f[&format!("qat{d}.wscale")[..]],
            1e-10,
        );
        let inputs = vec![
            x,
            qat.float_layer().weight.clone(),
            qat.float_layer().bias.as_ref().unwrap().clone(),
        ];
        let gs = out.square()?.sum()?.gradients(&inputs, None, true)?;
        let mut dot = Tensor::full(&[], 0., DType::F32)?;
        for (j, g) in gs.iter().enumerate() {
            close(&g.data(), &f[&format!("qat{d}.g{j}")[..]], 3e-5);
            let direction = Tensor::new_with_dtype(
                (0..g.numel()).map(|i| i as f64 * 0.003 + 0.13).collect(),
                g.shape(),
                DType::F32,
            )?;
            dot = dot.add(&g.mul(&direction)?.sum()?)?;
        }
        for (j, h) in dot.gradients(&inputs, None, false)?.iter().enumerate() {
            close(&h.data(), &f[&format!("qat{d}.h{j}")[..]], 5e-5);
        }
        assert!(inputs.iter().all(|x| x.grad().is_none()));
    }
    Ok(())
}

#[test]
fn qat_training_conversion_and_complete_checkpoint_continue_exactly() -> Result<()> {
    let c = ConvNdConfig::new(1, 1, vec![1, 1]);
    let qat = QatConvNd::new(c.clone(), &mut Rng::new(8))?;
    qat.to_dtype(DType::F32)?;
    qat.float_layer().weight.assign(&[0.1])?;
    qat.float_layer().bias.as_ref().unwrap().assign(&[0.])?;
    let mut optimizer = Adam::new(qat.parameters(), 0.05)?;
    let x = Tensor::new_with_dtype(
        values(&[2, 1, 4, 4], 17, 0.125),
        vec![2, 1, 4, 4],
        DType::F32,
    )?;
    let y = x.scale(0.5)?.add_scalar(0.1)?;
    assert!(qat.convert().is_err());
    // Calibrate a range containing the full optimization path. A single
    // positive weight at its freshly observed symmetric maximum can round
    // above qmax and correctly receive a zero STE gradient.
    qat.float_layer().weight.assign(&[1.])?;
    let _ = qat.forward(&x)?;
    qat.float_layer().weight.assign(&[0.1])?;
    qat.weight_fake_quant().enable_observer(false)?;
    let step = |q: &QatConvNd, o: &mut Adam| -> Result<()> {
        o.zero_grad();
        loss::mse(&q.forward(&x)?, &y)?.backward()?;
        o.step()
    };
    for _ in 0..135 {
        step(&qat, &mut optimizer)?;
    }
    let path = temp();
    checkpoint::save_training_checkpoint(&path, &qat, &optimizer)?;
    let restored = QatConvNd::new(c, &mut Rng::new(99))?;
    restored.to_dtype(DType::F32)?;
    let mut restored_optimizer = Adam::new(restored.parameters(), 0.05)?;
    checkpoint::load_training_checkpoint(&path, &restored, &mut restored_optimizer)?;
    fs::remove_file(&path)?;
    for _ in 0..15 {
        step(&qat, &mut optimizer)?;
        step(&restored, &mut restored_optimizer)?;
    }
    for (a, b) in qat.parameters().iter().zip(restored.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(optimizer.state_dict(), restored_optimizer.state_dict());
    let _ = qat.forward(&x)?;
    qat.freeze_observers()?;
    let floating = qat.forward(&x)?;
    let fitted_mse = loss::mse(&floating, &y)?.item()?;
    assert!(fitted_mse < 1e-4, "QAT training MSE={fitted_mse}");
    let converted = qat.convert()?;
    let integer = converted.forward(&x)?;
    close(&integer.data(), &floating.data(), 2e-6);
    let old = integer.data();
    qat.float_layer().weight.assign(&[0.9])?;
    assert_eq!(converted.forward(&x)?.data(), old);
    let path = temp();
    checkpoint::save_model(&path, &converted)?;
    let target = restored.convert()?;
    checkpoint::load_model(&path, &target)?;
    fs::remove_file(path)?;
    assert_eq!(target.forward(&x)?.data(), old);
    Ok(())
}

#[test]
fn candidate_state_rejects_geometry_scale_bias_and_invalid_qat_before_commit() -> Result<()> {
    let (layer, x) = explicit(1)?;
    let before = layer.forward(&x)?.data();
    let versions = layer
        .named_buffers()
        .into_iter()
        .map(|(_, t)| t.version())
        .collect::<Vec<_>>();
    for key in [
        "convolution_metadata",
        "packed.weight_scales",
        "packed.quantization_metadata",
        "packed.bias",
    ] {
        let mut state = layer
            .state_dict()
            .into_iter()
            .map(|(n, t)| (n, t.copy()))
            .collect::<BTreeMap<_, _>>();
        let t = &state[key];
        let invalid = if t.dtype() == DType::I64 {
            let mut data = t.data_i64()?;
            data[0] += 1;
            Tensor::from_i64(data, t.shape())?
        } else {
            Tensor::full(&t.shape(), f64::NAN, t.dtype())?
        };
        state.insert(key.into(), invalid);
        assert!(layer.load_state_dict(&state).is_err(), "{key}");
        assert_eq!(layer.forward(&x)?.data(), before);
        assert_eq!(
            layer
                .named_buffers()
                .into_iter()
                .map(|(_, t)| t.version())
                .collect::<Vec<_>>(),
            versions
        );
    }
    let q = QatConvNd::new(ConvNdConfig::new(1, 1, vec![1, 1]), &mut Rng::new(42))?;
    let mut state = q.state_dict();
    let weight = q.float_layer().weight.data();
    state.insert(
        "conv.weight".into(),
        Tensor::full(&q.float_layer().weight.shape(), f64::NAN, DType::F64)?,
    );
    assert!(q.load_state_dict(&state).is_err());
    assert_eq!(q.float_layer().weight.data(), weight);
    Ok(())
}

#[test]
fn noncontiguous_empty_inputs_and_conv2d_adapters_preserve_float_semantics() -> Result<()> {
    let c = Conv2dConfig {
        in_channels: 2,
        out_channels: 4,
        kernel_size: [2, 3],
        padding: [1, 1],
        groups: 2,
        ..Default::default()
    };
    let float = Conv2d::new(c, &mut Rng::new(25))?;
    let q = QuantizedConvNd::from_conv2d(&float)?;
    let mut qat = QatConvNd::from_conv2d(float)?;
    qat.enable_fake_quant(false)?;
    qat.freeze_observers()?;
    let x = Tensor::parameter(values(&[2, 2, 5, 5], 19, 0.1), vec![2, 2, 5, 5])?
        .transpose_dim(-1, -2)?;
    let mut reference = ConvNd::new(qat.float_layer().config().clone(), &mut Rng::new(0))?;
    reference.weight = qat.float_layer().weight.clone();
    reference.bias = qat.float_layer().bias.clone();
    close(
        &qat.forward(&x)?.data(),
        &reference.forward(&x)?.data(),
        1e-12,
    );
    assert!(q.forward(&x).is_err());
    let inference = no_grad(|| q.forward(&x))?;
    assert_eq!(inference.shape(), reference.forward(&x)?.shape());
    let empty = Tensor::zeros(&[0, 2, 5, 5])?;
    let before = qat
        .named_buffers()
        .iter()
        .map(|(_, t)| t.version())
        .collect::<Vec<_>>();
    assert_eq!(qat.forward(&empty)?.shape()[0], 0);
    assert_eq!(q.forward(&empty)?.shape()[0], 0);
    assert_eq!(
        before,
        qat.named_buffers()
            .iter()
            .map(|(_, t)| t.version())
            .collect::<Vec<_>>()
    );
    qat.eval();
    let modes = qat.named_mode_states();
    qat.train();
    qat.load_mode_states(&modes)?;
    assert!(!qat.is_training());
    Ok(())
}

#[test]
fn invalid_parameters_overflow_and_unsupported_layouts_are_explicit() -> Result<()> {
    let mut c = ConvNdConfig::new(1, 1, vec![1]);
    c.transposed = true;
    assert!(QatConvNd::new(c, &mut Rng::new(1)).is_err());
    let mut c = ConvNdConfig::new(1, 1, vec![1]);
    c.padding = vec![usize::MAX];
    assert!(QatConvNd::new(c, &mut Rng::new(1)).is_err());
    let c = ConvNdConfig::new(1, 1, vec![1]);
    let w = QuantizedTensor::from_int_repr(
        vec![127],
        vec![1, 1, 1],
        QuantizationParams::per_tensor(1e308, 0, QuantizedDType::I8)?,
        DType::F64,
    )?;
    let q = QuantizedConvNd::from_quantized(
        w,
        None,
        ConvNdConfig { bias: false, ..c },
        ActivationQuantization::Static(QuantizationParams::per_tensor(1., 0, QuantizedDType::I8)?),
    )?;
    assert!(q.forward(&Tensor::ones(&[1, 1, 1])?).is_err());
    let (q, x) = explicit(0)?;
    assert!(
        q.forward(&Tensor::zeros(&[1, 4, 0])?.to_dtype(DType::F32)?)
            .is_err()
    );
    assert!(q.forward(&x.to_dtype(DType::F64)?).is_err());
    let channel = QuantizedTensor::quantize(
        &x,
        QuantizationParams::per_channel(vec![0.1; 4], vec![0; 4], 1, QuantizedDType::I8)?,
    )?;
    assert!(q.forward_quantized(&channel).is_err());
    Ok(())
}

#[test]
fn grouped_integer_convolution_and_linear_match_across_worker_counts() -> Result<()> {
    use xiyiml::cpu;
    let previous = cpu::num_threads();
    let mut config = ConvNdConfig::new(4, 8, vec![9]);
    config.groups = 2;
    config.padding = vec![4];
    config.bias = false;
    let x = Tensor::new(values(&[2, 4, 4_103], 61, 0.25), [2, 4, 4_103])?;
    let w = Tensor::new(values(&[8, 2, 9], 13, 0.125), [8, 2, 9])?;
    let params = QuantizationParams::per_tensor(0.25, 32, QuantizedDType::U8)?;
    let conv = QuantizedConvNd::from_tensors(
        &w,
        None,
        config,
        ActivationQuantization::Static(params.clone()),
        true,
    )?;
    let input = QuantizedTensor::quantize(&x, params)?;
    let linear = QuantizedLinear::from_linear(&xiyiml::nn::Linear::new(
        128,
        131,
        true,
        &mut Rng::new(152),
    )?)?;
    let features = Tensor::new(values(&[128, 128], 37, 0.125), [128, 128])?;
    cpu::set_num_threads(1)?;
    let expected = (
        conv.forward_quantized(&input)?.data(),
        linear.forward(&features)?.data(),
    );
    cpu::set_num_threads(4)?;
    let actual = (conv.forward(&x)?.data(), linear.forward(&features)?.data());
    cpu::set_num_threads(previous)?;
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn integer_convolution_streams_kernel_larger_than_coordinate_tile() -> Result<()> {
    let taps = 32 * 1024 + 1;
    let params = QuantizationParams::per_tensor(1., 3, QuantizedDType::U8)?;
    let mut config = ConvNdConfig::new(1, 1, vec![taps]);
    config.bias = false;
    let weight = QuantizedTensor::from_int_repr(
        vec![5; taps],
        vec![1, 1, taps],
        params.clone(),
        DType::F64,
    )?;
    let input = QuantizedTensor::from_int_repr(
        vec![6; taps + 1],
        vec![1, 1, taps + 1],
        params.clone(),
        DType::F64,
    )?;
    let layer = QuantizedConvNd::from_quantized(
        weight,
        None,
        config,
        ActivationQuantization::Static(params),
    )?;
    assert_eq!(
        layer.forward_quantized(&input)?.data(),
        vec![(6 * taps) as f64; 2]
    );
    Ok(())
}

#[test]
fn grouped_three_by_three_preserves_extreme_integer_dots_at_padded_edges() -> Result<()> {
    let channels = 4;
    let outputs = 6;
    let mut config = ConvNdConfig::new(channels, outputs, vec![3, 3]);
    config.groups = 2;
    config.padding = vec![1, 1];
    let scales = vec![0.125, 0.25, 0.0625, 0.25, 0.125, 0.5];
    let zeros = vec![-128, 127, -15, 0, 109, -127];
    let params =
        QuantizationParams::per_channel(scales.clone(), zeros.clone(), 0, QuantizedDType::I8)?;
    let w: Vec<_> = (0..outputs * 2 * 9)
        .map(|i| [127, -128, 4, -73, 99][i % 5])
        .collect();
    let xp = QuantizationParams::per_tensor(0.25, 253, QuantizedDType::U8)?;
    for dtype in [DType::F64, DType::F32] {
        let b = Tensor::new_with_dtype(vec![0.25; outputs], [outputs], dtype)?;
        let weight = QuantizedTensor::from_int_repr(
            w.clone(),
            vec![outputs, 2, 3, 3],
            params.clone(),
            dtype,
        )?;
        let layer = QuantizedConvNd::from_quantized(
            weight,
            Some(&b),
            config.clone(),
            ActivationQuantization::Static(xp.clone()),
        )?;
        for (h, width) in [(1, 21), (2, 11), (7, 5), (1, 2)] {
            let input: Vec<_> = (0..2 * channels * h * width)
                .map(|i| [255, 0, 62, 101, 37, 252, 48][i % 7])
                .collect();
            let x = QuantizedTensor::from_int_repr(
                input.clone(),
                vec![2, channels, h, width],
                xp.clone(),
                dtype,
            )?;
            let actual = layer.forward_quantized(&x)?.data();
            for (p, &value) in actual.iter().enumerate() {
                let (y, col) = (p / width % h, p % width);
                let (batch, oc) = (p / (outputs * h * width), p / (h * width) % outputs);
                let mut sum = 0i64;
                for ic in 0..2 {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (r, c) = (y + ky, col + kx);
                            if r > 0 && r <= h && c > 0 && c <= width {
                                let channel = batch * channels + (oc / 3) * 2 + ic;
                                let a = input[(channel * h + r - 1) * width + c - 1] - 253;
                                let b = w[((oc * 2 + ic) * 3 + ky) * 3 + kx] - zeros[oc];
                                sum += i64::from(a) * i64::from(b);
                            }
                        }
                    }
                }
                assert_eq!(value, sum as f64 * 0.25 * scales[oc] + 0.25);
            }
        }
    }
    let fan_channels = i32::MAX as usize / (255 * 255 * 9) + 1;
    let mut config = ConvNdConfig::new(fan_channels, 1, vec![3, 3]);
    config.padding = vec![1, 1];
    config.bias = false;
    let q = QuantizationParams::per_tensor(1., 0, QuantizedDType::U8)?;
    let weight = QuantizedTensor::from_int_repr(
        vec![255; fan_channels * 9],
        vec![1, fan_channels, 3, 3],
        q.clone(),
        DType::F64,
    )?;
    let image = QuantizedTensor::from_int_repr(
        vec![255; fan_channels * 16],
        vec![1, fan_channels, 4, 4],
        q.clone(),
        DType::F64,
    )?;
    let model =
        QuantizedConvNd::from_quantized(weight, None, config, ActivationQuantization::Static(q))?;
    let expected = 255_i64 * 255 * 9 * fan_channels as i64;
    assert!(expected > i64::from(i32::MAX));
    assert_eq!(
        model.forward_quantized(&image)?.value_f64(5)?,
        expected as f64
    );
    Ok(())
}
