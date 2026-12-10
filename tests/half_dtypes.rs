use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    data::OwnedTensor,
    nn::{Linear, Module},
    optim::{Adam, Optimizer, Sgd},
    random::Rng,
};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/half_dtypes_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (name, values) = l.split_once('|').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|v| !v.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn bits(t: &Tensor) -> Result<Vec<u16>> {
    match t.dtype() {
        DType::F16 => t.data_f16_bits(),
        DType::BF16 => t.data_bf16_bits(),
        _ => panic!("expected half storage"),
    }
}
fn parameter(v: &[f64], shape: &[usize], dtype: DType) -> Result<Tensor> {
    let t = Tensor::new_with_dtype(v.to_vec(), shape.to_vec(), dtype)?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if !b.is_finite() {
            assert_eq!(a.to_bits(), b.to_bits());
        } else {
            assert!(
                (a - b).abs() <= tolerance * (1. + b.abs()),
                "[{i}] {a} != {b}"
            );
        }
    }
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static ID: AtomicU64 = AtomicU64::new(0);
        Self(std::env::temp_dir().join(format!(
            "xiyiml-half-{}-{}.nfg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn cpu_torch_cast_bits_include_ties_subnormals_overflow_and_double_rounding() -> Result<()> {
    let f = fixtures();
    for (name, dtype) in [("f16", DType::F16), ("bf16", DType::BF16)] {
        let t =
            Tensor::new_with_dtype(f["cast.input"].clone(), vec![f["cast.input"].len()], dtype)?;
        let expected = f[&format!("{name}.bits")[..]]
            .iter()
            .map(|v| *v as u16)
            .collect::<Vec<_>>();
        assert_eq!(bits(&t)?, expected);
        close(&t.data(), &f[&format!("{name}.values")[..]], 0.);
        assert_eq!(dtype.element_size(), 2);
        assert!(dtype.is_floating());
    }
    assert_eq!(
        Tensor::new_with_dtype(
            vec![1. + 2f64.powi(-11) + 2f64.powi(-40)],
            vec![1],
            DType::F16
        )?
        .data_f16_bits()?,
        [0x3c00]
    );
    Ok(())
}

#[test]
fn all_raw_patterns_copy_and_assign_exactly_and_finite_values_round_trip() -> Result<()> {
    let raw: Vec<u16> = (0..=u16::MAX).collect();
    for dtype in [DType::F16, DType::BF16] {
        let t = if dtype == DType::F16 {
            Tensor::from_f16_bits(raw.clone(), vec![256, 256])?
        } else {
            Tensor::from_bf16_bits(raw.clone(), vec![256, 256])?
        };
        assert_eq!(bits(&t)?, raw);
        assert_eq!(bits(&t.copy())?, raw);
        let target = Tensor::full(&t.shape(), 0., dtype)?;
        target.assign_tensor(&t)?;
        assert_eq!(bits(&target)?, raw);
        let values = t.data();
        let roundtrip = Tensor::new_with_dtype(values.clone(), t.shape(), dtype)?;
        let round_values = roundtrip.data();
        for (i, (&a, &b)) in bits(&roundtrip)?.iter().zip(&raw).enumerate() {
            if values[i].is_finite() {
                assert_eq!(a, b, "pattern {i:04x}");
            } else if values[i].is_nan() {
                assert!(round_values[i].is_nan());
            }
        }
        let transposed = t.transpose(0, 1)?;
        let v = bits(&transposed)?;
        assert_eq!(v[1], raw[256]);
        assert_eq!(v[256], raw[1]);
        let reverse = Tensor::from_i64((0..raw.len() as i64).rev().collect(), vec![raw.len()])?;
        let overwritten =
            t.flatten()?
                .index_put(std::slice::from_ref(&reverse), &t.flatten()?, false)?;
        assert_eq!(
            bits(&overwritten)?,
            raw.iter().copied().rev().collect::<Vec<_>>()
        );
        assert_eq!(
            bits(&t.take(&reverse)?)?,
            raw.iter().copied().rev().collect::<Vec<_>>()
        );
        let concatenated = Tensor::concat(&[transposed.clone(), transposed.clone()], 1)?;
        let repeated_rows = v
            .as_chunks::<256>()
            .0
            .iter()
            .flat_map(|row| row.iter().chain(row).copied())
            .collect::<Vec<_>>();
        assert_eq!(bits(&concatenated)?, repeated_rows);
        let condition = Tensor::from_bool((0..256).map(|i| i % 3 == 0).collect(), vec![1, 256])?;
        let selected = Tensor::where_cond(&condition, &t, &transposed)?;
        let selected_bits = (0..raw.len())
            .map(|i| if i % 256 % 3 == 0 { raw[i] } else { v[i] })
            .collect::<Vec<_>>();
        assert_eq!(bits(&selected)?, selected_bits);
        let owned = OwnedTensor::from_tensor(&transposed)?;
        assert_eq!(bits(&owned.into_tensor()?)?, v);
    }
    assert!(Tensor::from_f16_bits(vec![1], vec![2]).is_err());
    assert!(Tensor::scalar(1.).data_f16_bits().is_err());
    Ok(())
}

#[test]
fn floating_promotion_handles_bfloat_half_integer_and_bool() -> Result<()> {
    let half = Tensor::full(&[2], 1., DType::F16)?;
    let bf = Tensor::full(&[2], 2., DType::BF16)?;
    assert_eq!(half.add(&bf)?.dtype(), DType::F32);
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let t = Tensor::full(&[2], 0.5, dtype)?;
        assert_eq!(
            t.add(&Tensor::from_i64(vec![2, 3], vec![2])?)?.dtype(),
            dtype
        );
        assert_eq!(
            t.mul(&Tensor::from_bool(vec![true, false], vec![2])?)?
                .dtype(),
            dtype
        );
        assert_eq!(
            half.add(&Tensor::full(&[2], 1., DType::F64)?)?.dtype(),
            DType::F64
        );
    }
    assert_eq!(
        half.add(&Tensor::full(&[2], 1., DType::F32)?)?.dtype(),
        DType::F32
    );
    assert_eq!(DType::F16.max_finite(), Some(65504.));
    assert_eq!(DType::BF16.epsilon(), Some(1. / 128.));
    assert!(!DType::F16.can_represent_finite(65520.));
    assert!(DType::F16.can_represent_finite(65519.));
    Ok(())
}

#[test]
fn matmul_nonlinear_gradients_and_mixed_hvps_match_half_cpu_reference() -> Result<()> {
    let f = fixtures();
    for (name, dtype) in [("f16", DType::F16), ("bf16", DType::BF16)] {
        let x = parameter(&[0.25, -0.5, 1.5, 2., -0.75, 0.125], &[2, 3], dtype)?;
        let w = parameter(&[0.5, -0.25, 1., 0.75, -0.5, 0.125], &[3, 2], dtype)?;
        let out = x.matmul(&w)?;
        close(&out.data(), &f[&format!("{name}.mm")[..]], 0.);
        let gs = out
            .sin()?
            .square()?
            .sum()?
            .gradients(&[x.clone(), w.clone()], None, true)?;
        let tolerance = 8. * dtype.epsilon().unwrap();
        let mut directional = Tensor::full(&[], 0., dtype)?;
        for (i, g) in gs.iter().enumerate() {
            assert_eq!(g.dtype(), dtype);
            close(&g.data(), &f[&format!("{name}.g{i}")[..]], tolerance);
            let direction = Tensor::new_with_dtype(
                (0..g.numel()).map(|j| j as f64 * 0.125 + 0.25).collect(),
                g.shape(),
                dtype,
            )?;
            directional = directional.add(&g.mul(&direction)?.sum()?)?;
        }
        for (i, h) in directional
            .gradients(&[x.clone(), w], None, false)?
            .iter()
            .enumerate()
        {
            close(&h.data(), &f[&format!("{name}.h{i}")[..]], tolerance);
        }
        close(
            &x.exp()?.log1p()?.sigmoid()?.data(),
            &f[&format!("{name}.nonlinear")[..]],
            2. * dtype.epsilon().unwrap(),
        );
        // The raw-storage preservation path must retain all three graph VJPs.
        let copied = Tensor::concat(&[x.clone(), x.clone()], 0)?;
        let condition = Tensor::from_bool(vec![true, false, true, false], vec![4, 1])?;
        let selected = Tensor::where_cond(&condition, &copied, &copied.zeros_like()?)?;
        let order = Tensor::from_i64((0..12).rev().collect(), vec![12])?;
        let gathered = selected.take(&order)?;
        let g = gathered
            .square()?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, true)?;
        close(&g[0].data(), &[1., -2., 6., 0., 0., 0.], 0.);
        let h = g[0]
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?;
        close(&h[0].data(), &[4., 4., 4., 0., 0., 0.], 0.);
    }
    Ok(())
}

#[test]
fn dtype_migration_updates_all_views_and_invalidates_existing_graphs() -> Result<()> {
    let x = parameter(&[1., 2., 3., 4., 5., 6.], &[2, 3], DType::F16)?;
    let view = x.transpose(0, 1)?;
    let old = view.square()?.sum()?;
    let storage = x.storage_id();
    x.to_dtype_in_place(DType::BF16)?;
    assert_eq!(view.dtype(), DType::BF16);
    assert_eq!(x.storage_id(), storage);
    assert_eq!(view.data(), [1., 4., 2., 5., 3., 6.]);
    assert!(old.backward().is_err());
    let cast = x.to_dtype(DType::F32)?;
    let gs = cast
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?;
    assert_eq!(gs[0].dtype(), DType::BF16);
    assert_eq!(gs[0].data(), [2., 4., 6., 8., 10., 12.]);
    assert!(x.to_dtype_in_place(DType::I64).is_err());
    assert_eq!(
        Tensor::full(&[0, 3], 0., DType::F16)?
            .transpose(0, 1)?
            .data_f16_bits()?,
        []
    );
    Ok(())
}

#[test]
fn typed_byte_and_stream_checkpoints_preserve_views_signed_zero_and_subnormals() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let raw = vec![0, 0x8000, 1, 0x8001, 0x3c00, 0x4000];
        let x = if dtype == DType::F16 {
            Tensor::from_f16_bits(raw, vec![2, 3])?
        } else {
            Tensor::from_bf16_bits(raw, vec![2, 3])?
        };
        let view = x.transpose(0, 1)?;
        let named = vec![("half".to_string(), view.clone())];
        let bytes =
            checkpoint::encode_named_tensors_with_format(&named, checkpoint::WeightFormat::Nfg)?;
        let restored = checkpoint::decode_named_tensors(&bytes)?;
        assert_eq!(restored[0].1.dtype(), dtype);
        assert_eq!(restored[0].1.shape(), [3, 2]);
        assert_eq!(bits(&restored[0].1)?, bits(&view)?);
        let path = Temp::new();
        checkpoint::save_named_tensors(&path.0, &named)?;
        assert_eq!(std::fs::read(&path.0)?, bytes);
        assert_eq!(
            bits(&checkpoint::load_named_tensors(&path.0)?[0].1)?,
            bits(&view)?
        );
        let full = checkpoint::encode_named_tensors_with_format(
            &[("half".into(), view.to_dtype(DType::F32)?)],
            checkpoint::WeightFormat::Nfg,
        )?;
        assert_eq!(full.len() - bytes.len(), view.numel() * 2);
    }
    let x = Tensor::full(&[1], f64::INFINITY, DType::F16)?;
    assert!(checkpoint::encode_named_tensors(&[("nonfinite".into(), x)]).is_err());
    Ok(())
}

fn train_step(model: &Linear, optimizer: &mut Adam, x: &Tensor, y: &Tensor) -> Result<()> {
    optimizer.zero_grad();
    model.forward(x)?.sub(y)?.square()?.mean()?.backward()?;
    optimizer.step()
}
#[test]
fn half_models_train_and_resume_adam_exactly_without_master_weights() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let model = Linear::new(1, 1, true, &mut Rng::new(9))?;
        model.to_dtype(dtype)?;
        let x = Tensor::new_with_dtype(vec![-1., -0.5, 0.5, 1.], vec![4, 1], dtype)?;
        let y = x.scale(0.5)?.add_scalar(0.25)?;
        let mut optimizer = Adam::new(model.parameters(), 0.04)?;
        for _ in 0..30 {
            train_step(&model, &mut optimizer, &x, &y)?;
        }
        let path = Temp::new();
        checkpoint::save_training_checkpoint(&path.0, &model, &optimizer)?;
        let restored = Linear::new(1, 1, true, &mut Rng::new(70))?;
        restored.to_dtype(dtype)?;
        let mut resumed = Adam::new(restored.parameters(), 0.04)?;
        checkpoint::load_training_checkpoint(&path.0, &restored, &mut resumed)?;
        for _ in 0..70 {
            train_step(&model, &mut optimizer, &x, &y)?;
            train_step(&restored, &mut resumed, &x, &y)?;
        }
        for (a, b) in model.parameters().iter().zip(restored.parameters()) {
            assert_eq!(bits(a)?, bits(&b)?);
        }
        assert_eq!(optimizer.state_dict(), resumed.state_dict());
        let mse = model.forward(&x)?.sub(&y)?.square()?.mean()?.item()?;
        assert!(mse < 0.001, "{dtype:?} mse={mse}");
    }
    Ok(())
}

#[test]
fn optimizer_rejects_half_overflow_atomically_and_quantization_rejects_half() -> Result<()> {
    use xiyiml::quantization::{QuantizationParams, QuantizedDType, QuantizedTensor};
    let x = parameter(&[65000.], &[1], DType::F16)?;
    let mut opt = Sgd::new(vec![x.clone()], 1.)?;
    x.set_grad(vec![-10000.])?;
    let state = opt.state_dict();
    let raw = bits(&x)?;
    let version = x.version();
    assert!(opt.step().is_err());
    assert_eq!(state, opt.state_dict());
    assert_eq!(bits(&x)?, raw);
    assert_eq!(x.version(), version);
    let q = QuantizationParams::per_tensor(0.1, 0, QuantizedDType::I8)?;
    assert!(QuantizedTensor::quantize(&x, q).is_err());
    Ok(())
}

#[test]
fn half_cnn_normalization_recurrence_and_attention_keep_dtype_and_gradients() -> Result<()> {
    use xiyiml::nn::{BatchNorm1d, Conv2d, Conv2dConfig, GruCell, scaled_dot_product_attention};
    for dtype in [DType::F16, DType::BF16] {
        let mut rng = Rng::new(917);
        let conv = Conv2d::new(
            Conv2dConfig {
                kernel_size: [2, 2],
                ..Default::default()
            },
            &mut rng,
        )?;
        conv.to_dtype(dtype)?;
        let x = parameter(
            &[0.25, 0.5, 0.75, -0.5, 1., 1.5, -1., 0.125, 0.25],
            &[1, 1, 3, 3],
            dtype,
        )?;
        let y = conv.forward(&x)?;
        assert_eq!(y.dtype(), dtype);
        let h = y
            .square()?
            .sum()?
            .hvp(&x, &Tensor::full(&x.shape(), 1., dtype)?, false)?;
        assert_eq!(h.dtype(), dtype);
        assert!(h.data().iter().all(|v| v.is_finite()));
        let bn = BatchNorm1d::new(2, 1e-5, 0.1)?;
        bn.to_dtype(dtype)?;
        let input = parameter(&[1., 2., 3., -1., -2., 0.5], &[3, 2], dtype)?;
        let y = bn.forward(&input)?;
        assert_eq!(y.dtype(), dtype);
        y.square()?.sum()?.backward()?;
        assert!(input.grad().unwrap().iter().all(|v| v.is_finite()));
        let gru = GruCell::new(2, 2, &mut rng)?;
        gru.to_dtype(dtype)?;
        let input = parameter(&[0.25, 0.5, -0.75, 1.], &[2, 2], dtype)?;
        let y = gru.forward(&input)?;
        assert_eq!(y.dtype(), dtype);
        y.sum()?.backward()?;
        assert!(input.grad().unwrap().iter().all(|v| v.is_finite()));
        let q = parameter(&[0.25, 0.5, -0.75, 1., 0.125, -0.5], &[1, 1, 3, 2], dtype)?;
        let y = scaled_dot_product_attention(&q, &q, &q, false)?;
        assert_eq!(y.dtype(), dtype);
        y.square()?.sum()?.backward()?;
        assert!(q.grad().unwrap().iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn half_fft_linalg_special_and_distributions_use_reference_float_paths() -> Result<()> {
    use xiyiml::{
        distributions::{Dirichlet, Distribution, Normal, Uniform},
        fft::{self, FftNorm},
        linalg, special,
    };
    for dtype in [DType::F16, DType::BF16] {
        let x = parameter(
            &[0.25, 0.5, -0.75, 1., 0.125, -0.5, 0.75, 0.25],
            &[8],
            dtype,
        )?;
        let spectrum = fft::rfft(&x, None, -1, FftNorm::Ortho)?;
        assert_eq!(spectrum.dtype(), dtype);
        let y = fft::irfft(&spectrum, Some(8), -1, FftNorm::Ortho)?;
        close(&y.data(), &x.data(), 8. * dtype.epsilon().unwrap());
        let a = Tensor::new_with_dtype(vec![2., 0., 0., 4.], vec![2, 2], dtype)?;
        let b = Tensor::full(&[2, 1], 1., dtype)?;
        let solved = linalg::solve(&a, &b)?;
        assert_eq!(solved.dtype(), dtype);
        assert_eq!(solved.data(), [0.5, 0.25]);
        let p = special::erf(&x)?;
        assert_eq!(p.dtype(), dtype);
        assert!(p.data().iter().all(|v| v.is_finite()));
        let normal = Normal::new(&x, &Tensor::full(&[8], 1., dtype)?)?;
        let uniform = Uniform::new(
            &Tensor::full(&[], 0., dtype)?,
            &Tensor::full(&[], 1., dtype)?,
        )?;
        assert!(
            uniform
                .sample(&[10000], &mut Rng::new(919))?
                .data()
                .iter()
                .all(|v| *v >= 0. && *v < 1.)
        );
        let samples = normal.rsample(&[3], &mut Rng::new(918))?;
        assert_eq!(samples.dtype(), dtype);
        assert_eq!(samples.shape(), [3, 8]);
        assert!(samples.requires_grad());
        let g = normal
            .log_prob(&x.scale(0.5)?)?
            .sum()?
            .gradients(&[x], None, false)?;
        assert_eq!(g[0].dtype(), dtype);
        assert!(g[0].data().iter().all(|v| v.is_finite()));
    }
    let concentrated = Dirichlet::new(&Tensor::full(&[1024], 0.00001, DType::F16)?)?;
    assert!(concentrated.sample(&[], &mut Rng::new(920)).is_err());
    Ok(())
}
