use std::collections::HashMap;
use xiyiml::{
    DType, Result, Tensor,
    fft::{self, ComplexTensor, FftNorm},
    signal::*,
};
fn close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{i}: {a} != {b}");
    }
}
fn oracle() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/signal_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (k, v) = s.split_once('=').unwrap();
            (
                k,
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn leaf(shape: &[usize], offset: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i as f64 * 0.19 + offset).sin() * 0.7)
            .collect(),
        shape.to_vec(),
    )
}
fn learned_window(n: usize) -> Result<Tensor> {
    let w = leaf(&[n], 0.7)?;
    Tensor::parameter(w.data().iter().map(|x| x + 1.0).collect(), vec![n])
}
fn check(
    name: &str,
    r: &Tensor,
    i: Option<&Tensor>,
    w: Option<&Tensor>,
    out: ComplexTensor,
) -> Result<()> {
    let oracle = oracle();
    close(
        &out.real().data(),
        &oracle[format!("{name}.real").as_str()],
        5e-10,
    );
    let mut objective = out.real().tanh()?.square()?.sum()?;
    if let Some(values) = oracle.get(format!("{name}.imag").as_str()) {
        close(&out.imag().data(), values, 5e-10);
        objective = objective.add(&out.imag().square()?.sum()?.scale(0.2)?)?;
    }
    let mut inputs = vec![r.clone()];
    if let Some(i) = i {
        inputs.push(i.clone());
    }
    if let Some(w) = w {
        inputs.push(w.clone());
    }
    let g = objective.gradients(&inputs, None, true)?;
    let mut dot = Tensor::scalar(0.0);
    for (index, g) in g.iter().enumerate() {
        close(
            &g.data(),
            &oracle[format!("{name}.grad{index}").as_str()],
            2e-9,
        );
        dot = dot.add(&g.sum()?.scale(0.2)?)?;
    }
    let third_order = oracle.contains_key(format!("{name}.third0").as_str());
    let hvp = dot.gradients(&inputs, None, third_order)?;
    for (index, h) in hvp.iter().enumerate() {
        close(
            &h.data(),
            &oracle[format!("{name}.hvp{index}").as_str()],
            3e-8,
        );
    }
    if third_order {
        let third_dot = hvp
            .iter()
            .try_fold(Tensor::scalar(0.0), |sum, h| sum.add(&h.sum()?.scale(0.3)?))?;
        for (index, t) in third_dot
            .gradients(&inputs, None, false)?
            .iter()
            .enumerate()
        {
            close(
                &t.data(),
                &oracle[format!("{name}.third{index}").as_str()],
                3e-7,
            );
        }
    }
    assert!(inputs.iter().all(|t| t.grad().is_none()));
    Ok(())
}
#[test]
fn real_stft_values_window_gradients_and_mixed_hvps_match_pytorch() -> Result<()> {
    for (name, shape, n, hop, win, center, normalized, onesided) in [
        ("stft_even", vec![2, 17], 8, 2, 8, true, false, true),
        ("stft_odd_short", vec![15], 7, 3, 5, true, true, false),
        ("stft_no_center", vec![15], 5, 2, 5, false, false, false),
    ] {
        let input = leaf(&shape, 0.3)?;
        let window = learned_window(win)?;
        let mut options = StftOptions::new(n);
        options.hop_length = Some(hop);
        options.win_length = Some(win);
        options.center = center;
        options.normalized = normalized;
        options.onesided = onesided;
        if name == "stft_odd_short" {
            options.pad_mode = xiyiml::nn::PaddingMode::Constant(0.0);
        }
        check(
            name,
            &input,
            None,
            Some(&window),
            stft(&input, Some(&window), &options)?,
        )?;
    }
    Ok(())
}
#[test]
fn complex_stft_and_real_complex_istft_match_pytorch_all_gradients() -> Result<()> {
    let r = leaf(&[2, 13], 0.3)?;
    let i = leaf(&[2, 13], 0.8)?;
    let w = learned_window(5)?;
    let mut options = StftOptions::new(7);
    options.hop_length = Some(2);
    options.win_length = Some(5);
    options.onesided = false;
    options.normalized = true;
    options.pad_mode = xiyiml::nn::PaddingMode::Constant(0.0);
    check(
        "stft_complex",
        &r,
        Some(&i),
        Some(&w),
        stft_complex(
            &ComplexTensor::new(r.clone(), i.clone())?,
            Some(&w),
            &options,
        )?,
    )?;
    for (name, shape, n, hop, win, center, normalized, onesided, length, complex) in [
        (
            "istft_even",
            vec![2, 5, 6],
            8,
            2,
            8,
            true,
            false,
            true,
            11,
            false,
        ),
        (
            "istft_full_pad",
            vec![5, 4],
            5,
            2,
            5,
            false,
            true,
            false,
            20,
            false,
        ),
        (
            "istft_complex",
            vec![2, 7, 6],
            7,
            2,
            5,
            true,
            true,
            false,
            10,
            true,
        ),
    ] {
        let r = leaf(&shape, 0.3)?;
        let i = leaf(&shape, 0.8)?;
        let w = learned_window(win)?;
        let z = ComplexTensor::new(r.clone(), i.clone())?;
        let mut options = StftOptions::new(n);
        options.hop_length = Some(hop);
        options.win_length = Some(win);
        options.center = center;
        options.normalized = normalized;
        options.onesided = onesided;
        let result = if complex {
            istft_complex(&z, Some(&w), &options, Some(length))?
        } else {
            ComplexTensor::from_real(&istft(&z, Some(&w), &options, Some(length))?)?
        };
        check(name, &r, Some(&i), Some(&w), result)?;
    }
    Ok(())
}
#[test]
fn analysis_windows_match_torch_periodic_symmetric_and_extreme_beta() -> Result<()> {
    let oracle = oracle();
    for periodic in [false, true] {
        for (name, window) in [
            ("hann", hann_window(9, periodic, DType::F64)?),
            ("hamming", hamming_window(9, periodic, DType::F64)?),
            ("blackman", blackman_window(9, periodic, DType::F64)?),
            ("bartlett", bartlett_window(9, periodic, DType::F64)?),
            ("kaiser", kaiser_window(9, periodic, 12.0, DType::F64)?),
        ] {
            close(
                &window.data(),
                &oracle[format!("{name}.{}", usize::from(periodic)).as_str()],
                2e-13,
            );
        }
    }
    for n in [0, 1] {
        assert_eq!(hann_window(n, true, DType::F64)?.data(), vec![1.0; n]);
        assert_eq!(
            kaiser_window(n, false, 2000.0, DType::F32)?.data(),
            vec![1.0; n]
        );
    }
    let extreme = kaiser_window(9, false, 2000.0, DType::F64)?.data();
    assert!(
        extreme
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
    );
    assert_eq!(extreme[4], 1.0);
    assert_eq!(
        kaiser_window(3, false, f64::MAX, DType::F64)?.data(),
        [0.0, 1.0, 0.0]
    );
    assert_eq!(hamming_window(7, true, DType::F32)?.dtype(), DType::F32);
    assert!(kaiser_window(5, true, f64::NAN, DType::F64).is_err());
    assert!(hann_window(5, true, DType::I64).is_err());
    Ok(())
}
#[test]
fn hermitian_nd_transforms_values_gradients_hvps_and_roundtrips() -> Result<()> {
    let r = leaf(&[2, 3, 4], 0.3)?;
    let i = leaf(&[2, 3, 4], 0.8)?;
    let result = fft::hfftn(
        &ComplexTensor::new(r.clone(), i.clone())?,
        Some(&[5, 7]),
        Some(&[-2, -1]),
        FftNorm::Ortho,
    )?;
    check(
        "hfftn",
        &r,
        Some(&i),
        None,
        ComplexTensor::from_real(&result)?,
    )?;
    let r = leaf(&[2, 4, 5], 0.3)?;
    check(
        "ihfftn",
        &r,
        None,
        None,
        fft::ihfftn(&r, Some(&[7, 3]), Some(&[-1, 0]), FftNorm::Forward)?,
    )?;
    let input = leaf(&[3, 7], 0.4)?;
    for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
        let spectrum = fft::ihfft2(&input, None, norm)?;
        close(
            &fft::hfft2(&spectrum, Some(&[3, 7]), norm)?.data(),
            &input.data(),
            1e-11,
        );
    }
    Ok(())
}
#[test]
fn stft_roundtrips_noncontiguous_odd_even_f32_and_empty_batches() -> Result<()> {
    for n in [7, 8] {
        for normalized in [false, true] {
            let original = leaf(&[19, 2], 0.2)?.transpose(0, 1)?;
            let window = hann_window(n, true, DType::F64)?;
            let mut options = StftOptions::new(n);
            options.hop_length = Some(2);
            options.normalized = normalized;
            let result = istft(
                &stft(&original, Some(&window), &options)?,
                Some(&window),
                &options,
                Some(19),
            )?;
            close(&result.data(), &original.data(), 2e-11);
        }
    }
    let input = Tensor::new_with_dtype(
        (0..19).map(|i| (i as f64 * 0.2).sin()).collect(),
        vec![19],
        DType::F32,
    )?;
    input.set_requires_grad(true)?;
    let window = hamming_window(8, true, DType::F32)?;
    let mut options = StftOptions::new(8);
    options.hop_length = Some(2);
    let result = istft(
        &stft(&input, Some(&window), &options)?,
        Some(&window),
        &options,
        Some(19),
    )?;
    close(&result.data(), &input.data(), 2e-6);
    assert_eq!(result.dtype(), DType::F32);
    result.sum()?.backward()?;
    close(&input.grad().unwrap(), &[1.; 19], 2e-5);
    let empty = Tensor::parameter(vec![], vec![0, 20])?;
    options.center = false;
    let spectrum = stft(&empty, None, &options)?;
    assert_eq!(spectrum.shape(), [0, 5, 7]);
    let result = istft(&spectrum, None, &options, Some(20))?;
    assert_eq!(result.shape(), [0, 20]);
    result.sum()?.backward()?;
    assert_eq!(empty.grad(), Some(vec![]));
    Ok(())
}
#[test]
fn nola_invalid_lengths_and_mutated_windows_are_explicit_errors() -> Result<()> {
    let input = leaf(&[16], 0.2)?;
    let hann = hann_window(8, true, DType::F64)?;
    let mut options = StftOptions::new(8);
    options.hop_length = Some(2);
    options.center = false;
    let z = stft(&input, Some(&hann), &options)?;
    assert!(
        istft(&z, Some(&hann), &options, None)
            .unwrap_err()
            .to_string()
            .contains("NOLA")
    );
    assert!(istft(&z, None, &options, Some(0)).is_err());
    options.hop_length = Some(9);
    assert!(istft(&z, None, &options, None).is_err());
    let mut options = StftOptions::new(8);
    options.hop_length = Some(2);
    assert!(stft(&leaf(&[3], 0.2)?, None, &options).is_err());
    assert!(stft(&input, Some(&Tensor::ones(&[4])?), &options).is_err());
    options.n_fft = 0;
    assert!(stft(&input, None, &options).is_err());
    let options = StftOptions::new(8);
    let window = learned_window(8)?;
    let output = stft(&input, Some(&window), &options)?;
    window.assign(&[1.; 8])?;
    assert!(output.abs_square()?.sum()?.backward().is_err());
    assert!(stft_complex(&ComplexTensor::from_real(&input)?, None, &options).is_err());
    Ok(())
}
