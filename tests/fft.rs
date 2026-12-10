use std::collections::HashMap;
use xiyiml::{
    DType, Result, Tensor,
    fft::{self, ComplexTensor, FftNorm},
};

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn fixture() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/fft_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (name, values) = l.split_once('=').unwrap();
            (
                name,
                values
                    .split(',')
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
fn check_case(
    name: &str,
    shape: &[usize],
    complex: bool,
    run: impl Fn(&ComplexTensor) -> Result<ComplexTensor>,
) -> Result<()> {
    let r = leaf(shape, 0.3)?;
    let i = leaf(shape, 0.8)?;
    let input = ComplexTensor::new(r.clone(), i.clone())?;
    let output = run(&input)?;
    let oracle = fixture();
    close(
        &output.real().data(),
        &oracle[format!("{name}.real").as_str()],
        2e-10,
    );
    let is_complex = oracle.contains_key(format!("{name}.imag").as_str());
    let mut loss = output.real().tanh()?.square()?.sum()?;
    if is_complex {
        close(
            &output.imag().data(),
            &oracle[format!("{name}.imag").as_str()],
            2e-10,
        );
        loss = loss.add(&output.imag().square()?.sum()?.scale(0.3)?)?;
    }
    let inputs = if complex { vec![r, i] } else { vec![r] };
    let gradients = loss.gradients(&inputs, None, true)?;
    let mut dot = Tensor::scalar(0.0);
    for (j, g) in gradients.iter().enumerate() {
        close(&g.data(), &oracle[format!("{name}.grad{j}").as_str()], 3e-9);
        dot = dot.add(&g.sum()?.scale(0.2)?)?;
    }
    let hvp = dot.gradients(&inputs, None, false)?;
    for (j, h) in hvp.iter().enumerate() {
        close(&h.data(), &oracle[format!("{name}.hvp{j}").as_str()], 3e-8);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
#[test]
fn complex_fft_and_multidimensional_adjoints_match_pytorch() -> Result<()> {
    check_case("forward", &[2, 5], true, |z| {
        fft::fft(z, Some(7), -1, FftNorm::Backward)
    })?;
    check_case("inverse", &[2, 3, 5], true, |z| {
        fft::ifft(z, None, -2, FftNorm::Ortho)
    })?;
    check_case("multidim", &[2, 3, 5], true, |z| {
        fft::fftn(z, Some(&[7, 3]), Some(&[-1, 0]), FftNorm::Forward)
    })
}
#[test]
fn real_and_hermitian_transforms_match_pytorch_values_gradients_and_hvps() -> Result<()> {
    check_case("rfftn", &[2, 3, 5], false, |z| {
        fft::rfftn(z.real(), Some(&[4, 7]), Some(&[-2, -1]), FftNorm::Ortho)
    })?;
    check_case("irfftn", &[2, 3, 4], true, |z| {
        ComplexTensor::from_real(&fft::irfftn(
            z,
            Some(&[5, 7]),
            Some(&[-2, -1]),
            FftNorm::Backward,
        )?)
    })?;
    check_case("irfft_even", &[2, 6], true, |z| {
        ComplexTensor::from_real(&fft::irfft(z, Some(8), -1, FftNorm::Backward)?)
    })?;
    check_case("irfft_odd_pad", &[2, 2], true, |z| {
        ComplexTensor::from_real(&fft::irfft(z, Some(7), -1, FftNorm::Forward)?)
    })?;
    check_case("hfft", &[2, 4], true, |z| {
        ComplexTensor::from_real(&fft::hfft(z, Some(7), -1, FftNorm::Ortho)?)
    })?;
    check_case("ihfft", &[2, 7], false, |z| {
        fft::ihfft(z.real(), None, -1, FftNorm::Forward)
    })
}
#[test]
fn radix_two_bluestein_norms_and_noncontiguous_roundtrips() -> Result<()> {
    for n in [1, 2, 3, 5, 6, 8, 11, 17, 64, 257] {
        let r = leaf(&[n, 2], 0.2)?.transpose(0, 1)?;
        let i = leaf(&[n, 2], 0.6)?.transpose(0, 1)?;
        let z = ComplexTensor::new(r, i)?;
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let spectrum = fft::fft(&z, None, -1, norm)?;
            let roundtrip = fft::ifft(&spectrum, None, -1, norm)?;
            close(&roundtrip.real().data(), &z.real().data(), 2e-10);
            close(&roundtrip.imag().data(), &z.imag().data(), 2e-10);
            let real = fft::irfft(&fft::rfft(z.real(), None, -1, norm)?, Some(n), -1, norm)?;
            close(&real.data(), &z.real().data(), 2e-10);
        }
    }
    Ok(())
}
#[test]
fn complex_algebra_and_fourier_energy_have_correct_derivatives() -> Result<()> {
    let r = Tensor::parameter(vec![0.2, -0.7, 0.6, 1.2], vec![4])?;
    let i = Tensor::parameter(vec![0.5, 0.1, -0.2, 0.8], vec![4])?;
    let z = ComplexTensor::new(r.clone(), i.clone())?;
    let restored = z.mul(&z)?.div(&z)?;
    close(&restored.real().data(), &r.data(), 1e-12);
    close(&restored.imag().data(), &i.data(), 1e-12);
    let energy = fft::fft(&z, None, -1, FftNorm::Ortho)?
        .abs_square()?
        .sum()?;
    close(
        &energy.gradients(&[r.clone(), i.clone()], None, false)?[0].data(),
        &r.data().iter().map(|v| v * 2.0).collect::<Vec<_>>(),
        1e-12,
    );
    close(
        &energy.hessian(&r)?.data(),
        &[
            2., 0., 0., 0., 0., 2., 0., 0., 0., 0., 2., 0., 0., 0., 0., 2.,
        ],
        1e-12,
    );
    let exp = z.exp()?;
    close(
        &exp.abs_square()?.data(),
        &r.data().iter().map(|v| (2.0 * v).exp()).collect::<Vec<_>>(),
        1e-12,
    );
    Ok(())
}
#[test]
fn float32_empty_batches_frequency_shifts_and_invalid_contracts() -> Result<()> {
    let x = Tensor::new_with_dtype(vec![1., 2., 3., 4., 5.], vec![5], DType::F32)?;
    x.set_requires_grad(true)?;
    let y = fft::rfft(&x, None, -1, FftNorm::Ortho)?;
    assert_eq!(y.dtype(), DType::F32);
    close(
        &fft::irfft(&y, Some(5), -1, FftNorm::Ortho)?.data(),
        &x.data(),
        1e-5,
    );
    y.abs_square()?.sum()?.backward()?;
    assert!(x.grad().is_some());
    let empty = Tensor::full(&[0, 7], 0.0, DType::F64)?;
    assert_eq!(
        fft::rfft(&empty, None, -1, FftNorm::Backward)?.shape(),
        [0, 4]
    );
    close(
        &fft::fftfreq(5, 0.5, DType::F64)?.data(),
        &[0., 0.4, 0.8, -0.8, -0.4],
        1e-12,
    );
    close(
        &fft::rfftfreq(4, 1.0, DType::F64)?.data(),
        &[0., 0.25, 0.5],
        0.0,
    );
    let ints = Tensor::from_i64((0..5).map(|i| (1_i64 << 53) + i).collect(), vec![5])?;
    let shifted = fft::fftshift(&ints, None)?;
    assert_eq!(
        shifted.data_i64()?,
        vec![
            (1_i64 << 53) + 3,
            (1_i64 << 53) + 4,
            1_i64 << 53,
            (1_i64 << 53) + 1,
            (1_i64 << 53) + 2
        ]
    );
    assert_eq!(
        fft::ifftshift(&shifted, None)?.data_i64()?,
        ints.data_i64()?
    );
    assert!(ComplexTensor::from_real(&ints).is_err());
    assert!(
        fft::fft(
            &ComplexTensor::from_real(&x)?,
            Some(0),
            -1,
            FftNorm::Backward
        )
        .is_err()
    );
    assert!(
        fft::fftn(
            &ComplexTensor::from_real(&x)?,
            None,
            Some(&[0, 0]),
            FftNorm::Backward
        )
        .is_err()
    );
    assert!(fft::fftfreq(0, 1.0, DType::F64).is_err());
    Ok(())
}

#[test]
fn complex_dynamic_range_ignored_hermitian_endpoints_and_empty_shapes() -> Result<()> {
    let huge = ComplexTensor::new(
        Tensor::new(vec![1e300], vec![1])?,
        Tensor::new(vec![1e300], vec![1])?,
    )?;
    close(&huge.abs()?.data(), &[2.0_f64.sqrt() * 1e300], 1e-14);
    let quotient = huge.div(&huge)?;
    close(&quotient.real().data(), &[1.0], 1e-14);
    close(&quotient.imag().data(), &[0.0], 1e-14);
    let r = Tensor::parameter(vec![0.0, 0.3], vec![2])?;
    let i = Tensor::parameter(vec![0.0, 0.4], vec![2])?;
    let z = ComplexTensor::new(r.clone(), i.clone())?;
    let norm = z.abs()?.sum()?;
    close(
        &norm.gradients(&[r.clone(), i], None, false)?[0].data(),
        &[0.0, 0.6],
        1e-13,
    );
    close(&norm.hessian(&r)?.data(), &[0.0, 0.0, 0.0, 1.28], 1e-12);
    let spectrum = ComplexTensor::new(
        Tensor::ones(&[3])?,
        Tensor::new(vec![f64::NAN, 0.0, f64::INFINITY], vec![3])?,
    )?;
    close(
        &fft::irfft(&spectrum, Some(4), -1, FftNorm::Backward)?.data(),
        &[1., 0., 0., 0.],
        1e-12,
    );
    let empty = Tensor::new(vec![], vec![0, 1, usize::MAX, 2])?;
    assert_eq!(
        fft::fft(
            &ComplexTensor::from_real(&empty)?,
            None,
            1,
            FftNorm::Backward
        )?
        .shape(),
        empty.shape()
    );
    assert!(fft::fftfreq(usize::MAX, 1.0, DType::F64).is_err());
    Ok(())
}
