use std::collections::HashMap;
use xiyiml::{DType, Result, Tensor, fft::ComplexTensor};

fn reference() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/complex_ops_cpu.txt")
        .lines()
        .filter(|row| !row.starts_with('#'))
        .map(|row| {
            let (key, values) = row.split_once('=').unwrap();
            (key, values.split(',').map(|v| v.parse().unwrap()).collect())
        })
        .collect()
}

fn close(actual: &Tensor, expected: &[f64], tolerance: f64, key: &str) {
    assert_eq!(actual.numel(), expected.len(), "{key}");
    for (i, (a, b)) in actual.data().into_iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1. + b.abs()),
            "{key}[{i}] {a} vs {b}"
        );
    }
}

fn check(
    name: &str,
    shapes: &[&[usize]],
    output_shape: &[usize],
    op: impl Fn(&[Tensor]) -> Result<Tensor>,
) -> Result<()> {
    let expected = reference();
    for dtype in [DType::F64, DType::F32] {
        let tolerance = if dtype == DType::F64 { 3e-11 } else { 2e-5 };
        let mut inputs = Vec::new();
        for (j, &shape) in shapes.iter().enumerate() {
            let data = if name == "polar" {
                if j == 0 {
                    vec![0., 1.5]
                } else {
                    vec![-1., 0.5, 2.5]
                }
            } else {
                (0..shape.iter().product())
                    .map(|i: usize| ((i % 19 + j * 3) as f64 - 7.) / 8.)
                    .collect()
            };
            let t = Tensor::new_with_dtype(data, shape, dtype)?;
            t.set_requires_grad(true)?;
            inputs.push(t);
        }
        let y = op(&inputs)?;
        assert_eq!(y.shape(), output_shape, "{name}");
        assert_eq!(y.dtype(), dtype);
        let key = format!("{name}.out");
        close(&y, &expected[key.as_str()], tolerance, &key);
        let w = Tensor::new_with_dtype(
            (0..y.numel()).map(|i| (i % 7 + 1) as f64 / 8.).collect(),
            y.shape(),
            dtype,
        )?;
        let loss = y.square()?.add(&y)?.mul(&w)?.sum()?;
        for graph in [false, true] {
            let grads = loss.gradients(&inputs, None, graph)?;
            let mut directional = Tensor::full(&[], 0., dtype)?;
            for (j, g) in grads.iter().enumerate() {
                let key = format!("{name}.g{j}");
                close(g, &expected[key.as_str()], tolerance, &key);
                if graph {
                    let seed = Tensor::new_with_dtype(
                        (0..g.numel())
                            .map(|i| ((i % 11) as f64 - 3.) / 8.)
                            .collect(),
                        g.shape(),
                        dtype,
                    )?;
                    directional = directional.add(&g.mul(&seed)?.sum()?)?;
                }
            }
            if graph {
                for (j, h) in directional
                    .gradients(&inputs, None, false)?
                    .iter()
                    .enumerate()
                {
                    let key = format!("{name}.h{j}");
                    close(h, &expected[key.as_str()], tolerance, &key);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn coordinates_and_phase_match_torch_values_vjps_and_hvps() -> Result<()> {
    check("polar", &[&[2, 1], &[1, 3]], &[2, 3, 2], |x| {
        ComplexTensor::polar(&x[0], &x[1])?.to_interleaved()
    })?;
    check("angle", &[&[2, 3, 2]], &[2, 3], |x| {
        ComplexTensor::from_interleaved(&x[0])?.angle()
    })?;
    check("sgn", &[&[2, 3, 2]], &[2, 3, 2], |x| {
        ComplexTensor::from_interleaved(&x[0])?
            .sgn()?
            .to_interleaved()
    })?;
    check("adjoint", &[&[2, 2, 3, 2]], &[2, 3, 2, 2], |x| {
        ComplexTensor::from_interleaved(&x[0])?
            .adjoint()?
            .to_interleaved()
    })
}

#[test]
fn contractions_match_torch_values_vjps_and_hvps() -> Result<()> {
    type Contract = fn(&ComplexTensor, &ComplexTensor) -> Result<ComplexTensor>;
    type Case<'a> = (&'a str, &'a [usize], &'a [usize], &'a [usize], Contract);
    let cases: &[Case<'_>] = &[
        ("dot", &[3, 2], &[3, 2], &[2], ComplexTensor::dot),
        ("vdot", &[3, 2], &[3, 2], &[2], ComplexTensor::vdot),
        ("vecdot", &[2, 3, 1, 2], &[3, 4, 2], &[2, 4, 2], |x, y| {
            x.vecdot(y, 1)
        }),
        (
            "inner",
            &[2, 3, 2],
            &[4, 3, 2],
            &[2, 4, 2],
            ComplexTensor::inner,
        ),
        ("outer", &[2, 2], &[4, 2], &[2, 4, 2], ComplexTensor::outer),
        ("tensordot", &[2, 3, 4, 2], &[4, 2, 2], &[3, 2], |x, y| {
            x.tensordot(y, &[-1, 0], &[0, 1])
        }),
    ];
    for &(name, lhs, rhs, out, op) in cases {
        check(name, &[lhs, rhs], out, |x| {
            op(
                &ComplexTensor::from_interleaved(&x[0])?,
                &ComplexTensor::from_interleaved(&x[1])?,
            )?
            .to_interleaved()
        })?;
    }
    Ok(())
}

#[test]
fn phase_and_direction_gradient_dynamic_range_match_pytorch() -> Result<()> {
    let oracle = reference();
    for (dtype, dtype_name, small, large, tol) in [
        (DType::F64, "torch.float64", 1e-200, 1e200, 1e-13),
        (DType::F32, "torch.float32", 1e-25, 1e25, 1e-5),
    ] {
        let r = Tensor::new_with_dtype(vec![0., small, large], [3], dtype)?;
        let i = r.copy();
        r.set_requires_grad(true)?;
        i.set_requires_grad(true)?;
        let z = ComplexTensor::new(r.clone(), i.clone())?;
        let inputs = [r, i];
        for (name, out) in [("angle", z.angle()?), ("sgn", z.sgn()?.real().clone())] {
            let loss = out.sum()?;
            for graph in [false, true] {
                let g = loss.gradients(&inputs, None, graph)?;
                let check = |suffix: &str, parts: &[Tensor]| -> Result<()> {
                    let expected = &oracle[format!("{name}.{dtype_name}.{suffix}").as_str()];
                    for (&a, &b) in Tensor::stack(parts, 1)?.data().iter().zip(expected) {
                        assert!(
                            a == b || a.is_nan() && b.is_nan() || (a - b).abs() <= tol * b.abs(),
                            "{name} {dtype_name}: {a} vs {b}"
                        );
                    }
                    Ok(())
                };
                check("extreme", &g)?;
                if name == "angle" && graph {
                    check("extreme_h", &g[1].sum()?.gradients(&inputs, None, false)?)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn packed_strides_signed_zeros_empty_vectors_and_validation() -> Result<()> {
    let strided = Tensor::arange(0., 12., 1., DType::F32)?
        .reshape(&[2, 2, 3])?
        .transpose(1, 2)?;
    let z = ComplexTensor::from_interleaved(&strided)?;
    assert_eq!(z.to_interleaved()?.data(), strided.data());
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let re = Tensor::new_with_dtype(vec![0., -0., -1., -1.], [4], dtype)?;
        let im = Tensor::new_with_dtype(vec![-0., 0., -0., 0.], [4], dtype)?;
        re.set_requires_grad(true)?;
        im.set_requires_grad(true)?;
        let z = ComplexTensor::new(re.clone(), im.clone())?;
        let phase = z.angle()?;
        assert!(phase.data()[0].is_sign_negative());
        assert!(phase.data()[1] > 3. && phase.data()[2] < -3. && phase.data()[3] > 3.);
        let first = phase
            .sum()?
            .gradients(&[re.clone(), im.clone()], None, false)?;
        assert_eq!(&first[0].data()[..2], &[0., 0.]);
        assert_eq!(&first[1].data()[..2], &[0., 0.]);
        let sign = z.sgn()?;
        assert_eq!(sign.real().data(), vec![0., 0., -1., -1.]);
        let first = sign
            .to_interleaved()?
            .sum()?
            .gradients(&[re, im], None, false)?;
        assert_eq!(&first[0].data()[..2], &[0., 0.]);
        assert_eq!(&first[1].data()[..2], &[0., 0.]);
    }
    let empty = ComplexTensor::from_real(&Tensor::zeros(&[0])?)?;
    assert_eq!(empty.vdot(&empty)?.to_interleaved()?.data(), vec![0., 0.]);
    assert_eq!(empty.outer(&empty)?.shape(), vec![0, 0]);
    assert!(empty.adjoint().is_err());
    assert!(ComplexTensor::from_interleaved(&Tensor::zeros(&[2, 3])?).is_err());
    assert!(ComplexTensor::from_interleaved(&Tensor::from_i64(vec![1, 2], [2])?).is_err());
    assert!(
        ComplexTensor::polar(&Tensor::full(&[], 1., DType::F32)?, &Tensor::scalar(1.)).is_err()
    );
    assert!(z.dot(&z).is_err());
    assert!(z.vecdot(&z, 3).is_err());
    assert!(z.tensordot(&z, &[0], &[]).is_err());
    let vector = ComplexTensor::from_real(&Tensor::full(&[2], 3., DType::F32)?)?;
    let wide_vector = ComplexTensor::from_real(&Tensor::full(&[2], -1., DType::F64)?)?;
    let wide_scalar = ComplexTensor::from_real(&Tensor::scalar(2.))?;
    assert_eq!(wide_scalar.inner(&vector)?.dtype(), DType::F32);
    assert_eq!(vector.outer(&wide_vector)?.dtype(), DType::F64);
    assert!(vector.dot(&wide_vector).is_err());
    assert!(wide_vector.inner(&vector).is_err());
    Ok(())
}
