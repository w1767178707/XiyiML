use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    amp::{self, AutocastConfig},
    func::{self, GradOptions},
    nn::functional::{self as f, ConvOptions, ConvTransposeOptions, EmbeddingOptions},
};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/functional_nn_cpu.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('|').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|x| !x.is_empty())
                    .map(|x| x.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&actual, &expected)) in a.iter().zip(b).enumerate() {
        assert!(
            (actual - expected).abs() <= tol * (1.0 + expected.abs()),
            "{i}: {actual} != {expected} (tol {tol})"
        );
    }
}
fn param(shape: &[usize], shift: f64, dtype: DType) -> Result<Tensor> {
    let tensor = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| ((i * 37 + 3) * (i * 73 + 11) % 883) as f64 * 0.003 - 0.9 + shift)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    tensor.set_requires_grad(true)?;
    Ok(tensor)
}
fn check(name: &str, output: Tensor, inputs: &[Tensor]) -> Result<()> {
    let refs = fixtures();
    let tol = if output.dtype() == DType::F64 {
        2e-9
    } else {
        4e-4
    };
    close(&output.data(), &refs[&format!("{name}.out")[..]], tol);
    let grads = output.square()?.sum()?.gradients(inputs, None, true)?;
    let mut dot = Tensor::full(&[], 0.0, output.dtype())?;
    for (i, grad) in grads.iter().enumerate() {
        close(&grad.data(), &refs[&format!("{name}.g{i}")[..]], tol);
        let v = Tensor::new_with_dtype(
            (0..grad.numel()).map(|i| i as f64 * 0.03 + 0.2).collect(),
            grad.shape(),
            grad.dtype(),
        )?;
        dot = dot.add(&grad.mul(&v)?.sum()?)?;
    }
    for (i, h) in dot
        .gradients_with_zeros(inputs, None, false)?
        .iter()
        .enumerate()
    {
        close(&h.data(), &refs[&format!("{name}.h{i}")[..]], tol * 8.0);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
fn conv(
    dim: usize,
    transposed: bool,
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
) -> Result<Tensor> {
    match (dim, transposed) {
        (1, false) => f::conv1d(
            x,
            w,
            b,
            ConvOptions {
                stride: [2],
                padding: [1],
                dilation: [2],
                groups: 2,
            },
        ),
        (2, false) => f::conv2d(
            x,
            w,
            b,
            ConvOptions {
                stride: [2, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 2,
            },
        ),
        (3, false) => f::conv3d(
            x,
            w,
            b,
            ConvOptions {
                stride: [2, 1, 1],
                padding: [1; 3],
                dilation: [1; 3],
                groups: 2,
            },
        ),
        (1, true) => f::conv_transpose1d(
            x,
            w,
            b,
            ConvTransposeOptions {
                stride: [2],
                padding: [1],
                output_padding: [1],
                dilation: [2],
                groups: 2,
            },
        ),
        (2, true) => f::conv_transpose2d(
            x,
            w,
            b,
            ConvTransposeOptions {
                stride: [2, 1],
                padding: [1; 2],
                output_padding: [1, 0],
                dilation: [1; 2],
                groups: 2,
            },
        ),
        (3, true) => f::conv_transpose3d(
            x,
            w,
            b,
            ConvTransposeOptions {
                stride: [2, 1, 1],
                padding: [1; 3],
                output_padding: [1, 0, 0],
                dilation: [1; 3],
                groups: 2,
            },
        ),
        _ => unreachable!(),
    }
}

#[test]
fn six_explicit_convolutions_match_cpu_outputs_gradients_and_mixed_hvp() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for dim in 1..=3 {
            for transposed in [false, true] {
                for unbatched in [false, true] {
                    let mut xs = if unbatched { vec![2] } else { vec![1, 2] };
                    xs.extend(vec![4; dim]);
                    let mut ws = if transposed { vec![2, 2] } else { vec![4, 1] };
                    ws.extend(vec![2; dim]);
                    let x = param(&xs, 0.1, dtype)?;
                    let w = param(&ws, -0.2, dtype)?;
                    let b = param(&[4], 0.3, dtype)?;
                    let output = conv(dim, transposed, &x, &w, Some(&b))?;
                    assert_eq!(output.ndim(), dim + if unbatched { 1 } else { 2 });
                    let name =
                        format!("{}{dim}{suffix}", if transposed { "trans" } else { "conv" });
                    check(&name, output, &[x, w, b])?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn functional_norms_match_native_affine_gradients_and_hvp() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for kind in ["layer", "group", "rms"] {
            let x = param(
                if kind == "group" {
                    &[2, 4, 3]
                } else {
                    &[2, 2, 3]
                },
                0.1,
                dtype,
            )?;
            let w = param(if kind == "group" { &[4] } else { &[2, 3] }, 1.2, dtype)?;
            let b = param(&w.shape(), 0.3, dtype)?;
            let output = match kind {
                "layer" => f::layer_norm(&x, &[2, 3], Some(&w), Some(&b), 1e-4)?,
                "group" => f::group_norm(&x, 2, Some(&w), Some(&b), 1e-4)?,
                _ => f::rms_norm(&x, &[2, 3], Some(&w), Some(1e-4))?,
            };
            let inputs = if kind == "rms" {
                vec![x, w]
            } else {
                vec![x, w, b]
            };
            check(&format!("{kind}{suffix}"), output, &inputs)?;
        }
    }
    Ok(())
}

#[test]
fn embedding_padding_and_frequency_match_native_including_higher_order() -> Result<()> {
    let ids = Tensor::from_i64(vec![1, 0, 1, 4, 3, 4], vec![2, 3])?;
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for padding in [false, true] {
            for freq in [false, true] {
                let w = param(&[5, 3], 0.3, dtype)?;
                let version = w.version();
                let output = f::embedding(
                    &ids,
                    &w,
                    EmbeddingOptions {
                        padding_idx: padding.then_some(-1),
                        scale_grad_by_freq: freq,
                    },
                )?;
                assert_eq!(w.version(), version);
                // Functional padding_idx suppresses the gradient but does not
                // overwrite a stored nonzero padding row.
                close(&output.data()[9..12], &w.data()[12..15], 0.0);
                check(
                    &format!("emb{}{}{suffix}", u8::from(padding), u8::from(freq)),
                    output,
                    &[w],
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn half_normalization_and_cpu_autocast_keep_explicit_f32_weight_gradients() -> Result<()> {
    let refs = fixtures();
    for (dtype, suffix) in [(DType::F16, "16"), (DType::BF16, "bf")] {
        let x = param(&[2, 2, 3], 0.1, dtype)?;
        let w = param(&[2, 3], 1.2, DType::F32)?;
        let b = param(&[2, 3], 0.3, DType::F32)?;
        let y = f::layer_norm(&x, &[2, 3], Some(&w), Some(&b), 1e-4)?;
        assert_eq!(y.dtype(), dtype);
        close(&y.data(), &refs[&format!("layer{suffix}.out")[..]], 0.01);
        let rms = f::rms_norm(&x, &[2, 3], None, None)?;
        close(&rms.data(), &refs[&format!("rms{suffix}.out")[..]], 0.01);
        let grads = y
            .to_dtype(DType::F32)?
            .square()?
            .sum()?
            .gradients(&[x, w, b], None, true)?;
        assert_eq!(grads[1].dtype(), DType::F32);
        assert!(grads.iter().all(|g| g.data().iter().all(|v| v.is_finite())));
    }
    let x = param(&[2, 1, 4], 0.1, DType::F32)?;
    let w = param(&[2, 1, 2], -0.2, DType::F32)?;
    let version = w.version();
    let output = amp::autocast(AutocastConfig::default(), || {
        f::conv1d(&x, &w, None, ConvOptions::default())
    })?;
    assert_eq!(output.dtype(), DType::BF16);
    let grad = output.to_dtype(DType::F32)?.square()?.sum()?.gradients(
        std::slice::from_ref(&w),
        None,
        false,
    )?;
    assert_eq!(grad[0].dtype(), DType::F32);
    assert!(grad[0].data().iter().any(|v| v.abs() > 0.0));
    assert_eq!(version, w.version());
    Ok(())
}

fn meta_loss(weight: &Tensor, create_graph: bool) -> Result<Tensor> {
    let x = Tensor::new(vec![0.2, 0.5, -0.4], vec![1, 1, 3])?;
    let y = f::conv1d(&x, weight, None, ConvOptions::default())?;
    let grad = y
        .square()?
        .mean()?
        .gradients(std::slice::from_ref(weight), None, create_graph)?
        .remove(0);
    let updated = weight.sub(&grad.scale(0.1)?)?;
    f::conv1d(&x, &updated, None, ConvOptions::default())?
        .add_scalar(-0.7)?
        .square()?
        .mean()
}

#[test]
fn explicit_convolution_composes_with_vmap_and_differentiable_inner_updates() -> Result<()> {
    let x = param(&[3, 1, 4], 0.1, DType::F64)?;
    let w = param(&[2, 1, 2], -0.2, DType::F64)?;
    let mapped = func::vmap(
        |xs| f::conv1d(&xs[0], &xs[1], None, ConvOptions::default()),
        &[x.clone(), w.clone()],
        &[Some(0), None],
        0,
    )?;
    let batched = f::conv1d(&x, &w, None, ConvOptions::default())?;
    close(&mapped.data(), &batched.data(), 1e-12);
    close(
        &mapped
            .square()?
            .sum()?
            .gradients(std::slice::from_ref(&w), None, false)?[0]
            .data(),
        &batched.square()?.sum()?.gradients(&[w], None, false)?[0].data(),
        1e-10,
    );
    let w = Tensor::parameter(vec![0.3, -0.2], vec![1, 1, 2])?;
    let analytic = func::grad(
        |xs| meta_loss(&xs[0], true),
        std::slice::from_ref(&w),
        &GradOptions::default(),
    )?
    .remove(0);
    let eps = 1e-5;
    let mut numeric = Vec::new();
    for i in 0..2 {
        let mut plus = w.data();
        let mut minus = plus.clone();
        plus[i] += eps;
        minus[i] -= eps;
        let plus = Tensor::parameter(plus, vec![1, 1, 2])?;
        let minus = Tensor::parameter(minus, vec![1, 1, 2])?;
        numeric.push(
            (meta_loss(&plus, false)?.item()? - meta_loss(&minus, false)?.item()?) / (2.0 * eps),
        );
    }
    close(&analytic.data(), &numeric, 1e-7);
    assert_eq!(w.data(), vec![0.3, -0.2]);
    Ok(())
}

#[test]
fn noncontiguous_explicit_inputs_and_weights_preserve_values_and_outer_graphs() -> Result<()> {
    let x = param(&[1, 2, 4, 4], 0.1, DType::F64)?.transpose(2, 3)?;
    let base = param(&[4, 1, 2, 2], -0.2, DType::F64)?;
    let w = base.transpose(2, 3)?.scale(0.5)?;
    let x_copy = Tensor::new(x.data(), x.shape())?;
    let w_copy = Tensor::new(w.data(), w.shape())?;
    let version = base.version();
    let output = conv(2, false, &x, &w, None)?;
    close(
        &output.data(),
        &conv(2, false, &x_copy, &w_copy, None)?.data(),
        0.0,
    );
    let grads = output
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&base), None, true)?;
    let h = grads[0]
        .sum()?
        .gradients(std::slice::from_ref(&base), None, false)?;
    assert!(h[0].data().iter().any(|&x| x != 0.0));
    assert_eq!(base.version(), version);
    let x = param(&[2, 3, 2], 0.1, DType::F64)?.transpose(1, 2)?;
    close(
        &f::layer_norm(&x, &[2, 3], None, None, 1e-5)?.data(),
        &f::layer_norm(
            &Tensor::new(x.data(), x.shape())?,
            &[2, 3],
            None,
            None,
            1e-5,
        )?
        .data(),
        0.0,
    );
    Ok(())
}

#[test]
fn embedding_scalar_empty_and_nonfinite_padding_seeds_are_well_defined() -> Result<()> {
    let table = Tensor::parameter(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2])?;
    let scalar = Tensor::from_i64(vec![1], vec![])?;
    assert_eq!(
        f::embedding(&scalar, &table, EmbeddingOptions::default())?.shape(),
        vec![2]
    );
    let empty = Tensor::from_i64(Vec::new(), vec![0, 2])?;
    let out = f::embedding(
        &empty,
        &table,
        EmbeddingOptions {
            padding_idx: Some(0),
            scale_grad_by_freq: true,
        },
    )?;
    assert_eq!(out.shape(), vec![0, 2, 2]);
    close(
        &out.sum()?
            .gradients(std::slice::from_ref(&table), None, false)?[0]
            .data(),
        &[0.0; 4],
        0.0,
    );
    let ids = Tensor::from_i64(vec![0, 1], vec![2])?;
    let out = f::embedding(
        &ids,
        &table,
        EmbeddingOptions {
            padding_idx: Some(0),
            scale_grad_by_freq: false,
        },
    )?;
    let seed = Tensor::new(vec![f64::NAN, f64::INFINITY, 2.0, 3.0], vec![2, 2])?;
    close(
        &out.gradients(&[table], Some(&seed), false)?[0].data(),
        &[0.0, 0.0, 2.0, 3.0],
        0.0,
    );
    Ok(())
}

#[test]
fn invalid_functional_configs_reject_without_parameter_mutation() -> Result<()> {
    let x = param(&[1, 2, 4], 0.1, DType::F64)?;
    let w = param(&[4, 1, 2], -0.2, DType::F64)?;
    let before = w.data();
    let version = w.version();
    assert!(
        f::conv1d(
            &x,
            &w,
            None,
            ConvOptions {
                groups: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        f::conv1d(
            &x,
            &w,
            None,
            ConvOptions {
                groups: 3,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        f::conv1d(
            &x,
            &w,
            Some(&Tensor::zeros(&[3])?),
            ConvOptions {
                groups: 2,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        f::conv1d(
            &x,
            &w,
            None,
            ConvOptions {
                stride: [0],
                groups: 2,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        f::conv_transpose1d(
            &x,
            &w,
            None,
            ConvTransposeOptions {
                output_padding: [1],
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(f::layer_norm(&x, &[4], None, None, -0.1).is_err());
    assert!(f::layer_norm(&x, &[3], None, None, 1e-4).is_err());
    assert!(f::group_norm(&x, 3, None, None, 1e-4).is_err());
    assert!(f::group_norm(&Tensor::ones(&[1, 2])?, 2, None, None, 1e-4).is_err());
    assert!(f::rms_norm(&x, &[], None, None).is_err());
    assert!(
        f::embedding(
            &Tensor::from_i64(vec![4], vec![])?,
            &w.reshape(&[4, 2])?,
            EmbeddingOptions::default()
        )
        .is_err()
    );
    assert!(
        f::embedding(
            &Tensor::zeros(&[2])?,
            &w.reshape(&[4, 2])?,
            EmbeddingOptions::default()
        )
        .is_err()
    );
    assert!(
        f::embedding(
            &Tensor::from_i64(vec![1], vec![])?,
            &w.reshape(&[4, 2])?,
            EmbeddingOptions {
                padding_idx: Some(-5),
                ..Default::default()
            }
        )
        .is_err()
    );
    assert_eq!(w.data(), before);
    assert_eq!(w.version(), version);
    Ok(())
}
