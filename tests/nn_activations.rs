use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{
        Celu, Elu, Hardshrink, LeakyRelu, Linear, Module, Sequential, Softmax2d, Softshrink,
        Threshold, Unflatten, functional,
    },
    optim::{Adam, Optimizer},
    random::Rng,
};

fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/nn_activations_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|line| {
            let (k, v) = line.split_once('|').unwrap();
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
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * (1. + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn param(data: Vec<f64>, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(data, shape, dtype)?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn check(name: &str, y: Tensor, x: &Tensor) -> Result<()> {
    let expected = fixture();
    let tol = if y.dtype() == DType::F64 { 2e-9 } else { 2e-5 };
    close(&y.data(), &expected[&format!("{name}.out")[..]], tol);
    let weights = Tensor::new_with_dtype(
        (0..y.numel()).map(|i| i as f64 * 0.02 + 0.7).collect(),
        y.shape(),
        y.dtype(),
    )?;
    let g = y
        .square()?
        .mul(&weights)?
        .sum()?
        .gradients(std::slice::from_ref(x), None, true)?
        .remove(0);
    close(&g.data(), &expected[&format!("{name}.g")[..]], tol);
    let direction = Tensor::new_with_dtype(
        (0..x.numel()).map(|i| i as f64 * 0.03 + 0.2).collect(),
        x.shape(),
        x.dtype(),
    )?;
    let h = g
        .mul(&direction)?
        .sum()?
        .gradients_with_zeros(std::slice::from_ref(x), None, true)?
        .remove(0);
    close(&h.data(), &expected[&format!("{name}.h")[..]], tol * 3.);
    let third = if h.requires_grad() {
        h.mul(&direction)?
            .sum()?
            .gradients_with_zeros(std::slice::from_ref(x), None, false)?
            .remove(0)
    } else {
        x.zeros_like()?
    };
    close(
        &third.data(),
        &expected[&format!("{name}.third")[..]],
        tol * 9.,
    );
    assert!(x.grad().is_none());
    Ok(())
}

#[test]
fn activations_noncontiguous_values_gradients_hvps_and_third_derivatives_match_pytorch()
-> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let x = param(
            vec![-2., -0.5, -0.2, -0., 0., 0.15, 0.5, 1.3, 2., -0.8, 0.2, 0.6],
            vec![3, 4],
            dtype,
        )?;
        let t = x.transpose(0, 1)?;
        for (name, y) in [
            ("celu", Celu::new(0.75)?.forward(&t)?),
            ("threshold", Threshold::new(0.15, -0.2)?.forward(&t)?),
            ("softshrink", Softshrink::default().forward(&t)?),
            ("hardshrink", Hardshrink::default().forward(&t)?),
            (
                "leaky",
                LeakyRelu {
                    negative_slope: 0.2,
                }
                .forward(&t)?,
            ),
            ("elu", Elu { alpha: 0.75 }.forward(&t)?),
        ] {
            check(&format!("{name}{suffix}"), y, &x)?;
        }
    }
    Ok(())
}

#[test]
fn image_channel_softmax_and_strided_unflatten_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for shape in [vec![3, 2, 2], vec![2, 3, 2, 2]] {
            let x = param(
                (0..shape.iter().product())
                    .map(|i| i as f64 * 0.13 - 0.8)
                    .collect(),
                shape.clone(),
                dtype,
            )?;
            let t = x.transpose_dim(-2, -1)?;
            let y = Softmax2d.forward(&t)?;
            let dim = if shape.len() == 3 { 0 } else { 1 };
            close(
                &y.sum_axis(dim, false)?.data(),
                &vec![1.; y.numel() / shape[dim]],
                2e-6,
            );
            check(&format!("softmax{}{suffix}", shape.len()), y, &x)?;
        }
        let x = param(
            (0..24).map(|i| i as f64 * 0.07 - 0.5).collect(),
            vec![2, 6, 2],
            dtype,
        )?;
        let view = x.transpose(0, 2)?;
        let layer = Unflatten::new(-2, vec![2, -1])?;
        let y = layer.forward(&view)?;
        assert_eq!(layer.dim(), -2);
        assert_eq!(layer.sizes(), &[2, -1]);
        assert_eq!(y.shape(), vec![2, 2, 3, 2]);
        assert_eq!(y.storage_id(), x.storage_id());
        check(&format!("unflatten{suffix}"), y, &x)?;
    }
    Ok(())
}

#[test]
fn activation_boundaries_nonfinite_values_and_masked_seed_selection() -> Result<()> {
    let x = Tensor::parameter(
        vec![
            f64::NEG_INFINITY,
            -0.5,
            -0.,
            0.,
            0.5,
            f64::INFINITY,
            f64::NAN,
        ],
        vec![7],
    )?;
    for (name, y) in [
        ("celu", functional::celu(&x, 0.75)?),
        ("threshold", functional::threshold(&x, 0.15, -0.2)?),
        ("softshrink", functional::softshrink(&x, 0.5)?),
        ("hardshrink", functional::hardshrink(&x, 0.5)?),
        ("leaky", x.leaky_relu(0.2)?),
    ] {
        close(&y.data(), &fixture()[&format!("{name}.limits")[..]], 1e-12);
        let first = y
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?
            .remove(0);
        let graph = y
            .sum()?
            .gradients(std::slice::from_ref(&x), None, true)?
            .remove(0);
        close(
            &first.data(),
            &fixture()[&format!("{name}.limits_g")[..]],
            1e-12,
        );
        close(&graph.data(), &first.data(), 1e-12);
    }
    let elu = x.elu(0.75)?;
    close(&elu.data(), &fixture()["elu.limits"], 1e-12);
    let numeric = elu
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    let graph = elu
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    close(&numeric.data()[..6], &fixture()["elu.limits_g"][..6], 1e-12);
    close(&graph.data(), &numeric.data(), 1e-12);
    // Preserve the pre-existing ELU numeric rule at NaN (NaN slope). Native
    // Torch selects its positive derivative there; no NaN-input AD parity is
    // claimed for this older Tensor operation.
    assert!(numeric.data()[6].is_nan());
    assert_eq!(fixture()["elu.limits_g"][6], 1.);
    let zeros = Tensor::parameter(vec![-0.5, 0., 0.5], vec![3])?;
    for y in [
        functional::threshold(&zeros, 0.5, -1.)?,
        functional::softshrink(&zeros, 0.5)?,
        functional::hardshrink(&zeros, 0.5)?,
    ] {
        let seed = Tensor::full(&[3], f64::NAN, DType::F64)?;
        assert_eq!(
            y.gradients(std::slice::from_ref(&zeros), Some(&seed), false)?[0].data(),
            vec![0.; 3]
        );
        assert_eq!(
            y.gradients(std::slice::from_ref(&zeros), Some(&seed), true)?[0].data(),
            vec![0.; 3]
        );
    }
    let soft = functional::softshrink(&zeros, 0.5)?.data();
    assert!(soft[0].is_sign_negative());
    assert!(!soft[1].is_sign_negative());
    Ok(())
}

#[test]
fn celu_uses_analytic_alpha_and_zero_boundary_convention() -> Result<()> {
    let x = Tensor::parameter(vec![-0.8, -0.2, 0., 0.3], vec![4])?;
    let y = functional::celu(&x, 0.7)?;
    close(&y.data(), &fixture()["analytic_alpha.out"], 1e-14);
    let first = y
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    close(&first.data(), &fixture()["analytic_alpha.first"], 1e-14);
    let second = first
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    close(&second.data(), &fixture()["analytic_alpha.second"], 1e-14);
    let extremes = Tensor::parameter(vec![-1_000., 0., 1_000.], vec![3])?;
    for y in [functional::celu(&extremes, 0.75)?, extremes.elu(0.75)?] {
        let g = y
            .sum()?
            .gradients(std::slice::from_ref(&extremes), None, true)?
            .remove(0);
        assert!(g.data().iter().all(|x| x.is_finite()));
        assert!(
            g.sum()?
                .gradients(std::slice::from_ref(&extremes), None, false)?[0]
                .data()
                .iter()
                .all(|x| x.is_finite())
        );
    }
    // A scalar reciprocal would overflow, but 0/alpha and its first slope are valid.
    let zero = Tensor::parameter(vec![0.], vec![1])?;
    assert_eq!(
        functional::celu(&zero, f64::from_bits(1))?
            .sum()?
            .gradients(&[zero], None, true)?[0]
            .data(),
        vec![1.]
    );
    Ok(())
}

#[test]
fn half_storage_float_gradients_and_selection_bits_are_preserved() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let boundary = param(vec![0.15, -0.15, 0.4, -0.4, 0.], vec![5], dtype)?;
        let suffix = if dtype == DType::F16 { "16" } else { "bf16" };
        for (name, y) in [
            ("celu", functional::celu(&boundary, 0.75)?),
            ("threshold", functional::threshold(&boundary, 0.15, -0.2)?),
            ("softshrink", functional::softshrink(&boundary, 0.15)?),
            ("hardshrink", functional::hardshrink(&boundary, 0.15)?),
        ] {
            close(
                &y.data(),
                &fixture()[&format!("{name}{suffix}.out")[..]],
                0.005,
            );
            let numeric = y
                .sum()?
                .gradients(std::slice::from_ref(&boundary), None, false)?
                .remove(0);
            let graph = y
                .sum()?
                .gradients(std::slice::from_ref(&boundary), None, true)?
                .remove(0);
            close(
                &numeric.data(),
                &fixture()[&format!("{name}{suffix}.g")[..]],
                0.005,
            );
            close(&graph.data(), &numeric.data(), 0.005);
        }
        let x = param(vec![-1., -0.25, 0., 0.75], vec![4], dtype)?;
        for y in [
            functional::celu(&x, 0.75)?,
            functional::threshold(&x, 0., -0.5)?,
            functional::softshrink(&x, 0.5)?,
            functional::hardshrink(&x, 0.5)?,
            x.leaky_relu(0.25)?,
            x.elu(0.75)?,
        ] {
            assert_eq!(y.dtype(), dtype);
            let first = y
                .square()?
                .sum()?
                .gradients(std::slice::from_ref(&x), None, true)?
                .remove(0);
            assert_eq!(first.dtype(), dtype);
            assert!(first.data().iter().all(|v| v.is_finite()));
            assert!(
                first
                    .sum()?
                    .gradients_with_zeros(std::slice::from_ref(&x), None, false)?[0]
                    .data()
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
        let bits = vec![0x8000, 0x7c01, 0x7f81, 0xffff];
        let raw = if dtype == DType::F16 {
            Tensor::from_f16_bits(bits.clone(), vec![4])?
        } else {
            Tensor::from_bf16_bits(bits.clone(), vec![4])?
        };
        for y in [
            functional::threshold(&raw, -1., 0.)?,
            functional::hardshrink(&raw, 0.)?,
        ] {
            let observed = if dtype == DType::F16 {
                y.data_f16_bits()?
            } else {
                y.data_bf16_bits()?
            };
            assert_eq!(&observed[1..], &bits[1..]);
        }
    }
    Ok(())
}

#[test]
fn half_vjps_preserve_tiny_slopes_until_after_large_incoming_cotangents() -> Result<()> {
    for (dtype, suffix) in [(DType::F16, "16"), (DType::BF16, "bf16")] {
        for (name, v) in [
            ("tiny_leaky", -1.),
            ("tiny_elu", 0.),
            ("tail_elu", -20.),
            ("tail_celu", -20.),
        ] {
            let x = param(vec![v], vec![1], dtype)?;
            let y = match name {
                "tiny_leaky" => x.leaky_relu(1e-8)?,
                "tiny_elu" => x.elu(1e-8)?,
                "tail_elu" => x.elu(0.75)?,
                _ => functional::celu(&x, 0.75)?,
            };
            close(
                &y.data(),
                &fixture()[&format!("{name}{suffix}.out")[..]],
                0.,
            );
            let seed = Tensor::full(&[1], 65504., dtype)?;
            let numeric = y
                .gradients(std::slice::from_ref(&x), Some(&seed), false)?
                .remove(0);
            let graph = y
                .gradients(std::slice::from_ref(&x), Some(&seed), true)?
                .remove(0);
            close(
                &numeric.data(),
                &fixture()[&format!("{name}{suffix}.g")[..]],
                0.,
            );
            close(&graph.data(), &numeric.data(), 0.);
            assert!(graph.item()? > 0.);
        }
    }
    Ok(())
}

#[test]
fn empty_shapes_invalid_options_and_nonfloating_policy() -> Result<()> {
    let empty = Tensor::new(vec![], vec![2, 0])?;
    for y in [
        Celu::default().forward(&empty)?,
        Threshold::new(0., 0.)?.forward(&empty)?,
        Softshrink::default().forward(&empty)?,
        Hardshrink::default().forward(&empty)?,
    ] {
        assert_eq!(y.shape(), vec![2, 0]);
    }
    assert_eq!(
        Softmax2d
            .forward(&Tensor::new(vec![], vec![2, 0, 3, 2])?)?
            .shape(),
        vec![2, 0, 3, 2]
    );
    for invalid in [f64::NAN, f64::INFINITY, -1., 0.] {
        assert!(Celu::new(invalid).is_err());
    }
    for invalid in [f64::NAN, f64::INFINITY, -1.] {
        assert!(Softshrink::new(invalid).is_err());
        assert!(Hardshrink::new(invalid).is_err());
    }
    assert!(Threshold::new(f64::INFINITY, 0.).is_err());
    assert!(Threshold::new(0., f64::NAN).is_err());
    let half = Tensor::full(&[1], 1., DType::F16)?;
    assert!(functional::threshold(&half, 0., 1e10).is_err());
    assert!(functional::threshold(&half, 1e100, 0.).is_err());
    assert!(functional::softshrink(&half, 1e10).is_err());
    assert!(functional::hardshrink(&half, 1e10).is_err());
    let f32 = Tensor::full(&[1], 1., DType::F32)?;
    assert!(functional::threshold(&f32, 1e100, 0.).is_err());
    assert!(functional::softshrink(&f32, 1e100).is_err());
    assert!(Unflatten::new(0, vec![]).is_err());
    assert!(Unflatten::new(0, vec![-1, -1]).is_err());
    assert!(Unflatten::new(0, vec![-2, 2]).is_err());
    assert!(
        Unflatten::new(0, vec![2, 3])?
            .forward(&Tensor::new(vec![0.; 5], vec![5])?)
            .is_err()
    );
    assert!(
        Softmax2d
            .forward(&Tensor::new(vec![0.; 4], vec![2, 2])?)
            .is_err()
    );
    let integer = Tensor::from_i64(vec![1, 2], vec![2])?;
    for y in [
        functional::celu(&integer, 1.),
        functional::threshold(&integer, 0., 0.),
        functional::softshrink(&integer, 0.5),
        functional::hardshrink(&integer, 0.5),
    ] {
        assert!(y.is_err());
    }
    assert_eq!(
        Unflatten::new(0, vec![1, -1])?
            .forward(&integer)?
            .data_i64()?,
        vec![1, 2]
    );
    Ok(())
}

#[test]
fn sequential_layers_train_and_keep_parameter_registration() -> Result<()> {
    let mut rng = Rng::new(1306);
    let mut model = Sequential::new()
        .add(Linear::new(2, 12, true, &mut rng)?)
        .add(Unflatten::new(-1, vec![3, 2, 2])?)
        .add(Celu::default())
        .add(Softshrink::new(0.05)?)
        .add(Softmax2d);
    let x = Tensor::new(vec![-1., 0.2, -0.3, 0.8, 0.4, -0.2, 1., 0.6], vec![4, 2])?;
    let target = Tensor::new(
        (0..48)
            .map(|i| if (i / 4) % 3 == 0 { 0.8 } else { 0.1 })
            .collect(),
        vec![4, 3, 2, 2],
    )?;
    let initial = loss::mse(&model.forward(&x)?, &target)?.item()?;
    let mut optimizer = Adam::new(model.parameters(), 0.04)?;
    for _ in 0..100 {
        optimizer.zero_grad();
        loss::mse(&model.forward(&x)?, &target)?.backward()?;
        optimizer.step()?;
    }
    assert!(loss::mse(&model.forward(&x)?, &target)?.item()? < initial * 0.6);
    assert_eq!(model.named_parameters().len(), 2);
    model.eval();
    let evaluated = model.forward(&x)?;
    model.train();
    assert_eq!(model.forward(&x)?.data(), evaluated.data());
    assert!(Celu::default().parameters().is_empty());
    assert!(Softmax2d.state_dict().is_empty());
    let objective = model.forward(&x)?.square()?.sum()?;
    let weights = model.parameters().remove(0);
    assert!(
        objective
            .hvp(&weights, &weights.ones_like()?, false)?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    Ok(())
}
