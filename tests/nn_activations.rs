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

#[path = "support/numeric.rs"]
mod numeric;

fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    numeric::parse(include_str!("fixtures/nn_activations_cpu.txt"))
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
    close(&numeric.data(), &fixture()["elu.limits_g"], 1e-12);
    close(&graph.data(), &numeric.data(), 1e-12);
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
    assert!(!soft[0].is_sign_negative());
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

#[test]
fn gelu_blocks_match_scalar_values_slopes_and_graph_on_strided_views() -> Result<()> {
    let mut values = (0..257)
        .map(|i| (i as f64 - 128.) * (2.5 / 128.))
        .collect::<Vec<_>>();
    values.extend([-8., -3.1, -0., 0., 2.50001, 4., 8.]);
    for dtype in [DType::F32, DType::F64, DType::F16, DType::BF16] {
        let x = param(values.clone(), vec![8, 33], dtype)?.transpose_dim(0, 1)?;
        let tol = match dtype {
            DType::F64 => 2e-13,
            DType::F32 => 3e-7,
            DType::F16 => 0.004,
            _ => 0.025,
        };
        for gelu in [Tensor::gelu, Tensor::gelu_tanh] {
            let y = gelu(&x)?;
            let mut expected = Vec::new();
            let mut slopes = Vec::new();
            // Singletons take the scalar tail path, including for F32/F64.
            for v in x.data() {
                let scalar = param(vec![v], vec![1], dtype)?;
                let z = gelu(&scalar)?;
                z.backward()?;
                expected.push(z.item()?);
                slopes.push(scalar.grad().unwrap()[0]);
            }
            close(
                &y.data(),
                &expected,
                if dtype == DType::F64 { 2e-14 } else { 0. },
            );
            assert_eq!(y.data(), gelu(&x.detach())?.data());
            let loss = y.sum()?;
            let grad = loss.gradients(std::slice::from_ref(&x), None, false)?;
            let replay = loss.gradients(std::slice::from_ref(&x), None, true)?;
            close(&grad[0].data(), &slopes, tol);
            close(&grad[0].data(), &replay[0].data(), tol);
            let hvp = loss.hvp(&x, &x.ones_like()?, false)?;
            assert!(hvp.data().iter().all(|v| v.is_finite()));
        }
    }
    Ok(())
}

#[test]
fn gelu_center_and_mixed_tail_blocks_preserve_f32_rounding() -> Result<()> {
    let xs = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::MIN_POSITIVE,
        -1.25,
        -1.25f32.next_down(),
        1.25,
        1.25f32.next_down(),
        -1.25f32.next_up(),
        1.25f32.next_up(),
        -2.5,
        2.5,
        8.,
        -1.0,
        0.7,
        2.5f32.next_up(),
        -8.,
        0.3,
        -2.,
    ];
    let x = Tensor::from_f32_values(xs.to_vec(), vec![xs.len()])?;
    x.set_requires_grad(true)?;
    let y = x.gelu()?;
    let seed = (1..=xs.len()).map(|i| 0.125 * i as f64).collect::<Vec<_>>();
    y.backward_with_grad(&seed)?;
    let values = y.data_f32_bits()?;
    let adjoints = x.grad().unwrap();
    for (i, v) in xs.into_iter().enumerate() {
        let scalar = Tensor::from_f32_values(vec![v], vec![1])?;
        scalar.set_requires_grad(true)?;
        let y = scalar.gelu()?;
        y.backward_with_grad(&[seed[i]])?;
        assert_eq!(values[i], y.data_f32_bits()?[0], "GELU at {v}");
        assert!((adjoints[i] - scalar.grad().unwrap()[0]).abs() < 2e-7);
    }
    Ok(())
}

#[test]
fn gelu_f32_dense_tiles_match_short_blocks_with_and_without_grad() -> Result<()> {
    let mut xs = (1..=259)
        .map(|i| ((f64::from(i) * 0.3).sin() + 0.12) as f32)
        .collect::<Vec<_>>();
    xs[32] = 0.002965; // Near a rounding midpoint, forcing a tile retry.
    xs[63] = -0.0;
    xs[87] = -1.25;
    xs[110] = 2.5f32.next_up(); // A mixed tile before two full central tiles.
    xs[192] = -2.5f32.next_up();
    xs[229] = 0.002965; // Retry in the last full tile before a scalar tail.
    let seed = (1..=xs.len()).map(|i| 0.125 * i as f64).collect::<Vec<_>>();
    let x = Tensor::from_f32_values(xs.clone(), vec![xs.len()])?;
    x.set_requires_grad(true)?;
    let y = x.gelu()?;
    y.backward_with_grad(&seed)?;
    let values = y.data_f32_bits()?;
    let grad = x.grad().unwrap();
    assert_eq!(values, x.detach().gelu()?.data_f32_bits()?);
    for (i, block) in xs.chunks(16).enumerate() {
        let range = i * 16..i * 16 + block.len();
        let a = Tensor::from_f32_values(block.to_vec(), vec![block.len()])?;
        a.set_requires_grad(true)?;
        let b = a.gelu()?;
        b.backward_with_grad(&seed[range.clone()])?;
        assert_eq!(values[range.clone()], b.data_f32_bits()?[..]);
        assert_eq!(grad[range], a.grad().unwrap()[..]);
    }
    Ok(())
}

#[test]
fn gelu_typed_vjp_rounds_once_and_merges_other_branches() -> Result<()> {
    let shape = vec![3, 1031];
    let n = shape.iter().product();
    let seed = Tensor::new_with_dtype(
        (0..n).map(|i| (i as f64 - 730.) / 31.).collect(),
        vec![1031, 3],
        DType::F32,
    )?
    .transpose(0, 1)?;
    for tanh in [false, true] {
        let x = param(
            (0..n).map(|i| (i as f64 - 1200.) / 175.).collect(),
            shape.clone(),
            DType::F32,
        )?;
        let y = if tanh { x.gelu_tanh()? } else { x.gelu()? };
        y.backward_with_grad(&seed.data())?;
        let expected: Vec<_> = x
            .grad()
            .unwrap()
            .into_iter()
            .map(|v| f64::from(v as f32))
            .collect();
        for _ in 0..2 {
            let dx = y
                .gradients(std::slice::from_ref(&x), Some(&seed), false)?
                .remove(0);
            assert_eq!(dx.dtype(), DType::F32);
            close(&dx.data(), &expected, 0.);
        }

        // Use two roots so one branch gets a typed seed and the other
        // leaves its partial gradient on the intermediate, in either order.
        let h = x.square()?;
        let a = if tanh { h.gelu_tanh()? } else { h.gelu()? };
        let b = h.square()?;
        let inputs = std::slice::from_ref(&x);
        let da = a.gradients(inputs, Some(&seed), false)?.remove(0);
        let db = b.gradients(inputs, Some(&seed), false)?.remove(0);
        for outputs in [[a.clone(), b.clone()], [b, a]] {
            let both =
                xiyiml::autograd::gradients(&outputs, inputs, &[Some(&seed), Some(&seed)], false)?;
            close(&both[0].data(), &da.add(&db)?.data(), 3e-7);
        }
    }
    Ok(())
}
