use std::collections::HashMap;
use xiyiml::{DType, Result, Tensor, nn::*};
fn fixture() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/image_sampling_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (n, v) = l.split_once('=').unwrap();
            (
                n,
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
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{i}: {a} != {b}");
    }
}
fn tensor(shape: &[usize], offset: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i as f64 * 0.17 + offset).sin() * 0.8)
            .collect(),
        shape.to_vec(),
    )
}
fn grid(shape: &[usize]) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i as f64 * 0.47 + 0.2).sin() * 1.7)
            .collect(),
        shape.to_vec(),
    )
}
fn compare(name: &str, output: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let oracle = fixture();
    close(
        &output.data(),
        &oracle[format!("{name}.out").as_str()],
        2e-11,
    );
    let gradients = output
        .tanh()?
        .square()?
        .sum()?
        .gradients(inputs, None, false)?;
    for (i, g) in gradients.iter().enumerate() {
        close(&g.data(), &oracle[format!("{name}.g{i}").as_str()], 1e-10);
    }
    Ok(())
}
#[test]
fn grid_all_ranks_modes_padding_and_corners_match_pytorch() -> Result<()> {
    for d in [2, 3] {
        let shape = if d == 2 {
            vec![1, 2, 3, 4]
        } else {
            vec![1, 2, 2, 3, 4]
        };
        let gs = if d == 2 {
            vec![1, 2, 3, 2]
        } else {
            vec![1, 2, 2, 2, 3]
        };
        for (mode, mn) in [
            (GridSampleMode::Bilinear, "bilinear"),
            (GridSampleMode::Nearest, "nearest"),
            (GridSampleMode::Bicubic, "bicubic"),
        ] {
            if d == 3 && mode == GridSampleMode::Bicubic {
                continue;
            }
            for (padding, pn) in [
                (GridPaddingMode::Zeros, "zeros"),
                (GridPaddingMode::Border, "border"),
                (GridPaddingMode::Reflection, "reflection"),
            ] {
                for align in [false, true] {
                    let x = tensor(&shape, 0.3)?;
                    let g = grid(&gs)?;
                    let name = format!("grid{d}_{mn}_{pn}_{}", usize::from(align));
                    compare(&name, &grid_sample(&x, &g, mode, padding, align)?, &[x, g])?;
                }
            }
        }
    }
    Ok(())
}
#[test]
fn affine_grids_include_unit_dimensions_and_keep_theta_derivatives() -> Result<()> {
    for (d, size) in [(2, vec![2, 1, 2, 3]), (3, vec![2, 1, 2, 1, 3])] {
        for align in [false, true] {
            let theta = tensor(&[2, d, d + 1], 0.1)?;
            compare(
                &format!("affine{d}_{}", usize::from(align)),
                &affine_grid(&theta, &size, align)?,
                &[theta],
            )?;
        }
    }
    let theta = Tensor::parameter(vec![1., 0., 0., 0., 1., 0.], vec![1, 2, 3])?;
    let input = tensor(&[1, 1, 3, 4], 0.5)?;
    for align in [false, true] {
        let g = affine_grid(&theta, &[1, 1, 3, 4], align)?;
        close(
            &grid_sample(
                &input,
                &g,
                GridSampleMode::Bilinear,
                GridPaddingMode::Border,
                align,
            )?
            .data(),
            &input.data(),
            1e-12,
        );
    }
    Ok(())
}
fn grid_loss(
    x: &Tensor,
    g: &Tensor,
    mode: GridSampleMode,
    padding: GridPaddingMode,
) -> Result<Tensor> {
    grid_sample(x, g, mode, padding, false)?
        .tanh()?
        .square()?
        .sum()
}
#[test]
fn grid_piecewise_polynomial_graph_has_correct_input_grid_mixed_hvps() -> Result<()> {
    for (shape, gs, mode, pad) in [
        (
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 2],
            GridSampleMode::Bilinear,
            GridPaddingMode::Reflection,
        ),
        (
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 2],
            GridSampleMode::Bicubic,
            GridPaddingMode::Border,
        ),
        (
            vec![1, 1, 2, 3, 4],
            vec![1, 2, 2, 2, 3],
            GridSampleMode::Bilinear,
            GridPaddingMode::Zeros,
        ),
    ] {
        let x = tensor(&shape, 0.3)?;
        let g = grid(&gs)?;
        let dx = Tensor::full(&shape, 0.13, DType::F64)?;
        let dg = Tensor::full(&gs, -0.07, DType::F64)?;
        let first = grid_loss(&x, &g, mode, pad)?.gradients(&[x.clone(), g.clone()], None, true)?;
        let dot = first[0].mul(&dx)?.sum()?.add(&first[1].mul(&dg)?.sum()?)?;
        let hvp = dot.gradients(&[x.clone(), g.clone()], None, true)?;
        let eps = 1e-5;
        let mut ends = Vec::new();
        for sign in [-1.0, 1.0] {
            let xp = Tensor::parameter(
                x.data()
                    .iter()
                    .zip(dx.data())
                    .map(|(x, v)| x + sign * eps * v)
                    .collect(),
                shape.clone(),
            )?;
            let gp = Tensor::parameter(
                g.data()
                    .iter()
                    .zip(dg.data())
                    .map(|(x, v)| x + sign * eps * v)
                    .collect(),
                gs.clone(),
            )?;
            ends.push(grid_loss(&xp, &gp, mode, pad)?.gradients(&[xp, gp], None, false)?);
        }
        for i in 0..2 {
            let numeric: Vec<_> = ends[1][i]
                .data()
                .iter()
                .zip(ends[0][i].data())
                .map(|(a, b)| (a - b) / (2. * eps))
                .collect();
            close(&hvp[i].data(), &numeric, 3e-6);
        }
        let third = hvp[0]
            .sum()?
            .add(&hvp[1].sum()?)?
            .gradients(&[x, g], None, false)?;
        assert!(third.iter().flat_map(Tensor::data).all(f64::is_finite));
    }
    Ok(())
}
#[test]
fn max_unpool_all_ranks_values_and_gradients_match_pytorch() -> Result<()> {
    let oracle = fixture();
    for (d, original, pooled) in [
        (1, vec![1, 2, 7], vec![1, 2, 3]),
        (2, vec![1, 2, 5, 7], vec![1, 2, 2, 3]),
        (3, vec![1, 1, 3, 5, 7], vec![1, 1, 1, 2, 3]),
    ] {
        let name = format!("unpool{d}");
        let x = Tensor::parameter(oracle[format!("{name}.input").as_str()].clone(), pooled)?;
        let indices: Vec<_> = oracle[format!("{name}.indices").as_str()]
            .iter()
            .map(|&x| x as usize)
            .collect();
        let unpool = MaxUnpoolNd::new(PoolConfig::new(vec![2; d]))?;
        let y = unpool.forward(&x, &indices, Some(&original))?;
        compare(&name, &y, std::slice::from_ref(&x))?;
        let h = y.square()?.sum()?.hessian(&x)?;
        let n = x.numel();
        for (i, &v) in h.data().iter().enumerate() {
            assert_eq!(v, if i / n == i % n { 2. } else { 0. });
        }
    }
    assert!(MaxUnpool2d::new(PoolConfig::new(vec![2])).is_err());
    Ok(())
}
#[test]
fn lp_pool_signed_powers_ceil_and_parameter_free_higher_derivatives() -> Result<()> {
    for (d, shape) in [
        (1, vec![1, 2, 5]),
        (2, vec![1, 1, 3, 5]),
        (3, vec![1, 1, 3, 3, 5]),
    ] {
        for p in [1.5, 2., 3.] {
            for ceil in [false, true] {
                let values = tensor(&shape, 0.3)?
                    .data()
                    .iter()
                    .map(|x| x.abs() + 0.2)
                    .collect();
                let x = Tensor::parameter(values, shape.clone())?;
                let mut config = PoolConfig::new(vec![2; d]);
                config.ceil_mode = ceil;
                let pool = LpPoolNd::new(p, config)?;
                compare(
                    &format!("lp{d}_{p:0.1}_{}", usize::from(ceil)),
                    &pool.forward(&x)?,
                    std::slice::from_ref(&x),
                )?;
                let hvp =
                    pool.forward(&x)?
                        .square()?
                        .sum()?
                        .hvp(&x, &Tensor::ones(&shape)?, false)?;
                assert!(hvp.data().iter().all(|v| v.is_finite()));
            }
        }
    }
    let x = Tensor::parameter(vec![0.; 4], vec![1, 1, 4])?;
    LpPool1d::new(2., PoolConfig::new(vec![2]))?
        .forward(&x)?
        .sum()?
        .backward()?;
    assert_eq!(x.grad().unwrap(), [0.; 4]);
    let signed = Tensor::new(vec![-1., -2.], vec![1, 1, 2])?;
    assert!(
        LpPool1d::new(3., PoolConfig::new(vec![2]))?
            .forward(&signed)?
            .data()[0]
            .is_nan()
    );
    Ok(())
}
#[test]
fn sampling_f32_empty_nan_and_error_contracts() -> Result<()> {
    let x = Tensor::new_with_dtype(vec![1., 2., 3., 4.], vec![1, 1, 2, 2], DType::F32)?;
    x.set_requires_grad(true)?;
    let g = Tensor::new_with_dtype(vec![f64::NAN, -1., 0., 0.], vec![1, 1, 2, 2], DType::F32)?;
    g.set_requires_grad(true)?;
    let y = grid_sample(
        &x,
        &g,
        GridSampleMode::Bilinear,
        GridPaddingMode::Zeros,
        false,
    )?;
    close(&y.data(), &[0.25, 2.5], 1e-6);
    assert_eq!(y.dtype(), DType::F32);
    y.sum()?.backward()?;
    assert_eq!(g.grad().unwrap()[0], 0.0);
    let empty = Tensor::full(&[0, 2, 3, 4], 0., DType::F64)?;
    let eg = Tensor::full(&[0, 2, 3, 2], 0., DType::F64)?;
    assert_eq!(
        grid_sample(
            &empty,
            &eg,
            GridSampleMode::Bicubic,
            GridPaddingMode::Reflection,
            true
        )?
        .shape(),
        [0, 2, 2, 3]
    );
    let far = Tensor::parameter(vec![20., 20.], vec![1, 1, 1, 2])?;
    let out = grid_sample(
        &x.to_dtype(DType::F64)?,
        &far,
        GridSampleMode::Bilinear,
        GridPaddingMode::Zeros,
        false,
    )?;
    assert_eq!(out.data(), [0.]);
    assert_eq!(
        out.gradients(std::slice::from_ref(&far), None, true)?[0].data(),
        [0., 0.]
    );
    assert!(
        grid_sample(
            &x,
            &Tensor::full(&[1, 1, 1, 2], f64::INFINITY, DType::F32)?,
            GridSampleMode::Bilinear,
            GridPaddingMode::Zeros,
            false
        )
        .is_err()
    );
    let unpool = MaxUnpool1d::new(PoolConfig::new(vec![2]))?;
    let values = Tensor::ones(&[1, 1, 2])?;
    assert!(unpool.forward(&values, &[0, 0], None).is_err());
    assert!(unpool.forward(&values, &[0, 99], None).is_err());
    assert!(unpool.forward(&values, &[0, 3], Some(&[9])).is_err());
    Ok(())
}

#[test]
fn area_resampling_all_ranks_and_pool_unpool_helpers() -> Result<()> {
    for (d, shape, size) in [
        (1, vec![1, 2, 5], vec![3]),
        (2, vec![1, 1, 3, 5], vec![2, 3]),
        (3, vec![1, 1, 3, 3, 5], vec![2, 2, 3]),
    ] {
        let x = tensor(&shape, 0.3)?;
        compare(
            &format!("area{d}"),
            &interpolate(&x, &size, InterpolationMode::Area, false)?,
            std::slice::from_ref(&x),
        )?;
    }
    let x = Tensor::parameter(vec![1., 3., 2., 4.], vec![1, 1, 4])?;
    let (pool, indices) = MaxPool1d::new(PoolConfig::new(vec![2]))?.forward_with_indices(&x)?;
    assert_eq!(indices, [1, 3]);
    assert_eq!(
        MaxUnpool1d::new(PoolConfig::new(vec![2]))?
            .forward(&pool, &indices, None)?
            .data(),
        [0., 3., 0., 4.]
    );
    Ok(())
}
