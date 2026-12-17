use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor, tensor::ScatterReduction};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/tensor_extensions_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (name, values) = l.split_once('|').unwrap();
            (
                name,
                if values.is_empty() {
                    vec![]
                } else {
                    values.split(',').map(|s| s.parse().unwrap()).collect()
                },
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() < 1e-9 * (1. + b.abs()),
            "index{i}: {a} != {b}"
        );
    }
}
fn tensor(shape: &[usize], shift: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i % 7) as f64 * 0.17 - 0.4 + shift)
            .collect(),
        shape.to_vec(),
    )
}
fn check(name: &str, output: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let fixture = fixtures();
    close(&output.data(), &fixture[&format!("{name}.out")[..]]);
    let gradients = output.square()?.sum()?.gradients(inputs, None, true)?;
    let mut directional = Tensor::full(&[], 0., DType::F64)?;
    for (i, g) in gradients.iter().enumerate() {
        close(&g.data(), &fixture[&format!("{name}.g{i}")[..]]);
        let direction = Tensor::new(
            (0..g.numel()).map(|j| j as f64 * 0.03 + 0.2).collect(),
            g.shape(),
        )?;
        directional = directional.add(&g.mul(&direction)?.sum()?)?;
    }
    let products = directional.gradients_with_zeros(inputs, None, false)?;
    for (i, h) in products.iter().enumerate() {
        close(&h.data(), &fixture[&format!("{name}.h{i}")[..]]);
    }
    assert!(inputs.iter().all(|t| t.grad().is_none()));
    Ok(())
}

#[test]
fn einsum_ellipsis_implicit_diagonal_and_mixed_hvps_match_pytorch() -> Result<()> {
    let cases = [
        ("...ij,...jk->...ik", vec![vec![2, 1, 2, 3], vec![3, 3, 2]]),
        ("...ii->...", vec![vec![2, 3, 3]]),
        ("ji", vec![vec![2, 3]]),
        ("...ij,...ij->", vec![vec![2, 2, 2], vec![2, 2]]),
        ("ij,jk", vec![vec![2, 3], vec![3, 2]]),
        ("iji->j", vec![vec![2, 3, 2]]),
    ];
    for (i, (equation, shapes)) in cases.iter().enumerate() {
        let xs = shapes
            .iter()
            .enumerate()
            .map(|(j, s)| tensor(s, 0.11 * j as f64))
            .collect::<Result<Vec<_>>>()?;
        check(&format!("einsum{i}"), &Tensor::einsum(equation, &xs)?, &xs)?;
    }
    Ok(())
}

#[test]
fn scatter_reductions_duplicates_ties_zeros_and_mixed_hvps_match_pytorch() -> Result<()> {
    let reductions = [
        ("sum", ScatterReduction::Sum),
        ("prod", ScatterReduction::Product),
        ("mean", ScatterReduction::Mean),
        ("amax", ScatterReduction::Amax),
        ("amin", ScatterReduction::Amin),
    ];
    let index = Tensor::from_i64(vec![0, 0, 1, 2, 1, 1, 0, 0], vec![2, 4])?;
    for (name, r) in reductions {
        for include in [false, true] {
            let base = Tensor::parameter(vec![2., 3., 7., 5., 0., 1.], vec![2, 3])?;
            let source = Tensor::parameter(vec![2., 2., 0., -1., 3., 4., 0., 1.], vec![2, 4])?;
            let out = base.scatter_reduce(1, &index, &source, r, include)?;
            check(
                &format!("scatter.{name}.{}", usize::from(include)),
                &out,
                &[base, source],
            )?;
        }
    }
    Ok(())
}

#[test]
fn index_put_broadcast_negative_duplicates_and_cross_derivatives_match_pytorch() -> Result<()> {
    let x = tensor(&[3, 4, 2], 0.)?;
    let values = tensor(&[2, 3, 1], 0.5)?;
    let indices = [
        Tensor::from_i64(vec![0, -1], vec![2, 1])?,
        Tensor::from_i64(vec![1, 2, 1], vec![1, 3])?,
    ];
    let output = x.index_put(&indices, &values, true)?;
    check("put", &output, &[x.clone(), values.clone()])?;
    let selected = x.index(&indices)?;
    assert_eq!(selected.shape(), [2, 3, 2]);
    close(
        &selected.data(),
        &[
            x.data()[2..6].to_vec(),
            x.data()[2..4].to_vec(),
            x.data()[18..22].to_vec(),
            x.data()[18..20].to_vec(),
        ]
        .concat(),
    );
    let index_hessian = selected.square()?.sum()?.hessian(&x)?;
    assert_eq!(index_hessian.data()[2 * x.numel() + 2], 4.);
    assert!(x.index_put(&indices, &values, false).is_err());
    let selected = x.index_put(
        &[Tensor::from_i64(vec![2], vec![1])?],
        &Tensor::full(&[1, 4, 2], 3., DType::F64)?,
        false,
    )?;
    selected.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [vec![1.; 16], vec![0.; 8]].concat());
    Ok(())
}

#[test]
fn integer_indexing_transforms_and_contractions_keep_full_precision() -> Result<()> {
    let q = (1i64 << 53) + 1;
    let x = Tensor::from_i64(vec![q, q + 1, q + 2, q + 3, q + 4, q + 5], vec![2, 3])?;
    let transposed = x.transpose(0, 1)?;
    assert_eq!(
        transposed.flip(&[0, 1])?.data_i64()?,
        vec![q + 5, q + 2, q + 4, q + 1, q + 3, q]
    );
    assert_eq!(
        x.roll(&[1], &[])?.data_i64()?,
        vec![q + 5, q, q + 1, q + 2, q + 3, q + 4]
    );
    assert_eq!(x.tile(&[2])?.shape(), [2, 6]);
    assert_eq!(transposed.diagonal(0, 0, 1)?.data_i64()?, vec![q, q + 4]);
    assert_eq!(x.diagonal(0, 0, 1)?.storage_id(), x.storage_id());
    assert_eq!(
        Tensor::einsum("ij->ji", std::slice::from_ref(&x))?.data_i64()?,
        transposed.data_i64()?
    );
    let a = Tensor::from_i64(vec![q, 2], vec![2])?;
    let b = Tensor::from_i64(vec![1, 3], vec![2])?;
    assert_eq!(Tensor::einsum("i,i->", &[a, b])?.data_i64()?, vec![q + 6]);
    let base = Tensor::from_i64(vec![q, 0], vec![2])?;
    let source = Tensor::from_i64(vec![1, 2], vec![2])?;
    let index = Tensor::from_i64(vec![0, 0], vec![2])?;
    assert_eq!(
        base.scatter_reduce(0, &index, &source, ScatterReduction::Sum, true)?
            .data_i64()?,
        vec![q + 3, 0]
    );
    assert_eq!(
        Tensor::from_i64(vec![-4, 7], vec![2])?
            .scatter_reduce(
                0,
                &index,
                &Tensor::from_i64(vec![1, -2], vec![2])?,
                ScatterReduction::Mean,
                true
            )?
            .data_i64()?,
        vec![-2, 7]
    );
    assert_eq!(
        base.index_add(0, &[0, 0], &source, 2.)?.data_i64()?,
        vec![q + 6, 0]
    );
    assert_eq!(
        base.index_copy(0, &[1], &Tensor::from_i64(vec![q + 10], vec![1])?)?
            .data_i64()?,
        vec![q, q + 10]
    );
    Ok(())
}

#[test]
fn diagonal_embedding_meshgrid_splitting_and_boolean_values_are_exact() -> Result<()> {
    let x = Tensor::parameter((0..24).map(|i| i as f64).collect(), vec![2, 3, 4])?;
    let d = x.diagonal(1, -2, -1)?;
    assert_eq!(d.shape(), [2, 3]);
    assert_eq!(d.data(), [1., 6., 11., 13., 18., 23.]);
    assert_eq!(d.diag_embed(1, -1, -2)?.shape(), [2, 4, 4]);
    close(
        &d.diag_embed(-1, 1, 2)?.diagonal(-1, 1, 2)?.data(),
        &d.data(),
    );
    let pieces = x.split_with_sizes(&[0, 1, 2], 1)?;
    assert_eq!(pieces.len(), 3);
    assert_eq!(pieces[0].shape(), [2, 0, 4]);
    assert_eq!(x.unbind(0)?.len(), 2);
    let a = Tensor::from_i64(vec![2, 4], vec![2])?;
    let b = Tensor::from_i64(vec![6, 8, 10], vec![3])?;
    let mesh = Tensor::meshgrid(&[a, b], true)?;
    assert_eq!(mesh[0].shape(), [3, 2]);
    assert_eq!(mesh[0].data_i64()?, vec![2, 4, 2, 4, 2, 4]);
    assert_eq!(mesh[1].data_i64()?, vec![6, 6, 8, 8, 10, 10]);
    let boolean = Tensor::from_bool(vec![true, false, true, false], vec![2, 2])?;
    assert_eq!(boolean.diagonal(0, 0, 1)?.data_bool()?, vec![true, false]);
    assert_eq!(
        boolean.flip(&[1])?.data_bool()?,
        vec![false, true, false, true]
    );
    let eye = Tensor::from_bool(vec![true, false], vec![2])?.diag(1)?;
    assert_eq!(
        eye.data_bool()?,
        vec![false, true, false, false, false, false, false, false, false]
    );
    Ok(())
}

#[test]
fn zero_safe_products_and_index_copy_add_support_third_derivatives() -> Result<()> {
    let x = Tensor::parameter(vec![0., 0., 2.], vec![3])?;
    let product = x.prod()?;
    assert_eq!(product.item()?, 0.);
    assert_eq!(
        product.hessian(&x)?.data(),
        vec![0., 2., 0., 2., 0., 0., 0., 0., 0.]
    );
    let y = Tensor::parameter(vec![0.4, -0.7, 1.2], vec![3])?;
    let selected =
        y.index_copy(0, &[1, 2], &y.narrow(0, 0, 2)?)?
            .index_add(0, &[0, 0, 2], &y, 0.5)?;
    let composed = Tensor::concat(&[selected.narrow(0, 1, 2)?, selected.narrow(0, 0, 1)?], 0)?
        .powf(3.)?
        .sum()?;
    let first = composed
        .gradients(std::slice::from_ref(&y), None, true)?
        .remove(0);
    let second = first
        .sum()?
        .gradients(std::slice::from_ref(&y), None, true)?
        .remove(0);
    let third = second
        .sum()?
        .gradients(std::slice::from_ref(&y), None, false)?
        .remove(0);
    close(&third.data(), &[42., 25.5, 6.75]);
    Ok(())
}

#[test]
fn scalar_empty_noncontiguous_and_invalid_inputs_have_defined_contracts() -> Result<()> {
    let empty = Tensor::parameter(vec![], vec![2, 0, 3])?;
    assert_eq!(empty.chunk(4, 1)?.len(), 4);
    assert!(empty.unbind(1)?.is_empty());
    assert_eq!(empty.prod_dim(1, false)?.data(), vec![1.; 6]);
    let sum = Tensor::einsum("...i->...", std::slice::from_ref(&empty))?;
    assert_eq!(sum.shape(), [2, 0]);
    assert_eq!(
        Tensor::einsum("...i->", std::slice::from_ref(&empty))?.item()?,
        0.
    );
    assert_eq!(
        Tensor::einsum("", &[Tensor::new(vec![3.], vec![])?])?.item()?,
        3.
    );
    assert_eq!(empty.flip(&[1])?.shape(), empty.shape());
    assert_eq!(empty.roll(&[isize::MIN], &[1])?.shape(), empty.shape());
    let x = Tensor::ones(&[2, 3])?;
    assert!(Tensor::einsum("ii->i", std::slice::from_ref(&x)).is_err());
    assert!(Tensor::einsum("...i...->i", std::slice::from_ref(&x)).is_err());
    assert!(Tensor::einsum("ij->ii", std::slice::from_ref(&x)).is_err());
    assert!(x.flip(&[0, -2]).is_err());
    assert!(x.roll(&[1, 2], &[0]).is_err());
    assert!(x.diagonal(0, 0, 0).is_err());
    assert!(x.split_with_sizes(&[1], 1).is_err());
    assert!(x.index_copy(0, &[0, 0], &x).is_err());
    assert!(
        x.index_put(
            &[Tensor::from_i64(vec![9], vec![1])?],
            &Tensor::ones(&[1, 3])?,
            false
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn f32_noncontiguous_graphs_nan_masks_and_empty_scatter_match_contracts() -> Result<()> {
    let x = Tensor::new_with_dtype(vec![0.5, 1., 1.5, 2., 2.5, 3.], vec![2, 3], DType::F32)?;
    x.set_requires_grad(true)?;
    let source = x.transpose(0, 1)?;
    let base = Tensor::full(&[3, 2], 1., DType::F32)?;
    let index = Tensor::from_i64(vec![1, 0, 0, 0, 1, 1], vec![3, 2])?;
    let out = base.scatter_reduce(1, &index, &source, ScatterReduction::Product, true)?;
    assert_eq!(out.dtype(), DType::F32);
    let h = out.square()?.sum()?.hessian(&x)?;
    assert_eq!(h.dtype(), DType::F32);
    assert!(h.data().iter().all(|v| v.is_finite()));
    let contraction = Tensor::einsum("...i,...i->...", &[source.clone(), source])?;
    assert_eq!(contraction.dtype(), DType::F32);
    assert_eq!(contraction.shape(), [3]);
    let empty = Tensor::new_with_dtype(vec![], vec![3, 0], DType::F32)?;
    empty.set_requires_grad(true)?;
    let indices = Tensor::from_i64(vec![], vec![3, 0])?;
    let out = base.scatter_reduce(1, &indices, &empty, ScatterReduction::Mean, false)?;
    assert_eq!(out.data(), base.data());
    out.sum()?.backward()?;
    assert_eq!(empty.grad().unwrap(), Vec::<f64>::new());
    for include in [false, true] {
        for r in [
            ScatterReduction::Amax,
            ScatterReduction::Amin,
            ScatterReduction::Product,
        ] {
            let b = Tensor::parameter(vec![1., 3.], vec![2])?;
            let src = Tensor::parameter(vec![f64::NAN, 2.], vec![2])?;
            let out =
                b.scatter_reduce(0, &Tensor::from_i64(vec![0, 0], vec![2])?, &src, r, include)?;
            assert!(out.data()[0].is_nan());
            let grads = out.sum()?.gradients(&[b, src], None, true)?;
            assert_eq!(grads[0].data()[1], 1.);
            if include {
                assert!(grads[0].data()[0].is_nan());
            } else {
                assert_eq!(grads[0].data()[0], 0.);
            }
            assert!(grads[1].data().iter().all(|v| v.is_nan()));
        }
    }
    assert_eq!(
        Tensor::from_bool(vec![true, true, false], vec![3])?
            .prod()?
            .data_i64()?,
        vec![0]
    );
    Ok(())
}

#[test]
fn huge_empty_shapes_do_not_overflow_offsets_or_unused_dimension_products() -> Result<()> {
    let shape = vec![0, 1, usize::MAX, 2];
    let x = Tensor::parameter(vec![], shape.clone())?;
    let narrowed = x.narrow(1, 0, 1)?;
    assert_eq!(narrowed.shape(), shape);
    let far = x.narrow(2, usize::MAX, 0)?;
    assert_eq!(far.shape(), [0, 1, 0, 2]);
    assert_eq!(x.slice(2, None, None, usize::MAX)?.shape(), [0, 1, 1, 2]);
    assert_eq!(x.index_select(1, &[0, 0])?.shape(), [0, 2, usize::MAX, 2]);
    assert_eq!(x.gather_rows(&[])?.shape(), shape);
    let concatenated = Tensor::concat(&[narrowed.clone(), narrowed], 1)?;
    assert_eq!(concatenated.shape(), [0, 2, usize::MAX, 2]);
    let stacked = Tensor::stack(&[x.clone(), x.clone()], 1)?;
    assert_eq!(stacked.shape(), [0, 2, 1, usize::MAX, 2]);
    assert_eq!(x.unsqueeze(1)?.shape(), [0, 1, 1, usize::MAX, 2]);
    assert_eq!(x.roll(&[isize::MIN], &[2])?.shape(), shape);
    assert_eq!(x.flip(&[2])?.shape(), shape);
    assert_eq!(x.diagonal(0, 1, 2)?.shape(), [0, 2, 1]);
    assert_eq!(x.select(2, -1)?.shape(), [0, 1, 2]);
    assert_eq!(x.prod_dim(2, false)?.shape(), [0, 1, 2]);
    assert!(x.unbind(2).is_err());
    assert!(x.split(1, 2).is_err());
    assert!(x.chunk(usize::MAX, 0).is_err());
    assert_eq!(
        x.index(&[Tensor::from_i64(vec![], vec![0])?])?.shape(),
        shape
    );
    let g = Tensor::full(&concatenated.shape(), 1., DType::F64)?;
    let first = concatenated
        .gradients(std::slice::from_ref(&x), Some(&g), true)?
        .remove(0);
    assert_eq!(first.shape(), shape);
    let gs = Tensor::full(&stacked.shape(), 1., DType::F64)?;
    stacked.gradients(std::slice::from_ref(&x), Some(&gs), false)?;
    concatenated.backward_with_grad(&[])?;
    assert_eq!(x.grad().unwrap(), Vec::<f64>::new());
    assert!(Tensor::concat(&[x.clone(), x], 2).is_err());
    for dtype in [DType::F32, DType::I64, DType::Bool] {
        let typed = Tensor::full(&shape, 0., dtype)?;
        assert_eq!(
            Tensor::concat(&[typed.clone(), typed.clone()], 1)?.shape(),
            [0, 2, usize::MAX, 2]
        );
        assert_eq!(
            Tensor::stack(&[typed.clone(), typed], 0)?.shape(),
            [2, 0, 1, usize::MAX, 2]
        );
    }
    Ok(())
}

#[test]
fn abs_and_where_preserve_broadcast_subgradients_and_higher_order_graphs() -> Result<()> {
    let x = Tensor::parameter(vec![-0.4, 0.], vec![2, 1])?;
    let b = Tensor::parameter(vec![0.2, -0.7, 1.1], vec![1, 3])?;
    let mask = Tensor::from_bool(vec![true, false, true, false, true, false], vec![2, 3])?;
    let output = Tensor::where_cond(&mask, &x.abs()?, &b.square()?)?;
    let loss = output.powf(3.)?.sum()?;
    close(&loss.hessian(&x)?.data(), &[4.8, 0., 0., 0.]);
    close(
        &loss.hessian(&b)?.data(),
        &[
            30. * 0.2f64.powi(4),
            0.,
            0.,
            0.,
            30. * 0.7f64.powi(4),
            0.,
            0.,
            0.,
            30. * 1.1f64.powi(4),
        ],
    );
    let first = loss.gradients(&[x.clone(), b.clone()], None, true)?;
    close(&first[0].data(), &[-0.96, 0.]);
    let second = first[0]
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    close(
        &second
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0]
            .data(),
        &[-12., 0.],
    );
    let mixed = first[0]
        .sum()?
        .gradients_with_zeros(std::slice::from_ref(&b), None, false)?;
    assert_eq!(mixed[0].data(), vec![0.; 3]);
    let int = Tensor::from_i64(vec![-((1i64 << 53) + 1), i64::MIN], vec![2])?;
    assert_eq!(int.abs()?.data_i64()?, vec![(1i64 << 53) + 1, i64::MIN]);
    // Branch selection avoids evaluating 0*NaN on the inactive path.
    let a = Tensor::parameter(vec![2., 3.], vec![2])?;
    let r = Tensor::where_cond(
        &Tensor::from_bool(vec![true, false], vec![2])?,
        &a,
        &Tensor::zeros(&[2])?,
    )?;
    let seed = Tensor::new(vec![1., f64::NAN], vec![2])?;
    let gradient = r
        .gradients(std::slice::from_ref(&a), Some(&seed), true)?
        .remove(0);
    assert_eq!(gradient.data(), [1., 0.]);
    Ok(())
}

#[test]
fn diagonal_embedding_f32_last_axes_matches_graded_scatter() -> Result<()> {
    let x = Tensor::from_f32_values((0..24).map(|v| v as f32 - 11.).collect(), vec![2, 3, 4])?;
    x.set_requires_grad(true)?;
    let view = x.transpose(0, 2)?;
    for offset in [-3, 0, 2] {
        for (a, b) in [(-1, -2), (-2, -1), (1, 2)] {
            let expected = view.diag_embed(offset, a, b)?;
            let actual = xiyiml::no_grad(|| view.diag_embed(offset, a, b))?;
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(actual.data_f32_bits()?, expected.data_f32_bits()?);
        }
    }
    let empty = Tensor::from_f32_values(vec![], vec![2, 0])?;
    assert_eq!(empty.diag_embed(2, -2, -1)?.shape(), [2, 2, 2]);
    Ok(())
}
