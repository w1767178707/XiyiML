use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor, tensor::TensorIndex as I};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/mixed_indexing_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('|').unwrap();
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
fn close(name: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 2e-11 * (1. + b.abs()),
            "{name}[{i}]: {a} != {b}"
        );
    }
}
fn tensor(shape: &[usize], shift: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i % 13) as f64 * 0.13 - 0.6 + shift)
            .collect(),
        shape.to_vec(),
    )
}
fn idx(values: &[i64], shape: &[usize]) -> Result<I> {
    Ok(I::Tensor(Tensor::from_i64(
        values.to_vec(),
        shape.to_vec(),
    )?))
}
fn check(name: &str, output: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let fixture = fixtures();
    close(
        name,
        &output.shape().iter().map(|&d| d as f64).collect::<Vec<_>>(),
        &fixture[&format!("{name}.shape")[..]],
    );
    close(name, &output.data(), &fixture[&format!("{name}.out")[..]]);
    let gs = output
        .square()?
        .sum()?
        .gradients_with_zeros(inputs, None, true)?;
    let mut directional = Tensor::scalar(0.);
    for (i, g) in gs.iter().enumerate() {
        close(name, &g.data(), &fixture[&format!("{name}.g{i}")[..]]);
        let direction = Tensor::new(
            (0..g.numel()).map(|j| j as f64 * 0.03 + 0.2).collect(),
            g.shape(),
        )?;
        directional = directional.add(&g.mul(&direction)?.sum()?)?;
    }
    for (i, h) in directional
        .gradients_with_zeros(inputs, None, false)?
        .iter()
        .enumerate()
    {
        close(name, &h.data(), &fixture[&format!("{name}.h{i}")[..]]);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}

#[test]
fn adjacent_separated_and_scalar_integer_axes_match_native_torch_hvps() -> Result<()> {
    let cases = [
        (
            vec![2, 3, 4, 5],
            vec![
                idx(&[0, 1], &[2])?,
                I::All,
                idx(&[3, 1], &[2])?,
                I::Slice {
                    start: Some(1),
                    end: Some(5),
                    step: 2,
                },
            ],
        ),
        (
            vec![3, 4, 5, 2],
            vec![
                I::All,
                idx(&[0, 2], &[2, 1])?,
                idx(&[1, 3, 4], &[1, 3])?,
                I::All,
            ],
        ),
        (
            vec![3, 4, 5, 2],
            vec![I::All, idx(&[0, 2], &[2])?, I::Int(1), idx(&[1, 0], &[2])?],
        ),
    ];
    for (i, (shape, indices)) in cases.iter().enumerate() {
        let x = tensor(shape, 0.)?;
        let out = x.index_with(indices)?;
        assert_ne!(out.storage_id(), x.storage_id());
        check(&format!("get{i}"), &out, &[x])?;
    }
    Ok(())
}

#[test]
fn boolean_masks_scalars_ellipsis_and_new_axes_match_torch() -> Result<()> {
    let mask = Tensor::from_bool(vec![true, false, true, false, true, false], vec![2, 3])?;
    let cases = [
        (vec![2, 3, 4], vec![I::Tensor(mask), idx(&[3, 0, 1], &[3])?]),
        (
            vec![2, 3, 4],
            vec![I::NewAxis, I::Ellipsis, idx(&[3, 1], &[2])?],
        ),
        (
            vec![2, 3, 4],
            vec![I::All, I::Bool(true), idx(&[0, 2], &[2])?],
        ),
        (vec![2, 3, 4], vec![I::Bool(false)]),
        (
            vec![2, 3, 4],
            vec![
                I::Tensor(Tensor::from_bool(vec![false], vec![])?),
                idx(&[1], &[1])?,
            ],
        ),
        (vec![2, 3, 4], vec![I::All, idx(&[1], &[])?, I::Ellipsis]),
        (
            vec![3, 4, 5],
            vec![I::All, idx(&[0, 2], &[2])?, I::NewAxis, idx(&[3, 1], &[2])?],
        ),
        (
            vec![2, 5, 4],
            vec![
                I::Ellipsis,
                I::Slice {
                    start: Some(-4),
                    end: None,
                    step: 2,
                },
                I::Int(-1),
            ],
        ),
    ];
    for (i, (shape, indices)) in cases.iter().enumerate() {
        let x = tensor(shape, 0.)?;
        check(&format!("get{}", i + 3), &x.index_with(indices)?, &[x])?;
    }
    Ok(())
}

#[test]
fn functional_updates_broadcast_masks_duplicates_and_empty_mixed_hvps() -> Result<()> {
    let mask = Tensor::from_bool(
        vec![
            true, false, false, true, false, true, false, false, false, false, true, false,
        ],
        vec![3, 4],
    )?;
    let cases = [
        (
            vec![3, 4, 5],
            vec![I::All, idx(&[1, 3], &[2])?, idx(&[4, 0], &[2])?],
            vec![2],
            false,
        ),
        (vec![3, 4], vec![I::Tensor(mask)], vec![], false),
        (
            vec![2, 3, 4],
            vec![idx(&[0, 0], &[2, 1])?, idx(&[1, 1, 2], &[1, 3])?],
            vec![2, 3, 4],
            true,
        ),
        (
            vec![3, 4],
            vec![
                I::NewAxis,
                I::Int(-1),
                I::Slice {
                    start: Some(0),
                    end: Some(4),
                    step: 2,
                },
            ],
            vec![2],
            false,
        ),
        (vec![2, 3], vec![I::Bool(false)], vec![], false),
    ];
    for (i, (shape, index, vs, accumulate)) in cases.iter().enumerate() {
        let x = tensor(shape, 0.)?;
        let v = tensor(vs, 0.21)?;
        let before = x.data();
        let version = x.version();
        let out = x.index_put_with(index, &v, *accumulate)?;
        check(&format!("put{i}"), &out, &[x.clone(), v])?;
        assert_eq!(x.data(), before);
        assert_eq!(x.version(), version);
    }
    Ok(())
}

#[test]
fn masked_scatter_and_flat_or_broadcast_gather_match_torch_hvps() -> Result<()> {
    let x = tensor(&[1, 3], 0.)?;
    let v = tensor(&[2, 2], 0.21)?;
    let mask = Tensor::from_bool(vec![true, false], vec![2, 1])?;
    check("masked", &x.masked_scatter(&mask, &v)?, &[x, v])?;
    let x = tensor(&[2, 3, 4], 0.)?.transpose(0, 2)?;
    let indices = Tensor::from_i64(vec![0, -1, 7, 0], vec![2, 2])?;
    check("take", &x.take(&indices)?, std::slice::from_ref(&x))?;
    let positive = Tensor::from_i64(vec![0, 23, 7, 0], vec![2, 2])?;
    assert_eq!(x.take_along_dim(&positive, None)?.shape(), [4]);
    assert!(x.take_along_dim(&indices, None).is_err());
    let x = tensor(&[2, 1, 4], 0.)?;
    let indices = Tensor::from_i64(vec![0, 3, 2, 1, 1, 1], vec![1, 3, 2])?;
    check("along", &x.take_along_dim(&indices, Some(-1))?, &[x])?;
    Ok(())
}

#[test]
fn basic_indices_alias_storage_and_advanced_indices_copy() -> Result<()> {
    let x = tensor(&[3, 4, 5], 0.)?;
    let indices = [
        I::NewAxis,
        I::Int(-2),
        I::Slice {
            start: Some(1),
            end: None,
            step: 2,
        },
        I::Ellipsis,
    ];
    let view = x.index_with(&indices)?;
    assert_eq!(view.shape(), [1, 2, 5]);
    assert_eq!(view.storage_id(), x.storage_id());
    assert_eq!(x.index_with(&[])?.id(), x.id());
    let scalar_index = idx(&[1], &[])?;
    assert_eq!(x.index_with(&[scalar_index])?.storage_id(), x.storage_id());
    let array_index = idx(&[1], &[1])?;
    assert_ne!(x.index_with(&[array_index])?.storage_id(), x.storage_id());
    let noncontiguous = x.transpose(0, 2)?;
    let actual = noncontiguous.index_with(&[I::All, idx(&[2, 0], &[2])?])?;
    let expected = noncontiguous.index_select(1, &[2, 0])?;
    assert_eq!(actual.data(), expected.data());
    Ok(())
}

#[test]
fn nonzero_preserves_full_integer_bool_and_scalar_semantics() -> Result<()> {
    let x = Tensor::from_i64(
        vec![0, i64::MAX, 0, i64::MIN, 0, 9_007_199_254_740_993],
        vec![2, 3],
    )?;
    assert_eq!(x.nonzero()?.data_i64()?, [0, 1, 1, 0, 1, 2]);
    let tuple = x.nonzero_tuple()?;
    assert_eq!(tuple[0].data_i64()?, [0, 1, 1]);
    assert_eq!(tuple[1].data_i64()?, [1, 0, 2]);
    let selected = x.index_with(&tuple.iter().map(I::from).collect::<Vec<_>>())?;
    assert_eq!(
        selected.data_i64()?,
        [i64::MAX, i64::MIN, 9_007_199_254_740_993]
    );
    for (v, n) in [(0., 0), (f64::NAN, 1)] {
        let x = Tensor::scalar(v);
        assert_eq!(x.nonzero()?.shape(), [n, 0]);
        assert_eq!(x.nonzero_tuple()?.len(), 1);
        assert_eq!(x.nonzero_tuple()?[0].shape(), [n]);
    }
    assert_eq!(Tensor::zeros(&[0, 2])?.nonzero()?.shape(), [0, 2]);
    let x = Tensor::from_bool(vec![true, false, true, false], vec![2, 2])?;
    assert_eq!(
        x.index_with(&[I::Tensor(x.clone())])?.data_bool()?,
        [true, true]
    );
    let updated = x.index_put_with(
        &[I::Int(0)],
        &Tensor::from_bool(vec![false], vec![])?,
        false,
    )?;
    assert_eq!(updated.data_bool()?, [false, false, true, false]);
    let accumulated = x.flatten()?.index_put_with(
        &[idx(&[1, 1, 2], &[3])?],
        &Tensor::from_bool(vec![false, true, false], vec![3])?,
        true,
    )?;
    assert_eq!(accumulated.data_bool()?, [true, true, true, false]);
    Ok(())
}

#[test]
fn invalid_indices_and_duplicate_overwrites_fail_without_mutating_inputs() -> Result<()> {
    let x = tensor(&[2, 3], 0.)?;
    let before = x.data();
    let version = x.version();
    let bad = [
        vec![I::Ellipsis, I::Ellipsis],
        vec![I::Int(0), I::Int(0), I::Int(0)],
        vec![I::Tensor(Tensor::from_bool(vec![true], vec![1])?)],
        vec![I::Tensor(Tensor::scalar(0.))],
        vec![idx(&[i64::MIN], &[1])?],
        vec![idx(&[2], &[1])?],
        vec![I::Slice {
            start: None,
            end: None,
            step: 0,
        }],
    ];
    for indices in bad {
        assert!(x.index_with(&indices).is_err());
    }
    let indices = [idx(&[0, 0], &[2])?];
    assert!(
        x.index_put_with(&indices, &Tensor::scalar(1.), false)
            .is_err()
    );
    assert!(
        x.index_put_with(&[], &Tensor::from_i64(vec![1], vec![])?, false)
            .is_err()
    );
    assert!(
        x.masked_scatter(
            &Tensor::from_bool(vec![true], vec![])?,
            &Tensor::zeros(&[1])?
        )
        .is_err()
    );
    assert!(x.take(&Tensor::scalar(0.)).is_err());
    assert!(
        x.take_along_dim(&Tensor::from_i64(vec![0], vec![1])?, Some(1))
            .is_err()
    );
    assert_eq!(x.data(), before);
    assert_eq!(x.version(), version);
    Ok(())
}

#[test]
fn overwrite_removes_nonfinite_values_and_f32_updates_keep_dtype() -> Result<()> {
    let x = Tensor::parameter(vec![f64::NAN, f64::INFINITY, 3.], vec![3])?;
    let v = Tensor::parameter(vec![2., 4.], vec![2])?;
    let out = x.index_put_with(&[idx(&[0, 1], &[2])?], &v, false)?;
    assert_eq!(out.data(), [2., 4., 3.]);
    let gs = out.square()?.sum()?.gradients(&[x, v], None, false)?;
    assert_eq!(gs[0].data(), [0., 0., 6.]);
    assert_eq!(gs[1].data(), [4., 8.]);
    let x = Tensor::new_with_dtype(vec![0., 1., 2., 3., 4., 5.], vec![2, 3], DType::F32)?;
    let v = Tensor::full(&[], 9., DType::F32)?;
    let out = x.index_put_with(&[I::All, idx(&[1], &[1])?], &v, false)?;
    assert_eq!(out.dtype(), DType::F32);
    assert_eq!(out.data(), [0., 9., 2., 3., 9., 5.]);
    Ok(())
}
