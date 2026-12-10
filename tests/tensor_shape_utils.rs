use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor, no_grad};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/tensor_shape_utils_cpu.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('|').unwrap();
            (
                name,
                if values.is_empty() {
                    vec![]
                } else {
                    values.split(',').map(|v| v.parse().unwrap()).collect()
                },
            )
        })
        .collect()
}

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * (1. + e.abs()),
            "at {i}: {a} != {e}"
        );
    }
}

fn tensor(shape: &[usize], shift: f64, dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| (i % 7) as f64 * 0.17 - 0.4 + shift)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}

fn check(name: &str, output: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let fixture = fixtures();
    let tolerance = if output.dtype() == DType::F32 {
        3e-5
    } else {
        1e-10
    };
    assert_eq!(
        output.shape(),
        fixture[&format!("{name}.shape")[..]]
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<_>>()
    );
    close(
        &output.data(),
        &fixture[&format!("{name}.out")[..]],
        tolerance,
    );
    let weights = Tensor::new_with_dtype(
        (0..output.numel())
            .map(|i| i as f64 * 0.013 + 0.5)
            .collect(),
        output.shape(),
        output.dtype(),
    )?;
    let gradients = output
        .square()?
        .mul(&weights)?
        .sum()?
        .gradients(inputs, None, true)?;
    let mut directional = Tensor::full(&[], 0., output.dtype())?;
    for (i, g) in gradients.iter().enumerate() {
        close(&g.data(), &fixture[&format!("{name}.g{i}")[..]], tolerance);
        let direction = Tensor::new_with_dtype(
            (0..g.numel()).map(|j| j as f64 * 0.03 + 0.2).collect(),
            g.shape(),
            g.dtype(),
        )?;
        directional = directional.add(&g.mul(&direction)?.sum()?)?;
    }
    let products = directional.gradients_with_zeros(inputs, None, false)?;
    for (i, h) in products.iter().enumerate() {
        close(&h.data(), &fixture[&format!("{name}.h{i}")[..]], tolerance);
    }
    assert!(inputs.iter().all(|t| t.grad().is_none()));
    Ok(())
}

#[test]
fn axis_moves_unflatten_and_ravel_match_pytorch_through_hvp() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let x = tensor(&[2, 3, 4], 0., dtype)?;
        check(
            &format!("movedim{suffix}"),
            &x.transpose(0, 2)?.movedim(&[-1, 0], &[0, -1])?,
            &[x],
        )?;
        let x = tensor(&[2, 12], 0., dtype)?;
        check(
            &format!("unflatten{suffix}"),
            &x.transpose(0, 1)?.unflatten(0, &[3, -1])?,
            &[x],
        )?;
        let x = tensor(&[2, 3], 0., dtype)?;
        check(
            &format!("ravel{suffix}"),
            &x.transpose(0, 1)?.ravel()?,
            &[x],
        )?;
    }
    Ok(())
}

#[test]
fn all_quarter_turn_directions_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for k in -5..=5 {
            let x = tensor(&[2, 3, 4], 0., dtype)?;
            check(
                &format!("rot90{suffix}.{k}"),
                &x.transpose(0, 1)?.rot90(k, [-1, 0])?,
                &[x],
            )?;
        }
    }
    Ok(())
}

#[test]
fn variable_scalar_and_broadcast_repeats_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let x = tensor(&[2, 3, 2], 0., dtype)?;
        let counts = Tensor::from_i64(vec![2, 0, 3], [3])?;
        check(
            &format!("repeats{suffix}"),
            &x.transpose(0, 2)?.repeat_interleave(&counts, Some(1))?,
            &[x],
        )?;
        let x = tensor(&[2, 3], 0., dtype)?;
        check(
            &format!("repeat_flat{suffix}"),
            &x.transpose(0, 1)?
                .repeat_interleave(&Tensor::from_i64(vec![2], [])?, None)?,
            &[x],
        )?;
        let x = tensor(&[2, 3], 0., dtype)?;
        check(
            &format!("repeat_broadcast{suffix}"),
            &x.repeat_interleave(&Tensor::from_i64(vec![2], [1])?, Some(-1))?,
            &[x],
        )?;
    }
    Ok(())
}

#[test]
fn uneven_sections_and_decreasing_negative_cuts_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let x = tensor(&[2, 7], 0., dtype)?;
        let parts = x.transpose(0, 1)?.tensor_split(3, 0)?;
        assert_eq!(
            parts.iter().map(Tensor::shape).collect::<Vec<_>>(),
            vec![vec![3, 2], vec![2, 2], vec![2, 2]]
        );
        let values = parts
            .iter()
            .rev()
            .map(Tensor::ravel)
            .collect::<Result<Vec<_>>>()?;
        check(
            &format!("sections{suffix}"),
            &Tensor::concat(&values, 0)?,
            &[x],
        )?;
        let x = tensor(&[2, 6], 0., dtype)?;
        let parts = x
            .transpose(0, 1)?
            .tensor_split_indices(&[4, 2, -1, 20, -30], 0)?;
        assert_eq!(
            parts.iter().map(|t| t.shape()[0]).collect::<Vec<_>>(),
            vec![4, 0, 3, 1, 0, 6]
        );
        let values = parts
            .iter()
            .map(Tensor::ravel)
            .collect::<Result<Vec<_>>>()?;
        check(&format!("cuts{suffix}"), &Tensor::concat(&values, 0)?, &[x])?;
    }
    Ok(())
}

#[test]
fn cartesian_products_and_joint_broadcast_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let x = tensor(&[3, 2], 0., dtype)?;
        let y = tensor(&[2], 0.1, dtype)?;
        let z = tensor(&[2], 0.25, dtype)?;
        check(
            &format!("cartesian{suffix}"),
            &Tensor::cartesian_prod(&[x.select(1, 0)?, y.clone(), z.clone()])?,
            &[x, y, z],
        )?;
        let x = tensor(&[1, 3], 0., dtype)?;
        let y = tensor(&[2, 1], 0.1, dtype)?;
        let z = tensor(&[], 0.25, dtype)?;
        let broadcast = Tensor::broadcast_tensors(&[x.clone(), y.clone(), z.clone()])?;
        check(
            &format!("broadcast{suffix}"),
            &Tensor::stack(&broadcast, 0)?,
            &[x, y, z],
        )?;
    }
    Ok(())
}

/// Every output is a pure reordering. These maps also test exact I64 and half
/// storage below, including signed zeros and signaling NaN payloads.
fn reorder_cases(x: &Tensor) -> Result<Vec<(Tensor, Vec<usize>)>> {
    let flat = x.ravel()?;
    let row = x.narrow(0, 0, 1)?;
    let col = x.narrow(1, 0, 1)?;
    let broadcasts = Tensor::broadcast_tensors(&[row, col])?;
    let sections = x.tensor_split(4, 1)?;
    let cuts = x.tensor_split_indices(&[-1, 0, 9], 1)?;
    Ok(vec![
        (x.movedim(&[0], &[1])?, vec![0, 3, 1, 4, 2, 5]),
        (flat.unflatten(-1, &[2, -1])?, vec![0, 1, 2, 3, 4, 5]),
        (x.transpose(0, 1)?.ravel()?, vec![0, 3, 1, 4, 2, 5]),
        (x.rot90(1, [0, 1])?, vec![2, 5, 1, 4, 0, 3]),
        (x.rot90(0, [0, 1])?, vec![0, 1, 2, 3, 4, 5]),
        (
            x.repeat_interleave(&Tensor::from_i64(vec![1, 0, 2], [3])?, Some(1))?,
            vec![0, 2, 2, 3, 5, 5],
        ),
        (sections[0].clone(), vec![0, 3]),
        (sections[3].clone(), vec![]),
        (cuts[0].clone(), vec![0, 1, 3, 4]),
        (cuts[1].clone(), vec![]),
        (cuts[2].clone(), vec![0, 1, 2, 3, 4, 5]),
        (
            Tensor::cartesian_prod(&[flat.narrow(0, 0, 2)?, flat.narrow(0, 3, 2)?])?,
            vec![0, 3, 0, 4, 1, 3, 1, 4],
        ),
        (broadcasts[0].clone(), vec![0, 1, 2, 0, 1, 2]),
        (broadcasts[1].clone(), vec![0, 0, 0, 3, 3, 3]),
    ])
}

#[test]
fn pure_reorders_preserve_half_payloads_i64_precision_and_bool() -> Result<()> {
    let bits = vec![0x7c01, 0xfc01, 0x7e55, 0x8000, 0, 0x3c00];
    for dtype in [DType::F16, DType::BF16] {
        let x = if dtype == DType::F16 {
            Tensor::from_f16_bits(bits.clone(), [2, 3])?
        } else {
            Tensor::from_bf16_bits(bits.clone(), [2, 3])?
        };
        for (y, indices) in reorder_cases(&x)? {
            assert_eq!(y.dtype(), dtype);
            let actual = if dtype == DType::F16 {
                y.data_f16_bits()?
            } else {
                y.data_bf16_bits()?
            };
            assert_eq!(actual, indices.iter().map(|&i| bits[i]).collect::<Vec<_>>());
        }
    }
    let values = vec![
        i64::MIN,
        i64::MAX,
        (1i64 << 53) + 1,
        -((1i64 << 53) + 7),
        0,
        -1,
    ];
    let x = Tensor::from_i64(values.clone(), [2, 3])?;
    for (y, indices) in reorder_cases(&x)? {
        assert_eq!(
            y.data_i64()?,
            indices.iter().map(|&i| values[i]).collect::<Vec<_>>()
        );
    }
    let values = vec![true, false, true, false, false, true];
    let x = Tensor::from_bool(values.clone(), [2, 3])?;
    for (y, indices) in reorder_cases(&x)? {
        assert_eq!(
            y.data_bool()?,
            indices.iter().map(|&i| values[i]).collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
fn view_storage_offsets_strides_copy_and_staleness_are_explicit() -> Result<()> {
    let x = tensor(&[4, 12], 0., DType::F64)?;
    let sliced = x.narrow(0, 1, 2)?.transpose(0, 1)?;
    let y = sliced.unflatten(0, &[3, 4])?;
    assert_eq!(y.shape(), vec![3, 4, 2]);
    assert_eq!(y.strides(), vec![4, 1, 12]);
    assert_eq!(y.storage_offset(), 12);
    assert_eq!(y.storage_id(), x.storage_id());
    assert_eq!(y.movedim(&[2, 0], &[0, 2])?.storage_id(), x.storage_id());
    assert_ne!(y.ravel()?.storage_id(), x.storage_id());
    assert_eq!(x.ravel()?.storage_id(), x.storage_id());
    let vector = x.select(1, 0)?;
    let single_product = Tensor::cartesian_prod(std::slice::from_ref(&vector))?;
    assert_eq!(single_product.strides(), vector.strides());
    assert_eq!(single_product.storage_id(), x.storage_id());
    let split = y.tensor_split(5, 0)?;
    assert_eq!(split.len(), 5);
    assert!(split.iter().all(|t| t.storage_id() == x.storage_id()));
    assert_eq!(split[4].shape(), vec![0, 4, 2]);
    let b =
        Tensor::broadcast_tensors(&[x.narrow(0, 0, 1)?, Tensor::full(&[3, 1], 1., DType::F32)?])?;
    assert_eq!(b[0].dtype(), DType::F64);
    assert_eq!(b[1].dtype(), DType::F32);
    assert_eq!(b[0].strides()[0], 0);
    assert_eq!(b[0].storage_id(), x.storage_id());
    for k in -1..=4 {
        assert_ne!(x.rot90(k, [0, 1])?.storage_id(), x.storage_id());
    }
    let objective = y.square()?.sum()?;
    x.assign(&vec![1.; x.numel()])?;
    assert!(objective.backward().is_err());
    Ok(())
}

#[test]
fn empty_scalar_and_zero_stride_layouts_keep_valid_gradients() -> Result<()> {
    let scalar = tensor(&[], 0., DType::F64)?;
    assert_eq!(scalar.movedim(&[0], &[-1])?.shape(), vec![]);
    assert_eq!(scalar.ravel()?.shape(), vec![1]);
    assert_eq!(
        scalar
            .repeat_interleave(&Tensor::from_i64(vec![3], [])?, None)?
            .shape(),
        vec![3]
    );
    assert!(
        scalar
            .repeat_interleave(&Tensor::from_i64(vec![3], [])?, Some(0))
            .is_err()
    );
    let empty = tensor(&[2, 0, 3], 0., DType::F64)?;
    assert_eq!(empty.unflatten(1, &[2, -1])?.shape(), vec![2, 2, 0, 3]);
    assert_eq!(empty.rot90(1, [0, 1])?.shape(), vec![0, 2, 3]);
    assert_eq!(
        empty
            .repeat_interleave(&Tensor::from_i64(vec![], [0])?, Some(1))?
            .shape(),
        vec![2, 0, 3]
    );
    assert_eq!(
        empty
            .repeat_interleave(&Tensor::from_i64(vec![i64::MAX], [])?, Some(1))?
            .shape(),
        vec![2, 0, 3]
    );
    let repeated = empty.repeat_interleave(&Tensor::from_i64(vec![2], [])?, None)?;
    assert_eq!(repeated.shape(), vec![0]);
    let grads = repeated
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&empty), None, true)?;
    assert_eq!(grads[0].shape(), empty.shape());
    assert!(grads[0].data().is_empty());
    let x = tensor(&[1, 3], 0., DType::F64)?;
    let expanded = x.expand(&[2, 3])?;
    let output = expanded
        .unflatten(0, &[1, 2])?
        .movedim(&[0, 2], &[2, 0])?
        .ravel()?;
    close(
        &output.sum()?.gradients(&[x], None, false)?[0].data(),
        &[2., 2., 2.],
        0.,
    );
    assert!(Tensor::broadcast_tensors(&[])?.is_empty());
    let b = Tensor::broadcast_tensors(&[Tensor::zeros(&[0, 3])?, Tensor::zeros(&[1, 3])?])?;
    assert!(b.iter().all(|x| x.shape() == vec![0, 3]));
    assert_eq!(
        Tensor::cartesian_prod(&[Tensor::zeros(&[0])?, Tensor::zeros(&[3])?])?.shape(),
        vec![0, 2]
    );
    assert_eq!(
        Tensor::cartesian_prod(&[Tensor::zeros(&[0])?])?.shape(),
        vec![0]
    );
    Ok(())
}

#[test]
fn half_graph_vjps_hvps_and_no_grad_preserve_dtype() -> Result<()> {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(vec![0.25, 0.5, 0.75, 1.], vec![2, 2], dtype)?;
        x.set_requires_grad(true)?;
        let output = x
            .unflatten(1, &[1, 2])?
            .movedim(&[0], &[-1])?
            .repeat_interleave(&Tensor::from_i64(vec![2], [])?, None)?
            .unflatten(0, &[2, 2, 2])?
            .rot90(-1, [1, 2])?;
        let grad = output
            .square()?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, true)?
            .remove(0);
        assert_eq!(grad.dtype(), dtype);
        close(&grad.data(), &[1., 2., 3., 4.], 0.);
        let hvp = grad
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?
            .remove(0);
        assert_eq!(hvp.dtype(), dtype);
        close(&hvp.data(), &[4.; 4], 0.);
        assert!(!no_grad(|| x.movedim(&[0], &[1]))?.requires_grad());
        assert!(!no_grad(|| x.unflatten(1, &[1, 2]))?.requires_grad());
    }
    Ok(())
}

#[test]
fn invalid_axes_counts_ranks_and_overflow_return_errors() -> Result<()> {
    let x = Tensor::zeros(&[2, 3])?;
    assert!(x.movedim(&[0], &[]).is_err());
    assert!(x.movedim(&[0, 0], &[0, 1]).is_err());
    assert!(x.movedim(&[0, 1], &[0, -2]).is_err());
    assert!(x.movedim(&[isize::MIN], &[0]).is_err());
    assert!(x.unflatten(0, &[]).is_err());
    assert!(x.unflatten(-3, &[2]).is_err());
    assert!(x.unflatten(1, &[2, 2]).is_err());
    assert!(x.unflatten(1, &[-1, -1]).is_err());
    assert!(x.unflatten(1, &[-2, 1]).is_err());
    assert!(x.unflatten(1, &[0, -1]).is_err());
    assert!(x.unflatten(1, &[isize::MAX, isize::MAX]).is_err());
    assert!(x.unflatten(0, &[1; 32]).is_err());
    assert!(x.rot90(1, [0, -2]).is_err());
    assert!(x.rot90(1, [0, 2]).is_err());
    assert!(
        x.repeat_interleave(&Tensor::from_i64(vec![-1], [])?, Some(0))
            .is_err()
    );
    assert!(
        x.repeat_interleave(&Tensor::from_i64(vec![1, 2], [2])?, Some(1))
            .is_err()
    );
    assert!(
        x.repeat_interleave(&Tensor::from_i64(vec![1], [1, 1])?, Some(1))
            .is_err()
    );
    assert!(
        x.repeat_interleave(&Tensor::new(vec![1.], vec![1])?, Some(1))
            .is_err()
    );
    assert!(
        x.repeat_interleave(&Tensor::from_i64(vec![i64::MAX], [])?, Some(0))
            .is_err()
    );
    assert!(x.tensor_split(0, 0).is_err());
    assert!(x.tensor_split(2, 2).is_err());
    assert!(x.tensor_split(usize::MAX, 0).is_err());
    assert!(x.tensor_split_indices(&[], 2).is_err());
    assert!(Tensor::cartesian_prod(&[]).is_err());
    assert!(Tensor::cartesian_prod(std::slice::from_ref(&x)).is_err());
    assert!(
        Tensor::cartesian_prod(&[Tensor::zeros(&[1])?, Tensor::from_i64(vec![1], [1])?]).is_err()
    );
    assert!(Tensor::broadcast_tensors(&[Tensor::zeros(&[2])?, Tensor::zeros(&[3])?]).is_err());
    Ok(())
}
