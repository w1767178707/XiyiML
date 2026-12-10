use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    optim::{Adam, Optimizer},
    sparse::{BscMatrix, BsrMatrix, CooTensor},
};

fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/sparse_blocks_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (name, values) = l.split_once('|').unwrap();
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
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() < tol * (1. + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn param(shape: &[usize], shift: f64, dtype: DType) -> Result<Tensor> {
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
fn check(name: &str, y: Tensor, inputs: &[Tensor]) -> Result<()> {
    let f = fixture();
    let tol = if y.dtype() == DType::F64 { 3e-10 } else { 1e-5 };
    close(&y.data(), &f[&format!("{name}.out")[..]], tol);
    let gs = y
        .tanh()?
        .square()?
        .sum()?
        .gradients_with_zeros(inputs, None, true)?;
    let mut dot = Tensor::full(&[], 0., y.dtype())?;
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &f[&format!("{name}.g{i}")[..]], tol);
        let v = Tensor::new_with_dtype(
            (0..g.numel()).map(|j| j as f64 * 0.031 + 0.17).collect(),
            g.shape(),
            g.dtype(),
        )?;
        dot = dot.add(&g.mul(&v)?.sum()?)?;
    }
    for (i, h) in dot
        .gradients_with_zeros(inputs, None, false)?
        .iter()
        .enumerate()
    {
        close(&h.data(), &f[&format!("{name}.h{i}")[..]], tol * 5.);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}

#[test]
fn block_layouts_noncontiguous_values_and_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let v = param(&[3, 3, 2], 0.1, dtype)?;
        let b = param(&[3, 6], 0.3, dtype)?;
        let row = BsrMatrix::new(vec![0, 2, 3], vec![0, 1, 1], v.transpose(1, 2)?, [4, 6])?;
        let col = BscMatrix::new(vec![0, 2, 3], vec![0, 1, 1], v.transpose(1, 2)?, [4, 6])?;
        for (name, dense, product, transpose) in [
            (
                "bsr",
                row.to_dense()?,
                row.matmul(&b.transpose(0, 1)?)?,
                row.transpose()?.to_dense()?,
            ),
            (
                "bsc",
                col.to_dense()?,
                col.matmul(&b.transpose(0, 1)?)?,
                col.transpose()?.to_dense()?,
            ),
        ] {
            check(
                &format!("{name}{suffix}.dense"),
                dense,
                std::slice::from_ref(&v),
            )?;
            check(
                &format!("{name}{suffix}.mm"),
                product,
                &[v.clone(), b.clone()],
            )?;
            check(
                &format!("{name}{suffix}.transpose"),
                transpose,
                std::slice::from_ref(&v),
            )?;
        }
        assert_eq!(row.shape(), [4, 6]);
        assert_eq!(row.block_shape(), [2, 3]);
        assert_eq!(row.nnzb(), 3);
        assert!(row.is_canonical() && col.is_canonical());
        assert_eq!(row.to_coo()?.nnz(), 18);
        close(
            &row.to_csr()?.to_dense()?.data(),
            &row.to_dense()?.data(),
            1e-14,
        );
        close(
            &row.to_csc()?.to_dense()?.data(),
            &row.to_dense()?.data(),
            1e-14,
        );
        close(
            &row.to_bsc()?.to_dense()?.data(),
            &row.to_dense()?.data(),
            1e-14,
        );
        close(
            &col.to_bsr()?.to_dense()?.data(),
            &col.to_dense()?.data(),
            1e-14,
        );
        close(
            &col.to_csr()?.to_dense()?.data(),
            &col.to_dense()?.data(),
            1e-14,
        );
        close(
            &col.to_csc()?.to_dense()?.data(),
            &col.to_dense()?.data(),
            1e-14,
        );
    }
    Ok(())
}

#[test]
fn duplicates_coalesce_and_keep_all_input_gradients() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let v = param(&[4, 3, 2], 0.1, dtype)?;
        let b = param(&[3, 6], 0.3, dtype)?;
        let raw = BsrMatrix::new(vec![0, 3, 4], vec![1, 0, 1, 1], v.transpose(1, 2)?, [4, 6])?;
        assert!(!raw.is_canonical());
        let canonical = raw.coalesce()?;
        assert!(canonical.is_canonical());
        assert_eq!(canonical.row_ptr(), &[0, 2, 3]);
        assert_eq!(canonical.column_indices(), &[0, 1, 1]);
        assert_eq!(canonical.nnzb(), 3);
        check(
            &format!("duplicate{suffix}.dense"),
            raw.to_dense()?,
            std::slice::from_ref(&v),
        )?;
        check(
            &format!("duplicate{suffix}.mm"),
            raw.matmul(&b.transpose(0, 1)?)?,
            &[v.clone(), b.clone()],
        )?;
        check(
            &format!("duplicate{suffix}.mm"),
            canonical.matmul(&b.transpose(0, 1)?)?,
            &[v.clone(), b],
        )?;
        check(
            &format!("duplicate{suffix}.transpose"),
            raw.transpose()?.to_dense()?,
            std::slice::from_ref(&v),
        )?;
        check(
            &format!("duplicate{suffix}.transpose"),
            raw.transpose()?.coalesce()?.to_dense()?,
            &[v],
        )?;
    }
    Ok(())
}

#[test]
fn dense_selection_and_coo_zero_support_are_differentiable() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let data = (0..24)
            .map(|i| {
                let (r, c) = (i % 4, i / 4);
                if (r < 2 && c >= 3) || i % 4 == 0 {
                    0.
                } else {
                    (i % 7) as f64 * 0.17 - 0.4
                }
            })
            .collect();
        let a = Tensor::new_with_dtype(data, vec![6, 4], dtype)?;
        a.set_requires_grad(true)?;
        let b = param(&[6, 2], 0.2, dtype)?;
        let row = BsrMatrix::from_dense(&a.transpose(0, 1)?, [2, 3])?;
        let col = BscMatrix::from_dense(&a.transpose(0, 1)?, [2, 3])?;
        assert_eq!(row.nnzb(), 3);
        assert_eq!(col.nnzb(), 3);
        check(
            &format!("from_dense{suffix}"),
            row.matmul(&b)?,
            &[a.clone(), b.clone()],
        )?;
        check(&format!("from_dense{suffix}"), col.matmul(&b)?, &[a, b])?;
    }
    let v = Tensor::parameter(vec![0., 0.7, -0.2, 0.5], vec![4])?;
    let coo = CooTensor::new(vec![vec![0, 1, 1, 3], vec![4, 0, 0, 5]], v.clone(), [4, 6])?;
    let row = BsrMatrix::from_coo(&coo, [2, 3])?;
    let col = BscMatrix::from_coo(&coo, [2, 3])?;
    assert_eq!(row.nnzb(), 3); // The explicit zero keeps its whole block.
    close(&row.to_dense()?.data(), &coo.to_dense()?.data(), 1e-14);
    close(&col.to_dense()?.data(), &coo.to_dense()?.data(), 1e-14);
    assert_eq!(
        row.to_dense()?.sum()?.gradients(&[v], None, false)?[0].data(),
        vec![1.; 4]
    );
    Ok(())
}

#[test]
fn huge_sparse_extent_and_empty_products_do_not_materialize_matrix() -> Result<()> {
    let v = Tensor::parameter(vec![1., 2., 3., 4.], vec![1, 2, 2])?;
    let row = BsrMatrix::new(vec![0, 1], vec![499_999_999], v.clone(), [2, 1_000_000_000])?;
    let coo = row.to_coo()?;
    assert_eq!(coo.nnz(), 4);
    assert_eq!(
        coo.indices()[1],
        vec![999_999_998, 999_999_999, 999_999_998, 999_999_999]
    );
    let transposed = row.transpose()?;
    assert_eq!(transposed.column_ptr(), &[0, 1]);
    assert_eq!(transposed.shape(), [1_000_000_000, 2]);
    let empty = Tensor::new(vec![], vec![1_000_000_000, 0])?;
    let out = row.matmul(&empty)?;
    assert_eq!(out.shape(), [2, 0]);
    assert_eq!(
        out.sum()?.gradients(&[v], None, false)?[0].data(),
        vec![0.; 4]
    );
    let empty_values = Tensor::parameter(vec![], vec![0, 2, 3])?;
    let row = BsrMatrix::new(vec![0, 0, 0], vec![], empty_values.clone(), [4, 6])?;
    let b = Tensor::parameter(vec![1.; 12], vec![6, 2])?;
    let out = row.matmul(&b)?;
    assert_eq!(out.data(), vec![0.; 8]);
    let gs = out.sum()?.gradients(&[empty_values, b], None, true)?;
    assert_eq!(gs[0].shape(), [0, 2, 3]);
    assert_eq!(gs[1].data(), vec![0.; 12]);
    assert_eq!(
        BsrMatrix::new(vec![0], vec![], Tensor::new(vec![], vec![0, 2, 3])?, [0, 6])?
            .to_dense()?
            .shape(),
        [0, 6]
    );
    Ok(())
}

#[test]
fn transpose_shares_storage_and_preserves_half_payloads() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let bits = vec![0x8000, 0x7f81, 0x7c01, 0xffff, 0, 0x3c00];
        let v = if dtype == DType::F16 {
            Tensor::from_f16_bits(bits.clone(), vec![1, 2, 3])?
        } else {
            Tensor::from_bf16_bits(bits.clone(), vec![1, 2, 3])?
        };
        let row = BsrMatrix::new(vec![0, 1], vec![0], v.clone(), [2, 3])?;
        let col = row.transpose()?;
        assert_eq!(col.values().storage_id(), v.storage_id());
        let expected = vec![bits[0], bits[3], bits[1], bits[4], bits[2], bits[5]];
        let actual = if dtype == DType::F16 {
            col.values().data_f16_bits()?
        } else {
            col.values().data_bf16_bits()?
        };
        assert_eq!(actual, expected);
        assert_eq!(col.transpose()?.values().storage_id(), v.storage_id());
    }
    let dense = Tensor::new(vec![f64::NAN, 0., 0., 0.], vec![2, 2])?;
    assert_eq!(BsrMatrix::from_dense(&dense, [2, 2])?.nnzb(), 1);
    let zero = Tensor::full(&[2, 2], -0., DType::F64)?;
    assert_eq!(BsrMatrix::from_dense(&zero, [2, 2])?.nnzb(), 0);
    Ok(())
}

#[test]
fn invalid_geometry_pointers_dtypes_and_rhs_are_rejected() -> Result<()> {
    let v = Tensor::full(&[1, 2, 3], 1., DType::F64)?;
    for ptr in [
        vec![],
        vec![1, 1, 1],
        vec![0, 2, 1],
        vec![0, 1],
        vec![0, 0, 2],
    ] {
        assert!(BsrMatrix::new(ptr, vec![0], v.clone(), [4, 6]).is_err());
    }
    assert!(BsrMatrix::new(vec![0, 1, 1], vec![2], v.clone(), [4, 6]).is_err());
    assert!(BscMatrix::new(vec![0, 1, 1], vec![2], v.clone(), [4, 6]).is_err());
    assert!(BsrMatrix::new(vec![0, 1, 1], vec![0], v.clone(), [3, 6]).is_err());
    assert!(
        BsrMatrix::new(
            vec![0, 0],
            vec![],
            Tensor::new(vec![], vec![0, 0, 3])?,
            [0, 3]
        )
        .is_err()
    );
    assert!(BsrMatrix::new(vec![0, 1, 1], vec![0], v.to_dtype(DType::I64)?, [4, 6]).is_err());
    assert!(BsrMatrix::new(vec![0, 1, 1], vec![0], v.flatten()?, [4, 6]).is_err());
    let row = BsrMatrix::new(vec![0, 1, 1], vec![0], v, [4, 6])?;
    assert!(row.matmul(&Tensor::full(&[5, 2], 1., DType::F64)?).is_err());
    assert!(row.matmul(&Tensor::full(&[6, 2], 1., DType::F32)?).is_err());
    assert!(BsrMatrix::from_dense(&Tensor::full(&[2, 2], 0., DType::F64)?, [2, 3]).is_err());
    let vector = CooTensor::new(vec![vec![0]], Tensor::new(vec![1.], vec![1])?, vec![2])?;
    assert!(BsrMatrix::from_coo(&vector, [1, 1]).is_err());
    Ok(())
}

#[test]
fn block_parameters_train_with_adam_and_vector_rhs() -> Result<()> {
    let values = Tensor::parameter(vec![0.; 12], vec![3, 2, 2])?;
    let row = BsrMatrix::new(vec![0, 2, 3], vec![0, 1, 1], values.clone(), [4, 4])?;
    let known = BsrMatrix::new(
        vec![0, 2, 3],
        vec![0, 1, 1],
        Tensor::new(
            (0..12).map(|i| i as f64 * 0.05 - 0.2).collect(),
            vec![3, 2, 2],
        )?,
        [4, 4],
    )?;
    let x = Tensor::eye(4, DType::F64)?;
    let target = known.matmul(&x)?;
    let mut opt = Adam::new(vec![values], 0.03)?;
    for _ in 0..250 {
        opt.zero_grad();
        row.matmul(&x)?.sub(&target)?.square()?.mean()?.backward()?;
        opt.step()?;
    }
    assert!(row.matmul(&x)?.sub(&target)?.square()?.mean()?.item()? < 1e-10);
    let vector = Tensor::new(vec![0.2, 0.3, -0.1, 0.4], vec![4])?;
    close(
        &row.matmul(&vector)?.data(),
        &row.to_dense()?.matmul(&vector)?.data(),
        1e-13,
    );
    Ok(())
}

#[test]
fn half_block_vjps_accumulate_subnormals_before_narrowing() -> Result<()> {
    let expected = fixture();
    for (dtype, suffix, exponent) in [(DType::F16, "16", -24), (DType::BF16, "bf16", -133)] {
        for (name, value, incoming) in [
            ("subnormal", 2_f64.powi(exponent), 0.5),
            ("large_seed", 1e-7, 65504.),
        ] {
            let values = Tensor::full(&[1, 1, 1], 1., dtype)?;
            values.set_requires_grad(true)?;
            let source = Tensor::new_with_dtype(vec![value, 0., value, 0.], vec![2, 2], dtype)?;
            source.set_requires_grad(true)?;
            let dense = source.narrow(1, 0, 1)?.transpose(0, 1)?;
            assert!(!dense.is_contiguous());
            let row = BsrMatrix::new(vec![0, 1], vec![0], values.clone(), [1, 1])?;
            let col = BscMatrix::new(vec![0, 1], vec![0], values.clone(), [1, 1])?;
            let key = format!("half{suffix}.{name}");
            let seed = Tensor::full(&[1, 2], incoming, dtype)?;
            for out in [row.matmul(&dense)?, col.matmul(&dense)?] {
                assert_eq!(out.data(), expected[&format!("{key}.out")[..]]);
                let inputs = [values.clone(), source.clone()];
                let normal = out.gradients(&inputs, Some(&seed), false)?;
                let graph = out.gradients(&inputs, Some(&seed), true)?;
                for i in 0..2 {
                    assert_eq!(normal[i].dtype(), dtype);
                    assert_eq!(graph[i].dtype(), dtype);
                    assert_eq!(normal[i].data(), expected[&format!("{key}.g{i}")[..]]);
                    assert_eq!(graph[i].data(), normal[i].data());
                }
                let mixed =
                    graph[0]
                        .sum()?
                        .gradients(std::slice::from_ref(&source), None, false)?;
                assert_eq!(mixed[0].data(), expected[&format!("{key}.mixed")[..]]);
                values.zero_grad();
                source.zero_grad();
                out.backward_with_grad(&seed.data())?;
                assert_eq!(values.grad().unwrap(), normal[0].data());
                assert_eq!(source.grad().unwrap(), normal[1].data());
            }
        }
    }
    Ok(())
}
