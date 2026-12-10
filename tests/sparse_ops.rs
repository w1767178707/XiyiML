use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    sparse::{CooTensor, CscMatrix, CsrMatrix},
};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/sparse_ops_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (name, values) = s.split_once('|').unwrap();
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
fn close(name: &str, a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "{name}");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "{name}[{i}]: {a} != {b}"
        );
    }
}
fn check(name: &str, out: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let f = fixtures();
    close(name, &out.data(), &f[&format!("{name}.out")[..]], 2e-11);
    let gs = out
        .tanh()?
        .square()?
        .sum()?
        .gradients_with_zeros(inputs, None, true)?;
    let mut dot = Tensor::scalar(0.);
    for (i, g) in gs.iter().enumerate() {
        close(name, &g.data(), &f[&format!("{name}.g{i}")[..]], 2e-10);
        let dir = Tensor::new(
            (0..g.numel()).map(|j| j as f64 * 0.031 + 0.17).collect(),
            g.shape(),
        )?;
        dot = dot.add(&g.mul(&dir)?.sum()?)?;
    }
    for (i, h) in dot
        .gradients_with_zeros(inputs, None, false)?
        .iter()
        .enumerate()
    {
        close(name, &h.data(), &f[&format!("{name}.h{i}")[..]], 2e-9);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
fn a() -> Result<(CooTensor, Tensor)> {
    let v = Tensor::parameter(vec![0.4, -0.7, 0.2, 1.3, 0.5, -0.8], vec![6])?;
    Ok((
        CooTensor::new(
            vec![vec![2, 0, 2, 1, 0, 2], vec![1, 3, 1, 0, 3, 2]],
            v.clone(),
            vec![3, 4],
        )?,
        v,
    ))
}
fn b() -> Result<(CooTensor, Tensor)> {
    let v = Tensor::parameter(vec![-0.2, 0.6, 0.7, -0.5, 0.3, 0.2], vec![6])?;
    Ok((
        CooTensor::new(
            vec![vec![3, 1, 0, 2, 1, 2], vec![2, 0, 1, 1, 2, 1]],
            v.clone(),
            vec![4, 3],
        )?,
        v,
    ))
}
fn c() -> Result<(CooTensor, Tensor)> {
    let v = Tensor::parameter(vec![0.3, -0.5, 0.7, 0.2], vec![4])?;
    Ok((
        CooTensor::new(
            vec![vec![0, 1, 2, 2], vec![3, 1, 1, 3]],
            v.clone(),
            vec![3, 4],
        )?,
        v,
    ))
}

#[test]
fn sparse_softmax_logsoftmax_coalesce_duplicates_and_match_native_and_hvps() -> Result<()> {
    let (a, v) = a()?;
    for d in 0..2 {
        let soft = a.softmax(d)?;
        let log = a.log_softmax(d)?;
        assert!(soft.is_coalesced());
        assert_eq!(soft.indices(), a.coalesce()?.indices());
        check(
            &format!("softmax{d}"),
            soft.values(),
            std::slice::from_ref(&v),
        )?;
        check(
            &format!("logsoftmax{d}"),
            log.values(),
            std::slice::from_ref(&v),
        )?;
    }
    let v = Tensor::parameter(vec![0.3, -0.4, 0.7, 0.2, -0.5, 0.8], vec![6])?;
    let a = CooTensor::new(
        vec![
            vec![1, 0, 1, 1, 0, 1],
            vec![2, 1, 2, 0, 1, 1],
            vec![3, 0, 3, 1, 2, 2],
        ],
        v.clone(),
        vec![2, 3, 4],
    )?;
    for d in 0..3 {
        check(
            &format!("rank3_{d}"),
            a.softmax(d)?.values(),
            std::slice::from_ref(&v),
        )?;
    }
    Ok(())
}

#[test]
fn sparse_reductions_keepdims_and_rank_zero_match_native_gradients() -> Result<()> {
    let (a, v) = a()?;
    for (name, dims) in [("1", vec![1]), ("0", vec![0]), ("01", vec![0, 1])] {
        let out = a.sum_dims(&dims, false)?;
        assert!(out.is_coalesced());
        check(
            &format!("sum{name}"),
            &out.to_dense()?,
            std::slice::from_ref(&v),
        )?;
    }
    let out = a.sum_dims(&[-1], true)?;
    assert_eq!(out.shape(), [3, 1]);
    check("sum_keep", &out.to_dense()?, std::slice::from_ref(&v))?;
    assert_eq!(a.sum_dims(&[], false)?.to_dense()?.data(), a.sum()?.data());
    let scalar = a.sum_dims(&[0, 1], false)?;
    assert_eq!(scalar.shape(), []);
    assert_eq!(scalar.nnz(), 1);
    assert_eq!(scalar.to_dense()?.data(), a.sum()?.data());
    Ok(())
}

#[test]
fn sparse_add_mul_and_sparse_matrix_product_preserve_mixed_hvps() -> Result<()> {
    let (a, av) = a()?;
    let (b, bv) = b()?;
    let (c, cv) = c()?;
    check("add", &a.add(&c)?.to_dense()?, &[av.clone(), cv.clone()])?;
    check("mul", &a.mul(&c)?.to_dense()?, &[av.clone(), cv])?;
    let out = a.matmul_sparse(&b)?;
    assert_eq!(out.shape(), [3, 3]);
    assert!(out.is_coalesced());
    check("mm", &out.to_dense()?, &[av, bv])?;
    Ok(())
}

#[test]
fn csc_layout_roundtrips_transposes_and_products_match_native() -> Result<()> {
    let f = fixtures();
    let (a, av) = a()?;
    let csc = a.to_csc()?;
    assert!(csc.is_canonical());
    close(
        "ptr",
        &csc.column_ptr()
            .iter()
            .map(|&i| i as f64)
            .collect::<Vec<_>>(),
        &f["csc.ptr"],
        0.,
    );
    close(
        "rows",
        &csc.row_indices()
            .iter()
            .map(|&i| i as f64)
            .collect::<Vec<_>>(),
        &f["csc.rows"],
        0.,
    );
    close("values", &csc.values().data(), &f["csc.values"], 1e-12);
    let rhs = Tensor::parameter(vec![0.1, 0.4, 0.7, 1., 1.3, 1.6, 1.9, 2.2], vec![4, 2])?;
    check("csc_mm", &csc.matmul(&rhs)?, &[av, rhs])?;
    assert_eq!(
        csc.to_csr()?.to_csc()?.to_dense()?.data(),
        a.to_dense()?.data()
    );
    assert_eq!(csc.transpose_to_csr()?.values().id(), csc.values().id());
    assert_eq!(
        csc.transpose_to_csr()?.to_dense()?.data(),
        a.to_dense()?.transpose(0, 1)?.data()
    );
    assert_eq!(csc.transpose()?.shape(), [4, 3]);
    let csr = a.to_csr()?;
    assert_eq!(csr.transpose_to_csc()?.values().id(), csr.values().id());
    assert_eq!(
        csr.transpose_to_csc()?.to_dense()?.data(),
        csc.transpose()?.to_dense()?.data()
    );
    let input = CscMatrix::new(
        vec![0, 2, 4],
        vec![2, 0, 1, 1],
        Tensor::parameter(vec![1., 2., 3., -3.], vec![4])?,
        [3, 2],
    )?;
    assert!(!input.is_canonical());
    assert!(input.coalesce()?.is_canonical());
    assert_eq!(input.coalesce()?.nnz(), 3);
    close(
        "CSCsoftmax",
        &csc.softmax(-1)?.to_dense()?.data(),
        &a.softmax(-1)?.to_dense()?.data(),
        1e-12,
    );
    close(
        "CSRlogsoftmax",
        &csr.log_softmax(0)?.to_dense()?.data(),
        &a.log_softmax(0)?.to_dense()?.data(),
        1e-12,
    );
    Ok(())
}

#[test]
fn explicit_zeros_stay_structural_and_all_inputs_keep_their_derivatives() -> Result<()> {
    let av = Tensor::parameter(vec![2., -2.], vec![2])?;
    let bv = Tensor::parameter(vec![3.], vec![1])?;
    let a = CooTensor::new(vec![vec![0, 0], vec![1, 1]], av.clone(), vec![2, 2])?;
    let b = CooTensor::new(vec![vec![0], vec![1]], bv.clone(), vec![2, 2])?;
    let c = a.mul(&b)?;
    assert_eq!(c.nnz(), 1);
    assert_eq!(c.values().data(), [0.]);
    let gs = c.sum()?.gradients(&[av.clone(), bv.clone()], None, false)?;
    assert_eq!(gs[0].data(), [3., 3.]);
    assert_eq!(gs[1].data(), [0.]);
    let right = b.transpose(0, 1)?;
    let product = a.matmul_sparse(&right)?;
    assert_eq!(product.nnz(), 1);
    assert_eq!(product.indices(), &[vec![0], vec![0]]);
    let h = product.sum()?.hessian(&av)?;
    assert_eq!(h.data(), [0.; 4]);
    let gs = product.sum()?.gradients(&[av, bv], None, false)?;
    assert_eq!(gs[0].data(), [3., 3.]);
    Ok(())
}

#[test]
fn empty_rows_supports_and_disjoint_intersections_are_valid() -> Result<()> {
    let empty = Tensor::parameter(vec![], vec![0])?;
    let a = CooTensor::new(vec![vec![], vec![]], empty.clone(), vec![3, 4])?;
    assert_eq!(a.softmax(-1)?.nnz(), 0);
    assert_eq!(a.log_softmax(0)?.nnz(), 0);
    assert_eq!(a.sum_dims(&[0, 1], false)?.to_dense()?.data(), [0.]);
    let (nonempty, v) = self::a()?;
    let intersection = a.mul(&nonempty)?;
    assert_eq!(intersection.nnz(), 0);
    let gs = intersection
        .sum()?
        .gradients_with_zeros(&[empty.clone(), v], None, false)?;
    assert_eq!(gs[0].shape(), [0]);
    assert!(gs[1].data().iter().all(|&v| v == 0.));
    let b = CooTensor::new(vec![vec![], vec![]], empty.clone(), vec![4, 0])?;
    assert_eq!(a.matmul_sparse(&b)?.shape(), [3, 0]);
    let c = CscMatrix::new(vec![0], vec![], empty, [3, 0])?;
    assert_eq!(c.to_coo()?.nnz(), 0);
    assert_eq!(c.transpose_to_csr()?.shape(), [0, 3]);
    Ok(())
}

#[test]
fn huge_logical_shapes_never_materialize_dense_workspaces() -> Result<()> {
    let n = 100_000_000;
    let av = Tensor::parameter(vec![2., 3.], vec![2])?;
    let bv = Tensor::parameter(vec![5., 7.], vec![2])?;
    let a = CooTensor::new(vec![vec![0, 999], vec![n - 1, 3]], av.clone(), vec![n, n])?;
    let b = CooTensor::new(vec![vec![n - 1, 3], vec![2, 777]], bv.clone(), vec![n, n])?;
    let c = a.matmul_sparse(&b)?;
    assert_eq!(c.nnz(), 2);
    assert_eq!(c.indices(), &[vec![0, 999], vec![2, 777]]);
    assert_eq!(c.values().data(), [10., 21.]);
    assert_eq!(a.softmax(1)?.values().data(), [1., 1.]);
    assert_eq!(a.sum_dims(&[1], false)?.shape(), [n]);
    assert_eq!(a.add(&a)?.nnz(), 2);
    let gs = c.sum()?.gradients(&[av, bv], None, false)?;
    assert_eq!(gs[0].data(), [5., 7.]);
    assert_eq!(gs[1].data(), [2., 3.]);
    Ok(())
}

#[test]
fn invalid_metadata_axes_and_product_budget_reject_without_mutation() -> Result<()> {
    let (a, av) = a()?;
    let (b, _) = b()?;
    let before = av.data();
    let version = av.version();
    assert!(a.matmul_sparse_with_limit(&b, 0).is_err());
    assert!(a.sum_dims(&[0, -2], false).is_err());
    assert!(a.sum_dims(&[2], false).is_err());
    assert!(a.softmax(-3).is_err());
    assert!(a.mul(&b).is_err());
    assert!(a.add(&b).is_err());
    assert!(a.matmul_sparse(&a).is_err());
    assert!(CscMatrix::new(vec![0, 2], vec![0], Tensor::ones(&[1])?, [2, 1]).is_err());
    assert!(CscMatrix::new(vec![0, 1], vec![2], Tensor::ones(&[1])?, [2, 1]).is_err());
    assert!(CscMatrix::new(vec![0], vec![], Tensor::zeros(&[0])?, [0, usize::MAX]).is_err());
    let rank3 = CooTensor::new(
        vec![vec![], vec![], vec![]],
        Tensor::zeros(&[0])?,
        vec![2, 3, 4],
    )?;
    assert!(rank3.to_csc().is_err());
    assert_eq!(av.data(), before);
    assert_eq!(av.version(), version);
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        let values = Tensor::new_with_dtype(vec![0.2, 0.8], vec![2], dtype)?;
        values.set_requires_grad(true)?;
        let sparse = CooTensor::new(vec![vec![0, 0], vec![0, 1]], values.clone(), vec![2, 2])?;
        let out = sparse.softmax(1)?.to_csc()?.to_dense()?;
        assert_eq!(out.dtype(), dtype);
        assert!(
            out.square()?.sum()?.gradients(&[values], None, false)?[0]
                .data()
                .iter()
                .all(|v| v.is_finite())
        );
    }
    // CSR conversion shares the same checked layout contract.
    assert!(CsrMatrix::new(vec![0, 1], vec![2], Tensor::ones(&[1])?, [1, 2]).is_err());
    Ok(())
}
