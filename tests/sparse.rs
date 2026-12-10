use xiyiml::{
    DType, Result, Tensor,
    sparse::{CooTensor, CsrMatrix},
};

fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/sparse_cpu.tsv")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}\t")))
        .unwrap_or_else(|| panic!("missing {name}"))
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "index{i}: {a} vs {b}"
        );
    }
}
fn matrix(dtype: DType) -> Result<(CooTensor, Tensor, Tensor)> {
    let values = Tensor::new_with_dtype(vec![0.4, -0.7, 0.2, 1.3, 0.5, -0.8], vec![6], dtype)?;
    values.set_requires_grad(true)?;
    let dense = Tensor::new_with_dtype(
        (0..12).map(|i| f64::from(i) * 0.17 - 0.6).collect(),
        vec![4, 3],
        dtype,
    )?;
    dense.set_requires_grad(true)?;
    let sparse = CooTensor::new(
        vec![vec![2, 0, 2, 1, 0, 2], vec![1, 3, 1, 0, 3, 2]],
        values.clone(),
        vec![3, 4],
    )?;
    Ok((sparse, values, dense))
}

#[test]
fn sparse_coo_csr_forward_and_gradients_match_pytorch_cpu() -> Result<()> {
    for (dtype, label, tol) in [(DType::F64, "f64", 1e-12), (DType::F32, "f32", 2e-6)] {
        let (a, values, b) = matrix(dtype)?;
        assert!(!a.is_coalesced());
        let y = a.matmul(&b)?;
        close(&y.data(), &fixture(&format!("{label}.mm")), tol);
        y.square()?.sum()?.backward()?;
        close(
            &values.grad().unwrap(),
            &fixture(&format!("{label}.values_grad")),
            tol,
        );
        close(
            &b.grad().unwrap(),
            &fixture(&format!("{label}.dense_grad")),
            tol,
        );
        close(
            &a.to_dense()?.data(),
            &fixture(&format!("{label}.dense")),
            tol,
        );
        let coalesced = a.coalesce()?;
        assert!(coalesced.is_coalesced());
        assert_eq!(coalesced.indices(), &[vec![0, 1, 2, 2], vec![3, 0, 1, 2]]);
        close(
            &coalesced.values().data(),
            &fixture(&format!("{label}.coalesced_values")),
            tol,
        );
        let csr = a.to_csr()?;
        assert!(csr.is_canonical());
        assert_eq!(csr.row_ptr(), [0, 1, 2, 4]);
        assert_eq!(csr.column_indices(), [3, 0, 1, 2]);
        close(
            &csr.matmul(&b)?.data(),
            &fixture(&format!("{label}.csr")),
            tol,
        );
    }
    Ok(())
}

#[test]
fn coalesce_keeps_duplicate_and_zero_value_derivatives() -> Result<()> {
    let values = Tensor::parameter(vec![0.0, 2.0, -2.0, 3.0], vec![4])?;
    let a = CooTensor::new(
        vec![vec![1, 0, 0, 1], vec![0, 1, 1, 0]],
        values.clone(),
        vec![2, 2],
    )?;
    let dense = a.coalesce()?.to_dense()?;
    assert_eq!(dense.data(), [0., 0., 3., 0.]);
    dense.square()?.sum()?.backward()?;
    assert_eq!(values.grad().unwrap(), [6., 0., 0., 6.]);
    assert_eq!(a.coalesce()?.nnz(), 2);
    let h = a.to_dense()?.square()?.sum()?.hessian(&values)?.data();
    assert_eq!(
        h,
        [
            2., 0., 0., 2., 0., 2., 2., 0., 0., 2., 2., 0., 2., 0., 0., 2.
        ]
    );
    Ok(())
}

#[test]
fn sparse_matmul_second_derivatives_match_finite_differences() -> Result<()> {
    let (a, values, b) = matrix(DType::F64)?;
    let f = || a.matmul(&b)?.square()?.mean();
    let h = f()?.hessian(&values)?.data();
    let original = values.data();
    for column in 0..values.numel() {
        let mut p = original.clone();
        p[column] += 1e-5;
        values.assign(&p)?;
        let plus = f()?.gradients(std::slice::from_ref(&values), None, false)?[0].data();
        p[column] -= 2e-5;
        values.assign(&p)?;
        let minus = f()?.gradients(std::slice::from_ref(&values), None, false)?[0].data();
        for row in 0..values.numel() {
            let expected = (plus[row] - minus[row]) / 2e-5;
            assert!((h[row * values.numel() + column] - expected).abs() < 1e-8);
        }
    }
    values.assign(&original)?;
    let h = f()?.hessian(&b)?;
    assert_eq!(h.shape(), [4, 3, 4, 3]);
    assert!(h.data().iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn empty_scalar_vector_and_noncontiguous_values_are_supported() -> Result<()> {
    let v = Tensor::parameter(vec![], vec![0])?;
    let empty = CooTensor::new(vec![vec![], vec![]], v.clone(), vec![0, 3])?;
    let b = Tensor::ones(&[3, 2])?;
    assert_eq!(empty.matmul(&b)?.shape(), [0, 2]);
    empty.matmul(&b)?.sum()?.backward()?;
    assert_eq!(v.grad(), Some(vec![]));
    assert_eq!(empty.to_csr()?.row_ptr(), [0]);
    let scalar = CooTensor::new(vec![], Tensor::new(vec![1., 2.], vec![2])?, vec![])?;
    assert_eq!(scalar.coalesce()?.to_dense()?.item()?, 3.);
    let (a, _, _) = matrix(DType::F64)?;
    assert_eq!(a.matmul(&Tensor::ones(&[4])?)?.shape(), [3]);
    let base = Tensor::parameter(vec![1., 9., 2., 9., 3., 9.], vec![6])?;
    let sliced = base.slice(0, None, None, 2)?;
    assert!(!sliced.is_contiguous());
    let diag = CooTensor::new(vec![vec![0, 1, 2], vec![0, 1, 2]], sliced, vec![3, 3])?;
    diag.to_dense()?.sum()?.backward()?;
    assert_eq!(base.grad().unwrap(), [1., 0., 1., 0., 1., 0.]);
    Ok(())
}

#[test]
fn invalid_sparse_metadata_returns_errors() -> Result<()> {
    assert!(CooTensor::new(vec![vec![0]], Tensor::ones(&[2])?, vec![3]).is_err());
    assert!(CooTensor::new(vec![vec![3]], Tensor::ones(&[1])?, vec![3]).is_err());
    assert!(CooTensor::new(vec![vec![0]], Tensor::from_i64(vec![1], vec![1])?, vec![3]).is_err());
    assert!(CooTensor::new(vec![vec![]], Tensor::zeros(&[0])?, vec![usize::MAX]).is_err());
    for ptr in [vec![1, 1, 2], vec![0, 3, 2], vec![0, 1], vec![0, 0, 1]] {
        assert!(CsrMatrix::new(ptr, vec![0, 1], Tensor::ones(&[2])?, [2, 2]).is_err());
    }
    assert!(CsrMatrix::new(vec![0, 1, 2], vec![0, 2], Tensor::ones(&[2])?, [2, 2]).is_err());
    let a = CsrMatrix::new(
        vec![0, 3, 3],
        vec![1, 0, 1],
        Tensor::new(vec![1., 2., 3.], vec![3])?,
        [2, 2],
    )?;
    assert!(!a.is_canonical());
    assert_eq!(a.coalesce()?.to_dense()?.data(), [2., 4., 0., 0.]);
    assert_eq!(a.transpose()?.to_dense()?.data(), [2., 0., 4., 0.]);
    Ok(())
}
