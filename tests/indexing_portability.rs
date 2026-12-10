use xiyiml::{Result, Tensor, tensor::ScatterReduction};

#[test]
fn wide_i64_indices_never_truncate_to_a_valid_machine_index() -> Result<()> {
    let x = Tensor::parameter(vec![0., 1., 2., 3., 4., 5.], vec![2, 3])?;
    let before = x.data();
    let version = x.version();
    let source = Tensor::ones(&[1, 1])?;
    // On 32-bit targets the positive values used to truncate to index 0 or 1.
    // Negative extremes also exercise checked magnitude/subtraction conversion.
    for raw in [
        4_294_967_296,
        4_294_967_297,
        i64::MAX,
        i64::MIN,
        -4_294_967_297,
    ] {
        let index = Tensor::from_i64(vec![raw], vec![1, 1])?;
        assert!(x.gather(1, &index).is_err());
        assert!(x.take_along_dim(&index, Some(1)).is_err());
        assert!(x.scatter_add(1, &index, &source).is_err());
        assert!(
            x.scatter_reduce(1, &index, &source, ScatterReduction::Sum, true)
                .is_err()
        );
        let prefix = index.reshape(&[1])?;
        assert!(x.index(std::slice::from_ref(&prefix)).is_err());
        assert!(
            x.index_put(&[prefix], &Tensor::ones(&[1, 3])?, false)
                .is_err()
        );
    }
    let last = Tensor::from_i64(vec![-1], vec![1])?;
    assert_eq!(x.index(&[last])?.data(), [3., 4., 5.]);
    assert_eq!(x.data(), before);
    assert_eq!(x.version(), version);
    assert!(x.grad().is_none());
    Ok(())
}
