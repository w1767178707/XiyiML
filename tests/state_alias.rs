use xiyiml::{Result, Tensor, checkpoint::restore_named_tensors};
#[test]
fn state_sources_are_snapshotted_before_aliasing_destinations_change() -> Result<()> {
    let a = Tensor::from_i64(vec![i64::MAX], vec![1])?;
    let b = Tensor::from_i64(vec![i64::MIN], vec![1])?;
    restore_named_tensors(
        &[("a".into(), a.clone()), ("b".into(), b.clone())],
        &[("a".into(), b.clone()), ("b".into(), a.clone())],
    )?;
    assert_eq!(a.data_i64()?, [i64::MIN]);
    assert_eq!(b.data_i64()?, [i64::MAX]);
    Ok(())
}
#[test]
fn conflicting_overlapping_views_and_expanded_targets_fail_atomically() -> Result<()> {
    let base = Tensor::new(vec![1., 2., 3.], vec![3])?;
    let a = base.narrow(0, 0, 2)?;
    let b = base.narrow(0, 1, 2)?;
    assert!(
        restore_named_tensors(
            &[("a".into(), a.clone()), ("b".into(), b.clone())],
            &[
                ("a".into(), Tensor::new(vec![4., 5.], vec![2])?),
                ("b".into(), Tensor::new(vec![6., 7.], vec![2])?)
            ]
        )
        .is_err()
    );
    assert_eq!(base.data(), [1., 2., 3.]);
    restore_named_tensors(
        &[("a".into(), a), ("b".into(), b)],
        &[
            ("a".into(), Tensor::new(vec![4., 5.], vec![2])?),
            ("b".into(), Tensor::new(vec![5., 6.], vec![2])?),
        ],
    )?;
    assert_eq!(base.data(), [4., 5., 6.]);
    let first = Tensor::scalar(1.);
    let expanded = Tensor::scalar(2.).expand(&[2])?;
    assert!(
        restore_named_tensors(
            &[("a".into(), first.clone()), ("b".into(), expanded)],
            &[
                ("a".into(), Tensor::scalar(9.)),
                ("b".into(), Tensor::ones(&[2])?)
            ]
        )
        .is_err()
    );
    assert_eq!(first.item()?, 1.);
    Ok(())
}
