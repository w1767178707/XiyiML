use xiyiml::{
    Result, Tensor,
    data::{BatchConfig, DataLoader, StackCollate, TensorDataset},
};

#[test]
fn bulk_stack_preserves_storage_bits_and_independent_batch_storage() -> Result<()> {
    let input = Tensor::from_f32_bits(vec![0x7f80_0042, 0x8000_0000, 0xff80_0001, 1], [2, 2])?;
    let targets = Tensor::from_i64(vec![i64::MAX, i64::MIN], [2])?;
    let set = TensorDataset::new(input, targets)?;
    let mut batches =
        DataLoader::from_indices(&set, vec![1, 0, 1], BatchConfig::default(), StackCollate)?;
    let batch = batches.next().unwrap()?;
    assert_eq!(
        batch.inputs.data_f32_bits()?,
        [0xff80_0001, 1, 0x7f80_0042, 0x8000_0000, 0xff80_0001, 1]
    );
    assert_eq!(batch.targets.data_i64()?, [i64::MIN, i64::MAX, i64::MIN]);
    assert_ne!(set.inputs().storage_id(), batch.inputs.storage_id());
    Ok(())
}

#[test]
fn strided_gather_with_grad_preserves_bits_and_accumulates_duplicate_rows() -> Result<()> {
    let x = Tensor::from_f32_bits(vec![0xff80_0024, 0x8000_0000, 1, 0x7f80_0024], [2, 2])?;
    x.set_requires_grad(true)?;
    let y = x.transpose(0, 1)?.gather_rows(&[1, 1, 0])?;
    assert_eq!(
        y.data_f32_bits()?,
        [
            0x8000_0000,
            0x7f80_0024,
            0x8000_0000,
            0x7f80_0024,
            0xff80_0024,
            1
        ]
    );
    y.backward_with_grad(&[1.; 6])?;
    assert_eq!(x.grad().unwrap(), [1., 2., 1., 2.]);
    Ok(())
}
