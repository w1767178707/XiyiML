use xiyiml::{Result, Tensor, nn::*};

const LENGTHS: [usize; 4] = [2, 5, 2, 3];

fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/sequence_batch_cpu.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .unwrap()
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect()
}

fn lengths_fixture(name: &str) -> Vec<usize> {
    fixture(name).into_iter().map(|n| n as usize).collect()
}

fn samples() -> Result<Vec<Tensor>> {
    LENGTHS
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            Tensor::new(
                (0..2 * n).map(|x| (16 * i + x) as f64).collect(),
                vec![2, n],
            )?
            .transpose(0, 1)
        })
        .collect()
}

#[test]
fn direct_pack_unpack_and_final_timestep_match_pytorch_gradients() -> Result<()> {
    let source: Vec<_> = samples()?
        .into_iter()
        .map(|x| Tensor::parameter(x.data(), x.shape()))
        .collect::<Result<_>>()?;
    let packed = pack_sequence(&source, false)?;
    assert_eq!(packed.batch_sizes, lengths_fixture("sizes"));
    assert_eq!(packed.lengths()?, LENGTHS);
    assert_eq!(
        packed.sorted_indices.as_ref().unwrap(),
        &lengths_fixture("order")
    );
    assert_eq!(
        invert_permutation(packed.sorted_indices.as_ref().unwrap())?,
        lengths_fixture("inverse")
    );
    assert_eq!(packed.data.data(), fixture("data"));
    let last = packed.last_valid()?;
    assert_eq!(last.data(), fixture("last"));
    let joined = Tensor::concat(&unpack_sequence(&packed)?, 0)?;
    assert_eq!(joined.data(), fixture("unpacked"));
    let weights = Tensor::new(
        (0..joined.numel()).map(|v| v as f64).collect(),
        joined.shape(),
    )?;
    joined
        .square()?
        .mul(&weights)?
        .sum()?
        .add(&last.sum()?)?
        .backward()?;
    let gradient: Vec<_> = source.iter().flat_map(|v| v.grad().unwrap()).collect();
    assert_eq!(gradient, fixture("grad"));
    Ok(())
}

#[test]
fn left_and_right_padding_roundtrip_and_masks_match_torch() -> Result<()> {
    let source = samples()?;
    let packed = pack_sequence(&source, false)?;
    for (side, name) in [(PaddingSide::Right, "right"), (PaddingSide::Left, "left")] {
        for batch_first in [false, true] {
            let (padded, lengths) =
                pad_packed_sequence_with_side(&packed, batch_first, -3.0, Some(7), side)?;
            let batch_major = if batch_first {
                padded.clone()
            } else {
                padded.transpose(0, 1)?
            };
            assert_eq!(batch_major.data(), fixture(name));
            let lengths_tensor =
                Tensor::from_i64(vec![2, 99, 5, 99, 2, 99, 3, 99], vec![4, 2])?.select(1, 0)?;
            let restored = if side == PaddingSide::Right {
                pack_padded_sequence_tensor(&padded, &lengths_tensor, batch_first, false)?
            } else {
                pack_padded_sequence_with_side(&padded, &lengths, batch_first, false, side)?
            };
            assert_eq!(restored.data.data(), fixture("data"));
            assert_eq!(restored.unsorted_indices, packed.unsorted_indices);
            let from_padded = unpad_sequence_with_side(&padded, &lengths, batch_first, side)?;
            assert_eq!(Tensor::concat(&from_padded, 0)?.data(), fixture("unpacked"));
            let mask = key_padding_mask_from_lengths(&lengths, Some(7), side)?;
            assert_eq!(mask.shape(), [4, 7]);
            assert_eq!(
                mask.data_bool()?,
                fixture(&format!("{name}.mask"))
                    .iter()
                    .map(|&x| x != 0.0)
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn unpad_accepts_empty_samples_and_strided_padded_data() -> Result<()> {
    let x = Tensor::parameter((0..36).map(f64::from).collect(), vec![3, 4, 3])?;
    let lengths = Tensor::from_i64(vec![2, 0, 3], vec![3])?;
    let items = unpad_sequence_tensor(&x.transpose(0, 1)?, &lengths, false)?;
    assert_eq!(items[1].shape(), [0, 3]);
    let joined = Tensor::concat(&items, 0)?;
    assert_eq!(joined.data(), fixture("unpad"));
    joined.square()?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), fixture("unpad.grad"));
    assert!(unpad_sequence(&Tensor::zeros(&[0, 4, 3])?, &[], true)?.is_empty());
    assert_eq!(
        key_padding_mask_from_lengths(&[0, 0], None, PaddingSide::Left)?.shape(),
        [2, 0]
    );
    assert_eq!(
        key_padding_mask_from_lengths(&[], Some(3), PaddingSide::Right)?.shape(),
        [0, 3]
    );
    Ok(())
}

#[test]
fn packed_utilities_preserve_integer_bits_and_zero_width_features() -> Result<()> {
    let data = Tensor::from_i64(vec![i64::MAX, 2, i64::MIN, 3], vec![2, 2])?;
    let packed = pack_padded_sequence(&data, &[1, 2], true, false)?;
    assert_eq!(packed.last_valid()?.data_i64()?, [i64::MAX, 3]);
    let items = unpack_sequence(&packed)?;
    assert_eq!(items[1].data_i64()?, [i64::MIN, 3]);
    let empty_features = Tensor::zeros(&[2, 5, 0])?;
    let packed = pack_padded_sequence(&empty_features, &[2, 3], true, false)?;
    assert_eq!(packed.data.shape(), [5, 0]);
    assert_eq!(packed.last_valid()?.shape(), [2, 0]);
    assert_eq!(unpack_sequence(&packed)?[0].shape(), [2, 0]);
    assert_eq!(
        pad_packed_sequence(&packed, false, 0.0, Some(6))?.0.shape(),
        [6, 2, 0]
    );
    Ok(())
}

#[test]
fn second_derivative_excludes_left_padding_and_respects_original_order() -> Result<()> {
    let x = Tensor::parameter((1..=6).map(f64::from).collect(), vec![2, 3])?;
    let packed = pack_padded_sequence_with_side(&x, &[1, 3], true, false, PaddingSide::Left)?;
    let (shifted, _) =
        pad_packed_sequence_with_side(&packed, false, -7.0, Some(5), PaddingSide::Left)?;
    let objective = shifted
        .square()?
        .sum()?
        .add(&packed.last_valid()?.square()?.sum()?)?;
    let direction = Tensor::ones(&[2, 3])?;
    assert_eq!(
        objective.hvp(&x, &direction, false)?.data(),
        [0., 0., 4., 2., 2., 4.]
    );
    Ok(())
}

#[test]
fn reject_bad_lengths_and_permutations_before_indexing() -> Result<()> {
    assert_eq!(invert_permutation(&[])?, Vec::<usize>::new());
    for invalid in [&[1, 1][..], &[2, 0][..]] {
        assert!(invert_permutation(invalid).is_err());
    }
    let input = Tensor::zeros(&[2, 3])?;
    for invalid in [
        Tensor::zeros(&[2])?,
        Tensor::from_i64(vec![1, 2], vec![2, 1])?,
        Tensor::from_i64(vec![-1, 2], vec![2])?,
    ] {
        assert!(pack_padded_sequence_tensor(&input, &invalid, true, false).is_err());
        assert!(unpad_sequence_tensor(&input, &invalid, true).is_err());
    }
    assert!(unpad_sequence(&input, &[1, 4], true).is_err());
    assert!(unpad_sequence(&input, &[2], true).is_err());
    assert!(key_padding_mask_from_lengths(&[2], Some(1), PaddingSide::Right).is_err());
    assert!(key_padding_mask_from_lengths(&[1], Some(usize::MAX), PaddingSide::Left).is_err());
    let mut packed = pack_padded_sequence(&input, &[2, 1], true, true)?;
    assert!(
        pad_packed_sequence_with_side(&packed, false, 0.0, Some(1), PaddingSide::Left).is_err()
    );
    packed.batch_sizes[0] = 0;
    assert!(unpack_sequence(&packed).is_err());
    assert!(packed.last_valid().is_err());
    Ok(())
}
