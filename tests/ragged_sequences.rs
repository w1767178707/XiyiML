use xiyiml::{
    DType, Result, Tensor,
    nn::{
        PaddingSide, RaggedBatch, pack_padded_sequence_tensor_with_side, pack_sequence,
        pad_packed_sequence_with_value, pad_sequence_with_value, unpad_sequence_tensor_with_side,
    },
};

fn reference(key: &str) -> Vec<f64> {
    include_str!("fixtures/ragged_sequence_cpu.txt")
        .lines()
        .filter_map(|s| s.split_once('='))
        .find(|(name, _)| *name == key)
        .unwrap()
        .1
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}
fn check(x: &Tensor, key: &str) {
    let expected = reference(key);
    assert_eq!(x.numel(), expected.len());
    for (i, (a, b)) in x.data().into_iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-11, "{key}[{i}]: {a} vs {b}");
    }
}
fn values() -> Result<Tensor> {
    Tensor::new((0..12).map(|i| i as f64 / 8. - 0.4).collect(), [2, 6])?.transpose(0, 1)
}

#[test]
fn jagged_padding_matches_torch_for_strided_values_lengths_and_higher_gradients() -> Result<()> {
    for (side, name) in [(PaddingSide::Left, "left"), (PaddingSide::Right, "right")] {
        let v = values()?;
        v.set_requires_grad(true)?;
        let metadata =
            Tensor::from_i64(vec![0, 99, 2, 99, 2, 99, 5, 99, 6, 99], [5, 2])?.select(1, 0)?;
        let r = RaggedBatch::from_offsets_tensor(v.clone(), &metadata)?;
        assert_eq!(r.values().storage_id(), v.storage_id());
        assert_eq!(r.get(3)?.storage_id(), v.storage_id());
        assert_eq!(r.lengths(), [2, 0, 3, 1]);
        metadata.assign_tensor(&Tensor::from_i64(vec![0; 5], [5])?)?;
        assert_eq!(r.offsets(), [0, 2, 2, 5, 6]);
        let fill = Tensor::parameter(vec![-0.625], [])?;
        let y = r.to_padded_with_value(true, &fill, Some(4), side)?;
        check(&y, &format!("{name}.padded"));
        let weights = Tensor::new((1..=32).map(|i| i as f64 / 8.).collect(), [4, 4, 2])?;
        let d =
            y.square()?
                .mul(&weights)?
                .sum()?
                .gradients(&[v.clone(), fill.clone()], None, true)?;
        check(&d[0], &format!("{name}.dx"));
        check(&d[1], &format!("{name}.dfill"));
        let h = d[0]
            .sum()?
            .add(&d[1])?
            .gradients(&[v.clone(), fill], None, false)?;
        check(&h[0], &format!("{name}.hx"));
        check(&h[1], &format!("{name}.hfill"));
        let time_major = y.transpose(0, 1)?;
        let round =
            RaggedBatch::from_padded_tensor(&time_major, &r.lengths_tensor()?, false, side)?;
        assert_eq!(round.values().data(), v.data());
        assert_eq!(round.offsets(), r.offsets());
        assert_eq!(
            r.key_padding_mask(Some(4), side)?
                .data_bool()?
                .iter()
                .filter(|v| **v)
                .count(),
            10
        );
        assert!(r.to_packed(false).is_err());
    }
    Ok(())
}

#[test]
fn stable_packed_interchange_and_tensor_side_variants_match_torch() -> Result<()> {
    let r = RaggedBatch::new(values()?, vec![0, 2, 5, 6])?;
    let p = r.to_packed(false)?;
    check(&p.data, "packed.data");
    assert_eq!(
        p.batch_sizes,
        reference("packed.batch_sizes")
            .iter()
            .map(|n| *n as usize)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        p.sorted_indices.as_ref().unwrap(),
        &reference("packed.sorted_indices")
            .iter()
            .map(|n| *n as usize)
            .collect::<Vec<_>>()
    );
    let from_packed = RaggedBatch::from_packed(&p)?;
    assert_eq!(from_packed.values().data(), r.values().data());
    assert_eq!(from_packed.offsets(), r.offsets());
    for side in [PaddingSide::Left, PaddingSide::Right] {
        for bf in [true, false] {
            let f = Tensor::scalar(-4.);
            let y = r.to_padded_with_value(bf, &f, Some(5), side)?;
            let lengths = r.lengths_tensor()?;
            let pp = pack_padded_sequence_tensor_with_side(&y, &lengths, bf, false, side)?;
            assert_eq!(pp.data.data(), p.data.data());
            let (y2, l) = pad_packed_sequence_with_value(&pp, bf, &f, Some(5), side)?;
            assert_eq!(l, r.lengths());
            assert_eq!(y2.data(), y.data());
            let items = unpad_sequence_tensor_with_side(&y2, &lengths, bf, side)?;
            assert_eq!(
                RaggedBatch::from_sequences(&items)?.values().data(),
                r.values().data()
            );
        }
    }
    Ok(())
}

#[test]
fn exact_i64_boolean_and_half_payloads_survive_padding_and_packing() -> Result<()> {
    let a = Tensor::from_i64(vec![i64::MIN, i64::MAX], [2])?;
    let b = Tensor::from_i64(vec![9_007_199_254_740_993], [1])?;
    let list = [a, b];
    let fill = Tensor::from_i64(vec![i64::MAX - 2], [])?;
    let padded = pad_sequence_with_value(&list, true, &fill, PaddingSide::Left)?;
    assert_eq!(
        padded.data_i64()?,
        [i64::MIN, i64::MAX, i64::MAX - 2, 9_007_199_254_740_993]
    );
    let p = pack_sequence(&list, true)?;
    assert_eq!(
        pad_packed_sequence_with_value(&p, true, &fill, None, PaddingSide::Left)?
            .0
            .data_i64()?,
        padded.data_i64()?
    );
    let bools = [
        Tensor::from_bool(vec![false, true], [2])?,
        Tensor::from_bool(vec![], [0])?,
    ];
    assert_eq!(
        pad_sequence_with_value(
            &bools,
            true,
            &Tensor::from_bool(vec![true], [])?,
            PaddingSide::Right
        )?
        .data_bool()?,
        [false, true, true, true]
    );
    for dtype in [DType::F16, DType::BF16] {
        let (bits, fill_bits) = if dtype == DType::F16 {
            ([0x8000, 0x7e15, 0x3c00], 0x7e03)
        } else {
            ([0x8000, 0x7fd5, 0x3f80], 0x7fc3)
        };
        let make = |data: Vec<u16>, shape: Vec<usize>| {
            if dtype == DType::F16 {
                Tensor::from_f16_bits(data, shape)
            } else {
                Tensor::from_bf16_bits(data, shape)
            }
        };
        let v = make(bits.to_vec(), vec![3])?;
        let batch = RaggedBatch::new(v, vec![0, 2, 3])?;
        let y = batch.to_padded_with_value(
            true,
            &make(vec![fill_bits], vec![])?,
            None,
            PaddingSide::Right,
        )?;
        let raw = if dtype == DType::F16 {
            y.data_f16_bits()?
        } else {
            y.data_bf16_bits()?
        };
        assert_eq!(raw, [bits[0], bits[1], bits[2], fill_bits]);
    }
    Ok(())
}

#[test]
fn all_empty_rows_empty_batches_zero_width_and_invalid_metadata() -> Result<()> {
    let e = Tensor::zeros(&[0, 2])?;
    e.set_requires_grad(true)?;
    let r = RaggedBatch::new(e.clone(), vec![0, 0, 0])?;
    assert_eq!(r.unbind()?.len(), 2);
    let fill = Tensor::parameter(vec![2.], [])?;
    let y = r.to_padded_with_value(true, &fill, Some(3), PaddingSide::Left)?;
    assert_eq!(y.shape(), [2, 3, 2]);
    let d = y.sum()?.gradients(&[e.clone(), fill], None, false)?;
    assert_eq!(d[0].numel(), 0);
    assert_eq!(d[1].item()?, 12.);
    let empty = RaggedBatch::new(e.clone(), vec![0])?;
    assert!(empty.unbind()?.is_empty());
    let y = empty.to_padded(false, 0., Some(3), PaddingSide::Left)?;
    assert_eq!(y.shape(), [3, 0, 2]);
    assert_eq!(
        RaggedBatch::from_padded(&y, &[], false, PaddingSide::Right)?
            .values()
            .shape(),
        [0, 2]
    );
    let zero_width = RaggedBatch::new(Tensor::zeros(&[3, 0, 2])?, vec![0, 1, 3])?;
    assert_eq!(
        zero_width
            .to_padded(true, 7., None, PaddingSide::Right)?
            .shape(),
        [2, 2, 0, 2]
    );
    assert_eq!(zero_width.to_packed(false)?.data.shape(), [3, 0, 2]);
    for offsets in [vec![], vec![1], vec![0, 2, 1, 0]] {
        assert!(RaggedBatch::new(e.clone(), offsets).is_err());
    }
    assert!(empty.with_values(Tensor::zeros(&[1])?).is_err());
    assert!(empty.get(0).is_err());
    assert!(
        RaggedBatch::from_offsets_tensor(e.clone(), &Tensor::from_i64(vec![0, -1], [2])?).is_err()
    );
    assert!(RaggedBatch::from_offsets_tensor(e.clone(), &Tensor::zeros(&[1])?).is_err());
    assert!(RaggedBatch::from_sequences(&[]).is_err());
    assert!(
        empty
            .to_padded_with_value(true, &Tensor::zeros(&[1])?, None, PaddingSide::Left)
            .is_err()
    );
    assert!(
        pad_sequence_with_value(
            &[e],
            true,
            &Tensor::from_bool(vec![true], [])?,
            PaddingSide::Left
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn explicit_learned_padding_has_zero_gradient_for_equal_or_empty_batches() -> Result<()> {
    let fill = Tensor::parameter(vec![f64::NAN], [])?;
    let seq = [
        Tensor::new(vec![1., 2.], [2])?,
        Tensor::new(vec![3., 4.], [2])?,
    ];
    let ragged = RaggedBatch::from_sequences(&seq)?;
    let packed = ragged.to_packed(true)?;
    let empty = RaggedBatch::new(Tensor::zeros(&[0])?, vec![0])?;
    for out in [
        pad_sequence_with_value(&seq, true, &fill, PaddingSide::Left)?,
        ragged.to_padded_with_value(true, &fill, None, PaddingSide::Right)?,
        pad_packed_sequence_with_value(&packed, true, &fill, None, PaddingSide::Left)?.0,
        empty.to_padded_with_value(true, &fill, Some(4), PaddingSide::Right)?,
    ] {
        assert!(out.data().iter().all(|v| v.is_finite()));
        assert_eq!(
            out.sum()?
                .gradients(std::slice::from_ref(&fill), None, false)?[0]
                .item()?,
            0.
        );
    }
    Ok(())
}
