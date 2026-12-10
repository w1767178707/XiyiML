use std::collections::BTreeMap;
use xiyiml::{
    DType, Error, Result, Tensor, is_grad_enabled,
    nn::{
        BatchNorm1d, Dropout, Gru, GruCell, Identity, Linear, Module, ModuleExt, RecurrentConfig,
        Sequential,
    },
    no_grad,
    random::Rng,
    train::{for_each_prediction, predict_batched, with_eval},
};

#[test]
fn freeze_a_child_and_resolve_nested_state() -> Result<()> {
    let model = Sequential::new()
        .add(Sequential::new().add(Linear::new(2, 3, false, &mut Rng::new(8))?))
        .add(BatchNorm1d::new(3, 1e-5, 0.1)?);
    assert_eq!(model.iter().len(), 2);
    assert!(model.get(2).is_none());
    let weight = model.get_parameter("0.0.weight")?;
    weight.sum()?.backward()?;
    model.get(0).unwrap().requires_grad_(false)?;
    let stats = model.parameter_summary()?;
    assert_eq!(
        (
            stats.tensors,
            stats.elements,
            stats.trainable_elements,
            stats.bytes
        ),
        (3, 12, 6, 96)
    );
    assert!(model.get_parameter("1.running_mean").is_err());
    assert_eq!(model.get_buffer("1.running_mean")?.data(), vec![0.; 3]);
    assert!(weight.grad().is_some());
    model.zero_grad();
    assert!(weight.grad().is_none());
    model.requires_grad_(true)?;
    assert!(weight.requires_grad());
    Ok(())
}

#[derive(Debug)]
struct Linked {
    left: Tensor,
    right: Tensor,
    independent: Tensor,
}
impl Module for Linked {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        Ok(input.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("left".into(), self.left.clone()),
            ("right".into(), self.right.clone()),
            ("tied".into(), self.left.clone()),
            ("other".into(), self.independent.clone()),
        ]
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        if state["right"].value_f64(0)? > 10.0 {
            return Err(Error::Format("right limit".into()));
        }
        Ok(())
    }
}

#[test]
fn partial_load_validates_projected_aliases_and_preserves_untouched_graphs() -> Result<()> {
    let storage = Tensor::new(vec![1., 2., 3.], [3])?;
    let other = Tensor::parameter(vec![4.], [1])?;
    let model = Linked {
        left: storage.narrow(0, 0, 2)?,
        right: storage.narrow(0, 1, 2)?,
        independent: other.clone(),
    };
    assert_eq!(model.parameter_summary()?.tensors, 3);
    let old_graph = other.square()?.sum()?;
    let apply = |left: &[f64]| {
        BTreeMap::from([
            (
                "tied".into(),
                Tensor::new(left.to_vec(), [left.len()]).unwrap(),
            ),
            ("unused".into(), other.clone()),
        ])
    };
    let result = model.load_state_dict_partial(&apply(&[5., 6.]))?;
    assert_eq!(result.missing_keys, ["left", "other", "right"]);
    assert_eq!(result.unexpected_keys, ["unused"]);
    assert_eq!(storage.data(), [5., 6., 3.]);
    old_graph.backward()?;
    assert_eq!(other.grad().unwrap(), [8.]);
    let version = storage.version();
    let mut conflicting = apply(&[7., 8.]);
    conflicting.insert("left".into(), Tensor::zeros(&[2])?);
    for bad in [conflicting, apply(&[7., 11.]), apply(&[9.])] {
        assert!(model.load_state_dict_partial(&bad).is_err());
        assert_eq!(storage.version(), version);
        assert_eq!(storage.data(), [5., 6., 3.]);
    }
    let only_extra =
        model.load_state_dict_partial(&BTreeMap::from([("z".into(), other.clone())]))?;
    assert_eq!(only_extra.missing_keys.len(), 4);
    assert_eq!(storage.version(), version);
    Ok(())
}

#[test]
fn streaming_prediction_preserves_dtypes_order_and_independent_modes() -> Result<()> {
    let mut model = Sequential::new()
        .add(Dropout::new(0.3, 8)?)
        .add(Dropout::new(0.6, 3)?);
    let mut modes = model.named_mode_states();
    modes.iter_mut().find(|(n, _)| n == "1").unwrap().1 = false;
    model.load_mode_states(&modes)?;
    let x = Tensor::parameter((0..15).map(f64::from).collect(), [3, 5])?.transpose(0, 1)?;
    let mut ranges = Vec::new();
    for_each_prediction(&mut model, &x, 2, |range, out| {
        assert!(!out.requires_grad() && !is_grad_enabled());
        ranges.push(range);
        Ok(())
    })?;
    assert_eq!(ranges, [0..2, 2..4, 4..5]);
    assert_eq!(predict_batched(&mut model, &x, 2)?.data(), x.data());
    assert!(!predict_batched(&mut model, &x, 20)?.requires_grad());
    assert_eq!(model.named_mode_states(), modes);
    let mut identity = Identity;
    let large = Tensor::from_i64(vec![i64::MAX, i64::MIN, 3], [3, 1])?;
    assert_eq!(
        predict_batched(&mut identity, &large, 2)?.data_i64()?,
        large.data_i64()?
    );
    assert_eq!(
        predict_batched(&mut identity, &Tensor::zeros(&[0, 3])?, 3)?.shape(),
        [0, 3]
    );
    assert!(predict_batched(&mut identity, &large, 0).is_err());
    assert!(predict_batched(&mut identity, &large.sum()?, 1).is_err());
    Ok(())
}

#[test]
fn prediction_restores_modes_on_error_and_unwind() -> Result<()> {
    let mut model = Sequential::new().add(Dropout::new(0.2, 5)?);
    let modes = model.named_mode_states();
    let input = Tensor::zeros(&[3, 2])?;
    assert!(
        for_each_prediction(&mut model, &input, 1, |range, _| {
            if range.start == 1 {
                Err(Error::InvalidArgument("stop".into()))
            } else {
                Ok(())
            }
        })
        .is_err()
    );
    assert_eq!(model.named_mode_states(), modes);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _: Result<()> = with_eval(&mut model, |m| {
            assert!(!m.is_training() && !is_grad_enabled());
            panic!("test callback unwind")
        });
    }));
    assert!(result.is_err() && is_grad_enabled());
    assert_eq!(model.named_mode_states(), modes);
    Ok(())
}

#[test]
fn batched_prediction_rejects_aggregated_and_inconsistent_outputs() -> Result<()> {
    #[derive(Debug)]
    struct Misaligned(bool);
    impl Module for Misaligned {
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            if self.0 {
                x.sum()
            } else if x.shape()[0] == 1 {
                x.to_dtype(DType::F32)
            } else {
                Ok(x.clone())
            }
        }
        fn parameters(&self) -> Vec<Tensor> {
            vec![]
        }
    }
    let x = Tensor::zeros(&[3, 2])?;
    for aggregate in [true, false] {
        assert!(predict_batched(&mut Misaligned(aggregate), &x, 2).is_err());
    }
    Ok(())
}

#[test]
fn batched_prediction_copies_contiguous_offset_bits_exactly() -> Result<()> {
    let bits = vec![0, 0x7f80_1234, 0x8000_0000, 0xff80_03ab, 0, 0];
    let values = Tensor::from_f32_bits(bits.clone(), [6, 1])?.narrow(0, 1, 4)?;
    assert_eq!(
        predict_batched(&mut Identity, &values, 3)?.data_f32_bits()?,
        bits[1..5]
    );
    Ok(())
}

#[test]
fn partial_load_snapshots_sources_before_swapping_live_parameters() -> Result<()> {
    let model = Sequential::new()
        .add(Linear::new(2, 2, false, &mut Rng::new(1))?)
        .add(Linear::new(2, 2, false, &mut Rng::new(2))?);
    let (a, b) = (
        model.get_parameter("0.weight")?,
        model.get_parameter("1.weight")?,
    );
    let (before_a, before_b) = (a.data(), b.data());
    let state = BTreeMap::from([
        ("0.weight".into(), b.detach()),
        ("1.weight".into(), a.detach()),
    ]);
    assert!(
        model
            .load_state_dict_partial(&state)?
            .missing_keys
            .is_empty()
    );
    assert_eq!((a.data(), b.data()), (before_b, before_a));
    Ok(())
}

#[test]
fn narrow_vjp_on_strided_inputs_matches_both_backward_paths() -> Result<()> {
    let x = Tensor::parameter((1..=12).map(f64::from).collect(), [3, 4])?;
    let view = x.transpose(0, 1)?.narrow(1, 1, 2)?;
    assert_eq!(view.storage_id(), x.storage_id());
    let seed = Tensor::parameter((1..=8).map(f64::from).collect(), [4, 2])?;
    view.backward_with_grad(&seed.data())?;
    let expected = vec![0., 0., 0., 0., 1., 3., 5., 7., 2., 4., 6., 8.];
    assert_eq!(x.grad().unwrap(), expected);
    let dx = view
        .gradients(std::slice::from_ref(&x), Some(&seed), true)?
        .remove(0);
    assert_eq!(dx.data(), expected);
    dx.sum()?.backward()?;
    assert_eq!(seed.grad().unwrap(), vec![1.; 8]);
    let empty = x.narrow(0, 2, 0)?;
    let zero = empty.gradients(
        std::slice::from_ref(&x),
        Some(&Tensor::zeros(&[0, 4])?),
        true,
    )?;
    assert_eq!(zero[0].data(), vec![0.; 12]);
    let huge = Tensor::zeros(&[0, usize::MAX, 3])?;
    assert_eq!(huge.narrow(1, usize::MAX, 0)?.numel(), 0);
    Ok(())
}

#[test]
fn bidirectional_gru_bulk_projection_matches_stepwise_projection_both_layouts() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for batch_first in [true, false] {
            let mut config = RecurrentConfig::new(3, 5);
            config.bidirectional = true;
            config.batch_first = batch_first;
            config.num_layers = 2;
            let mut model = Gru::new(config, &mut Rng::new(49))?;
            model.to_dtype(dtype)?;
            model.eval();
            let mut x = Tensor::new_with_dtype(
                (0..24).map(|i| f64::from(i) * 0.17 - 1.0).collect(),
                [2, 4, 3],
                dtype,
            )?;
            if !batch_first {
                x = x.transpose(0, 1)?;
            }
            let reference = model.forward(&x)?.data();
            assert_eq!(no_grad(|| model.forward(&x))?.data(), reference);
        }
    }
    Ok(())
}

#[test]
fn replaced_gru_projections_keep_extra_channels_outside_the_three_gates() -> Result<()> {
    let mut rng = Rng::new(62);
    let normal = GruCell::with_bias(2, 1, false, &mut rng)?;
    let mut wider = GruCell::with_bias(2, 1, false, &mut rng)?;
    wider.input = Linear::new(2, 4, false, &mut rng)?;
    wider.hidden = Linear::new(1, 5, false, &mut rng)?;
    let mut input_weight = normal.input.weight.data();
    input_weight.extend([30., 40.]);
    wider.input.weight.assign(&input_weight)?;
    let mut hidden_weight = normal.hidden.weight.data();
    hidden_weight.extend([-20., 50.]);
    wider.hidden.weight.assign(&hidden_weight)?;
    let x = Tensor::parameter(vec![1., -0.5, 0.25, 2.], [2, 2])?;
    let p = Tensor::parameter(vec![0.7, -0.3], [2, 1])?;
    let out = wider.step(&x, &p)?;
    let expected = normal.step(&x, &p)?;
    assert_eq!(out.data(), expected.data());
    assert_eq!(no_grad(|| wider.step(&x, &p))?.data(), expected.data());
    out.sum()?.backward()?;
    assert_eq!(&wider.input.weight.grad().unwrap()[6..], &[0., 0.]);
    assert_eq!(&wider.hidden.weight.grad().unwrap()[3..], &[0., 0.]);
    Ok(())
}
