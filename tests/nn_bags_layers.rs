use std::collections::HashMap;
use xiyiml::{DType, Result, Tensor, autograd::CheckpointModule, nn::*, no_grad, random::Rng};
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{i}: {a} != {b}");
    }
}
fn leaf(shape: &[usize], offset: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i as f64 * 0.21 + offset).sin() * 0.6)
            .collect(),
        shape.to_vec(),
    )
}
fn fixtures() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/nn_bags_layers_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (n, v) = l.split_once('=').unwrap();
            (
                n,
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|x| x.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn check(name: &str, output: &Tensor, inputs: &[Tensor], higher: bool) -> Result<()> {
    let f = fixtures();
    close(&output.data(), &f[format!("{name}.output").as_str()], 1e-11);
    let loss = output.tanh()?.square()?.sum()?;
    let gradients = loss.gradients(inputs, None, higher)?;
    for (i, g) in gradients.iter().enumerate() {
        close(&g.data(), &f[format!("{name}.grad{i}").as_str()], 2e-10);
    }
    if higher {
        let dot = gradients
            .iter()
            .try_fold(Tensor::scalar(0.), |s, g| s.add(&g.sum()?.scale(0.2)?))?;
        let second = dot.gradients(inputs, None, false)?;
        for (i, h) in second.iter().enumerate() {
            close(&h.data(), &f[format!("{name}.hvp{i}").as_str()], 2e-9);
        }
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
fn bag(mode: EmbeddingBagMode) -> Result<EmbeddingBag> {
    let b = EmbeddingBag::new(6, 3, mode, &mut Rng::new(3))?
        .padding_idx(0)?
        .include_last_offset(true);
    b.weight.assign(&leaf(&[6, 3], 0.3)?.data())?;
    Ok(b)
}
fn ids() -> Result<Tensor> {
    Tensor::from_i64(vec![1, 0, 2, 1, 4, 3, 0, 2], vec![8])
}
fn offsets() -> Result<Tensor> {
    Tensor::from_i64(vec![0, 3, 3, 5, 8], vec![5])
}

#[test]
fn embedding_bag_all_modes_padding_offsets_per_sample_weights_and_hvps_match_torch() -> Result<()> {
    for (name, mode) in [
        ("sum", EmbeddingBagMode::Sum),
        ("mean", EmbeddingBagMode::Mean),
        ("max", EmbeddingBagMode::Max),
    ] {
        let b = bag(mode)?;
        if mode == EmbeddingBagMode::Max {
            let mut data = b.weight.data();
            data[6] = data[3];
            b.weight.assign(&data)?;
        }
        let psw = if mode == EmbeddingBagMode::Sum {
            Some(leaf(&[8], 0.9)?)
        } else {
            None
        };
        let mut inputs = vec![b.weight.clone()];
        if let Some(w) = &psw {
            inputs.push(w.clone());
        }
        let y = b.forward_bags(&ids()?, Some(&offsets()?), psw.as_ref())?;
        check(&format!("bag.{name}"), &y, &inputs, false)?;
        check(&format!("bag.{name}.higher"), &y, &inputs, true)?;
    }
    Ok(())
}
#[test]
fn embedding_bag_frequency_renorm_and_two_dimensional_inputs_match_torch() -> Result<()> {
    let b = bag(EmbeddingBagMode::Mean)?.scale_grad_by_freq(true)?;
    check(
        "bag.frequency",
        &b.forward_bags(&ids()?, Some(&offsets()?), None)?,
        std::slice::from_ref(&b.weight),
        false,
    )?;
    let weighted = bag(EmbeddingBagMode::Sum)?.scale_grad_by_freq(true)?;
    let psw = leaf(&[8], 0.9)?;
    check(
        "bag.weighted_frequency",
        &weighted.forward_bags(&ids()?, Some(&offsets()?), Some(&psw))?,
        &[weighted.weight.clone(), psw],
        false,
    )?;
    let b = bag(EmbeddingBagMode::Sum)?.max_norm(0.4, 2.)?;
    let y = b.forward(&ids()?.reshape(&[2, 4])?)?;
    check("bag.renorm", &y, std::slice::from_ref(&b.weight), false)?;
    close(&b.weight.data(), &fixtures()["bag.renorm.weight"], 1e-11);
    // Renormalization is a stateful no-grad write, not a differentiable norm constraint.
    let old = b.weight.square()?.sum()?;
    b.weight.assign(&leaf(&[6, 3], 0.3)?.data())?;
    assert!(old.backward().is_err());
    Ok(())
}
#[test]
fn bilinear_all_inputs_parameters_and_mixed_higher_gradients_match_torch() -> Result<()> {
    let b = Bilinear::new(3, 4, 2, true, &mut Rng::new(11))?;
    b.weight.assign(&leaf(&[2, 3, 4], 0.7)?.data())?;
    b.bias.as_ref().unwrap().assign(&leaf(&[2], 1.1)?.data())?;
    let x = leaf(&[2, 2, 3], 0.1)?;
    let y = leaf(&[2, 2, 4], 0.4)?;
    check(
        "bilinear",
        &b.forward_pair(&x, &y)?,
        &[x, y, b.weight.clone(), b.bias.clone().unwrap()],
        true,
    )?;
    assert!(b.forward(&Tensor::ones(&[2, 3])?).is_err());
    let same = Bilinear::new(2, 2, 1, false, &mut Rng::new(2))?;
    let x = Tensor::ones(&[3, 2])?;
    assert_eq!(same.forward(&x)?.data(), same.forward_pair(&x, &x)?.data());
    Ok(())
}
#[test]
fn local_response_norm_even_odd_and_activation_modules_match_torch_hvps() -> Result<()> {
    for size in [3, 4] {
        let x = leaf(&[2, 4, 2, 3], 0.2)?;
        let layer = LocalResponseNorm::new(size, 0.4, 0.8, 1.3)?;
        check(&format!("lrn{size}"), &layer.forward(&x)?, &[x], true)?;
    }
    for (name, module) in [
        ("softsign", Box::new(Softsign) as Box<dyn Module>),
        ("tanhshrink", Box::new(Tanhshrink)),
        ("softmin", Box::new(Softmin::new(-1))),
    ] {
        let x = leaf(&[2, 3], 0.2)?;
        check(name, &module.forward(&x)?, &[x], true)?;
    }
    Ok(())
}
#[test]
fn rrelu_eval_matches_torch_and_train_rng_state_recomputes_exactly() -> Result<()> {
    let mut module = RRelu::new(0.1, 0.3, 22)?;
    module.eval();
    let x = Tensor::parameter(vec![-2., -0.2, 0., 0.3, 1.], vec![5])?;
    check(
        "rrelu_eval",
        &module.forward(&x)?,
        std::slice::from_ref(&x),
        true,
    )?;
    let original_rng = module.rng_states();
    let _ = module.forward(&x)?;
    assert_eq!(module.rng_states(), original_rng);
    module.train();
    let state = module.rng_states();
    let expected = module.forward(&x)?;
    module.load_rng_states(&state)?;
    assert_eq!(module.forward(&x)?.data(), expected.data());
    let gradient = expected
        .gradients(std::slice::from_ref(&x), Some(&Tensor::ones(&[5])?), false)?
        .remove(0)
        .data();
    assert!(gradient[..3].iter().all(|&v| (0.1..=0.3).contains(&v)));
    assert_eq!(&gradient[3..], &[1., 1.]);
    let wrapper = CheckpointModule::new(RRelu::new(0.1, 0.3, 99)?);
    let y = wrapper.forward(&x)?;
    let after = wrapper.rng_states();
    y.sum()?.backward()?;
    assert_eq!(wrapper.rng_states(), after);
    let empty = Tensor::zeros(&[0, 3])?;
    let state = wrapper.rng_states();
    wrapper.forward(&empty)?;
    assert_eq!(wrapper.rng_states(), state);
    Ok(())
}
#[test]
fn bags_empty_f32_state_and_validation_contracts_are_safe() -> Result<()> {
    let b = bag(EmbeddingBagMode::Sum)?;
    b.to_dtype(DType::F32)?;
    let empty = Tensor::from_i64(vec![], vec![0])?;
    let off = Tensor::from_i64(vec![0, 0, 0], vec![3])?;
    let y = b.forward_bags(&empty, Some(&off), None)?;
    assert_eq!(y.shape(), [2, 3]);
    assert_eq!(y.dtype(), DType::F32);
    assert_eq!(y.data(), vec![0.; 6]);
    y.sum()?.backward()?;
    assert_eq!(b.weight.grad().unwrap(), vec![0.; 18]);
    b.weight.zero_grad();
    let padding = Tensor::from_i64(vec![0, 0, 0, 0], vec![2, 2])?;
    assert_eq!(b.forward(&padding)?.data(), vec![0.; 6]);
    let snapshot = b
        .state_dict()
        .into_iter()
        .map(|(n, t)| (n, t.copy()))
        .collect();
    let identity = b.weight.id();
    b.weight.assign(&[1.; 18])?;
    b.load_state_dict(&snapshot)?;
    assert_eq!(b.weight.id(), identity);
    assert!(!no_grad(|| b.forward(&padding))?.requires_grad());
    let bad_offsets = Tensor::from_i64(vec![0, 9], vec![2])?;
    assert!(b.forward_bags(&ids()?, Some(&bad_offsets), None).is_err());
    assert!(
        b.forward_bags(&ids()?, Some(&Tensor::from_i64(vec![0, 4], vec![2])?), None)
            .is_err()
    );
    assert!(b.forward_bags(&Tensor::ones(&[2, 3])?, None, None).is_err());
    assert!(
        EmbeddingBag::new(3, 2, EmbeddingBagMode::Max, &mut Rng::new(1))?
            .scale_grad_by_freq(true)
            .is_err()
    );
    let mean = bag(EmbeddingBagMode::Mean)?;
    assert!(
        mean.forward_bags(&ids()?, Some(&offsets()?), Some(&Tensor::ones(&[8])?))
            .is_err()
    );
    assert!(Bilinear::new(0, 2, 3, true, &mut Rng::new(1)).is_err());
    assert!(LocalResponseNorm::new(0, 1., 1., 1.).is_err());
    assert!(RRelu::new(0.3, 0.1, 2).is_err());
    Ok(())
}

#[test]
fn bag_first_ties_nonfinite_selection_frozen_weights_and_invalid_calls_preserve_state() -> Result<()>
{
    let table = Tensor::parameter(vec![f64::NAN, 2.0], vec![2, 1])?;
    let identity = table.id();
    let b = EmbeddingBag::from_pretrained(table, EmbeddingBagMode::Max, false)?;
    assert_eq!(b.weight.id(), identity);
    let ids = Tensor::from_i64(vec![0, 1], vec![1, 2])?;
    let output = b.forward(&ids)?;
    assert!(output.data()[0].is_nan());
    output.backward_with_grad(&[1.0])?;
    assert_eq!(b.weight.grad().unwrap(), [1.0, 0.0]);
    b.weight.zero_grad();
    b.weight.assign(&[2.0, f64::NAN])?;
    assert_eq!(b.forward(&ids)?.data(), [2.0]);
    b.weight.assign(&[0.0, -0.0])?;
    b.forward(&ids)?.backward_with_grad(&[1.0])?;
    assert_eq!(b.weight.grad().unwrap(), [1.0, 0.0]);
    let table = Tensor::parameter(vec![1., 2., 3., 4.], vec![2, 2])?;
    let frozen = EmbeddingBag::from_pretrained(table, EmbeddingBagMode::Sum, true)?;
    let psw = Tensor::parameter(vec![2., 3.], vec![1, 2])?;
    frozen
        .forward_bags(&ids, None, Some(&psw))?
        .sum()?
        .backward()?;
    assert!(frozen.weight.grad().is_none());
    assert_eq!(psw.grad().unwrap(), [3., 7.]);
    let renorm =
        EmbeddingBag::new(3, 2, EmbeddingBagMode::Mean, &mut Rng::new(7))?.max_norm(0.1, 2.)?;
    let before = renorm.weight.data();
    let version = renorm.weight.version();
    assert!(
        renorm
            .forward_bags(
                &Tensor::from_i64(vec![0], vec![1])?,
                Some(&Tensor::from_i64(vec![1], vec![1])?),
                None
            )
            .is_err()
    );
    assert_eq!(renorm.weight.data(), before);
    assert_eq!(renorm.weight.version(), version);
    // Negative padding IDs are resolved against vocabulary size.
    let negative =
        EmbeddingBag::new(3, 2, EmbeddingBagMode::Sum, &mut Rng::new(8))?.padding_idx(-1)?;
    assert_eq!(
        negative
            .forward(&Tensor::from_i64(vec![2, 2], vec![1, 2])?)?
            .data(),
        [0., 0.]
    );
    let empty = Tensor::from_i64(vec![], vec![0, usize::MAX])?;
    assert_eq!(negative.forward(&empty)?.shape(), [0, 2]);
    Ok(())
}
