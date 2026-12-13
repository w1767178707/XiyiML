use super::*;
use std::{collections::BTreeMap, ops::Deref};
use xiyiml::nn::functional as f;

fn paired(layer: &dyn Module, x: &Tensor) -> Result<Tensor> {
    assert!(layer.parameters().is_empty());
    let direct = layer.forward(x)?;
    let functional = func::functional_call(layer, &BTreeMap::new(), x, true)?;
    assert_eq!(functional.shape(), direct.shape());
    assert_eq!(functional.data(), direct.data());
    Ok(direct)
}

#[test]
fn activations() -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    for line in include_str!("../fixtures/unmapped_nn_activations.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let mut field = line.split('|');
        let name = field.next().unwrap();
        assert!(seen.insert(name), "duplicate activation reference {name}");
        let parse = |s: &str| {
            s.split(',')
                .map(|v| v.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        let expected = parse(field.next().unwrap());
        let gradient = parse(field.next().unwrap());
        assert!(field.next().is_none());
        let x = Tensor::parameter(vec![-4., -1., 0.5, 7.], [4])?;
        let (functional, layer): (Tensor, Option<&dyn Module>) = match name {
            "relu" => (f::relu(&x)?, Some(&Relu)),
            "relu6" => (f::relu6(&x)?, None),
            "silu" => (f::silu(&x)?, Some(&Silu)),
            "sigmoid" => (f::sigmoid(&x)?, Some(&Sigmoid)),
            "tanh" => (f::tanh(&x)?, Some(&Tanh)),
            "gelu" => (f::gelu(&x)?, Some(&Gelu)),
            "gelu_tanh" => (x.gelu_tanh()?, Some(&GeluTanh)),
            "hardsigmoid" => (f::hardsigmoid(&x)?, None),
            "hardswish" => (f::hardswish(&x)?, None),
            "logsigmoid" => (f::logsigmoid(&x)?, None),
            "selu" => (f::selu(&x)?, None),
            "mish" => (f::mish(&x)?, None),
            _ => panic!("unknown reference {name}"),
        };
        let tolerance = match name {
            "gelu" => 2e-7,
            "hardsigmoid" => 5e-9,
            _ => 1e-11,
        };
        close(&functional.data(), &expected, tolerance);
        functional.sum()?.backward()?;
        close(&x.grad().unwrap(), &gradient, tolerance);
        if let Some(layer) = layer {
            x.zero_grad();
            paired(layer, &x)?.sum()?.backward()?;
            close(&x.grad().unwrap(), &gradient, tolerance);
        }
    }
    assert_eq!(seen.len(), 12, "missing activation reference");
    Ok(())
}

#[test]
fn padding() -> Result<()> {
    let x = Tensor::parameter(vec![1., 2., 3.], [1, 3])?;
    let layers = [
        (
            &CircularPad::new([1, 1]) as &dyn Module,
            [3., 1., 2., 3., 1.],
            [2., 1., 2.],
        ),
        (
            &ReflectionPad::new([1, 1]),
            [2., 1., 2., 3., 2.],
            [1., 3., 1.],
        ),
        (
            &ReplicationPad::new([1, 1]),
            [1., 1., 2., 3., 3.],
            [2., 1., 2.],
        ),
        (
            &ConstantPad::new([1, 1], 8.),
            [8., 1., 2., 3., 8.],
            [1., 1., 1.],
        ),
        (&ZeroPad::new([1, 1]), [0., 1., 2., 3., 0.], [1., 1., 1.]),
    ];
    for (layer, expected, gradient) in layers {
        x.zero_grad();
        let y = paired(layer, &x)?;
        assert_eq!(y.data(), expected);
        y.sum()?.backward()?;
        assert_eq!(x.grad().unwrap(), gradient);
    }
    Ok(())
}

#[test]
fn upsampling() -> Result<()> {
    let x = Tensor::parameter(vec![1., 3.], [1, 1, 1, 2])?;
    let nearest = paired(&UpsamplingNearest2d::new([1, 3]), &x)?;
    assert_eq!(nearest.data(), [1., 1., 3.]);
    nearest.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [2., 1.]);
    x.zero_grad();
    let linear = paired(&UpsamplingBilinear2d::new([1, 3]), &x)?;
    assert_eq!(linear.data(), [1., 2., 3.]);
    linear.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [1.5, 1.5]);
    Ok(())
}

fn norm_contract(layer: &mut dyn Module, rank: usize) -> Result<()> {
    let x = Tensor::from_slice(&[1., 3.], &spatial_shape(rank, 2))?;
    assert_eq!(layer.parameters().len(), 2);
    assert_eq!(
        layer
            .named_parameters()
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>(),
        ["weight", "bias"]
    );
    assert_eq!(layer.named_buffers().len(), 3);
    layer.train();
    assert!(layer.is_training());
    let y = layer.forward(&x)?;
    let inv = 1. / 1.00001_f64.sqrt();
    close(&y.data(), &[-inv, inv], 1e-11);
    y.sum()?.backward()?;
    assert_eq!(layer.parameters()[1].grad().unwrap(), [2.]);
    layer.eval();
    assert!(!layer.is_training());
    let baseline = layer.forward(&x)?;
    let mut replacement = BTreeMap::new();
    replacement.insert("bias".to_string(), Tensor::from_slice(&[7.], &[1])?);
    let alternate = func::functional_call(layer, &replacement, &x, false)?;
    close(
        &alternate.data(),
        &baseline.data().iter().map(|&v| v + 7.).collect::<Vec<_>>(),
        1e-12,
    );
    assert_eq!(layer.state_dict()["bias"].item()?, 0.);
    Ok(())
}

macro_rules! batch_norm {
    ($test:ident,$layer:ident,$dim:literal) => {
        #[test]
        fn $test() -> Result<()> {
            let disabled = $layer::new(1, 1e-5, 0.1)?
                .affine(false)
                .track_running_stats(false);
            assert!(disabled.parameters().is_empty() && disabled.named_buffers().is_empty());
            assert!($layer::new(1, 1e-5, 0.1)?.momentum(Some(-0.1)).is_err());
            let mut layer = $layer::with_momentum(1, 1e-5, None)?.momentum(Some(0.5))?;
            norm_contract(&mut layer, $dim)?;
            assert_eq!(layer.deref().running_mean.item()?, 1.);
            assert_eq!(layer.num_batches_tracked.data_i64()?, [1]);
            Ok(())
        }
    };
}
batch_norm!(batch2d, BatchNorm2d, 2);
batch_norm!(batch3d, BatchNorm3d, 3);

macro_rules! instance_norm {
    ($test:ident,$layer:ident,$dim:literal) => {
        #[test]
        fn $test() -> Result<()> {
            let bare = $layer::new(1, 1e-5)?;
            assert!(bare.parameters().is_empty() && bare.named_buffers().is_empty());
            assert!(bare.momentum(-0.1).is_err());
            let mut layer = $layer::new(1, 1e-5)?
                .affine(true)
                .track_running_stats(true)
                .momentum(0.5)?;
            norm_contract(&mut layer, $dim)?;
            assert_eq!(layer.deref().running_mean.item()?, 1.);
            assert_eq!(layer.num_batches_tracked.data_i64()?, [0]);
            Ok(())
        }
    };
}
instance_norm!(instance1d, InstanceNorm1d, 1);
instance_norm!(instance2d, InstanceNorm2d, 2);
instance_norm!(instance3d, InstanceNorm3d, 3);

macro_rules! recurrent {
    ($test:ident,$layer:ident,$keep:literal) => {
        #[test]
        fn $test() -> Result<()> {
            let mut model = $layer::new(RecurrentConfig::new(1, 1), &mut Rng::new(21))?;
            assert_eq!(RnnBase::config(&model).hidden_size, 1);
            let weights = model.named_parameters();
            assert_eq!(weights.len(), model.parameters().len());
            for (name, p) in weights {
                let mut values = vec![0.; p.numel()];
                if name.ends_with("input.weight") {
                    *values.last_mut().unwrap() = 1.;
                }
                p.assign(&values)?;
            }
            model.eval();
            assert!(!model.is_training());
            let states = model.rng_states();
            model.load_rng_states(&states)?;
            assert_eq!(model.rng_states(), states);
            model.train();
            assert!(model.is_training());
            let x = Tensor::parameter(vec![1., 2., 3., 4.], [2, 2, 1])?;
            let step = |v: f64, h: f64| (1.0 - $keep) * v.tanh() + $keep * h;
            let a = step(1., 0.);
            let b = step(2., a);
            let c = step(3., 0.);
            let d = step(4., c);
            let expected = [a, b, c, d];
            close(&model.forward(&x)?.data(), &expected, 1e-12);
            let (y, h) = model.forward_with_state(&x, None)?;
            close(&y.data(), &expected, 1e-12);
            close(&h.data(), &[b, d], 1e-12);
            let (y, h) = RnnBase::sequence(&model, &x, None)?;
            close(&y.data(), &expected, 1e-12);
            close(&h.data(), &[b, d], 1e-12);
            let (y, h) = model.forward_with_lengths(&x, &[2, 1], None)?;
            close(&y.data(), &[a, b, c, 0.], 1e-12);
            close(&h.data(), &[b, c], 1e-12);
            y.sum()?.backward()?;
            assert_eq!(x.grad().unwrap()[3], 0.);
            assert!(x.grad().unwrap()[0] > 0.);
            let packed = pack_padded_sequence(&x, &[2, 1], true, false)?;
            for (output, hidden) in [
                model.forward_packed(&packed, None)?,
                RnnBase::packed_sequence(&model, &packed, None)?,
            ] {
                assert_eq!(output.batch_sizes, [2, 1]);
                close(&output.data.data(), &[a, c, b], 1e-12);
                close(&hidden.data(), &[b, c], 1e-12);
            }
            Ok(())
        }
    };
}
recurrent!(rnn, Rnn, 0.0);
recurrent!(gru, Gru, 0.5);

#[test]
fn trait_dispatch() -> Result<()> {
    let x = Tensor::parameter(vec![3., 4.], [2])?;
    let layer: &dyn xiyiml::prelude::Module = &Relu;
    assert!(Module::parameters(layer).is_empty());
    assert_eq!(
        xiyiml::prelude::Module::forward(layer, &x)?.data(),
        [3., 4.]
    );
    let loss: &dyn xiyiml::prelude::Criterion = &MseLoss::default();
    assert_eq!(
        Criterion::forward(loss, &x, &Tensor::zeros(&[2])?)?.item()?,
        12.5
    );
    let norm = parametrize::WeightNorm::new(&x, None)?;
    let mut external = BTreeMap::new();
    external.insert("magnitude".to_string(), norm.magnitude.scale(2.)?);
    let p: &dyn parametrize::Parametrization = &norm;
    close(&p.candidate_value(&x, &external)?.data(), &[6., 8.], 1e-12);
    assert!(p.candidate_value(&x, &BTreeMap::new()).is_err());
    assert_eq!(norm.magnitude.item()?, 5.);
    Ok(())
}
