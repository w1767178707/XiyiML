use std::{collections::BTreeMap, fs, path::PathBuf};
use xiyiml::{
    Result, Tensor,
    nn::{self, ForwardGraph, GraphArchive, Linear, Module},
    random::Rng,
    safetensors::{self, SafeTensors},
};

fn file(key: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "xiyi-exchange-{}-{key}.safetensors",
        std::process::id()
    ))
}

#[test]
fn named_shared_linear_and_outputs_round_trip_with_dynamic_batch() -> Result<()> {
    let path = file("shared");
    let layer = Linear::new(3, 4, true, &mut Rng::new(7))?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let a = g.apply_named(x[0], "shared", &layer)?;
        let b = g.apply(x[1], &layer)?;
        let y = g.mul(a, b)?;
        let y = g.relu(y)?;
        let y = g.reshape(y, &[-1, 2, 2])?;
        let y = g.permute(y, &[0, 2, 1])?;
        let y = g.flatten_range(y, 1, -1)?;
        let m = g.mean_dim(y, 1, true)?;
        let y = g.add(y, m)?;
        let pair = g.concat(y, a, 1)?;
        let z = g.softmax(pair, 1)?;
        Ok(vec![z, x[1], a, z])
    })?;
    graph.save_exchange(&path)?;
    let model = GraphArchive::load(&path)?;
    assert_eq!(model.parameters().len(), 2);
    assert!(model.parameters().iter().all(|p| !p.requires_grad()));
    assert_eq!(model.named_parameters()[0].0, "shared.weight");
    model.graph().save_exchange(&path)?;
    for b in [1, 7] {
        let x = Tensor::new((0..b * 3).map(|i| i as f64 / 5.).collect(), [b, 3])?;
        let y = x.scale(-0.5)?;
        let expected = graph.forward_multi(&[&x, &y])?;
        let actual = model.forward_multi(&[&x, &y])?;
        assert_eq!(expected.len(), actual.len());
        for (a, b) in expected.iter().zip(actual) {
            assert_eq!(a.shape(), b.shape());
            assert_eq!(a.data(), b.data());
        }
        assert!(model.forward(&x).is_err());
    }
    let before = fs::read(&path)?;
    let unsupported = ForwardGraph::build(|g, x| g.exp(x))?;
    assert!(unsupported.save_exchange(&path).is_err());
    assert_eq!(fs::read(&path)?, before);
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn cnn_round_trip_preserves_shared_layers_and_eval_state() -> Result<()> {
    let path = file("cnn");
    let conv = nn::Conv2d::new(
        nn::Conv2dConfig {
            in_channels: 4,
            out_channels: 4,
            groups: 2,
            kernel_size: [1, 3],
            dilation: [1, 2],
            padding: [0, 2],
            bias: false,
            ..Default::default()
        },
        &mut Rng::new(60),
    )?;
    let mut norm = nn::BatchNorm2d::new(4, 0.002, 0.1)?;
    norm.running_mean.assign(&[0.1, -0.2, 0.3, 0.5])?;
    norm.running_var.assign(&[0., 1., 1.2, 0.6])?;
    norm.eval();
    let pool = nn::MaxPool2d::new([2, 2], [2, 2], [0, 0])?;
    let avg = nn::AvgPool2d::new([3, 2], [1, 2], [1, 1])?;
    let flatten = nn::Flatten::default();
    let graph = ForwardGraph::build(|g, x| {
        let y = g.apply_named(x, "shared", &conv)?;
        let y = g.apply_named(y, "eval", &norm)?;
        let y = g.relu(y)?;
        let y = g.apply(y, &pool)?;
        let y = g.apply(y, &conv)?;
        let y = g.apply(y, &norm)?;
        let y = g.apply(y, &avg)?;
        g.apply(y, &flatten)
    })?;
    graph.save_exchange(&path)?;
    let archive = GraphArchive::load(&path)?;
    assert_eq!(archive.parameters().len(), 3);
    assert!(archive.parameters().iter().all(|t| !t.requires_grad()));
    assert_eq!(archive.named_buffers().len(), 3);
    assert!(
        archive
            .named_children()
            .iter()
            .all(|(_, child)| !child.is_training())
    );
    archive.graph().save_exchange(&path)?;
    let reloaded = GraphArchive::load(&path)?;
    for b in [1, 3] {
        let x = Tensor::new(
            (0..b * 256).map(|i| (i % 31) as f64 / 16.).collect(),
            [b, 4, 8, 8],
        )?;
        let expected = graph.forward(&x)?;
        let actual = reloaded.forward(&x)?;
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.data(), expected.data());
    }
    assert!(reloaded.forward(&Tensor::ones(&[4, 8, 8])?).is_err());
    assert!(reloaded.forward(&Tensor::ones(&[1, 3, 8, 8])?).is_err());
    assert!(
        reloaded
            .forward(&Tensor::from_f32_values(vec![1.; 256], vec![1, 4, 8, 8])?)
            .is_err()
    );
    let original = fs::read(&path)?;
    let rejected = |bn: &nn::BatchNorm2d| -> Result<()> {
        assert!(
            ForwardGraph::build(|g, x| g.apply(x, bn))?
                .save_exchange(&path)
                .is_err()
        );
        assert_eq!(fs::read(&path)?, original);
        Ok(())
    };
    norm.running_var.assign(&[1., -1., 1., 1.])?;
    rejected(&norm)?;
    norm.running_var.assign(&[1.; 4])?;
    norm.train();
    rejected(&norm)?;
    norm.eval();
    rejected(&norm.track_running_stats(false))?;
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn invalid_topologies_and_weights_are_rejected_before_execution() -> Result<()> {
    let path = file("invalid");
    let reject = |text: &str, tensors: BTreeMap<String, Tensor>| -> Result<()> {
        let archive = SafeTensors {
            tensors,
            metadata: BTreeMap::from([("xiyiml.graph".into(), text.into())]),
        };
        safetensors::save(&path, &archive)?;
        assert!(GraphArchive::load(&path).is_err(), "accepted {text}");
        Ok(())
    };
    for bad in [
        "xiyi-v2 1\noutputs 0",
        "xiyi-v1 0\noutputs 0",
        "xiyi-v1 999999999999\noutputs 0",
        "xiyi-v1 2\nadd 0 2\noutputs 2",
        "xiyi-v1 1\nrelu 0\noutputs 2",
        "xiyi-v1 1\nrelu 0 1\noutputs 1",
        "xiyi-v1 1\nreshape 0 -1 -1\noutputs 1",
        "xiyi-v1 1\npermute 0 1 1\noutputs 1",
        "xiyi-v1 1\naffine 0 inf 0\noutputs 1",
        "xiyi-v1 1\nlinear 0 missing 2 1 0\noutputs 1",
        "xiyi-v1 1\nmax_pool2d 0 3 3 1 1 1 2\noutputs 1",
        "xiyi-v1 1\navg_pool2d 0 2 2 0 1 0 0 0\noutputs 1",
        "xiyi-v1 1\n__import__ 0\noutputs 1",
    ] {
        reject(bad, BTreeMap::new())?;
    }
    let conv_weight = Tensor::ones(&[4, 1, 3, 3])?;
    for signature in [
        "2 4 0 0 3 3 1 1 1 1 1 1",
        "2 4 0 1 3 3 1 1 1 1 1 1",
        "2 4 0 2 3 3 1 1 1 1 1 0",
        "2 4 0 2 3 3 1 1 1 18446744073709551615 1 1",
        "2 4 0 2 3 3 1 1 1 1 1 1\nrelu 1\nconv2d 2 a 2 4 0 2 3 3 1 1 1 1 1 1",
    ] {
        reject(
            &format!("xiyi-v1 1\nconv2d 0 a {signature}\noutputs 1"),
            BTreeMap::from([("a.weight".into(), conv_weight.clone())]),
        )?;
    }
    let good_weight = Tensor::new(vec![1., 2.], [1, 2])?;
    for bad in [
        "xiyi-v1 1\noutputs 0",
        "xiyi-v1 1\nlinear 0 a 1 2 0\noutputs 1",
        "xiyi-v1 1\nlinear 0 a 2 1 1\noutputs 1",
        "xiyi-v1 1\nlinear 0 a 2 1 0\nlinear 0 a 2 1 1\noutputs 2",
    ] {
        reject(
            bad,
            BTreeMap::from([("a.weight".into(), good_weight.clone())]),
        )?;
    }
    reject(
        "xiyi-v1 1\nlinear 0 a 2 1 0\noutputs 1",
        BTreeMap::from([("a.weight".into(), Tensor::new(vec![f64::NAN, 2.], [1, 2])?)]),
    )?;
    fs::remove_file(path)?;
    Ok(())
}
