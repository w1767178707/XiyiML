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
    let unsupported = ForwardGraph::build(|g, x| g.exp2(x))?;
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
        "xiyi-v1 1\nwhere 0 0 1\noutputs 1",
        "xiyi-v1 1\nexpect_dim 0 0 0\noutputs 1",
        "xiyi-v1 1\nselect 0 -33 1\noutputs 1",
        "xiyi-v1 1\nnarrow 0 0 0 0\noutputs 1",
        "xiyi-v1 1\nnarrow 0 0 9223372036854775807 1\noutputs 1",
        "xiyi-v1 1\ntile 0 256 257\noutputs 1",
        "xiyi-v1 1\nexpand 0 0 1\noutputs 1",
        "xiyi-v1 1\nunsqueeze 0 32\noutputs 1",
        "xiyi-v1 1\nlogsumexp 0 0 2\noutputs 1",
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

#[test]
fn conditional_and_sequence_ops_roundtrip_with_dynamic_values() -> Result<()> {
    let path = file("conditional");
    let graph = ForwardGraph::build(|g, x| {
        let predicate = g.sum_dim(x, 0, false)?;
        let positive = g.exp(x)?;
        let negative = g.abs(x)?;
        let chosen = g.where_positive(predicate, positive, negative)?;
        let row = g.select(chosen, 0, -1)?;
        let row = g.unsqueeze(row, 0)?;
        let row = g.squeeze(row, Some(0))?;
        g.log_softmax(row, 0)
    })?;
    graph.save_exchange(&path)?;
    let model = GraphArchive::load(&path)?;
    for sign in [-1., 1.] {
        let x = Tensor::new(vec![sign, -sign, 2. * sign, -3. * sign], [2, 2])?;
        assert_eq!(model.forward(&x)?.data(), graph.forward(&x)?.data());
    }
    fs::remove_file(path)?;
    Ok(())
}

fn runtime_file(name: &str, text: &str) -> Result<PathBuf> {
    let path = file(name);
    safetensors::save(
        &path,
        &SafeTensors {
            metadata: BTreeMap::from([("xiyiml.graph".into(), text.into())]),
            ..Default::default()
        },
    )?;
    Ok(path)
}

#[test]
fn runtime_loop_checks_controls_and_keeps_cross_step_gradients() -> Result<()> {
    let text = "xiyi-seq-v1 f64 1 * * positive
input $0
count
bool
history 0 0 $0
---
xiyi-v1 1
outputs 0
---
xiyi-v1 1
affine 0 2 0
sum 1 0 0
affine 2 -1 10
outputs 1 1 3
---
xiyi-v1 2
outputs 0 1";
    let path = runtime_file("loop", text)?;
    let program = nn::SequenceArchive::load(&path)?;
    assert!(GraphArchive::load(&path).is_err());
    let x = Tensor::new(vec![1., 2.], [2])?;
    x.set_requires_grad(true)?;
    let steps = Tensor::from_i64(vec![1000000], vec![])?;
    let yes = Tensor::from_bool(vec![true], vec![])?;
    let no = Tensor::from_bool(vec![false], vec![])?;
    let out = program.forward_multi(&[&x, &steps, &yes])?;
    assert_eq!(out[0].data(), [4., 8.]);
    assert_eq!(out[1].data(), [2., 4., 4., 8.]);
    out[1].sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [6., 6.]);
    assert_eq!(
        program.forward_multi(&[&x, &steps, &no])?[1].shape(),
        [0, 0]
    );
    assert!(program.forward_multi(&[&x, &yes, &no]).is_err());
    assert!(
        program
            .forward_multi(&[&x, &Tensor::from_i64(vec![-1], vec![])?, &yes])
            .is_err()
    );
    assert!(
        program
            .with_max_steps(1)
            .forward_multi(&[&x, &steps, &yes])
            .is_err()
    );
    for bad in [
        text.replace("bool", "count"),
        text.replace("positive", "always"),
        text.replace("history 0", "history 1"),
        text.replace("outputs 1 1 3", "outputs 1 1 4"),
    ] {
        runtime_file("loop", &bad)?;
        assert!(nn::SequenceArchive::load(&path).is_err());
    }
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn runtime_scan_reuses_one_body_for_different_lengths_and_directions() -> Result<()> {
    let path = runtime_file(
        "scan",
        "xiyi-seq-v1 f32 1 scan 1 always
input 1
input 1 $0
stream 1 1
history 0 0 1
---
xiyi-v1 2
outputs 0 1
---
xiyi-v1 2
add 0 1
outputs 2 2
---
xiyi-v1 2
outputs 0 1",
    )?;
    let model = nn::SequenceArchive::load(&path)?;
    for n in [1, 3, 300] {
        let state = Tensor::from_f32_values(vec![0.], vec![1])?;
        let stream = Tensor::from_f32_values((1..=n).map(|v| v as f32).collect(), vec![1, n])?;
        let out = model.forward_multi(&[&state, &stream])?;
        assert_eq!(out[1].shape(), [n, 1]);
        assert_eq!(out[1].data()[0], n as f64);
        assert_eq!(out[0].item()?, (n * (n + 1) / 2) as f64);
    }
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn nested_sequence_carries_gradients_and_checks_global_budget() -> Result<()> {
    let text = "xiyi-seq-v2 f64 1 @1 1 always
input 2
count
count
---
xiyi-v1 1
outputs 0
---
xiyi-seq-v2 f64 1 @2 1 always
---
xiyi-v1 1
outputs 0
---
xiyi-v1 1
affine 0 2 0
outputs 1
---
xiyi-v1 1
outputs 0
---
xiyi-v1 1
outputs 0";
    let path = runtime_file("nested", text)?;
    let x = Tensor::new(vec![1., -1.], [2])?;
    x.set_requires_grad(true)?;
    let outer = Tensor::from_i64(vec![2], vec![])?;
    let inner = Tensor::from_i64(vec![3], vec![])?;
    let args = [&x, &outer, &inner];
    let net = nn::SequenceArchive::load(&path)?
        .with_max_steps(3)
        .with_step_budget(8);
    assert_eq!(net.all_stages().len(), 5);
    let y = net.forward_multi(&args)?;
    assert_eq!(y[0].data(), [64., -64.]);
    y[0].sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [64., 64.]);
    assert_eq!(net.forward_multi(&args)?[0].data(), y[0].data());
    assert!(net.with_step_budget(7).forward_multi(&args).is_err());
    assert!(
        nn::SequenceArchive::load(&path)?
            .with_max_steps(2)
            .forward_multi(&args)
            .is_err()
    );
    let changed = text.replace("@2", "index").replace("count\ncount", "count");
    runtime_file("nested", &changed)?;
    assert_eq!(
        nn::SequenceArchive::load(&path)?.forward_multi(&[&x, &inner])?[0].data(),
        [8., -8.]
    );
    for bad in [
        text.replace("@1", "index"),
        text.replace("@2", "@3"),
        text.replace("@2", "@0"),
        text.replace("@2", "@1"),
        text.replace("f64 1 @2", "f32 1 @2"),
        text.replace("affine 0 2 0", "affine 1 2 0"),
    ] {
        runtime_file("nested", &bad)?;
        assert!(nn::SequenceArchive::load(&path).is_err());
    }
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn slicing_and_replication_roundtrip_with_gradients() -> Result<()> {
    let path = file("layouts");
    let graph = ForwardGraph::build(|g, x| {
        let v = g.narrow(x, 1, 1, 1)?;
        let v = g.expand(v, &[2, 3])?;
        g.tile(v, &[1, 2])
    })?;
    graph.save_exchange(&path)?;
    let network = GraphArchive::load(&path)?;
    let x = Tensor::new(vec![1., 2., 3., 4.], [2, 2])?;
    x.set_requires_grad(true)?;
    let y = network.forward(&x)?;
    assert_eq!(y.data(), graph.forward(&x)?.data());
    assert_eq!(y.shape(), [2, 6]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0., 6., 0., 6.]);
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn normalization_preserves_affine_parameters_and_trailing_axes() -> Result<()> {
    let path = file("normalization");
    let layer = nn::LayerNorm::with_shape(&[2, 3], 0.01)?;
    layer.bias.assign(&[0.5, 1., 2., 3., 4., 5.])?;
    let rms = nn::RmsNorm::with_shape(&[2, 3], 0.005)?;
    rms.weight.assign(&[0.2, 0., -1., 0.5, 2., 1.])?;
    let graph = ForwardGraph::build_multi(1, |g, x| {
        let y = g.apply_named(x[0], "layer", &layer)?;
        let z = g.apply_named(y, "rms", &rms)?;
        Ok(vec![y, z])
    })?;
    graph.save_exchange(&path)?;
    let net = GraphArchive::load(&path)?;
    assert_eq!(net.parameters().len(), 3);
    assert!(net.parameters().iter().all(|t| !t.requires_grad()));
    let x = Tensor::new((0..12).map(|v| v as f64).collect(), [2, 2, 3])?;
    let actual = net.forward_multi(&[&x])?;
    let expected = graph.forward_multi(&[&x])?;
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.data(), b.data());
    }
    let mut model = safetensors::load(&path)?;
    model
        .tensors
        .insert("layer.bias".into(), Tensor::zeros(&[6])?);
    safetensors::save(&path, &model)?;
    assert!(GraphArchive::load(&path).is_err());
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn resize_operator_and_upsample_layer_roundtrip() -> Result<()> {
    use nn::InterpolationMode::{Bilinear, NearestExact};
    let path = file("resize");
    let up = nn::Upsample {
        output_size: vec![5, 7],
        mode: NearestExact,
        align_corners: false,
    };
    let graph = ForwardGraph::build_multi(1, |g, input| {
        let x = g.apply(input[0], &up)?;
        let y = g.interpolate(x, &[3, 4], Bilinear, true)?;
        Ok(vec![x, y])
    })?;
    graph.save_exchange(&path)?;
    let archive = GraphArchive::load(&path)?;
    for batch in [1, 2] {
        let x = Tensor::new((0..batch * 6).map(|v| v as f64).collect(), [batch, 1, 2, 3])?;
        let expected = graph.forward_multi(&[&x])?;
        let actual = archive.forward_multi(&[&x])?;
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.shape(), b.shape());
            assert_eq!(a.data(), b.data());
        }
    }
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn trailing_padding_and_triangles_roundtrip() -> Result<()> {
    let path = file("pad-triangle");
    let graph = ForwardGraph::build_multi(1, |g, x| {
        let mut values = Vec::new();
        for mode in [
            nn::PaddingMode::Constant(-0.125),
            nn::PaddingMode::Reflect,
            nn::PaddingMode::Replicate,
            nn::PaddingMode::Circular,
        ] {
            let y = g.pad(x[0], &[1, 2, 1, 0], mode)?;
            values.push(g.tril(y, -1)?);
            values.push(g.triu(y, 2)?);
        }
        Ok(values)
    })?;
    graph.save_exchange(&path)?;
    let loaded = GraphArchive::load(&path)?;
    let x = Tensor::new((0..24).map(f64::from).collect(), [1, 2, 3, 4])?;
    let reference = graph.forward_multi(&[&x])?;
    let actual = loaded.forward_multi(&[&x])?;
    assert_eq!(actual.len(), reference.len());
    for (a, b) in reference.iter().zip(&actual) {
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.data(), b.data());
    }
    fs::remove_file(path)?;
    Ok(())
}
