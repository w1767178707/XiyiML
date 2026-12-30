//! Exchange a two-input model and an image classifier with tools/check_graph_interop.py.
use xiyiml::{
    DType, Error, Result, Tensor,
    nn::{self, ForwardGraph, GraphArchive, Linear, Module},
    no_grad,
    random::Rng,
};

fn cnn(export: bool, path: &std::ffi::OsStr, batch: usize) -> Result<Tensor> {
    let x = Tensor::from_f32_values(
        (0..batch * 128)
            .map(|i| (i % 47) as f32 / 16. - 1.)
            .collect(),
        vec![batch, 2, 8, 8],
    )?;
    if !export {
        return GraphArchive::load(path)?.forward(&x);
    }
    let mut rng = Rng::new(5);
    let conv = nn::Conv2d::new(
        nn::Conv2dConfig {
            in_channels: 2,
            out_channels: 4,
            groups: 2,
            dilation: [2, 1],
            padding: [2, 1],
            ..Default::default()
        },
        &mut rng,
    )?;
    let mut norm = nn::BatchNorm2d::new(4, 0.001, 0.1)?;
    norm.eval();
    norm.running_mean.assign(&[0.5, 0.1, -0.5, 0.3])?;
    norm.running_var.assign(&[0.6, 1., 1.2, 0.7])?;
    let max = nn::MaxPool2d::new([2, 2], [2, 2], [0, 0])?;
    let avg = nn::AvgPool2d::new([3, 3], [2, 2], [1, 1])?.count_include_pad(false);
    let head = Linear::new(16, 3, true, &mut rng)?;
    let flatten = nn::Flatten::default();
    let graph = ForwardGraph::build(|g, x| {
        let x = g.apply_named(x, "conv", &conv)?;
        let x = g.apply_named(x, "norm", &norm)?;
        let x = g.relu(x)?;
        let x = g.apply(x, &max)?;
        let x = g.apply(x, &avg)?;
        let x = g.apply(x, &flatten)?;
        g.apply_named(x, "head", &head)
    })?;
    graph.to_dtype(DType::F32)?;
    graph.save_exchange(path)?;
    graph.forward(&x)
}

fn run_files(
    files: &[std::ffi::OsString],
    forward: impl Fn(&[&Tensor]) -> Result<Vec<Tensor>>,
) -> Result<()> {
    for data in files {
        let inputs = xiyiml::safetensors::load(data)?.tensors;
        let inputs = (0..inputs.len())
            .map(|i| {
                inputs
                    .get(&i.to_string())
                    .ok_or_else(|| Error::InvalidArgument("expected numbered inputs".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let out = no_grad(|| forward(&inputs))?;
        println!(
            "[{:?},{:?}]",
            out.iter().map(Tensor::shape).collect::<Vec<_>>(),
            out.iter().map(Tensor::data).collect::<Vec<_>>()
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if let [action, path, files @ ..] = args.as_slice()
        && !files.is_empty()
    {
        if action == "sequence" {
            let program = nn::SequenceArchive::load(path)?.with_max_steps(65536);
            return run_files(files, |inputs| program.forward_multi(inputs));
        }
        if action == "predict-file" {
            let program = GraphArchive::load(path)?;
            return run_files(files, |inputs| program.forward_multi(inputs));
        }
    }
    if let [action, path] = args.as_slice()
        && action == "validate"
    {
        GraphArchive::load(path)?;
        return Ok(());
    }
    let [action, path, count] = args.as_slice() else {
        return Err(Error::InvalidArgument(
            "expected export|predict|export-cnn|predict-cnn FILE BATCH, sequence|predict-file MODEL INPUTS... or validate FILE".into(),
        ));
    };
    let batch = count
        .to_str()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| (1..=1024).contains(&n))
        .ok_or_else(|| Error::InvalidArgument("batch must be in 1..=1024".into()))?;
    if action == "export-cnn" || action == "predict-cnn" {
        let y = no_grad(|| cnn(action == "export-cnn", path, batch))?;
        println!("[[{:?}],[{:?}]]", y.shape(), y.data());
        return Ok(());
    }
    let x = Tensor::from_f32_values(
        (0..3 * batch).map(|i| i as f32 / 4. - 1.).collect(),
        vec![batch, 3],
    )?;
    let y = Tensor::from_f32_values(
        (0..3 * batch).map(|i| 1. - i as f32 / 8.).collect(),
        vec![batch, 3],
    )?;
    let output = if action == "export" {
        let layer = Linear::new(3, 4, true, &mut Rng::new(74))?;
        layer.to_dtype(DType::F32)?;
        let graph = ForwardGraph::build_multi(2, |g, args| {
            let a = g.apply_named(args[0], "project", &layer)?;
            let b = g.apply(args[1], &layer)?;
            let residual = g.add(a, b)?;
            let active = g.relu(residual)?;
            let t = g.transpose(active, 0, 1)?;
            Ok(vec![g.matmul(active, t)?, g.reshape(active, &[-1, 2, 2])?])
        })?;
        graph.save_exchange(path)?;
        no_grad(|| graph.forward_multi(&[&x, &y]))?
    } else if action == "predict" {
        let archive = GraphArchive::load(path)?;
        no_grad(|| archive.forward_multi(&[&x, &y]))?
    } else {
        return Err(Error::InvalidArgument("unknown action".into()));
    };
    println!(
        "[{:?},{:?}]",
        output.iter().map(Tensor::shape).collect::<Vec<_>>(),
        output.iter().map(Tensor::data).collect::<Vec<_>>()
    );
    Ok(())
}
