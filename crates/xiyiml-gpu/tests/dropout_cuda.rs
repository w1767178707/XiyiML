//! Native PyTorch CUDA dropout with matched small masks. To regenerate, run
//! python tests/fixtures/dropout_cuda.py from the GPU crate directory.
use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ForwardGraph, Module},
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuTensor, GraphDirection, GraphGradients};

fn signal(shape: &[usize], index: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| (((7 * i + 13 * index) % 31) as f32 - 15.) / 32.)
            .collect(),
        shape.to_vec(),
    )
}

fn compare<'a>(
    name: &str,
    tensors: impl Iterator<Item = &'a GpuTensor>,
    reference: &str,
) -> Result<()> {
    let mut expected = reference.split(',').map(|s| s.parse::<f64>().unwrap());
    for (i, tensor) in tensors.enumerate() {
        for (j, actual) in tensor.to_cpu()?.data().into_iter().enumerate() {
            let target = expected.next().unwrap();
            assert!(
                (actual - target).abs() < 3e-5 * (1. + target.abs()),
                "{name} tensor {i}, element {j}: {actual} vs {target}"
            );
        }
    }
    assert!(expected.next().is_none());
    Ok(())
}

fn gradients(g: &GraphGradients) -> impl Iterator<Item = &GpuTensor> {
    g.inputs
        .iter()
        .chain(&g.parameters)
        .map(|t| t.as_ref().unwrap())
}

fn check(gpu: &Gpu, model: &ForwardGraph<'_>, name: &str, shapes: &[&[usize]]) -> Result<()> {
    let row = include_str!("fixtures/dropout_cuda.tsv")
        .lines()
        .find(|s| s.split('\t').next() == Some(name))
        .unwrap();
    let fields: Vec<_> = row.split('\t').collect();
    let mut rng = model.rng_states();
    let seeds = fields[1].split(',').collect::<Vec<_>>();
    assert_eq!(rng.len(), seeds.len());
    for ((_, state), seed) in rng.iter_mut().zip(seeds) {
        state.state = seed.parse().unwrap();
    }
    model.load_rng_states(&rng)?;
    model.to_dtype(DType::F32)?;
    let inputs = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| signal(s, i))
        .collect::<Result<Vec<_>>>()?;
    let params = model.parameters();
    for (i, p) in params.iter().enumerate() {
        p.assign_tensor(&signal(&p.shape(), inputs.len() + i)?)?;
    }
    let net = gpu.accelerate_graph(model)?;
    assert_eq!(
        net.parameter_ids(),
        params.iter().map(Tensor::id).collect::<Vec<_>>()
    );
    let xs = inputs
        .iter()
        .map(|x| gpu.upload(x))
        .collect::<Result<Vec<_>>>()?;
    let args = xs.iter().collect::<Vec<_>>();
    let target = gpu.upload(&signal(shapes[0], 78)?)?;
    let start = gpu.transfer_stats();
    let result = net.vjp(&args, &[&target])?;
    assert_eq!(gpu.transfer_stats().since(start).downloaded_bytes, 0);
    compare(name, result.outputs.iter(), fields[2])?;
    compare(name, gradients(&result), fields[3])?;
    // A separate binding starts at the same stream position for the HVP.
    let hv = gpu.accelerate_graph(model)?;
    let directions = inputs
        .iter()
        .chain(&params)
        .enumerate()
        .map(|(i, t)| gpu.upload(&signal(&t.shape(), i + 21)?))
        .collect::<Result<Vec<_>>>()?;
    let vectors = directions.iter().map(Some).collect::<Vec<_>>();
    let (inputs, parameters) = vectors.split_at(xs.len());
    let direction = GraphDirection { inputs, parameters };
    let start = gpu.transfer_stats();
    let result = hv.mse_hessian_vector_product(&args, &direction, &target)?;
    assert_eq!(gpu.transfer_stats().since(start).downloaded_bytes, 0);
    compare(name, result.outputs.iter(), fields[2])?;
    compare(name, gradients(&result), fields[4])?;
    net.sync_to_cpu()?;
    let expected = model.rng_states();
    assert_ne!(expected, rng);
    hv.sync_to_cpu()?;
    assert_eq!(model.rng_states(), expected);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cuda_attention_dropout() -> Result<()> {
    let gpu = Gpu::new()?;
    let mha = nn::MultiheadAttention::new(4, 2, 0.5, &mut Rng::new(1))?;
    check(&gpu, &mha.forward_graph()?.unwrap(), "MHA", &[&[1, 2, 4]])?;
    for (name, add_bias_kv, add_zero_attn, causal) in [
        ("MHABias", true, false, false),
        ("MHAZero", false, true, false),
        ("MHABoth", true, true, true),
    ] {
        let mut cfg = nn::MultiheadAttentionConfig::new(4, 2);
        cfg.dropout = 0.5;
        let mha = nn::MultiheadAttention::with_extras(
            cfg,
            nn::AttentionExtras {
                add_bias_kv,
                add_zero_attn,
            },
            &mut Rng::new(1),
        )?;
        let g = ForwardGraph::build(|g, x| g.multihead_attention(x, x, x, &mha, causal))?;
        check(&gpu, &g, name, &[&[1, 2, 4]])?;
    }
    let dropout = nn::Dropout::new(0.5, 1)?;
    let graph = ForwardGraph::build_multi(3, |g, x| {
        let o = nn::AttentionOptions {
            enable_gqa: true,
            ..Default::default()
        };
        Ok(vec![g.scaled_dot_product_attention_with_dropout(
            x[0], x[1], x[2], None, o, &dropout,
        )?])
    })?;
    check(
        &gpu,
        &graph,
        "SDPA",
        &[&[1, 2, 2, 2], &[1, 1, 3, 2], &[1, 1, 3, 2]],
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cuda_recurrent_dropout() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(6);
    let mut cfg = nn::RecurrentConfig::new(2, 2);
    cfg.num_layers = 2;
    cfg.dropout = 0.5;
    let rnn = nn::Rnn::new(cfg.clone(), &mut rng)?;
    let gru = nn::Gru::new(cfg.clone(), &mut rng)?;
    let lstm = nn::Lstm::new(cfg, &mut rng)?;
    for (name, graph) in [
        ("RNN", ForwardGraph::build(|g, x| g.apply(x, &rnn))?),
        ("GRU", ForwardGraph::build(|g, x| g.apply(x, &gru))?),
        ("LSTM", ForwardGraph::build(|g, x| g.apply(x, &lstm))?),
    ] {
        check(&gpu, &graph, name, &[&[2, 3, 2]])?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cuda_transformer_dropout() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(2);
    let mut cfg = nn::TransformerConfig::new(4, 2);
    cfg.feedforward_dim = 4;
    cfg.dropout = 0.5;
    let encoder = nn::TransformerEncoderLayer::new(cfg.clone(), &mut rng)?;
    let decoder = nn::TransformerDecoderLayer::new(cfg, &mut rng)?;
    check(
        &gpu,
        &encoder.forward_graph()?.unwrap(),
        "TransformerEncoderLayer",
        &[&[1, 2, 4]],
    )?;
    check(
        &gpu,
        &decoder.forward_graph()?.unwrap(),
        "TransformerDecoderLayer",
        &[&[1, 2, 4], &[1, 2, 4]],
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cuda_standalone_dropout() -> Result<()> {
    let gpu = Gpu::new()?;
    macro_rules! standalone {
        ($kind:ident,$shape:expr) => {{
            let layer = nn::$kind::new(0.5, 1)?;
            let graph = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
            check(&gpu, &graph, stringify!($kind), &[$shape])?;
        }};
    }
    standalone!(Dropout, &[2, 3, 2]);
    standalone!(AlphaDropout, &[2, 3, 2]);
    standalone!(FeatureAlphaDropout, &[2, 3, 2]);
    standalone!(Dropout1d, &[2, 3, 4]);
    standalone!(Dropout2d, &[2, 3, 2, 2]);
    standalone!(Dropout3d, &[2, 3, 2, 2, 2]);
    Ok(())
}
