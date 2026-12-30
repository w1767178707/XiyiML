use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{
        ForwardGraph, Linear, Module, MultiheadAttention, MultiheadAttentionConfig,
        TransformerActivation, TransformerConfig, TransformerDecoder, TransformerEncoder,
        TransformerEncoderLayer,
    },
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, Target, TransferStats};

fn input(batch: usize, tokens: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..batch * tokens * 8)
            .map(|i| ((i * 73 + i * i * 13 + batch) % 211) as f32 / 103. - 1.)
            .collect(),
        vec![batch, tokens, 8],
    )
}

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (i, (x, y)) in a.data().into_iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() < 5e-5 * (1. + y.abs()),
            "index {i}: {x} vs {y}"
        );
    }
}

fn config(norm_first: bool) -> TransformerConfig {
    TransformerConfig {
        feedforward_dim: 17,
        norm_first,
        dropout: 0.,
        activation: if norm_first {
            TransformerActivation::Gelu
        } else {
            TransformerActivation::Relu
        },
        ..TransformerConfig::new(8, 2)
    }
}

fn predict(gpu: &Gpu, model: &(impl Module + 'static)) -> Result<()> {
    model.to_dtype(DType::F32)?;
    let fast = model.accelerate(gpu)?;
    assert!(fast.cpu_layers().is_empty());
    for (batch, tokens) in [(3, 5), (1, 7), (2, 1)] {
        let x = input(batch, tokens)?;
        close(&fast.predict(&x)?, &model.forward(&x)?);
    }
    Ok(())
}

fn train(gpu: &Gpu, graph: &ForwardGraph<'_>) -> Result<()> {
    graph.to_dtype(DType::F32)?;
    let mut fast = gpu.accelerate_graph(graph)?;
    assert!(fast.supports_training());
    assert!(fast.cpu_layers().is_empty());
    let mut opt = Sgd::new(graph.parameters(), 0.02)?;
    for batch in [3, 1, 3] {
        let x = input(batch, 7)?;
        let labels = (0..batch).map(|j| (j + batch) % 8).collect::<Vec<_>>();
        opt.zero_grad();
        let y = graph.forward(&x)?;
        let loss = loss::cross_entropy(&y, &labels)?;
        loss.backward()?;
        opt.step()?;
        let gx = gpu.upload(&x)?;
        let target = gpu.class_labels(&labels)?;
        let start = gpu.transfer_stats();
        let out = fast.forward(&gx)?;
        let value = fast.step(&gx, Target::Resident(&target), 0.02)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        close(&out.to_cpu()?, &y);
        close(&value.to_cpu()?, &loss);
    }
    let expected = graph
        .parameters()
        .iter()
        .map(Tensor::copy)
        .collect::<Vec<_>>();
    fast.sync_to_cpu()?;
    let actual = graph.parameters();
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        close(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn grouped_query_and_causal_training() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(773);
    let attention = MultiheadAttention::with_config(
        MultiheadAttentionConfig::grouped_query(8, 4, 2),
        &mut rng,
    )?;
    predict(&gpu, &attention)?;
    let mut graph = ForwardGraph::new();
    let x = graph.input();
    let y = graph.multihead_attention(x, x, x, &attention, true)?;
    let sample = input(2, 7)?;
    close(
        &graph.forward(&sample)?,
        &attention.forward_qkv(&sample, &sample, &sample, None, None, true)?,
    );
    graph.mean_dim(y, 1, false)?;
    train(&gpu, &graph)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn encoder_pre_and_post_norm() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(75);
    for pre in [true, false] {
        let layer = TransformerEncoderLayer::new(config(pre), &mut rng)?;
        predict(&gpu, &layer)?;
        let encoder = TransformerEncoder::new(config(pre), 2, true, &mut rng)?;
        predict(&gpu, &encoder)?;
        let mut graph = ForwardGraph::new();
        let x = graph.input();
        let y = graph.apply(x, &encoder)?;
        graph.mean_dim(y, 1, false)?;
        train(&gpu, &graph)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bias_free_encoder_and_unsupported_eager_options() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(51);
    let layer = TransformerEncoderLayer::new(config(true).with_bias(false), &mut rng)?;
    predict(&gpu, &layer)?;
    let mut graph = ForwardGraph::new();
    let output = graph.encoder_layer(graph.input(), &layer, false)?;
    graph.mean_dim(output, 1, false)?;
    train(&gpu, &graph)?;

    let attention = MultiheadAttention::with_extras(
        MultiheadAttentionConfig::new(8, 2),
        xiyiml::nn::AttentionExtras {
            add_bias_kv: true,
            add_zero_attn: true,
        },
        &mut rng,
    )?;
    attention.to_dtype(DType::F32)?;
    predict(&gpu, &attention)?;
    let mut graph = ForwardGraph::new();
    let x = graph.input();
    let y = graph.multihead_attention(x, x, x, &attention, true)?;
    graph.mean_dim(y, 1, false)?;
    train(&gpu, &graph)?;
    let mut options = config(false);
    options.activation = TransformerActivation::Custom(Tensor::silu);
    let custom = TransformerEncoderLayer::new(options, &mut rng)?;
    custom.to_dtype(DType::F32)?;
    assert!(custom.accelerate(&gpu).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn causal_decoder_with_projected_memory() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(93);
    for pre in [true, false] {
        let decoder = TransformerDecoder::new(config(pre), 2, true, &mut rng)?;
        let projection = Linear::new(8, 8, true, &mut rng)?;
        let mut graph = ForwardGraph::new();
        let x = graph.input();
        let target = graph.narrow(x, 1, 0, 3)?;
        let context = graph.narrow(x, 1, 3, 4)?;
        let memory = graph.apply(context, &projection)?;
        let y = graph.decoder(target, memory, &decoder, true)?;
        graph.to_dtype(DType::F32)?;
        let sample = input(2, 7)?;
        let context = projection.forward(&sample.narrow(1, 3, 4)?)?;
        let expected = decoder.forward_with_memory(&sample.narrow(1, 0, 3)?, &context, true)?;
        close(&graph.forward(&sample)?, &expected);
        close(&gpu.accelerate_graph(&graph)?.predict(&sample)?, &expected);
        graph.mean_dim(y, 1, false)?;
        train(&gpu, &graph)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn dropout_train_and_eval() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(25);
    let config = TransformerConfig {
        dropout: 0.2,
        ..config(true)
    };
    let mut attn = MultiheadAttention::new(8, 2, 0.2, &mut rng)?;
    let mut layer = TransformerEncoderLayer::new(config.clone(), &mut rng)?;
    let mut encoder = TransformerEncoder::new(config.clone(), 2, false, &mut rng)?;
    let mut decoder = TransformerDecoder::new(config, 1, false, &mut rng)?;
    predict(&gpu, &attn)?;
    predict(&gpu, &layer)?;
    predict(&gpu, &encoder)?;
    {
        decoder.to_dtype(DType::F32)?;
        let model = decoder.accelerate(&gpu)?;
        let (target, memory) = (input(2, 4)?, input(2, 5)?);
        target.set_requires_grad(true)?;
        memory.set_requires_grad(true)?;
        let out = decoder.forward_with_memory(&target, &memory, false)?;
        let seed = input(2, 4)?;
        out.backward_with_grad(&seed.data())?;
        let (a, b, dy) = (
            gpu.upload(&target)?,
            gpu.upload(&memory)?,
            gpu.upload(&seed)?,
        );
        let start = gpu.transfer_stats();
        let results = model.vjp(&[&a, &b], &[&dy])?;
        assert_eq!(gpu.transfer_stats().since(start).downloaded_bytes, 0);
        close(&results.outputs[0].to_cpu()?, &out);
        let check = |actual: &xiyiml_gpu::GpuTensor, expected: &Tensor| -> Result<()> {
            close(
                &actual.to_cpu()?,
                &Tensor::new(expected.grad().unwrap(), expected.shape())?,
            );
            Ok(())
        };
        for (actual, expected) in results.inputs.iter().zip([&target, &memory]) {
            check(actual.as_ref().unwrap(), expected)?;
        }
        for (id, actual) in model.parameter_ids().iter().zip(&results.parameters) {
            let param = decoder
                .parameters()
                .into_iter()
                .find(|p| p.id() == *id)
                .unwrap();
            check(actual.as_ref().unwrap(), &param)?;
        }
        let states = decoder.rng_states();
        model.sync_to_cpu()?;
        assert_eq!(decoder.rng_states(), states);
    }
    attn.eval();
    layer.eval();
    encoder.eval();
    decoder.eval();
    predict(&gpu, &attn)?;
    predict(&gpu, &layer)?;
    predict(&gpu, &encoder)?;
    let mut g = ForwardGraph::new();
    let x = g.input();
    g.decoder(x, x, &decoder, false)?;
    g.to_dtype(DType::F32)?;
    let sample = input(2, 4)?;
    close(
        &gpu.accelerate_graph(&g)?.predict(&sample)?,
        &decoder.forward_with_memory(&sample, &sample, false)?,
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn interleaved_attention_handles_multiple_tiles_and_shared_views() -> Result<()> {
    let gpu = Gpu::new()?;
    for reuse in [false, true] {
        let mut g = ForwardGraph::new();
        let x = g.input();
        let q = g.split_heads(x, 2)?;
        let k = g.split_heads(x, 2)?;
        let v = g.split_heads(x, 2)?;
        let y = g.scaled_dot_product_attention(
            q,
            k,
            v,
            xiyiml::nn::AttentionOptions {
                causal: true,
                causal_offset: -1,
                ..Default::default()
            },
        )?;
        let y = g.merge_heads(y)?;
        if reuse {
            let z = g.merge_heads(v)?;
            g.add(y, z)?;
        }
        let model = gpu.accelerate_graph(&g)?;
        for (batch, steps) in [(1, 33), (3, 67)] {
            let x = input(batch, steps)?;
            close(&model.predict(&x)?, &g.forward(&x)?);
        }
    }
    Ok(())
}
