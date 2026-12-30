use super::*;

fn check(
    gpu: &Gpu,
    g: &ForwardGraph<'_>,
    x: &[&Tensor],
    shape: &[usize],
    higher: bool,
) -> Result<()> {
    let cpu = Device::Cpu.bind_graph_f64(g)?;
    let dev = Device::Gpu(gpu).bind_graph_f64(g)?;
    assert!(dev.is_gpu_f64());
    let dy = input(shape, 12)?;
    let a = cpu.vjp(x, &[&dy])?;
    let before = gpu.transfer_stats();
    let b = dev.vjp(x, &[&dy])?;
    assert_eq!(gpu.transfer_stats().since(before).waits, 1);
    compare(&a, &b, 1e-9);
    if higher {
        verify(gpu, g, x, &dy, 3e-8)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn recurrent_cells_and_bidirectional_scans() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let mut rng = Rng::new(13);
    macro_rules! layer {
        ($l:expr,$shape:expr,$out:expr,$higher:expr) => {{
            let layer = $l;
            layer.to_dtype(DType::F64)?;
            let g = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
            check(&gpu, &g, &[&input(&$shape, 2)?], &$out, $higher)?;
        }};
    }
    layer!(nn::RnnCell::new(2, 3, &mut rng)?, [2, 2], [2, 3], false);
    layer!(nn::GruCell::new(2, 3, &mut rng)?, [2], [3], true);
    layer!(
        nn::LstmCell::with_projection(2, 4, 2, &mut rng)?,
        [2, 2],
        [2, 2],
        false
    );
    let mut cfg = nn::RecurrentConfig::new(2, 3);
    layer!(nn::Rnn::new(cfg.clone(), &mut rng)?, [3, 2], [3, 3], false);
    cfg.bidirectional = true;
    layer!(
        nn::Gru::with_bias(cfg.clone(), false, &mut rng)?,
        [2, 3, 2],
        [2, 3, 6],
        false
    );
    cfg.batch_first = false;
    cfg.proj_size = 2;
    layer!(
        nn::Lstm::new(cfg.clone(), &mut rng)?,
        [3, 2, 2],
        [3, 2, 4],
        true
    );
    cfg.num_layers = 2;
    cfg.dropout = 0.3;
    layer!(nn::Lstm::new(cfg, &mut rng)?, [3, 2, 2], [3, 2, 4], false);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn rectangular_grouped_attention_and_masks() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let q = input(&[2, 4, 3, 2], 2)?;
    let k = input(&[1, 2, 2, 2], 3)?;
    let v = input(&[2, 2, 2, 3], 5)?;
    let opts = nn::AttentionOptions {
        causal: true,
        causal_offset: -1,
        enable_gqa: true,
        scale: Some(0.3512345678901),
    };
    let mask = Tensor::from_bool(vec![false, false, true, false, true, true], [3, 2])?;
    let g = ForwardGraph::build_multi(3, |g, x| {
        Ok(vec![g.scaled_dot_product_attention_masked(
            x[0], x[1], x[2], &mask, opts,
        )?])
    })?;
    check(&gpu, &g, &[&q, &k, &v], &[2, 4, 3, 3], true)?;
    let dropout = nn::Dropout::new(0.3, 23)?;
    let bias = input(&[3, 2], 6)?;
    let g = ForwardGraph::build_multi(3, |g, x| {
        let mut attn = || {
            g.scaled_dot_product_attention_with_dropout(
                x[0],
                x[1],
                x[2],
                Some(&bias),
                opts,
                &dropout,
            )
        };
        let a = attn()?;
        let b = attn()?;
        Ok(vec![g.add(a, b)?])
    })?;
    check(&gpu, &g, &[&q, &k, &v], &[2, 4, 3, 3], false)
}

#[test]
#[ignore = "requires Vulkan compute"]
fn projected_attention_and_transformer_blocks() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let mut rng = Rng::new(13);
    let x = input(&[2, 3, 4], 2)?;
    let memory = input(&[2, 2, 4], 3)?;
    let cfg = nn::MultiheadAttentionConfig::new(4, 2);
    let attn = nn::MultiheadAttention::with_extras(
        cfg,
        nn::AttentionExtras {
            add_bias_kv: true,
            add_zero_attn: true,
        },
        &mut rng,
    )?;
    attn.to_dtype(DType::F64)?;
    let g = ForwardGraph::build(|g, x| g.multihead_attention(x, x, x, &attn, true))?;
    check(&gpu, &g, &[&x], &x.shape(), true)?;
    let mut cfg = nn::TransformerConfig::new(4, 2);
    cfg.feedforward_dim = 5;
    cfg.dropout = 0.25;
    let enc = nn::TransformerEncoderLayer::new(cfg.clone(), &mut rng)?;
    enc.to_dtype(DType::F64)?;
    check(
        &gpu,
        &enc.forward_graph()?.unwrap(),
        &[&x],
        &x.shape(),
        false,
    )?;
    let dec = nn::TransformerDecoderLayer::new(cfg, &mut rng)?;
    dec.to_dtype(DType::F64)?;
    check(
        &gpu,
        &dec.forward_graph()?.unwrap(),
        &[&x, &memory],
        &x.shape(),
        false,
    )
}

#[test]
#[ignore = "requires Vulkan compute"]
fn mamba3_graph_functions_and_mixer() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let raw = input(&[2, 3, 2, 2], 1)?;
    let dt = input(&[2, 3, 4], 3)?;
    let prior = input(&[2, 4, 2], 7)?;
    let tokens = input(&[2, 3, 4, 2, 6], 8)?;
    let graph = ForwardGraph::build_multi(4, |g, x| {
        let angles = g.mamba3_angles(x[0], x[1], Some(x[2]))?;
        Ok(vec![g.mamba3_rotary(x[3], angles, true)?])
    })?;
    check(
        &gpu,
        &graph,
        &[&raw, &dt, &prior, &tokens],
        &tokens.shape(),
        true,
    )?;
    let graph = ForwardGraph::build_multi(3, |g, x| {
        let a = g.heavy_tail_activation(x[0])?;
        Ok(vec![g.mamba3_coefficients(a, x[1], x[2])?])
    })?;
    check(
        &gpu,
        &graph,
        &[&input(&dt.shape(), 2)?, &dt, &input(&dt.shape(), 8)?],
        &[2, 3, 4, 3],
        true,
    )?;
    for rank in [None, Some(2)] {
        let mut cfg = nn::Mamba3Config::new(4);
        cfg.d_state = 6;
        cfg.headdim = 2;
        cfg.ngroups = 2;
        cfg.mimo_rank = rank;
        cfg.outproj_norm = rank.is_some();
        let layer = nn::Mamba3::new(cfg, &mut Rng::new(81))?;
        layer.to_dtype(DType::F64)?;
        let graph = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
        check(
            &gpu,
            &graph,
            &[&input(&[2, 3, 4], 4)?],
            &[2, 3, 4],
            rank.is_some(),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn guarded_scalar_flow_sensitivities() -> Result<()> {
    use nn::FlowMethod::*;
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let state = input(&[3, 4], 3)?;
    let u = input(&[4], 1)?;
    for method in [Update, Euler, Midpoint, Heun, Rk4] {
        let flow = nn::ScalarFlow::new(method, 0.073, 7, |x, u, t| {
            let a = (x.clone().sin() + t.clone().cos() * u.clone()).tanh();
            let b = (u.clone() - x.clone() * t).exp() / (u.clone() * u + 2.);
            x.if_positive(a, b)
        })?
        .while_positive(|x, _, t| x + 0.2 - t)?;
        let graph = ForwardGraph::build_multi(2, |g, x| Ok(vec![g.flow(x[0], x[1], &flow)?]))?;
        check(&gpu, &graph, &[&state, &u], &state.shape(), true)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn masked_encoder_and_decoder_stacks() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let mut rng = Rng::new(19);
    let mut cfg = nn::TransformerConfig::new(4, 2);
    cfg.activation = nn::TransformerActivation::Gelu;
    cfg.feedforward_dim = 6;
    cfg.norm_first = true;
    cfg.dropout = 0.;
    let encoder = nn::TransformerEncoder::new(cfg.clone().with_bias(false), 2, true, &mut rng)?;
    cfg.norm_first = false;
    let decoder = nn::TransformerDecoder::new(cfg, 2, true, &mut rng)?;
    encoder.to_dtype(DType::F64)?;
    decoder.to_dtype(DType::F64)?;
    let source = input(&[2, 4, 4], 4)?;
    let target = input(&[2, 3, 4], 7)?;
    let seed = input(&target.shape(), 13)?;
    let cpu = Device::Cpu.bind_f64(&encoder)?;
    let dev = Device::Gpu(&gpu).bind_f64(&encoder)?;
    let memory = cpu.predict(&source)?;
    close(&memory, &dev.predict(&source)?, 1e-9);
    let ports = [&target, &memory];
    compare(
        &Device::Cpu.bind_f64(&decoder)?.vjp(&ports, &[&seed])?,
        &Device::Gpu(&gpu)
            .bind_f64(&decoder)?
            .vjp(&ports, &[&seed])?,
        2e-8,
    );
    let mask = Tensor::from_bool(
        vec![true, false, true, true, false, true, true, true],
        [2, 1, 4],
    )?;
    let enc = encoder.forward_graph()?.unwrap();
    let dec = decoder.forward_graph()?.unwrap();
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let hidden = g.call_graph(&enc, &[x[0]])?[0];
        let memory = g.scaled_dot_product_attention_masked(
            hidden,
            hidden,
            hidden,
            &mask,
            nn::AttentionOptions::default(),
        )?;
        g.call_graph(&dec, &[x[1], memory])
    })?;
    check(&gpu, &graph, &[&source, &target], &target.shape(), false)
}
