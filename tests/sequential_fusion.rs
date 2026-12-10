use xiyiml::{
    DType, Result, Tensor, func,
    nn::{
        BatchNorm1d, BatchNorm2d, Conv2d, Conv2dConfig, Dropout, EvalFusionKind, Linear, Module,
        ModuleExt, Relu, Sequential, SequentialFusionConfig, fuse_sequential_eval,
        preview_sequential_fusion,
    },
    no_grad,
    random::Rng,
};

fn block(channels: usize, tracked: bool) -> Result<Sequential> {
    let linear = Linear::new(3, 2, false, &mut Rng::new(61))?;
    let bn = BatchNorm1d::new(channels, 0.03, 0.1)?.track_running_stats(tracked);
    bn.running_mean.assign(
        &(0..channels)
            .map(|i| 0.3 * i as f64 - 0.7)
            .collect::<Vec<_>>(),
    )?;
    bn.weight.assign(
        &(0..channels)
            .map(|i| 1. - 2.3 * i as f64)
            .collect::<Vec<_>>(),
    )?;
    Sequential::new()
        .add_named("fc", linear)?
        .add_named("bn", bn)
}

fn close(x: &Tensor, y: &Tensor, eps: f64) {
    assert_eq!(x.shape(), y.shape());
    for (a, b) in x.data().into_iter().zip(y.data()) {
        assert!((a - b).abs() <= eps * (1. + a.abs()), "{a} vs {b}");
    }
}
fn state(model: &Sequential) -> Vec<(String, usize, u64)> {
    model
        .named_parameters()
        .into_iter()
        .chain(model.named_buffers())
        .map(|(n, t)| (n, t.id(), t.version()))
        .collect()
}

#[test]
fn nested_selection_keeps_names_mixed_modes_parameters_rng_and_checkpoint() -> Result<()> {
    let mut model = Sequential::new()
        .add_named("encoder", block(2, true)?)?
        .add_named("drop", Dropout::new(0.35, 25)?)?
        .add_named("tail", Linear::new(2, 1, true, &mut Rng::new(47))?)?;
    model.eval();
    model.get_named_mut("drop").unwrap().train();
    let modes = model.named_mode_states();
    let rng = model.rng_states();
    let original = state(&model);
    let weight = model.get_parameter("encoder.fc.weight")?;
    let tail = model.get_parameter("tail.weight")?;
    let config = SequentialFusionConfig::default()
        .only(["encoder.bn"])
        .linear_rank2();
    let preflight = preview_sequential_fusion(&model, &config)?;
    assert_eq!(state(&model), original);
    assert_eq!(model.rng_states(), rng);
    let report = fuse_sequential_eval(&mut model, &config)?;
    assert_eq!(report, preflight);
    assert_eq!(report.fused[0].affine, "encoder.fc");
    assert_eq!(report.fused[0].batch_norm, "encoder.bn");
    assert_eq!(report.fused[0].kind, EvalFusionKind::LinearBatchNorm1d);
    assert_eq!(report.preserved, ["drop", "tail"]);
    assert_eq!(model.named_mode_states(), modes);
    assert_eq!(model.rng_states(), rng);
    assert_eq!(model.get_parameter("tail.weight")?.id(), tail.id());
    assert_ne!(model.get_parameter("encoder.fc.weight")?.id(), weight.id());
    let again = fuse_sequential_eval(&mut model, &config)?;
    assert_eq!(again.already_fused, report.fused);
    assert!(again.fused.is_empty());
    model.eval();
    let x = Tensor::new(vec![0.2, -0.4, 0.5], [1, 3])?;
    let output = no_grad(|| model.forward(&x))?;
    let saved = model.snapshot_state_dict()?;
    weight.assign(&[0.; 6])?;
    assert_eq!(no_grad(|| model.forward(&x))?.data(), output.data());
    model.get_parameter("encoder.fc.bias")?.assign(&[9., 9.])?;
    model.load_state_dict(&saved)?;
    assert_eq!(
        func::functional_call(&model, &saved, &x, true)?.data(),
        output.data()
    );
    model.train();
    assert!(model.forward(&x).is_err());
    model.eval();
    assert_eq!(no_grad(|| model.forward(&x))?.data(), output.data());
    Ok(())
}

#[test]
fn linear_axis_contract_rejects_ambiguous_rank_and_accepts_singleton_domains() -> Result<()> {
    for channels in [1, 2] {
        let mut model = block(channels, true)?;
        model.eval();
        let x3 = Tensor::new(
            (0..6 * channels).map(|i| i as f64 / 7. - 0.2).collect(),
            [2, channels, 3],
        )?;
        let rank3_reference = no_grad(|| model.forward(&x3))?;
        let strict_2d = SequentialFusionConfig::default().linear_rank2();
        let conservative = fuse_sequential_eval(&mut model, &Default::default())?;
        if channels == 1 {
            assert_eq!(conservative.fused.len(), 1);
            close(&rank3_reference, &no_grad(|| model.forward(&x3))?, 1e-12);
            assert!(model.forward(&Tensor::zeros(&[2, 3])?).is_err());
            assert!(model.forward(&Tensor::zeros(&[1, 2, 3])?).is_err());
        } else {
            assert_eq!(conservative.requires_linear_rank2.len(), 1);
            assert_eq!(model.forward(&x3)?.data(), rank3_reference.data());
            let x2 = Tensor::new(vec![1., -0.4, 0.7, 0.8, -0.9, 0.1], [3, 2])?.transpose(0, 1)?;
            x2.set_requires_grad(true)?;
            let y = model.forward(&x2)?;
            let dx = y
                .sum()?
                .gradients(std::slice::from_ref(&x2), None, false)?
                .remove(0);
            fuse_sequential_eval(&mut model, &strict_2d)?;
            let z = model.forward(&x2)?;
            close(&z, &y, 1e-12);
            close(
                &z.sum()?.gradients(std::slice::from_ref(&x2), None, false)?[0],
                &dx,
                1e-12,
            );
            assert!(model.forward(&x3).is_err());
            assert_eq!(model.forward(&Tensor::zeros(&[0, 3])?)?.shape(), [0, 2]);
        }
        assert!(model.forward(&Tensor::zeros(&[3])?).is_err());
        assert!(model.forward(&Tensor::zeros(&[1, 1, 1, 3])?).is_err());
    }
    Ok(())
}

#[test]
fn grouped_conv_preserves_output_input_gradient_and_intermediate_names() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let c = Conv2dConfig {
            in_channels: 4,
            out_channels: 4,
            kernel_size: [2, 2],
            groups: 2,
            stride: [2, 1],
            padding: [1, 0],
            dilation: [1, 2],
            bias: false,
        };
        let conv = Conv2d::new(c, &mut Rng::new(62))?;
        let bn = BatchNorm2d::new(4, 0.03, 0.1)?.affine(false);
        bn.running_mean.assign(&[-0.9, 0.2, 1.1, 0.5])?;
        bn.running_var.assign(&[0.5, 1.3, 0.2, 2.])?;
        let mut model = Sequential::new()
            .add_named("conv", conv)?
            .add_named("bn", bn)?;
        model.to_dtype(dtype)?;
        model.eval();
        let x = Tensor::new_with_dtype(
            (0..2 * 4 * 5 * 6)
                .map(|i| (i as f64 * 0.17).cos())
                .collect(),
            [2, 4, 5, 6],
            dtype,
        )?;
        x.set_requires_grad(true)?;
        let y = model.forward(&x)?;
        let dx = y
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?
            .remove(0);
        let report = fuse_sequential_eval(&mut model, &Default::default())?;
        assert_eq!(report.fused[0].kind, EvalFusionKind::Conv2dBatchNorm2d);
        let taps = model.forward_intermediates(&x, &["conv", "bn"])?;
        let eps = if dtype == DType::F32 { 2e-5 } else { 1e-12 };
        close(&y, &taps["bn"], eps);
        assert_eq!(taps["conv"].id(), taps["bn"].id());
        close(
            &dx,
            &taps["bn"]
                .sum()?
                .gradients(std::slice::from_ref(&x), None, false)?[0],
            eps,
        );
    }
    Ok(())
}

#[test]
fn validation_is_atomic_for_later_invalid_statistics_modes_and_paths() -> Result<()> {
    let mut model = Sequential::new()
        .add_named("ok", block(2, true)?)?
        .add_named("later", block(2, true)?)?
        .add_named("relu", Relu)?;
    let cfg = SequentialFusionConfig::default().linear_rank2();
    assert!(fuse_sequential_eval(&mut model, &cfg).is_err());
    model.eval();
    let before = state(&model);
    for paths in [
        vec!["ok", "missing"],
        vec!["ok", "relu"],
        vec!["ok", "ok"],
        vec!["ok."],
    ] {
        assert!(fuse_sequential_eval(&mut model, &cfg.clone().only(paths)).is_err());
        assert_eq!(state(&model), before);
    }
    model.get_named_mut("later").unwrap().train();
    assert!(fuse_sequential_eval(&mut model, &cfg).is_err());
    assert_eq!(state(&model), before);
    model.eval();
    model
        .get_buffer("later.bn.running_var")?
        .assign(&[1., -0.25])?;
    let original = state(&model);
    assert!(preview_sequential_fusion(&model, &cfg).is_err());
    assert!(fuse_sequential_eval(&mut model, &cfg).is_err());
    assert_eq!(state(&model), original);
    let report = fuse_sequential_eval(&mut model, &cfg.only(["ok", "ok.bn"]))?;
    assert_eq!(report.fused.len(), 1);
    assert!(report.preserved.contains(&"later.bn".into()));
    let mut untracked = block(2, false)?;
    untracked.eval();
    assert!(
        fuse_sequential_eval(
            &mut untracked,
            &SequentialFusionConfig::default().linear_rank2()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn folded_boundary_validates_dtype_and_follows_model_casts() -> Result<()> {
    let mut model = block(2, true)?;
    model.to_dtype(DType::F32)?;
    model.eval();
    fuse_sequential_eval(
        &mut model,
        &SequentialFusionConfig::default().linear_rank2(),
    )?;
    let f64_input = Tensor::new(vec![0.3, -0.7, 0.4], [1, 3])?;
    let f32_input = f64_input.to_dtype(DType::F32)?;
    let guard = model.get_named("bn").unwrap();
    assert!(guard.forward(&Tensor::zeros(&[1, 2])?).is_err());
    let fp32 = model.forward(&f32_input)?;
    model.to_dtype(DType::F64)?;
    let fp64 = model.forward(&f64_input)?;
    close(&fp64, &fp32, 1e-5);
    assert!(guard.forward(&fp32).is_err());
    Ok(())
}

#[test]
fn fusion_does_not_cross_custom_modules_or_parallel_registration_boundaries() -> Result<()> {
    #[derive(Debug)]
    struct Opaque(Sequential);
    impl Module for Opaque {
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            self.0.forward(x)
        }
        fn parameters(&self) -> Vec<Tensor> {
            self.0.parameters()
        }
    }
    let linear = Linear::new(2, 2, true, &mut Rng::new(1))?;
    let mut model = Sequential::new()
        .add_named("nested", Sequential::new().add(linear))?
        .add_named("next_bn", BatchNorm1d::new(2, 1e-5, 0.1)?)?
        .add_named("custom", Opaque(block(2, true)?))?;
    model.eval();
    let cfg = SequentialFusionConfig::default().linear_rank2();
    let original = state(&model);
    let report = fuse_sequential_eval(&mut model, &cfg)?;
    assert_eq!(report.preserved, ["nested.0", "next_bn", "custom"]);
    assert!(report.fused.is_empty());
    assert!(fuse_sequential_eval(&mut model, &cfg.only(["custom.fc"])).is_err());
    assert_eq!(state(&model), original);
    Ok(())
}

#[test]
fn folded_linear_can_be_dynamically_quantized_at_its_original_path() -> Result<()> {
    use xiyiml::quantization::{DynamicLinearConfig, quantize_dynamic};
    let mut model = Sequential::new().add_named("block", block(2, true)?)?;
    model.to_dtype(DType::F32)?;
    model.eval();
    let x = Tensor::new_with_dtype(vec![0.2, -0.6, 0.8], [1, 3], DType::F32)?;
    let original = no_grad(|| model.forward(&x))?;
    fuse_sequential_eval(
        &mut model,
        &SequentialFusionConfig::default().linear_rank2(),
    )?;
    let report = quantize_dynamic(
        &mut model,
        &DynamicLinearConfig::default().only(["block.fc"]),
    )?;
    assert_eq!(report.converted[0].path, "block.fc");
    close(&model.forward(&x)?, &original, 0.01);
    assert!(model.forward(&x.reshape(&[1, 1, 3])?).is_err());
    model.to_dtype(DType::F64)?;
    close(&model.forward(&x.to_dtype(DType::F64)?)?, &original, 0.01);
    Ok(())
}
