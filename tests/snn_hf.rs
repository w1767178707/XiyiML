use xiyiml::{
    Result, Tensor, nn::Module, safetensors::SafeTensorFile, snn::conversion::transformer::qwen2::*,
};

fn close(t: &Tensor, reference: &str) {
    let expected: Vec<f64> = reference
        .split_ascii_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    assert_eq!(t.numel(), expected.len());
    for (i, (&a, b)) in t.data().iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 5e-6 * (1. + b.abs()),
            "logit {i}: {a} vs {b}"
        );
    }
}

#[test]
fn qwen2_hf_tied_gqa_and_conversion() -> Result<()> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/snn_hf_qwen2.safetensors"
    );
    let model = Qwen2::load_hf(path)?;
    assert!(model.config().tie_embeddings);
    let x = Tensor::from_i64(vec![1, 5, 2, 4], [1, 4])?;
    let y = model.forward(&x)?;
    close(&y, include_str!("fixtures/snn_hf_qwen2.txt"));
    let cal = model.calibrate([(&x, None)], Qwen2CalibrationConfig::default())?;
    assert_eq!(cal.valid_tokens(), 4);
    assert_eq!(
        model
            .logits(&x, None, Qwen2Encoding::SignedIf(&cal), None)?
            .shape(),
        y.shape()
    );
    let mut cfg = model.config();
    cfg.intermediate_size += 1;
    assert!(Qwen2::from_hf_file(cfg, SafeTensorFile::open(path)?).is_err());
    Ok(())
}

fn classifier(name: &str, input: Tensor, reference: &str) -> Result<()> {
    use xiyiml::snn::conversion::transformer::{HfClassifier, StaConfig};
    let path = format!(
        "{}/tests/fixtures/snn_hf_{name}.safetensors",
        env!("CARGO_MANIFEST_DIR")
    );
    assert!(Qwen2::load_hf(&path).is_err());
    let model = HfClassifier::load(path)?;
    close(&model.logits(&input)?, reference);
    let (x, mask) = model.prepare(&input)?;
    let graph = model.temporal(mask.as_ref())?;
    let (_, state) = graph.run(&[x.unsqueeze(0)?], None)?;
    close(state.cumulative_output(), reference);
    let calibrated = graph.calibrate_sta([[x.clone()]], StaConfig::default())?;
    assert!(calibrated.sta_scales().count() > 0);
    calibrated.run(&[x.unsqueeze(0)?], None)?;
    Ok(())
}

#[test]
fn vit_hf_pre_norm_patches() -> Result<()> {
    classifier(
        "vit",
        Tensor::from_f32_values((0..48).map(|x| x as f32 / 32.).collect(), vec![1, 3, 4, 4])?,
        include_str!("fixtures/snn_hf_vit.txt"),
    )
}
#[test]
fn roberta_hf_post_norm_padding_positions() -> Result<()> {
    classifier(
        "roberta",
        Tensor::from_i64(vec![0, 5, 2, 1, 0, 1, 2, 6], [2, 4])?,
        include_str!("fixtures/snn_hf_roberta.txt"),
    )
}
