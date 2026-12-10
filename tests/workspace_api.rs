use xiyiml::data::Dataset;
use xiyiml::nn::Module;
use xiyiml::train::{BatchSource, MapBatchSource};
use xiyiml::{DType, Result, Tensor, nn::Linear, random::Rng};

#[test]
fn checkpoint_batch_identity_matches_the_published_single_crate() -> Result<()> {
    let digits = xiyiml::datasets::semeion()?;
    let source = MapBatchSource::new(&digits, "digits");
    let schema = source.schema()?;
    assert!(schema.starts_with(b"map\0digits\x001593:xiyiml::data::StackCollate:"));
    Ok(())
}

#[test]
fn reader_backend_and_facade_share_tensor_and_error_types() -> Result<()> {
    let dataset = xiyiml_datasets::semeion()?;
    let sample = dataset.get(0)?;
    let input: xiyiml_cpu_ann::Tensor = sample.input.reshape(&[1, 256])?;
    let classifier = Linear::new(256, 10, true, &mut Rng::new(12))?;
    classifier.to_dtype(DType::F32)?;
    let logits: Tensor = classifier.forward(&input)?;
    let loss =
        xiyiml_cpu_ann::loss::cross_entropy(&logits, &[sample.target.value_i64(0)? as usize])?;
    loss.backward()?;
    assert_eq!(logits.shape(), [1, 10]);
    assert!(classifier.parameters().iter().any(|p| p.grad().is_some()));
    assert_eq!(xiyiml_cpu_ann::dtype::DType::F16.element_size(), 2);
    Ok(())
}
