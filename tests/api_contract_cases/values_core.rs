use xiyiml::{Result, Tensor};

#[test]
fn facade_traits() -> Result<()> {
    assert_ne!(xiyiml::DType::F32, xiyiml::DType::F64);
    check!(xiyiml::DType, xiyiml::DType::F32, clone, eq, fmt);
    check!(
        xiyiml::Error,
        xiyiml::Error::InvalidShape("shape".into()),
        fmt
    );
    let tensor = xiyiml::Tensor::from_slice(&[1., -2.], &[2])?;
    let alias = tensor.clone();
    assert_eq!(tensor.id(), alias.id());
    alias.assign(&[3., -4.])?;
    assert_eq!(tensor.data(), [3., -4.]);
    check!(xiyiml::Tensor, tensor, clone);
    check!(
        xiyiml::TensorIndex,
        xiyiml::TensorIndex::Int(-1),
        clone,
        fmt
    );
    Ok(())
}

#[test]
fn amp_traits() -> Result<()> {
    use xiyiml::amp::{OptimizerKey, StepOutcome};
    let first = OptimizerKey::new();
    let next = OptimizerKey::default();
    assert!(first < next);
    assert_eq!(next.cmp(&first), std::cmp::Ordering::Greater);
    assert_ne!(StepOutcome::SkippedNonFinite, StepOutcome::Applied);
    check!(
        xiyiml::amp::AutocastConfig,
        xiyiml::amp::AutocastConfig::default(),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::amp::GradScaler,
        xiyiml::amp::GradScaler::default(),
        fmt
    );
    check!(
        xiyiml::amp::GradScalerConfig,
        xiyiml::amp::GradScalerConfig::default(),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::amp::GradScalerState,
        xiyiml::amp::GradScaler::default().state_dict()?,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::amp::OptimizerKey,
        xiyiml::amp::OptimizerKey::default(),
        clone,
        cmp,
        eq,
        fmt,
        partial_cmp
    );
    check!(
        xiyiml::amp::StepOutcome,
        xiyiml::amp::StepOutcome::Applied,
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn checkpoint_traits() {
    use xiyiml::checkpoint::WeightFormat;
    assert_eq!(WeightFormat::default(), WeightFormat::SafeTensors);
    assert_ne!(WeightFormat::default(), WeightFormat::Nfg);
    check!(
        xiyiml::checkpoint::CheckpointLimits,
        xiyiml::checkpoint::CheckpointLimits::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::checkpoint::TrainingMetadata,
        xiyiml::checkpoint::TrainingMetadata::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::checkpoint::WeightFormat,
        xiyiml::checkpoint::WeightFormat::default(),
        clone,
        default,
        eq,
        fmt
    );
}

#[test]
fn cpu_traits() {
    use xiyiml::cpu::LinearPrecision;
    assert_eq!(LinearPrecision::default(), LinearPrecision::Float64);
    assert_ne!(LinearPrecision::default(), LinearPrecision::Float32);
    check!(
        xiyiml::cpu::LinearPrecision,
        xiyiml::cpu::LinearPrecision::default(),
        clone,
        default,
        eq,
        fmt
    );
}

#[test]
fn dtype_traits() {
    check!(
        xiyiml::dtype::DType,
        xiyiml::dtype::DType::F32,
        clone,
        eq,
        fmt
    );
}

#[test]
fn error_traits() {
    check!(
        xiyiml::error::Error,
        xiyiml::error::Error::InvalidShape("shape".into()),
        fmt
    );
}

#[test]
fn fft_traits() -> Result<()> {
    check!(
        xiyiml::fft::ComplexTensor,
        xiyiml::fft::ComplexTensor::new(Tensor::ones(&[2])?, Tensor::zeros(&[2])?)?,
        clone,
        fmt
    );
    check!(
        xiyiml::fft::FftNorm,
        xiyiml::fft::FftNorm::default(),
        clone,
        default,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn loss_traits() {
    check!(
        xiyiml::loss::BinaryCrossEntropyOptions,
        xiyiml::loss::BinaryCrossEntropyOptions::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::loss::CrossEntropyOptions,
        xiyiml::loss::CrossEntropyOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::loss::CtcOptions,
        xiyiml::loss::CtcOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::loss::LinearCrossEntropyOptions,
        xiyiml::loss::LinearCrossEntropyOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::loss::Reduction,
        xiyiml::loss::Reduction::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::loss::TripletDistanceOptions,
        xiyiml::loss::TripletDistanceOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::loss::TripletMarginOptions,
        xiyiml::loss::TripletMarginOptions::default(),
        clone,
        fmt
    );
}

#[test]
fn prelude_traits() -> Result<()> {
    check!(
        xiyiml::prelude::Error,
        xiyiml::prelude::Error::InvalidShape("shape".into()),
        fmt
    );
    check!(
        xiyiml::prelude::Sequential,
        xiyiml::prelude::Sequential::default(),
        fmt
    );
    check!(
        xiyiml::prelude::Tensor,
        xiyiml::prelude::Tensor::from_slice(&[1., -2.], &[2])?,
        clone
    );
    check!(
        xiyiml::prelude::TensorIndex,
        xiyiml::prelude::TensorIndex::Int(-1),
        clone,
        fmt
    );
    Ok(())
}

#[test]
fn random_traits() {
    let mut rng = xiyiml::random::Rng::new(7);
    rng.normal();
    let mut fork = rng.clone();
    assert_eq!(rng.normal().to_bits(), fork.normal().to_bits());
    assert_eq!(rng.next_u64(), fork.next_u64());
    rng.next_u64();
    assert_ne!(rng.state_dict(), fork.state_dict());
    check!(xiyiml::random::Rng, xiyiml::random::Rng::new(1), clone, fmt);
    check!(
        xiyiml::random::RngState,
        xiyiml::random::Rng::new(7).state_dict(),
        clone,
        eq,
        fmt
    );
}

#[test]
fn signal_traits() {
    check!(
        xiyiml::signal::StftOptions,
        xiyiml::signal::StftOptions::new(2),
        clone,
        fmt
    );
}

#[test]
fn tensor_traits() -> Result<()> {
    let leaf = Tensor::parameter(vec![1.], vec![1])?;
    check!(
        xiyiml::tensor::DType,
        xiyiml::tensor::DType::F32,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::tensor::GradHookHandle,
        leaf.register_post_accumulate_grad_hook(|| {})?,
        clone
    );
    check!(
        xiyiml::tensor::GradientSpacing,
        xiyiml::tensor::GradientSpacing::Scalar(2.),
        clone,
        fmt
    );
    check!(
        xiyiml::tensor::QuantileInterpolation,
        xiyiml::tensor::QuantileInterpolation::Linear,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::tensor::ScatterReduction,
        xiyiml::tensor::ScatterReduction::Sum,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::tensor::Tensor,
        xiyiml::tensor::Tensor::from_slice(&[1., -2.], &[2])?,
        clone
    );
    check!(
        xiyiml::tensor::TensorIndex,
        xiyiml::tensor::TensorIndex::Int(-1),
        clone,
        fmt
    );
    check!(
        xiyiml::tensor::UniqueResult,
        xiyiml::tensor::UniqueResult {
            values: Tensor::ones(&[1])?,
            inverse: Tensor::from_i64(vec![0], [1])?,
            counts: Tensor::from_i64(vec![1], [1])?
        },
        clone,
        fmt
    );
    Ok(())
}
