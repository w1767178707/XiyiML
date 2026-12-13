use xiyiml::{Result, Tensor, nn, random::Rng};

fn group() -> Result<nn::CpuProcessGroup> {
    nn::CpuProcessGroup::from_listener(
        std::net::TcpListener::bind(("127.0.0.1", 0))?,
        1,
        std::time::Duration::from_secs(5),
    )
}

#[test]
fn spatial_traits() -> Result<()> {
    let mut rng = Rng::new(7);
    check!(
        xiyiml::nn::AdaptiveAvgPool1d,
        nn::AdaptiveAvgPool1d::new([1; 1])?,
        fmt
    );
    check!(
        xiyiml::nn::AdaptiveAvgPool2d,
        nn::AdaptiveAvgPool2d::new([1; 2])?,
        fmt
    );
    check!(
        xiyiml::nn::AdaptiveAvgPool3d,
        nn::AdaptiveAvgPool3d::new([1; 3])?,
        fmt
    );
    check!(
        xiyiml::nn::AdaptiveMaxPool1d,
        nn::AdaptiveMaxPool1d::new([1; 1])?,
        fmt
    );
    check!(
        xiyiml::nn::AdaptiveMaxPool2d,
        nn::AdaptiveMaxPool2d::new([1; 2])?,
        fmt
    );
    check!(
        xiyiml::nn::AdaptiveMaxPool3d,
        nn::AdaptiveMaxPool3d::new([1; 3])?,
        fmt
    );
    check!(
        xiyiml::nn::AdaptivePoolNd,
        nn::AdaptivePoolNd::new([1; 2], true)?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::AvgPool1d,
        nn::AvgPool1d::new(nn::PoolConfig::new([1; 1]))?,
        fmt
    );
    check!(
        xiyiml::nn::AvgPool2d,
        nn::AvgPool2d::new([1; 2], [1; 2], [0; 2])?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::AvgPool3d,
        nn::AvgPool3d::new(nn::PoolConfig::new([1; 3]))?,
        fmt
    );
    check!(
        xiyiml::nn::CircularPad => <_>,
        nn::CircularPad::new([0; 2]),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::ConfiguredConv => <_>,
        nn::ConfiguredConv::new(2, 2, [1; 2], Default::default(), true, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::ConfiguredConvOptions => <_>,
        nn::ConfiguredConvOptions::<2>::default(),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::ConstantPad => <_>,
        nn::ConstantPad::new([0; 2], 0.5),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::Conv2d,
        nn::Conv2d::new(Default::default(), &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::Conv2dConfig,
        nn::Conv2dConfig::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::ConvNd,
        nn::ConvNd::new(nn::ConvNdConfig::new(2, 2, [1; 2]), &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::ConvNdConfig,
        nn::ConvNdConfig::new(2, 2, [1; 2]),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::ConvPadding => <_>,
        nn::ConvPadding::<2>::Explicit([[1, 0], [0, 1]]),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::ConvPaddingMode,
        nn::ConvPaddingMode::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::ConvTranspose1d,
        nn::ConvTranspose1d::new(nn::ConvNdConfig::new(2, 2, [1; 1]), &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::ConvTranspose2d,
        nn::ConvTranspose2d::new(nn::ConvNdConfig::new(2, 2, [1; 2]), &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::ConvTranspose3d,
        nn::ConvTranspose3d::new(nn::ConvNdConfig::new(2, 2, [1; 3]), &mut rng)?,
        fmt
    );
    check!(xiyiml::nn::Fold, nn::Fold::new([2, 2], [1, 1]), clone, fmt);
    check!(
        xiyiml::nn::FractionalMaxPool2d,
        nn::FractionalMaxPool2d::new([1; 2], nn::FractionalPoolOutput::Size([1; 2]), 1)?,
        fmt
    );
    check!(
        xiyiml::nn::FractionalMaxPool3d,
        nn::FractionalMaxPool3d::new([1; 3], nn::FractionalPoolOutput::Size([1; 3]), 1)?,
        fmt
    );
    check!(
        xiyiml::nn::FractionalPoolOutput => <_>,
        nn::FractionalPoolOutput::Size([1, 1]),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::GridPaddingMode,
        nn::GridPaddingMode::Zeros,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::LazyConv1d,
        nn::LazyConv1d::new(nn::LazyConvConfig::new(2, [1; 1]), 1)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyConv2d,
        nn::LazyConv2d::new(nn::LazyConvConfig::new(2, [1; 2]), 1)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyConv3d,
        nn::LazyConv3d::new(nn::LazyConvConfig::new(2, [1; 3]), 1)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyConvConfig => <_>,
        nn::LazyConvConfig::new(2, [1, 1]),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::LazyConvTranspose1d,
        nn::LazyConvTranspose1d::new(nn::LazyConvConfig::new(2, [1; 1]), 1)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyConvTranspose2d,
        nn::LazyConvTranspose2d::new(nn::LazyConvConfig::new(2, [1; 2]), 1)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyConvTranspose3d,
        nn::LazyConvTranspose3d::new(nn::LazyConvConfig::new(2, [1; 3]), 1)?,
        fmt
    );
    check!(
        xiyiml::nn::LpPool1d,
        nn::LpPool1d::new(2., nn::PoolConfig::new([1; 1]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::LpPool2d,
        nn::LpPool2d::new(2., nn::PoolConfig::new([1; 2]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::LpPool3d,
        nn::LpPool3d::new(2., nn::PoolConfig::new([1; 3]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::LpPoolNd,
        nn::LpPoolNd::new(2., nn::PoolConfig::new([1; 2]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::MaxPool1d,
        nn::MaxPool1d::new(nn::PoolConfig::new([1; 1]))?,
        fmt
    );
    check!(
        xiyiml::nn::MaxPool2d,
        nn::MaxPool2d::new([1; 2], [1; 2], [0; 2])?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::MaxPool3d,
        nn::MaxPool3d::new(nn::PoolConfig::new([1; 3]))?,
        fmt
    );
    check!(
        xiyiml::nn::PaddingMode,
        nn::PaddingMode::Constant(1.),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::PaddingSide,
        nn::PaddingSide::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::PoolConfig,
        nn::PoolConfig::new([1; 2]),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::PoolNd,
        nn::PoolNd::max(nn::PoolConfig::new([2, 2]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::ReflectionPad => <_>,
        nn::ReflectionPad::new([0; 2]),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::ReplicationPad => <_>,
        nn::ReplicationPad::new([0; 2]),
        clone,
        fmt
    );
    check!(xiyiml::nn::Unfold, nn::Unfold::new([1; 2]), clone, fmt);
    check!(
        xiyiml::nn::Upsample,
        nn::Upsample {
            output_size: vec![3],
            mode: nn::InterpolationMode::Nearest,
            align_corners: false
        },
        clone,
        fmt
    );
    check!(
        xiyiml::nn::UpsamplingBilinear2d,
        nn::UpsamplingBilinear2d::new([1; 2]),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::UpsamplingNearest2d,
        nn::UpsamplingNearest2d::new([1; 2]),
        clone,
        fmt
    );
    check!(xiyiml::nn::ZeroPad => <_>, nn::ZeroPad::new([0; 2]), clone, fmt);
    check!(
        xiyiml::nn::functional::ConvOptions => <_>,
        nn::functional::ConvOptions::<2>::default(),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::functional::ConvTransposeOptions => <_>,
        nn::functional::ConvTransposeOptions::<2>::default(),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn layer_construction_traits() -> Result<()> {
    let mut rng = Rng::new(7);
    check!(
        xiyiml::nn::AdaptiveLogSoftmaxConfig,
        nn::AdaptiveLogSoftmaxConfig {
            in_features: 2,
            n_classes: 4,
            cutoffs: vec![2],
            div_value: 1.,
            head_bias: true
        },
        clone,
        fmt
    );
    check!(
        xiyiml::nn::AdaptiveLogSoftmaxOutput,
        nn::AdaptiveLogSoftmaxOutput {
            output: Tensor::zeros(&[1])?,
            loss: Tensor::zeros(&[])?
        },
        fmt
    );
    check!(
        xiyiml::nn::AdaptiveLogSoftmaxWithLoss,
        nn::AdaptiveLogSoftmaxWithLoss::new(8, 4, &[2], &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::Bilinear,
        nn::Bilinear::new(2, 2, 2, true, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::ChannelShuffle,
        nn::ChannelShuffle::new(1)?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::Embedding,
        nn::Embedding::new(2, 2, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::EmbeddingBag,
        nn::EmbeddingBag::new(2, 2, nn::EmbeddingBagMode::Sum, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::EvalFusionKind,
        nn::EvalFusionKind::Conv2dBatchNorm2d,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::FusedEvalPair,
        nn::FusedEvalPair {
            affine: "conv".into(),
            batch_norm: "norm".into(),
            kind: nn::EvalFusionKind::Conv2dBatchNorm2d
        },
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::GridSampleMode,
        nn::GridSampleMode::Bilinear,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::InterpolationMode,
        nn::InterpolationMode::Area,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::Linear,
        nn::Linear::new(2, 2, true, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::LinearCrossEntropyConfig,
        nn::LinearCrossEntropyConfig {
            in_features: 2,
            num_classes: 3,
            out_features: vec![],
            bias: true,
            options: Default::default()
        },
        clone,
        fmt
    );
    check!(
        xiyiml::nn::LinearCrossEntropyLoss,
        nn::LinearCrossEntropyLoss::new(2, 2, true, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::LinearRelu,
        nn::LinearRelu {
            linear: nn::Linear::new(2, 2, true, &mut rng)?
        },
        fmt
    );
    check!(
        xiyiml::nn::LogSoftmax,
        nn::LogSoftmax { axis: -1 },
        clone,
        fmt
    );
    check!(
        xiyiml::nn::MaxUnpool1d,
        nn::MaxUnpool1d::new(nn::PoolConfig::new([1; 1]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::MaxUnpool2d,
        nn::MaxUnpool2d::new(nn::PoolConfig::new([1; 2]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::MaxUnpool3d,
        nn::MaxUnpool3d::new(nn::PoolConfig::new([1; 3]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::MaxUnpoolNd,
        nn::MaxUnpoolNd::new(nn::PoolConfig::new([1; 2]))?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::ModuleInfo,
        nn::ModuleInfo {
            path: "linear".into(),
            type_name: "Linear",
            training: true,
            parameters: Default::default()
        },
        clone,
        eq,
        fmt
    );
    check!(xiyiml::nn::PRelu, nn::PRelu::new(2, 0.25)?, fmt);
    check!(
        xiyiml::nn::PixelShuffle,
        nn::PixelShuffle::new(2)?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::PixelUnshuffle,
        nn::PixelUnshuffle::new(2)?,
        clone,
        fmt
    );
    check!(xiyiml::nn::RRelu, nn::RRelu::new(0.1, 0.3, 1)?, fmt);
    check!(
        xiyiml::nn::Residual => <_>,
        nn::Residual {
            branch: nn::Identity
        },
        fmt
    );
    check!(xiyiml::nn::Softmax, nn::Softmax::new(2), clone, fmt);
    check!(xiyiml::nn::Softmin, nn::Softmin::new(1), clone, fmt);
    check!(xiyiml::nn::SwiGlu, nn::SwiGlu::new(2, 2, 2, &mut rng)?, fmt);
    check!(
        xiyiml::nn::Threshold,
        nn::Threshold::new(0.5, 0.5)?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::Unflatten,
        nn::Unflatten::new(1, vec![1, 2])?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::detection::BoxFormat,
        nn::detection::BoxFormat::Xyxy,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::init::FanMode,
        nn::init::FanMode::FanIn,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::init::Nonlinearity,
        nn::init::Nonlinearity::Linear,
        clone,
        fmt
    );
    Ok(())
}

#[test]
fn normalization_traits() -> Result<()> {
    check!(
        xiyiml::nn::AlphaDropout,
        nn::AlphaDropout::new(0.25, 1)?,
        fmt
    );
    check!(
        xiyiml::nn::BatchNorm1d,
        nn::BatchNorm1d::new(2, 1e-5, 0.1)?,
        fmt
    );
    check!(
        xiyiml::nn::BatchNorm2d,
        nn::BatchNorm2d::new(2, 1e-5, 0.1)?,
        fmt
    );
    check!(
        xiyiml::nn::BatchNorm3d,
        nn::BatchNorm3d::new(2, 1e-5, 0.1)?,
        fmt
    );
    check!(
        xiyiml::nn::ChannelDropout,
        nn::ChannelDropout::new(0.25, 1)?,
        fmt
    );
    check!(xiyiml::nn::Dropout, nn::Dropout::new(0.25, 1)?, fmt);
    check!(
        xiyiml::nn::FeatureAlphaDropout,
        nn::FeatureAlphaDropout::new(0.25, 1)?,
        fmt
    );
    check!(xiyiml::nn::GroupNorm, nn::GroupNorm::new(1, 2, 1e-5)?, fmt);
    check!(
        xiyiml::nn::InstanceNorm,
        *nn::InstanceNorm2d::new(2, 1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::InstanceNorm1d,
        nn::InstanceNorm1d::new(2, 1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::InstanceNorm2d,
        nn::InstanceNorm2d::new(2, 1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::InstanceNorm3d,
        nn::InstanceNorm3d::new(2, 1e-5)?,
        fmt
    );
    check!(xiyiml::nn::LayerNorm, nn::LayerNorm::new(2, 1e-5)?, fmt);
    check!(
        xiyiml::nn::LazyBatchNorm1d,
        nn::LazyBatchNorm1d::new(1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyBatchNorm2d,
        nn::LazyBatchNorm2d::new(1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyBatchNorm3d,
        nn::LazyBatchNorm3d::new(1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyBatchNormConfig,
        nn::LazyBatchNormConfig::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::LazyInstanceNorm1d,
        nn::LazyInstanceNorm1d::new(1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyInstanceNorm2d,
        nn::LazyInstanceNorm2d::new(1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyInstanceNorm3d,
        nn::LazyInstanceNorm3d::new(1e-5)?,
        fmt
    );
    check!(
        xiyiml::nn::LazyInstanceNormConfig,
        nn::LazyInstanceNormConfig::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::LazyLinear,
        nn::LazyLinear::new(2, true, 1)?,
        fmt
    );
    check!(
        xiyiml::nn::LocalResponseNorm,
        nn::LocalResponseNorm::new(2, 0.5, 0.5, 1.)?,
        clone,
        fmt
    );
    check!(xiyiml::nn::RmsNorm, nn::RmsNorm::new(2, 1e-5)?, fmt);
    check!(
        xiyiml::nn::SyncBatchNorm,
        nn::SyncBatchNorm::new(2, 1e-5, Some(0.1), group()?)?,
        fmt
    );
    check!(
        xiyiml::nn::functional::ChannelNormOptions,
        nn::functional::ChannelNormOptions::default(),
        clone,
        fmt
    );
    Ok(())
}

#[test]
fn sequence_traits() -> Result<()> {
    let mut rng = Rng::new(7);
    check!(
        xiyiml::nn::AttentionForward => <'_>,
        nn::AttentionForward::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::AttentionOptions,
        nn::AttentionOptions::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::AttentionWeights,
        nn::AttentionWeights::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::Gru,
        nn::Gru::new(nn::RecurrentConfig::new(2, 2), &mut rng)?,
        fmt
    );
    check!(xiyiml::nn::GruCell, nn::GruCell::new(2, 2, &mut rng)?, fmt);
    check!(
        xiyiml::nn::KvCache,
        nn::KvCache::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::KvCacheState,
        nn::KvCacheState {
            key: None,
            value: None,
            max_len: Some(4)
        },
        clone,
        fmt
    );
    check!(
        xiyiml::nn::Lstm,
        nn::Lstm::new(nn::RecurrentConfig::new(2, 2), &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::LstmCell,
        nn::LstmCell::new(2, 2, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::MultiheadAttention,
        nn::MultiheadAttention::new(2, 1, 0., &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::MultiheadAttentionConfig,
        nn::MultiheadAttentionConfig::new(2, 1),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::PackedSequence,
        nn::PackedSequence::new(Tensor::ones(&[3, 1])?, vec![2, 1], None, None)?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::RaggedBatch,
        nn::RaggedBatch::new(Tensor::ones(&[3, 2])?, vec![0, 1, 3])?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::RecurrentConfig,
        nn::RecurrentConfig::new(2, 2),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::Rnn,
        nn::Rnn::new(nn::RecurrentConfig::new(2, 2), &mut rng)?,
        fmt
    );
    check!(xiyiml::nn::RnnCell, nn::RnnCell::new(2, 2, &mut rng)?, fmt);
    check!(
        xiyiml::nn::RnnNonlinearity,
        nn::RnnNonlinearity::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::RnnOptions,
        nn::RnnOptions::default(),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::Transformer,
        nn::Transformer::new(nn::TransformerConfig::new(2, 1), 1, 1, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::TransformerActivation,
        nn::TransformerActivation::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::TransformerCache,
        nn::TransformerCache::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::TransformerConfig,
        nn::TransformerConfig::new(2, 1),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::TransformerDecoder,
        nn::TransformerDecoder::new(nn::TransformerConfig::new(2, 1), 1, true, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::TransformerDecoderLayer,
        nn::TransformerDecoderLayer::new(nn::TransformerConfig::new(2, 1), &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::TransformerEncoder,
        nn::TransformerEncoder::new(nn::TransformerConfig::new(2, 1), 1, true, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::TransformerEncoderLayer,
        nn::TransformerEncoderLayer::new(nn::TransformerConfig::new(2, 1), &mut rng)?,
        fmt
    );
    Ok(())
}

#[test]
fn layer_defaults_traits() {
    check!(
        xiyiml::nn::BceLoss,
        nn::BceLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::BceWithLogitsLoss,
        nn::BceWithLogitsLoss::default(),
        clone,
        default,
        fmt
    );
    check!(xiyiml::nn::Celu, nn::Celu::default(), clone, fmt);
    check!(
        xiyiml::nn::CosineEmbeddingLoss,
        nn::CosineEmbeddingLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::CosineSimilarity,
        nn::CosineSimilarity::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::CrossEntropyLoss,
        nn::CrossEntropyLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::CtcLoss,
        nn::CtcLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::DecoderMasks => <'_>,
        nn::DecoderMasks::default(),
        clone,
        default,
        fmt
    );
    check!(xiyiml::nn::Elu, nn::Elu::default(), clone, fmt);
    check!(
        xiyiml::nn::EmbeddingBagMode,
        nn::EmbeddingBagMode::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(xiyiml::nn::Flatten, nn::Flatten::default(), clone, fmt);
    check!(
        xiyiml::nn::GaussianNllLoss,
        nn::GaussianNllLoss::default(),
        clone,
        fmt
    );
    check!(xiyiml::nn::Gelu, nn::Gelu, clone, default, fmt);
    check!(xiyiml::nn::GeluTanh, nn::GeluTanh, clone, default, fmt);
    check!(xiyiml::nn::Glu, nn::Glu::default(), clone, fmt);
    check!(
        xiyiml::nn::Hardshrink,
        nn::Hardshrink::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::Hardsigmoid,
        nn::Hardsigmoid,
        clone,
        default,
        fmt
    );
    check!(xiyiml::nn::Hardswish, nn::Hardswish, clone, default, fmt);
    check!(xiyiml::nn::Hardtanh, nn::Hardtanh::default(), clone, fmt);
    check!(
        xiyiml::nn::HingeEmbeddingLoss,
        nn::HingeEmbeddingLoss::default(),
        clone,
        fmt
    );
    check!(xiyiml::nn::HuberLoss, nn::HuberLoss::default(), clone, fmt);
    check!(xiyiml::nn::Identity, nn::Identity, clone, default, fmt);
    check!(
        xiyiml::nn::IncompatibleKeys,
        nn::IncompatibleKeys::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::KlDivLoss,
        nn::KlDivLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::L1Loss,
        nn::L1Loss::default(),
        clone,
        default,
        fmt
    );
    check!(xiyiml::nn::LeakyRelu, nn::LeakyRelu::default(), clone, fmt);
    check!(xiyiml::nn::LogSigmoid, nn::LogSigmoid, clone, default, fmt);
    check!(
        xiyiml::nn::MarginRankingLoss,
        nn::MarginRankingLoss::default(),
        clone,
        default,
        fmt
    );
    check!(xiyiml::nn::Mish, nn::Mish, clone, default, fmt);
    check!(xiyiml::nn::ModuleDict, nn::ModuleDict::default(), fmt);
    check!(xiyiml::nn::ModuleList, nn::ModuleList::default(), fmt);
    check!(
        xiyiml::nn::MseLoss,
        nn::MseLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::MultiLabelMarginLoss,
        nn::MultiLabelMarginLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::MultiLabelSoftMarginLoss,
        nn::MultiLabelSoftMarginLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::MultiMarginLoss,
        nn::MultiMarginLoss::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::NllLoss,
        nn::NllLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::PairwiseDistance,
        nn::PairwiseDistance::default(),
        clone,
        fmt
    );
    check!(xiyiml::nn::ParameterDict, nn::ParameterDict::default(), fmt);
    check!(xiyiml::nn::ParameterList, nn::ParameterList::default(), fmt);
    check!(
        xiyiml::nn::ParameterSummary,
        nn::ParameterSummary::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::PoissonNllLoss,
        nn::PoissonNllLoss::default(),
        clone,
        fmt
    );
    check!(xiyiml::nn::Relu, nn::Relu, clone, default, fmt);
    check!(xiyiml::nn::Relu6, nn::Relu6, clone, default, fmt);
    check!(
        xiyiml::nn::SdpaBackend,
        nn::SdpaBackend::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(xiyiml::nn::Selu, nn::Selu, clone, default, fmt);
    check!(xiyiml::nn::Sequential, nn::Sequential::default(), fmt);
    check!(
        xiyiml::nn::SequentialFusionConfig,
        nn::SequentialFusionConfig::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::SequentialFusionReport,
        nn::SequentialFusionReport::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(xiyiml::nn::Sigmoid, nn::Sigmoid, clone, default, fmt);
    check!(xiyiml::nn::Silu, nn::Silu, clone, default, fmt);
    check!(
        xiyiml::nn::SmoothL1Loss,
        nn::SmoothL1Loss::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::SoftMarginLoss,
        nn::SoftMarginLoss::default(),
        clone,
        default,
        fmt
    );
    check!(xiyiml::nn::Softmax2d, nn::Softmax2d, clone, default, fmt);
    check!(xiyiml::nn::Softplus, nn::Softplus::default(), clone, fmt);
    check!(
        xiyiml::nn::Softshrink,
        nn::Softshrink::default(),
        clone,
        fmt
    );
    check!(xiyiml::nn::Softsign, nn::Softsign, clone, default, fmt);
    check!(xiyiml::nn::Tanh, nn::Tanh, clone, default, fmt);
    check!(xiyiml::nn::Tanhshrink, nn::Tanhshrink, clone, default, fmt);
    check!(
        xiyiml::nn::TripletMarginLoss,
        nn::TripletMarginLoss::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::TripletMarginWithDistanceLoss => <'_>,
        nn::TripletMarginWithDistanceLoss::default(),
        clone,
        default
    );
}

#[test]
fn distributed_traits() -> Result<()> {
    let mut rng = Rng::new(7);
    check!(xiyiml::nn::CpuProcessGroup, group()?, clone, fmt);
    check!(
        xiyiml::nn::DistributedDataParallel => <_>,
        nn::DistributedDataParallel::new(nn::Linear::new(2, 2, false, &mut rng)?, group()?)?,
        fmt
    );
    Ok(())
}

#[test]
fn functional_options_traits() -> Result<()> {
    let mut rng = Rng::new(7);
    let scales = [nn::functional::Scale::tensor(0.5)];
    check!(
        xiyiml::nn::functional::EmbeddingBagOptions,
        nn::functional::EmbeddingBagOptions::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::functional::EmbeddingOptions,
        nn::functional::EmbeddingOptions::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::functional::LowPrecisionFormat,
        nn::functional::LowPrecisionFormat::E4M3Fn,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::functional::RotaryLayout,
        nn::functional::RotaryLayout::Interleaved,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::functional::Scale => <'_>,
        nn::functional::Scale::tensor(0.5),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::functional::ScaleValues => <'_>,
        nn::functional::ScaleValues::Scalar(0.5),
        clone,
        fmt
    );
    check!(
        xiyiml::nn::functional::ScaledOperand => <'_>,
        nn::functional::ScaledOperand::new(
            &[0x38; 4],
            &[2, 2],
            nn::functional::LowPrecisionFormat::E4M3Fn,
            &scales
        )?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::functional::ScalingType,
        nn::functional::ScalingType::TensorWise,
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::functional::SwizzleType,
        nn::functional::SwizzleType::default(),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::CayleyOrthogonal,
        nn::parametrize::CayleyOrthogonal,
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::ParametrizedLinear,
        nn::parametrize::ParametrizedLinear::from_linear(nn::Linear::new(2, 2, true, &mut rng)?)?,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::ParametrizedTensor,
        nn::parametrize::ParametrizedTensor::new(Tensor::parameter(vec![1., 2.], vec![2])?)?,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::Positive,
        nn::parametrize::Positive::new(0.5)?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::PruningMask,
        nn::parametrize::PruningMask::new(Tensor::from_slice(&[1., 0.], &[2])?)?,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::SpectralNorm,
        nn::parametrize::SpectralNorm::new(&Tensor::ones(&[2, 2])?, 0, 1, 1e-12, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::Symmetric,
        nn::parametrize::Symmetric,
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::UnitNorm,
        nn::parametrize::UnitNorm::new(1, 1e-5)?,
        clone,
        fmt
    );
    check!(
        xiyiml::nn::parametrize::WeightNorm,
        nn::parametrize::WeightNorm::new(&Tensor::ones(&[2, 2])?, Some(0))?,
        fmt
    );
    Ok(())
}
