use std::{fs, path::PathBuf};
use xiyiml::{Result, Tensor};

fn distinct<T: std::fmt::Debug + PartialEq>(first: T, second: T) -> T {
    assert_ne!(first, second);
    first
}

macro_rules! change_field {
    ($value:expr, $field:ident, $different:expr) => {{
        let original = $value;
        let mut modified = $value;
        assert_eq!(original, modified);
        modified.$field = $different;
        distinct(original, modified)
    }};
}

struct Temp(PathBuf);
impl Temp {
    fn new(label: &str) -> std::io::Result<Self> {
        for attempt in 0u64.. {
            let path = std::env::temp_dir().join(format!(
                "xiyiml-contract-{label}-{}-{attempt}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        unreachable!()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pcm_wave() -> Vec<u8> {
    let mut wave = b"RIFF".to_vec();
    wave.extend(38u32.to_le_bytes());
    wave.extend(b"WAVEfmt ");
    wave.extend(16u32.to_le_bytes());
    wave.extend(1u16.to_le_bytes());
    wave.extend(1u16.to_le_bytes());
    wave.extend(8000u32.to_le_bytes());
    wave.extend(16000u32.to_le_bytes());
    wave.extend(2u16.to_le_bytes());
    wave.extend(16u16.to_le_bytes());
    wave.extend(b"data");
    wave.extend(2u32.to_le_bytes());
    wave.extend(123i16.to_le_bytes());
    wave
}

#[derive(Debug)]
struct StateProbe;
impl xiyiml::nn::Module for StateProbe {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        Ok(input.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &xiyiml::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        check!(xiyiml::func::FunctionalState => <'_>, state.child("probe"), fmt);
        self.forward(input)
    }
}

#[test]
fn data_values() -> Result<()> {
    use xiyiml::data::*;
    let values = Tensor::from_slice(&[1., 2.], &[2, 1])?;
    let dataset = TensorDataset::new(values.clone(), values.clone())?;
    let sample = dataset.get(0)?;
    let loader = DataLoader::new(&dataset, BatchConfig::default())?;
    let owned = std::sync::Arc::new(OwnedTensorDataset::from_tensors(&values, &values)?);
    let parallel = ParallelDataLoader::new(
        owned.clone(),
        BatchConfig::default(),
        ParallelLoaderConfig::default(),
    )?;
    check!(
        xiyiml::data::Batch,
        Batch {
            inputs: values.clone(),
            targets: values.clone(),
            indices: vec![0, 1]
        },
        clone,
        fmt
    );
    check!(
        xiyiml::data::BatchConfig,
        BatchConfig::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::data::BatchSampler => <_>,
        BatchSampler::new(SequentialSampler, 1, false)?,
        clone,
        fmt
    );
    check!(xiyiml::data::ChainDataset => <'_>, ChainDataset::new(vec![]), fmt);
    check!(
        xiyiml::data::ConcatDataset => <'_>,
        ConcatDataset::new(vec![&dataset])?,
        fmt
    );
    check!(xiyiml::data::DataLoader => <'_, _, _>, loader, fmt);
    check!(
        xiyiml::data::DataLoaderState,
        change_field!(loader.state_dict(), position, 1),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::data::DistributedSampler,
        DistributedSampler::new(2, 0, true, 42, false)?,
        clone,
        fmt
    );
    check!(
        xiyiml::data::OwnedSample,
        distinct(
            OwnedSample::from_sample(&sample)?,
            OwnedSample::from_sample(&dataset.get(1)?)?
        ),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::data::OwnedTensor,
        distinct(
            OwnedTensor::from_tensor(&values)?,
            OwnedTensor::from_tensor(&Tensor::zeros(&[2, 1])?)?
        ),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::data::OwnedTensorDataset,
        owned.as_ref().clone(),
        clone,
        fmt
    );
    check!(xiyiml::data::ParallelDataLoader => <_, _>, parallel, fmt);
    check!(
        xiyiml::data::ParallelDataLoaderState,
        change_field!(parallel.state_dict(), seed, 19),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::data::ParallelLoaderConfig,
        ParallelLoaderConfig::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::data::RandomSampler,
        RandomSampler::default(),
        clone,
        default,
        fmt
    );
    check!(xiyiml::data::Sample, sample, clone, fmt);
    check!(
        xiyiml::data::SequentialSampler,
        SequentialSampler,
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::data::StackCollate,
        StackCollate,
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::data::StackDataset => <'_>,
        StackDataset::new(vec![&dataset])?,
        fmt
    );
    check!(xiyiml::data::Subset => <'_, _>, Subset::new(&dataset, vec![1])?, fmt);
    check!(
        xiyiml::data::SubsetRandomSampler,
        SubsetRandomSampler::new(vec![1]),
        clone,
        fmt
    );
    check!(xiyiml::data::TensorDataset, dataset, clone, fmt);
    check!(
        xiyiml::data::WeightedRandomSampler,
        WeightedRandomSampler::new(vec![1., 2.], 2, true)?,
        clone,
        fmt
    );
    check!(
        xiyiml::data::OwnedTensorData,
        distinct(
            OwnedTensorData::F16(vec![0x3c00]),
            OwnedTensorData::F16(vec![0x4000])
        ),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn distributions_values() -> Result<()> {
    use xiyiml::distributions::*;
    let one = Tensor::scalar(1.);
    let zero = Tensor::scalar(0.);
    let probability = Tensor::scalar(0.25);
    let categories = Tensor::from_slice(&[0.25, 0.75], &[2])?;
    check!(
        xiyiml::distributions::AffineTransform,
        AffineTransform::new(&zero, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Bernoulli,
        Bernoulli::from_probs(&probability)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Beta,
        Beta::new(&one, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Binomial,
        Binomial::from_probs(&one, &probability)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Categorical,
        Categorical::from_probs(&categories)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Cauchy,
        Cauchy::new(&zero, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::ComposeTransform,
        ComposeTransform::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::distributions::Dirichlet,
        Dirichlet::new(&categories)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::ExpTransform,
        ExpTransform,
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::distributions::Exponential,
        Exponential::new(&one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Gamma,
        Gamma::new(&one, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Geometric,
        Geometric::from_probs(&probability)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Gumbel,
        Gumbel::new(&zero, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::HalfCauchy,
        HalfCauchy::new(&one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::HalfNormal,
        HalfNormal::new(&one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Independent => <_>,
        Independent::new(Normal::new(&categories, &one)?, 1)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Kumaraswamy,
        Kumaraswamy::new(&one, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Laplace,
        Laplace::new(&zero, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::LogNormal,
        LogNormal::new(&zero, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::LowRankMultivariateNormal,
        LowRankMultivariateNormal::new(
            &categories,
            &Tensor::zeros(&[2, 1])?,
            &Tensor::ones(&[2])?
        )?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::MixtureSameFamily => <_>,
        MixtureSameFamily::new(
            Categorical::from_probs(&categories)?,
            Normal::new(&categories, &one)?
        )?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::MultivariateNormal,
        MultivariateNormal::new(&categories, &Tensor::eye(2, xiyiml::DType::F64)?)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::NegativeBinomial,
        NegativeBinomial::from_probs(&one, &probability)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Normal,
        Normal::new(&zero, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::OneHotCategorical,
        OneHotCategorical::from_probs(&categories)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Poisson,
        Poisson::new(&one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::PowerTransform,
        PowerTransform::new(2.)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::SigmoidTransform,
        SigmoidTransform,
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::distributions::SoftplusTransform,
        SoftplusTransform,
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::distributions::TanhTransform,
        TanhTransform,
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::distributions::TransformedDistribution => <_>,
        TransformedDistribution::new(
            Normal::new(&zero, &one)?,
            vec![std::rc::Rc::new(ExpTransform)]
        )?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Uniform,
        Uniform::new(&zero, &one)?,
        clone,
        fmt
    );
    check!(
        xiyiml::distributions::Weibull,
        Weibull::new(&one, &one)?,
        clone,
        fmt
    );
    Ok(())
}

#[test]
fn func_values() -> Result<()> {
    use xiyiml::func::*;
    let inputs = [Tensor::scalar(2.)];
    let square = |xs: &[Tensor]| Ok(vec![xs[0].square()?]);
    let layer = xiyiml::nn::Linear::new(1, 1, true, &mut xiyiml::random::Rng::new(1))?;
    assert_eq!(
        functional_call(&StateProbe, &Default::default(), &inputs[0], true)?.data(),
        [2.]
    );
    check!(
        xiyiml::func::FunctionalCallOutput,
        FunctionalCallOutput {
            output: inputs[0].clone(),
            buffers: Default::default(),
            rng_states: Vec::new()
        },
        fmt
    );
    check!(
        xiyiml::func::GradOptions,
        GradOptions::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::func::Linearization,
        linearize(square, &inputs)?.1,
        fmt
    );
    check!(
        xiyiml::func::StackedModuleState,
        stack_module_state(&[&layer, &layer])?,
        fmt
    );
    check!(xiyiml::func::Vjp, vjp(square, &inputs)?.1, fmt);
    check!(
        xiyiml::func::UnusedInput,
        distinct(UnusedInput::Zero, UnusedInput::Error),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::func::VmapRandomness,
        distinct(VmapRandomness::Error, VmapRandomness::Same),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn linalg_values() -> Result<()> {
    use xiyiml::linalg::*;
    let matrix = Tensor::from_slice(&[3., 1., 1., 2.], &[2, 2])?;
    check!(xiyiml::linalg::GeqrfResult, geqrf(&matrix)?, clone, fmt);
    check!(
        xiyiml::linalg::LinalgExResult,
        inv_ex(&matrix, true)?,
        clone,
        fmt
    );
    check!(
        xiyiml::linalg::LstsqResult,
        lstsq(&matrix, &matrix, None)?,
        fmt
    );
    check!(xiyiml::linalg::LuDecomposition, lu(&matrix)?, clone, fmt);
    check!(
        xiyiml::linalg::LuFactorization,
        lu_factor(&matrix)?,
        clone,
        fmt
    );
    check!(
        xiyiml::linalg::LuFactorizationEx,
        lu_factor_ex(&matrix, true)?,
        clone,
        fmt
    );
    check!(
        xiyiml::linalg::MatrixNorm,
        distinct(MatrixNorm::Frobenius, MatrixNorm::Nuclear),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn quantization_values() -> Result<()> {
    use xiyiml::nn::{ConvNd, ConvNdConfig, Linear};
    use xiyiml::quantization::*;
    let mut rng = xiyiml::random::Rng::new(42);
    let linear = Linear::new(2, 1, true, &mut rng)?;
    let config = ConvNdConfig::new(1, 1, [1]);
    let conv = ConvNd::new(config.clone(), &mut rng)?;
    let observer = || MinMaxObserver::new(QuantizedDType::I8, QuantizationScheme::Symmetric);
    let params = QuantizationParams::per_tensor(0.25, 0, QuantizedDType::I8)?;
    check!(
        xiyiml::quantization::ConvertedLinear,
        change_field!(
            ConvertedLinear {
                path: "0".into(),
                floating_weight_bytes: 8,
                packed_weight_bytes: 2
            },
            path,
            "projection".into()
        ),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::quantization::DynamicLinearConfig,
        DynamicLinearConfig::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::quantization::DynamicQuantizationReport,
        change_field!(
            DynamicQuantizationReport::default(),
            preserved,
            vec!["encoder".into()]
        ),
        clone,
        default,
        eq,
        fmt
    );
    check!(
        xiyiml::quantization::FakeQuantize,
        FakeQuantize::new(observer()?)?,
        fmt
    );
    check!(xiyiml::quantization::MinMaxObserver, observer()?, fmt);
    check!(
        xiyiml::quantization::QatConvNd,
        QatConvNd::new(config, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::quantization::QatLinear,
        QatLinear::new(2, 1, true, &mut rng)?,
        fmt
    );
    check!(
        xiyiml::quantization::QuantizationParams,
        change_field!(params.clone(), scales, vec![0.5]),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::quantization::QuantizedConvNd,
        QuantizedConvNd::from_conv(&conv)?,
        fmt
    );
    check!(
        xiyiml::quantization::QuantizedLinear,
        QuantizedLinear::from_linear(&linear)?,
        fmt
    );
    check!(
        xiyiml::quantization::QuantizedLinearRelu,
        QuantizedLinearRelu::from_linear(&linear)?,
        fmt
    );
    check!(
        xiyiml::quantization::QuantizedTensor,
        QuantizedTensor::quantize(&Tensor::scalar(1.), params.clone())?,
        clone,
        fmt
    );
    check!(
        xiyiml::quantization::ActivationQuantization,
        ActivationQuantization::Static(params.clone()),
        clone,
        fmt
    );
    check!(
        xiyiml::quantization::QuantizationScheme,
        distinct(QuantizationScheme::Affine, QuantizationScheme::Symmetric),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::quantization::QuantizedDType,
        distinct(QuantizedDType::I8, QuantizedDType::U8),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn safetensors_values() -> Result<()> {
    use xiyiml::safetensors::*;
    let temp = Temp::new("safetensors")?;
    let path = temp.0.join("weights.safetensors");
    let weights = SafeTensors::new(
        [
            ("weight".into(), Tensor::scalar(2.)),
            ("bias".into(), Tensor::zeros(&[2])?),
        ],
        Default::default(),
    )?;
    save(&path, &weights)?;
    let safe = SafeTensorFile::open(path)?;
    check!(xiyiml::safetensors::SafeTensorFile, safe, fmt);
    check!(
        xiyiml::safetensors::SafeTensorLimits,
        SafeTensorLimits::default(),
        clone,
        fmt
    );
    check!(
        xiyiml::safetensors::SafeTensors,
        SafeTensors::default(),
        clone,
        default,
        fmt
    );
    check!(
        xiyiml::safetensors::TensorInfo,
        distinct(
            safe.tensors()["weight"].clone(),
            safe.tensors()["bias"].clone()
        ),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn sparse_values() -> Result<()> {
    use xiyiml::sparse::*;
    let coo = CooTensor::new(
        vec![vec![0], vec![1]],
        Tensor::from_slice(&[2.], &[1])?,
        [2, 2],
    )?;
    let embedding = SparseEmbedding::new(2, 2, &mut xiyiml::random::Rng::new(42))?;
    let optimizer = SparseAdam::new(&embedding, 0.01)?;
    check!(
        xiyiml::sparse::BscMatrix,
        BscMatrix::from_coo(&coo, [1, 1])?,
        clone,
        fmt
    );
    check!(
        xiyiml::sparse::BsrMatrix,
        BsrMatrix::from_coo(&coo, [1, 1])?,
        clone,
        fmt
    );
    check!(xiyiml::sparse::CooTensor, coo, clone, fmt);
    check!(xiyiml::sparse::CscMatrix, coo.to_csc()?, clone, fmt);
    check!(xiyiml::sparse::CsrMatrix, coo.to_csr()?, clone, fmt);
    check!(
        xiyiml::sparse::RowSparseGradient,
        RowSparseGradient::new(vec![1], Tensor::from_slice(&[1., 2.], &[1, 2])?, [2, 2])?,
        clone,
        fmt
    );
    check!(xiyiml::sparse::SparseAdam, optimizer, fmt);
    check!(
        xiyiml::sparse::SparseAdamConfig,
        change_field!(SparseAdamConfig::default(), maximize, true),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::sparse::SparseAdamRowState,
        change_field!(
            SparseAdamRowState {
                first: vec![0.1, 0.2],
                second: vec![0.01, 0.04]
            },
            second,
            vec![3., 4.]
        ),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::sparse::SparseAdamState,
        change_field!(optimizer.state_dict(), step, 1),
        clone,
        eq,
        fmt
    );
    check!(xiyiml::sparse::SparseEmbedding, embedding, clone, fmt);
    Ok(())
}

#[test]
fn datasets_values() -> Result<()> {
    use xiyiml::datasets::*;
    check!(
        xiyiml::datasets::ImageDataset,
        fashion_mnist_sample(Split::Test)?,
        fmt
    );
    check!(
        xiyiml::datasets::Split,
        distinct(Split::Train, Split::Test),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn datasets_archive_values() -> Result<()> {
    use xiyiml::datasets::archive::*;
    let temp = Temp::new("array")?;
    let path = temp.0.join("samples.xds");
    let mut sample = vec![b'A'];
    sample.extend(7u64.to_le_bytes());
    sample.extend(b"float32");
    sample.extend(1u64.to_le_bytes());
    sample.extend(1u64.to_le_bytes());
    sample.extend(4u64.to_le_bytes());
    let mut archive = b"XIYIDAT1".to_vec();
    for value in [0.5f32, -0.25] {
        archive.extend((sample.len() as u64 + 4).to_le_bytes());
        archive.extend_from_slice(&sample);
        archive.extend(value.to_le_bytes());
    }
    archive.extend(0u64.to_le_bytes());
    fs::write(&path, archive)?;
    let mut rows = open(path)?;
    let mut next_array = || -> Result<Array> {
        match rows.next().expect("two samples")? {
            Value::Array(array) => Ok(array),
            _ => panic!("expected an array"),
        }
    };
    let array = distinct(next_array()?, next_array()?);
    check!(xiyiml::datasets::archive::Array, array, eq, fmt);
    check!(
        xiyiml::datasets::archive::Value,
        distinct(Value::Integer(9), Value::Integer(10)),
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn datasets_audio_values() -> Result<()> {
    use xiyiml::datasets::{Split, audio::*};
    let temp = Temp::new("audio")?;
    let root = &temp.0;
    for dir in [
        "yesno",
        "tts/1/2",
        "mix_clean",
        "test/track",
        "configurations",
    ] {
        fs::create_dir_all(root.join(dir))?;
    }
    let wave = pcm_wave();
    fs::write(root.join("yesno/0_0_1_1_0_1_0_1.wav"), &wave)?;
    fs::write(root.join("tts/1/2/1_2_000001_000001.wav"), &wave)?;
    fs::write(root.join("mix_clean/test.wav"), &wave)?;
    fs::write(
        root.join("configurations/test_ch_log.txt"),
        "header\np1_001.wav\tmic\t3\n",
    )?;
    fs::write(
        root.join("pairs.txt"),
        "1 id10006/video/1.wav id10006/video/2.wav\n",
    )?;
    let yes = yesno(root.join("yesno"))?;
    check!(
        xiyiml::datasets::audio::ArcticTranscript,
        change_field!(
            ArcticTranscript {
                utterance_id: "arctic_a0001".into(),
                transcript: "Hello".into()
            },
            transcript,
            "Goodbye".into()
        ),
        eq,
        fmt
    );
    check!(xiyiml::datasets::audio::AudioDataset => <_>, yes, fmt);
    check!(
        xiyiml::datasets::audio::CmuDictionary,
        CmuDictionary {
            entries: vec![("WORD".into(), vec!["W".into()])],
            symbols: vec!["W".into()]
        },
        fmt
    );
    check!(
        xiyiml::datasets::audio::DrRecording,
        DrRecording {
            speaker: "p1".into(),
            utterance: "001".into(),
            source: "mic".into(),
            channel: 3,
            clean: root.join("clean.wav"),
            recorded: root.join("recorded.wav")
        },
        fmt
    );
    check!(
        xiyiml::datasets::audio::DrVctk,
        dr_vctk(root, Split::Test)?,
        fmt
    );
    check!(
        xiyiml::datasets::audio::Emotion,
        Emotion {
            speaker: "p1".into(),
            utterance: "s1".into(),
            label: "neu".into()
        },
        fmt
    );
    check!(
        xiyiml::datasets::audio::FluentCommand,
        FluentCommand {
            file_id: "a".into(),
            speaker: "1".into(),
            transcript: "turn on the lamp".into(),
            action: "activate".into(),
            object: "lamp".into(),
            location: "kitchen".into()
        },
        fmt
    );
    check!(
        xiyiml::datasets::audio::LibriMixDataset,
        libri_mix(root, 2, 8000, MixTask::SeparateClean)?,
        fmt
    );
    check!(
        xiyiml::datasets::audio::LibriTtsDataset,
        libri_tts(root.join("tts"))?,
        fmt
    );
    check!(
        xiyiml::datasets::audio::LibriTtsItem,
        LibriTtsItem {
            speaker_id: 1,
            chapter_id: 2,
            utterance_id: "1_2_000001_000001".into()
        },
        fmt
    );
    check!(
        xiyiml::datasets::audio::Musdb,
        musdb_hq(root, MusdbSplit::Test, &[])?,
        fmt
    );
    check!(
        xiyiml::datasets::audio::QuesstItem,
        QuesstItem {
            utterance: "utterance".into(),
            language: "czech".into()
        },
        fmt
    );
    check!(
        xiyiml::datasets::audio::SpeechCommand,
        change_field!(
            SpeechCommand {
                label: "yes".into(),
                speaker_id: "one".into(),
                utterance_number: 2
            },
            label,
            "no".into()
        ),
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::audio::TranscriptPair,
        change_field!(
            TranscriptPair {
                transcript: "Hello!".into(),
                normalized_transcript: "hello".into()
            },
            normalized_transcript,
            "another transcript".into()
        ),
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::audio::VoxPair,
        VoxPair {
            same_speaker: true,
            first_id: "a".into(),
            second_id: "b".into(),
            second_path: root.join("b.wav")
        },
        fmt
    );
    check!(
        xiyiml::datasets::audio::VoxRecording,
        VoxRecording {
            speaker_id: 6,
            file_id: "id10006-video-1".into()
        },
        fmt
    );
    check!(
        xiyiml::datasets::audio::VoxVerification,
        voxceleb1_verification(root, root.join("pairs.txt"))?,
        fmt
    );
    check!(xiyiml::datasets::audio::Waveform, yes.get(0)?.0, fmt);
    check!(
        xiyiml::datasets::audio::DialogKind,
        DialogKind::All,
        clone,
        fmt
    );
    check!(
        xiyiml::datasets::audio::MixTask,
        distinct(MixTask::SeparateClean, MixTask::SeparateNoisy),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::audio::MusdbSplit,
        MusdbSplit::TrainAll,
        clone,
        fmt
    );
    check!(
        xiyiml::datasets::audio::QuesstSet,
        QuesstSet::Documents,
        clone,
        fmt
    );
    check!(
        xiyiml::datasets::audio::SpeechSplit,
        distinct(SpeechSplit::All, SpeechSplit::Training),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn datasets_cnndm_values() -> Result<()> {
    use xiyiml::datasets::cnndm::*;
    check!(
        xiyiml::datasets::cnndm::Story,
        change_field!(
            Story {
                article: "A record high.".into(),
                highlights: "Record high".into()
            },
            article,
            "Another story".into()
        ),
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn datasets_glue_values() -> Result<()> {
    use xiyiml::datasets::glue::*;
    check!(
        xiyiml::datasets::glue::Record,
        change_field!(
            Record {
                id: Some("row-1".into()),
                sentence: "a sentence".into(),
                pair: None,
                target: Some(Target::Class(1))
            },
            sentence,
            "A different sentence".into()
        ),
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::glue::Target,
        distinct(Target::Class(1), Target::Class(2)),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::glue::Targets,
        distinct(Targets::Labeled, Targets::Unlabeled),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::glue::Task,
        distinct(Task::CoLA, Task::MNLI),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn datasets_squad_values() -> Result<()> {
    use xiyiml::datasets::squad::*;
    check!(
        xiyiml::datasets::squad::Answer,
        change_field!(
            Answer {
                text: "Oslo".into(),
                answer_start: 0
            },
            answer_start,
            3
        ),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::squad::Question,
        Question {
            title: "City".into(),
            context: "Oslo is a city.".into(),
            id: "q1".into(),
            question: "Name the city".into(),
            answers: vec![Answer {
                text: "Oslo".into(),
                answer_start: 0
            }],
            is_impossible: false,
            plausible_answers: Vec::new()
        },
        clone,
        fmt
    );
    Ok(())
}

#[test]
fn datasets_text_values() -> Result<()> {
    use xiyiml::datasets::text::*;
    check!(
        xiyiml::datasets::text::LabeledText,
        change_field!(
            LabeledText {
                label: 1,
                text: "a sample".into()
            },
            label,
            2
        ),
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::text::Classification,
        distinct(Classification::AgNews, Classification::Dbpedia),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::text::CorpusSplit,
        distinct(CorpusSplit::Train, CorpusSplit::Valid),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::text::LanguageModel,
        distinct(LanguageModel::WikiText2, LanguageModel::WikiText103),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::text::Multi30kSource,
        distinct(Multi30kSource::German, Multi30kSource::English),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn datasets_vision_values() -> Result<()> {
    use xiyiml::datasets::{Split, vision::*};
    let temp = Temp::new("vision")?;
    let root = &temp.0;
    fs::create_dir(root.join("data"))?;
    fs::write(root.join("FlyingChairs_train_val.txt"), "1\n")?;
    let mut frame = b"P6\n1 1\n255\n".to_vec();
    frame.extend([5, 6, 7]);
    for file in ["data/00001_img1.ppm", "data/00001_img2.ppm"] {
        fs::write(root.join(file), &frame)?;
    }
    let mut flow = b"PIEH".to_vec();
    flow.extend(1i32.to_le_bytes());
    flow.extend(1i32.to_le_bytes());
    flow.extend(0.5f32.to_le_bytes());
    flow.extend(1f32.to_le_bytes());
    fs::write(root.join("data/00001_flow.flo"), flow)?;
    let chairs = flying_chairs(root, ChairsSplit::Training)?;
    let header = b"{'shape': (20, 1, 64, 64), 'descr': '|u1', 'fortran_order': False, }\n";
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend((header.len() as u16).to_le_bytes());
    bytes.extend(header);
    bytes.resize(bytes.len() + 20 * 4096, 0);
    fs::write(root.join("sequence.npy"), bytes)?;
    let mut bmp = vec![0; 54 + 4096];
    bmp[..2].copy_from_slice(b"BM");
    for (offset, word) in [(10, 54u32), (14, 40), (18, 64), (22, 64)] {
        bmp[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
    bmp[26] = 1;
    bmp[28] = 8;
    fs::write(root.join("patches0000.bmp"), bmp)?;
    fs::write(root.join("info.txt"), "7 0\n")?;
    fs::write(root.join("m50_100000_100000_0.txt"), "0 7 0 0 7 0\n")?;
    let mut images = [2051u32, 1, 28, 28]
        .into_iter()
        .flat_map(u32::to_be_bytes)
        .collect::<Vec<_>>();
    images.resize(16 + 784, 0);
    fs::write(root.join("t10k-images-idx3-ubyte"), images)?;
    let mut labels = [2049u32, 1]
        .into_iter()
        .flat_map(u32::to_be_bytes)
        .collect::<Vec<_>>();
    labels.push(3);
    fs::write(root.join("t10k-labels-idx1-ubyte"), labels)?;
    check!(
        xiyiml::datasets::vision::FerRecord,
        FerRecord {
            image: Tensor::zeros(&[1, 48, 48])?,
            emotion: Some(2)
        },
        fmt
    );
    check!(xiyiml::datasets::vision::FlowPair, chairs.get(0)?, fmt);
    check!(xiyiml::datasets::vision::FlyingChairs, chairs, fmt);
    check!(
        xiyiml::datasets::vision::MovingMnist,
        moving_mnist(root.join("sequence.npy"), None, 10)?,
        fmt
    );
    check!(xiyiml::datasets::vision::PhotoTour, photo_tour(root)?, fmt);
    check!(
        xiyiml::datasets::vision::VisionDataset,
        mnist(root, MnistKind::Mnist, Split::Test)?,
        fmt
    );
    check!(
        xiyiml::datasets::vision::ChairsSplit,
        distinct(ChairsSplit::Training, ChairsSplit::Validation),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::vision::Cifar100Target,
        Cifar100Target::Fine,
        clone,
        fmt
    );
    check!(
        xiyiml::datasets::vision::EmnistSplit,
        EmnistSplit::ByClass,
        clone,
        fmt
    );
    check!(
        xiyiml::datasets::vision::MnistKind,
        MnistKind::Mnist,
        clone,
        fmt
    );
    check!(
        xiyiml::datasets::vision::QmnistSplit,
        QmnistSplit::Train,
        clone,
        fmt
    );
    check!(
        xiyiml::datasets::vision::QmnistTarget,
        QmnistTarget::Class,
        clone,
        fmt
    );
    check!(
        xiyiml::datasets::vision::Stl10Split,
        distinct(Stl10Split::Train, Stl10Split::Test),
        clone,
        eq,
        fmt
    );
    Ok(())
}

#[test]
fn datasets_text_iwslt_values() -> Result<()> {
    use xiyiml::datasets::text::iwslt::*;
    check!(
        xiyiml::datasets::text::iwslt::Edition,
        distinct(Edition::Iwslt2016, Edition::Iwslt2017),
        clone,
        eq,
        fmt
    );
    check!(
        xiyiml::datasets::text::iwslt::Set,
        distinct(Set::Train, Set::Dev2010),
        clone,
        eq,
        fmt
    );
    Ok(())
}
