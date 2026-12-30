use std::fmt::Write;
use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module},
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu, GpuEmbedding, ModelDirection};

fn signal(shape: &[usize], f: fn(f64) -> f64) -> Result<Tensor> {
    Tensor::from_f32_values(
        (1..=shape.iter().product())
            .map(|i: usize| f(i as f64) as f32)
            .collect(),
        shape.to_vec(),
    )
}
fn write_tensor(data: &mut String, name: &str, tag: &str, t: &Tensor) {
    let v = t.data();
    assert!(v.iter().all(|x| x.is_finite()), "{name} {tag}");
    writeln!(data, "{name}\t{tag}\t{:?}\t{:?}", t.shape(), v).unwrap();
}

#[path = "torch_cuda/embedding.rs"]
mod embedding_cases;

macro_rules! vector_suite {
    ($name:ident,$tensor:ty,$real:ty,$dtype:expr,$upload:ident,$tokens:ident) => {
        fn $name(gpu: &Gpu, data: &mut String) -> Result<()> {
            let signal = |shape: &[usize], func: fn(f64) -> f64| {
                Tensor::new_with_dtype(
                    (1..=shape.iter().product())
                        .map(|i: usize| func(i as f64))
                        .collect(),
                    shape.to_vec(),
                    $dtype,
                )
            };
            let make = |shape: &[usize]| gpu.$upload(&signal(shape, |i| (i * 0.5).sin() - 0.24)?);
            let seed = |shape: &[usize]| gpu.$upload(&signal(shape, |i| (i * 0.64).cos())?);
            let x = make(&[4, 3])?;
            let a = make(&[2, 4, 3])?;
            let b = seed(&[1, 2, 3])?;
            let c = seed(&[1, 4, 1])?;
            let mut dump = |name: &str, items: &[(&str, &$tensor)]| -> Result<()> {
                for &(tag, t) in items {
                    write_tensor(data, name, tag, &t.to_cpu()?);
                }
                Ok(())
            };
            for p in [0., 1., 1.5, 2., <$real>::INFINITY] {
                let y = x.pdist(p)?;
                let d = seed(y.shape())?;
                let g = x.pdist_vjp(p, &d)?;
                dump(
                    &format!("pdist {p}"),
                    &[("x", &x), ("y", &y), ("seed", &d), ("v", &g)],
                )?;
                let y = a.cdist(&b, p)?;
                let d = seed(y.shape())?;
                let (da, db) = a.cdist_vjp(&b, p, &d)?;
                dump(
                    &format!("cdist {p}"),
                    &[
                        ("x", &a),
                        ("p.b", &b),
                        ("y", &y),
                        ("seed", &d),
                        ("v", &da),
                        ("v.b", &db),
                    ],
                )?;
            }
            for p in [
                -2.,
                0.,
                1.,
                1.5,
                2.,
                <$real>::INFINITY,
                <$real>::NEG_INFINITY,
            ] {
                let y = a.normalize(p, -2, 0.25)?;
                let d = seed(y.shape())?;
                dump(
                    &format!("normalize {p}"),
                    &[
                        ("x", &a),
                        ("y", &y),
                        ("seed", &d),
                        ("v", &a.normalize_vjp(p, -2, 0.25, &d)?),
                    ],
                )?;
                let y = a.vector_norm(p, -2, false)?;
                let d = seed(y.shape())?;
                dump(
                    &format!("norm {p}"),
                    &[
                        ("x", &a),
                        ("y", &y),
                        ("seed", &d),
                        ("v", &a.vector_norm_vjp(p, -2, false, &d)?),
                    ],
                )?;
            }
            let y = a.cosine_similarity(&c, 1, 1.3)?;
            let d = seed(y.shape())?;
            let (da, db) = a.cosine_similarity_vjp(&c, 1, 1.3, &d)?;
            dump(
                "cosine",
                &[
                    ("x", &a),
                    ("p.b", &c),
                    ("y", &y),
                    ("seed", &d),
                    ("v", &da),
                    ("v.b", &db),
                ],
            )?;
            let y = a.pairwise_distance(&c, 1.5, 0.01, true)?;
            let d = seed(y.shape())?;
            let (da, db) = a.pairwise_distance_vjp(&c, 1.5, 0.01, true, &d)?;
            dump(
                "pairwise",
                &[
                    ("x", &a),
                    ("p.b", &c),
                    ("y", &y),
                    ("seed", &d),
                    ("v", &da),
                    ("v.b", &db),
                ],
            )?;
            for hard in [true, false] {
                let mut rng = gpu.rng(77);
                let mut check = Rng::new(77);
                let noise = gpu.$upload(&Tensor::new_with_dtype(
                    (0..a.numel())
                        .map(|_| -(-check.uniform().ln()).ln())
                        .collect(),
                    a.shape().to_vec(),
                    $dtype,
                )?)?;
                let sample = a.gumbel_softmax(0.83, hard, 1, &mut rng)?;
                assert_eq!(rng.state()?, check.state_dict().state);
                let d = seed(a.shape())?;
                dump(
                    &format!("gumbel {hard}"),
                    &[
                        ("x", &a),
                        ("noise", &noise),
                        ("y", sample.output()),
                        ("seed", &d),
                        ("v", &sample.vjp(&d)?),
                    ],
                )?;
            }
            let ids = gpu.$tokens(&Tensor::from_i64(vec![1, 0, 2, 1, 3, 1], vec![6])?)?;
            assert!(ids.one_hot(Some(3)).is_err());
            let one = ids.one_hot(None)?;
            dump("one_hot", &[("ids", &ids), ("y", &one)])?;
            Ok(())
        }
    };
}
vector_suite!(
    vector_cases,
    xiyiml_gpu::GpuTensor,
    f32,
    DType::F32,
    upload,
    tokens
);
vector_suite!(
    vector64_cases,
    xiyiml_gpu::GpuTensor64,
    f64,
    DType::F64,
    upload_f64,
    tokens_f64
);

fn fractional_cases(gpu: &Gpu, data: &mut String) -> Result<()> {
    let make = |shape: &[usize]| gpu.upload(&signal(shape, |i| (i * 0.5).sin() - 0.24)?);
    let seed = |shape: &[usize]| gpu.upload(&signal(shape, |i| (i * 0.64).cos())?);
    let mut dump = |name: &str, items: &[(&str, &xiyiml_gpu::GpuTensor)]| -> Result<()> {
        for &(tag, t) in items {
            write_tensor(data, name, tag, &t.to_cpu()?);
        }
        Ok(())
    };
    for rank in [2, 3] {
        let shape = if rank == 2 {
            vec![2, 2, 7, 8]
        } else {
            vec![2, 2, 6, 7, 8]
        };
        let x = make(&shape)?;
        let samples = Tensor::from_f32_values(
            (0..4 * rank)
                .map(|j| ((j * 5 + 1) % 13) as f32 / 13.)
                .collect(),
            vec![2, 2, rank],
        )?;
        let pooled = if rank == 2 {
            let layer =
                nn::FractionalMaxPool2d::new([3, 2], nn::FractionalPoolOutput::Size([3, 4]), 5)?;
            gpu.fractional_max_pool2d(&x, &layer, &samples)?
        } else {
            let layer = nn::FractionalMaxPool3d::new(
                [2, 3, 2],
                nn::FractionalPoolOutput::Size([3, 3, 4]),
                7,
            )?;
            gpu.fractional_max_pool3d(&x, &layer, &samples)?
        };
        let d = seed(pooled.output.shape())?;
        dump(
            &format!("fractional {rank}"),
            &[
                ("x", &x),
                ("noise", &gpu.upload(&samples)?),
                ("seed", &d),
                ("v", &pooled.backward(&d)?),
                ("y", &pooled.output),
                ("indices", &gpu.tokens(&pooled.indices()?)?),
            ],
        )?;
    }
    embedding_cases::single(gpu, data)?;
    Ok(())
}

// The JVP of max-pooling gathers the direction at the winning input.
// A ramp on each plane therefore exposes the actual GPU indices, without
// recomputing selections on the CPU. Both plans start at the same RNG state.
fn fractional_cases_f64(gpu: &Gpu, data: &mut String) -> Result<()> {
    fn check<M: Module + 'static>(
        gpu: &Gpu,
        data: &mut String,
        shape: &[usize],
        size: &[usize],
        seed: u64,
        layer: M,
    ) -> Result<()> {
        let rank = size.len();
        let name = format!("fractional {rank}");
        let mut rng = Rng::new(seed);
        let noise = Tensor::new(
            (0..4 * rank).map(|_| rng.uniform()).collect(),
            vec![2, 2, rank],
        )?;
        let x = Tensor::new(
            (1..=shape.iter().product())
                .map(|i: usize| (i as f64 * 0.5).sin() - 0.24)
                .collect(),
            shape.to_vec(),
        )?;
        let output = [&shape[..2], size].concat();
        let grad = Tensor::new(
            (1..=output.iter().product())
                .map(|i: usize| (i as f64 * 0.64).cos())
                .collect(),
            output,
        )?;
        let plane: usize = shape[2..].iter().product();
        let ramp = Tensor::new(
            (0..x.numel()).map(|i| (i % plane) as f64).collect(),
            shape.to_vec(),
        )?;
        let model = Device::Gpu(gpu).bind_f64(&layer)?;
        let selection = Device::Gpu(gpu).bind_f64(&layer)?;
        let v = model.vjp(&[&x], &[&grad])?;
        let indices = selection.jvp(
            &[&x],
            &ModelDirection {
                inputs: &[Some(&ramp)],
                parameters: &[],
            },
        )?;
        for (tag, t) in [
            ("x", &x),
            ("noise", &noise),
            ("seed", &grad),
            ("v", v.inputs[0].as_ref().unwrap()),
            ("y", &v.outputs[0]),
            ("indices", &indices[0]),
        ] {
            write_tensor(data, &name, tag, t);
        }
        Ok(())
    }
    let size = [3, 4];
    check(
        gpu,
        data,
        &[2, 2, 7, 8],
        &size,
        5,
        nn::FractionalMaxPool2d::new([3, 2], nn::FractionalPoolOutput::Size(size), 5)?,
    )?;
    let size = [3, 3, 4];
    check(
        gpu,
        data,
        &[2, 2, 6, 7, 8],
        &size,
        7,
        nn::FractionalMaxPool3d::new([2, 3, 2], nn::FractionalPoolOutput::Size(size), 7)?,
    )
}

// tools/check_torch_gpu_models.py feeds these exact weights and seeds to CUDA.
fn probe<M: Module + 'static>(
    gpu: &Gpu,
    data: &mut String,
    name: &str,
    m: M,
    dtype: DType,
    shape: &[usize],
) -> Result<()> {
    m.to_dtype(dtype)?;
    let signal = |shape: &[usize], f: fn(f64) -> f64| {
        Tensor::new_with_dtype(
            (1..=shape.iter().product())
                .map(|i: usize| f(i as f64))
                .collect(),
            shape.to_vec(),
            dtype,
        )
    };
    let x = match name {
        "edge logsumexp" | "edge logcumsumexp" | "edge Softmax" | "edge LogSoftmax" => {
            signal(shape, |i| if i <= 4. { 700. + i } else { -700. - i })?
        }
        _ if name.starts_with("edge ") => signal(shape, |i| {
            [0., -1., 0., 1., 2., 0., -3., 2.][i as usize - 1]
        })?,
        _ => signal(shape, |i| (i * 0.3).sin() + 0.12)?,
    };
    let runner = if dtype == DType::F64 {
        Device::Gpu(gpu).bind_f64(&m)?
    } else {
        Device::Gpu(gpu).bind(&m)?
    };
    let y = runner.predict(&x)?;
    let seed = signal(&y.shape(), |i| 0.37 * (i * 0.71).cos())?;
    let dx = signal(shape, |i| (i * 0.45).cos())?;
    let mut emit = |tag: &str, t: &Tensor| write_tensor(data, name, tag, t);
    for (tag, t) in [("x", &x), ("y", &y), ("seed", &seed), ("direction", &dx)] {
        emit(tag, t);
    }
    for (key, w) in m.named_parameters() {
        emit(&format!("p.{key}"), &w);
    }
    let v = runner.vjp(&[&x], &[&seed])?;
    let h = runner.mse_hessian_vector_product(
        &[&x],
        &ModelDirection {
            inputs: &[Some(&dx)],
            parameters: &[],
        },
        &seed,
    );
    let mut grads = vec![("v", v), ("h", h?)];
    if dtype == DType::F64 && !runner.parameter_ids().is_empty() {
        let mut directions = std::collections::HashMap::new();
        for (key, w) in m.named_parameters() {
            let dw = signal(&w.shape(), |i| 0.07 * (i * 0.83).sin())?;
            emit(&format!("d.{key}"), &dw);
            directions.insert(w.id(), dw);
        }
        let slots = runner
            .parameter_ids()
            .iter()
            .map(|id| Some(&directions[id]))
            .collect::<Vec<_>>();
        let joint = ModelDirection {
            inputs: &[Some(&dx)],
            parameters: &slots,
        };
        emit("j", &runner.jvp(&[&x], &joint)?[0]);
        grads.push((
            "mixed",
            runner.mse_hessian_vector_product(&[&x], &joint, &seed)?,
        ));
    }
    for (kind, values) in grads {
        emit(kind, values.inputs[0].as_ref().unwrap());
        for (key, w) in m.named_parameters() {
            emit(
                &format!("{kind}.{key}"),
                values.parameters[&w.id()].as_ref().unwrap(),
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn deterministic_models() -> Result<()> {
    model_suite(DType::F32)
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn deterministic_models_f64() -> Result<()> {
    model_suite(DType::F64)
}

fn model_suite(dtype: DType) -> Result<()> {
    let gpu = Gpu::new()?;
    let mut data = String::new();
    let mut rng = Rng::new(43);

    macro_rules! run {
        ($shape:expr; $($case:literal => $module:expr),+ $(,)?) => {
            $(probe(&gpu, &mut data, $case, $module,dtype, $shape).inspect_err(|e|eprintln!("{} {e}", $case))?;)+
        };
    }
    run!(&[3, 4];
        "Linear" => nn::Linear::new(4, 3, true, &mut rng)?,
        "Bilinear" => nn::Bilinear::new(4, 4, 3, true, &mut rng)?,
        "ReLU" => nn::Relu,
        "Sigmoid" => nn::Sigmoid,
        "Tanh" => nn::Tanh,
        "SiLU" => nn::Silu,
        "GELU" => nn::Gelu,
        "ReLU6" => nn::Relu6,
        "SELU" => nn::Selu,
        "Mish" => nn::Mish,
        "Softsign" => nn::Softsign,
        "Tanhshrink" => nn::Tanhshrink,
        "Hardsigmoid" => nn::Hardsigmoid,
        "Hardswish" => nn::Hardswish,
        "LogSigmoid" => nn::LogSigmoid,
        "Softmin" => nn::Softmin::new(-1),
        "Softmax" => nn::Softmax::new(1),
        "LogSoftmax" => nn::LogSoftmax{axis:-1},
        "GLU" => nn::Glu::default(),
        "CELU" => nn::Celu::new(1.)?,
        "PReLU" => nn::PRelu::new(4, 0.25)?,
        "Hardshrink" => nn::Hardshrink::new(0.5)?,
        "Softshrink" => nn::Softshrink::new(0.5)?,
        "LayerNorm" => nn::LayerNorm::new(4, 1e-5)?,
        "RMSNorm" => nn::RmsNorm::new(4, 1e-5)?,
        "BatchNorm1d" => nn::BatchNorm1d::new(4, 1e-5, 0.1)?,
    );
    run!(&[2, 4, 6];
        "GroupNorm" => nn::GroupNorm::new(2, 4, 1e-5)?,
        "InstanceNorm1d" => nn::InstanceNorm1d::new(4, 1e-5)?,
        "LPPool1d" => nn::LpPool1d::new(2., nn::PoolConfig::new([2]))?,
        "Conv1d" => nn::ConvNd::new(nn::ConvNdConfig::new(4, 6, [2]), &mut rng)?,
    );
    let mut cg = nn::ConvNdConfig::new(4, 6, [2, 2]);
    cg.groups = 2;
    let mut ct = cg.clone();
    ct.transposed = true;
    run!(&[2, 4, 4, 4];
        "Conv2d" => nn::ConvNd::new(nn::ConvNdConfig::new(4, 6, [2, 2]), &mut rng)?,
        "Conv2d groups=2" => nn::ConvNd::new(cg, &mut rng)?,
        "ConvTranspose2d groups=2" => nn::ConvNd::new(ct, &mut rng)?,
        "MaxPool2d" => nn::MaxPool2d::new([2; 2], [2; 2], [0; 2])?,
        "AvgPool2d" => nn::AvgPool2d::new([2; 2], [2; 2], [0; 2])?,
        "AdaptiveMaxPool2d" => nn::AdaptiveMaxPool2d::new([2; 2])?,
        "AdaptiveAvgPool2d" => nn::AdaptiveAvgPool2d::new([2; 2])?,
        "PixelShuffle" => nn::PixelShuffle::new(2)?,
        "ChannelShuffle" => nn::ChannelShuffle::new(2)?,
        "ZeroPad2d" => nn::ZeroPad2d::new([1; 4]),
        "Flatten" => nn::Flatten::default(),
    );
    run!(&[2, 4, 3, 3, 3];
        "Conv3d" => nn::ConvNd::new(nn::ConvNdConfig::new(4, 6, [2, 2, 2]), &mut rng)?,
    );
    let mut tc = nn::TransformerConfig::new(4, 2);
    tc.feedforward_dim = 8;
    tc.dropout = 0.;
    let rc = nn::RecurrentConfig::new(4, 5);
    let mut rd = rc.clone();
    rd.num_layers = 2;
    run!(&[2, 3, 4];
        "RNN layers=2" => nn::Rnn::new(rd.clone(), &mut rng)?,
        "GRU layers=2" => nn::Gru::new(rd.clone(), &mut rng)?,
        "LSTM layers=2" => nn::Lstm::new(rd.clone(), &mut rng)?,
    );
    rd.dropout = 0.2;
    let mut td = tc.clone();
    td.dropout = 0.1;
    let mut mha = nn::MultiheadAttention::new(4, 2, 0.1, &mut rng)?;
    let mut enc = nn::TransformerEncoderLayer::new(td.clone(), &mut rng)?;
    let mut lstm = nn::Lstm::new(rd.clone(), &mut rng)?;
    mha.eval();
    enc.eval();
    lstm.eval();
    run!(&[2, 3, 4];
        "MultiheadAttention dropout=0.1 eval" => mha,
        "TransformerEncoderLayer dropout=0.1 eval" => enc,
        "LSTM layers=2 dropout=0.2 eval" => lstm,
    );
    let lazy = nn::LazyLinear::new(3, true, 42)?;
    let _ = lazy.forward(&Tensor::full(&[3, 4], 0.5, DType::F64)?)?;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let group = nn::CpuProcessGroup::from_listener(listener, 1, std::time::Duration::from_secs(2))?;
    run!(&[3, 4];
        "LazyLinear materialized" => lazy,
        "SyncBatchNorm world=1" => nn::SyncBatchNorm::new(4, 1e-5, Some(0.1), group)?,
    );
    run!(&[2, 4, 4, 4];
        "LocalResponseNorm" => nn::LocalResponseNorm::new(3, 1e-4, 0.75, 1.)?,
        "Upsample bilinear" => nn::Upsample{output_size:vec![6, 6], mode:nn::InterpolationMode::Bilinear, align_corners:false},
        "Upsample bicubic" => nn::Upsample{output_size:vec![6, 6], mode:nn::InterpolationMode::Bicubic, align_corners:false},
        "Upsample area" => nn::Upsample{output_size:vec![2, 2], mode:nn::InterpolationMode::Area, align_corners:false},
    );

    run!(&[2, 3, 4];
        "MultiheadAttention" => nn::MultiheadAttention::new(4, 2, 0., &mut rng)?,
        "TransformerEncoderLayer" => nn::TransformerEncoderLayer::new(tc, &mut rng)?,
        "RNN" => nn::Rnn::new(rc.clone(), &mut rng)?,
        "GRU" => nn::Gru::new(rc.clone(), &mut rng)?,
        "LSTM" => nn::Lstm::new(rc, &mut rng)?,
    );
    macro_rules! lazy {
        ($shape:expr,$($op:ident => $ctor:expr),+) => {{
            let x=Tensor::full($shape,0.25,dtype)?;
            $(
                let layer=$ctor;
                layer.to_dtype(dtype)?;
                assert!(Device::Gpu(&gpu).bind(&layer).is_err());
                layer.materialize(&x)?;
                probe(&gpu,&mut data,stringify!($op),layer,dtype,$shape)?;
            )+
        }}
    }
    lazy!(&[2,3,5],LazyConv1d=>nn::LazyConv1d::new(nn::LazyConvConfig::new(4,[2]),3)?,
          LazyConvTranspose1d=>nn::LazyConvTranspose1d::new(nn::LazyConvConfig::new(4,[2]),3)?,
          LazyBatchNorm1d=>nn::LazyBatchNorm1d::new(1e-5)?,LazyInstanceNorm1d=>nn::LazyInstanceNorm1d::new(1e-5)?);
    lazy!(&[2,3,4,5],LazyConv2d=>nn::LazyConv2d::new(nn::LazyConvConfig::new(4,[2,2]),3)?,
          LazyConvTranspose2d=>nn::LazyConvTranspose2d::new(nn::LazyConvConfig::new(4,[2,2]),3)?,
          LazyBatchNorm2d=>nn::LazyBatchNorm2d::new(1e-5)?,LazyInstanceNorm2d=>nn::LazyInstanceNorm2d::new(1e-5)?);
    lazy!(&[2,3,4,3,3],LazyConv3d=>nn::LazyConv3d::new(nn::LazyConvConfig::new(4,[2,2,2]),3)?,
          LazyConvTranspose3d=>nn::LazyConvTranspose3d::new(nn::LazyConvConfig::new(4,[2,2,2]),3)?,
          LazyBatchNorm3d=>nn::LazyBatchNorm3d::new(1e-5)?,LazyInstanceNorm3d=>nn::LazyInstanceNorm3d::new(1e-5)?);
    let mut overlap = nn::PoolConfig::new([3, 2]);
    overlap.stride = vec![2, 1];
    overlap.ceil_mode = true;
    run!(&[2, 4, 4, 5];
        "LRN even" => nn::LocalResponseNorm::new(4, 0.7, 0.75, 1.2)?,
        "Lp overlap" => nn::LpPool2d::new(4., overlap)?,
    );
    run!(&[3, 4];
        "Identity" => nn::Identity,
        "Unflatten" => nn::Unflatten::new(1, vec![2, 2])?,
        "Threshold" => nn::Threshold::new(0.2, -1.)?,
        "Hardtanh" => nn::Hardtanh{min:-0.4, max:0.6},
        "LeakyReLU" => nn::LeakyRelu{negative_slope:0.1},
        "ELU" => nn::Elu{alpha:0.7},
        "Softplus" => nn::Softplus{beta:1.5, threshold:6.},
        "RNNCell" => nn::RnnCell::new(4, 5, &mut rng)?,
        "GRUCell" => nn::GruCell::new(4, 5, &mut rng)?,
        "LSTMCell" => nn::LstmCell::new(4, 5, &mut rng)?,
    );
    run!(&[2, 4, 4, 4];
        "Softmax2d" => nn::Softmax2d,
        "PixelUnshuffle" => nn::PixelUnshuffle::new(2)?,
        "Unfold" => nn::Unfold::new([2, 2]),
        "LPPool2d" => nn::LpPool2d::new(2., nn::PoolConfig::new([2; 2]))?,
        "BatchNorm2d" => nn::BatchNorm2d::new(4, 1e-5, 0.1)?,
        "InstanceNorm2d" => nn::InstanceNorm2d::new(4, 1e-5)?,
    );
    run!(&[2, 16, 9];
        "Fold" => nn::Fold::new([4, 4], [2, 2]),
    );
    run!(&[2, 3, 4, 4, 4];
        "LPPool3d" => nn::LpPool3d::new(2., nn::PoolConfig::new([2; 3]))?,
        "BatchNorm3d" => nn::BatchNorm3d::new(3, 1e-5, 0.1)?,
        "InstanceNorm3d" => nn::InstanceNorm3d::new(3, 1e-5)?,
    );
    run!(&[2, 3, 5];
        "ZeroPad1d" => nn::ZeroPad1d::new([1; 2]),
        "ReflectionPad1d" => nn::ReflectionPad1d::new([1; 2]),
        "ReplicationPad1d" => nn::ReplicationPad1d::new([1; 2]),
        "CircularPad1d" => nn::CircularPad1d::new([1; 2]),
        "ConstantPad1d" => nn::ConstantPad1d::new([1; 2], 0.4),
        "MaxPool1d" => nn::MaxPool1d::new(nn::PoolConfig::new([2; 1]))?,
        "AvgPool1d" => nn::AvgPool1d::new(nn::PoolConfig::new([2; 1]))?,
        "AdaptiveAvgPool1d" => nn::AdaptiveAvgPool1d::new([2; 1])?,
        "AdaptiveMaxPool1d" => nn::AdaptiveMaxPool1d::new([2; 1])?,
    );
    run!(&[2, 3, 5, 5];
        "ReflectionPad2d" => nn::ReflectionPad2d::new([1; 4]),
        "ReplicationPad2d" => nn::ReplicationPad2d::new([1; 4]),
        "CircularPad2d" => nn::CircularPad2d::new([1; 4]),
        "ConstantPad2d" => nn::ConstantPad2d::new([1; 4], 0.4),
    );
    run!(&[2, 3, 5, 5, 5];
        "ZeroPad3d" => nn::ZeroPad3d::new([1; 6]),
        "ReflectionPad3d" => nn::ReflectionPad3d::new([1; 6]),
        "ReplicationPad3d" => nn::ReplicationPad3d::new([1; 6]),
        "CircularPad3d" => nn::CircularPad3d::new([1; 6]),
        "ConstantPad3d" => nn::ConstantPad3d::new([1; 6], 0.4),
        "MaxPool3d" => nn::MaxPool3d::new(nn::PoolConfig::new([2; 3]))?,
        "AvgPool3d" => nn::AvgPool3d::new(nn::PoolConfig::new([2; 3]))?,
        "AdaptiveAvgPool3d" => nn::AdaptiveAvgPool3d::new([2; 3])?,
        "AdaptiveMaxPool3d" => nn::AdaptiveMaxPool3d::new([2; 3])?,
    );
    graph_cases(&gpu, &mut data, dtype)?;
    if dtype == DType::F64 {
        run!(&[2,4];
            "edge Softmax"=>nn::Softmax::new(1),
            "edge LogSoftmax"=>nn::LogSoftmax{axis:-1},
            "edge cumprod"=>nn::ForwardGraph::build(|g,x|g.cumprod(x,-1))?,
            "edge logcumsumexp"=>nn::ForwardGraph::build(|g,x|g.logcumsumexp(x,-1))?,
            "edge logsumexp"=>nn::ForwardGraph::build(|g,x|g.logsumexp(x,-1,false))?,
            "edge amax"=>nn::ForwardGraph::build(|g,x|g.amax(x,-1,false))?,
            "edge max_first"=>nn::ForwardGraph::build(|g,x|g.max_first(x,-1,false))?,
            "edge amin"=>nn::ForwardGraph::build(|g,x|g.amin(x,-1,false))?,
            "edge minimum"=>nn::ForwardGraph::build(|g,x|{let z=g.affine(x,0.,0.)?;g.minimum(x,z)})?,
            "edge maximum"=>nn::ForwardGraph::build(|g,x|{let z=g.affine(x,0.,0.)?;g.maximum(x,z)})?,
        );
    }
    if dtype == DType::F32 {
        vector_cases(&gpu, &mut data)?;
        fractional_cases(&gpu, &mut data)?;
    } else {
        vector64_cases(&gpu, &mut data)?;
        fractional_cases_f64(&gpu, &mut data)?;
        embedding_cases::double(&gpu, &mut data)?;
    }
    if let Some(path) = std::env::var_os(if dtype == DType::F64 {
        "XIYIML_CUDA_DUMP64"
    } else {
        "XIYIML_CUDA_DUMP"
    }) {
        std::fs::write(path, data).unwrap();
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn replay_advances_gumbel_stream_without_mutating_aliases() -> Result<()> {
    let gpu = Gpu::new()?;
    let input = signal(&[2, 3, 4], |i| i * 0.01)?;
    let values = gpu.upload(&input)?;
    let mut rng = gpu.rng(11);
    let mut cpu = Rng::new(11);
    assert!(values.gumbel_softmax(0., true, 1, &mut rng).is_err());
    let mut plan = gpu.bind_compute(|| {
        Ok(vec![
            values
                .gumbel_softmax(1.2, false, 1, &mut rng)?
                .output()
                .clone(),
        ])
    })?;
    assert_eq!(rng.state()?, 11);
    for _ in 0..3 {
        plan.replay()?;
        let expected = nn::functional::gumbel_softmax(&input, 1.2, false, 1, &mut cpu)?;
        assert_eq!(rng.state()?, cpu.state_dict().state);
        for (a, b) in plan
            .snapshot(0)?
            .to_cpu()?
            .data()
            .iter()
            .zip(expected.data())
        {
            assert!((a - b).abs() < 2e-6);
        }
    }
    assert_eq!(input.data(), values.to_cpu()?.data());
    Ok(())
}

fn graph_cases(gpu: &Gpu, data: &mut String, dtype: DType) -> Result<()> {
    let mut run = |name: &str, graph: nn::ForwardGraph<'static>| {
        probe(
            gpu,
            data,
            &format!("graph {name}"),
            graph,
            dtype,
            &[2, 4, 3],
        )
        .inspect_err(|e| eprintln!("{name}: {e}"))
    };
    macro_rules! unary {
        ($($name:ident),+) => {$(run(stringify!($name),nn::ForwardGraph::build(|g,x|{
            let x=g.affine(x,0.3,if stringify!($name)=="acosh"{1.5}else{0.45})?;
            g.$name(x)
        })?)?;)+};
    }
    unary!(
        square, exp, log, sqrt, rsqrt, sin, cos, abs, reciprocal, floor, ceil, round, sign, trunc,
        frac, neg, exp2, log2, log10, log1p, expm1, tan, atan, sinh, cosh, erf, asin, acos, asinh,
        acosh, atanh
    );
    macro_rules! pair {
        ($($name:ident),+) => {$(run(stringify!($name),nn::ForwardGraph::build(|g,x|{
            let m=g.mean_dim(x,1,true)?;
            let y=g.affine(m,0.2,0.6)?;
            g.$name(x,y)
        })?)?;)+};
    }
    pair!(
        add, sub, mul, div, minimum, maximum, hypot, atan2, logaddexp, logaddexp2
    );
    macro_rules! reduce {
        ($($name:ident),+) => {$(run(stringify!($name),nn::ForwardGraph::build(|g,x|g.$name(x,-2,false))?)?;)+};
    }
    reduce!(
        sum_dim, mean_dim, amax, amin, max_first, min_first, logsumexp
    );
    run(
        "var",
        nn::ForwardGraph::build(|g, x| g.var_dim(x, 1, 1, false))?,
    )?;
    run(
        "std",
        nn::ForwardGraph::build(|g, x| g.std_dim(x, 1, 0, true))?,
    )?;
    run("cumsum", nn::ForwardGraph::build(|g, x| g.cumsum(x, 1))?)?;
    run(
        "matmul",
        nn::ForwardGraph::build(|g, x| {
            let b = g.transpose(x, 1, 2)?;
            g.matmul(x, b)
        })?,
    )?;
    run("cumprod", nn::ForwardGraph::build(|g, x| g.cumprod(x, 1))?)?;
    run(
        "logcumsumexp",
        nn::ForwardGraph::build(|g, x| g.logcumsumexp(x, 1))?,
    )?;
    run("flip", nn::ForwardGraph::build(|g, x| g.flip(x, &[0, -1]))?)?;
    run(
        "roll",
        nn::ForwardGraph::build(|g, x| g.roll(x, &[2, -1], &[1, 2]))?,
    )?;
    run(
        "rot90",
        nn::ForwardGraph::build(|g, x| g.rot90(x, -1, [1, 2]))?,
    )?;
    run(
        "repeat",
        nn::ForwardGraph::build(|g, x| g.repeat(x, &[2, 1, 2]))?,
    )?;
    run("tile", nn::ForwardGraph::build(|g, x| g.tile(x, &[2, 1]))?)?;
    run(
        "repeat_interleave",
        nn::ForwardGraph::build(|g, x| g.repeat_interleave(x, 3, Some(1)))?,
    )?;
    run("diff", nn::ForwardGraph::build(|g, x| g.diff(x, 2, -2))?)?;
    run("tril", nn::ForwardGraph::build(|g, x| g.tril(x, 1))?)?;
    run("triu", nn::ForwardGraph::build(|g, x| g.triu(x, -1))?)?;
    run(
        "diagonal",
        nn::ForwardGraph::build(|g, x| g.diagonal(x, 1, 0, 2))?,
    )?;
    run(
        "diag_embed",
        nn::ForwardGraph::build(|g, x| g.diag_embed(x, -1, -1, 1))?,
    )?;
    for (name, loss) in [
        ("mae", nn::RegressionLoss::Mae),
        ("smooth", nn::RegressionLoss::SmoothL1(0.5)),
        ("huber", nn::RegressionLoss::Huber(0.6)),
    ] {
        run(
            name,
            nn::ForwardGraph::build(|g, x| {
                let target = g.affine(x, 0.1, 0.25)?;
                g.regression_loss(x, target, loss)
            })?,
        )?;
    }
    Ok(())
}
