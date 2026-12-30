use super::*;
use xiyiml_gpu::{GpuCableTensor64, GpuEmbedding64, GpuTensor};

// Run identical CUDA probes with native storage, reductions, and table
// updates in each precision.
macro_rules! embedding_cases {
    ($name:ident, $dtype:expr, $table:ty, $device:ty, $upload:ident, $tokens:ident) => {
        pub(super) fn $name(gpu: &Gpu, data: &mut String) -> Result<()> {
            let ids = gpu.$tokens(&Tensor::from_i64(vec![1, 0, 2, 1, 3, 1], [6])?)?;
            let signal = |shape: &[usize], f: fn(f64) -> f64| {
                gpu.$upload(&Tensor::new_with_dtype(
                    (1..=shape.iter().product())
                        .map(|i: usize| f(i as f64))
                        .collect(),
                    shape.to_vec(),
                    $dtype,
                )?)
            };
            let make = |shape: &[usize]| signal(shape, |i| (i * 0.5).sin() - 0.24);
            let seed = |shape: &[usize]| signal(shape, |i| (i * 0.64).cos());
            let mut dump = |name: &str, items: &[(&str, &$device)]| -> Result<()> {
                for &(tag, t) in items {
                    write_tensor(data, name, tag, &t.to_cpu()?);
                }
                Ok(())
            };
            for power in [
                0.,
                -1.,
                1.,
                1.5,
                2.,
                3.,
                4.,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ] {
                let layer = nn::Embedding::new(5, 4, &mut Rng::new(16))?
                    .padding_idx(0)?
                    .scale_grad_by_freq(true)
                    .max_norm(0.18, power)?;
                layer.to_dtype($dtype)?;
                let op = <$table>::from_cpu(gpu, &layer)?;
                let before = gpu.$upload(&layer.weight)?;
                let y = op.forward(&ids)?;
                let d = seed(y.shape())?;
                dump(
                    &format!("embedding {power}"),
                    &[
                        ("x", &before),
                        ("ids", &ids),
                        ("seed", &d),
                        ("y", &y),
                        ("v", &op.weight_grad(&ids, &d)?),
                        ("updated", op.weight()),
                    ],
                )?;
            }
            for mode in [
                nn::EmbeddingBagMode::Sum,
                nn::EmbeddingBagMode::Mean,
                nn::EmbeddingBagMode::Max,
            ] {
                let layer = nn::EmbeddingBag::new(4, 3, mode, &mut Rng::new(8))?
                    .padding_idx(0)?
                    .include_last_offset(true);
                layer.to_dtype($dtype)?;
                let op = <$table>::from_bag(gpu, &layer)?;
                let offsets = op.bag_offsets(&[0, 2, 2, 6, 6], 6)?;
                let w = make(&[6])?;
                let samples = (mode == nn::EmbeddingBagMode::Sum).then_some(&w);
                let y = op.forward_bags(&ids, Some(&offsets), samples)?;
                let d = seed(y.shape())?;
                let (dw, ds) = op.bag_grad(&ids, Some(&offsets), samples, &d)?;
                let name = format!("bag {mode:?}");
                dump(
                    &name,
                    &[
                        ("x", op.weight()),
                        ("ids", &ids),
                        ("seed", &d),
                        ("y", &y),
                        ("v", &dw),
                    ],
                )?;
                if let Some(ds) = ds {
                    dump(&name, &[("p.b", &w), ("v.b", &ds)])?;
                }
            }
            Ok(())
        }
    };
}
embedding_cases!(single, DType::F32, GpuEmbedding, GpuTensor, upload, tokens);
embedding_cases!(
    double,
    DType::F64,
    GpuEmbedding64,
    GpuCableTensor64,
    upload_f64,
    tokens_f64
);
