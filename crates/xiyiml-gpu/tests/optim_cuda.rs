//! Recreate the CUDA traces with python -B tools/generate_gpu_optimizer.py.
use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module, Relu, Sequential},
    optim::AdamConfig,
    random::Rng,
};
use xiyiml_gpu::{
    Gpu, GpuTensor, Target,
    losses::{ClassOptions, ClassTargets, cross_entropy},
};

fn reference(name: &str) -> Vec<f64> {
    include_str!("fixtures/optim_cuda.tsv")
        .lines()
        .find_map(|line| {
            let (key, row) = line.split_once('\t')?;
            (name == key).then(|| row.split('\t').map(|v| v.parse().unwrap()).collect())
        })
        .unwrap_or_else(|| panic!("missing CUDA row {name}"))
}

fn network() -> Result<Sequential> {
    let mut rng = Rng::new(123);
    let model = Sequential::new()
        .add(Linear::new(3, 4, true, &mut rng)?)
        .add(Relu)
        .add(Linear::new(4, 2, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let initial = reference("initial");
    let mut values = initial.as_slice();
    for p in model.parameters() {
        let (w, rest) = values.split_at(p.numel());
        p.assign(w)?;
        values = rest;
    }
    assert!(values.is_empty());
    Ok(model)
}

struct Batch {
    x: GpuTensor,
    y: xiyiml_gpu::GpuLabels,
    labels: ClassTargets,
    lr: f64,
}

fn batch(gpu: &Gpu, i: usize) -> Result<Batch> {
    let data = reference(&format!("batch{i}"));
    let n = data[1] as usize;
    let y = data[2..2 + n]
        .iter()
        .map(|&v| v as usize)
        .collect::<Vec<_>>();
    let ids = y.iter().map(|&v| v as i64).collect::<Vec<_>>();
    let x = Tensor::new_with_dtype(data[2 + n..].to_vec(), [n, 3], DType::F32)?;
    Ok(Batch {
        x: gpu.upload(&x)?,
        y: gpu.class_labels(&y)?,
        labels: ClassTargets::new(gpu, &ids, 2, None)?,
        lr: data[0],
    })
}

fn compare(
    name: &str,
    custom: bool,
    step: usize,
    loss: &GpuTensor,
    model: &Sequential,
) -> Result<()> {
    let row = format!("{name}{step}");
    let expected = reference(&row);
    let mut actual = vec![loss.to_cpu()?.item()?];
    for p in model.parameters() {
        actual.extend(p.data());
    }
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5 * (1. + b.abs()),
            "{row} custom={custom} [0=loss,1..=weights] {i}: GPU {a}, CUDA {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn optimizers_match_pytorch_cuda_after_every_update() -> Result<()> {
    let gpu = Gpu::new()?;
    let batches = (0..4).map(|i| batch(&gpu, i)).collect::<Result<Vec<_>>>()?;
    for name in ["sgd", "adam", "adamw", "amsgrad"] {
        for custom in [false, true] {
            let host = network()?;
            let mut model = gpu.accelerate(&host)?;
            let finish =
                |i: usize, before, loss: GpuTensor, model: &xiyiml_gpu::Accelerated<'_>| {
                    let stats = gpu.transfer_stats().since(before);
                    assert_eq!(
                        (stats.downloaded_bytes, stats.waits, stats.submissions),
                        (0, 0, 1)
                    );
                    model.sync_to_cpu()?;
                    compare(name, custom, i, &loss, &host)
                };
            if name == "sgd" {
                for (i, batch) in batches.iter().enumerate() {
                    let before = gpu.transfer_stats();
                    let loss = if custom {
                        model.step_with_loss(&[&batch.x], batch.lr as f32, |out| {
                            cross_entropy(&out[0], &batch.labels, &ClassOptions::default())
                        })?
                    } else {
                        model.step(&batch.x, Target::Resident(&batch.y), batch.lr as f32)?
                    };
                    finish(i, before, loss, &model)?;
                }
            } else {
                let mut opt = model.adam(AdamConfig {
                    learning_rate: batches[0].lr,
                    beta1: 0.8,
                    beta2: 0.75,
                    epsilon: 1e-6,
                    weight_decay: 0.06,
                    decoupled_weight_decay: name == "adamw",
                    amsgrad: name == "amsgrad",
                })?;
                for (i, batch) in batches.iter().enumerate() {
                    opt.set_learning_rate(batch.lr)?;
                    let before = gpu.transfer_stats();
                    let loss = if custom {
                        opt.step_with_loss(&[&batch.x], |out| {
                            cross_entropy(&out[0], &batch.labels, &ClassOptions::default())
                        })?
                    } else {
                        opt.step(&batch.x, Target::Resident(&batch.y))?
                    };
                    assert_eq!(opt.steps(), i as u64 + 1);
                    finish(i, before, loss, opt.model())?;
                }
            }
        }
    }
    Ok(())
}
