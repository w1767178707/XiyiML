//! Main-thread QAT training from safe parallel CPU prefetch, then INT8 inference.
use std::sync::Arc;
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    data::{
        BatchConfig, OwnedTensorDataset, ParallelDataLoader, ParallelLoaderConfig, TensorDataset,
    },
    loss,
    nn::{Linear, Module},
    no_grad,
    optim::{Adam, Optimizer},
    quantization::{QatLinear, QuantizedLinear},
    random::Rng,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(52);
    let mut features = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..64 {
        let x = [
            rng.normal() * 0.5,
            rng.normal() * 0.5,
            rng.normal() * 0.5,
            rng.normal() * 0.5,
        ];
        features.extend(x);
        targets.extend([
            0.8 * x[0] - 0.6 * x[1] + 0.2 * x[2] + 0.3 * x[3] + 0.1,
            -0.3 * x[0] + 0.7 * x[1] - 0.4 * x[2] + 0.1 * x[3] - 0.2,
        ]);
    }
    let dataset = TensorDataset::new(
        Tensor::new_with_dtype(features, vec![64, 4], DType::F32)?,
        Tensor::new_with_dtype(targets, vec![64, 2], DType::F32)?,
    )?;
    let owned = Arc::new(OwnedTensorDataset::from_dataset(&dataset)?);
    let model = QatLinear::new(4, 2, true, &mut rng)?;
    model.to_dtype(DType::F32)?;
    let mut optimizer = Adam::new(model.parameters(), 0.02)?;
    no_grad(|| model.forward(dataset.inputs()))?;
    for epoch in 0..80 {
        let loader = ParallelDataLoader::new(
            owned.clone(),
            BatchConfig {
                batch_size: 8,
                shuffle: true,
                seed: 42 + epoch,
                drop_last: false,
            },
            ParallelLoaderConfig {
                workers: 2,
                prefetch_factor: 2,
            },
        )?;
        for batch in loader {
            let batch = batch?;
            optimizer.zero_grad();
            loss::mse(&model.forward(&batch.inputs)?, &batch.targets)?.backward()?;
            optimizer.step()?;
        }
    }
    model.freeze_observers()?;
    let fake = no_grad(|| model.forward(dataset.inputs()))?;
    let quantized = model.convert()?;
    let prediction = no_grad(|| quantized.forward(dataset.inputs()))?;
    let mse = loss::mse(&prediction, dataset.targets())?.item()?;
    let max_error = prediction
        .data()
        .iter()
        .zip(fake.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(mse < 0.001, "QAT regression MSE={mse}");
    assert!(
        max_error < 2e-6,
        "fake/int8 prediction difference={max_error}"
    );
    println!("Two-worker QAT: MSE={mse:.3e}; fake/int8 max error={max_error:.2e}");
    println!(
        "Weight payload: {} floating bytes -> {} packed bytes (metadata excluded)",
        model.float_layer().weight.numel() * size_of::<f32>(),
        quantized.weight_storage_bytes()
    );

    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_model("artifacts/quantized-linear.safetensors", &quantized)?;
    checkpoint::save_training_checkpoint("artifacts/qat-training.safetensors", &model, &optimizer)?;
    let placeholder = Linear::new(4, 2, true, &mut Rng::new(99))?;
    placeholder.to_dtype(DType::F32)?;
    let restored = QuantizedLinear::from_linear(&placeholder)?;
    checkpoint::load_model("artifacts/quantized-linear.safetensors", &restored)?;
    assert_eq!(
        no_grad(|| restored.forward(dataset.inputs()))?.data(),
        prediction.data()
    );
    println!("Packed inference model and floating QAT checkpoint saved and verified.");
    Ok(())
}
