//! Replayable CPU training, standard weights and chunked classifier research.
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};
use xiyiml::{
    DType, Result, Tensor,
    amp::{AutocastConfig, GradScaler},
    checkpoint,
    data::{
        BatchConfig, Collate, Dataset, IterableDataset, OwnedTensorDataset, ParallelLoaderConfig,
        Sample, StackCollate,
    },
    loss::{self, LinearCrossEntropyOptions, TripletDistanceOptions},
    nn::{
        ChannelShuffle, FractionalMaxPool2d, FractionalPoolOutput, Linear,
        LinearCrossEntropyConfig, LinearCrossEntropyLoss, Module,
    },
    optim::{Adam, Optimizer},
    random::Rng,
    safetensors,
    train::{
        self, BatchSourceState, FitOptions, MapBatchSource, ParallelBatchSource,
        ReplayableIterableSource, TrainConfig, TrainerAmp, TrainingCallback, TrainingControl,
        TrainingEvent, TrainingEventKind, TrainingState,
    },
};

#[derive(Debug)]
struct Generated;
impl Dataset for Generated {
    fn len(&self) -> usize {
        65
    }
    fn get(&self, index: usize) -> Result<Sample> {
        let x: Vec<_> = (0..3)
            .map(|column| ((index * 17 + column * 29) % 101) as f64 / 50.0 - 1.0)
            .collect();
        let target = 0.8 * x[0] - 0.4 * x[1] + 0.3 * x[2] - 0.1;
        Ok(Sample {
            input: Tensor::new_with_dtype(x, vec![3], DType::F32)?,
            target: Tensor::new_with_dtype(vec![target], vec![1], DType::F32)?,
        })
    }
}
impl IterableDataset for Generated {
    fn iter(&self) -> Box<dyn Iterator<Item = Result<Sample>> + '_> {
        Box::new((0..self.len()).map(|i| self.get(i)))
    }
}
#[derive(Debug)]
struct Interrupt {
    path: PathBuf,
}
impl TrainingCallback for Interrupt {
    fn call(
        &mut self,
        event: &TrainingEvent,
        model: &dyn Module,
        optimizer: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        if matches!(event.kind, TrainingEventKind::OptimizerStep) && event.state.global_step == 7 {
            checkpoint::save_training_checkpoint_with_metadata(
                &self.path,
                model,
                optimizer,
                &checkpoint::TrainingMetadata::try_from_event(event)?,
            )?;
            return Ok(TrainingControl::Stop);
        }
        Ok(TrainingControl::Continue)
    }
}
fn model(seed: u64) -> Result<Linear> {
    let model = Linear::new(3, 1, true, &mut Rng::new(seed))?;
    model.to_dtype(DType::F32)?;
    Ok(model)
}
fn train_sources_and_export() -> Result<()> {
    let data = Generated;
    let (inputs, targets) = StackCollate.collate(
        &(0..data.len())
            .map(|i| data.get(i))
            .collect::<Result<Vec<_>>>()?,
    )?;
    let owned = Arc::new(OwnedTensorDataset::from_tensors(&inputs, &targets)?);
    let source = ParallelBatchSource::new(
        owned.clone(),
        ParallelLoaderConfig::default(),
        "generated-regression-v1",
    );
    let resumed_source = ParallelBatchSource::new(
        owned,
        ParallelLoaderConfig {
            workers: 3,
            prefetch_factor: 1,
        },
        "generated-regression-v1",
    );
    let mut original = model(9)?;
    let mut optimizer = Adam::new(original.parameters(), 0.04)?;
    let mut scaler = GradScaler::default();
    let mut progress = TrainingState::default();
    let config = TrainConfig {
        epochs: 40,
        batch_size: 11,
        gradient_clip: Some(2.0),
        restore_best: false,
        ..Default::default()
    };
    let mut callback = Interrupt {
        path: "artifacts/source-training.safetensors".into(),
    };
    let source_state;
    {
        let mut options = FitOptions::new(&mut progress);
        options.gradient_accumulation_steps = 2;
        options.amp = Some(TrainerAmp::new(
            AutocastConfig::default(),
            Some(&mut scaler),
        ));
        options.callback = Some(&mut callback);
        train::fit_from_source(
            &mut original,
            &mut optimizer,
            &source,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
        source_state = options.source_state.clone();
    }
    assert_eq!(progress.global_step, 7);
    let mut resumed = model(99)?;
    let mut resumed_optimizer = Adam::new(resumed.parameters(), 0.04)?;
    let metadata = checkpoint::load_training_checkpoint_with_metadata(
        &callback.path,
        &resumed,
        &mut resumed_optimizer,
    )?;
    let mut resumed_scaler = GradScaler::default();
    let mut resumed_amp = TrainerAmp::new(AutocastConfig::default(), Some(&mut resumed_scaler));
    resumed_amp.load_metadata(&metadata)?;
    let mut resumed_progress = metadata.training.clone();
    {
        let mut options = FitOptions::new(&mut progress);
        options.gradient_accumulation_steps = 2;
        options.source_state = source_state;
        options.amp = Some(TrainerAmp::new(
            AutocastConfig::default(),
            Some(&mut scaler),
        ));
        train::fit_from_source(
            &mut original,
            &mut optimizer,
            &source,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    {
        let mut options = FitOptions::new(&mut resumed_progress);
        options.gradient_accumulation_steps = 2;
        options.source_state = BatchSourceState::from_metadata(&metadata)?;
        options.amp = Some(resumed_amp);
        train::fit_from_source(
            &mut resumed,
            &mut resumed_optimizer,
            &resumed_source,
            None,
            &mut loss::mse,
            &config,
            &mut options,
        )?;
    }
    assert_eq!(progress, resumed_progress);
    assert_eq!(optimizer.state_dict(), resumed_optimizer.state_dict());
    assert_eq!(scaler.state_dict()?, resumed_scaler.state_dict()?);
    assert_eq!(original.weight.data(), resumed.weight.data());
    let batch = BatchConfig {
        batch_size: 17,
        shuffle: false,
        ..Default::default()
    };
    let map = MapBatchSource::new(&data, "generated-map-v1");
    let stream = ReplayableIterableSource::new(&data, 10, "generated-stream-v1");
    let map_metrics = train::evaluate_source(&mut original, &map, batch, &mut loss::mse)?;
    let stream_metrics = train::evaluate_source(&mut original, &stream, batch, &mut loss::mse)?;
    assert_eq!(map_metrics.loss, stream_metrics.loss);
    assert!(map_metrics.loss < 0.002);
    let path = "artifacts/generated-regression.safetensors";
    safetensors::save_model(
        path,
        &original,
        BTreeMap::from([("framework".into(), "XiyiML".into())]),
    )?;
    let inference = model(123)?;
    let loaded = safetensors::load_model(path, &inference)?;
    assert_eq!(loaded["framework"], "XiyiML");
    assert_eq!(
        inference.forward(&inputs)?.data(),
        original.forward(&inputs)?.data()
    );
    println!(
        "Parallel Trainer: {} updates, MSE {:.8}; changed workers, checkpoint resume exact",
        progress.global_step, map_metrics.loss
    );
    println!("Lazy/map evaluation identical; SafeTensors inference weights exact");
    Ok(())
}
fn spatial_classifier() -> Result<()> {
    let input = Tensor::new(
        (0..12 * 4 * 6 * 6)
            .map(|index| {
                let sample = index / (4 * 6 * 6);
                let channel = index / (6 * 6) % 4;
                f64::from(channel == sample % 3) + 0.01 * (index as f64).sin()
            })
            .collect(),
        vec![12, 4, 6, 6],
    )?;
    let pool = FractionalMaxPool2d::new([2, 2], FractionalPoolOutput::Size([3, 3]), 17)?;
    let (pooled, indices) = pool.forward_with_indices(&input)?;
    let features = ChannelShuffle::new(2)?
        .forward(&pooled)?
        .reshape(&[12, 36])?;
    assert_eq!(indices.dtype(), DType::I64);
    let labels = Tensor::from_i64((0..12).map(|i| i % 3).collect(), vec![12])?;
    let classifier = LinearCrossEntropyLoss::with_config(
        LinearCrossEntropyConfig {
            in_features: 36,
            num_classes: 3,
            out_features: vec![],
            bias: true,
            options: LinearCrossEntropyOptions {
                chunk_size: Some(3),
                ..Default::default()
            },
        },
        &mut Rng::new(5),
    )?;
    let initial = classifier.forward_with_target(&features, &labels)?.item()?;
    let mut optimizer = Adam::new(classifier.parameters(), 0.04)?;
    for _ in 0..70 {
        optimizer.zero_grad();
        classifier
            .forward_with_target(&features, &labels)?
            .backward()?;
        optimizer.step()?;
    }
    let final_loss = classifier.forward_with_target(&features, &labels)?;
    assert_eq!(
        classifier.forward(&features)?.argmax(1)?,
        (0..12).map(|i| i % 3).collect::<Vec<_>>()
    );
    assert!(
        final_loss
            .hvp(
                &classifier.linear.weight,
                &classifier.linear.weight.ones_like()?,
                false
            )?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    let positive = features.scale(0.95)?;
    let negative = features.roll(&[1], &[0])?;
    let distance = |a: &Tensor, b: &Tensor| a.sub(b)?.square()?.sum_dim(-1, false);
    let triplet = loss::triplet_margin_with_distance_loss(
        &features,
        &positive,
        &negative,
        Some(&distance),
        &TripletDistanceOptions::default(),
    )?
    .item()?;
    println!(
        "Fractional/shuffle classifier CE {initial:.6} -> {:.8}; chunked HVP verified, custom triplet {triplet:.6}",
        final_loss.item()?
    );
    Ok(())
}
fn main() -> Result<()> {
    std::fs::create_dir_all("artifacts")?;
    train_sources_and_export()?;
    spatial_classifier()
}
