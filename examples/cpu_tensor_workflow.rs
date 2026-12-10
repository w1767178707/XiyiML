//! Safe CPU tensor utilities in missing-label training and causal propagation.
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    nn::{Linear, Module, functional},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    sparse::CooTensor,
};

fn grid_and_layout() -> Result<Tensor> {
    let x = Tensor::linspace(-1., 1., 12, DType::F64)?;
    let y = Tensor::linspace(-0.8, 0.8, 8, DType::F64)?;
    let grid = Tensor::cartesian_prod(&[x, y])?;
    assert_eq!(grid.shape(), [96, 2]);

    // NHWC-style grid -> channels first -> rotate -> restore without losing data.
    let image = grid.unflatten(0, &[12, 8])?.movedim(&[-1], &[0])?;
    let restored = image.rot90(1, [-2, -1])?.rot90(-1, [-2, -1])?;
    assert_eq!(restored.data(), image.data());
    assert_eq!(restored.ravel()?.shape(), [192]);
    assert!(restored.ravel()?.is_contiguous());
    let trailing = grid.tensor_split_indices(&[92, 96], 0)?;
    assert_eq!(trailing[2].shape(), [0, 2]);

    let mean = grid.mean_axis(0, true)?;
    let broadcast = Tensor::broadcast_tensors(&[grid.clone(), mean])?;
    let centered = broadcast[0].sub(&broadcast[1])?;
    // Repeat each observation twice, retaining the same order as its labels.
    centered.repeat_interleave(&Tensor::from_i64(vec![2], vec![])?, Some(0))
}

fn train_missing_labels(features: &Tensor) -> Result<()> {
    let n = features.shape()[0];
    let truth = features
        .matmul(&Tensor::new(vec![1.4, -0.65], vec![2, 1])?)?
        .add_scalar(0.2)?;
    let labels = Tensor::new(
        truth
            .data()
            .into_iter()
            .enumerate()
            .map(|(i, value)| if i % 5 == 0 { f64::NAN } else { value })
            .collect(),
        vec![n, 1],
    )?;
    let valid = labels.isfinite()?;
    let clean_labels = labels.nan_to_num(None, None, None)?;
    let missing = Tensor::full(&[], f64::NAN, DType::F64)?;
    let count = valid.count_nonzero(&[], false)?.data_i64()?[0] as f64;
    let xs = features.tensor_split(4, 0)?;
    let ys = clean_labels.tensor_split(4, 0)?;
    let masks = valid.tensor_split(4, 0)?;
    let model = Linear::new(2, 1, true, &mut Rng::new(1111))?;
    let mut opt = Adam::new(model.parameters(), 0.05)?;
    for _ in 0..240 {
        opt.zero_grad();
        for ((x, y), mask) in xs.iter().zip(&ys).zip(&masks) {
            // Clean the labels before squaring; masking a NaN derivative afterwards
            // cannot undo NaNs introduced by an earlier operation's backward.
            let squared = model.forward(x)?.sub(y)?.square()?;
            Tensor::where_cond(mask, &squared, &missing)?
                .nansum(&[], false)?
                .scale(1. / count)?
                .backward()?;
        }
        opt.step()?;
    }
    let prediction = no_grad(|| model.forward(features))?;
    let observed_loss =
        Tensor::where_cond(&valid, &prediction.sub(&clean_labels)?.square()?, &missing)?
            .nanmean(&[], false)?
            .item()?;
    let full_mse = prediction.sub(&truth)?.square()?.mean()?.item()?;
    assert!(observed_loss < 1e-8, "observed MSE {observed_loss}");
    assert!(full_mse < 1e-8, "all-label MSE {full_mse}");

    let boundaries = Tensor::new(vec![-0.4, 0.4], vec![2])?;
    let classes = features.select(1, 0)?.bucketize(&boundaries, false)?;
    let encoded = functional::one_hot(&classes, Some(3))?;
    assert_eq!(encoded.shape(), [n, 3]);
    assert_eq!(encoded.sum()?.data_i64()?, [n as i64]);
    let sorted = prediction.ravel()?.sort(0, false)?.0;
    let cdf_count = sorted.searchsorted(&Tensor::new(vec![0.], vec![1])?, true, None)?;
    let residual = prediction.sub(&truth)?.ravel()?;
    let (density, edges) = residual.histogram(10, None, None, true)?;
    let widths = edges.narrow(0, 1, 10)?.sub(&edges.narrow(0, 0, 10)?)?;
    assert!((density.mul(&widths)?.sum()?.item()? - 1.).abs() < 1e-12);
    let (counts, _) = residual.histogram_edges(&edges, None, false)?;
    assert_eq!(counts.sum()?.item()?, n as f64);
    let (joint, _) =
        features.histogramdd(&[3, 2], Some(&[(-1.1, 1.1), (-0.9, 0.9)]), None, false)?;
    assert_eq!(joint.sum()?.item()?, n as f64);

    // A new graph after the final update also supports a nonuniform HVP.
    let objective = model.forward(features)?.sub(&truth)?.square()?.mean()?;
    let direction = Tensor::new(vec![0.2, -0.3], model.weight.shape())?;
    let hvp = objective.hvp(&model.weight, &direction, false)?;
    assert!(hvp.data().iter().all(|v| v.is_finite()));

    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_training_checkpoint("artifacts/tensor-workflow.safetensors", &model, &opt)?;
    let restored = Linear::new(2, 1, true, &mut Rng::new(7))?;
    let mut restored_opt = Adam::new(restored.parameters(), 0.05)?;
    checkpoint::load_training_checkpoint(
        "artifacts/tensor-workflow.safetensors",
        &restored,
        &mut restored_opt,
    )?;
    assert_eq!(restored.forward(features)?.data(), prediction.data());
    println!(
        "missing-label training: {n} rows, {} observed, MSE={full_mse:.3e}, HVP={:?}",
        count as usize,
        hvp.data()
    );
    println!(
        "buckets={:?}, empirical P(prediction<=0)={:.3}, residual density integral=1",
        encoded.sum_axis(0, false)?.data_i64()?,
        cdf_count.data_i64()?[0] as f64 / n as f64
    );
    Ok(())
}

fn causal_propagation() -> Result<()> {
    let n = 6;
    let lower = Tensor::tril_indices(n, n, 0)?;
    let upper = Tensor::triu_indices(n, n, 1)?;
    assert_eq!(lower.shape()[1] + upper.shape()[1], n * n);
    let indices = lower.data_i64()?;
    let nnz = lower.shape()[1];
    let rows = indices[..nnz].iter().map(|&v| v as usize).collect();
    let cols = indices[nnz..].iter().map(|&v| v as usize).collect();
    let values = Tensor::parameter(vec![1.; nnz], vec![nnz])?;
    let sparse = CooTensor::new(vec![rows, cols], values.clone(), vec![n, n])?.softmax(1)?;
    let features = Tensor::linspace(-1., 1., n, DType::F64)?.unflatten(0, &[-1, 1])?;
    let result = sparse.matmul(&features)?;
    let ones = Tensor::full(&[n, n], 1., DType::F64)?;
    let dense = ones.tril(0)?;
    assert_eq!(dense.add(&ones.triu(1)?)?.data(), ones.data());
    let normalized =
        dense.div(&Tensor::arange(1., n as f64 + 1., 1., DType::F64)?.reshape(&[n, 1])?)?;
    let reference = normalized.matmul(&features)?;
    for (a, b) in result.data().iter().zip(reference.data()) {
        assert!((a - b).abs() < 1e-12);
    }
    let hvp = result.square()?.sum()?.hvp(
        &values,
        &Tensor::linspace(0.1, 0.4, nnz, DType::F64)?,
        false,
    )?;
    assert!(hvp.data().iter().all(|x| x.is_finite()));
    println!("causal COO propagation: {nnz} entries, dense agreement and HVP verified");
    Ok(())
}

fn main() -> Result<()> {
    let features = grid_and_layout()?;
    train_missing_labels(&features)?;
    causal_propagation()
}
