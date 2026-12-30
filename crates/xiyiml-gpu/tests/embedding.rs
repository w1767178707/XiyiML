use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{Embedding, EmbeddingBag, EmbeddingBagMode, ForwardGraph, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu, GpuEmbedding, Target, TransferStats};

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in a.data().into_iter().zip(b.data()) {
        assert!((x - y).abs() < 2e-5 * (1. + y.abs()), "{x} vs {y}");
    }
}

fn tokens() -> Result<Tensor> {
    Tensor::from_i64(
        vec![
            0, 1, 2, 1, 1, 3, 2, 0, 0, 0, 0, 0, 4, 2, 4, 3, 130, 130, 2, 3,
        ],
        vec![5, 4],
    )
}

fn training<M: Module + 'static>(gpu: &Gpu, layer: &M, bag: bool) -> Result<()> {
    let mut graph = ForwardGraph::new();
    let x = graph.apply_named(graph.input(), "table", layer)?;
    if !bag {
        graph.mean_dim(x, 1, false)?;
    }
    graph.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate_graph(&graph)?;
    assert!(model.supports_training());
    let ids = tokens()?;
    let labels = [0, 1, 2, 3, 4];
    let before = gpu.transfer_stats();
    let gx = gpu.tokens(&ids)?;
    assert_eq!(gpu.transfer_stats().since(before).uploaded_bytes, 80);
    let target = gpu.class_labels(&labels)?;
    let mut opt = Sgd::new(graph.parameters(), 0.03)?;
    for _ in 0..3 {
        opt.zero_grad();
        let output = graph.forward(&ids)?;
        let objective = loss::cross_entropy(&output, &labels)?;
        objective.backward()?;
        opt.step()?;
        let before = gpu.transfer_stats();
        let pred = model.forward(&gx)?;
        let value = model.step(&gx, Target::Resident(&target), 0.03)?;
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        close(&pred.to_cpu()?, &output);
        close(&value.to_cpu()?, &objective);
    }
    let expected = graph.parameters()[0].copy();
    model.sync_to_cpu()?;
    close(&expected, &graph.parameters()[0]);
    let batches = gpu.samples(&ids, &labels)?.batches(&[0, 1, 2, 3, 4], 2)?;
    assert_eq!(
        batches.predict_classes(&model)?,
        model.predict_classes(&ids)?
    );
    let before = gpu.transfer_stats();
    let history = batches.fit(&mut model, 2, 0.01)?;
    assert_eq!(history.len(), 2);
    let traffic = gpu.transfer_stats().since(before);
    assert_eq!(traffic.uploaded_bytes, 0);
    assert_eq!(traffic.downloaded_bytes, 8);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn train_tokens_and_renormalize_only_referenced_rows() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Embedding::new(137, 7, &mut Rng::new(33))?
        .padding_idx(0)?
        .scale_grad_by_freq(true)
        .max_norm(0.95, 2.)?;
    training(&gpu, &layer, false)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fixed_bags_with_padding_repeats_ties_and_empty_rows() -> Result<()> {
    let gpu = Gpu::new()?;
    for mode in [
        EmbeddingBagMode::Sum,
        EmbeddingBagMode::Mean,
        EmbeddingBagMode::Max,
    ] {
        let mut layer = EmbeddingBag::new(137, 7, mode, &mut Rng::new(42))?.padding_idx(0)?;
        if mode != EmbeddingBagMode::Max {
            // Even powers have matching CPU and CUDA semantics for signed
            // rows. The CUDA suite checks fractional and odd powers separately.
            layer = layer.scale_grad_by_freq(true)?.max_norm(0.75, 4.)?;
        } else {
            let mut values = layer.weight.data();
            values.copy_within(7..14, 14);
            layer.weight.assign(&values)?;
        }
        training(&gpu, &layer, true)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cache_validates_new_ids_before_training() -> Result<()> {
    let gpu = Gpu::new()?;
    let table = Embedding::new(5, 3, &mut Rng::new(7))?;
    table.to_dtype(DType::F32)?;
    let mut model = table.accelerate(&gpu)?;
    let valid = Tensor::from_i64(vec![4, 1], vec![2])?;
    let invalid = Tensor::from_i64(vec![5, 1], vec![2])?;
    let x = valid.to_dtype(DType::F32)?;
    close(&model.predict(&x)?, &table.forward(&valid)?);
    model.train_batch(&valid, &[0, 1], 0.01)?;
    let before = model.predict(&valid)?;
    assert!(model.predict(&invalid).is_err());
    assert!(model.train_batch(&invalid, &[0, 1], 0.01).is_err());
    assert!(model.forward(&gpu.upload(&x)?).is_err());
    for value in [-1., 1.5, f32::NAN, f32::INFINITY] {
        assert!(
            gpu.tokens(&Tensor::from_f32_values(vec![value], vec![1])?)
                .is_err()
        );
    }
    assert!(
        gpu.tokens(&Tensor::from_i64(vec![16_777_217], vec![1])?)
            .is_err()
    );
    close(&before, &model.predict(&valid)?);
    let op = GpuEmbedding::from_cpu(&gpu, &table)?;
    assert!(
        op.weight_grad(&gpu.tokens(&valid)?, &gpu.upload(&x)?)
            .is_err()
    );
    let bag = EmbeddingBag::new(5, 3, EmbeddingBagMode::Sum, &mut Rng::new(6))?;
    bag.to_dtype(DType::F32)?;
    let bag = bag.accelerate(&gpu)?;
    assert!(bag.predict(&x.reshape(&[1, 2])?).is_err());
    assert!(bag.predict(&valid).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_token_views_retain_checked_bounds() -> Result<()> {
    let gpu = Gpu::new()?;
    let table = Embedding::new(137, 7, &mut Rng::new(15))?;
    table.to_dtype(DType::F32)?;
    let op = GpuEmbedding::from_cpu(&gpu, &table)?;
    let x = tokens()?;
    let ids = gpu.tokens(&x)?;
    let before = gpu.transfer_stats();
    let t = ids.transpose(0, 1)?;
    let a = t.narrow(0, 0, 1)?;
    let b = t.narrow(0, 1, 3)?;
    let output = op.forward(&a.concat(&b, 0)?.transpose(0, 1)?)?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    close(&output.to_cpu()?, &table.forward(&x)?);
    let invalid = gpu.tokens(&Tensor::from_i64(vec![137; 4], vec![1, 4])?)?;
    assert!(op.forward(&ids.concat(&invalid, 0)?).is_err());
    assert!(op.forward(&ids.square()?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_bags_reuse_offsets_and_return_both_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let ids = gpu.tokens(&Tensor::from_i64(vec![1, 0, 2, 1, 1], vec![5])?)?;
    let w = gpu.upload(&Tensor::from_f32_values(
        vec![2., 5., -1., 0.5, 1.5],
        vec![5],
    )?)?;
    let dy = gpu.upload(&Tensor::from_f32_values(
        vec![1., 2., 3., 4., 5., 6., 7., 8.],
        vec![4, 2],
    )?)?;
    for last in [false, true] {
        for mode in [
            EmbeddingBagMode::Sum,
            EmbeddingBagMode::Mean,
            EmbeddingBagMode::Max,
        ] {
            let layer = EmbeddingBag::new(3, 2, mode, &mut Rng::new(7))?
                .padding_idx(0)?
                .include_last_offset(last);
            layer.to_dtype(DType::F32)?;
            layer.weight.assign(&[0., 0., 2., 3., 4., 1.])?;
            let op = GpuEmbedding::from_bag(&gpu, &layer)?;
            assert!(op.bag_offsets(&[0, 4, 3, 5], 5).is_err());
            let bounds = op.bag_offsets(
                if last {
                    &[0, 2, 2, 5, 5]
                } else {
                    &[0, 2, 2, 5]
                },
                5,
            )?;
            let weight = (mode == EmbeddingBagMode::Sum).then_some(&w);
            let before = gpu.transfer_stats();
            let y = op.forward_bags(&ids, Some(&bounds), weight)?;
            let (dw, ds) = op.bag_grad(&ids, Some(&bounds), weight, &dy)?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!(
                (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
                (0, 0, 0)
            );
            let (expected, grad) = match mode {
                EmbeddingBagMode::Sum => (
                    vec![4., 6., 0., 0., 0., 5., 0., 0.],
                    vec![0., 0., 12., 16., -5., -6.],
                ),
                EmbeddingBagMode::Mean => (
                    vec![2., 3., 0., 0., 8. / 3., 7. / 3., 0., 0.],
                    vec![0., 0., 13. / 3., 6., 5. / 3., 2.],
                ),
                EmbeddingBagMode::Max => (
                    vec![2., 3., 0., 0., 4., 3., 0., 0.],
                    vec![0., 0., 1., 8., 5., 0.],
                ),
            };
            close(
                &y.to_cpu()?,
                &Tensor::from_f32_values(expected, vec![4, 2])?,
            );
            close(&dw.to_cpu()?, &Tensor::from_f32_values(grad, vec![3, 2])?);
            if let Some(ds) = ds {
                close(
                    &ds.to_cpu()?,
                    &Tensor::from_f32_values(vec![8., 0., 26., 28., 28.], vec![5])?,
                );
            } else {
                assert!(weight.is_none());
            }
        }
    }
    Ok(())
}
