use xiyiml::{
    Result, Tensor,
    loss::{self, CrossEntropyOptions, Reduction},
};
use xiyiml_gpu::{Gpu, GpuTensor64, losses::double::*};

fn verify(
    gpu: &Gpu,
    expected: Tensor,
    inputs: &[&Tensor],
    op: impl FnOnce() -> Result<Objective>,
) -> Result<()> {
    let before = gpu.transfer_stats();
    let (loss, gradients) = op()?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.downloaded_bytes, stats.waits, stats.submissions),
        (0, 0, 1)
    );
    assert_eq!(loss.shape(), expected.shape());
    assert_eq!(gradients.len(), inputs.len());
    let close = |tensor: &GpuTensor64, values: Vec<f64>| -> Result<()> {
        let actual = tensor.to_cpu()?.data();
        assert_eq!(actual.len(), values.len());
        for (i, (x, y)) in actual.iter().zip(values).enumerate() {
            assert!(
                (x - y).abs() <= 2e-11 * (1. + y.abs()) || (x.is_nan() && y.is_nan()),
                "index {i}: {x} vs {y}"
            );
        }
        Ok(())
    };
    close(&loss, expected.data())?;
    for input in inputs {
        input.zero_grad();
    }
    expected.backward_with_grad(&vec![1.; expected.numel()])?;
    for (g, input) in gradients.iter().zip(inputs) {
        assert_eq!(g.shape(), input.shape());
        close(g, input.grad().unwrap())?;
    }
    Ok(())
}

fn variable(shape: &[usize]) -> Result<Tensor> {
    let x = Tensor::new(
        (0..shape.iter().product())
            .map(|i| (0.5423634 * i as f64 + 0.23456789012).sin())
            .collect(),
        shape.to_vec(),
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn weighted_classification_and_projection() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let x = variable(&[2, 3, 2])?;
    let logits = gpu.upload_cable_f64(&x)?;
    let soft = x.softmax(1)?.detach();
    let soft_gpu = gpu.upload_cable_f64(&soft)?;
    let weights = vec![1.234567891234, 0.3, 2.1];
    let w = gpu.upload_cable_f64(&Tensor::new(weights.clone(), vec![3])?)?;
    let targets = ClassTargets::new(&gpu, &[2, -100, 1, 0], 3, Some(-100))?;
    for reduction in [
        Reduction::Sum,
        Reduction::Mean,
        Reduction::None,
        Reduction::BatchMean,
    ] {
        let mut opts = CrossEntropyOptions {
            reduction,
            weight: Some(weights.clone()),
            ..Default::default()
        };
        let y = loss::nll_loss(&x, &[2, -100, 1, 0], &opts)?;
        verify(&gpu, y, &[&x], || {
            nll_loss(&logits, &targets, Some(&w), reduction)
        })?;
        opts.label_smoothing = 0.173645382917;
        let config = ClassOptions {
            weight: Some(&w),
            label_smoothing: opts.label_smoothing,
            reduction,
        };
        let y = loss::cross_entropy_with_options(&x, &[2, -100, 1, 0], &opts)?;
        verify(&gpu, y, &[&x], || cross_entropy(&logits, &targets, &config))?;
        let y = loss::cross_entropy_soft_targets(&x, &soft, &opts)?;
        verify(&gpu, y, &[&x], || {
            cross_entropy_soft_targets(&logits, &soft_gpu, &config)
        })?;
    }
    let a = variable(&[2, 5])?;
    let matrix = variable(&[3, 2, 5])?;
    let b = variable(&[3, 2])?;
    let features = gpu.upload_cable_f64(&a)?;
    let proj = gpu.upload_cable_f64(&matrix)?;
    let bias = gpu.upload_cable_f64(&b)?;
    let classes = Tensor::from_i64(vec![2, -100, 1, 0], vec![2, 2])?;
    let y = loss::linear_cross_entropy(&a, &matrix, Some(&b), &classes, &Default::default())?;
    verify(&gpu, y, &[&a, &matrix, &b], || {
        linear_cross_entropy(
            &features,
            &proj,
            Some(&bias),
            &targets,
            &ClassOptions::default(),
        )
    })?;
    let y = loss::linear_cross_entropy(&a, &matrix, None, &soft, &Default::default())?;
    verify(&gpu, y, &[&a, &matrix], || {
        linear_cross_entropy_soft_targets(
            &features,
            &proj,
            None,
            &soft_gpu,
            &ClassOptions::default(),
        )
    })?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn margins_and_error_cases() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let x = variable(&[2, 3])?;
    let scores = gpu.upload_cable_f64(&x)?;
    let targets = ClassTargets::new(&gpu, &[1, 2], 3, None)?;
    let classes = vec![1., 2., 0.432567893012];
    let w = gpu.upload_cable_f64(&Tensor::new(classes.clone(), vec![3])?)?;
    for reduction in [Reduction::Sum, Reduction::Mean, Reduction::None] {
        let margin = 1.52319876543;
        for p in [1, 2] {
            let y = loss::multi_margin_loss(&x, &[1, 2], p, margin, Some(&classes), reduction)?;
            verify(&gpu, y, &[&x], || {
                multi_margin_loss(&scores, &targets, p, margin, Some(&w), reduction)
            })?;
        }
        let y = loss::multilabel_margin_loss(&x, &[2, 1, -1, 0, -1, -1], reduction)?;
        verify(&gpu, y, &[&x], || {
            multilabel_margin_loss(&scores, &[2, 1, -1, 0, -1, -1], reduction)
        })?;
    }
    let ignored = ClassTargets::new(&gpu, &[-100, -100], 3, Some(-100))?;
    let (value, grad) = cross_entropy(&scores, &ignored, &ClassOptions::default())?;
    assert!(value.to_cpu()?.data()[0].is_nan());
    assert_eq!(grad[0].to_cpu()?.data(), vec![0.; 6]);
    assert!(multi_margin_loss(&scores, &ignored, 1, 1., None, Reduction::Mean).is_err());
    assert!(
        cross_entropy(
            &scores,
            &targets,
            &ClassOptions {
                label_smoothing: 1.001,
                ..Default::default()
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn singular_weighted_means() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let x = gpu.upload_cable_f64(&Tensor::new(vec![0., 4., 1., 3., 4., 0.], vec![2, 3])?)?;
    let labels = ClassTargets::new(&gpu, &[0, 1], 3, None)?;
    // Checked against torch.nn.functional.cross_entropy on CUDA.
    for (weights, smoothing, infinite) in [
        ([1., -1., 1.], 0.2, true),
        ([1., -1., 1.], 1., false),
        ([0., 0., 1.], 0.2, false),
    ] {
        let w = gpu.upload_cable_f64(&Tensor::new(weights.to_vec(), vec![3])?)?;
        let (value, g) = cross_entropy(
            &x,
            &labels,
            &ClassOptions {
                weight: Some(&w),
                label_smoothing: smoothing,
                ..Default::default()
            },
        )?;
        let scalar = value.to_cpu()?.data()[0];
        if infinite {
            assert_eq!(scalar, f64::INFINITY)
        } else {
            assert!(scalar.is_nan())
        }
        assert!(g[0].to_cpu()?.data().iter().all(|v| v.is_nan()));
    }
    Ok(())
}
