use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target};

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn wide_and_partial_mse_tiles_match_the_mean_and_each_gradient() -> Result<()> {
    let gpu = Gpu::new()?;
    for (rows, cols) in [
        (1, 127),
        (1, 128),
        (1, 257),
        (7, 71),
        (128, 256),
        (16, 4096),
    ] {
        let n = rows * cols;
        let mut y: Vec<f32> = (0..n).map(|i| ((i * 13) % 31) as f32 / 16. - 1.).collect();
        // A large isolated residual reveals any padding or wrong tail weight.
        y[n - 1] = 13.;
        let x = gpu.upload(&Tensor::from_f32_values(vec![1.; rows], vec![rows, 1])?)?;
        let target = gpu.upload(&Tensor::from_f32_values(y.clone(), vec![rows, cols])?)?;
        let expected = y.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / n as f64;
        for graph in [false, true] {
            let layer = Linear::new(1, cols, false, &mut Rng::new(91))?;
            layer.to_dtype(DType::F32)?;
            layer
                .weight
                .assign_tensor(&Tensor::from_f32_values(vec![0.; cols], vec![cols, 1])?)?;
            let plan = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
            let mut net = if graph {
                gpu.accelerate_graph(&plan)?
            } else {
                gpu.accelerate(&layer)?
            };
            let start = gpu.transfer_stats();
            let loss = net.step(&x, Target::Mse(&target), 0.5)?;
            let transfer = gpu.transfer_stats().since(start);
            assert_eq!(
                (
                    transfer.downloaded_bytes,
                    transfer.uploaded_bytes,
                    transfer.waits
                ),
                (0, 0, 0)
            );
            let actual = loss.to_cpu()?.item()?;
            assert!(
                (actual - expected).abs() < 2e-6 * (1. + expected),
                "{rows}x{cols}: {actual} vs {expected}"
            );
            net.sync_to_cpu()?;
            // At zero weights and lr=0.5, SGD leaves each weight at sum(y[:,j]) / n.
            for (j, w) in layer.weight.data().into_iter().enumerate() {
                let sum = y[j..]
                    .iter()
                    .step_by(cols)
                    .copied()
                    .map(f64::from)
                    .sum::<f64>();
                let expected = sum / n as f64;
                assert!(
                    (w - expected).abs() < 2e-7,
                    "{rows}x{cols} weight {j}: {w} vs {expected}"
                );
            }
        }
    }
    Ok(())
}
