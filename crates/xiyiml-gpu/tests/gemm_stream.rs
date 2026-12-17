use xiyiml::{DType, Result, Tensor};
use xiyiml_gpu::{Gpu, TransferStats};

fn data(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((67 * i + seed) % 31) as f32 / 16. - 1.)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bind_aligned_broadcast_and_reuse_outputs() -> Result<()> {
    let gpu = Gpu::new()?;
    for (l, r) in [
        (vec![256, 256], vec![256, 256]),
        (vec![2, 1, 64, 48], vec![1, 3, 48, 128]),
        (vec![1, 3, 128, 16], vec![2, 1, 16, 64]),
        (vec![4, 128, 128], vec![4, 128, 64]),
        (vec![2, 63, 97], vec![97, 69]),
        (vec![128], vec![128]),
    ] {
        let left = data(&l, 43)?;
        let right = data(&r, 29)?;
        let expected = left.matmul(&right)?;
        let gl = gpu.upload(&left)?;
        let gr = gpu.upload(&right)?;
        let start = gpu.transfer_stats();
        let mut bound = gl.bind_matmul(&gr)?;
        assert_eq!(bound.input_shape(), left.shape());
        assert_eq!(bound.output_shape(), expected.shape());
        assert!(bound.snapshot().is_err());
        assert!(bound.write_input(&left).is_err());
        assert_eq!(gpu.transfer_stats().since(start), TransferStats::default());
        bound.replay()?;
        bound.replay()?;
        let result = bound.into_output()?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        assert_eq!(result.to_cpu()?.data(), expected.data());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn streaming_matmul_uploads_only_the_changing_left_operand() -> Result<()> {
    let gpu = Gpu::new()?;
    let a = data(&[64, 64], 13)?;
    let x = data(&[64, 64], 14)?.transpose(0, 1)?;
    let weight = data(&[64, 128], 42)?;
    let right = gpu.upload(&weight)?;
    let mut plan = gpu.bind_matmul_host(&a, &right)?;
    plan.replay()?;
    let first = plan.snapshot()?;
    assert!(plan.write_input(&x.to_dtype(DType::F64)?).is_err());
    assert!(plan.write_input(&weight).is_err());
    let start = gpu.transfer_stats();
    plan.write_input(&x)?;
    assert!(plan.snapshot().is_err());
    plan.replay()?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 64 * 64 * 4,
            submissions: 1,
            ..Default::default()
        }
    );
    assert_eq!(
        plan.into_output()?.to_cpu()?.data(),
        x.matmul(&weight)?.data()
    );
    assert_eq!(first.to_cpu()?.data(), a.matmul(&weight)?.data());
    Ok(())
}
